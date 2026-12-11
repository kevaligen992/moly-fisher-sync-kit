from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from moly_fisher_sync.powder_ledger import (
    IdempotencyConflictError,
    LedgerNotFoundError,
    OptimisticLockError,
    PowderLedgerService,
)


class TestPowderLedger(unittest.TestCase):
    def setUp(self) -> None:
        self.ledger = PowderLedgerService(db_path=":memory:")
        self.ledger.register_recipe("r2026.1", {"learning_rate": 0.04, "huber_delta": 0.75})

    def tearDown(self) -> None:
        self.ledger.close()

    def _commit(self, batch_id: str, digest: str, step: int, bias: float = 3.4, expected_lv: int | None = None):
        return self.ledger.commit_batch_checkpoint(
            batch_id, "r2026.1", "W01", digest, {"batch_id": batch_id},
            step, (0.1, 0.2, 0.3, 0.4, 0.5, 0.6), bias, 4.0, {"step": step}, expected_lv,
        )

    def test_idempotent_batch_commit_and_digest_conflict_detection(self) -> None:
        ckpt1, rec1, created1 = self._commit("b-001", "dig-aaa", 1, expected_lv=0)
        self.assertTrue(created1)
        self.assertEqual(ckpt1.lock_version, 1)

        ckpt2, rec2, created2 = self._commit("b-001", "dig-aaa", 1, expected_lv=99)
        self.assertFalse(created2)
        self.assertEqual(ckpt1.checkpoint_id, ckpt2.checkpoint_id)
        self.assertEqual(rec1.batch_id, rec2.batch_id)

        with self.assertRaises(IdempotencyConflictError):
            self._commit("b-001", "dig-different", 2, bias=3.9)

    def test_optimistic_lock_rejects_stale_version_commit(self) -> None:
        self._commit("b-lock-1", "dig-1", 1, expected_lv=0)
        with self.assertRaises(OptimisticLockError):
            self._commit("b-lock-2", "dig-2", 2, expected_lv=0)
        self.assertEqual(self.ledger.get_latest_lock_version(), 1)

    def test_retraction_and_rollback_checkpoint_recorded_atomically(self) -> None:
        self._commit("b-keep", "d1", 1, bias=3.4)
        self._commit("b-late", "d2", 2, bias=5.0)
        ckpt, ret = self.ledger.record_retraction_checkpoint(
            "b-late", "contaminated_tube_t3", "r2026.1", 1,
            (0.1, 0.2, 0.3, 0.4, 0.5, 0.6), 3.4, 4.0, ["b-keep"], {"replayed": 1}, expected_lock_version=2,
        )
        self.assertEqual(ckpt.lock_version, 3)
        self.assertEqual(ret.batch_id, "b-late")
        self.assertEqual(ret.replayed_batch_ids, ("b-keep",))
        self.assertEqual(self.ledger.get_batch_receipt("b-late").status, "retracted")
        with self.assertRaises(IdempotencyConflictError):
            self.ledger.record_retraction_checkpoint(
                "b-late", "double_retract", "r2026.1", 1, (0.1,) * 6, 3.4, 4.0, ["b-keep"], {},
            )

    def test_recipe_registration_idempotency_and_activation(self) -> None:
        rec, created = self.ledger.register_recipe("r2026.1", {"learning_rate": 0.04, "huber_delta": 0.75})
        self.assertFalse(created)
        self.assertEqual(rec.recipe_version, "r2026.1")
        _, created2 = self.ledger.register_recipe("r2026.2", {"learning_rate": 0.02}, set_active=True)
        self.assertTrue(created2)
        self.assertEqual(self.ledger.get_active_recipe().recipe_version, "r2026.2")
        with self.assertRaises(IdempotencyConflictError):
            self.ledger.register_recipe("r2026.2", {"learning_rate": 0.99})

    def test_wal_file_persistence_across_reopen(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            db_file = str(Path(tmpdir) / "ledger.sqlite3")
            l1 = PowderLedgerService(db_path=db_file)
            try:
                l1.register_recipe("r2026.1", {"lr": 0.04})
                l1.commit_batch_checkpoint(
                    "wal-1", "r2026.1", "W01", "d-wal", {"id": "wal-1"},
                    1, (0.2, 0.3, 0.4, 0.2, 0.1, -0.1), 3.5, 6.0, {},
                )
            finally:
                l1.close()
            l2 = PowderLedgerService(db_path=db_file)
            try:
                latest = l2.get_latest_checkpoint("r2026.1")
                self.assertIsNotNone(latest)
                self.assertEqual(latest.batch_id, "wal-1")
                self.assertEqual(latest.lock_version, 1)
            finally:
                l2.close()

    def test_unknown_recipe_and_batch_raise_not_found(self) -> None:
        with self.assertRaises(LedgerNotFoundError):
            self.ledger.get_recipe("r-missing")
        with self.assertRaises(LedgerNotFoundError):
            self.ledger.record_retraction_checkpoint(
                "no-such-batch", "test", "r2026.1", 0, (0.0,) * 6, 3.0, 0.0, [], {},
            )


if __name__ == "__main__":
    unittest.main()
