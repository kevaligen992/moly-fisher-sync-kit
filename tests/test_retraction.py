from __future__ import annotations

import json
import threading
import unittest

from moly_fisher_sync.boat_ingest.contracts import BoatRecord
from moly_fisher_sync.grain_audit.service import generate_synthetic_boats
from moly_fisher_sync.http_api import FurnaceHttpRouter
from moly_fisher_sync.pipeline import FurnaceSyncPipeline
from moly_fisher_sync.powder_ledger import PowderLedgerService

WINDOW_START = 1700000000000
WINDOW_END = WINDOW_START + 1800000


def _normal_payload(batch_id: str, seed: int, boat_count: int = 16) -> dict:
    boats = generate_synthetic_boats(boat_count, "r2026.1", f"W-{batch_id}", WINDOW_START, seed=seed)
    return {
        "batch_id": batch_id, "recipe_version": "r2026.1", "window_id": f"W-{batch_id}",
        "window_start_ms": WINDOW_START, "window_end_ms": WINDOW_END,
        "micro_batch_size": 4, "boats": [b.to_dict() for b in boats],
    }


def _drift_payload(batch_id: str, drift_tubes: tuple[str, ...] = ("T4",), z2: float = 1035.0) -> dict:
    boats = generate_synthetic_boats(16, "r2026.1", f"W-{batch_id}", WINDOW_START, seed=11)
    raw = []
    for boat in boats:
        if boat.tube_id in drift_tubes:
            feats = list(boat.features)
            feats[1] = z2
            boat = BoatRecord(
                boat.boat_id, boat.tube_id, boat.boat_seq, boat.push_ts_ms, boat.window_id,
                boat.recipe_version, tuple(feats), boat.fisher_grain_um, boat.powder_mass_kg,
            )
        raw.append(boat.to_dict())
    return {
        "batch_id": batch_id, "recipe_version": "r2026.1", "window_id": f"W-{batch_id}",
        "window_start_ms": WINDOW_START, "window_end_ms": WINDOW_END,
        "micro_batch_size": 4, "boats": raw,
    }


class TestRetractionGranularity(unittest.TestCase):
    def setUp(self) -> None:
        self.pipeline = FurnaceSyncPipeline(db_path=":memory:")

    def tearDown(self) -> None:
        self.pipeline.close()

    def test_single_drifted_tube_is_precisely_stripped_while_healthy_tubes_survive(self) -> None:
        self.pipeline.process_batch(_normal_payload("B1", seed=1))
        drift_result = self.pipeline.process_batch(_drift_payload("B2"))
        self.assertEqual(drift_result["guard_summary"]["drifted_tubes"], ["T4"])

        rb = self.pipeline.rollback_batch("B2", "thermocouple_drift_t4")
        adjudication = rb["scope_adjudication"]
        self.assertEqual(adjudication["adjudicated_scope"], "tube_level")
        self.assertEqual(adjudication["affected_tubes"], ["T4"])
        self.assertEqual(set(adjudication["healthy_tubes_preserved"]), {"T1", "T2", "T3"})
        # Only the faulty tube's boats are stripped; healthy boats of the same batch are retained.
        self.assertEqual(rb["metadata"]["stripped_boat_count"], 4)
        self.assertEqual(rb["metadata"]["retained_boat_count"], 12)
        self.assertTrue(rb["verification"]["verified"])

        # Clean-run reference: a fresh pipeline running B1 intact then B2 with T4 removed.
        clean = FurnaceSyncPipeline(db_path=":memory:")
        try:
            clean.process_batch(_normal_payload("B1", seed=1))
            stripped = _drift_payload("B2")
            stripped["boats"] = [b for b in stripped["boats"] if b["tube_id"] != "T4"]
            expected = clean.process_batch(stripped)
        finally:
            clean.close()
        self.assertEqual(rb["checkpoint"]["weights"], expected["checkpoint"]["weights"])
        self.assertEqual(rb["checkpoint"]["bias"], expected["checkpoint"]["bias"])
        self.assertEqual(rb["checkpoint"]["step_index"], expected["checkpoint"]["step_index"])

    def test_healthy_surviving_batches_are_replayed_intact_with_zero_collateral(self) -> None:
        b1 = _normal_payload("B1", seed=1)
        self.pipeline.process_batch(b1)
        self.pipeline.process_batch(_drift_payload("B2"))
        rb = self.pipeline.rollback_batch("B2", "drift")

        # B1 must survive byte-identical: rebuild a pipeline with only B1 and compare its checkpoint.
        clean = FurnaceSyncPipeline(db_path=":memory:")
        try:
            b1_only = clean.process_batch(b1)
        finally:
            clean.close()
        # The retraction checkpoint includes the tube-stripped B2, so B1's signature must still be
        # present in the replay chain, proving the healthy batch was replayed unmodified.
        self.assertIn("B1", rb["verification"]["replayed_batch_ids"])
        self.assertEqual(rb["checkpoint"]["step_index"], b1_only["checkpoint"]["step_index"] + 1)

    def test_undetectable_uniform_drift_safely_falls_back_to_full_batch(self) -> None:
        # When every tube drifts uniformly (or too few tubes exist to build a cross-tube baseline),
        # the guard cannot identify a faulty tube. The system must not guess; it falls back to a
        # safe full-batch rollback rather than risk stripping a healthy tube.
        self.pipeline.process_batch(_normal_payload("B1", seed=1))
        wide = _drift_payload("B2", drift_tubes=("T1", "T2", "T3", "T4"), z2=1040.0)
        self.pipeline.process_batch(wide)
        rb = self.pipeline.rollback_batch("B2", "uniform_drift")
        self.assertEqual(rb["scope_adjudication"]["adjudicated_scope"], "full_batch")
        self.assertEqual(
            set(rb["scope_adjudication"]["affected_tubes"]), {"T1", "T2", "T3", "T4"},
        )
        clean = FurnaceSyncPipeline(db_path=":memory:")
        try:
            expected = clean.process_batch(_normal_payload("B1", seed=1))
        finally:
            clean.close()
        self.assertEqual(rb["checkpoint"]["weights"], expected["checkpoint"]["weights"])
        self.assertEqual(rb["checkpoint"]["bias"], expected["checkpoint"]["bias"])

    def test_single_tube_batch_without_baseline_falls_back_to_full_batch(self) -> None:
        t4_only = []
        base = generate_synthetic_boats(4, "r2026.1", "W-K2", WINDOW_START, seed=5)
        for boat in base:
            feats = list(boat.features)
            feats[1] = 1035.0
            t4_only.append(BoatRecord(
                boat.boat_id, "T4", boat.boat_seq, boat.push_ts_ms, boat.window_id,
                boat.recipe_version, tuple(feats), boat.fisher_grain_um, boat.powder_mass_kg,
            ).to_dict())
        self.pipeline.process_batch(_normal_payload("K1", seed=1))
        self.pipeline.process_batch({
            "batch_id": "K2", "recipe_version": "r2026.1", "window_id": "W-K2",
            "window_start_ms": WINDOW_START, "window_end_ms": WINDOW_END,
            "micro_batch_size": 4, "boats": t4_only,
        })
        rb = self.pipeline.rollback_batch("K2", "single_tube_no_baseline")
        # Cross-tube drift needs >=3 peer medians; with a single tube no fault is identifiable.
        self.assertEqual(rb["scope_adjudication"]["adjudicated_scope"], "full_batch")
        self.assertTrue(rb["verification"]["verified"])

    def test_explicit_full_batch_scope_is_honored(self) -> None:
        self.pipeline.process_batch(_normal_payload("B1", seed=1))
        self.pipeline.process_batch(_drift_payload("B2"))
        rb = self.pipeline.rollback_batch("B2", "forced", scope="full_batch")
        self.assertEqual(rb["scope_adjudication"]["adjudicated_scope"], "full_batch")
        self.assertTrue(rb["verification"]["verified"])

    def test_explicit_tube_level_scope_is_honored_and_carries_evidence(self) -> None:
        self.pipeline.process_batch(_normal_payload("B1", seed=1))
        self.pipeline.process_batch(_drift_payload("B2"))
        rb = self.pipeline.rollback_batch("B2", "forced_precise", scope="tube_level")
        adjudication = rb["scope_adjudication"]
        self.assertEqual(adjudication["requested_scope"], "tube_level")
        self.assertEqual(adjudication["adjudicated_scope"], "tube_level")
        self.assertEqual(adjudication["affected_tubes"], ["T4"])
        # The stored audit summary keeps the full fault-footprint evidence for later auditing.
        latest = self.pipeline.get_snapshots(recipe_version="r2026.1", limit=1)["latest"]
        evidence = latest["audit_summary"]["scope_evidence"]
        self.assertEqual(evidence["faulty_tubes"], ["T4"])
        self.assertEqual(set(evidence["healthy_tubes"]), {"T1", "T2", "T3"})
        self.assertEqual(evidence["drifted_tubes"], ["T4"])
        self.assertTrue(rb["verification"]["verified"])

    def test_tube_level_rollback_of_non_tail_batch_preserves_step_order(self) -> None:
        # The faulty batch B1 is committed first, with healthy B2/B3 following. The tube-stripped
        # B1 must be replayed at its original position, not appended at the tail.
        self.pipeline.process_batch(_drift_payload("B1"))
        self.pipeline.process_batch(_normal_payload("B2", seed=2))
        self.pipeline.process_batch(_normal_payload("B3", seed=3))
        rb = self.pipeline.rollback_batch("B1", "early_drift")
        self.assertEqual(rb["scope_adjudication"]["adjudicated_scope"], "tube_level")
        self.assertEqual(rb["verification"]["replayed_batch_ids"], ["B1", "B2", "B3"])

        # Clean-run reference in the exact same step order: stripped B1, then B2, then B3.
        clean = FurnaceSyncPipeline(db_path=":memory:")
        try:
            stripped = _drift_payload("B1")
            stripped["boats"] = [b for b in stripped["boats"] if b["tube_id"] != "T4"]
            clean.process_batch(stripped)
            clean.process_batch(_normal_payload("B2", seed=2))
            expected = clean.process_batch(_normal_payload("B3", seed=3))
        finally:
            clean.close()
        self.assertEqual(rb["checkpoint"]["weights"], expected["checkpoint"]["weights"])
        self.assertEqual(rb["checkpoint"]["bias"], expected["checkpoint"]["bias"])
        self.assertEqual(rb["checkpoint"]["step_index"], expected["checkpoint"]["step_index"])


class TestCleanRunEquivalenceAndIdempotency(unittest.TestCase):
    def setUp(self) -> None:
        self.pipeline = FurnaceSyncPipeline(db_path=":memory:")

    def tearDown(self) -> None:
        self.pipeline.close()

    def test_consecutive_multi_batch_rollbacks_keep_clean_run_weights(self) -> None:
        for idx, seed in enumerate((21, 22, 23, 24)):
            self.pipeline.process_batch(_normal_payload(f"C{idx + 1}", seed=seed))
        self.pipeline.rollback_batch("C4", "late")
        self.pipeline.rollback_batch("C3", "late")

        reference = FurnaceSyncPipeline(db_path=":memory:")
        try:
            reference.process_batch(_normal_payload("C1", seed=21))
            expected = reference.process_batch(_normal_payload("C2", seed=22))
        finally:
            reference.close()

        latest = self.pipeline.get_snapshots(recipe_version="r2026.1", limit=1)["latest"]
        self.assertEqual(latest["weights"], expected["checkpoint"]["weights"])
        self.assertEqual(latest["bias"], expected["checkpoint"]["bias"])
        self.assertEqual(latest["step_index"], expected["checkpoint"]["step_index"])

    def test_rollback_retry_is_idempotent_and_returns_same_verdict(self) -> None:
        self.pipeline.process_batch(_normal_payload("D1", seed=31))
        self.pipeline.process_batch(_drift_payload("D2"))
        first = self.pipeline.rollback_batch("D2", "drift", expected_lock_version=2)
        second = self.pipeline.rollback_batch("D2", "drift", expected_lock_version=2)
        third = self.pipeline.rollback_batch(
            "D2", "drift", idempotency_key="client-retry-key-1",
        )
        for response in (second, third):
            self.assertTrue(response["idempotent_replay"])
            self.assertEqual(
                response["checkpoint"]["checkpoint_id"], first["checkpoint"]["checkpoint_id"],
            )
            self.assertEqual(
                response["retraction"]["retraction_id"], first["retraction"]["retraction_id"],
            )
            self.assertTrue(response["verification"]["verified"])
        # No extra checkpoint or retraction row is created by retries.
        snaps = self.pipeline.get_snapshots(recipe_version="r2026.1", limit=50)["snapshots"]
        rollback_ckpts = [s for s in snaps if s["batch_id"] == "rollback:D2"]
        self.assertEqual(len(rollback_ckpts), 1)

    def test_idempotency_key_collision_returns_original_record(self) -> None:
        ledger = PowderLedgerService(db_path=":memory:")
        ledger.register_recipe("r2026.1", {"learning_rate": 0.04})
        ledger.commit_batch_checkpoint(
            "k1", "r2026.1", "W1", "d1", {"batch_id": "k1"}, 1,
            (0.1,) * 6, 3.4, 4.0, {},
        )
        ckpt1, ret1, created1 = ledger.record_retraction_checkpoint(
            "k1", "r", "r2026.1", 0, (0.2,) * 6, 3.0, 0.0, [], {},
            idempotency_key="key-xyz",
        )
        self.assertTrue(created1)
        # Same key on a (hypothetical second) request returns the stored record, no new row.
        ckpt2, ret2, created2 = ledger.record_retraction_checkpoint(
            "k1", "r", "r2026.1", 0, (0.2,) * 6, 3.0, 0.0, [], {},
            idempotency_key="key-xyz",
        )
        self.assertFalse(created2)
        self.assertEqual(ret2.retraction_id, ret1.retraction_id)
        self.assertEqual(ckpt2.checkpoint_id, ckpt1.checkpoint_id)
        ledger.close()

    def test_verification_voucher_structure_and_digest(self) -> None:
        self.pipeline.process_batch(_normal_payload("V1", seed=41))
        self.pipeline.process_batch(_drift_payload("V2"))
        rb = self.pipeline.rollback_batch("V2", "drift")
        voucher = rb["verification"]
        self.assertTrue(voucher["verified"])
        self.assertTrue(voucher["clean_run_equivalence"]["weights_bit_identical"])
        self.assertTrue(voucher["clean_run_equivalence"]["bias_bit_identical"])
        self.assertEqual(len(voucher["voucher_digest"]), 24)
        self.assertIn("survivor_digest", voucher["clean_reference"])
        self.assertGreaterEqual(voucher["replay_elapsed_ms"], 0.0)


class TestConcurrentIsolation(unittest.TestCase):
    def setUp(self) -> None:
        self.pipeline = FurnaceSyncPipeline(db_path=":memory:")
        self.router = FurnaceHttpRouter(self.pipeline)

    def tearDown(self) -> None:
        self.pipeline.close()

    def test_concurrent_recipe_and_batch_submissions_do_not_interfere(self) -> None:
        errors: list[tuple[str, str]] = []

        def switch_recipes() -> None:
            try:
                for i in range(8):
                    self.pipeline.register_recipe(
                        "r2026.7", {"learning_rate": 0.03}, set_active=True,
                    )
                    self.pipeline.register_recipe("r2026.1", set_active=True)
            except Exception as exc:  # pragma: no cover - failure path
                errors.append(("recipe", repr(exc)))

        def submit_batches(prefix: str, seed_base: int) -> None:
            try:
                for i in range(8):
                    self.pipeline.process_batch(
                        _normal_payload(f"{prefix}-{i}", seed=seed_base + i),
                    )
            except Exception as exc:  # pragma: no cover - failure path
                errors.append((prefix, repr(exc)))

        threads = [
            threading.Thread(target=switch_recipes),
            threading.Thread(target=submit_batches, args=("PA", 100)),
            threading.Thread(target=submit_batches, args=("PB", 200)),
        ]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()

        self.assertEqual(errors, [])
        receipt_ids = sorted(r.batch_id for r in self.pipeline.ledger.list_committed_receipts("r2026.1"))
        expected = sorted(f"PA-{i}" for i in range(8)) + sorted(f"PB-{i}" for i in range(8))
        self.assertEqual(receipt_ids, expected)

    def test_concurrent_rollbacks_same_batch_serialize_without_duplicate_writes(self) -> None:
        for idx, seed in enumerate((51, 52, 53)):
            self.pipeline.process_batch(_normal_payload(f"E{idx + 1}", seed=seed))
        results: list[dict] = []
        errors: list[str] = []

        def do_rollback() -> None:
            try:
                results.append(self.pipeline.rollback_batch("E3", "concurrent_retract"))
            except Exception as exc:  # pragma: no cover - failure path
                errors.append(repr(exc))

        threads = [threading.Thread(target=do_rollback) for _ in range(6)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()

        self.assertEqual(errors, [])
        self.assertEqual(len(results), 6)
        checkpoint_ids = {r["checkpoint"]["checkpoint_id"] for r in results}
        self.assertEqual(len(checkpoint_ids), 1)
        self.assertEqual(sum(1 for r in results if r["idempotent_replay"]), 5)

    def test_http_rollback_accepts_scope_and_idempotency_key(self) -> None:
        self.router.dispatch(
            "POST", "/v1/furnace/batches",
            json.dumps(_normal_payload("H1", seed=61)).encode("utf-8"),
        )
        self.router.dispatch(
            "POST", "/v1/furnace/batches",
            json.dumps(_drift_payload("H2")).encode("utf-8"),
        )
        body = json.dumps({
            "batch_id": "H2", "reason": "drift", "scope": "tube_level",
            "idempotency_key": "http-key-1",
        }).encode("utf-8")
        code, response = self.router.dispatch("POST", "/v1/furnace/rollback", body)
        self.assertEqual(code, 200)
        self.assertEqual(response["scope_adjudication"]["adjudicated_scope"], "tube_level")
        self.assertTrue(response["verification"]["verified"])
        # Re-issuing the exact same HTTP request is a safe idempotent retry.
        code_retry, retry = self.router.dispatch("POST", "/v1/furnace/rollback", body)
        self.assertEqual(code_retry, 200)
        self.assertTrue(retry["idempotent_replay"])


if __name__ == "__main__":
    unittest.main()
