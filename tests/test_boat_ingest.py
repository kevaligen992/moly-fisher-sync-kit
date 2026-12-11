from __future__ import annotations

import unittest

from moly_fisher_sync.boat_ingest import (
    BoatIngestService,
    BoatRecord,
    PushWindowSpec,
    canonical_boat_key,
)


def _make_boat(
    boat_id: str,
    tube_id: str = "T1",
    seq: int = 1,
    ts_ms: int = 1700000100000,
    recipe: str = "r2026.1",
    mass: float = 4.2,
    is_empty: bool = False,
    is_padding: bool = False,
) -> dict:
    return {
        "boat_id": boat_id,
        "tube_id": tube_id,
        "boat_seq": seq,
        "push_ts_ms": ts_ms,
        "window_id": "W01",
        "recipe_version": recipe,
        "features": [620.0, 915.0, -18.0, 18.0, 24.0, 42.0],
        "fisher_grain_um": 3.4,
        "powder_mass_kg": mass,
        "is_empty_boat": is_empty,
        "is_padding": is_padding,
    }


class TestBoatIngest(unittest.TestCase):
    def setUp(self) -> None:
        self.svc = BoatIngestService()
        self.window = PushWindowSpec(
            window_id="W01",
            window_start_ms=1700000000000,
            window_end_ms=1700001800000,
            recipe_version="r2026.1",
            micro_batch_size=3,
        )

    def test_half_open_window_boundary_clipping(self) -> None:
        boats = [
            _make_boat("b-before", seq=1, ts_ms=1699999999999),
            _make_boat("b-start", seq=2, ts_ms=1700000000000),
            _make_boat("b-inside", seq=3, ts_ms=1700000500000),
            _make_boat("b-end-exact", seq=4, ts_ms=1700001800000),
        ]
        ingested = self.svc.ingest_batch("batch-win", boats, self.window)
        kept_ids = [r.boat_id for r in ingested.active_records]
        self.assertEqual(kept_ids, ["b-start", "b-inside"])
        self.assertEqual(ingested.clipped_out_count, 2)

    def test_empty_boat_and_padding_slot_masking(self) -> None:
        boats = [
            _make_boat("b-ok", seq=1),
            _make_boat("b-zero-mass", seq=2, mass=0.0),
            _make_boat("b-empty-flag", seq=3, is_empty=True),
            _make_boat("b-pad-slot", seq=4, is_padding=True),
        ]
        ingested = self.svc.ingest_batch("batch-mask", boats, self.window)
        self.assertEqual(len(ingested.all_records), 4)
        self.assertEqual(len(ingested.active_records), 1)
        self.assertEqual(ingested.active_records[0].boat_id, "b-ok")
        self.assertEqual(ingested.empty_boat_count, 2)
        self.assertEqual(ingested.padding_slot_count, 1)
        for rec in ingested.all_records:
            if rec.boat_id != "b-ok":
                self.assertFalse(rec.active_mask)
                self.assertEqual(rec.sample_weight, 0.0)

    def test_canonical_sort_order_and_digest_order_invariance(self) -> None:
        boats_a = [
            _make_boat("b3", tube_id="T3", seq=2, ts_ms=1700000200000),
            _make_boat("b1", tube_id="T1", seq=1, ts_ms=1700000100000),
            _make_boat("b2", tube_id="T2", seq=1, ts_ms=1700000150000),
            _make_boat("b4", tube_id="T1", seq=2, ts_ms=1700000250000),
        ]
        boats_b = list(reversed(boats_a))
        ing_a = self.svc.ingest_batch("b-ord", boats_a, self.window)
        ing_b = self.svc.ingest_batch("b-ord", boats_b, self.window)
        self.assertEqual(
            [canonical_boat_key(r) for r in ing_a.active_records],
            [canonical_boat_key(r) for r in ing_b.active_records],
        )
        self.assertEqual(ing_a.payload_digest, ing_b.payload_digest)

    def test_tail_micro_batch_padding_preserves_active_count(self) -> None:
        boats = [_make_boat(f"b{i}", tube_id=f"T{(i % 4) + 1}", seq=i) for i in range(1, 5)]
        ingested = self.svc.ingest_batch(
            "batch-pad", boats, self.window, pad_tail_micro_batch=True
        )
        self.assertEqual(len(ingested.micro_batches), 2)
        self.assertEqual(len(ingested.micro_batches[1].records), 3)
        self.assertEqual(ingested.micro_batches[1].active_count, 1)
        self.assertEqual(ingested.micro_batches[1].padded_count, 2)

    def test_duplicate_boat_id_deduplicated_within_batch(self) -> None:
        boats = [
            _make_boat("dup-1", tube_id="T1", seq=1),
            _make_boat("dup-1", tube_id="T1", seq=1),
            _make_boat("uniq-2", tube_id="T2", seq=2),
        ]
        ingested = self.svc.ingest_batch("batch-dup", boats, self.window)
        self.assertEqual(ingested.duplicate_boat_count, 1)
        self.assertEqual(len(ingested.active_records), 2)

    def test_recipe_version_mismatch_rejected(self) -> None:
        boats = [_make_boat("b-bad-ver", recipe="r2026.9")]
        with self.assertRaises(ValueError):
            self.svc.ingest_batch("batch-ver", boats, self.window)

    def test_invalid_tube_and_feature_dimension_rejected(self) -> None:
        with self.assertRaises(ValueError):
            BoatRecord(
                boat_id="bad-tube",
                tube_id="T9",
                boat_seq=1,
                push_ts_ms=1700000100000,
                window_id="W01",
                recipe_version="r2026.1",
                features=(620.0, 915.0, -18.0, 18.0, 24.0, 42.0),
                fisher_grain_um=3.4,
            )
        with self.assertRaises(ValueError):
            BoatRecord(
                boat_id="bad-dim",
                tube_id="T1",
                boat_seq=1,
                push_ts_ms=1700000100000,
                window_id="W01",
                recipe_version="r2026.1",
                features=(620.0, 915.0),
                fisher_grain_um=3.4,
            )


if __name__ == "__main__":
    unittest.main()
