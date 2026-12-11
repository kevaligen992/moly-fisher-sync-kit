from __future__ import annotations

import unittest

from moly_fisher_sync.boat_ingest.contracts import BoatRecord
from moly_fisher_sync.furnace_guard import FurnaceGuardService, GuardPolicy
from moly_fisher_sync.hydro_scale import HydroScaleService


def _scaled_list(records: list[BoatRecord]):
    scaler = HydroScaleService()
    profile = scaler.fit_profile("r2026.1", records)
    scaled, _ = scaler.transform_records(records, profile)
    return scaled


def _mk(
    boat_id: str,
    tube_id: str,
    seq: int,
    z2: float = 915.0,
    dew: float = -18.0,
    bed: float = 18.0,
    grain: float | None = 3.5,
    active: bool = True,
) -> BoatRecord:
    return BoatRecord(
        boat_id=boat_id,
        tube_id=tube_id,
        boat_seq=seq,
        push_ts_ms=1700000000000 + seq * 1000,
        window_id="W01",
        recipe_version="r2026.1",
        features=(625.0, z2, dew, bed, 24.0, 42.0),
        fisher_grain_um=grain,
        powder_mass_kg=4.2 if active else 0.0,
        is_empty_boat=not active,
        sample_weight=1.0 if active else 0.0,
        active_mask=active,
    )


class TestFurnaceGuard(unittest.TestCase):
    def setUp(self) -> None:
        self.guard = FurnaceGuardService(GuardPolicy())

    def test_coarse_high_dewpoint_long_tail_preserved_at_full_weight(self) -> None:
        records = [
            _mk("n1", "T1", 1, z2=910.0, dew=-20.0, bed=17.0, grain=3.2),
            _mk("n2", "T2", 1, z2=915.0, dew=-18.0, bed=18.0, grain=3.4),
            _mk("n3", "T3", 1, z2=918.0, dew=-16.0, bed=18.5, grain=3.5),
            _mk("coarse-1", "T4", 1, z2=985.0, dew=9.5, bed=28.0, grain=8.6),
        ]
        report = self.guard.evaluate_batch(_scaled_list(records), enable_cross_tube_check=True)
        by_id = {d.scaled_boat.boat.boat_id: d for d in report.decisions}
        self.assertEqual(by_id["coarse-1"].status, "coarse_high_dewpoint")
        self.assertEqual(by_id["coarse-1"].effective_weight, 1.0)
        self.assertEqual(report.coarse_tail_preserved_count, 1)

    def test_physical_bound_violation_quarantined(self) -> None:
        records = [
            _mk("ok-1", "T1", 1, z2=915.0, grain=3.5),
            _mk("bad-temp", "T2", 1, z2=1480.0, grain=3.8),
            _mk("bad-grain", "T3", 1, z2=920.0, grain=31.0),
        ]
        report = self.guard.evaluate_batch(_scaled_list(records))
        by_id = {d.scaled_boat.boat.boat_id: d for d in report.decisions}
        self.assertEqual(by_id["bad-temp"].status, "quarantined")
        self.assertEqual(by_id["bad-temp"].effective_weight, 0.0)
        self.assertEqual(by_id["bad-grain"].status, "quarantined")
        self.assertEqual(report.quarantined_count, 2)

    def test_thermocouple_spike_within_tube_isolated(self) -> None:
        records = [
            _mk("t1-1", "T1", 1, z2=910.0),
            _mk("t1-2", "T1", 2, z2=912.0),
            _mk("t1-spike", "T1", 3, z2=1065.0),
            _mk("t1-4", "T1", 4, z2=914.0),
            _mk("t1-5", "T1", 5, z2=911.0),
        ]
        report = self.guard.evaluate_batch(_scaled_list(records), enable_cross_tube_check=True)
        by_id = {d.scaled_boat.boat.boat_id: d for d in report.decisions}
        self.assertEqual(by_id["t1-spike"].status, "quarantined")
        self.assertEqual(by_id["t1-spike"].reason, "thermocouple_spike_isolated")
        self.assertEqual(report.tube_health["T1"].spike_count, 1)

    def test_drifted_tube_soft_downweighted(self) -> None:
        records = [
            _mk("a1", "T1", 1, z2=910.0),
            _mk("a2", "T2", 1, z2=915.0),
            _mk("a3", "T3", 1, z2=912.0),
            _mk("d1", "T4", 1, z2=1030.0, dew=-18.0, bed=18.0, grain=4.2),
            _mk("d2", "T4", 2, z2=1035.0, dew=-18.0, bed=18.0, grain=4.3),
        ]
        report = self.guard.evaluate_batch(_scaled_list(records), enable_cross_tube_check=True)
        by_id = {d.scaled_boat.boat.boat_id: d for d in report.decisions}
        self.assertTrue(report.tube_health["T4"].drifted)
        self.assertEqual(by_id["d1"].status, "downweighted")
        self.assertAlmostEqual(by_id["d1"].effective_weight, 0.25)
        self.assertEqual(report.downweighted_count, 2)

    def test_inactive_masked_and_missing_target_excluded(self) -> None:
        records = [
            _mk("ok-1", "T1", 1, grain=3.4),
            _mk("empty-1", "T2", 1, grain=None, active=False),
            _mk("no-target", "T3", 1, grain=None, active=True),
        ]
        report = self.guard.evaluate_batch(_scaled_list(records))
        by_id = {d.scaled_boat.boat.boat_id: d for d in report.decisions}
        self.assertEqual(by_id["empty-1"].status, "inactive_masked")
        self.assertEqual(by_id["no-target"].status, "quarantined")
        self.assertEqual(report.inactive_skipped_count, 1)

    def test_order_invariance_of_guard_decisions(self) -> None:
        records = [
            _mk("t1-1", "T1", 1, z2=910.0),
            _mk("t1-2", "T1", 2, z2=912.0),
            _mk("t1-spike", "T1", 3, z2=1065.0),
            _mk("t1-4", "T1", 4, z2=914.0),
            _mk("t2-1", "T2", 1, z2=915.0),
        ]
        rep_a = self.guard.evaluate_batch(_scaled_list(records))
        rep_b = self.guard.evaluate_batch(list(reversed(_scaled_list(records))))
        self.assertEqual(
            [(d.scaled_boat.boat.boat_id, d.status, d.effective_weight) for d in rep_a.decisions],
            [(d.scaled_boat.boat.boat_id, d.status, d.effective_weight) for d in rep_b.decisions],
        )


if __name__ == "__main__":
    unittest.main()
