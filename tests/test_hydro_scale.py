from __future__ import annotations

import math
import unittest

from moly_fisher_sync.boat_ingest.contracts import BoatRecord
from moly_fisher_sync.hydro_scale import (
    HydroScaleService,
    is_sentinel_value,
    safe_channel_mean_std,
    safe_l2_norm,
)


def _boat(
    boat_id: str,
    features: tuple[float | None, ...],
    grain: float | None = 3.5,
    recipe: str = "r2026.1",
    active: bool = True,
) -> BoatRecord:
    return BoatRecord(
        boat_id=boat_id,
        tube_id="T1",
        boat_seq=1,
        push_ts_ms=1700000100000,
        window_id="W01",
        recipe_version=recipe,
        features=features,
        fisher_grain_um=grain,
        powder_mass_kg=4.2 if active else 0.0,
        is_empty_boat=not active,
        is_padding=False,
        sample_weight=1.0 if active else 0.0,
        active_mask=active,
    )


class TestHydroScale(unittest.TestCase):
    def setUp(self) -> None:
        self.svc = HydroScaleService()

    def test_extreme_large_and_small_scales_no_overflow_or_underflow(self) -> None:
        hi_mean, hi_std, hi_zv = safe_channel_mean_std([1e120, 2e120, 3e120])
        self.assertTrue(math.isfinite(hi_mean))
        self.assertTrue(math.isfinite(hi_std))
        self.assertFalse(hi_zv)
        self.assertAlmostEqual(hi_mean / 1e120, 2.0, places=12)
        self.assertAlmostEqual(hi_std / 1e120, math.sqrt(2.0 / 3.0), places=12)

        lo_mean, lo_std, lo_zv = safe_channel_mean_std([1e-120, 2e-120, 3e-120])
        self.assertTrue(math.isfinite(lo_mean))
        self.assertGreater(lo_std, 0.0)
        self.assertFalse(lo_zv)
        self.assertAlmostEqual(lo_mean / 1e-120, 2.0, places=12)
        self.assertAlmostEqual(lo_std / 1e-120, math.sqrt(2.0 / 3.0), places=12)

        norm_hi = safe_l2_norm([3e120, 4e120])
        norm_lo = safe_l2_norm([3e-120, 4e-120])
        self.assertAlmostEqual(norm_hi / 1e120, 5.0, places=12)
        self.assertAlmostEqual(norm_lo / 1e-120, 5.0, places=12)

    def test_zero_variance_channel_avoids_division_by_zero(self) -> None:
        records = [
            _boat("b1", (610.0, 910.0, -18.0, 18.0, 24.0, 40.0)),
            _boat("b2", (630.0, 920.0, -18.0, 20.0, 24.0, 44.0)),
        ]
        profile = self.svc.fit_profile("r2026.1", records)
        self.assertTrue(profile.zero_variance_mask[2])
        self.assertTrue(profile.zero_variance_mask[4])
        scaled, summary = self.svc.transform_records(records, profile)
        self.assertIn("hydrogen_dewpoint_c", summary.zero_variance_channels)
        for item in scaled:
            self.assertEqual(item.scaled_features[2], 0.0)
            self.assertEqual(item.scaled_features[4], 0.0)
            self.assertTrue(all(math.isfinite(v) for v in item.scaled_features))

    def test_missing_sentinels_isolated_from_stats_and_outputs(self) -> None:
        clean = [
            _boat("c1", (600.0, 900.0, -20.0, 16.0, 22.0, 38.0), grain=3.2),
            _boat("c2", (640.0, 940.0, -16.0, 20.0, 26.0, 46.0), grain=3.8),
        ]
        with_sentinels = clean + [
            _boat("s1", (-999.0, float("nan"), None, 99999.0, float("inf"), -9999.0), grain=-999.0),
        ]
        prof_clean = self.svc.fit_profile("r2026.1", clean)
        prof_dirty = self.svc.fit_profile("r2026.1", with_sentinels)
        self.assertEqual(prof_clean.means, prof_dirty.means)
        self.assertEqual(prof_clean.stds, prof_dirty.stds)

        scaled, summary = self.svc.transform_records(with_sentinels, prof_dirty)
        self.assertEqual(summary.sentinel_cell_count, 7)
        self.assertFalse(scaled[2].has_valid_target)
        self.assertFalse(scaled[2].is_trainable)
        self.assertEqual(scaled[2].scaled_features, (0.0, 0.0, 0.0, 0.0, 0.0, 0.0))

    def test_inactive_empty_boats_ignored_during_profile_fit(self) -> None:
        active_only = [
            _boat("a1", (610.0, 910.0, -20.0, 17.0, 23.0, 40.0)),
            _boat("a2", (630.0, 930.0, -16.0, 19.0, 25.0, 44.0)),
        ]
        with_empty = active_only + [
            _boat("e1", (0.0, 0.0, 0.0, 0.0, 0.0, 0.0), grain=None, active=False),
        ]
        p1 = self.svc.fit_profile("r2026.1", active_only)
        p2 = self.svc.fit_profile("r2026.1", with_empty)
        self.assertEqual(p1.means, p2.means)
        self.assertEqual(p1.stds, p2.stds)

    def test_recipe_version_isolation_between_profiles(self) -> None:
        r1 = [_boat("v1", (600.0, 900.0, -20.0, 16.0, 22.0, 40.0), recipe="r2026.1")]
        r2 = [_boat("v2", (700.0, 980.0, 5.0, 26.0, 28.0, 35.0), recipe="r2026.2")]
        p1 = self.svc.fit_profile("r2026.1", r1)
        p2 = self.svc.fit_profile("r2026.2", r2)
        self.assertNotEqual(p1.means, p2.means)
        with self.assertRaises(ValueError):
            self.svc.transform_records(r2, p1)

    def test_sentinel_predicate_covers_none_nan_inf_and_markers(self) -> None:
        self.assertTrue(is_sentinel_value(None))
        self.assertTrue(is_sentinel_value(float("nan")))
        self.assertTrue(is_sentinel_value(float("inf")))
        self.assertTrue(is_sentinel_value(-999.0))
        self.assertFalse(is_sentinel_value(-18.5))


if __name__ == "__main__":
    unittest.main()
