from __future__ import annotations

import random
import unittest

from moly_fisher_sync.boat_ingest.contracts import BoatRecord
from moly_fisher_sync.furnace_guard import FurnaceGuardService
from moly_fisher_sync.hydro_scale import HydroScaleService
from moly_fisher_sync.tube_reduce import (
    TubeReduceService,
    exact_shifted_mean_variance,
    merge_shard_states,
)


def _sample_decisions(n: int = 16):
    boats: list[BoatRecord] = []
    tubes = ("T1", "T2", "T3", "T4")
    for idx in range(n):
        t = tubes[idx % 4]
        boats.append(
            BoatRecord(
                boat_id=f"b-{t}-{idx:03d}",
                tube_id=t,
                boat_seq=idx // 4 + 1,
                push_ts_ms=1700000000000 + idx * 1000,
                window_id="W01",
                recipe_version="r2026.1",
                features=(
                    615.0 + (idx % 5) * 4.5,
                    910.0 + (idx % 4) * 7.25,
                    -20.0 + (idx % 6) * 2.1,
                    17.0 + (idx % 3) * 1.5,
                    23.0 + (idx % 4) * 0.75,
                    40.0 + (idx % 5) * 1.2,
                ),
                fisher_grain_um=3.1 + 0.13 * (idx % 7),
                sample_weight=1.0 + 0.25 * (idx % 3),
            )
        )
    scaler = HydroScaleService()
    profile = scaler.fit_profile("r2026.1", boats)
    scaled, _ = scaler.transform_records(boats, profile)
    guard = FurnaceGuardService()
    return guard.evaluate_batch(scaled, enable_cross_tube_check=False).decisions


class TestTubeReduce(unittest.TestCase):
    def setUp(self) -> None:
        self.reducer = TubeReduceService()
        self.decisions = _sample_decisions(16)

    def test_1e9_offset_catastrophic_cancellation_avoided(self) -> None:
        values = [1e9 + 1.0, 1e9 + 2.0, 1e9 + 3.0, 1e9 + 4.0]
        mean, var = exact_shifted_mean_variance(values)
        self.assertAlmostEqual(mean, 1e9 + 2.5, places=9)
        self.assertAlmostEqual(var, 1.25, places=12)

        fine_vals = [1e9 + 0.25, 1e9 + 0.5, 1e9 + 0.75]
        _, fine_var = exact_shifted_mean_variance(fine_vals)
        self.assertAlmostEqual(fine_var, 1.0 / 24.0, places=14)

    def test_five_partition_topologies_bit_identical(self) -> None:
        full_state = self.reducer.reduce_shard(self.decisions, "r2026.1", "full")
        full_m = self.reducer.finalize_moments(full_state)

        single_shards = [
            self.reducer.reduce_shard([d], "r2026.1", f"s{i}")
            for i, d in enumerate(self.decisions)
        ]
        single_m = self.reducer.finalize_moments(merge_shard_states(single_shards))

        micro_shards = [
            self.reducer.reduce_shard(self.decisions[i : i + 3], "r2026.1", f"m{i}")
            for i in range(0, len(self.decisions), 3)
        ]
        micro_m = self.reducer.finalize_moments(merge_shard_states(micro_shards))

        shuffled = list(self.decisions)
        random.Random(99).shuffle(shuffled)
        shuf_m = self.reducer.finalize_moments(
            self.reducer.reduce_shard(shuffled, "r2026.1", "shuf")
        )

        tube_m = self.reducer.reduce_by_tube_shards(self.decisions, "r2026.1")

        for mode_m in (single_m, micro_m, shuf_m, tube_m):
            self.assertEqual(full_m.reduction_signature, mode_m.reduction_signature)
            self.assertEqual(full_m.target_mean, mode_m.target_mean)
            self.assertEqual(full_m.target_variance, mode_m.target_variance)
            self.assertEqual(full_m.feature_means, mode_m.feature_means)
            self.assertEqual(full_m.feature_variances, mode_m.feature_variances)

    def test_shard_merge_commutativity_and_associativity(self) -> None:
        s1 = self.reducer.reduce_shard(self.decisions[:5], "r2026.1", "a")
        s2 = self.reducer.reduce_shard(self.decisions[5:11], "r2026.1", "b")
        s3 = self.reducer.reduce_shard(self.decisions[11:], "r2026.1", "c")

        m_abc = self.reducer.finalize_moments(merge_shard_states([s1, s2, s3]))
        m_cba = self.reducer.finalize_moments(merge_shard_states([s3, s2, s1]))
        m_nested = self.reducer.finalize_moments(
            merge_shard_states([merge_shard_states([s2, s3]), s1])
        )
        self.assertEqual(m_abc.reduction_signature, m_cba.reduction_signature)
        self.assertEqual(m_abc.reduction_signature, m_nested.reduction_signature)

    def test_empty_decisions_produce_zero_moments(self) -> None:
        st = self.reducer.reduce_shard((), "r2026.1", "empty")
        m = self.reducer.finalize_moments(st)
        self.assertEqual(m.included_count, 0)
        self.assertEqual(m.total_weight, 0.0)
        self.assertEqual(m.target_variance, 0.0)

    def test_cross_recipe_shard_merge_rejected(self) -> None:
        s1 = self.reducer.reduce_shard(self.decisions[:4], "r2026.1", "a")
        s2 = self.reducer.reduce_shard((), "r2026.2", "b")
        with self.assertRaises(ValueError):
            merge_shard_states([s1, s2])

    def test_weighted_variance_matches_exact_analytic_value(self) -> None:
        mean, var = exact_shifted_mean_variance([2.0, 6.0], weights=[1.0, 3.0])
        self.assertAlmostEqual(mean, 5.0, places=12)
        self.assertAlmostEqual(var, 3.0, places=12)


if __name__ == "__main__":
    unittest.main()
