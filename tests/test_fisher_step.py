from __future__ import annotations

import math
import unittest
from fractions import Fraction

from moly_fisher_sync.boat_ingest.contracts import BoatRecord
from moly_fisher_sync.fisher_step import (
    FisherStepConfig,
    FisherStepService,
    ModelParameters,
    RecipeVersionMismatchError,
    huber_loss_and_grad,
    merge_gradient_accumulators,
    predict_fisher_grain,
)
from moly_fisher_sync.furnace_guard import FurnaceGuardService
from moly_fisher_sync.hydro_scale import HydroScaleService


def _build_decisions(recipe: str = "r2026.1", n: int = 12, target_offset: float = 0.0):
    boats = []
    tubes = ("T1", "T2", "T3", "T4")
    for i in range(n):
        t = tubes[i % 4]
        boats.append(
            BoatRecord(
                boat_id=f"fs-{recipe}-{i:03d}",
                tube_id=t,
                boat_seq=i // 4 + 1,
                push_ts_ms=1700000000000 + i * 1000,
                window_id="W01",
                recipe_version=recipe,
                features=(
                    618.0 + (i % 4) * 5.0,
                    912.0 + (i % 5) * 6.0,
                    -19.0 + (i % 3) * 3.0,
                    17.5 + (i % 4) * 1.2,
                    23.5 + (i % 3) * 1.0,
                    41.0 + (i % 5) * 1.5,
                ),
                fisher_grain_um=3.4 + 0.18 * (i % 5) + target_offset,
            )
        )
    scaler = HydroScaleService()
    profile = scaler.fit_profile(recipe, boats)
    scaled, _ = scaler.transform_records(boats, profile)
    return FurnaceGuardService().evaluate_batch(scaled, enable_cross_tube_check=False).decisions


class TestFisherStep(unittest.TestCase):
    def setUp(self) -> None:
        self.cfg = FisherStepConfig(
            recipe_version="r2026.1",
            learning_rate=0.05,
            huber_delta=0.75,
            max_grad_norm=1.5,
            l2_regularization=0.002,
        )
        self.params = ModelParameters(
            recipe_version="r2026.1",
            step_index=0,
            weights=(0.18, 0.34, 0.42, 0.25, 0.15, -0.12),
            bias=3.45,
        )
        self.decisions = _build_decisions("r2026.1", 12)

    def test_micro_batch_accumulation_equals_full_batch_bit_for_bit(self) -> None:
        full_svc = FisherStepService(self.cfg)
        full_svc.accumulate_micro_batch(self.decisions, self.params)
        full_res = full_svc.commit_step(self.params)

        micro_svc = FisherStepService(self.cfg)
        for i in range(0, len(self.decisions), 3):
            micro_svc.accumulate_micro_batch(self.decisions[i : i + 3], self.params)
        micro_res = micro_svc.commit_step(self.params)

        single_svc = FisherStepService(self.cfg)
        for dec in self.decisions:
            single_svc.accumulate_micro_batch([dec], self.params)
        single_res = single_svc.commit_step(self.params)

        self.assertEqual(full_res.updated_params.weights, micro_res.updated_params.weights)
        self.assertEqual(full_res.updated_params.bias, micro_res.updated_params.bias)
        self.assertEqual(full_res.updated_params.weights, single_res.updated_params.weights)
        self.assertEqual(full_res.updated_params.bias, single_res.updated_params.bias)

    def test_recipe_upgrade_clears_buffer_and_blocks_cross_version_mixing(self) -> None:
        svc = FisherStepService(self.cfg)
        svc.accumulate_micro_batch(self.decisions[:4], self.params)
        self.assertEqual(svc.accumulator.sample_count, 4)

        v2_params = ModelParameters("r2026.2", 0, self.params.weights, self.params.bias)
        v2_decisions = _build_decisions("r2026.2", 4)
        with self.assertRaises(RecipeVersionMismatchError):
            svc.accumulate_micro_batch(v2_decisions, v2_params, reset_on_version_change=False)

        cleared = svc.switch_recipe(FisherStepConfig(recipe_version="r2026.2"))
        self.assertEqual(cleared.sample_count, 0)
        self.assertEqual(cleared.weight_sum, Fraction(0))
        self.assertEqual(cleared.recipe_version, "r2026.2")

        svc.accumulate_micro_batch(v2_decisions, v2_params)
        fresh = FisherStepService(FisherStepConfig(recipe_version="r2026.2"))
        fresh.accumulate_micro_batch(v2_decisions, v2_params)
        self.assertEqual(
            svc.commit_step(v2_params).updated_params,
            fresh.commit_step(v2_params).updated_params,
        )

    def test_gradient_norm_clipping_bounds_large_residual_update(self) -> None:
        tight_cfg = FisherStepConfig(
            recipe_version="r2026.1",
            learning_rate=0.05,
            huber_delta=5.0,
            max_grad_norm=0.4,
            l2_regularization=0.0,
        )
        extreme_decs = _build_decisions("r2026.1", 8, target_offset=12.0)
        svc = FisherStepService(tight_cfg)
        svc.accumulate_micro_batch(extreme_decs, self.params)
        res = svc.commit_step(self.params)
        self.assertTrue(res.was_clipped)
        self.assertGreater(res.raw_grad_norm, 0.4)
        self.assertAlmostEqual(res.clipped_grad_norm, 0.4, places=12)
        self.assertTrue(all(math.isfinite(w) for w in res.updated_params.weights))

    def test_distributed_tube_accumulator_merge_matches_central_step(self) -> None:
        workers = []
        for i in range(0, len(self.decisions), 4):
            w = FisherStepService(self.cfg)
            w.accumulate_micro_batch(self.decisions[i : i + 4], self.params)
            workers.append(w.accumulator)
        merged = merge_gradient_accumulators(workers)
        merged_res = FisherStepService(self.cfg).commit_step(self.params, external_accumulator=merged)

        central = FisherStepService(self.cfg)
        central.accumulate_micro_batch(self.decisions, self.params)
        central_res = central.commit_step(self.params)
        self.assertEqual(merged_res.updated_params, central_res.updated_params)

    def test_huber_loss_and_grad_quadratic_and_linear_regimes(self) -> None:
        delta = Fraction(3, 4)
        l_in, g_in = huber_loss_and_grad(Fraction(1, 2), delta)
        self.assertEqual(l_in, Fraction(1, 8))
        self.assertEqual(g_in, Fraction(1, 2))

        l_out, g_out = huber_loss_and_grad(Fraction(-2), delta)
        self.assertEqual(g_out, -delta)
        self.assertGreater(l_out, Fraction(0))

    def test_empty_commit_keeps_parameters_unchanged(self) -> None:
        svc = FisherStepService(self.cfg)
        res = svc.commit_step(self.params)
        self.assertEqual(res.updated_params, self.params)
        self.assertEqual(res.effective_sample_count, 0)
        pred = predict_fisher_grain(self.params, (0.0, 0.0, 0.0, 0.0, 0.0, 0.0))
        self.assertAlmostEqual(pred, self.params.bias, places=12)


if __name__ == "__main__":
    unittest.main()
