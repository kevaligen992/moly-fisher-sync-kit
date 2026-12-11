from __future__ import annotations

import unittest

from moly_fisher_sync.fisher_step import FisherStepConfig, FisherStepService, ModelParameters
from moly_fisher_sync.furnace_guard import FurnaceGuardService
from moly_fisher_sync.grain_audit import GrainAuditService, generate_synthetic_boats
from moly_fisher_sync.hydro_scale import HydroScaleService


class TestGrainAudit(unittest.TestCase):
    def setUp(self) -> None:
        self.audit = GrainAuditService()
        self.boats = generate_synthetic_boats(24, recipe_version="r2026.1", window_id="W-AUD", seed=1402)
        scaler = HydroScaleService()
        profile = scaler.fit_profile("r2026.1", self.boats)
        scaled, _ = scaler.transform_records(self.boats, profile)
        self.decisions = FurnaceGuardService().evaluate_batch(scaled, enable_cross_tube_check=False).decisions
        self.init_params = ModelParameters(
            recipe_version="r2026.1",
            step_index=0,
            weights=(0.05, 0.05, 0.05, 0.05, 0.05, 0.05),
            bias=2.6,
        )
        self.step_cfg = FisherStepConfig(
            recipe_version="r2026.1",
            learning_rate=0.25,
            huber_delta=1.0,
            max_grad_norm=2.0,
            l2_regularization=0.001,
        )

    def test_five_mode_parity_verifier_passes_with_zero_drift(self) -> None:
        report = self.audit.verify_five_mode_parity(
            self.decisions,
            initial_params=self.init_params,
            step_config=self.step_cfg,
            micro_batch_size=5,
            seed=2026,
        )
        self.assertTrue(report.passed)
        self.assertEqual(report.max_weight_diff, 0.0)
        self.assertEqual(report.max_bias_diff, 0.0)
        self.assertEqual(report.max_variance_diff, 0.0)
        self.assertEqual(len(set(report.signatures.values())), 1)

    def test_residual_reconciliation_shows_rmse_improvement_after_step(self) -> None:
        stepper = FisherStepService(self.step_cfg)
        stepper.accumulate_micro_batch(self.decisions, self.init_params)
        commit = stepper.commit_step(self.init_params)
        recon = self.audit.reconcile_residuals(
            self.decisions,
            pre_params=self.init_params,
            post_params=commit.updated_params,
        )
        self.assertEqual(recon.included_count, 24)
        self.assertLess(recon.post_rmse_um, recon.pre_rmse_um)
        self.assertLess(recon.delta_rmse_um, 0.0)
        self.assertEqual(set(recon.tube_post_mae_um.keys()), {"T1", "T2", "T3", "T4"})

    def test_empty_decisions_reconciliation_returns_zeroes(self) -> None:
        recon = self.audit.reconcile_residuals((), self.init_params, self.init_params)
        self.assertEqual(recon.included_count, 0)
        self.assertEqual(recon.post_rmse_um, 0.0)
        self.assertEqual(recon.tube_post_mae_um, {})

    def test_throughput_benchmark_reports_positive_metrics_and_bounded_memory(self) -> None:
        bench = self.audit.run_throughput_benchmark(boat_count=120, micro_batch_size=8, seed=1402)
        self.assertEqual(bench.boat_count, 120)
        self.assertEqual(bench.micro_batch_count, 15)
        self.assertGreater(bench.throughput_boats_per_sec, 0.0)
        self.assertGreaterEqual(bench.p95_ms, 0.0)
        self.assertGreater(bench.peak_kb, 0.0)
        self.assertLess(bench.peak_kb, 65536.0)

    def test_synthetic_boat_generator_is_deterministic(self) -> None:
        b1 = generate_synthetic_boats(12, seed=77)
        b2 = generate_synthetic_boats(12, seed=77)
        self.assertEqual(b1, b2)

    def test_reconciliation_serialization_shape(self) -> None:
        recon = self.audit.reconcile_residuals(self.decisions, self.init_params, self.init_params)
        as_dict = recon.to_dict()
        for key in ("pre_mae_um", "post_mae_um", "pre_rmse_um", "post_rmse_um", "tube_post_mae_um"):
            self.assertIn(key, as_dict)


if __name__ == "__main__":
    unittest.main()
