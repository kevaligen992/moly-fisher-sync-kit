from __future__ import annotations

import math
import random
import time
import tracemalloc
from typing import Iterable, Sequence

from moly_fisher_sync.boat_ingest.contracts import VALID_TUBE_IDS, BoatRecord, PushWindowSpec
from moly_fisher_sync.boat_ingest.service import BoatIngestService
from moly_fisher_sync.fisher_step.contracts import FisherStepConfig, ModelParameters
from moly_fisher_sync.fisher_step.service import (
    FisherStepService, merge_gradient_accumulators, predict_fisher_grain,
)
from moly_fisher_sync.furnace_guard.contracts import GuardDecision
from moly_fisher_sync.furnace_guard.service import FurnaceGuardService
from moly_fisher_sync.hydro_scale.service import HydroScaleService
from moly_fisher_sync.tube_reduce.service import TubeReduceService, merge_shard_states
from .contracts import BenchmarkResult, FiveModeParityReport, ResidualReconciliation


def generate_synthetic_boats(
    boat_count: int, recipe_version: str = "r2026.1", window_id: str = "W-SYN",
    window_start_ms: int = 1700000000000, seed: int = 1402,
) -> list[BoatRecord]:
    """Generate deterministic four-tube molybdenum hydrogen reduction boat telemetry."""
    rng = random.Random(seed)
    boats: list[BoatRecord] = []
    for idx in range(boat_count):
        tube_id = VALID_TUBE_IDS[idx % len(VALID_TUBE_IDS)]
        seq = idx // len(VALID_TUBE_IDS) + 1
        z1 = 620.0 + rng.uniform(-18.0, 22.0)
        z2 = 915.0 + rng.uniform(-24.0, 32.0)
        dew = -18.0 + rng.uniform(-9.0, 12.0)
        bed = 18.0 + rng.uniform(-3.0, 5.0)
        push_min = 24.0 + rng.uniform(-2.0, 3.0)
        h2_flow = 42.0 + rng.uniform(-5.0, 6.0)
        grain = (
            3.35 + 0.011 * (z2 - 915.0) + 0.045 * (dew + 18.0) + 0.08 * (bed - 18.0)
            + 0.025 * (push_min - 24.0) - 0.014 * (h2_flow - 42.0) + rng.uniform(-0.08, 0.08)
        )
        boats.append(BoatRecord(
            boat_id=f"{window_id}-{tube_id}-{seq:04d}", tube_id=tube_id, boat_seq=seq,
            push_ts_ms=window_start_ms + (idx * 1200), window_id=window_id,
            recipe_version=recipe_version, features=(z1, z2, dew, bed, push_min, h2_flow),
            fisher_grain_um=round(max(1.0, grain), 4), powder_mass_kg=4.25,
        ))
    return boats


class GrainAuditService:
    """Reconciles pre/post Fisher grain residuals, verifies 5-mode invariance, and benchmarks throughput."""

    def reconcile_residuals(
        self, decisions: Iterable[GuardDecision], pre_params: ModelParameters, post_params: ModelParameters,
    ) -> ResidualReconciliation:
        pre_abs = post_abs = pre_sq = post_sq = total_w = max_post_abs = 0.0
        included = 0
        tube_err: dict[str, float] = {}
        tube_w: dict[str, float] = {}

        for dec in decisions:
            if not dec.is_included or dec.scaled_boat.target_grain_um is None:
                continue
            w, y, feats = dec.effective_weight, dec.scaled_boat.target_grain_um, dec.scaled_boat.scaled_features
            pre_e = predict_fisher_grain(pre_params, feats) - y
            post_e = predict_fisher_grain(post_params, feats) - y
            pre_abs += w * abs(pre_e)
            post_abs += w * abs(post_e)
            pre_sq += w * pre_e * pre_e
            post_sq += w * post_e * post_e
            total_w += w
            included += 1
            max_post_abs = max(max_post_abs, abs(post_e))
            tid = dec.scaled_boat.boat.tube_id
            tube_err[tid] = tube_err.get(tid, 0.0) + (w * abs(post_e))
            tube_w[tid] = tube_w.get(tid, 0.0) + w

        if total_w <= 0.0:
            return ResidualReconciliation(post_params.recipe_version, 0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, {})

        pre_rmse, post_rmse = math.sqrt(pre_sq / total_w), math.sqrt(post_sq / total_w)
        tube_mae = {tid: tube_err[tid] / tube_w[tid] for tid in sorted(tube_err) if tube_w[tid] > 0.0}
        return ResidualReconciliation(
            recipe_version=post_params.recipe_version, included_count=included, total_weight=total_w,
            pre_mae_um=pre_abs / total_w, post_mae_um=post_abs / total_w,
            pre_rmse_um=pre_rmse, post_rmse_um=post_rmse, delta_rmse_um=post_rmse - pre_rmse,
            max_abs_post_residual_um=max_post_abs, tube_post_mae_um=tube_mae,
        )

    def verify_five_mode_parity(
        self, decisions: Sequence[GuardDecision], initial_params: ModelParameters,
        step_config: FisherStepConfig, micro_batch_size: int = 3, seed: int = 1402,
    ) -> FiveModeParityReport:
        reducer = TubeReduceService()
        recipe, dim = step_config.recipe_version, len(initial_params.weights)

        def run_chunked(items: Sequence[GuardDecision], chunk_size: int):
            stepper = FisherStepService(step_config)
            shards = []
            for off in range(0, len(items), chunk_size):
                chunk = items[off : off + chunk_size]
                shards.append(reducer.reduce_shard(chunk, recipe, f"c{off}", dim))
                stepper.accumulate_micro_batch(chunk, initial_params)
            merged = merge_shard_states(shards) if shards else reducer.reduce_shard((), recipe, feature_dim=dim)
            return reducer.finalize_moments(merged), stepper.commit_step(initial_params).updated_params

        def run_sharded(items: Sequence[GuardDecision]):
            by_tube: dict[str, list[GuardDecision]] = {}
            for dec in items:
                by_tube.setdefault(dec.scaled_boat.boat.tube_id, []).append(dec)
            shards, grads = [], []
            for tid in sorted(by_tube):
                shards.append(reducer.reduce_shard(by_tube[tid], recipe, tid, dim))
                w = FisherStepService(step_config)
                w.accumulate_micro_batch(by_tube[tid], initial_params)
                grads.append(w.accumulator)
            moments = reducer.finalize_moments(merge_shard_states(shards))
            commit = FisherStepService(step_config).commit_step(initial_params, merge_gradient_accumulators(grads))
            return moments, commit.updated_params

        shuffled = list(decisions)
        random.Random(seed).shuffle(shuffled)
        mb = max(1, micro_batch_size)
        results = {
            "single": run_chunked(decisions, 1),
            "micro": run_chunked(decisions, mb),
            "full": run_chunked(decisions, max(1, len(decisions))),
            "shuffled": run_chunked(shuffled, mb),
            "sharded": run_sharded(decisions),
        }

        ref_m, ref_p = results["full"]
        max_w = max_b = max_v = 0.0
        sigs: dict[str, str] = {}
        for mode, (m, p) in results.items():
            sigs[mode] = m.reduction_signature
            max_w = max(max_w, *(abs(a - b) for a, b in zip(ref_p.weights, p.weights)))
            max_b = max(max_b, abs(ref_p.bias - p.bias))
            max_v = max(max_v, abs(ref_m.target_variance - m.target_variance),
                        *(abs(a - b) for a, b in zip(ref_m.feature_variances, m.feature_variances)))

        passed = max_w == 0.0 and max_b == 0.0 and max_v == 0.0 and len(set(sigs.values())) == 1
        return FiveModeParityReport(
            ("single", "micro", "full", "shuffled", "sharded"),
            passed, max_w, max_b, max_v, sigs, ref_p.weights, ref_p.bias,
        )

    def run_throughput_benchmark(
        self, boat_count: int = 600, micro_batch_size: int = 8, seed: int = 1402,
    ) -> BenchmarkResult:
        window_start = 1700000000000
        window = PushWindowSpec("W-BENCH", window_start, window_start + max(1800000, boat_count * 2000), "r2026.1", micro_batch_size)
        boats = generate_synthetic_boats(boat_count, window.recipe_version, window.window_id, window_start, seed)
        ingest, scaler, guard = BoatIngestService(), HydroScaleService(), FurnaceGuardService()
        stepper = FisherStepService(FisherStepConfig(recipe_version=window.recipe_version))
        params = ModelParameters(window.recipe_version, 0, (0.18, 0.34, 0.42, 0.25, 0.15, -0.12), 3.45)

        tracemalloc.start()
        t_start = time.perf_counter()
        ingested = ingest.ingest_batch("bench-batch", boats, window)
        profile = scaler.fit_profile(window.recipe_version, ingested.active_records)

        latencies: list[float] = []
        all_decisions: list[GuardDecision] = []
        for mb in ingested.micro_batches:
            t0 = time.perf_counter()
            scaled_mb, _ = scaler.transform_records(mb.records, profile)
            g_rep = guard.evaluate_batch(scaled_mb, enable_cross_tube_check=False)
            stepper.accumulate_micro_batch(g_rep.decisions, params)
            all_decisions.extend(g_rep.decisions)
            latencies.append((time.perf_counter() - t0) * 1000.0)

        commit = stepper.commit_step(params)
        recon = self.reconcile_residuals(all_decisions, params, commit.updated_params)
        elapsed_ms = (time.perf_counter() - t_start) * 1000.0
        _, peak_bytes = tracemalloc.get_traced_memory()
        tracemalloc.stop()

        sorted_lat = sorted(latencies) if latencies else [0.0]
        p95_idx = min(len(sorted_lat) - 1, max(0, int(math.ceil(0.95 * len(sorted_lat))) - 1))
        throughput = (boat_count / (elapsed_ms / 1000.0)) if elapsed_ms > 0 else 0.0
        return BenchmarkResult(
            boat_count, micro_batch_size, len(ingested.micro_batches),
            elapsed_ms, throughput, sorted_lat[p95_idx], peak_bytes / 1024.0, recon.post_rmse_um,
        )
