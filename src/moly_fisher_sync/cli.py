from __future__ import annotations

import argparse
import json
import math
from typing import Any, Sequence

from .boat_ingest.contracts import BoatRecord
from .fisher_step.contracts import FisherStepConfig, ModelParameters, RecipeVersionMismatchError
from .fisher_step.service import FisherStepService
from .furnace_guard.service import FurnaceGuardService
from .grain_audit.service import GrainAuditService, generate_synthetic_boats
from .http_api import create_http_server
from .hydro_scale.service import HydroScaleService, safe_channel_mean_std
from .pipeline import FurnaceSyncPipeline
from .powder_ledger.contracts import OptimisticLockError
from .tube_reduce.service import exact_shifted_mean_variance


def run_demo() -> dict[str, Any]:
    pipeline = FurnaceSyncPipeline(db_path=":memory:")
    try:
        window_start = 1700000000000
        boats = generate_synthetic_boats(24, "r2026.1", "W-DEMO-01", window_start, seed=1402)
        coarse_boat = BoatRecord(
            "W-DEMO-01-T4-0099", "T4", 99, window_start + 120000, "W-DEMO-01", "r2026.1",
            (660.0, 985.0, 8.5, 28.0, 26.0, 38.0), 7.8, powder_mass_kg=5.1,
        )
        result = pipeline.process_batch({
            "batch_id": "demo-batch-001", "recipe_version": "r2026.1",
            "window_id": "W-DEMO-01", "window_start_ms": window_start,
            "window_end_ms": window_start + 1800000, "micro_batch_size": 4,
            "boats": [b.to_dict() for b in (*boats, coarse_boat)],
        })
        snapshots = pipeline.get_snapshots(recipe_version="r2026.1", limit=5)
        return {
            "command": "demo", "health": pipeline.health_status(),
            "batch_result": {
                "batch_id": result["receipt"]["batch_id"],
                "checkpoint_step": result["checkpoint"]["step_index"],
                "lock_version": result["checkpoint"]["lock_version"],
                "guard_summary": result["guard_summary"],
                "reconciliation": result["reconciliation"],
                "reduction_signature": result["moments"]["reduction_signature"],
            },
            "snapshot_count": snapshots["count"],
        }
    finally:
        pipeline.close()


def run_bench(boats: int, micro_size: int, seed: int = 1402) -> dict[str, Any]:
    bench = GrainAuditService().run_throughput_benchmark(boats, micro_size, seed)
    return {"command": "bench", **bench.to_dict()}


def run_fault_replay() -> dict[str, Any]:
    checks: dict[str, dict[str, Any]] = {}
    window_start = 1700000000000
    boats = generate_synthetic_boats(20, "r2026.1", "W-PAR", window_start)
    scaler, guard = HydroScaleService(), FurnaceGuardService()
    profile = scaler.fit_profile("r2026.1", boats)
    scaled, _ = scaler.transform_records(boats, profile)
    guard_rep = guard.evaluate_batch(scaled, enable_cross_tube_check=False)
    init_params = ModelParameters("r2026.1", 0, (0.18, 0.34, 0.42, 0.25, 0.15, -0.12), 3.45)

    parity = GrainAuditService().verify_five_mode_parity(
        guard_rep.decisions, init_params, FisherStepConfig("r2026.1"), micro_batch_size=3,
    )
    checks["five_mode_parity"] = parity.to_dict()

    exact_mean, exact_var = exact_shifted_mean_variance([1e9 + 1.0, 1e9 + 2.0, 1e9 + 3.0, 1e9 + 4.0])
    checks["offset_1e9_cancellation"] = {
        "passed": abs(exact_var - 1.25) < 1e-12 and abs(exact_mean - (1e9 + 2.5)) < 1e-9,
        "mean": exact_mean, "variance": exact_var, "expected_variance": 1.25,
    }

    hi_m, hi_s, hi_zv = safe_channel_mean_std([1e120, 2e120, 3e120])
    lo_m, lo_s, lo_zv = safe_channel_mean_std([1e-120, 2e-120, 3e-120])
    _, zv_s, zv_flag = safe_channel_mean_std([-18.0, -18.0, -18.0])
    checks["extreme_scales_and_zero_variance"] = {
        "passed": (math.isfinite(hi_m) and math.isfinite(hi_s) and hi_s > 0.0 and not hi_zv
                   and math.isfinite(lo_m) and lo_s > 0.0 and not lo_zv and zv_flag and zv_s == 1.0),
        "hi_std_finite": math.isfinite(hi_s), "lo_std_positive": lo_s > 0.0, "zero_variance_flagged": zv_flag,
    }

    clean_boats = boats[:8]
    padded = list(clean_boats) + [
        BoatRecord("empty-01", "T1", 99, window_start + 5000, "W-PAR", "r2026.1", (-999.0, 99999.0, float("nan"), 0.0, 0.0, 0.0), None, 0.0, True, False, 0.0, False),
        BoatRecord("pad-01", "T2", 100, window_start + 6000, "W-PAR", "r2026.1", (0.0,) * 6, None, 0.0, True, True, 0.0, False),
    ]
    prof_clean, prof_noisy = scaler.fit_profile("r2026.1", clean_boats), scaler.fit_profile("r2026.1", padded)
    checks["padding_empty_sentinel_mask"] = {
        "passed": prof_clean.means == prof_noisy.means and prof_clean.stds == prof_noisy.stds,
        "clean_valid_counts": list(prof_clean.valid_counts), "masked_valid_counts": list(prof_noisy.valid_counts),
    }

    stepper = FisherStepService(FisherStepConfig("r2026.1"))
    stepper.accumulate_micro_batch(guard_rep.decisions[:4], init_params)
    mixed_rejected = False
    try:
        stepper.accumulate_micro_batch(guard_rep.decisions[:2], ModelParameters("r2026.2", 0, init_params.weights, init_params.bias))
    except RecipeVersionMismatchError:
        mixed_rejected = True
    reset_st = stepper.switch_recipe(FisherStepConfig("r2026.2"))
    checks["recipe_version_isolation"] = {
        "passed": mixed_rejected and reset_st.sample_count == 0 and reset_st.weight_sum == 0,
        "mixed_rejected": mixed_rejected, "buffer_cleared_on_upgrade": reset_st.sample_count == 0,
    }

    spike_boat = BoatRecord("spike-T1", "T1", 90, window_start + 7000, "W-PAR", "r2026.1", (630.0, 1490.0, -15.0, 18.0, 24.0, 42.0), 4.1)
    coarse_boat = BoatRecord("coarse-T2", "T2", 91, window_start + 8000, "W-PAR", "r2026.1", (655.0, 980.0, 9.0, 29.0, 26.0, 39.0), 8.2)
    sc_tail, _ = scaler.transform_records([*clean_boats, spike_boat, coarse_boat], prof_clean)
    by_id = {d.scaled_boat.boat.boat_id: d for d in guard.evaluate_batch(sc_tail, True).decisions}
    checks["coarse_tail_vs_spike"] = {
        "passed": (by_id["spike-T1"].status == "quarantined" and by_id["spike-T1"].effective_weight == 0.0
                   and by_id["coarse-T2"].status == "coarse_high_dewpoint" and by_id["coarse-T2"].effective_weight == 1.0),
        "spike_status": by_id["spike-T1"].status, "coarse_status": by_id["coarse-T2"].status,
    }

    pipeline = FurnaceSyncPipeline(db_path=":memory:")
    try:
        r1 = pipeline.process_batch({"batch_id": "rb-01", "recipe_version": "r2026.1", "window_id": "W1", "window_start_ms": window_start, "window_end_ms": window_start + 1800000, "boats": [b.to_dict() for b in boats[:6]]})
        pipeline.process_batch({"batch_id": "rb-02", "recipe_version": "r2026.1", "window_id": "W2", "window_start_ms": window_start, "window_end_ms": window_start + 1800000, "boats": [b.to_dict() for b in boats[6:12]]})
        lock_caught = False
        try:
            pipeline.rollback_batch("rb-02", "stale_lock_test", expected_lock_version=0)
        except OptimisticLockError:
            lock_caught = True
        rb = pipeline.rollback_batch("rb-02", "late_contaminated_shard", expected_lock_version=2)
        # Clean-run reference: a fresh pipeline that only trains on the surviving batch rb-01.
        clean_pipeline = FurnaceSyncPipeline(db_path=":memory:")
        try:
            clean_r1 = clean_pipeline.process_batch({"batch_id": "rb-01", "recipe_version": "r2026.1", "window_id": "W1", "window_start_ms": window_start, "window_end_ms": window_start + 1800000, "boats": [b.to_dict() for b in boats[:6]]})
        finally:
            clean_pipeline.close()
        restored = (
            rb["checkpoint"]["weights"] == clean_r1["checkpoint"]["weights"]
            and rb["checkpoint"]["bias"] == clean_r1["checkpoint"]["bias"]
        )
        voucher_ok = bool(rb["verification"]["verified"])
        # A second (timeout-retry) rollback must be idempotent rather than raise a conflict.
        rb_retry = pipeline.rollback_batch("rb-02", "late_contaminated_shard")
        retry_ok = bool(rb_retry["idempotent_replay"]) and rb_retry["checkpoint"]["weights"] == rb["checkpoint"]["weights"]
        checks["late_shard_retraction_rollback"] = {
            "passed": lock_caught and restored and voucher_ok and retry_ok,
            "lock_conflict_caught": lock_caught, "restored_checkpoint_exact": restored,
            "clean_run_voucher_verified": voucher_ok, "retry_idempotent": retry_ok,
        }
    finally:
        pipeline.close()

    return {"command": "fault-replay", "all_passed": all(bool(v.get("passed")) for v in checks.values()), "checks": checks}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="moly_fisher_sync", description="Four-tube molybdenum hydrogen reduction micro-batch gradient sync CLI")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("demo", help="Run end-to-end four-tube furnace demonstration batch")
    p_bench = sub.add_parser("bench", help="Run throughput, P95 latency, and tracemalloc memory benchmark")
    p_bench.add_argument("--boats", type=int, default=600)
    p_bench.add_argument("--micro-size", type=int, default=8)
    p_bench.add_argument("--seed", type=int, default=1402)
    sub.add_parser("fault-replay", help="Replay numerical invariance and fault isolation scenarios")
    p_serve = sub.add_parser("serve", help="Start HTTP API server")
    p_serve.add_argument("--host", type=str, default="0.0.0.0")
    p_serve.add_argument("--port", type=int, default=8080)
    p_serve.add_argument("--db", type=str, default=":memory:")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "demo":
        print(json.dumps(run_demo(), ensure_ascii=False, indent=2))
        return 0
    if args.command == "bench":
        print(json.dumps(run_bench(args.boats, args.micro_size, args.seed), ensure_ascii=False, indent=2))
        return 0
    if args.command == "fault-replay":
        rep = run_fault_replay()
        print(json.dumps(rep, ensure_ascii=False, indent=2))
        return 0 if rep["all_passed"] else 1
    if args.command == "serve":
        pipeline = FurnaceSyncPipeline(db_path=args.db)
        server = create_http_server(pipeline, host=args.host, port=args.port)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            server.server_close()
            pipeline.close()
        return 0
    return 1
