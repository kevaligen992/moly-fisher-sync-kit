from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .boat_ingest.contracts import FEATURE_NAMES, PushWindowSpec
from .boat_ingest.service import BoatIngestService
from .fisher_step.contracts import FisherStepConfig, ModelParameters
from .fisher_step.service import FisherStepService
from .furnace_guard.contracts import GuardPolicy
from .furnace_guard.service import FurnaceGuardService
from .grain_audit.service import GrainAuditService
from .hydro_scale.contracts import DEFAULT_SENTINELS, RecipeScalerProfile
from .hydro_scale.service import HydroScaleService
from .powder_ledger.contracts import IdempotencyConflictError, LedgerNotFoundError
from .powder_ledger.service import PowderLedgerService
from .tube_reduce.service import TubeReduceService

DEFAULT_FURNACE_PROFILE: dict[str, Any] = {
    "furnace_id": "MOLY-4T-02", "tube_ids": ["T1", "T2", "T3", "T4"],
    "push_window_ms": 1800000, "default_micro_batch_size": 8,
    "feature_names": list(FEATURE_NAMES), "default_recipe_version": "r2026.1",
    "initial_weights": [0.18, 0.34, 0.42, 0.25, 0.15, -0.12], "initial_bias": 3.45,
    "learning_rate": 0.04, "huber_delta": 0.75, "max_grad_norm": 1.5, "l2_regularization": 0.002,
}


def load_default_configs(config_dir: Path | None = None) -> tuple[dict[str, Any], dict[str, Any]]:
    base = config_dir or (Path(__file__).resolve().parents[2] / "config")
    p_path, b_path = base / "furnace_profile.json", base / "hydrogen_bounds.json"
    profile = json.loads(p_path.read_text(encoding="utf-8")) if p_path.is_file() else dict(DEFAULT_FURNACE_PROFILE)
    bounds = json.loads(b_path.read_text(encoding="utf-8")) if b_path.is_file() else {}
    return profile, bounds


class FurnaceSyncPipeline:
    """End-to-end orchestrator for four-tube molybdenum reduction micro-batch training and ledger sync."""

    def __init__(self, db_path: str = ":memory:", config_dir: Path | None = None) -> None:
        self.profile_cfg, self.bounds_cfg = load_default_configs(config_dir)
        self.ingest = BoatIngestService()
        self.scaler = HydroScaleService(sentinels=self.bounds_cfg.get("sentinels", list(DEFAULT_SENTINELS)))
        self.guard = FurnaceGuardService(policy=GuardPolicy.from_dict(self.bounds_cfg) if self.bounds_cfg else None)
        self.reducer = TubeReduceService()
        self.audit = GrainAuditService()
        self.ledger = PowderLedgerService(db_path=db_path)

        default_ver = str(self.profile_cfg["default_recipe_version"])
        self.stepper = FisherStepService(self._build_step_config(default_ver, self.profile_cfg))
        self.register_recipe(default_ver, self.profile_cfg, set_active=True)

    def close(self) -> None:
        self.ledger.close()

    def _build_step_config(self, recipe_version: str, cfg: dict[str, Any]) -> FisherStepConfig:
        weights = cfg.get("initial_weights", DEFAULT_FURNACE_PROFILE["initial_weights"])
        return FisherStepConfig(
            recipe_version=recipe_version, learning_rate=float(cfg.get("learning_rate", 0.04)),
            huber_delta=float(cfg.get("huber_delta", 0.75)), max_grad_norm=float(cfg.get("max_grad_norm", 1.5)),
            l2_regularization=float(cfg.get("l2_regularization", 0.002)), feature_dim=len(weights),
        )

    def _initial_params_for_recipe(self, recipe_version: str, cfg: dict[str, Any]) -> ModelParameters:
        weights = tuple(float(w) for w in cfg.get("initial_weights", DEFAULT_FURNACE_PROFILE["initial_weights"]))
        return ModelParameters(recipe_version, 0, weights, float(cfg.get("initial_bias", 3.45)))

    def register_recipe(
        self, recipe_version: str, overrides: dict[str, Any] | None = None, set_active: bool = True,
    ) -> dict[str, Any]:
        merged = dict(self.profile_cfg)
        if overrides:
            merged.update(overrides)
        merged["recipe_version"] = recipe_version
        record, created = self.ledger.register_recipe(recipe_version, merged, set_active=set_active)
        if "feature_means" in merged and "feature_stds" in merged:
            self.scaler.build_fixed_profile(recipe_version, merged["feature_means"], merged["feature_stds"])
        if set_active:
            self.stepper.switch_recipe(self._build_step_config(recipe_version, merged))
        return {"created": created, "recipe": record.to_dict(), "buffer_reset_count": self.stepper.accumulator.reset_count}

    def _resolve_current_params(self, recipe_version: str, recipe_cfg: dict[str, Any]) -> ModelParameters:
        latest = self.ledger.get_latest_checkpoint(recipe_version=recipe_version)
        if latest is None:
            return self._initial_params_for_recipe(recipe_version, recipe_cfg)
        return ModelParameters(latest.recipe_version, latest.step_index, latest.weights, latest.bias)

    def _resolve_scaler_profile(
        self, recipe_version: str, recipe_cfg: dict[str, Any], active_records,
    ) -> RecipeScalerProfile:
        existing = self.scaler.get_profile(recipe_version)
        if existing is not None:
            return existing
        if "feature_means" in recipe_cfg and "feature_stds" in recipe_cfg:
            return self.scaler.build_fixed_profile(recipe_version, recipe_cfg["feature_means"], recipe_cfg["feature_stds"])
        return self.scaler.fit_profile(recipe_version, active_records)

    def _execute_numerical_step(
        self, batch_id: str, payload: dict[str, Any], recipe_cfg: dict[str, Any], current_params: ModelParameters,
    ):
        recipe_version = str(payload["recipe_version"])
        window = PushWindowSpec(
            str(payload["window_id"]), int(payload["window_start_ms"]), int(payload["window_end_ms"]),
            recipe_version, int(payload.get("micro_batch_size", recipe_cfg.get("default_micro_batch_size", 8))),
        )
        ingested = self.ingest.ingest_batch(
            batch_id, payload.get("boats", []), window, bool(payload.get("pad_tail_micro_batch", False)),
        )
        profile = self._resolve_scaler_profile(recipe_version, recipe_cfg, ingested.active_records)
        scaled_all, scale_summary = self.scaler.transform_records(ingested.all_records, profile)
        guard_report = self.guard.evaluate_batch(scaled_all, enable_cross_tube_check=True)
        moments = self.reducer.reduce_by_tube_shards(guard_report.decisions, recipe_version, len(current_params.weights))

        step_cfg = self._build_step_config(recipe_version, recipe_cfg)
        buffer_reset = False
        if self.stepper.config.recipe_version != recipe_version:
            self.stepper.switch_recipe(step_cfg)
            buffer_reset = True
        else:
            self.stepper.config = step_cfg

        decisions = guard_report.decisions
        for off in range(0, len(decisions), window.micro_batch_size):
            _, reset_now = self.stepper.accumulate_micro_batch(decisions[off : off + window.micro_batch_size], current_params)
            buffer_reset = buffer_reset or reset_now

        commit_res = self.stepper.commit_step(current_params, buffer_reset_triggered=buffer_reset)
        recon = self.audit.reconcile_residuals(decisions, current_params, commit_res.updated_params)
        return ingested, scale_summary, guard_report, moments, commit_res, recon

    def process_batch(self, payload: dict[str, Any]) -> dict[str, Any]:
        for key in ("batch_id", "recipe_version", "window_id", "window_start_ms", "window_end_ms", "boats"):
            if key not in payload:
                raise ValueError(f"Missing required field: {key}")

        batch_id, recipe_version = str(payload["batch_id"]), str(payload["recipe_version"])
        recipe_rec = self.ledger.get_recipe(recipe_version)
        current_params = self._resolve_current_params(recipe_version, recipe_rec.config)
        ingested, scale_summary, guard_report, moments, commit_res, recon = self._execute_numerical_step(
            batch_id, payload, recipe_rec.config, current_params,
        )

        existing = self.ledger.get_batch_receipt(batch_id)
        if existing is not None:
            if existing.payload_digest != ingested.payload_digest:
                raise IdempotencyConflictError(f"Batch {batch_id} already exists with a different payload digest")
            ckpt = self.ledger.get_latest_checkpoint(recipe_version=recipe_version)
            return {
                "idempotent_replay": True, "receipt": existing.to_dict(),
                "checkpoint": ckpt.to_dict() if ckpt else None, "moments": moments.to_dict(),
                "guard_summary": guard_report.to_summary(), "reconciliation": recon.to_dict(),
                "metadata": {"replay_source": "powder_ledger"},
            }

        audit_summary = {
            "guard": guard_report.to_summary(), "reconciliation": recon.to_dict(),
            "reduction_signature": moments.reduction_signature,
            "sentinel_cell_count": scale_summary.sentinel_cell_count,
            "clipped_out_count": ingested.clipped_out_count, "empty_boat_count": ingested.empty_boat_count,
            "padding_slot_count": ingested.padding_slot_count, "was_clipped": commit_res.was_clipped,
        }
        expected_lv = payload.get("expected_lock_version")
        ckpt, receipt, created = self.ledger.commit_batch_checkpoint(
            batch_id, recipe_version, ingested.window.window_id, ingested.payload_digest, dict(payload),
            commit_res.updated_params.step_index, commit_res.updated_params.weights,
            commit_res.updated_params.bias, commit_res.accumulated_weight, audit_summary,
            None if expected_lv is None else int(expected_lv),
        )
        return {
            "idempotent_replay": not created, "receipt": receipt.to_dict(), "checkpoint": ckpt.to_dict(),
            "step_commit": commit_res.to_dict(), "moments": moments.to_dict(),
            "guard_summary": guard_report.to_summary(), "reconciliation": recon.to_dict(),
            "metadata": {"tube_counts": ingested.tube_counts},
        }

    def rollback_batch(
        self, batch_id: str, reason: str = "late_shard_retraction", expected_lock_version: int | None = None,
    ) -> dict[str, Any]:
        target = self.ledger.get_batch_receipt(batch_id)
        if target is None:
            raise LedgerNotFoundError(f"Batch not found: {batch_id}")
        recipe_version = target.recipe_version
        recipe_rec = self.ledger.get_recipe(recipe_version)
        remaining = [r for r in self.ledger.list_committed_receipts(recipe_version) if r.batch_id != batch_id]

        params = self._initial_params_for_recipe(recipe_version, recipe_rec.config)
        self.stepper.switch_recipe(self._build_step_config(recipe_version, recipe_rec.config))
        replayed_ids: list[str] = []
        last_weight = 0.0
        last_summary: dict[str, Any] = {"replayed_batches": 0}

        for rec in remaining:
            _, _, guard_rep, moments, commit_res, recon = self._execute_numerical_step(
                rec.batch_id, rec.raw_payload, recipe_rec.config, params,
            )
            params, last_weight = commit_res.updated_params, commit_res.accumulated_weight
            last_summary = {
                "guard": guard_rep.to_summary(), "reconciliation": recon.to_dict(),
                "reduction_signature": moments.reduction_signature, "replayed_batches": len(replayed_ids) + 1,
            }
            replayed_ids.append(rec.batch_id)

        ckpt, retraction = self.ledger.record_retraction_checkpoint(
            batch_id, reason, recipe_version, params.step_index, params.weights, params.bias,
            last_weight, replayed_ids, last_summary, expected_lock_version,
        )
        return {
            "retraction": retraction.to_dict(), "checkpoint": ckpt.to_dict(),
            "replayed_count": len(replayed_ids), "metadata": {"recipe_version": recipe_version},
        }

    def get_snapshots(self, recipe_version: str | None = None, limit: int = 20) -> dict[str, Any]:
        snaps = self.ledger.list_checkpoints(recipe_version=recipe_version, limit=limit)
        return {
            "recipe_version": recipe_version, "count": len(snaps),
            "latest": snaps[0].to_dict() if snaps else None, "snapshots": [s.to_dict() for s in snaps],
        }

    def health_status(self) -> dict[str, Any]:
        active = self.ledger.get_active_recipe()
        latest = self.ledger.get_latest_checkpoint()
        return {
            "status": "ok", "service": "moly_fisher_sync",
            "furnace_id": self.profile_cfg.get("furnace_id", "MOLY-4T-02"),
            "active_recipe_version": active.recipe_version if active else None,
            "latest_lock_version": self.ledger.get_latest_lock_version(),
            "checkpoint_step": latest.step_index if latest else 0,
        }
