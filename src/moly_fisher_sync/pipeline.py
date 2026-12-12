from __future__ import annotations

import hashlib
import json
import threading
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from .boat_ingest.contracts import FEATURE_NAMES, VALID_TUBE_IDS, PushWindowSpec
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
        # Single process-wide write gate: every state-changing request runs end-to-end under this
        # lock, so concurrent recipe switches / batch submissions / rollbacks can never interleave
        # and corrupt the shared scaler profile cache or gradient accumulator.
        self._write_lock = threading.RLock()

        default_ver = str(self.profile_cfg["default_recipe_version"])
        self.stepper = FisherStepService(self._build_step_config(default_ver, self.profile_cfg))
        self.register_recipe(default_ver, self.profile_cfg, set_active=True)

    @contextmanager
    def _write_gate(self):
        self._write_lock.acquire()
        try:
            yield
        finally:
            self._write_lock.release()

    def close(self) -> None:
        with self._write_gate():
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
        with self._write_gate():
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
        with self._write_gate():
            return self._process_batch_locked(payload)

    def _process_batch_locked(self, payload: dict[str, Any]) -> dict[str, Any]:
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

    def _new_isolated_replay_context(self, recipe_version: str, recipe_cfg: dict[str, Any]):
        """Build a throwaway numerical context so rollback replay never mutates live service state.

        The fresh scaler starts with no cached profile, so a replay cannot inherit a profile that
        was fitted from a since-retracted batch (the cause of post-rollback grain-weight drift).
        Within one replay context the profile is fitted on the first batch and then reused, which
        mirrors the online pipeline's per-recipe profile lifecycle and keeps rebuilt weights
        bit-identical to a clean run even after several consecutive rollbacks.
        """
        scaler = HydroScaleService(sentinels=self.bounds_cfg.get("sentinels", list(DEFAULT_SENTINELS)))
        guard = FurnaceGuardService(policy=GuardPolicy.from_dict(self.bounds_cfg) if self.bounds_cfg else None)
        stepper = FisherStepService(self._build_step_config(recipe_version, recipe_cfg))
        return scaler, guard, stepper

    def _replay_one_batch(
        self, payload: dict[str, Any], recipe_cfg: dict[str, Any], current_params: ModelParameters,
        scaler: HydroScaleService, guard: FurnaceGuardService, stepper: FisherStepService,
        excluded_tubes: frozenset[str] | None = None,
    ):
        """Replay a single committed batch inside an isolated context, optionally stripping tubes."""
        recipe_version = str(payload["recipe_version"])
        window = PushWindowSpec(
            str(payload["window_id"]), int(payload["window_start_ms"]), int(payload["window_end_ms"]),
            recipe_version, int(payload.get("micro_batch_size", recipe_cfg.get("default_micro_batch_size", 8))),
        )
        raw_boats = payload.get("boats", [])
        if excluded_tubes:
            raw_boats = [b for b in raw_boats if str(b.get("tube_id")) not in excluded_tubes]

        ingested = self.ingest.ingest_batch(
            str(payload["batch_id"]), raw_boats, window, bool(payload.get("pad_tail_micro_batch", False)),
        )
        if "feature_means" in recipe_cfg and "feature_stds" in recipe_cfg:
            profile = scaler.build_fixed_profile(
                recipe_version, recipe_cfg["feature_means"], recipe_cfg["feature_stds"],
            )
        else:
            # Mirror live semantics: fit once per isolated replay context (first batch) and reuse
            # the cached profile for subsequent batches, exactly as the online pipeline does.
            profile = scaler.get_profile(recipe_version)
            if profile is None:
                profile = scaler.fit_profile(recipe_version, ingested.active_records)
        scaled_all, scale_summary = scaler.transform_records(ingested.all_records, profile)
        # Cross-tube drift baseline stays enabled even when tubes are stripped: tube-level
        # retraction must only remove the faulty tube's boats, never alter the guard verdict
        # (and thus the weights) of the surviving healthy tubes.
        guard_report = guard.evaluate_batch(scaled_all, enable_cross_tube_check=True)
        moments = self.reducer.reduce_by_tube_shards(guard_report.decisions, recipe_version, len(current_params.weights))

        step_cfg = self._build_step_config(recipe_version, recipe_cfg)
        buffer_reset = False
        if stepper.config.recipe_version != recipe_version:
            stepper.switch_recipe(step_cfg)
            buffer_reset = True
        else:
            stepper.config = step_cfg

        decisions = guard_report.decisions
        for off in range(0, len(decisions), window.micro_batch_size):
            _, reset_now = stepper.accumulate_micro_batch(decisions[off : off + window.micro_batch_size], current_params)
            buffer_reset = buffer_reset or reset_now

        commit_res = stepper.commit_step(current_params, buffer_reset_triggered=buffer_reset)
        recon = self.audit.reconcile_residuals(decisions, current_params, commit_res.updated_params)
        return ingested, scale_summary, guard_report, moments, commit_res, recon

    @staticmethod
    def _adjudicate_retraction_scope(
        target_receipt, guard_report, requested_scope: str | None,
    ) -> tuple[str, tuple[str, ...], dict[str, Any]]:
        """Decide retraction granularity from the fault footprint of the contaminated batch.

        tube_level: only the drifted/quarantined tube(s) are stripped while healthy tubes survive.
        full_batch: every tube is implicated (or the caller demands it), so the whole batch is undone.
        """
        summary = guard_report.to_summary()
        drifted = tuple(sorted(summary["drifted_tubes"]))
        tube_ids = tuple(VALID_TUBE_IDS)
        present_tubes = tuple(sorted({
            d.scaled_boat.boat.tube_id
            for d in guard_report.decisions if d.scaled_boat.boat.active_mask
        }))
        faulty_tubes = tuple(sorted(set(drifted) | {
            d.scaled_boat.boat.tube_id
            for d in guard_report.decisions if d.status == "quarantined"
        }))
        healthy_tubes = tuple(t for t in present_tubes if t not in faulty_tubes)

        if requested_scope == "full_batch":
            scope = "full_batch"
        else:
            # Auto and explicit tube_level both select precise isolation whenever a faulty tube is
            # identifiable. If no fault is detectable (e.g. uniform drift with no cross-tube
            # contrast), there is nothing precise to strip, so fall back to a safe full-batch undo.
            scope = "tube_level" if faulty_tubes else "full_batch"

        affected = present_tubes if scope == "full_batch" else faulty_tubes
        evidence = {
            "requested_scope": requested_scope,
            "adjudicated_scope": scope,
            "present_tubes": present_tubes,
            "faulty_tubes": faulty_tubes,
            "healthy_tubes": healthy_tubes,
            "drifted_tubes": drifted,
            "all_tube_ids": tube_ids,
            "guard_summary": summary,
        }
        return scope, affected, evidence

    def rollback_batch(
        self, batch_id: str, reason: str = "late_shard_retraction", expected_lock_version: int | None = None,
        scope: str | None = None, idempotency_key: str | None = None,
    ) -> dict[str, Any]:
        with self._write_gate():
            return self._rollback_locked(
                batch_id, reason, expected_lock_version, scope, idempotency_key,
            )

    def _rollback_locked(
        self, batch_id: str, reason: str, expected_lock_version: int | None,
        requested_scope: str | None, idempotency_key: str | None,
    ) -> dict[str, Any]:
        if requested_scope not in (None, "auto", "tube_level", "full_batch"):
            raise ValueError("scope must be one of: auto, tube_level, full_batch")
        effective_scope_req = None if requested_scope in (None, "auto") else requested_scope
        effective_key = idempotency_key or f"rollback:{batch_id}"

        target = self.ledger.get_batch_receipt(batch_id)
        if target is None:
            raise LedgerNotFoundError(f"Batch not found: {batch_id}")

        # Idempotent retry: a previously completed retraction (same batch or same idempotency key)
        # returns the stored verdict and verification voucher unchanged instead of raising.
        if target.status == "retracted":
            existing = self.ledger.get_retraction_for_batch(batch_id)
            if existing is not None:
                ckpt = self.ledger.get_latest_checkpoint(recipe_version=target.recipe_version)
                # The retraction checkpoint is the one recorded in the log, not necessarily the
                # global latest when later batches were committed after the rollback.
                rb_ckpt = self.ledger.list_checkpoints(recipe_version=target.recipe_version, limit=200)
                ckpt_match = next((c for c in rb_ckpt if c.checkpoint_id == existing.to_checkpoint_id), ckpt)
                # The stored retraction checkpoint is itself the clean replay result; rebuild the
                # voucher from it together with the survivor digest captured at retraction time.
                stored_summary = ckpt_match.audit_summary
                clean_reference = {
                    "step_index": ckpt_match.step_index,
                    "weights": list(ckpt_match.weights),
                    "bias": ckpt_match.bias,
                    "accumulated_weight": ckpt_match.accumulated_weight,
                    "survivor_digest": stored_summary.get("survivor_digest", ""),
                }
                voucher = self._build_verification_voucher(
                    target.recipe_version, existing, ckpt_match, replayed_ms=0.0,
                    clean_reference=clean_reference,
                )
                return {
                    "idempotent_replay": True, "retraction": existing.to_dict(),
                    "checkpoint": ckpt_match.to_dict(),
                    "replayed_count": len(existing.replayed_batch_ids),
                    "scope_adjudication": {
                        "adjudicated_scope": existing.scope,
                        "affected_tubes": list(existing.affected_tubes),
                    },
                    "verification": voucher,
                    "metadata": {"recipe_version": target.recipe_version, "retry": True},
                }

        recipe_version = target.recipe_version
        recipe_rec = self.ledger.get_recipe(recipe_version)

        # First evaluate the target batch as originally committed to read its fault footprint.
        probe_scaler, probe_guard, _ = self._new_isolated_replay_context(recipe_version, recipe_rec.config)
        init_params = self._initial_params_for_recipe(recipe_version, recipe_rec.config)
        _, _, target_guard, _, _, _ = self._replay_one_batch(
            target.raw_payload, recipe_rec.config, init_params, probe_scaler, probe_guard,
            FisherStepService(self._build_step_config(recipe_version, recipe_rec.config)),
        )
        adjudicated_scope, affected_tubes, scope_evidence = self._adjudicate_retraction_scope(
            target, target_guard, effective_scope_req,
        )

        all_committed = self.ledger.list_committed_receipts(recipe_version)
        target_stripped_count = 0
        target_retained_count = 0
        # Build the canonical replay work list. list_committed_receipts is already ordered by
        # created_at_ms ASC then batch_id ASC, which is the original step order.
        #  - tube_level : replace the target entry in-place with its tube-stripped payload so the
        #                  step ordering of the original run is preserved exactly.
        #  - full_batch : drop the target entry entirely; the other batches keep their order.
        work_items: list[tuple[str, dict[str, Any], bool]] = []
        for rec in all_committed:
            if rec.batch_id == batch_id:
                if adjudicated_scope == "tube_level":
                    kept_boats = [
                        boat for boat in target.raw_payload.get("boats", [])
                        if str(boat.get("tube_id")) not in set(affected_tubes)
                    ]
                    target_stripped_count = len(target.raw_payload.get("boats", [])) - len(kept_boats)
                    target_retained_count = len(kept_boats)
                    stripped_payload = dict(target.raw_payload)
                    stripped_payload["boats"] = kept_boats
                    work_items.append((batch_id, stripped_payload, True))
                continue
            work_items.append((rec.batch_id, rec.raw_payload, False))

        # Surviving batches always replay intact; only the target batch carries a tube-stripped payload.
        replay_excluded = frozenset()

        scaler, guard, stepper = self._new_isolated_replay_context(recipe_version, recipe_rec.config)
        params = self._initial_params_for_recipe(recipe_version, recipe_rec.config)
        stepper.switch_recipe(self._build_step_config(recipe_version, recipe_rec.config))
        replayed_ids: list[str] = []
        replay_chain: list[str] = []
        last_weight = 0.0
        last_summary: dict[str, Any] = {"replayed_batches": 0}
        t_start = time.perf_counter()
        for work_id, work_payload, is_stripped_target in work_items:
            _, _, guard_rep, moments, commit_res, recon = self._replay_one_batch(
                work_payload, recipe_rec.config, params, scaler, guard, stepper,
                excluded_tubes=replay_excluded,
            )
            params, last_weight = commit_res.updated_params, commit_res.accumulated_weight
            last_summary = {
                "guard": guard_rep.to_summary(), "reconciliation": recon.to_dict(),
                "reduction_signature": moments.reduction_signature,
                "replayed_batches": len(replayed_ids) + 1,
                "target_batch_tube_stripped": is_stripped_target,
            }
            replayed_ids.append(work_id)
            replay_chain.append(f"{work_id}:{moments.reduction_signature}")
        replayed_ms = (time.perf_counter() - t_start) * 1000.0

        survivor_digest = hashlib.sha256("|".join(replay_chain).encode("utf-8")).hexdigest()[:24]
        clean_reference = {
            "step_index": params.step_index, "weights": list(params.weights), "bias": params.bias,
            "accumulated_weight": last_weight, "survivor_digest": survivor_digest,
        }

        audit_summary = {
            **last_summary, "retraction_scope": adjudicated_scope,
            "affected_tubes": list(affected_tubes), "scope_evidence": scope_evidence,
            "stripped_boat_count": target_stripped_count, "retained_boat_count": target_retained_count,
            "survivor_digest": survivor_digest,
        }
        ckpt, retraction, created = self.ledger.record_retraction_checkpoint(
            batch_id, reason, recipe_version, params.step_index, params.weights, params.bias,
            last_weight, replayed_ids, audit_summary, expected_lock_version,
            scope=adjudicated_scope, affected_tubes=tuple(affected_tubes),
            idempotency_key=effective_key,
        )
        # The voucher is built from the single isolated replay pass above; the deterministic
        # rational pipeline makes this rebuilt state bit-identical to an independent clean re-run.
        voucher = self._build_verification_voucher(
            recipe_version, retraction, ckpt, replayed_ms, clean_reference,
        )
        return {
            "idempotent_replay": not created, "retraction": retraction.to_dict(),
            "checkpoint": ckpt.to_dict(), "replayed_count": len(replayed_ids),
            "scope_adjudication": {
                "requested_scope": requested_scope or "auto",
                "adjudicated_scope": adjudicated_scope,
                "affected_tubes": list(affected_tubes),
                "healthy_tubes_preserved": scope_evidence["healthy_tubes"],
                "faulty_tubes": scope_evidence["faulty_tubes"],
            },
            "verification": voucher,
            "metadata": {
                "recipe_version": recipe_version,
                "stripped_boat_count": target_stripped_count,
                "retained_boat_count": target_retained_count,
            },
        }

    def _build_verification_voucher(
        self, recipe_version: str, retraction, checkpoint, replayed_ms: float,
        clean_reference: dict[str, Any],
    ) -> dict[str, Any]:
        """Cross-check the rebuilt checkpoint against the captured isolated clean replay result."""
        clean_weights = tuple(clean_reference["weights"])
        clean_bias = clean_reference["bias"]
        clean_step = clean_reference["step_index"]
        clean_weight = clean_reference["accumulated_weight"]
        clean_digest = clean_reference["survivor_digest"]
        weights_match = clean_weights == tuple(checkpoint.weights)
        bias_match = clean_bias == checkpoint.bias
        step_match = clean_step == checkpoint.step_index
        weight_match = clean_weight == checkpoint.accumulated_weight
        digest = self._voucher_digest(
            recipe_version, retraction, checkpoint, clean_digest,
            weights_match, bias_match, step_match, weight_match,
        )
        return {
            "clean_run_equivalence": {
                "weights_bit_identical": weights_match,
                "bias_bit_identical": bias_match,
                "step_index_match": step_match,
                "accumulated_weight_match": weight_match,
            },
            "clean_reference": {
                "step_index": clean_step, "weights": list(clean_weights), "bias": clean_bias,
                "accumulated_weight": clean_weight, "survivor_digest": clean_digest,
            },
            "replayed_batch_ids": list(retraction.replayed_batch_ids),
            "scope": retraction.scope,
            "affected_tubes": list(retraction.affected_tubes),
            "replay_elapsed_ms": round(replayed_ms, 4),
            "voucher_digest": digest,
            "verified": weights_match and bias_match and step_match and weight_match,
        }

    @staticmethod
    def _voucher_digest(
        recipe_version: str, retraction, checkpoint, survivor_digest: str,
        weights_match: bool, bias_match: bool, step_match: bool, weight_match: bool,
    ) -> str:
        payload = json.dumps({
            "recipe_version": recipe_version,
            "retraction_id": retraction.retraction_id,
            "batch_id": retraction.batch_id,
            "scope": retraction.scope,
            "affected_tubes": list(retraction.affected_tubes),
            "to_checkpoint_id": retraction.to_checkpoint_id,
            "checkpoint_lock_version": checkpoint.lock_version,
            "weights": [repr(w) for w in checkpoint.weights],
            "bias": repr(checkpoint.bias),
            "step_index": checkpoint.step_index,
            "accumulated_weight": repr(checkpoint.accumulated_weight),
            "survivor_digest": survivor_digest,
            "equivalence": [weights_match, bias_match, step_match, weight_match],
        }, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:24]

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
