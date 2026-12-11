from __future__ import annotations

import statistics
from typing import Iterable, Sequence

from moly_fisher_sync.boat_ingest.contracts import FEATURE_NAMES, VALID_TUBE_IDS
from moly_fisher_sync.hydro_scale.contracts import ScaledBoat
from .contracts import GuardDecision, GuardPolicy, GuardReport, TubeHealthStatus


class FurnaceGuardService:
    """Evaluates four-tube physical envelopes, tube thermal drift, spikes, and coarse-grain tail regimes."""

    def __init__(self, policy: GuardPolicy | None = None) -> None:
        self.policy = policy or GuardPolicy()

    def is_coarse_high_dewpoint(self, item: ScaledBoat) -> bool:
        if not self.policy.allow_coarse_high_dewpoint or not item.is_trainable or item.target_grain_um is None:
            return False
        raw, mask = item.boat.features, item.feature_valid_mask
        if not (mask[1] and mask[2] and mask[3]):
            return False
        cfg = self.policy.coarse_regime
        return (
            float(raw[2]) >= cfg["min_dewpoint_c"]
            and float(raw[1]) >= cfg["min_zone2_temp_c"]
            and float(raw[3]) >= cfg["min_bed_thickness_mm"]
            and cfg["min_fisher_grain_um"] <= float(item.target_grain_um) <= cfg["max_fisher_grain_um"]
        )

    def check_physical_bounds(self, item: ScaledBoat) -> str | None:
        bounds = self.policy.physical_bounds
        for idx, name in enumerate(FEATURE_NAMES):
            val = item.boat.features[idx]
            if item.feature_valid_mask[idx] and val is not None:
                lo, hi = bounds[name]
                if val < lo or val > hi:
                    return f"physical_bound_violation:{name}"
        if item.target_grain_um is not None:
            lo_g, hi_g = bounds["fisher_grain_um"]
            if item.target_grain_um < lo_g or item.target_grain_um > hi_g:
                return "physical_bound_violation:fisher_grain_um"
        return None

    def _detect_tube_health(
        self, ordered_items: Sequence[ScaledBoat], enable_cross_tube_check: bool,
    ) -> tuple[dict[str, TubeHealthStatus], set[str]]:
        per_tube_temps: dict[str, list[tuple[str, float]]] = {t: [] for t in VALID_TUBE_IDS}
        for item in ordered_items:
            if item.is_trainable and item.feature_valid_mask[1] and self.check_physical_bounds(item) is None:
                raw_z2 = item.boat.features[1]
                if raw_z2 is not None:
                    per_tube_temps[item.boat.tube_id].append((item.boat.boat_id, float(raw_z2)))

        tube_medians = {
            t: (float(statistics.median([v for _, v in per_tube_temps[t]])) if per_tube_temps[t] else None)
            for t in VALID_TUBE_IDS
        }
        valid_meds = [m for m in tube_medians.values() if m is not None]
        peer_median = float(statistics.median(valid_meds)) if len(valid_meds) >= 3 else None
        max_peer_delta = self.policy.drift_limits["max_peer_temp_delta_c"]
        max_jump = self.policy.drift_limits["max_step_jump_c"]

        spike_boat_ids: set[str] = set()
        health_map: dict[str, TubeHealthStatus] = {}
        for tube_id in VALID_TUBE_IDS:
            series = per_tube_temps[tube_id]
            spikes = 0
            if enable_cross_tube_check and len(series) >= 3:
                vals = [v for _, v in series]
                t_med = float(statistics.median(vals))
                for idx, (boat_id, temp_val) in enumerate(series):
                    left_jump = abs(temp_val - vals[idx - 1]) if idx > 0 else 0.0
                    right_jump = abs(temp_val - vals[idx + 1]) if idx + 1 < len(vals) else 0.0
                    if abs(temp_val - t_med) > max_jump and max(left_jump, right_jump) > max_jump:
                        spike_boat_ids.add(boat_id)
                        spikes += 1
            med = tube_medians[tube_id]
            peer_delta = abs(med - peer_median) if (enable_cross_tube_check and peer_median is not None and med is not None) else 0.0
            health_map[tube_id] = TubeHealthStatus(
                tube_id=tube_id, active_count=len(series), median_zone2_c=med,
                peer_delta_c=round(peer_delta, 4), spike_count=spikes,
                drifted=peer_delta > max_peer_delta,
            )
        return health_map, spike_boat_ids

    def evaluate_batch(
        self, scaled_boats: Iterable[ScaledBoat], enable_cross_tube_check: bool = True,
    ) -> GuardReport:
        ordered = sorted(
            scaled_boats,
            key=lambda s: (s.boat.recipe_version, s.boat.window_id, s.boat.tube_id, s.boat.boat_seq, s.boat.boat_id),
        )
        health_map, spike_ids = self._detect_tube_health(ordered, enable_cross_tube_check)
        q_w = self.policy.drift_limits["quarantine_weight"]
        s_w = self.policy.drift_limits["soft_downweight"]

        decisions: list[GuardDecision] = []
        accepted = coarse_preserved = downweighted = quarantined = inactive_skipped = 0

        for item in ordered:
            base_w = item.boat.sample_weight
            if not item.boat.active_mask:
                inactive_skipped += 1
                decisions.append(GuardDecision(item, "inactive_masked", 0.0, 0.0, "empty_boat_or_padding_slot", "masked"))
            elif not item.is_trainable:
                quarantined += 1
                decisions.append(GuardDecision(item, "quarantined", 0.0, 0.0, "missing_target_or_all_sentinels", "fault"))
            elif (bound_err := self.check_physical_bounds(item)) is not None:
                quarantined += 1
                decisions.append(GuardDecision(item, "quarantined", q_w, base_w * q_w, bound_err, "fault"))
            elif item.boat.boat_id in spike_ids:
                quarantined += 1
                decisions.append(GuardDecision(item, "quarantined", q_w, base_w * q_w, "thermocouple_spike_isolated", "fault"))
            else:
                is_coarse = self.is_coarse_high_dewpoint(item)
                if health_map[item.boat.tube_id].drifted and not is_coarse:
                    downweighted += 1
                    decisions.append(GuardDecision(item, "downweighted", s_w, base_w * s_w, "tube_thermal_drift_downweighted", "drifted_tube"))
                elif is_coarse:
                    coarse_preserved += 1
                    decisions.append(GuardDecision(item, "coarse_high_dewpoint", 1.0, base_w, "valid_coarse_high_dewpoint_regime", "coarse_high_dewpoint"))
                else:
                    accepted += 1
                    decisions.append(GuardDecision(item, "accepted", 1.0, base_w, "nominal_reduction_regime", "standard"))

        return GuardReport(
            decisions=tuple(decisions), tube_health=health_map, accepted_count=accepted,
            coarse_tail_preserved_count=coarse_preserved, downweighted_count=downweighted,
            quarantined_count=quarantined, inactive_skipped_count=inactive_skipped,
        )
