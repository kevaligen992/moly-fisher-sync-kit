from __future__ import annotations

import math
from typing import Iterable, Sequence

from moly_fisher_sync.boat_ingest.contracts import FEATURE_NAMES, BoatRecord
from .contracts import DEFAULT_SENTINELS, RecipeScalerProfile, ScaledBoat, ScalerStatsSummary


def is_sentinel_value(value: float | None, sentinels: Sequence[float] = DEFAULT_SENTINELS) -> bool:
    if value is None or not math.isfinite(value):
        return True
    return any(value == marker for marker in sentinels)


def safe_l2_norm(values: Sequence[float]) -> float:
    finite = [abs(v) for v in values if math.isfinite(v)]
    if not finite:
        return 0.0
    peak = max(finite)
    if peak == 0.0:
        return 0.0
    return peak * math.sqrt(math.fsum((v / peak) ** 2 for v in finite))


def safe_channel_mean_std(values: Sequence[float]) -> tuple[float, float, bool]:
    """Compute overflow/underflow-safe mean and std for arbitrary scales (e.g. 1e120 or 1e-120)."""
    n = len(values)
    if n == 0:
        return 0.0, 1.0, True
    peak_abs = max(abs(v) for v in values)
    if peak_abs == 0.0:
        return 0.0, 1.0, True

    mean = (math.fsum(v / peak_abs for v in values) / n) * peak_abs
    if n == 1:
        return mean, 1.0, True

    deviations = [v - mean for v in values]
    max_dev = max(abs(d) for d in deviations)
    if max_dev == 0.0 or (max_dev / peak_abs) <= 1e-15:
        return mean, 1.0, True

    std = max_dev * math.sqrt(math.fsum((d / max_dev) ** 2 for d in deviations) / n)
    if not math.isfinite(std) or std == 0.0:
        return mean, 1.0, True
    return mean, std, False


class HydroScaleService:
    """Version-isolated feature normalizer for four-tube hydrogen reduction telemetry."""

    def __init__(self, sentinels: Sequence[float] = DEFAULT_SENTINELS) -> None:
        self._sentinels = tuple(float(s) for s in sentinels)
        self._profiles: dict[str, RecipeScalerProfile] = {}

    def register_profile(self, profile: RecipeScalerProfile) -> RecipeScalerProfile:
        self._profiles[profile.recipe_version] = profile
        return profile

    def get_profile(self, recipe_version: str) -> RecipeScalerProfile | None:
        return self._profiles.get(recipe_version)

    def build_fixed_profile(
        self, recipe_version: str, means: Sequence[float], stds: Sequence[float],
        sentinels: Sequence[float] | None = None,
    ) -> RecipeScalerProfile:
        active_sentinels = self._sentinels if sentinels is None else tuple(float(s) for s in sentinels)
        clean_stds: list[float] = []
        zero_mask: list[bool] = []
        for s in stds:
            val = float(s)
            is_zv = (not math.isfinite(val)) or val <= 0.0
            clean_stds.append(1.0 if is_zv else val)
            zero_mask.append(is_zv)
        profile = RecipeScalerProfile(
            recipe_version=recipe_version, feature_names=FEATURE_NAMES,
            means=tuple(float(m) for m in means), stds=tuple(clean_stds),
            zero_variance_mask=tuple(zero_mask), sentinels=active_sentinels,
            valid_counts=tuple(0 for _ in FEATURE_NAMES),
        )
        return self.register_profile(profile)

    def fit_profile(
        self, recipe_version: str, records: Iterable[BoatRecord],
        sentinels: Sequence[float] | None = None,
    ) -> RecipeScalerProfile:
        active_sentinels = self._sentinels if sentinels is None else tuple(float(s) for s in sentinels)
        channels: list[list[float]] = [[] for _ in FEATURE_NAMES]
        for rec in records:
            if not rec.active_mask:
                continue
            if rec.recipe_version != recipe_version:
                raise ValueError(f"Cannot mix recipe_version={rec.recipe_version} into scaler for {recipe_version}")
            for idx, val in enumerate(rec.features):
                if not is_sentinel_value(val, active_sentinels):
                    channels[idx].append(float(val))

        stats = [safe_channel_mean_std(col) for col in channels]
        profile = RecipeScalerProfile(
            recipe_version=recipe_version, feature_names=FEATURE_NAMES,
            means=tuple(s[0] for s in stats), stds=tuple(s[1] for s in stats),
            zero_variance_mask=tuple(s[2] for s in stats), sentinels=active_sentinels,
            valid_counts=tuple(len(col) for col in channels),
        )
        return self.register_profile(profile)

    def transform_records(
        self, records: Iterable[BoatRecord], profile: RecipeScalerProfile,
    ) -> tuple[tuple[ScaledBoat, ...], ScalerStatsSummary]:
        scaled_items: list[ScaledBoat] = []
        active_boats = total_sentinels = 0

        for rec in records:
            if rec.recipe_version != profile.recipe_version:
                raise ValueError(f"Boat {rec.boat_id} recipe_version={rec.recipe_version} conflicts with {profile.recipe_version}")
            if rec.active_mask:
                active_boats += 1

            scaled_vec: list[float] = []
            valid_vec: list[bool] = []
            sentinel_hits = 0
            for idx, val in enumerate(rec.features):
                is_sent = is_sentinel_value(val, profile.sentinels)
                if (not rec.active_mask) or is_sent:
                    if rec.active_mask and is_sent:
                        sentinel_hits += 1
                    scaled_vec.append(0.0)
                    valid_vec.append(False)
                elif profile.zero_variance_mask[idx]:
                    scaled_vec.append(0.0)
                    valid_vec.append(True)
                else:
                    norm_val = (float(val) - profile.means[idx]) / profile.stds[idx]
                    ok = math.isfinite(norm_val)
                    scaled_vec.append(norm_val if ok else 0.0)
                    valid_vec.append(ok)

            target_valid = rec.active_mask and (not is_sentinel_value(rec.fisher_grain_um, profile.sentinels))
            if rec.active_mask and not target_valid:
                sentinel_hits += 1
            total_sentinels += sentinel_hits

            scaled_items.append(ScaledBoat(
                boat=rec, recipe_version=profile.recipe_version,
                scaled_features=tuple(scaled_vec), feature_valid_mask=tuple(valid_vec),
                sentinel_hits=sentinel_hits, has_valid_target=target_valid,
                target_grain_um=float(rec.fisher_grain_um) if target_valid else None,
            ))

        zv_channels = tuple(n for n, flag in zip(profile.feature_names, profile.zero_variance_mask) if flag)
        summary = ScalerStatsSummary(
            recipe_version=profile.recipe_version, total_boats=len(scaled_items),
            active_boats=active_boats, sentinel_cell_count=total_sentinels,
            zero_variance_channels=zv_channels,
        )
        return tuple(scaled_items), summary
