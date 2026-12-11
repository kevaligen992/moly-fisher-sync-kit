from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from moly_fisher_sync.boat_ingest.contracts import FEATURE_NAMES, BoatRecord

DEFAULT_SENTINELS: tuple[float, ...] = (-999.0, -9999.0, 99999.0)


@dataclass(frozen=True)
class RecipeScalerProfile:
    recipe_version: str
    feature_names: tuple[str, ...]
    means: tuple[float, ...]
    stds: tuple[float, ...]
    zero_variance_mask: tuple[bool, ...]
    sentinels: tuple[float, ...] = DEFAULT_SENTINELS
    valid_counts: tuple[int, ...] = ()

    def __post_init__(self) -> None:
        n = len(self.feature_names)
        if len(self.means) != n or len(self.stds) != n or len(self.zero_variance_mask) != n:
            raise ValueError("Scaler profile dimensions must match feature_names length")
        if not self.recipe_version or not self.recipe_version.strip():
            raise ValueError("recipe_version must be non-empty")

    def to_dict(self) -> dict[str, Any]:
        return {
            "recipe_version": self.recipe_version,
            "feature_names": list(self.feature_names),
            "means": list(self.means),
            "stds": list(self.stds),
            "zero_variance_mask": list(self.zero_variance_mask),
            "sentinels": list(self.sentinels),
            "valid_counts": list(self.valid_counts),
        }


@dataclass(frozen=True)
class ScaledBoat:
    boat: BoatRecord
    recipe_version: str
    scaled_features: tuple[float, ...]
    feature_valid_mask: tuple[bool, ...]
    sentinel_hits: int
    has_valid_target: bool
    target_grain_um: float | None

    @property
    def is_trainable(self) -> bool:
        return (
            self.boat.active_mask
            and self.has_valid_target
            and any(self.feature_valid_mask)
        )


@dataclass(frozen=True)
class ScalerStatsSummary:
    recipe_version: str
    total_boats: int
    active_boats: int
    sentinel_cell_count: int
    zero_variance_channels: tuple[str, ...]
    feature_names: tuple[str, ...] = FEATURE_NAMES
