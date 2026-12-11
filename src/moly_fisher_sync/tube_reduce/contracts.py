from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from typing import Any


@dataclass(frozen=True)
class ChannelMomentAccumulator:
    """Exact rational anchor-shifted accumulator for weighted mean and variance."""

    weight_sum: Fraction
    anchor: Fraction | None
    shifted_sum: Fraction
    shifted_sq_sum: Fraction
    count: int

    @classmethod
    def empty(cls) -> ChannelMomentAccumulator:
        zero = Fraction(0)
        return cls(
            weight_sum=zero,
            anchor=None,
            shifted_sum=zero,
            shifted_sq_sum=zero,
            count=0,
        )

    def mean_fraction(self) -> Fraction:
        if self.weight_sum == 0 or self.anchor is None:
            return Fraction(0)
        return self.anchor + (self.shifted_sum / self.weight_sum)

    def variance_fraction(self) -> Fraction:
        if self.weight_sum == 0 or self.anchor is None:
            return Fraction(0)
        num = (self.weight_sum * self.shifted_sq_sum) - (self.shifted_sum * self.shifted_sum)
        if num <= 0:
            return Fraction(0)
        return num / (self.weight_sum * self.weight_sum)


@dataclass(frozen=True)
class ShardReductionState:
    recipe_version: str
    shard_label: str
    included_count: int
    total_weight: Fraction
    target_moment: ChannelMomentAccumulator
    feature_moments: tuple[ChannelMomentAccumulator, ...]
    feature_target_cross: tuple[Fraction, ...]
    boat_keys: tuple[tuple[str, str, str, int, str], ...]


@dataclass(frozen=True)
class ReducedMoments:
    recipe_version: str
    included_count: int
    total_weight: float
    target_mean: float
    target_variance: float
    feature_means: tuple[float, ...]
    feature_variances: tuple[float, ...]
    feature_target_cross: tuple[float, ...]
    reduction_signature: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "recipe_version": self.recipe_version,
            "included_count": self.included_count,
            "total_weight": self.total_weight,
            "target_mean": self.target_mean,
            "target_variance": self.target_variance,
            "feature_means": list(self.feature_means),
            "feature_variances": list(self.feature_variances),
            "feature_target_cross": list(self.feature_target_cross),
            "reduction_signature": self.reduction_signature,
        }
