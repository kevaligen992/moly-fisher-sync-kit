from __future__ import annotations

import hashlib
import json
from fractions import Fraction
from typing import Iterable, Sequence

from moly_fisher_sync.furnace_guard.contracts import GuardDecision
from moly_fisher_sync.hydro_scale.contracts import ScaledBoat
from .contracts import ChannelMomentAccumulator, ReducedMoments, ShardReductionState


def _decision_key(decision: GuardDecision) -> tuple[str, str, str, int, str]:
    b = decision.scaled_boat.boat
    return (b.recipe_version, b.window_id, b.tube_id, b.boat_seq, b.boat_id)


def _add_sample_to_channel(
    acc: ChannelMomentAccumulator, value: float, weight: Fraction,
) -> ChannelMomentAccumulator:
    if weight <= 0:
        return acc
    val_q = Fraction(value)
    if acc.anchor is None:
        return ChannelMomentAccumulator(weight, val_q, Fraction(0), Fraction(0), 1)
    diff = val_q - acc.anchor
    return ChannelMomentAccumulator(
        weight_sum=acc.weight_sum + weight, anchor=acc.anchor,
        shifted_sum=acc.shifted_sum + (weight * diff),
        shifted_sq_sum=acc.shifted_sq_sum + (weight * diff * diff), count=acc.count + 1,
    )


def merge_channel_accumulators(
    left: ChannelMomentAccumulator, right: ChannelMomentAccumulator,
) -> ChannelMomentAccumulator:
    """Exact associative and commutative merge of two anchor-shifted rational accumulators."""
    if left.weight_sum == 0 or left.anchor is None:
        return right
    if right.weight_sum == 0 or right.anchor is None:
        return left
    base, other = (left, right) if left.anchor <= right.anchor else (right, left)
    delta = other.anchor - base.anchor
    shifted_sum = other.shifted_sum + (other.weight_sum * delta)
    shifted_sq = other.shifted_sq_sum + (2 * delta * other.shifted_sum) + (other.weight_sum * delta * delta)
    return ChannelMomentAccumulator(
        weight_sum=base.weight_sum + other.weight_sum, anchor=base.anchor,
        shifted_sum=base.shifted_sum + shifted_sum,
        shifted_sq_sum=base.shifted_sq_sum + shifted_sq, count=base.count + other.count,
    )


def exact_shifted_mean_variance(
    values: Sequence[float], weights: Sequence[float] | None = None,
) -> tuple[float, float]:
    """Compute cancellation-free weighted mean and variance via exact anchor-shifted rationals."""
    if not values:
        return 0.0, 0.0
    if weights is not None and len(weights) != len(values):
        raise ValueError("weights length must match values length")
    acc = ChannelMomentAccumulator.empty()
    for idx, val in enumerate(values):
        w = Fraction(1) if weights is None else Fraction(float(weights[idx]))
        if w > 0:
            acc = _add_sample_to_channel(acc, float(val), w)
    return float(acc.mean_fraction()), float(acc.variance_fraction())


def merge_shard_states(shards: Iterable[ShardReductionState]) -> ShardReductionState:
    shard_list = list(shards)
    if not shard_list:
        raise ValueError("Cannot merge an empty sequence of ShardReductionState")
    recipe_version = shard_list[0].recipe_version
    n_features = len(shard_list[0].feature_moments)
    for sh in shard_list[1:]:
        if sh.recipe_version != recipe_version:
            raise ValueError(f"Cannot merge shards across recipe versions: {recipe_version} vs {sh.recipe_version}")
        if len(sh.feature_moments) != n_features:
            raise ValueError("Shard feature dimension mismatch")

    total_count = 0
    total_weight = Fraction(0)
    merged_target = ChannelMomentAccumulator.empty()
    merged_features = [ChannelMomentAccumulator.empty() for _ in range(n_features)]
    merged_cross = [Fraction(0) for _ in range(n_features)]
    all_keys: list[tuple[str, str, str, int, str]] = []

    for sh in shard_list:
        total_count += sh.included_count
        total_weight += sh.total_weight
        merged_target = merge_channel_accumulators(merged_target, sh.target_moment)
        for j in range(n_features):
            merged_features[j] = merge_channel_accumulators(merged_features[j], sh.feature_moments[j])
            merged_cross[j] += sh.feature_target_cross[j]
        all_keys.extend(sh.boat_keys)

    return ShardReductionState(
        recipe_version=recipe_version, shard_label="merged", included_count=total_count,
        total_weight=total_weight, target_moment=merged_target,
        feature_moments=tuple(merged_features), feature_target_cross=tuple(merged_cross),
        boat_keys=tuple(sorted(all_keys)),
    )


class TubeReduceService:
    """Deterministic four-tube shard reducer guaranteeing 5-mode batch invariance."""

    def reduce_shard(
        self, decisions: Iterable[GuardDecision], recipe_version: str,
        shard_label: str = "all", feature_dim: int = 6,
    ) -> ShardReductionState:
        ordered = sorted(decisions, key=_decision_key)
        target_acc = ChannelMomentAccumulator.empty()
        feat_accs = [ChannelMomentAccumulator.empty() for _ in range(feature_dim)]
        cross_sums = [Fraction(0) for _ in range(feature_dim)]
        total_weight = Fraction(0)
        included = 0
        keys: list[tuple[str, str, str, int, str]] = []

        for dec in ordered:
            scaled: ScaledBoat = dec.scaled_boat
            if scaled.recipe_version != recipe_version:
                raise ValueError(f"Decision recipe_version={scaled.recipe_version} conflicts with {recipe_version}")
            if not dec.is_included or scaled.target_grain_um is None:
                continue
            w_q = Fraction(dec.effective_weight)
            if w_q <= 0:
                continue
            y_q = Fraction(scaled.target_grain_um)
            total_weight += w_q
            included += 1
            keys.append(_decision_key(dec))
            target_acc = _add_sample_to_channel(target_acc, scaled.target_grain_um, w_q)
            for j in range(feature_dim):
                x_val = scaled.scaled_features[j]
                feat_accs[j] = _add_sample_to_channel(feat_accs[j], x_val, w_q)
                cross_sums[j] += w_q * Fraction(x_val) * y_q

        return ShardReductionState(
            recipe_version=recipe_version, shard_label=shard_label, included_count=included,
            total_weight=total_weight, target_moment=target_acc,
            feature_moments=tuple(feat_accs), feature_target_cross=tuple(cross_sums),
            boat_keys=tuple(keys),
        )

    def finalize_moments(self, state: ShardReductionState) -> ReducedMoments:
        target_mean_q = state.target_moment.mean_fraction()
        target_var_q = state.target_moment.variance_fraction()
        feat_means_q = [m.mean_fraction() for m in state.feature_moments]
        feat_vars_q = [m.variance_fraction() for m in state.feature_moments]
        cross_means_q = (
            [c / state.total_weight for c in state.feature_target_cross]
            if state.total_weight > 0 else [Fraction(0) for _ in state.feature_target_cross]
        )
        sig_payload = json.dumps(
            {
                "rv": state.recipe_version, "n": state.included_count,
                "w": f"{state.total_weight.numerator}/{state.total_weight.denominator}",
                "tm": f"{target_mean_q.numerator}/{target_mean_q.denominator}",
                "tv": f"{target_var_q.numerator}/{target_var_q.denominator}",
                "fm": [f"{q.numerator}/{q.denominator}" for q in feat_means_q],
                "fv": [f"{q.numerator}/{q.denominator}" for q in feat_vars_q],
                "k": [list(k) for k in state.boat_keys],
            },
            separators=(",", ":"), ensure_ascii=True,
        )
        return ReducedMoments(
            recipe_version=state.recipe_version, included_count=state.included_count,
            total_weight=float(state.total_weight), target_mean=float(target_mean_q),
            target_variance=float(target_var_q),
            feature_means=tuple(float(q) for q in feat_means_q),
            feature_variances=tuple(float(q) for q in feat_vars_q),
            feature_target_cross=tuple(float(q) for q in cross_means_q),
            reduction_signature=hashlib.sha256(sig_payload.encode("utf-8")).hexdigest()[:16],
        )

    def reduce_by_tube_shards(
        self, decisions: Iterable[GuardDecision], recipe_version: str, feature_dim: int = 6,
    ) -> ReducedMoments:
        buckets: dict[str, list[GuardDecision]] = {}
        for dec in decisions:
            buckets.setdefault(dec.scaled_boat.boat.tube_id, []).append(dec)
        if not buckets:
            return self.finalize_moments(self.reduce_shard((), recipe_version, feature_dim=feature_dim))
        shards = [
            self.reduce_shard(items, recipe_version, shard_label=tid, feature_dim=feature_dim)
            for tid, items in sorted(buckets.items())
        ]
        return self.finalize_moments(merge_shard_states(shards))
