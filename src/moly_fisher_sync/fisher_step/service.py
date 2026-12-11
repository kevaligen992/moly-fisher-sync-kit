from __future__ import annotations

from fractions import Fraction
from typing import Iterable, Sequence

from moly_fisher_sync.furnace_guard.contracts import GuardDecision
from moly_fisher_sync.hydro_scale.service import safe_l2_norm
from .contracts import (
    FisherStepConfig, GradientAccumulatorState, ModelParameters,
    RecipeVersionMismatchError, StepCommitResult,
)


def predict_fisher_grain(params: ModelParameters, scaled_features: Sequence[float]) -> float:
    if len(scaled_features) != len(params.weights):
        raise ValueError("Feature dimension mismatch against ModelParameters")
    total = Fraction(params.bias)
    for w, x in zip(params.weights, scaled_features):
        total += Fraction(w) * Fraction(x)
    return float(total)


def huber_loss_and_grad(residual: Fraction, delta: Fraction) -> tuple[Fraction, Fraction]:
    """Compute exact rational Huber loss and derivative w.r.t. prediction error (pred - target)."""
    abs_r = -residual if residual < 0 else residual
    if abs_r <= delta:
        return (residual * residual) / Fraction(2), residual
    return delta * (abs_r - (delta / Fraction(2))), (delta if residual > 0 else -delta)


def merge_gradient_accumulators(accumulators: Iterable[GradientAccumulatorState]) -> GradientAccumulatorState:
    items = list(accumulators)
    if not items:
        raise ValueError("Cannot merge empty gradient accumulators")
    recipe_version, dim = items[0].recipe_version, items[0].feature_dim
    for acc in items[1:]:
        if acc.recipe_version != recipe_version:
            raise RecipeVersionMismatchError(f"Cannot merge accumulators across versions: {recipe_version} vs {acc.recipe_version}")
        if acc.feature_dim != dim:
            raise ValueError("Gradient accumulator feature_dim mismatch")
    return GradientAccumulatorState(
        recipe_version=recipe_version, feature_dim=dim,
        micro_batch_count=sum(a.micro_batch_count for a in items),
        sample_count=sum(a.sample_count for a in items),
        weight_sum=sum((a.weight_sum for a in items), Fraction(0)),
        grad_weights_num=tuple(sum((a.grad_weights_num[j] for a in items), Fraction(0)) for j in range(dim)),
        grad_bias_num=sum((a.grad_bias_num for a in items), Fraction(0)),
        loss_num=sum((a.loss_num for a in items), Fraction(0)),
        reset_count=sum(a.reset_count for a in items),
    )


class FisherStepService:
    """Recipe-bound micro-batch Huber regression gradient accumulator with exact rational invariance."""

    def __init__(self, config: FisherStepConfig) -> None:
        self.config = config
        self._accumulator = GradientAccumulatorState.empty(config.recipe_version, config.feature_dim)

    @property
    def accumulator(self) -> GradientAccumulatorState:
        return self._accumulator

    def reset_buffer(self, new_recipe_version: str | None = None) -> GradientAccumulatorState:
        target_ver = new_recipe_version or self.config.recipe_version
        self._accumulator = GradientAccumulatorState.empty(
            target_ver, self.config.feature_dim, self._accumulator.reset_count + 1,
        )
        return self._accumulator

    def switch_recipe(self, new_config: FisherStepConfig) -> GradientAccumulatorState:
        """Switch to a new recipe version and forcibly clear any buffered gradients."""
        self.config = new_config
        return self.reset_buffer(new_config.recipe_version)

    def accumulate_micro_batch(
        self, decisions: Iterable[GuardDecision], params: ModelParameters,
        reset_on_version_change: bool = False,
    ) -> tuple[GradientAccumulatorState, bool]:
        buffer_reset = False
        if params.recipe_version != self._accumulator.recipe_version:
            if not reset_on_version_change:
                raise RecipeVersionMismatchError(
                    f"Parameters recipe_version={params.recipe_version} conflicts with {self._accumulator.recipe_version}"
                )
            self.config = FisherStepConfig(
                recipe_version=params.recipe_version, learning_rate=self.config.learning_rate,
                huber_delta=self.config.huber_delta, max_grad_norm=self.config.max_grad_norm,
                l2_regularization=self.config.l2_regularization, feature_dim=len(params.weights),
            )
            self.reset_buffer(params.recipe_version)
            buffer_reset = True

        w_q_vec = tuple(Fraction(w) for w in params.weights)
        b_q, delta_q = Fraction(params.bias), Fraction(self.config.huber_delta)
        dim = self._accumulator.feature_dim
        gw_acc = list(self._accumulator.grad_weights_num)
        gb_acc, loss_acc = self._accumulator.grad_bias_num, self._accumulator.loss_num
        weight_acc, sample_acc = self._accumulator.weight_sum, self._accumulator.sample_count

        for dec in decisions:
            scaled = dec.scaled_boat
            if scaled.recipe_version != self._accumulator.recipe_version:
                if not reset_on_version_change:
                    raise RecipeVersionMismatchError(
                        f"Boat {scaled.boat.boat_id} recipe_version={scaled.recipe_version} conflicts with {self._accumulator.recipe_version}"
                    )
                self.reset_buffer(scaled.recipe_version)
                buffer_reset = True
                gw_acc = [Fraction(0)] * dim
                gb_acc = loss_acc = weight_acc = Fraction(0)
                sample_acc = 0

            if not dec.is_included or scaled.target_grain_um is None:
                continue
            sw = Fraction(dec.effective_weight)
            if sw <= 0:
                continue

            x_q = tuple(Fraction(v) for v in scaled.scaled_features)
            pred_q = b_q + sum((w_q_vec[j] * x_q[j] for j in range(dim)), Fraction(0))
            sample_loss, dloss = huber_loss_and_grad(pred_q - Fraction(scaled.target_grain_um), delta_q)
            weight_acc += sw
            loss_acc += sw * sample_loss
            gb_acc += sw * dloss
            for j in range(dim):
                gw_acc[j] += sw * dloss * x_q[j]
            sample_acc += 1

        self._accumulator = GradientAccumulatorState(
            recipe_version=self._accumulator.recipe_version, feature_dim=dim,
            micro_batch_count=self._accumulator.micro_batch_count + 1, sample_count=sample_acc,
            weight_sum=weight_acc, grad_weights_num=tuple(gw_acc),
            grad_bias_num=gb_acc, loss_num=loss_acc, reset_count=self._accumulator.reset_count,
        )
        return self._accumulator, buffer_reset

    def commit_step(
        self, params: ModelParameters, external_accumulator: GradientAccumulatorState | None = None,
        buffer_reset_triggered: bool = False,
    ) -> StepCommitResult:
        acc = external_accumulator if external_accumulator is not None else self._accumulator
        if params.recipe_version != acc.recipe_version:
            raise RecipeVersionMismatchError(f"Cannot commit {acc.recipe_version} onto {params.recipe_version}")

        if acc.weight_sum <= 0 or acc.sample_count == 0:
            if external_accumulator is None:
                self._accumulator = GradientAccumulatorState.empty(acc.recipe_version, acc.feature_dim, acc.reset_count)
            return StepCommitResult(params, params, 0.0, 0.0, 0.0, False, 0, 0.0, buffer_reset_triggered)

        l2_q = Fraction(self.config.l2_regularization)
        mean_gw_q = [(acc.grad_weights_num[j] / acc.weight_sum) + (l2_q * Fraction(params.weights[j])) for j in range(acc.feature_dim)]
        grad_floats = [float(g) for g in mean_gw_q] + [float(acc.grad_bias_num / acc.weight_sum)]
        raw_norm = safe_l2_norm(grad_floats)
        clip_limit = self.config.max_grad_norm
        was_clipped = raw_norm > clip_limit and raw_norm > 0.0
        scale = (clip_limit / raw_norm) if was_clipped else 1.0
        lr = self.config.learning_rate

        updated = ModelParameters(
            recipe_version=params.recipe_version, step_index=params.step_index + 1,
            weights=tuple(params.weights[j] - (lr * grad_floats[j] * scale) for j in range(acc.feature_dim)),
            bias=params.bias - (lr * grad_floats[-1] * scale),
        )
        if external_accumulator is None:
            self._accumulator = GradientAccumulatorState.empty(acc.recipe_version, acc.feature_dim, acc.reset_count)

        return StepCommitResult(
            previous_params=params, updated_params=updated,
            mean_huber_loss=float(acc.loss_num / acc.weight_sum),
            raw_grad_norm=raw_norm, clipped_grad_norm=(clip_limit if was_clipped else raw_norm),
            was_clipped=was_clipped, effective_sample_count=acc.sample_count,
            accumulated_weight=float(acc.weight_sum), buffer_reset_triggered=buffer_reset_triggered,
        )
