from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from typing import Any


class RecipeVersionMismatchError(ValueError):
    """Raised when attempting to mix gradients or batches across different recipe versions."""


@dataclass(frozen=True)
class FisherStepConfig:
    recipe_version: str
    learning_rate: float = 0.04
    huber_delta: float = 0.75
    max_grad_norm: float = 1.5
    l2_regularization: float = 0.002
    feature_dim: int = 6

    def __post_init__(self) -> None:
        if not self.recipe_version or not self.recipe_version.strip():
            raise ValueError("recipe_version must be non-empty")
        if self.learning_rate <= 0.0 or self.huber_delta <= 0.0 or self.max_grad_norm <= 0.0:
            raise ValueError("learning_rate, huber_delta, and max_grad_norm must be > 0")
        if self.l2_regularization < 0.0:
            raise ValueError("l2_regularization must be >= 0")


@dataclass(frozen=True)
class ModelParameters:
    recipe_version: str
    step_index: int
    weights: tuple[float, ...]
    bias: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "recipe_version": self.recipe_version, "step_index": self.step_index,
            "weights": list(self.weights), "bias": self.bias,
        }


@dataclass(frozen=True)
class GradientAccumulatorState:
    recipe_version: str
    feature_dim: int
    micro_batch_count: int
    sample_count: int
    weight_sum: Fraction
    grad_weights_num: tuple[Fraction, ...]
    grad_bias_num: Fraction
    loss_num: Fraction
    reset_count: int = 0

    @classmethod
    def empty(cls, recipe_version: str, feature_dim: int = 6, reset_count: int = 0) -> GradientAccumulatorState:
        z = Fraction(0)
        return cls(recipe_version, feature_dim, 0, 0, z, tuple(z for _ in range(feature_dim)), z, z, reset_count)


@dataclass(frozen=True)
class StepCommitResult:
    previous_params: ModelParameters
    updated_params: ModelParameters
    mean_huber_loss: float
    raw_grad_norm: float
    clipped_grad_norm: float
    was_clipped: bool
    effective_sample_count: int
    accumulated_weight: float
    buffer_reset_triggered: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "recipe_version": self.updated_params.recipe_version,
            "step_index": self.updated_params.step_index,
            "mean_huber_loss": self.mean_huber_loss, "raw_grad_norm": self.raw_grad_norm,
            "clipped_grad_norm": self.clipped_grad_norm, "was_clipped": self.was_clipped,
            "effective_sample_count": self.effective_sample_count,
            "accumulated_weight": self.accumulated_weight,
            "buffer_reset_triggered": self.buffer_reset_triggered,
        }
