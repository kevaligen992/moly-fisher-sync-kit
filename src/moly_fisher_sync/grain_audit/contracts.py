from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class ResidualReconciliation:
    recipe_version: str
    included_count: int
    total_weight: float
    pre_mae_um: float
    post_mae_um: float
    pre_rmse_um: float
    post_rmse_um: float
    delta_rmse_um: float
    max_abs_post_residual_um: float
    tube_post_mae_um: dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "recipe_version": self.recipe_version,
            "included_count": self.included_count,
            "total_weight": round(self.total_weight, 6),
            "pre_mae_um": round(self.pre_mae_um, 6),
            "post_mae_um": round(self.post_mae_um, 6),
            "pre_rmse_um": round(self.pre_rmse_um, 6),
            "post_rmse_um": round(self.post_rmse_um, 6),
            "delta_rmse_um": round(self.delta_rmse_um, 6),
            "max_abs_post_residual_um": round(self.max_abs_post_residual_um, 6),
            "tube_post_mae_um": {k: round(v, 6) for k, v in self.tube_post_mae_um.items()},
        }


@dataclass(frozen=True)
class FiveModeParityReport:
    modes: tuple[str, ...]
    passed: bool
    max_weight_diff: float
    max_bias_diff: float
    max_variance_diff: float
    signatures: dict[str, str]
    final_weights: tuple[float, ...]
    final_bias: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "modes": list(self.modes),
            "passed": self.passed,
            "max_weight_diff": self.max_weight_diff,
            "max_bias_diff": self.max_bias_diff,
            "max_variance_diff": self.max_variance_diff,
            "signatures": dict(self.signatures),
            "final_weights": list(self.final_weights),
            "final_bias": self.final_bias,
        }


@dataclass(frozen=True)
class BenchmarkResult:
    boat_count: int
    micro_batch_size: int
    micro_batch_count: int
    elapsed_ms: float
    throughput_boats_per_sec: float
    p95_ms: float
    peak_kb: float
    final_rmse_um: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "boat_count": self.boat_count,
            "micro_batch_size": self.micro_batch_size,
            "micro_batch_count": self.micro_batch_count,
            "elapsed_ms": round(self.elapsed_ms, 3),
            "throughput_boats_per_sec": round(self.throughput_boats_per_sec, 2),
            "p95_ms": round(self.p95_ms, 4),
            "peak_kb": round(self.peak_kb, 2),
            "final_rmse_um": round(self.final_rmse_um, 6),
        }
