from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from moly_fisher_sync.hydro_scale.contracts import ScaledBoat

DEFAULT_PHYSICAL_BOUNDS: dict[str, tuple[float, float]] = {
    "zone1_temp_c": (420.0, 980.0), "zone2_temp_c": (650.0, 1220.0),
    "hydrogen_dewpoint_c": (-65.0, 28.0), "bed_thickness_mm": (2.0, 65.0),
    "push_interval_min": (4.0, 90.0), "hydrogen_flow_nm3h": (2.0, 120.0),
    "fisher_grain_um": (0.5, 22.0),
}
DEFAULT_COARSE_REGIME: dict[str, float] = {
    "min_dewpoint_c": 2.0, "min_zone2_temp_c": 940.0,
    "min_bed_thickness_mm": 22.0, "min_fisher_grain_um": 5.5, "max_fisher_grain_um": 18.0,
}
DEFAULT_DRIFT_LIMITS: dict[str, float] = {
    "max_peer_temp_delta_c": 85.0, "max_step_jump_c": 120.0,
    "quarantine_weight": 0.0, "soft_downweight": 0.25,
}


@dataclass(frozen=True)
class GuardPolicy:
    physical_bounds: dict[str, tuple[float, float]] = field(default_factory=lambda: dict(DEFAULT_PHYSICAL_BOUNDS))
    coarse_regime: dict[str, float] = field(default_factory=lambda: dict(DEFAULT_COARSE_REGIME))
    drift_limits: dict[str, float] = field(default_factory=lambda: dict(DEFAULT_DRIFT_LIMITS))
    allow_coarse_high_dewpoint: bool = True

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> GuardPolicy:
        raw_bounds = data.get("physical_bounds") or DEFAULT_PHYSICAL_BOUNDS
        return cls(
            physical_bounds={k: (float(v[0]), float(v[1])) for k, v in raw_bounds.items()},
            coarse_regime={k: float(v) for k, v in (data.get("coarse_high_dewpoint_regime") or DEFAULT_COARSE_REGIME).items()},
            drift_limits={k: float(v) for k, v in (data.get("tube_drift_limits") or DEFAULT_DRIFT_LIMITS).items()},
            allow_coarse_high_dewpoint=True,
        )


@dataclass(frozen=True)
class GuardDecision:
    scaled_boat: ScaledBoat
    status: str
    weight_factor: float
    effective_weight: float
    reason: str
    regime_tag: str = "standard"

    @property
    def is_included(self) -> bool:
        return self.effective_weight > 0.0 and self.scaled_boat.is_trainable


@dataclass(frozen=True)
class TubeHealthStatus:
    tube_id: str
    active_count: int
    median_zone2_c: float | None
    peer_delta_c: float
    spike_count: int
    drifted: bool


@dataclass(frozen=True)
class GuardReport:
    decisions: tuple[GuardDecision, ...]
    tube_health: dict[str, TubeHealthStatus]
    accepted_count: int
    coarse_tail_preserved_count: int
    downweighted_count: int
    quarantined_count: int
    inactive_skipped_count: int

    def to_summary(self) -> dict[str, Any]:
        return {
            "accepted_count": self.accepted_count,
            "coarse_tail_preserved_count": self.coarse_tail_preserved_count,
            "downweighted_count": self.downweighted_count,
            "quarantined_count": self.quarantined_count,
            "inactive_skipped_count": self.inactive_skipped_count,
            "drifted_tubes": sorted(tid for tid, st in self.tube_health.items() if st.drifted),
        }
