from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

VALID_TUBE_IDS: tuple[str, ...] = ("T1", "T2", "T3", "T4")
FEATURE_NAMES: tuple[str, ...] = (
    "zone1_temp_c", "zone2_temp_c", "hydrogen_dewpoint_c",
    "bed_thickness_mm", "push_interval_min", "hydrogen_flow_nm3h",
)


@dataclass(frozen=True)
class PushWindowSpec:
    window_id: str
    window_start_ms: int
    window_end_ms: int
    recipe_version: str
    micro_batch_size: int = 8

    def __post_init__(self) -> None:
        if not self.window_id or not self.window_id.strip():
            raise ValueError("window_id must be non-empty")
        if self.window_end_ms <= self.window_start_ms:
            raise ValueError("window_end_ms must be strictly greater than window_start_ms")
        if not self.recipe_version or not self.recipe_version.strip():
            raise ValueError("recipe_version must be non-empty")
        if self.micro_batch_size < 1:
            raise ValueError("micro_batch_size must be >= 1")

    def contains_ts(self, push_ts_ms: int) -> bool:
        return self.window_start_ms <= push_ts_ms < self.window_end_ms


@dataclass(frozen=True)
class BoatRecord:
    boat_id: str
    tube_id: str
    boat_seq: int
    push_ts_ms: int
    window_id: str
    recipe_version: str
    features: tuple[float | None, ...]
    fisher_grain_um: float | None
    powder_mass_kg: float = 4.2
    is_empty_boat: bool = False
    is_padding: bool = False
    sample_weight: float = 1.0
    active_mask: bool = True

    def __post_init__(self) -> None:
        if not self.boat_id or not self.boat_id.strip():
            raise ValueError("boat_id must be non-empty")
        if self.tube_id not in VALID_TUBE_IDS:
            raise ValueError(f"Unsupported tube_id: {self.tube_id}")
        if self.boat_seq < 0:
            raise ValueError("boat_seq must be non-negative")
        if len(self.features) != len(FEATURE_NAMES):
            raise ValueError(f"Expected {len(FEATURE_NAMES)} features, got {len(self.features)}")
        if self.sample_weight < 0.0:
            raise ValueError("sample_weight must be non-negative")

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["features"] = list(self.features)
        return data


@dataclass(frozen=True)
class MicroBatch:
    batch_index: int
    recipe_version: str
    window_id: str
    records: tuple[BoatRecord, ...]
    active_count: int
    padded_count: int
    empty_boat_count: int


@dataclass(frozen=True)
class IngestedBatch:
    batch_id: str
    window: PushWindowSpec
    all_records: tuple[BoatRecord, ...]
    active_records: tuple[BoatRecord, ...]
    micro_batches: tuple[MicroBatch, ...]
    clipped_out_count: int
    empty_boat_count: int
    padding_slot_count: int
    duplicate_boat_count: int
    payload_digest: str
    tube_counts: dict[str, int] = field(default_factory=dict)
