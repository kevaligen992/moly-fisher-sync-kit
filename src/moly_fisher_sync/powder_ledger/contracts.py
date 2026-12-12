from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


class OptimisticLockError(RuntimeError):
    """Raised when checkpoint commit expected_lock_version does not match current ledger state."""


class IdempotencyConflictError(ValueError):
    """Raised when a duplicate batch_id is submitted with a conflicting payload digest."""


class LedgerNotFoundError(KeyError):
    """Raised when a requested recipe, batch receipt, or checkpoint does not exist."""


@dataclass(frozen=True)
class RecipeRecord:
    recipe_version: str
    config: dict[str, Any]
    created_at_ms: int
    is_active: bool = True

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class CheckpointSnapshot:
    checkpoint_id: int
    recipe_version: str
    step_index: int
    lock_version: int
    weights: tuple[float, ...]
    bias: float
    accumulated_weight: float
    batch_id: str
    batch_digest: str
    audit_summary: dict[str, Any] = field(default_factory=dict)
    created_at_ms: int = 0

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["weights"] = list(self.weights)
        return d


@dataclass(frozen=True)
class BatchReceipt:
    batch_id: str
    recipe_version: str
    window_id: str
    payload_digest: str
    status: str
    checkpoint_id: int
    raw_payload: dict[str, Any]
    created_at_ms: int
    retracted_at_ms: int | None = None

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d.pop("raw_payload", None)
        return d


@dataclass(frozen=True)
class RetractionRecord:
    retraction_id: int
    batch_id: str
    reason: str
    from_checkpoint_id: int
    to_checkpoint_id: int
    replayed_batch_ids: tuple[str, ...]
    created_at_ms: int
    scope: str = "full_batch"
    affected_tubes: tuple[str, ...] = ()
    idempotency_key: str | None = None

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["replayed_batch_ids"] = list(self.replayed_batch_ids)
        d["affected_tubes"] = list(self.affected_tubes)
        return d
