from __future__ import annotations

import hashlib
import json
from typing import Any, Iterable, Mapping

from .contracts import (
    FEATURE_NAMES, VALID_TUBE_IDS, BoatRecord, IngestedBatch, MicroBatch, PushWindowSpec,
)


def canonical_boat_key(record: BoatRecord) -> tuple[str, str, str, int, str]:
    return (record.recipe_version, record.window_id, record.tube_id, record.boat_seq, record.boat_id)


def compute_batch_digest(recipe_version: str, window_id: str, records: Iterable[BoatRecord]) -> str:
    ordered = sorted(records, key=canonical_boat_key)
    items = [
        [
            r.boat_id, r.tube_id, r.boat_seq, r.push_ts_ms, r.window_id, r.recipe_version,
            [None if v is None else repr(v) for v in r.features],
            None if r.fisher_grain_um is None else repr(r.fisher_grain_um),
            repr(r.powder_mass_kg), r.is_empty_boat, r.is_padding, repr(r.sample_weight), r.active_mask,
        ]
        for r in ordered
    ]
    payload = json.dumps(
        {"recipe_version": recipe_version, "window_id": window_id, "records": items},
        separators=(",", ":"), ensure_ascii=True,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def pad_micro_batch(
    records: list[BoatRecord], target_size: int, window: PushWindowSpec, batch_index: int,
) -> tuple[BoatRecord, ...]:
    if target_size <= len(records):
        return tuple(records)
    padded = list(records)
    base_seq = max((r.boat_seq for r in records), default=0) + 1
    zeros = tuple(0.0 for _ in FEATURE_NAMES)
    for slot_idx in range(target_size - len(records)):
        padded.append(BoatRecord(
            boat_id=f"pad-{window.window_id}-{batch_index}-{slot_idx}",
            tube_id=VALID_TUBE_IDS[slot_idx % len(VALID_TUBE_IDS)],
            boat_seq=base_seq + slot_idx, push_ts_ms=window.window_start_ms,
            window_id=window.window_id, recipe_version=window.recipe_version,
            features=zeros, fisher_grain_um=None, powder_mass_kg=0.0,
            is_empty_boat=True, is_padding=True, sample_weight=0.0, active_mask=False,
        ))
    return tuple(padded)


class BoatIngestService:
    """Ingests four-tube reduction furnace boat push batches with strict boundary and mask semantics."""

    def parse_record(self, raw: Mapping[str, Any], default_window: PushWindowSpec) -> BoatRecord:
        raw_features = raw.get("features")
        if raw_features is None:
            raw_features = [raw.get(name) for name in FEATURE_NAMES]
        if len(raw_features) != len(FEATURE_NAMES):
            raise ValueError(f"Boat {raw.get('boat_id')} feature count mismatch")

        feats = tuple(None if v is None else float(v) for v in raw_features)
        raw_grain = raw.get("fisher_grain_um")
        grain_val = None if raw_grain is None else float(raw_grain)
        powder_mass = float(raw.get("powder_mass_kg", 4.2))
        is_padding = bool(raw.get("is_padding", False))
        is_empty = bool(raw.get("is_empty_boat", False)) or powder_mass <= 0.0
        sample_weight = float(raw.get("sample_weight", 1.0))
        active_mask = (not is_padding) and (not is_empty) and sample_weight > 0.0

        return BoatRecord(
            boat_id=str(raw["boat_id"]), tube_id=str(raw["tube_id"]),
            boat_seq=int(raw["boat_seq"]), push_ts_ms=int(raw["push_ts_ms"]),
            window_id=str(raw.get("window_id", default_window.window_id)),
            recipe_version=str(raw.get("recipe_version", default_window.recipe_version)),
            features=feats, fisher_grain_um=grain_val, powder_mass_kg=powder_mass,
            is_empty_boat=is_empty, is_padding=is_padding,
            sample_weight=0.0 if not active_mask else sample_weight, active_mask=active_mask,
        )

    def normalize_record(self, rec: BoatRecord) -> BoatRecord:
        is_empty = rec.is_empty_boat or rec.powder_mass_kg <= 0.0
        active = rec.active_mask and (not rec.is_padding) and (not is_empty) and rec.sample_weight > 0.0
        return BoatRecord(
            boat_id=rec.boat_id, tube_id=rec.tube_id, boat_seq=rec.boat_seq,
            push_ts_ms=rec.push_ts_ms, window_id=rec.window_id, recipe_version=rec.recipe_version,
            features=rec.features, fisher_grain_um=rec.fisher_grain_um,
            powder_mass_kg=rec.powder_mass_kg, is_empty_boat=is_empty, is_padding=rec.is_padding,
            sample_weight=0.0 if not active else rec.sample_weight, active_mask=active,
        )

    def ingest_batch(
        self, batch_id: str, raw_boats: Iterable[BoatRecord | Mapping[str, Any]],
        window: PushWindowSpec, pad_tail_micro_batch: bool = False,
    ) -> IngestedBatch:
        if not batch_id or not batch_id.strip():
            raise ValueError("batch_id must be non-empty")

        clipped_out = duplicate_count = empty_count = padding_count = 0
        seen_ids: set[str] = set()
        in_window: list[BoatRecord] = []

        for item in raw_boats:
            rec = self.normalize_record(item) if isinstance(item, BoatRecord) else self.parse_record(item, window)
            if rec.recipe_version != window.recipe_version:
                raise ValueError(
                    f"Boat {rec.boat_id} recipe_version={rec.recipe_version} "
                    f"conflicts with window recipe_version={window.recipe_version}"
                )
            if not window.contains_ts(rec.push_ts_ms):
                clipped_out += 1
                continue
            if rec.boat_id in seen_ids:
                duplicate_count += 1
                continue
            seen_ids.add(rec.boat_id)
            if rec.is_padding:
                padding_count += 1
            elif rec.is_empty_boat:
                empty_count += 1
            in_window.append(rec)

        canonical_all = tuple(sorted(in_window, key=canonical_boat_key))
        canonical_active = tuple(r for r in canonical_all if r.active_mask)
        micro_batches = self._pack_micro_batches(canonical_all, window, pad_tail_micro_batch)
        tube_counts = {tube: 0 for tube in VALID_TUBE_IDS}
        for rec in canonical_active:
            tube_counts[rec.tube_id] += 1

        digest = compute_batch_digest(window.recipe_version, window.window_id, canonical_active)
        return IngestedBatch(
            batch_id=batch_id, window=window, all_records=canonical_all,
            active_records=canonical_active, micro_batches=micro_batches,
            clipped_out_count=clipped_out, empty_boat_count=empty_count,
            padding_slot_count=padding_count, duplicate_boat_count=duplicate_count,
            payload_digest=digest, tube_counts=tube_counts,
        )

    def _pack_micro_batches(
        self, records: tuple[BoatRecord, ...], window: PushWindowSpec, pad_tail: bool,
    ) -> tuple[MicroBatch, ...]:
        if not records:
            return ()
        size = window.micro_batch_size
        batches: list[MicroBatch] = []
        for idx, offset in enumerate(range(0, len(records), size)):
            chunk = list(records[offset : offset + size])
            chunk_tuple = pad_micro_batch(chunk, size, window, idx) if pad_tail and len(chunk) < size else tuple(chunk)
            batches.append(MicroBatch(
                batch_index=idx, recipe_version=window.recipe_version, window_id=window.window_id,
                records=chunk_tuple,
                active_count=sum(1 for r in chunk_tuple if r.active_mask),
                padded_count=sum(1 for r in chunk_tuple if r.is_padding),
                empty_boat_count=sum(1 for r in chunk_tuple if r.is_empty_boat and not r.is_padding),
            ))
        return tuple(batches)
