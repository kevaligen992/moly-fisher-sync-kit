from __future__ import annotations

import json
import sqlite3
import threading
import time
from typing import Any

from .contracts import (
    BatchReceipt, CheckpointSnapshot, IdempotencyConflictError,
    LedgerNotFoundError, OptimisticLockError, RecipeRecord, RetractionRecord,
)

SCHEMA_SQL = (
    "CREATE TABLE IF NOT EXISTS recipes (recipe_version TEXT PRIMARY KEY, config_json TEXT NOT NULL, is_active INTEGER NOT NULL DEFAULT 1, created_at_ms INTEGER NOT NULL);"
    "CREATE TABLE IF NOT EXISTS checkpoints (checkpoint_id INTEGER PRIMARY KEY AUTOINCREMENT, recipe_version TEXT NOT NULL, step_index INTEGER NOT NULL, lock_version INTEGER NOT NULL UNIQUE, weights_json TEXT NOT NULL, bias REAL NOT NULL, accumulated_weight REAL NOT NULL, batch_id TEXT NOT NULL, batch_digest TEXT NOT NULL, audit_summary_json TEXT NOT NULL, created_at_ms INTEGER NOT NULL);"
    "CREATE TABLE IF NOT EXISTS batch_receipts (batch_id TEXT PRIMARY KEY, recipe_version TEXT NOT NULL, window_id TEXT NOT NULL, payload_digest TEXT NOT NULL, status TEXT NOT NULL, checkpoint_id INTEGER NOT NULL, raw_payload_json TEXT NOT NULL, created_at_ms INTEGER NOT NULL, retracted_at_ms INTEGER);"
    "CREATE TABLE IF NOT EXISTS retraction_log (retraction_id INTEGER PRIMARY KEY AUTOINCREMENT, batch_id TEXT NOT NULL, reason TEXT NOT NULL, from_checkpoint_id INTEGER NOT NULL, to_checkpoint_id INTEGER NOT NULL, replayed_batch_ids_json TEXT NOT NULL, created_at_ms INTEGER NOT NULL, scope TEXT NOT NULL DEFAULT 'full_batch', affected_tubes_json TEXT NOT NULL DEFAULT '[]', idempotency_key TEXT);"
)

# Columns added after the initial environment snapshot; applied idempotently for pre-existing DB files.
_RETRACTION_MIGRATIONS: tuple[tuple[str, str], ...] = (
    ("scope", "ALTER TABLE retraction_log ADD COLUMN scope TEXT NOT NULL DEFAULT 'full_batch'"),
    ("affected_tubes_json", "ALTER TABLE retraction_log ADD COLUMN affected_tubes_json TEXT NOT NULL DEFAULT '[]'"),
    ("idempotency_key", "ALTER TABLE retraction_log ADD COLUMN idempotency_key TEXT"),
)


def _ensure_retraction_columns(conn: sqlite3.Connection) -> None:
    existing = {row["name"] for row in conn.execute("PRAGMA table_info(retraction_log)").fetchall()}
    for column, ddl in _RETRACTION_MIGRATIONS:
        if column not in existing:
            conn.execute(ddl)
    conn.execute(
        "CREATE UNIQUE INDEX IF NOT EXISTS idx_retraction_idempotency_key "
        "ON retraction_log(idempotency_key) WHERE idempotency_key IS NOT NULL"
    )


def _now_ms() -> int:
    return int(time.time() * 1000)


class PowderLedgerService:
    """SQLite WAL ledger for reduction recipes, idempotent boat receipts, checkpoints, and rollbacks."""

    def __init__(self, db_path: str = ":memory:") -> None:
        self.db_path = db_path
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(db_path, check_same_thread=False, isolation_level=None)
        self._conn.row_factory = sqlite3.Row
        with self._lock:
            if db_path != ":memory:":
                self._conn.execute("PRAGMA journal_mode=WAL;")
                self._conn.execute("PRAGMA synchronous=NORMAL;")
            self._conn.execute("PRAGMA foreign_keys=ON;")
            self._conn.executescript(SCHEMA_SQL)
            _ensure_retraction_columns(self._conn)

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    def register_recipe(
        self, recipe_version: str, config: dict[str, Any], set_active: bool = True,
    ) -> tuple[RecipeRecord, bool]:
        if not recipe_version or not recipe_version.strip():
            raise ValueError("recipe_version must be non-empty")
        canonical_cfg = json.dumps(config, sort_keys=True, ensure_ascii=True)
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                row = self._conn.execute("SELECT * FROM recipes WHERE recipe_version = ?", (recipe_version,)).fetchone()
                if row is not None:
                    if row["config_json"] != canonical_cfg:
                        raise IdempotencyConflictError(f"Recipe {recipe_version} already registered with different configuration")
                    if set_active and not row["is_active"]:
                        self._conn.execute("UPDATE recipes SET is_active = 0")
                        self._conn.execute("UPDATE recipes SET is_active = 1 WHERE recipe_version = ?", (recipe_version,))
                    self._conn.execute("COMMIT")
                    return RecipeRecord(row["recipe_version"], json.loads(row["config_json"]), int(row["created_at_ms"]), True if set_active else bool(row["is_active"])), False
                if set_active:
                    self._conn.execute("UPDATE recipes SET is_active = 0")
                ts = _now_ms()
                self._conn.execute("INSERT INTO recipes VALUES (?, ?, ?, ?)", (recipe_version, canonical_cfg, 1 if set_active else 0, ts))
                self._conn.execute("COMMIT")
                return RecipeRecord(recipe_version, dict(config), ts, set_active), True
            except Exception:
                self._conn.execute("ROLLBACK")
                raise

    def get_recipe(self, recipe_version: str) -> RecipeRecord:
        with self._lock:
            row = self._conn.execute("SELECT * FROM recipes WHERE recipe_version = ?", (recipe_version,)).fetchone()
        if row is None:
            raise LedgerNotFoundError(f"Unknown recipe_version: {recipe_version}")
        return RecipeRecord(row["recipe_version"], json.loads(row["config_json"]), int(row["created_at_ms"]), bool(row["is_active"]))

    def get_active_recipe(self) -> RecipeRecord | None:
        with self._lock:
            row = self._conn.execute("SELECT * FROM recipes WHERE is_active = 1 ORDER BY created_at_ms DESC LIMIT 1").fetchone()
        return None if row is None else RecipeRecord(row["recipe_version"], json.loads(row["config_json"]), int(row["created_at_ms"]), True)

    def get_latest_lock_version(self) -> int:
        with self._lock:
            return int(self._conn.execute("SELECT COALESCE(MAX(lock_version), 0) AS lv FROM checkpoints").fetchone()["lv"])

    def get_latest_checkpoint(self, recipe_version: str | None = None) -> CheckpointSnapshot | None:
        items = self.list_checkpoints(recipe_version=recipe_version, limit=1)
        return items[0] if items else None

    def list_checkpoints(self, recipe_version: str | None = None, limit: int = 20) -> list[CheckpointSnapshot]:
        cap = max(1, limit)
        with self._lock:
            rows = (
                self._conn.execute("SELECT * FROM checkpoints WHERE recipe_version = ? ORDER BY checkpoint_id DESC LIMIT ?", (recipe_version, cap)).fetchall()
                if recipe_version
                else self._conn.execute("SELECT * FROM checkpoints ORDER BY checkpoint_id DESC LIMIT ?", (cap,)).fetchall()
            )
        return [self._row_to_checkpoint(r) for r in rows]

    def get_batch_receipt(self, batch_id: str) -> BatchReceipt | None:
        with self._lock:
            row = self._conn.execute("SELECT * FROM batch_receipts WHERE batch_id = ?", (batch_id,)).fetchone()
        return None if row is None else self._row_to_receipt(row)

    def list_committed_receipts(self, recipe_version: str) -> list[BatchReceipt]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM batch_receipts WHERE recipe_version = ? AND status = 'committed' ORDER BY created_at_ms ASC, batch_id ASC",
                (recipe_version,),
            ).fetchall()
        return [self._row_to_receipt(r) for r in rows]

    def _insert_checkpoint(
        self, recipe_version: str, step_index: int, lock_version: int, weights: tuple[float, ...],
        bias: float, accumulated_weight: float, batch_id: str, batch_digest: str, audit_summary: dict[str, Any], ts: int,
    ) -> CheckpointSnapshot:
        cur = self._conn.execute(
            "INSERT INTO checkpoints (recipe_version, step_index, lock_version, weights_json, bias, accumulated_weight, batch_id, batch_digest, audit_summary_json, created_at_ms) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (recipe_version, step_index, lock_version, json.dumps(list(weights), ensure_ascii=True), float(bias), float(accumulated_weight), batch_id, batch_digest, json.dumps(audit_summary, sort_keys=True, ensure_ascii=True), ts),
        )
        return CheckpointSnapshot(int(cur.lastrowid), recipe_version, step_index, lock_version, tuple(float(w) for w in weights), float(bias), float(accumulated_weight), batch_id, batch_digest, dict(audit_summary), ts)

    def commit_batch_checkpoint(
        self, batch_id: str, recipe_version: str, window_id: str, payload_digest: str,
        raw_payload: dict[str, Any], step_index: int, weights: tuple[float, ...], bias: float,
        accumulated_weight: float, audit_summary: dict[str, Any], expected_lock_version: int | None = None,
    ) -> tuple[CheckpointSnapshot, BatchReceipt, bool]:
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                existing = self._conn.execute("SELECT * FROM batch_receipts WHERE batch_id = ?", (batch_id,)).fetchone()
                if existing is not None:
                    if existing["payload_digest"] != payload_digest:
                        raise IdempotencyConflictError(f"Batch {batch_id} digest mismatch: existing receipt has different payload")
                    ckpt_row = self._conn.execute("SELECT * FROM checkpoints WHERE checkpoint_id = ?", (existing["checkpoint_id"],)).fetchone()
                    self._conn.execute("COMMIT")
                    return self._row_to_checkpoint(ckpt_row), self._row_to_receipt(existing), False

                cur_lv = int(self._conn.execute("SELECT COALESCE(MAX(lock_version), 0) AS lv FROM checkpoints").fetchone()["lv"])
                if expected_lock_version is not None and expected_lock_version != cur_lv:
                    raise OptimisticLockError(f"Optimistic lock conflict: expected {expected_lock_version}, actual {cur_lv}")

                ts = _now_ms()
                ckpt = self._insert_checkpoint(recipe_version, step_index, cur_lv + 1, weights, bias, accumulated_weight, batch_id, payload_digest, audit_summary, ts)
                self._conn.execute(
                    "INSERT INTO batch_receipts VALUES (?, ?, ?, ?, 'committed', ?, ?, ?, NULL)",
                    (batch_id, recipe_version, window_id, payload_digest, ckpt.checkpoint_id, json.dumps(raw_payload, sort_keys=True, ensure_ascii=True), ts),
                )
                self._conn.execute("COMMIT")
                return ckpt, BatchReceipt(batch_id, recipe_version, window_id, payload_digest, "committed", ckpt.checkpoint_id, dict(raw_payload), ts, None), True
            except Exception:
                self._conn.execute("ROLLBACK")
                raise

    def get_retraction(self, retraction_id: int) -> RetractionRecord | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM retraction_log WHERE retraction_id = ?", (retraction_id,),
            ).fetchone()
        return None if row is None else self._row_to_retraction(row)

    def get_retraction_for_batch(self, batch_id: str) -> RetractionRecord | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM retraction_log WHERE batch_id = ? ORDER BY retraction_id DESC LIMIT 1",
                (batch_id,),
            ).fetchone()
        return None if row is None else self._row_to_retraction(row)

    def record_retraction_checkpoint(
        self, retracted_batch_id: str, reason: str, recipe_version: str, new_step_index: int,
        new_weights: tuple[float, ...], new_bias: float, new_accumulated_weight: float,
        replayed_batch_ids: list[str], audit_summary: dict[str, Any], expected_lock_version: int | None = None,
        scope: str = "full_batch", affected_tubes: tuple[str, ...] = (),
        idempotency_key: str | None = None,
    ) -> tuple[CheckpointSnapshot, RetractionRecord, bool]:
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                # Idempotent retry path: a completed retraction with the same key returns the
                # original records verbatim, so a timed-out caller can safely re-issue the request.
                if idempotency_key is not None:
                    dup = self._conn.execute(
                        "SELECT * FROM retraction_log WHERE idempotency_key = ?", (idempotency_key,),
                    ).fetchone()
                    if dup is not None:
                        ckpt_row = self._conn.execute(
                            "SELECT * FROM checkpoints WHERE checkpoint_id = ?", (dup["to_checkpoint_id"],),
                        ).fetchone()
                        self._conn.execute("COMMIT")
                        return self._row_to_checkpoint(ckpt_row), self._row_to_retraction(dup), False

                target = self._conn.execute("SELECT * FROM batch_receipts WHERE batch_id = ?", (retracted_batch_id,)).fetchone()
                if target is None:
                    raise LedgerNotFoundError(f"Batch not found: {retracted_batch_id}")
                if target["status"] == "retracted":
                    existing = self._conn.execute(
                        "SELECT * FROM retraction_log WHERE batch_id = ? ORDER BY retraction_id DESC LIMIT 1",
                        (retracted_batch_id,),
                    ).fetchone()
                    if existing is not None:
                        ckpt_row = self._conn.execute(
                            "SELECT * FROM checkpoints WHERE checkpoint_id = ?", (existing["to_checkpoint_id"],),
                        ).fetchone()
                        self._conn.execute("COMMIT")
                        return self._row_to_checkpoint(ckpt_row), self._row_to_retraction(existing), False
                    raise IdempotencyConflictError(f"Batch {retracted_batch_id} has already been retracted")
                cur_lv = int(self._conn.execute("SELECT COALESCE(MAX(lock_version), 0) AS lv FROM checkpoints").fetchone()["lv"])
                if expected_lock_version is not None and expected_lock_version != cur_lv:
                    raise OptimisticLockError(f"Optimistic lock conflict on rollback: expected {expected_lock_version}, actual {cur_lv}")

                latest = self._conn.execute("SELECT checkpoint_id FROM checkpoints ORDER BY checkpoint_id DESC LIMIT 1").fetchone()
                from_id = int(latest["checkpoint_id"]) if latest else 0
                ts = _now_ms()
                self._conn.execute("UPDATE batch_receipts SET status = 'retracted', retracted_at_ms = ? WHERE batch_id = ?", (ts, retracted_batch_id))
                ckpt = self._insert_checkpoint(recipe_version, new_step_index, cur_lv + 1, new_weights, new_bias, new_accumulated_weight, f"rollback:{retracted_batch_id}", f"retracted:{retracted_batch_id}", audit_summary, ts)
                rcur = self._conn.execute(
                    "INSERT INTO retraction_log (batch_id, reason, from_checkpoint_id, to_checkpoint_id, replayed_batch_ids_json, created_at_ms, scope, affected_tubes_json, idempotency_key) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    (retracted_batch_id, reason, from_id, ckpt.checkpoint_id, json.dumps(replayed_batch_ids, ensure_ascii=True), ts,
                     scope, json.dumps(list(affected_tubes), ensure_ascii=True), idempotency_key),
                )
                self._conn.execute("COMMIT")
                row = self._conn.execute(
                    "SELECT * FROM retraction_log WHERE retraction_id = ?", (rcur.lastrowid,),
                ).fetchone()
                return ckpt, self._row_to_retraction(row), True
            except Exception:
                self._conn.execute("ROLLBACK")
                raise

    @staticmethod
    def _row_to_checkpoint(row: sqlite3.Row) -> CheckpointSnapshot:
        return CheckpointSnapshot(
            int(row["checkpoint_id"]), row["recipe_version"], int(row["step_index"]), int(row["lock_version"]),
            tuple(float(w) for w in json.loads(row["weights_json"])), float(row["bias"]),
            float(row["accumulated_weight"]), row["batch_id"], row["batch_digest"],
            json.loads(row["audit_summary_json"]), int(row["created_at_ms"]),
        )

    @staticmethod
    def _row_to_retraction(row: sqlite3.Row) -> RetractionRecord:
        columns = row.keys()
        return RetractionRecord(
            int(row["retraction_id"]), row["batch_id"], row["reason"],
            int(row["from_checkpoint_id"]), int(row["to_checkpoint_id"]),
            tuple(json.loads(row["replayed_batch_ids_json"])), int(row["created_at_ms"]),
            scope=str(row["scope"]) if "scope" in columns else "full_batch",
            affected_tubes=tuple(json.loads(row["affected_tubes_json"])) if "affected_tubes_json" in columns else (),
            idempotency_key=(row["idempotency_key"] if "idempotency_key" in columns else None),
        )

    @staticmethod
    def _row_to_receipt(row: sqlite3.Row) -> BatchReceipt:
        return BatchReceipt(
            row["batch_id"], row["recipe_version"], row["window_id"], row["payload_digest"],
            row["status"], int(row["checkpoint_id"]), json.loads(row["raw_payload_json"]),
            int(row["created_at_ms"]), None if row["retracted_at_ms"] is None else int(row["retracted_at_ms"]),
        )
