from __future__ import annotations

import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any
from urllib.parse import parse_qs, urlparse

from .fisher_step.contracts import RecipeVersionMismatchError
from .pipeline import FurnaceSyncPipeline
from .powder_ledger.contracts import (
    IdempotencyConflictError,
    LedgerNotFoundError,
    OptimisticLockError,
)

ROUTE_TABLE: tuple[dict[str, str], ...] = (
    {"method": "GET", "path": "/healthz", "summary": "Service health, active recipe version, and lock version"},
    {"method": "GET", "path": "/routes", "summary": "Registered HTTP API route directory"},
    {"method": "POST", "path": "/v1/furnace/recipes", "summary": "Register or activate a hydrogen reduction recipe version"},
    {"method": "POST", "path": "/v1/furnace/batches", "summary": "Submit a four-tube boat batch for micro-batch gradient accumulation"},
    {"method": "GET", "path": "/v1/furnace/snapshots", "summary": "Query latest and historical Fisher grain model checkpoints"},
    {"method": "POST", "path": "/v1/furnace/rollback", "summary": "Retract a late or contaminated batch and rebuild a consistent checkpoint"},
)


class FurnaceHttpRouter:
    """Protocol-agnostic JSON request dispatcher backing the stdlib ThreadingHTTPServer."""

    def __init__(self, pipeline: FurnaceSyncPipeline) -> None:
        self.pipeline = pipeline

    def dispatch(
        self,
        method: str,
        raw_path: str,
        body: bytes = b"",
    ) -> tuple[int, dict[str, Any]]:
        parsed = urlparse(raw_path)
        path = parsed.path.rstrip("/") or "/"
        query = parse_qs(parsed.query)

        try:
            if method == "GET" and path == "/healthz":
                return 200, self.pipeline.health_status()
            if method == "GET" and path == "/routes":
                return 200, {"service": "moly_fisher_sync", "routes": list(ROUTE_TABLE)}
            if method == "GET" and path == "/v1/furnace/snapshots":
                recipe_ver = query.get("recipe_version", [None])[0]
                limit_raw = query.get("limit", ["20"])[0]
                limit = int(limit_raw)
                if limit < 1 or limit > 200:
                    raise ValueError("limit must be between 1 and 200")
                return 200, self.pipeline.get_snapshots(recipe_version=recipe_ver, limit=limit)

            if method == "POST" and path == "/v1/furnace/recipes":
                payload = self._decode_json(body)
                recipe_ver = payload.get("recipe_version")
                if not recipe_ver:
                    raise ValueError("recipe_version is required")
                set_active = bool(payload.get("set_active", True))
                overrides = {
                    k: v for k, v in payload.items()
                    if k not in {"recipe_version", "set_active"}
                }
                result = self.pipeline.register_recipe(
                    recipe_version=str(recipe_ver),
                    overrides=overrides,
                    set_active=set_active,
                )
                return (201 if result["created"] else 200), result

            if method == "POST" and path == "/v1/furnace/batches":
                payload = self._decode_json(body)
                result = self.pipeline.process_batch(payload)
                status_code = 200 if result.get("idempotent_replay") else 201
                return status_code, result

            if method == "POST" and path == "/v1/furnace/rollback":
                payload = self._decode_json(body)
                batch_id = payload.get("batch_id")
                if not batch_id:
                    raise ValueError("batch_id is required")
                reason = str(payload.get("reason", "late_shard_retraction"))
                expected_lv = payload.get("expected_lock_version")
                scope = payload.get("scope")
                idempotency_key = payload.get("idempotency_key")
                result = self.pipeline.rollback_batch(
                    batch_id=str(batch_id),
                    reason=reason,
                    expected_lock_version=None if expected_lv is None else int(expected_lv),
                    scope=None if scope is None else str(scope),
                    idempotency_key=None if idempotency_key is None else str(idempotency_key),
                )
                return 200, result

            return 404, {"error": "not_found", "message": f"Unknown route: {method} {path}"}
        except (IdempotencyConflictError, OptimisticLockError, RecipeVersionMismatchError) as exc:
            return 409, {"error": type(exc).__name__, "message": str(exc)}
        except LedgerNotFoundError as exc:
            return 404, {"error": "not_found", "message": str(exc)}
        except (ValueError, TypeError, json.JSONDecodeError) as exc:
            return 400, {"error": "bad_request", "message": str(exc)}

    @staticmethod
    def _decode_json(body: bytes) -> dict[str, Any]:
        if not body:
            return {}
        parsed = json.loads(body.decode("utf-8"))
        if not isinstance(parsed, dict):
            raise ValueError("JSON body must be an object")
        return parsed


def create_http_server(
    pipeline: FurnaceSyncPipeline,
    host: str = "127.0.0.1",
    port: int = 8080,
) -> ThreadingHTTPServer:
    router = FurnaceHttpRouter(pipeline)

    class FurnaceRequestHandler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            status, payload = router.dispatch("GET", self.path)
            self._write_json(status, payload)

        def do_POST(self) -> None:
            content_length = int(self.headers.get("Content-Length", "0"))
            raw_body = self.rfile.read(content_length) if content_length > 0 else b""
            status, payload = router.dispatch("POST", self.path, raw_body)
            self._write_json(status, payload)

        def _write_json(self, status_code: int, payload: dict[str, Any]) -> None:
            encoded = json.dumps(payload, ensure_ascii=False, sort_keys=True).encode("utf-8")
            self.send_response(status_code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(encoded)))
            self.end_headers()
            self.wfile.write(encoded)

        def log_message(self, format: str, *args: Any) -> None:
            return

    return ThreadingHTTPServer((host, port), FurnaceRequestHandler)
