from __future__ import annotations

import io
import json
import threading
import unittest
import urllib.request
from contextlib import redirect_stdout

from moly_fisher_sync.cli import main as cli_main
from moly_fisher_sync.grain_audit import generate_synthetic_boats
from moly_fisher_sync.http_api import FurnaceHttpRouter, create_http_server
from moly_fisher_sync.pipeline import FurnaceSyncPipeline


def _batch_payload(batch_id: str, recipe_version: str = "r2026.1", offset: int = 0) -> dict:
    window_start = 1700000000000
    boats = generate_synthetic_boats(
        boat_count=8,
        recipe_version=recipe_version,
        window_id=f"W-{batch_id}",
        window_start_ms=window_start,
        seed=1402 + offset,
    )
    return {
        "batch_id": batch_id,
        "recipe_version": recipe_version,
        "window_id": f"W-{batch_id}",
        "window_start_ms": window_start,
        "window_end_ms": window_start + 1800000,
        "micro_batch_size": 4,
        "boats": [b.to_dict() for b in boats],
    }


class TestApiAndCli(unittest.TestCase):
    def setUp(self) -> None:
        self.pipeline = FurnaceSyncPipeline(db_path=":memory:")
        self.router = FurnaceHttpRouter(self.pipeline)

    def tearDown(self) -> None:
        self.pipeline.close()

    def test_healthz_and_routes_endpoints(self) -> None:
        code_h, health = self.router.dispatch("GET", "/healthz")
        self.assertEqual(code_h, 200)
        self.assertEqual(health["status"], "ok")
        self.assertEqual(health["active_recipe_version"], "r2026.1")

        code_r, routes = self.router.dispatch("GET", "/routes")
        self.assertEqual(code_r, 200)
        paths = {r["path"] for r in routes["routes"]}
        self.assertIn("/v1/furnace/batches", paths)
        self.assertIn("/v1/furnace/rollback", paths)
        self.assertIn("/v1/furnace/recipes", paths)

    def test_recipes_batches_snapshots_and_idempotency_http_flow(self) -> None:
        recipe_body = json.dumps({"recipe_version": "r2026.2", "learning_rate": 0.03}).encode("utf-8")
        code, rec_resp = self.router.dispatch("POST", "/v1/furnace/recipes", recipe_body)
        self.assertEqual(code, 201)
        self.assertTrue(rec_resp["created"])

        payload = _batch_payload("http-b1", recipe_version="r2026.2")
        body = json.dumps(payload).encode("utf-8")
        c1, r1 = self.router.dispatch("POST", "/v1/furnace/batches", body)
        self.assertEqual(c1, 201)
        self.assertFalse(r1["idempotent_replay"])

        c2, r2 = self.router.dispatch("POST", "/v1/furnace/batches", body)
        self.assertEqual(c2, 200)
        self.assertTrue(r2["idempotent_replay"])

        cs, snaps = self.router.dispatch("GET", "/v1/furnace/snapshots?recipe_version=r2026.2&limit=5")
        self.assertEqual(cs, 200)
        self.assertEqual(snaps["count"], 1)
        self.assertEqual(snaps["latest"]["batch_id"], "http-b1")

    def test_rollback_and_optimistic_lock_conflict_via_http(self) -> None:
        b1 = _batch_payload("rb-http-1", offset=1)
        b2 = _batch_payload("rb-http-2", offset=2)
        c1, r1 = self.router.dispatch("POST", "/v1/furnace/batches", json.dumps(b1).encode("utf-8"))
        c2, _ = self.router.dispatch("POST", "/v1/furnace/batches", json.dumps(b2).encode("utf-8"))
        self.assertEqual((c1, c2), (201, 201))

        stale = json.dumps({"batch_id": "rb-http-2", "expected_lock_version": 0}).encode("utf-8")
        c_conflict, _ = self.router.dispatch("POST", "/v1/furnace/rollback", stale)
        self.assertEqual(c_conflict, 409)

        ok_rb = json.dumps({"batch_id": "rb-http-2", "reason": "late_sensor_fault", "expected_lock_version": 2}).encode("utf-8")
        c_ok, rb_resp = self.router.dispatch("POST", "/v1/furnace/rollback", ok_rb)
        self.assertEqual(c_ok, 200)

        # Clean-run reference: a brand new pipeline that only ever sees the surviving batch b1.
        clean = FurnaceSyncPipeline(db_path=":memory:")
        try:
            clean_resp = clean.process_batch(b1)
        finally:
            clean.close()
        self.assertEqual(rb_resp["checkpoint"]["weights"], clean_resp["checkpoint"]["weights"])
        self.assertEqual(rb_resp["checkpoint"]["bias"], clean_resp["checkpoint"]["bias"])
        self.assertEqual(rb_resp["checkpoint"]["step_index"], clean_resp["checkpoint"]["step_index"])
        # The system must hand back a verification voucher proving clean-run equivalence.
        self.assertTrue(rb_resp["verification"]["verified"])
        self.assertTrue(rb_resp["verification"]["clean_run_equivalence"]["weights_bit_identical"])

        # Timeout-driven retry is idempotent: same verdict, same checkpoint, no 409.
        c_retry, retry_resp = self.router.dispatch("POST", "/v1/furnace/rollback", ok_rb)
        self.assertEqual(c_retry, 200)
        self.assertTrue(retry_resp["idempotent_replay"])
        self.assertEqual(retry_resp["checkpoint"]["checkpoint_id"], rb_resp["checkpoint"]["checkpoint_id"])
        self.assertEqual(retry_resp["retraction"]["retraction_id"], rb_resp["retraction"]["retraction_id"])

    def test_bad_request_and_not_found_http_errors(self) -> None:
        c400, _ = self.router.dispatch("POST", "/v1/furnace/batches", b"{bad-json")
        self.assertEqual(c400, 400)
        c404, _ = self.router.dispatch("GET", "/v1/furnace/does-not-exist")
        self.assertEqual(c404, 404)

    def test_ephemeral_port_http_server_smoke(self) -> None:
        server = create_http_server(self.pipeline, host="127.0.0.1", port=0)
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/healthz", timeout=2) as resp:
                self.assertEqual(resp.status, 200)
                body = json.loads(resp.read().decode("utf-8"))
                self.assertEqual(body["status"], "ok")
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=2)

    def test_cli_demo_bench_and_fault_replay(self) -> None:
        for argv in (["demo"], ["bench", "--boats", "80", "--micro-size", "8"], ["fault-replay"]):
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = cli_main(argv)
            self.assertEqual(rc, 0)
            parsed = json.loads(buf.getvalue())
            self.assertEqual(parsed["command"], argv[0])
            if argv[0] == "fault-replay":
                self.assertTrue(parsed["all_passed"])


if __name__ == "__main__":
    unittest.main()
