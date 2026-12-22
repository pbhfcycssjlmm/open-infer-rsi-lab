# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Red-Green tests for Track G-LC Phase 3B zero-downtime elastic sleep/wake controller."""

from __future__ import annotations

import contextlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
import json
from pathlib import Path
import tempfile
import threading
import unittest

from ascend_vllm.devtools.cli import main as cli_main
from ascend_vllm.devtools.graph_lifecycle import run_elastic_role_rebind, run_elastic_sleep_cycle


class _MockCluster:
    """In-process mock for Rust proxy_rs + vLLM-Ascend worker endpoints."""

    def __init__(
        self,
        *,
        ready_peers: int = 2,
        stuck_active_reqs: int = 0,
        golden_reply: str = "42",
        support_rebind_v211: bool = True,
    ) -> None:
        self.events: list[str] = []
        self.slot_epoch = 1
        self.draining = False
        self.removed = False
        self.stuck_active_reqs = stuck_active_reqs
        self.ready_peers = ready_peers
        self.golden_reply = golden_reply
        self.support_rebind_v211 = support_rebind_v211
        self.asleep = False
        self.srv = self._start()

    def _start(self) -> ThreadingHTTPServer:
        cluster = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, _fmt: str, *_args: object) -> None:
                return

            def _send(self, code: int, body: dict) -> None:
                raw = json.dumps(body).encode("utf-8")
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def do_GET(self) -> None:
                if self.path == "/stats":
                    decs = []
                    if not cluster.removed:
                        decs.append({
                            "host": "127.0.0.1", "port": cluster.port, "slot_id": 0,
                            "slot_epoch": cluster.slot_epoch,
                            "state": "draining" if cluster.draining else "live",
                            "active_reqs": cluster.stuck_active_reqs if cluster.draining else 2,
                        })
                    for i in range(1, cluster.ready_peers):
                        decs.append({
                            "host": "127.0.0.1", "port": cluster.port + i, "slot_id": i,
                            "slot_epoch": 1, "state": "live", "active_reqs": 1,
                        })
                    self._send(200, {"prefillers": [], "decoders": decs})
                elif self.path == "/health":
                    self._send(200 if not cluster.asleep else 503, {"status": "ok"})
                else:
                    self._send(404, {"error": "not_found"})

            def do_POST(self) -> None:
                length = int(self.headers.get("Content-Length", "0"))
                _ = self.rfile.read(length) if length else b""
                if self.path == "/instances/drain":
                    cluster.draining = True
                    cluster.events.append("drain")
                    self._send(200, {"status": "draining", "slot_id": 0})
                elif self.path == "/instances/remove":
                    cluster.removed = True
                    cluster.slot_epoch += 1
                    cluster.events.append("remove")
                    self._send(200, {"status": "removed", "new_slot_epoch": cluster.slot_epoch})
                elif self.path == "/instances/add":
                    cluster.removed = False
                    cluster.draining = False
                    cluster.slot_epoch += 1
                    cluster.events.append("add")
                    self._send(200, {"status": "added", "slot_id": 0, "slot_epoch": cluster.slot_epoch})
                elif self.path == "/instances/rebind-role":
                    if not cluster.support_rebind_v211:
                        self._send(404, {"error": "not_found"})
                    else:
                        old_ep = cluster.slot_epoch + 1
                        cluster.slot_epoch += 2
                        cluster.draining = False
                        cluster.events.append("rebind-role")
                        self._send(200, {
                            "status": "rebound", "old_slot_epoch": old_ep, "new_slot_epoch": cluster.slot_epoch,
                        })
                elif self.path.startswith("/sleep"):
                    cluster.asleep = True
                    cluster.events.append(self.path)
                    self._send(200, {"status": "sleeping"})
                elif self.path == "/wake_up":
                    cluster.asleep = False
                    cluster.events.append("wake_up")
                    self._send(200, {"status": "awake"})
                elif self.path == "/v1/chat/completions":
                    cluster.events.append("golden")
                    self._send(200, {"choices": [{"message": {"content": cluster.golden_reply}}]})
                else:
                    self._send(404, {"error": "not_found"})

        srv = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.port = srv.server_address[1]
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        return srv

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.port}"

    def close(self) -> None:
        self.srv.shutdown()
        self.srv.server_close()


class TestGlcElasticController(unittest.TestCase):
    def test_green_full_zero_downtime_cycle_and_cli(self) -> None:
        mc = _MockCluster(ready_peers=2, stuck_active_reqs=0, golden_reply="The answer is 42.")
        try:
            with tempfile.TemporaryDirectory() as td:
                log_p = Path(td) / "worker.log"
                log_p.write_text("Froze static kernel compilation on 2 graph(s)\n", encoding="utf-8")
                buf = io.StringIO()
                with contextlib.redirect_stdout(buf):
                    rc = cli_main([
                        "ops", "sleep-cycle",
                        "--router-url", mc.url,
                        "--worker-host", "127.0.0.1",
                        "--worker-port", str(mc.port),
                        "--role", "decode",
                        "--level", "1",
                        "--worker-log", str(log_p),
                        "--golden-model", "qwen4",
                        "--golden-prompt", "6*7=?",
                        "--expected-golden", "42",
                    ])
                self.assertEqual(rc, 0)
                data = json.loads(buf.getvalue())
                self.assertTrue(data["ok"])
                self.assertEqual(data["verdict"], "GLC_SLEEP_CYCLE_OK")
                self.assertEqual(data["post_freeze_compiles"], 0)
                self.assertTrue(data["golden_ok"])
                self.assertGreater(data["slot_epoch_after"], data["slot_epoch_before"])
                self.assertEqual(mc.events, ["drain", "remove", "/sleep?level=1", "wake_up", "golden", "add"])
        finally:
            mc.close()

    def test_red_level2_nz_rejected_before_any_router_mutation(self) -> None:
        mc = _MockCluster(ready_peers=2)
        try:
            rep = run_elastic_sleep_cycle(
                router_url=mc.url, worker_host="127.0.0.1", worker_port=mc.port,
                level=2, weight_nz_mode=1, rl_enabled=False,
            )
            self.assertFalse(rep.ok)
            self.assertEqual(rep.verdict, "GLC_SLEEP_PREFLIGHT_REJECTED")
            self.assertEqual(mc.events, [])
        finally:
            mc.close()

    def test_red_last_peer_quorum_rejected_and_drain_timeout_rolls_back(self) -> None:
        mc_solo = _MockCluster(ready_peers=1)
        try:
            rep = run_elastic_sleep_cycle(
                router_url=mc_solo.url, worker_host="127.0.0.1", worker_port=mc_solo.port,
                min_remaining_peers=1,
            )
            self.assertFalse(rep.ok)
            self.assertEqual(rep.verdict, "GLC_SLEEP_QUORUM_REJECTED")
            self.assertEqual(mc_solo.events, [])
        finally:
            mc_solo.close()

        mc_stuck = _MockCluster(ready_peers=2, stuck_active_reqs=3)
        try:
            rep = run_elastic_sleep_cycle(
                router_url=mc_stuck.url, worker_host="127.0.0.1", worker_port=mc_stuck.port,
                drain_timeout_s=0.15, poll_interval_s=0.05,
            )
            self.assertFalse(rep.ok)
            self.assertEqual(rep.verdict, "GLC_DRAIN_TIMEOUT_ROLLED_BACK")
            self.assertTrue(rep.rollback_triggered)
            self.assertEqual(mc_stuck.events, ["drain", "add"])
        finally:
            mc_stuck.close()

    def test_green_role_rebind_v211_atomic_and_v210_fallback(self) -> None:
        mc_v211 = _MockCluster(ready_peers=2, support_rebind_v211=True)
        try:
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = cli_main([
                    "ops", "rebind-role",
                    "--router-url", mc_v211.url,
                    "--worker-host", "127.0.0.1",
                    "--worker-port", str(mc_v211.port),
                    "--from-role", "decode",
                    "--to-role", "prefill",
                ])
            self.assertEqual(rc, 0)
            data = json.loads(buf.getvalue())
            self.assertTrue(data["ok"])
            self.assertEqual(data["verdict"], "GLC_ROLE_REBIND_OK")
            self.assertTrue(data["used_atomic_endpoint"])
            self.assertEqual(mc_v211.events, ["drain", "rebind-role"])
        finally:
            mc_v211.close()

        mc_v210 = _MockCluster(ready_peers=2, support_rebind_v211=False)
        try:
            rep = run_elastic_role_rebind(
                router_url=mc_v210.url, worker_host="127.0.0.1", worker_port=mc_v210.port,
                from_role="decode", to_role="prefill",
            )
            self.assertTrue(rep.ok)
            self.assertFalse(rep.used_atomic_endpoint)
            self.assertEqual(mc_v210.events, ["drain", "remove", "add"])
        finally:
            mc_v210.close()


if __name__ == "__main__":
    unittest.main()
