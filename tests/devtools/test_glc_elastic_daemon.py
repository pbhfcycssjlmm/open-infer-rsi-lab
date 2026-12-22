# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Red-Green tests for Track G-LC Phase 4B closed-loop elastic sleep/wake daemon."""

from __future__ import annotations

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import threading
import unittest

from ascend_vllm.devtools.graph_lifecycle.elastic_daemon import run_elastic_daemon
from ascend_vllm.devtools.graph_lifecycle.elastic_policy import StandbyWorker


class _MockElasticCluster:
    """In-process mock supporting live proxy_rs V2.10 stats/forecast + sleep/wake."""

    def __init__(self, *, stuck_drain: bool = False) -> None:
        self.forecast_seq: list[dict] = []
        self.tick_idx = 0
        self.stuck_drain = stuck_drain
        self.d_live: set[int] = set()
        self.d_draining: set[int] = set()
        self.asleep: set[int] = set()
        self.events: list[str] = []
        self.srv = self._start()

    def _start(self) -> ThreadingHTTPServer:
        c = self

        class H(BaseHTTPRequestHandler):
            def log_message(self, _fmt: str, *_args: object) -> None:
                return

            def _send(self, code: int, obj: dict) -> None:
                raw = json.dumps(obj).encode("utf-8")
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def do_GET(self) -> None:
                if self.path == "/stats":
                    decs = [
                        {
                            "slot_id": i, "slot_epoch": 1,
                            "state": "draining" if p in c.d_draining else "live",
                            "host": "127.0.0.1", "port": p,
                            "active_reqs": 3 if (c.stuck_drain and p in c.d_draining) else 0,
                        }
                        for i, p in enumerate(sorted(c.d_live))
                    ]
                    self._send(200, {"prefillers": [{"slot_id": 0, "state": "live", "host": "127.0.0.1", "port": 21000, "active_reqs": 0}], "decoders": decs})
                elif self.path.startswith("/v1/capacity/drain-forecast"):
                    idx = min(c.tick_idx, len(c.forecast_seq) - 1)
                    c.tick_idx += 1
                    self._send(200, c.forecast_seq[idx])
                elif self.path == "/health":
                    self._send(200 if c.port not in c.asleep else 503, {"status": "ok"})
                else:
                    self._send(404, {})

            def do_POST(self) -> None:
                ln = int(self.headers.get("Content-Length", "0"))
                body = json.loads(self.rfile.read(ln).decode("utf-8")) if ln else {}
                if self.path == "/instances/drain":
                    c.d_draining.add(int(body["port"]))
                    c.events.append("drain")
                    self._send(200, {"status": "draining"})
                elif self.path == "/instances/remove":
                    p = int(body["port"])
                    c.d_live.discard(p)
                    c.d_draining.discard(p)
                    c.events.append("remove")
                    self._send(200, {"status": "removed"})
                elif self.path == "/instances/add":
                    p = int(body["port"])
                    c.d_live.add(p)
                    c.d_draining.discard(p)
                    c.events.append("add")
                    self._send(200, {"status": "added"})
                elif self.path.startswith("/sleep"):
                    c.asleep.add(c.port)
                    c.events.append("sleep")
                    self._send(200, {"status": "sleeping"})
                elif self.path == "/wake_up":
                    c.asleep.discard(c.port)
                    c.events.append("wake_up")
                    self._send(200, {"status": "awake"})
                elif self.path == "/instances/rebind-role":
                    c.events.append("rebind-role")
                    self._send(200, {"status": "rebound", "old_slot_epoch": 2, "new_slot_epoch": 3})
                else:
                    self._send(404, {})

        srv = ThreadingHTTPServer(("127.0.0.1", 0), H)
        self.port = srv.server_address[1]
        # Register 2 decode slots: peer (port-1) + target (self.port, which serves /sleep & /wake_up)
        self.d_live = {self.port - 1, self.port}
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        return srv

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.port}"

    def close(self) -> None:
        self.srv.shutdown()
        self.srv.server_close()


class TestElasticDaemon(unittest.TestCase):
    def test_hysteresis_sleep_then_instant_burst_wake(self) -> None:
        mc = _MockElasticCluster()
        mc.forecast_seq = [
            {"scale_decision": "SCALE_IN_SAFE", "queue_pressure": 0.0, "est_drain_ms": 0.0, "boot_time_ms": 300_000.0},
            {"scale_decision": "SCALE_IN_SAFE", "queue_pressure": 0.0, "est_drain_ms": 0.0, "boot_time_ms": 300_000.0},
            {"scale_decision": "HOLD_BURST_DRAINS_BEFORE_BOOT", "queue_pressure": 0.9, "est_drain_ms": 15_000.0, "boot_time_ms": 300_000.0},
        ]
        try:
            rep = run_elastic_daemon(
                router_url=mc.url, max_ticks=3, tick_interval_s=0.0, cooldown_s=0.0,
                scale_in_confirm_ticks=2, dry_run=False, poll_s=0.01,
            )
            self.assertTrue(rep.ok)
            self.assertEqual(rep.events[0].action_status, "HYSTERESIS_WAIT_1_OF_2")
            self.assertEqual(rep.events[1].action_status, "SLEEP_OK")
            self.assertEqual(rep.events[2].action_status, "WAKE_OK")
            self.assertEqual((rep.sleeps_executed, rep.wakes_executed, rep.rollbacks), (1, 1, 0))
            self.assertEqual(rep.standby_remaining, [])
            self.assertEqual(mc.events, ["drain", "remove", "sleep", "wake_up", "add"])
        finally:
            mc.close()

    def test_dry_run_and_stuck_drain_rollback(self) -> None:
        mc = _MockElasticCluster(stuck_drain=True)
        mc.forecast_seq = [{"scale_decision": "SCALE_IN_SAFE", "queue_pressure": 0.0}] * 2
        try:
            dry = run_elastic_daemon(router_url=mc.url, max_ticks=1, tick_interval_s=0.0, scale_in_confirm_ticks=1, dry_run=True)
            self.assertEqual(dry.events[0].action_status, "DRY_RUN_SLEEP")
            self.assertEqual(mc.events, [])
            mc.tick_idx = 0
            live = run_elastic_daemon(
                router_url=mc.url, max_ticks=1, tick_interval_s=0.0, scale_in_confirm_ticks=1,
                dry_run=False, drain_timeout_s=0.05, poll_s=0.01,
            )
            self.assertEqual(live.rollbacks, 1)
            self.assertEqual(live.events[0].action_status, "drain_timeout_rolled_back")
            self.assertIn(mc.port, mc.d_live)
        finally:
            mc.close()

    def test_multi_wave_topology_wake_and_v211_role_rebind(self) -> None:
        mc = _MockElasticCluster()
        mc.forecast_seq = [
            {"scale_decision": "PREWARM_ANNOUNCED", "queue_pressure": 0.9, "est_drain_ms": 20_000.0, "boot_time_ms": 300_000.0, "recommended_d_pods": 4},
        ]
        # Two co-packaged standby dies (Chip 7: die 14 & die 15) serialize into 2 waves -> both woken cleanly!
        w1 = StandbyWorker(role="decode", host="127.0.0.1", port=mc.port, die_id=14)
        w2 = StandbyWorker(role="decode", host="127.0.0.1", port=mc.port, die_id=15)
        try:
            rep = run_elastic_daemon(
                router_url=mc.url, max_ticks=1, tick_interval_s=0.0, cooldown_s=0.0,
                dry_run=False, initial_standby=[w1, w2], poll_s=0.01,
            )
            self.assertTrue(rep.ok)
            self.assertEqual(rep.wakes_executed, 2)
            self.assertEqual(rep.standby_remaining, [])
            self.assertEqual(mc.events.count("wake_up"), 2)
        finally:
            mc.close()


if __name__ == "__main__":
    unittest.main()
