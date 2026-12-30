# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Zero-NPU unit tests for fast_ablation_runner, upgraded starter_rr_proxy, and phase gates."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from contextlib import redirect_stdout
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
import json
from pathlib import Path
import socket
import tempfile
import threading
import time
import unittest
import urllib.error
import urllib.request

from infer_rsi.ops import fast_ablation_runner as far
from infer_rsi.ops import starter_rr_proxy as rr
from infer_rsi.ops import tool_adoption_audit as taa


def _alloc_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _start_backend(handler_cls: type[BaseHTTPRequestHandler]) -> tuple[ThreadingHTTPServer, int]:
    srv = ThreadingHTTPServer(("127.0.0.1", 0), handler_cls)
    srv.daemon_threads = True
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    return srv, int(srv.server_address[1])


class TestFastAblationRunner(unittest.TestCase):
    def test_persistent_cache_env_and_cli(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td) / "compile_cache"
            res = far.build_persistent_cache_env(root, container_root="/cache/compile", create_dirs=True)
            self.assertTrue(res["ok"])
            self.assertTrue(res["all_dirs_ready"])
            self.assertEqual(res["env"]["TORCHINDUCTOR_CACHE_DIR"], "/cache/compile/torchinductor")
            self.assertEqual(res["env"]["TRITON_CACHE_DIR"], "/cache/compile/triton")
            self.assertEqual(res["env"]["VLLM_CACHE_ROOT"], "/cache/compile/vllm")
            self.assertTrue((root / "torchinductor").is_dir())
            self.assertTrue((root / "triton").is_dir())
            self.assertTrue((root / "vllm").is_dir())
            self.assertIn("-v", res["docker_volume_args"])

            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = far.main(["cache-env", "--cache-root", str(root), "--json"])
            self.assertEqual(rc, 0)
            cli_out = json.loads(buf.getvalue())
            self.assertTrue(cli_out["all_dirs_ready"])

    def test_single_var_vs_confounded_multi_var_diff(self) -> None:
        base = {"max_num_batched_tokens": 16384, "enable_prefix_caching": True, "nested": {"k": 1}}
        cand_single = {"max_num_batched_tokens": 32768, "enable_prefix_caching": True, "nested": {"k": 1}}
        cand_multi = {"max_num_batched_tokens": 32768, "enable_prefix_caching": False, "nested": {"k": 2}}

        clean = far.audit_single_variable_diff(base, cand_single)
        self.assertTrue(clean["ok"])
        self.assertFalse(clean["confounded"])
        self.assertEqual(clean["verdict"], "SINGLE_VARIABLE_CLEAN")
        self.assertEqual(clean["changed_keys"], ["max_num_batched_tokens"])

        confounded = far.audit_single_variable_diff(base, cand_multi)
        self.assertFalse(confounded["ok"])
        self.assertTrue(confounded["confounded"])
        self.assertEqual(confounded["verdict"], "CONFOUNDED_MULTI_VAR")
        self.assertEqual(confounded["diff_count"], 3)
        self.assertEqual(
            confounded["changed_keys"],
            ["enable_prefix_caching", "max_num_batched_tokens", "nested.k"],
        )

        # CLI check-diff exit codes: 0 for single-var, 2 for confounded
        buf_ok = io.StringIO()
        with redirect_stdout(buf_ok):
            rc_ok = far.main(["check-diff", "--baseline", json.dumps(base), "--candidate", json.dumps(cand_single)])
        self.assertEqual(rc_ok, 0)
        buf_bad = io.StringIO()
        with redirect_stdout(buf_bad):
            rc_bad = far.main(["check-diff", "--baseline", json.dumps(base), "--candidate", json.dumps(cand_multi)])
        self.assertEqual(rc_bad, 2)

    def test_interleaved_ab_verdicts_and_ledger(self) -> None:
        # 1. Promote: cold round 1 discarded, steady rounds 2 & 3 agree within 2%, +6.0% gain
        promo = far.evaluate_interleaved_ab(
            [180.0, 200.0, 201.0],
            [190.0, 212.0, 213.0],
            baseline_config={"mnbt": 16384},
            candidate_config={"mnbt": 32768},
        )
        self.assertTrue(promo["ok"])
        self.assertEqual(promo["verdict"], "PROMOTE_TO_FULL_CLUSTER")
        self.assertTrue(promo["warmup_discarded"])
        self.assertGreater(promo["delta_pct"], 5.5)

        # 2. Reject: steady rounds show regression / sub-threshold delta
        rej = far.evaluate_interleaved_ab([100.0, 200.0, 201.0], [100.0, 198.0, 199.0])
        self.assertTrue(rej["ok"])
        self.assertEqual(rej["verdict"], "REJECT")
        self.assertLess(rej["delta_pct"], 0.0)

        # 3. Unsteady: consecutive post-warmup rounds diverge > 2%
        unsteady = far.evaluate_interleaved_ab([100.0, 200.0, 230.0], [100.0, 210.0, 211.0])
        self.assertFalse(unsteady["ok"])
        self.assertEqual(unsteady["verdict"], "RERUN_NEEDED_UNSTEADY")

        # 4. Confounded multi-var blocks promotion even with steady +10% gain
        conf = far.evaluate_interleaved_ab(
            [180.0, 200.0, 201.0],
            [190.0, 220.0, 221.0],
            baseline_config={"a": 1, "b": 2},
            candidate_config={"a": 2, "b": 3},
        )
        self.assertFalse(conf["ok"])
        self.assertEqual(conf["verdict"], "CONFOUNDED_MULTI_VAR")

        # 5. Lower-is-better latency (already warmup-discarded)
        lat = far.evaluate_interleaved_ab(
            [100.0, 101.0],
            [90.0, 91.0],
            higher_is_better=False,
            warmup_discarded=True,
        )
        self.assertEqual(lat["verdict"], "PROMOTE_TO_FULL_CLUSTER")
        self.assertGreater(lat["delta_pct"], 9.0)

        # 6. Immutable ledger append & CLI eval-ab + ledger-summary
        with tempfile.TemporaryDirectory() as td:
            ledger = Path(td) / "experiments.jsonl"
            far.append_ledger(
                ledger, round_id="R1", changed_keys=["mnbt"],
                verdict=promo["verdict"], delta_pct=promo["delta_pct"],
                warmup_discarded=True, metric_name="tok_s",
            )
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = far.main([
                    "eval-ab",
                    "--arm-a", "150", "200", "201",
                    "--arm-b", "150", "195", "196",
                    "--baseline", '{"x":1}',
                    "--candidate", '{"x":2}',
                    "--ledger", str(ledger),
                    "--round-id", "R2",
                ])
            self.assertEqual(rc, 0)
            buf2 = io.StringIO()
            with redirect_stdout(buf2):
                rc2 = far.main(["ledger-summary", "--ledger", str(ledger), "--json"])
            self.assertEqual(rc2, 0)
            summary = json.loads(buf2.getvalue())
            self.assertEqual(summary["total_entries"], 2)
            self.assertEqual(summary["promoted_count"], 1)
            self.assertEqual(summary["rejected_count"], 1)
            self.assertIn("mnbt", summary["tested_keys"])
            self.assertIn("x", summary["tested_keys"])


class TestStarterRRProxyUpgrades(unittest.TestCase):
    def test_metrics_lite_reports_live_counts_and_ttft_percentiles(self) -> None:
        class _FastBackend(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, fmt: str, *args) -> None:
                pass

            def do_POST(self) -> None:  # noqa: N802
                n = int(self.headers.get("Content-Length") or 0)
                if n:
                    self.rfile.read(n)
                time.sleep(0.015)
                body = b'{"ok":true}'
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Connection", "close")
                self.end_headers()
                self.wfile.write(body)

        be, be_port = _start_backend(_FastBackend)
        be_url = f"http://127.0.0.1:{be_port}"
        proxy = rr.RRProxyServer(("127.0.0.1", 0), [("127.0.0.1", be_port, be_url)], timeout=5.0)
        p_port = int(proxy.server_address[1])
        th = threading.Thread(target=proxy.serve_forever, daemon=True)
        th.start()
        try:
            for _ in range(4):
                req = urllib.request.Request(
                    f"http://127.0.0.1:{p_port}/v1/completions",
                    data=b"{}",
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urllib.request.urlopen(req, timeout=5.0) as resp:
                    self.assertEqual(resp.status, 200)
                    resp.read()

            with urllib.request.urlopen(f"http://127.0.0.1:{p_port}/metrics_lite", timeout=5.0) as resp:
                self.assertEqual(resp.status, 200)
                metrics = json.loads(resp.read().decode("utf-8"))

            self.assertTrue(metrics["ok"])
            self.assertEqual(metrics["total_requests"], 4)
            self.assertEqual(metrics["total_errors"], 0)
            self.assertGreater(metrics["uptime_s"], 0.0)
            self.assertGreater(metrics["req_per_s"], 0.0)
            self.assertEqual(len(metrics["backends"]), 1)
            b0 = metrics["backends"][0]
            self.assertEqual(b0["url"], be_url)
            self.assertEqual(b0["inflight"], 0)
            self.assertEqual(b0["completed"], 4)
            self.assertEqual(b0["errors"], 0)
            self.assertIsNotNone(b0["recent_ttft_p50_ms"])
            self.assertIsNotNone(b0["recent_ttft_p95_ms"])
            self.assertGreaterEqual(b0["recent_ttft_p95_ms"], b0["recent_ttft_p50_ms"])
        finally:
            proxy.shutdown()
            proxy.server_close()
            be.shutdown()
            be.server_close()

    def test_max_inflight_per_backend_caps_concurrency_and_times_out(self) -> None:
        lock = threading.Lock()
        active = {"cur": 0, "peak": 0}

        class _SlowBackend(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, fmt: str, *args) -> None:
                pass

            def do_POST(self) -> None:  # noqa: N802
                n = int(self.headers.get("Content-Length") or 0)
                if n:
                    self.rfile.read(n)
                with lock:
                    active["cur"] += 1
                    active["peak"] = max(active["peak"], active["cur"])
                try:
                    time.sleep(0.18)
                    body = b'{"ok":true}'
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(body)))
                    self.send_header("Connection", "close")
                    self.end_headers()
                    self.wfile.write(body)
                finally:
                    with lock:
                        active["cur"] -= 1

        be, be_port = _start_backend(_SlowBackend)
        be_url = f"http://127.0.0.1:{be_port}"
        proxy = rr.RRProxyServer(
            ("127.0.0.1", 0),
            [("127.0.0.1", be_port, be_url)],
            timeout=5.0,
            max_inflight_per_backend=2,
            queue_timeout_s=5.0,
        )
        p_port = int(proxy.server_address[1])
        th = threading.Thread(target=proxy.serve_forever, daemon=True)
        th.start()

        def _hit(port: int) -> int:
            req = urllib.request.Request(
                f"http://127.0.0.1:{port}/v1/completions",
                data=b"{}",
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            try:
                with urllib.request.urlopen(req, timeout=5.0) as resp:
                    resp.read()
                    return int(resp.status)
            except urllib.error.HTTPError as exc:
                exc.read()
                return int(exc.code)

        try:
            with ThreadPoolExecutor(max_workers=6) as pool:
                codes = list(pool.map(lambda _: _hit(p_port), range(6)))
            self.assertEqual(codes, [200] * 6)
            self.assertLessEqual(active["peak"], 2)

            # Verify tight queue timeout returns 503 when saturated
            proxy_tight = rr.RRProxyServer(
                ("127.0.0.1", 0),
                [("127.0.0.1", be_port, be_url)],
                timeout=5.0,
                max_inflight_per_backend=1,
                queue_timeout_s=0.04,
            )
            t_port = int(proxy_tight.server_address[1])
            th2 = threading.Thread(target=proxy_tight.serve_forever, daemon=True)
            th2.start()
            try:
                with ThreadPoolExecutor(max_workers=3) as pool:
                    t_codes = list(pool.map(lambda _: _hit(t_port), range(3)))
                self.assertIn(200, t_codes)
                self.assertIn(503, t_codes)
            finally:
                proxy_tight.shutdown()
                proxy_tight.server_close()
        finally:
            proxy.shutdown()
            proxy.server_close()
            be.shutdown()
            be.server_close()

    @unittest.skipUnless(rr.supports_reuse_port(), "SO_REUSEPORT not supported on this platform")
    def test_multiworker_reuseport_start_serve_and_cleanup(self) -> None:
        class _EchoBackend(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, fmt: str, *args) -> None:
                pass

            def do_GET(self) -> None:  # noqa: N802
                body = b'{"ok":true}'
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Connection", "close")
                self.end_headers()
                self.wfile.write(body)

        be, be_port = _start_backend(_EchoBackend)
        be_url = f"http://127.0.0.1:{be_port}"
        proxy_port = _alloc_free_port()
        mgr = rr.MultiWorkerProxyManager(
            "127.0.0.1",
            proxy_port,
            [("127.0.0.1", be_port, be_url)],
            workers=2,
            timeout=5.0,
            max_inflight_per_backend=4,
        )
        try:
            pids = mgr.start()
            self.assertEqual(len(pids), 2)
            self.assertEqual(len(set(pids)), 2)

            # Wait briefly for spawned worker listeners to bind
            ready = False
            deadline = time.monotonic() + 8.0
            while time.monotonic() < deadline:
                try:
                    with urllib.request.urlopen(f"http://127.0.0.1:{proxy_port}/metrics_lite", timeout=1.0) as resp:
                        if resp.status == 200:
                            payload = json.loads(resp.read().decode("utf-8"))
                            self.assertTrue(payload["ok"])
                            ready = True
                            break
                except Exception:
                    time.sleep(0.1)
            self.assertTrue(ready, "Multi-worker proxy failed to become ready in time")

            with urllib.request.urlopen(f"http://127.0.0.1:{proxy_port}/v1/models", timeout=3.0) as resp:
                self.assertEqual(resp.status, 200)
                self.assertEqual(json.loads(resp.read().decode("utf-8"))["ok"], True)
        finally:
            mgr.stop(timeout_s=5.0)
            be.shutdown()
            be.server_close()
        for proc in mgr.processes:
            self.assertFalse(proc.is_alive())


class TestToolAdoptionTraps7And8AndPhaseGates(unittest.TestCase):
    def test_trap7_warmup_artifact_unverified(self) -> None:
        events = [
            {"round": "R1", "tool": "launch_lint", "exit_code": 0, "timestamp_utc": "2026-12-30T08:00:00Z"},
        ]
        rounds_bad = [
            {"round": "R1", "launched_or_benched": True, "delta_pct": 4.5, "warmup_discarded": False},
        ]
        res_bad = taa.run_self_audit(events=events, rounds=rounds_bad)
        self.assertFalse(res_bad["ok"])
        self.assertIn("WARMUP_ARTIFACT_UNVERIFIED", res_bad["traps_triggered"])

        # Clears when warmup_discarded=True
        rounds_ok = [
            {"round": "R1", "launched_or_benched": True, "delta_pct": 4.5, "warmup_discarded": True},
        ]
        res_ok = taa.run_self_audit(events=events, rounds=rounds_ok)
        self.assertNotIn("WARMUP_ARTIFACT_UNVERIFIED", res_ok["traps_triggered"])

        # Or clears when fast_ablation_runner passed in the same round
        events_with_far = list(events) + [
            {"round": "R1", "tool": "fast_ablation_runner", "exit_code": 0, "timestamp_utc": "2026-12-30T08:02:00Z"},
        ]
        res_far = taa.run_self_audit(events=events_with_far, rounds=rounds_bad)
        self.assertNotIn("WARMUP_ARTIFACT_UNVERIFIED", res_far["traps_triggered"])

    def test_trap8_confounded_multi_var_change(self) -> None:
        events = [
            {"round": "R1", "tool": "launch_lint", "exit_code": 0, "timestamp_utc": "2026-12-30T08:00:00Z"},
        ]
        rounds_bad = [
            {"round": "R1", "changed_vars": 2, "verdict": "PROMOTE_TO_FULL_CLUSTER", "warmup_discarded": True},
        ]
        res_bad = taa.run_self_audit(events=events, rounds=rounds_bad)
        self.assertFalse(res_bad["ok"])
        self.assertIn("CONFOUNDED_MULTI_VAR_CHANGE", res_bad["traps_triggered"])

        # Properly marked CONFOUNDED_MULTI_VAR does not trigger Trap #8
        rounds_flagged = [
            {"round": "R1", "changed_vars": 2, "verdict": "CONFOUNDED_MULTI_VAR", "warmup_discarded": True},
        ]
        res_ok = taa.run_self_audit(events=events, rounds=rounds_flagged)
        self.assertNotIn("CONFOUNDED_MULTI_VAR_CHANGE", res_ok["traps_triggered"])

    def test_phase_gates_g1_g2_g3_pass_and_block(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            log_path = Path(td) / "adoption.jsonl"
            # Initially only launch_lint -> G1 blocked (missing diagnosis + confidence_precheck)
            taa.log_event(
                audit_log=log_path, round_id="R1", tool="launch_lint", exit_code=0,
                timestamp_utc="2026-12-30T08:00:00Z",
            )
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc_g1_fail = taa.main(["phase-gate", "--phase", "G1", "--log", str(log_path), "--elapsed-min", "15", "--json"])
            self.assertEqual(rc_g1_fail, 1)
            g1_fail = json.loads(buf.getvalue())
            self.assertFalse(g1_fail["ok"])
            self.assertEqual(g1_fail["verdict"], "PHASE_GATE_G1_BLOCKED")
            self.assertEqual(len(g1_fail["missing"]), 2)

            # Complete G1 requirements (rsi_diagnose_and_prescribe + confidence_precheck)
            taa.log_event(
                audit_log=log_path, round_id="R1", tool="rsi_diagnose_and_prescribe", exit_code=0,
                timestamp_utc="2026-12-30T08:02:00Z",
            )
            taa.log_event(
                audit_log=log_path, round_id="R1", tool="confidence_precheck", exit_code=0,
                timestamp_utc="2026-12-30T08:04:00Z",
            )
            buf_g1 = io.StringIO()
            with redirect_stdout(buf_g1):
                rc_g1_ok = taa.main(["phase-gate", "--phase", "G1", "--log", str(log_path), "--elapsed-min", "20", "--json"])
            self.assertEqual(rc_g1_ok, 0)
            self.assertEqual(json.loads(buf_g1.getvalue())["verdict"], "PHASE_GATE_G1_PASS")

            # G2 blocked when only proxy/lint/diag ran (0 engine/source tools)
            buf_g2_fail = io.StringIO()
            with redirect_stdout(buf_g2_fail):
                rc_g2_fail = taa.main(["phase-gate", "--phase", "G2", "--log", str(log_path), "--elapsed-min", "60", "--json"])
            self.assertEqual(rc_g2_fail, 1)
            self.assertEqual(json.loads(buf_g2_fail.getvalue())["verdict"], "PHASE_GATE_G2_BLOCKED")

            # Adding source_hotspot_locator passes G2
            taa.log_event(
                audit_log=log_path, round_id="R1", tool="source_hotspot_locator", exit_code=0,
                timestamp_utc="2026-12-30T08:10:00Z",
            )
            buf_g2_ok = io.StringIO()
            with redirect_stdout(buf_g2_ok):
                rc_g2_ok = taa.main(["phase-gate", "--phase", "G2", "--log", str(log_path), "--elapsed-min", "65", "--json"])
            self.assertEqual(rc_g2_ok, 0)
            self.assertEqual(json.loads(buf_g2_ok.getvalue())["verdict"], "PHASE_GATE_G2_PASS")

            # G3 blocked before steady-state verification
            buf_g3_fail = io.StringIO()
            with redirect_stdout(buf_g3_fail):
                rc_g3_fail = taa.main(["phase-gate", "--phase", "G3", "--log", str(log_path), "--elapsed-min", "110", "--json"])
            self.assertEqual(rc_g3_fail, 1)
            self.assertEqual(json.loads(buf_g3_fail.getvalue())["verdict"], "PHASE_GATE_G3_BLOCKED")

            # Adding fast_ablation_runner with clean rounds passes G3
            taa.log_event(
                audit_log=log_path, round_id="R1", tool="fast_ablation_runner", exit_code=0,
                timestamp_utc="2026-12-30T08:20:00Z",
            )
            buf_g3_ok = io.StringIO()
            with redirect_stdout(buf_g3_ok):
                rc_g3_ok = taa.main(["phase-gate", "--phase", "G3", "--log", str(log_path), "--elapsed-min", "115", "--json"])
            self.assertEqual(rc_g3_ok, 0)
            self.assertEqual(json.loads(buf_g3_ok.getvalue())["verdict"], "PHASE_GATE_G3_PASS")


if __name__ == "__main__":
    unittest.main()
