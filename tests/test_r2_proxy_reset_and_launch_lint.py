# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Zero-NPU unit tests for R2 proxy fixes, strict APC reset verification, and launch_lint."""
from __future__ import annotations

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
import json
from pathlib import Path
import threading
import time
import unittest
import urllib.request
from contextlib import redirect_stdout

from infer_rsi.bench import cc_stage_score as runner
from infer_rsi.bench import commercial_composite as cc
from infer_rsi.bench.cc_scorecard import LADDER_BY_ID
from infer_rsi.ops import launch_lint
from infer_rsi.ops.starter_rr_proxy import RRProxyServer, extract_prefix_key_and_weight, parse_backends


def _start_server(handler_cls: type[BaseHTTPRequestHandler]) -> tuple[ThreadingHTTPServer, int]:
    srv = ThreadingHTTPServer(("127.0.0.1", 0), handler_cls)
    srv.daemon_threads = True
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    return srv, int(srv.server_address[1])


class TestStarterRRProxy(unittest.TestCase):
    def test_backlog_default_1024_and_floor(self) -> None:
        backends = parse_backends("", 19100, 2)
        srv = RRProxyServer(("127.0.0.1", 0), backends, timeout=5.0)
        try:
            self.assertEqual(srv.request_queue_size, 1024)
        finally:
            srv.server_close()

        srv_low = RRProxyServer(("127.0.0.1", 0), backends, timeout=5.0, backlog=16)
        try:
            self.assertEqual(srv_low.request_queue_size, 128)
        finally:
            srv_low.server_close()

    def test_sse_streaming_first_chunk_not_blocked_by_buffer(self) -> None:
        class _SlowSSEBackend(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, fmt: str, *args) -> None:
                pass

            def do_POST(self) -> None:  # noqa: N802
                length = int(self.headers.get("Content-Length") or 0)
                if length:
                    self.rfile.read(length)
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Transfer-Encoding", "chunked")
                self.send_header("Connection", "close")
                self.end_headers()
                c1 = b'data: {"choices":[{"delta":{"content":"hello"}}]}\n\n'
                self.wfile.write(f"{len(c1):x}\r\n".encode("ascii") + c1 + b"\r\n")
                self.wfile.flush()
                time.sleep(0.35)
                c2 = b'data: {"choices":[{"delta":{"content":" world"}}]}\n\ndata: [DONE]\n\n'
                self.wfile.write(f"{len(c2):x}\r\n".encode("ascii") + c2 + b"\r\n0\r\n\r\n")
                self.wfile.flush()

        be, be_port = _start_server(_SlowSSEBackend)
        proxy = RRProxyServer(("127.0.0.1", 0), [("127.0.0.1", be_port, f"http://127.0.0.1:{be_port}")], timeout=5.0)
        p_port = int(proxy.server_address[1])
        th = threading.Thread(target=proxy.serve_forever, daemon=True)
        th.start()
        try:
            req = urllib.request.Request(
                f"http://127.0.0.1:{p_port}/v1/chat/completions",
                data=b'{"stream":true}',
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            t0 = time.perf_counter()
            first_line_t: float | None = None
            lines: list[str] = []
            with urllib.request.urlopen(req, timeout=5.0) as resp:
                for raw in resp:
                    txt = raw.decode("utf-8", errors="ignore").strip()
                    if txt.startswith("data:"):
                        if first_line_t is None:
                            first_line_t = time.perf_counter() - t0
                        lines.append(txt)
            self.assertIsNotNone(first_line_t)
            # First chunk MUST arrive well before the 0.35s sleep completes
            self.assertLess(first_line_t or 9.9, 0.25)
            self.assertGreaterEqual(len(lines), 3)
        finally:
            proxy.shutdown()
            proxy.server_close()
            be.shutdown()
            be.server_close()

    def test_reset_prefix_cache_fanout_sends_json_body_and_reports_non_200(self) -> None:
        seen_headers: list[tuple[str, bytes]] = []

        class _OkBackend(BaseHTTPRequestHandler):
            def log_message(self, fmt: str, *args) -> None:
                pass

            def do_POST(self) -> None:  # noqa: N802
                length = int(self.headers.get("Content-Length") or 0)
                body = self.rfile.read(length) if length > 0 else b""
                seen_headers.append((str(self.headers.get("Content-Type", "")), body))
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(b'{"ok":true}')

        class _NotFoundBackend(BaseHTTPRequestHandler):
            def log_message(self, fmt: str, *args) -> None:
                pass

            def do_POST(self) -> None:  # noqa: N802
                length = int(self.headers.get("Content-Length") or 0)
                if length > 0:
                    self.rfile.read(length)
                self.send_response(404)
                self.end_headers()
                self.wfile.write(b'{"detail":"Not Found"}')

        be1, p1 = _start_server(_OkBackend)
        be2, p2 = _start_server(_NotFoundBackend)
        backends = [
            ("127.0.0.1", p1, f"http://127.0.0.1:{p1}"),
            ("127.0.0.1", p2, f"http://127.0.0.1:{p2}"),
        ]
        proxy = RRProxyServer(("127.0.0.1", 0), backends, timeout=5.0)
        p_port = int(proxy.server_address[1])
        th = threading.Thread(target=proxy.serve_forever, daemon=True)
        th.start()
        try:
            req = urllib.request.Request(
                f"http://127.0.0.1:{p_port}/reset_prefix_cache",
                data=b"{}",
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with self.assertRaises(urllib.error.HTTPError) as ctx:
                urllib.request.urlopen(req, timeout=5.0)
            self.assertEqual(ctx.exception.code, 502)
            payload = json.loads(ctx.exception.read().decode("utf-8"))
            self.assertFalse(payload["ok"])
            self.assertEqual(payload["reset_count"], 1)
            self.assertEqual(payload["failed"], 1)
            self.assertEqual(payload["total"], 2)
            self.assertEqual(seen_headers[0][0], "application/json")
            self.assertEqual(seen_headers[0][1], b"{}")
        finally:
            proxy.shutdown()
            proxy.server_close()
            be1.shutdown()
            be1.server_close()
            be2.shutdown()
            be2.server_close()


class TestStrictAPCResetVerification(unittest.TestCase):
    def _make_reset_server(self, status: int, body: bytes) -> tuple[ThreadingHTTPServer, int, list[dict]]:
        recorded: list[dict] = []

        class _ResetHandler(BaseHTTPRequestHandler):
            def log_message(self, fmt: str, *args) -> None:
                pass

            def do_POST(self) -> None:  # noqa: N802
                length = int(self.headers.get("Content-Length") or 0)
                raw = self.rfile.read(length) if length > 0 else b""
                recorded.append({
                    "path": self.path,
                    "content_type": self.headers.get("Content-Type", ""),
                    "body": raw,
                })
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(body)

        srv, port = _start_server(_ResetHandler)
        return srv, port, recorded

    def test_reset_404_and_json_failed_do_not_produce_false_positives(self) -> None:
        srv404, p404, rec404 = self._make_reset_server(404, b'{"detail":"Not Found"}')
        srv_bad, p_bad, _ = self._make_reset_server(200, b'{"ok":false,"failed":1}')
        try:
            u404 = f"http://127.0.0.1:{p404}/reset_prefix_cache"
            u_bad = f"http://127.0.0.1:{p_bad}"
            res = cc.reset_prefix_cache([u404, u_bad])
            self.assertFalse(res[u404])
            self.assertFalse(res[u_bad])
            # Verify no double /reset_prefix_cache path and JSON {} payload was sent
            self.assertEqual(rec404[0]["path"], "/reset_prefix_cache")
            self.assertEqual(rec404[0]["content_type"], "application/json")
            self.assertEqual(rec404[0]["body"], b"{}")

            sub = LADDER_BY_ID["basic_short_chat"]

            def fake_send(_u, _m, req):
                return {
                    "req_id": req.req_id, "ok": True, "error": "",
                    "ttft_ms": 100.0, "tpot_ms": 10.0, "output_tokens": 20,
                    "max_tokens": req.max_tokens, "text": "Valid response text.",
                }

            buf = io.StringIO()
            with redirect_stdout(buf):
                sub_res = runner.run_one_subdataset(
                    "http://127.0.0.1:9999", "qwen4", sub,
                    count=2, concurrency=1, seed=1, warmup=0,
                    reset_urls=[u404], sender=fake_send,
                )
            self.assertFalse(sub_res["apc_reset_pre"])
            self.assertFalse(sub_res["apc_reset_post"])
            self.assertEqual(sub_res["apc_reset_count"], 0)
            self.assertEqual(sub_res["apc_reset_failures"], 2)
            self.assertIn("[APC_RESET_FAILED]", buf.getvalue())

            mm_info = runner.run_post_readiness_mm_warmup(
                "http://127.0.0.1:9999", "qwen4",
                mm_warmup_per_prefill=1, num_prefill_instances=1,
                reset_urls=[u_bad],
                sender=lambda u, m, p: {"ok": True, "status": 200, "target_url": u, "elapsed_ms": 5.0, "error": ""},
            )
            self.assertFalse(mm_info["mm_warmup_apc_reset"])
            self.assertTrue(mm_info["mm_warmup_apc_reset_failed"])
        finally:
            srv404.shutdown()
            srv404.server_close()
            srv_bad.shutdown()
            srv_bad.server_close()

    def test_reset_200_ok_counts_resets_cleanly(self) -> None:
        srv, port, rec = self._make_reset_server(200, b'{"ok":true,"failed":0}')
        try:
            url = f"http://127.0.0.1:{port}"
            sub = LADDER_BY_ID["basic_short_chat"]
            sub_res = runner.run_one_subdataset(
                url, "qwen4", sub, count=2, concurrency=1, seed=1, warmup=0,
                reset_urls=[url],
                sender=lambda _u, _m, req: {
                    "req_id": req.req_id, "ok": True, "error": "",
                    "ttft_ms": 90.0, "tpot_ms": 8.0, "output_tokens": 16,
                    "max_tokens": req.max_tokens, "text": "Clean engineering output.",
                },
            )
            self.assertTrue(sub_res["apc_reset_pre"])
            self.assertTrue(sub_res["apc_reset_post"])
            self.assertEqual(sub_res["apc_reset_count"], 2)
            self.assertEqual(sub_res["apc_reset_failures"], 0)
            self.assertEqual(len(rec), 2)
            self.assertEqual(rec[0]["body"], b"{}")
        finally:
            srv.shutdown()
            srv.server_close()


class TestLaunchLint(unittest.TestCase):
    def test_all_five_anti_patterns_caught(self) -> None:
        bad_cmd = (
            "TASK_QUEUE_ENABLE=2 vllm serve /models/qwen4 "
            "--max-num-batched-tokens 32768 --disable-prefix-caching "
            "--reset-url http://127.0.0.1:18000"
        )
        rep = launch_lint.lint_all(cmd=bad_cmd)
        self.assertFalse(rep["ok"])
        rules = {f["rule_id"] for f in rep["findings"]}
        self.assertIn("LINT_MISSING_DEV_MODE_FOR_RESET", rules)
        self.assertIn("LINT_MBT_TOO_LARGE_A3", rules)
        self.assertIn("LINT_DISABLE_PREFIX_CACHING", rules)
        self.assertIn("LINT_TASK_QUEUE_ACLGRAPH_CONFLICT", rules)

        bad_proxy = (
            "class BadProxy(ThreadingHTTPServer):\n"
            "    request_queue_size = 5\n"
            "def fwd(resp): return resp.read(8192)\n"
        )
        p_findings = launch_lint.lint_proxy_text(bad_proxy, source="bad_proxy.py")
        p_rules = {f.rule_id for f in p_findings}
        self.assertIn("LINT_PROXY_BACKLOG_TOO_SMALL", p_rules)
        self.assertIn("LINT_PROXY_BLOCKING_SSE_READ", p_rules)

    def test_clean_cmd_and_official_starter_proxy_pass_lint(self) -> None:
        good_cmd = (
            "VLLM_SERVER_DEV_MODE=1 TASK_QUEUE_ENABLE=1 vllm serve /models/qwen4 "
            "--max-num-batched-tokens 16384 --reset-url http://127.0.0.1:18000"
        )
        proxy_path = Path(__file__).resolve().parents[1] / "infer_rsi" / "ops" / "starter_rr_proxy.py"
        rep = launch_lint.lint_all(cmd=good_cmd, proxy_files=[proxy_path])
        self.assertTrue(rep["ok"], f"Unexpected lint failures: {rep['findings']}")
        self.assertEqual(rep["verdict"], "LAUNCH_LINT_OK")

        buf = io.StringIO()
        with redirect_stdout(buf):
            rc_ok = launch_lint.main(["--cmd", good_cmd, "--proxy-file", str(proxy_path), "--json"])
        self.assertEqual(rc_ok, 0)
        buf2 = io.StringIO()
        with redirect_stdout(buf2):
            rc_bad = launch_lint.main(["--cmd", "vllm serve m --disable-prefix-caching", "--json"])
        self.assertEqual(rc_bad, 2)

    def test_model_path_unmounted_rule_pass_fail_and_dynamic_var(self) -> None:
        # Covered by -v mount with multi-line backslash continuation -> PASS
        ok_v = (
            "docker run --rm \\\n"
            "  -v /data/models:/data/models:ro \\\n"
            "  vllm-ascend:latest \\\n"
            "  python3 -m vllm.entrypoints.openai.api_server \\\n"
            "  --model /data/models/qwen4-35b\n"
        )
        rep_v = launch_lint.lint_all(cmd=ok_v)
        self.assertTrue(rep_v["ok"], f"Unexpected failures: {rep_v['findings']}")

        # Covered by --mount ...,target=<container> -> PASS
        ok_mount = (
            "docker run --rm \\\n"
            "  --mount type=bind,source=/host/weights,target=/models,readonly \\\n"
            "  vllm-ascend:latest vllm serve --model /models/qwen4\n"
        )
        rep_mount = launch_lint.lint_all(cmd=ok_mount)
        self.assertTrue(rep_mount["ok"], f"Unexpected failures: {rep_mount['findings']}")

        # Unmounted literal --model (and prefix trap /data/mod vs /data/models) -> FAIL
        bad_unmounted = (
            "docker run --rm \\\n"
            "  -v /data/mod:/data/mod:ro \\\n"
            "  --volume /cache:/cache \\\n"
            "  vllm-ascend:latest \\\n"
            "  vllm serve --model /data/models/qwen4\n"
        )
        rep_bad = launch_lint.lint_all(cmd=bad_unmounted)
        self.assertFalse(rep_bad["ok"])
        unmounted = [f for f in rep_bad["findings"] if f["rule_id"] == "MODEL_PATH_UNMOUNTED"]
        self.assertEqual(len(unmounted), 1)
        self.assertEqual(unmounted[0]["severity"], "error")
        self.assertIn("-v /data/models/qwen4:/data/models/qwen4:ro", unmounted[0]["remediation"])

        # Literal MODEL_PATH=... without matching mount -> FAIL
        bad_env = (
            "MODEL_PATH=/weights/qwen4-35b\n"
            "docker run --rm -v /cache:/cache img vllm serve --model \"$MODEL_PATH\"\n"
        )
        rep_env = launch_lint.lint_all(cmd=bad_env)
        self.assertFalse(rep_env["ok"])
        self.assertIn("MODEL_PATH_UNMOUNTED", {f["rule_id"] for f in rep_env["findings"]})

        # Dynamic variable without literal assignment -> PASS (no false positive)
        ok_dyn = (
            "docker run --rm -v /cache:/cache img \\\n"
            "  vllm serve --model \"${MODEL_DIR}/qwen4\"\n"
        )
        rep_dyn = launch_lint.lint_all(cmd=ok_dyn)
        self.assertTrue(rep_dyn["ok"], f"Dynamic var caused false positive: {rep_dyn['findings']}")

        # -e MODEL=/models/X + positional `vllm serve "$MODEL"` without mount -> FAIL
        bad_docker_e = (
            "docker run --rm -v /cache:/cache -e MODEL=/models/qwen4-35b img \\\n"
            "  vllm serve \"$MODEL\" --port 18100\n"
        )
        rep_e = launch_lint.lint_all(cmd=bad_docker_e)
        self.assertFalse(rep_e["ok"])
        self.assertIn("MODEL_PATH_UNMOUNTED", {f["rule_id"] for f in rep_e["findings"]})

        # Same -e MODEL=/models/X with matching mount -> PASS
        ok_docker_e = (
            "docker run --rm -v /mnt/weights:/models:ro -e MODEL=/models/qwen4-35b img \\\n"
            "  vllm serve \"$MODEL\" --port 18100\n"
        )
        rep_e_ok = launch_lint.lint_all(cmd=ok_docker_e)
        self.assertTrue(rep_e_ok["ok"], f"Unexpected failures: {rep_e_ok['findings']}")

        # Optional --check-host-fs catches empty host mount directory
        import tempfile
        with tempfile.TemporaryDirectory() as td:
            empty_dir = Path(td) / "empty_models"
            empty_dir.mkdir()
            cmd_empty = (
                f"docker run --rm -v {empty_dir}:/models:ro -e MODEL=/models img vllm serve \"$MODEL\"\n"
            )
            rep_empty = launch_lint.lint_all(cmd=cmd_empty, check_host_fs=True)
            self.assertFalse(rep_empty["ok"])
            self.assertIn("MODEL_HOST_DIR_EMPTY_OR_MISSING", {f["rule_id"] for f in rep_empty["findings"]})

            (empty_dir / "config.json").write_text("{}", encoding="utf-8")
            rep_nonempty = launch_lint.lint_all(cmd=cmd_empty, check_host_fs=True)
            self.assertTrue(rep_nonempty["ok"], f"Unexpected failures: {rep_nonempty['findings']}")

    def test_entrypoint_override_and_mbt_ablation_flag(self) -> None:
        bad_ep = (
            "docker run --rm --entrypoint bash -v /data/models:/models:ro "
            "vllm-ascend:latest -c 'vllm serve /models/qwen4'"
        )
        rep_ep = launch_lint.lint_all(cmd=bad_ep)
        self.assertFalse(rep_ep["ok"])
        self.assertIn("LINT_DOCKER_ENTRYPOINT_SKIPS_CANN_ENV", {f["rule_id"] for f in rep_ep["findings"]})

        ok_ep = (
            "docker run --rm --entrypoint bash -v /data/models:/models:ro "
            "vllm-ascend:latest -c 'source /usr/local/Ascend/ascend-toolkit/set_env.sh && vllm serve /models/qwen4'"
        )
        rep_ok_ep = launch_lint.lint_all(cmd=ok_ep)
        self.assertTrue(rep_ok_ep["ok"], f"Unexpected failure when set_env.sh is sourced: {rep_ok_ep['findings']}")

        mbt_cmd = "VLLM_SERVER_DEV_MODE=1 vllm serve /models/qwen4 --max-num-batched-tokens 32768"
        self.assertFalse(launch_lint.lint_all(cmd=mbt_cmd)["ok"])
        rep_ab = launch_lint.lint_all(cmd=mbt_cmd, allow_mbt_ablation=True)
        self.assertTrue(rep_ab["ok"])
        self.assertEqual(rep_ab["warning_count"], 1)

    def test_a5_container_guardrails_auto_and_strict(self) -> None:
        bad_a5 = (
            "docker run --rm --device=/dev/devmm_svm -v /data/models:/models:ro "
            "vllm-ascend:v0.35.0rc1-a5-20261230 vllm serve /models/qwen4"
        )
        rep_auto = launch_lint.lint_all(cmd=bad_a5)
        self.assertTrue(rep_auto["ok"])
        auto_rules = {f["rule_id"] for f in rep_auto["findings"]}
        self.assertIn("LINT_A5_DEVMM_SVM_NOT_EXIST", auto_rules)
        self.assertIn("LINT_A5_REQUIRES_PRIVILEGED", auto_rules)

        rep_strict = launch_lint.lint_all(cmd=bad_a5, target_chip="a5")
        self.assertFalse(rep_strict["ok"])
        self.assertEqual(rep_strict["error_count"], 2)

        ok_a5 = (
            "docker run --rm --privileged -e ASCEND_RT_VISIBLE_DEVICES=0 -v /data/models:/models:ro "
            "vllm-ascend:v0.35.0rc1-a5-20261230 vllm serve /models/qwen4"
        )
        rep_ok = launch_lint.lint_all(cmd=ok_a5, target_chip="a5")
        self.assertTrue(rep_ok["ok"], f"Unexpected A5 lint failure: {rep_ok['findings']}")
        self.assertEqual(rep_ok["warning_count"], 0)


class TestLaneAffinityRRStrategy(unittest.TestCase):
    def test_fast_multimodal_prefix_key_skips_full_json_parse(self) -> None:
        raw = b"0" * 5000 + b"UNIQUE_FRAME_A" + b"1" * 260000
        k1, w1 = extract_prefix_key_and_weight(raw)
        k2, w2 = extract_prefix_key_and_weight(raw)
        self.assertTrue(k1)
        self.assertEqual(k1, k2)
        self.assertEqual(w1, 1_000_000)
        self.assertEqual(w2, 1_000_000)

    def test_long_affinity_concentration_short_clean_lane_and_reset_clear(self) -> None:
        backends = [
            ("127.0.0.1", 19201, "http://127.0.0.1:19201"),
            ("127.0.0.1", 19202, "http://127.0.0.1:19202"),
            ("127.0.0.1", 19203, "http://127.0.0.1:19203"),
        ]
        srv = RRProxyServer(
            ("127.0.0.1", 0),
            backends,
            timeout=5.0,
            router_strategy="lane_affinity_rr",
            long_chars=200,
            long_per_die=2,
        )
        try:
            doc_a = json.dumps({"messages": [{"role": "user", "content": "DOC_A_" + ("x" * 250)}]}).encode()
            doc_b = json.dumps({"messages": [{"role": "user", "content": "DOC_B_" + ("y" * 250)}]}).encode()
            short_req = json.dumps({"messages": [{"role": "user", "content": "turn on ac"}]}).encode()

            # Same long prefix concentrates onto 1 replica (APC affinity hit) up to long_per_die
            be_a1, is_l1, w1 = srv.select_and_reserve_backend(doc_a)
            be_a2, is_l2, w2 = srv.select_and_reserve_backend(doc_a)
            self.assertTrue(is_l1 and is_l2)
            self.assertEqual(be_a1[2], be_a2[2])

            # 3rd concurrent request for doc_a spills because long_per_die=2
            be_a3, _, w3 = srv.select_and_reserve_backend(doc_a)
            self.assertNotEqual(be_a3[2], be_a1[2])

            # Release spill, send distinct doc_b -> picks a clean replica (different from be_a1)
            srv.release_backend_weight(be_a3[2], is_long=True, weight=w3)
            be_b1, _, wb1 = srv.select_and_reserve_backend(doc_b)
            self.assertNotEqual(be_b1[2], be_a1[2])

            # Short requests avoid both dirty replicas (be_a1 and be_b1) and land on the 3rd clean replica
            clean_expected = ({b[2] for b in backends} - {be_a1[2], be_b1[2]}).pop()
            for _ in range(3):
                be_s, is_ls, ws = srv.select_and_reserve_backend(short_req)
                self.assertFalse(is_ls)
                self.assertEqual(be_s[2], clean_expected)
                srv.release_backend_weight(be_s[2], is_long=False, weight=ws)

            snap = srv.metrics_snapshot()
            self.assertEqual(snap["router_strategy"], "lane_affinity_rr")
            self.assertEqual(snap["router_stats"]["affinity_hits"], 1)
            self.assertEqual(snap["router_stats"]["short_requests"], 3)
            self.assertGreaterEqual(snap["router_stats"]["tracked_prefix_keys"], 2)

            # Reset clears prefix bindings cleanly
            srv.clear_prefix_affinity()
            self.assertEqual(srv.metrics_snapshot()["router_stats"]["tracked_prefix_keys"], 0)
            srv.release_backend_weight(be_a1[2], is_long=True, weight=w1)
            srv.release_backend_weight(be_a2[2], is_long=True, weight=w2)
            srv.release_backend_weight(be_b1[2], is_long=True, weight=wb1)
        finally:
            srv.server_close()

    def test_event_driven_prefix_coalescing_wakeup_and_warmed_sticky_retention(self) -> None:
        hits: list[tuple[str, float]] = []
        hits_lock = threading.Lock()

        def _make_backend(tag: str) -> type[BaseHTTPRequestHandler]:
            class _H(BaseHTTPRequestHandler):
                protocol_version = "HTTP/1.1"

                def log_message(self, fmt: str, *args) -> None:
                    pass

                def do_POST(self) -> None:  # noqa: N802
                    length = int(self.headers.get("Content-Length") or 0)
                    if length:
                        self.rfile.read(length)
                    now = time.perf_counter()
                    with hits_lock:
                        is_first = len(hits) == 0
                        hits.append((tag, now))
                    if is_first:
                        time.sleep(0.08)
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.send_header("Transfer-Encoding", "chunked")
                    self.send_header("Connection", "close")
                    self.end_headers()
                    c = f'data: {{"backend":"{tag}"}}\n\ndata: [DONE]\n\n'.encode("utf-8")
                    self.wfile.write(f"{len(c):x}\r\n".encode("ascii") + c + b"\r\n0\r\n\r\n")
                    self.wfile.flush()

            return _H

        b1, p1 = _start_server(_make_backend("b1"))
        b2, p2 = _start_server(_make_backend("b2"))
        backends = [
            ("127.0.0.1", p1, f"http://127.0.0.1:{p1}"),
            ("127.0.0.1", p2, f"http://127.0.0.1:{p2}"),
        ]
        proxy = RRProxyServer(
            ("127.0.0.1", 0),
            backends,
            timeout=5.0,
            router_strategy="lane_affinity_rr",
            long_chars=30000,
            prefix_coalesce_ms=800.0,
            coalesce_min_chars=100,
            short_affinity_max_inflight=6,
        )
        p_port = int(proxy.server_address[1])
        th = threading.Thread(target=proxy.serve_forever, daemon=True)
        th.start()
        try:
            payload = json.dumps({"messages": [{"role": "user", "content": "TENANT_HOT_" + ("k" * 200)}]}).encode()

            def _send_one() -> tuple[str, float]:
                t0 = time.perf_counter()
                req = urllib.request.Request(
                    f"http://127.0.0.1:{p_port}/v1/chat/completions",
                    data=payload,
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urllib.request.urlopen(req, timeout=5.0) as resp:
                    body = resp.read().decode("utf-8", errors="ignore")
                return body, time.perf_counter() - t0

            res: list[tuple[str, float] | None] = [None, None]
            t1 = threading.Thread(target=lambda: res.__setitem__(0, _send_one()))
            t2 = threading.Thread(target=lambda: res.__setitem__(1, _send_one()))
            t1.start()
            time.sleep(0.015)
            t2.start()
            t1.join(timeout=5.0)
            t2.join(timeout=5.0)

            self.assertIsNotNone(res[0])
            self.assertIsNotNone(res[1])
            # Follower wakes on Leader first-byte (~80ms), NOT the 800ms cap, and lands on SAME replica
            self.assertLess((res[1] or ("", 9.9))[1], 0.45)
            self.assertEqual(len(hits), 2)
            self.assertEqual(hits[0][0], hits[1][0])

            # 3rd request arriving AFTER Leader finished stays sticky on the warmed replica with 0ms wait
            body3, dt3 = _send_one()
            self.assertIn(hits[0][0], body3)
            self.assertLess(dt3, 0.25)
            self.assertEqual(hits[2][0], hits[0][0])

            snap = proxy.metrics_snapshot()
            self.assertGreaterEqual(snap["router_stats"]["coalesced_waits"], 1)
            self.assertGreaterEqual(snap["router_stats"]["leader_wakeups"], 1)
            self.assertGreaterEqual(snap["router_stats"]["short_affinity_hits"], 1)
        finally:
            proxy.shutdown()
            proxy.server_close()
            b1.shutdown()
            b1.server_close()
            b2.shutdown()
            b2.server_close()


if __name__ == "__main__":
    unittest.main()
