# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Zero-NPU loopback HTTP tests for ``mallm bench run`` and thin-shim compatibility."""

from __future__ import annotations

import http.server
import io
import json
import socketserver
import tempfile
import threading
import unittest
from contextlib import redirect_stdout
from pathlib import Path

from ascend_vllm.devtools import BenchRunConfig, ExitCode, run_serving_bench
from ascend_vllm.devtools.bench.runner import check_endpoint_health
from ascend_vllm.devtools.cli import main as cli_main


class _MockOpenAIHandler(http.server.BaseHTTPRequestHandler):
    drafts = 0
    accepted = 0

    def log_message(self, fmt: str, *args) -> None:
        return

    def do_GET(self) -> None:
        if self.path == "/health":
            self.send_response(200)
            self.end_headers()
            self.wfile.write(b"ok")
            return
        if self.path == "/metrics":
            body = (
                f'vllm:spec_decode_num_drafts_total{{engine="0"}} {self.__class__.drafts}\n'
                f'vllm:spec_decode_num_accepted_tokens_total{{engine="0"}} {self.__class__.accepted}\n'
            ).encode("utf-8")
            self.send_response(200)
            self.end_headers()
            self.wfile.write(body)
            return
        self.send_response(404)
        self.end_headers()

    def do_POST(self) -> None:
        length = int(self.headers.get("Content-Length", "0"))
        _ = self.rfile.read(length)
        self.__class__.drafts += 10
        self.__class__.accepted += 15  # AL = 1 + 15/10 = 2.50
        self.send_response(200)
        if self.path == "/v1/completions":
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            payload = {"choices": [{"text": "hello world"}], "usage": {"completion_tokens": 32}}
            self.wfile.write(json.dumps(payload).encode("utf-8"))
            return
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()
        c1 = json.dumps({"choices": [{"delta": {"content": "hi"}}]})
        c2 = json.dumps({"choices": [{"delta": {"content": " there"}}], "usage": {"completion_tokens": 24}})
        self.wfile.write(f"data: {c1}\n\ndata: {c2}\n\ndata: [DONE]\n\n".encode("utf-8"))


class _ThreadedServer(socketserver.ThreadingMixIn, http.server.HTTPServer):
    daemon_threads = True


class TestBenchRunnerLoopback(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        _MockOpenAIHandler.drafts = 0
        _MockOpenAIHandler.accepted = 0
        cls.srv = _ThreadedServer(("127.0.0.1", 0), _MockOpenAIHandler)
        cls.port = cls.srv.server_address[1]
        cls.thread = threading.Thread(target=cls.srv.serve_forever, daemon=True)
        cls.thread.start()

    @classmethod
    def tearDownClass(cls) -> None:
        cls.srv.shutdown()
        cls.srv.server_close()

    def test_live_loopback_chat_and_completions_with_prometheus_al(self) -> None:
        url = f"http://127.0.0.1:{self.port}"
        rep = run_serving_bench(
            BenchRunConfig(
                base_url=url,
                model="mock-qwen4",
                arm="c8_proto",
                host_profile="320vcpu_a3_910c",
                concurrencies=(1, 2),
                num_requests_per_c=2,
                warmup_requests=1,
            )
        )
        self.assertEqual(rep.exit_code, ExitCode.OK)
        self.assertEqual(len(rep.data["arms"]), 2)
        self.assertAlmostEqual(rep.data["arms"][0]["al"], 2.5, places=2)
        self.assertEqual(rep.data["arms"][0]["host_profile"], "320vcpu_a3_910c")

        with tempfile.TemporaryDirectory() as td:
            out_p = Path(td) / "bench.json"
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = cli_main(
                    [
                        "bench",
                        "run",
                        "--base-url",
                        url,
                        "--model",
                        "mock-qwen4",
                        "--arm",
                        "comp_arm",
                        "--host-profile",
                        "320vcpu_a3_910c",
                        "--endpoint-mode",
                        "completions",
                        "--concurrencies",
                        "1",
                        "--num-requests",
                        "2",
                        "--warmup",
                        "0",
                        "--out",
                        str(out_p),
                        "--json",
                    ]
                )
            self.assertEqual(rc, 0)
            saved = json.loads(out_p.read_text(encoding="utf-8"))
            self.assertEqual(saved["data"]["arms"][0]["arm"], "comp_arm")
            self.assertAlmostEqual(saved["data"]["arms"][0]["al"], 2.5, places=2)

            # Verify multi-concurrency `mallm bench run` envelopes pipe directly into `mallm bench compare`
            base_p = Path(td) / "base_run.json"
            cand_p = Path(td) / "cand_run.json"
            base_p.write_text(rep.to_json(), encoding="utf-8")
            cand_p.write_text(rep.to_json(), encoding="utf-8")
            cmp_buf = io.StringIO()
            with redirect_stdout(cmp_buf):
                rc_cmp = cli_main(["bench", "compare", "--baseline", str(base_p), "--candidate", str(cand_p), "--json"])
            self.assertEqual(rc_cmp, 0)
            cmp_data = json.loads(cmp_buf.getvalue())
            self.assertEqual(cmp_data["status"], "PASS")
            self.assertEqual(len(cmp_data["data"]["rows"]), 2)

    def test_unhealthy_endpoint_fails_fast(self) -> None:
        rep = run_serving_bench(
            BenchRunConfig(base_url="http://127.0.0.1:1", model="x", arm="a", host_profile="320vcpu_a3_910c"),
            health_fn=lambda _u: False,
        )
        self.assertEqual(rep.exit_code, ExitCode.FAIL)
        self.assertEqual(rep.findings[0].code, "BENCH_ENDPOINT_UNHEALTHY")

    def test_healthcheck_fallback_for_pd_proxy(self) -> None:
        class _PDProxyOnlyHealthcheck(http.server.BaseHTTPRequestHandler):
            def log_message(self, fmt: str, *args) -> None:
                return

            def do_GET(self) -> None:
                if self.path == "/healthcheck":
                    self.send_response(200)
                    self.end_headers()
                    self.wfile.write(b'{"status":"ok"}')
                    return
                self.send_response(404)
                self.end_headers()

        srv = _ThreadedServer(("127.0.0.1", 0), _PDProxyOnlyHealthcheck)
        th = threading.Thread(target=srv.serve_forever, daemon=True)
        th.start()
        try:
            self.assertTrue(check_endpoint_health(f"http://127.0.0.1:{srv.server_address[1]}"))
        finally:
            srv.shutdown()
            srv.server_close()


if __name__ == "__main__":
    unittest.main()
