# SPDX-License-Identifier: Apache-2.0
"""Unit tests for Unified Commercial Composite Benchmark (CC-Bench v1.1)."""
from __future__ import annotations

import base64
import json
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from infer_rsi.bench.commercial_composite import (
    CANONICAL_SLICES,
    DATASET_ID,
    EvolutionPoint,
    _build_chat_payload,
    build_composite_dataset,
    make_deterministic_png_data_uri,
    make_routeserver_rebind_hook,
    reset_prefix_cache,
    run_cc_bench_v1,
    validate_apples_to_apples,
)


class _MockOpenAIHandler(BaseHTTPRequestHandler):
    seen_payloads: list[dict] = []
    reset_hits: int = 0
    rebind_payloads: list[dict] = []

    def log_message(self, format: str, *args) -> None:  # noqa: A002
        return

    def do_POST(self) -> None:  # noqa: N802
        length = int(self.headers.get("Content-Length", "0"))
        body = self.rfile.read(length) if length > 0 else b"{}"
        if self.path == "/cluster/instance/rebind-role":
            payload = json.loads(body.decode("utf-8"))
            type(self).rebind_payloads.append(payload)
            self.send_response(200)
            self.end_headers()
            self.wfile.write(b'{"result":"accepted","drained_ms":12,"remaining_inflight":0}')
            return
        if self.path == "/reset_prefix_cache":
            type(self).reset_hits += 1
            self.send_response(200)
            self.end_headers()
            self.wfile.write(b'{"ok":true}')
            return
        if self.path == "/v1/chat/completions":
            payload = json.loads(body.decode("utf-8"))
            type(self).seen_payloads.append(payload)
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            chunks = [
                {"choices": [{"delta": {"content": "ok"}}]},
                {"choices": [{"delta": {"content": " done"}}], "usage": {"completion_tokens": 12}},
            ]
            for c in chunks:
                self.wfile.write(f"data: {json.dumps(c)}\n\n".encode("utf-8"))
            self.wfile.write(b"data: [DONE]\n\n")
            return
        self.send_response(404)
        self.end_headers()


class TestCommercialCompositeV11(unittest.TestCase):
    def test_deterministic_png_is_valid_png(self) -> None:
        uri0 = make_deterministic_png_data_uri(width=64, height=48, frame_idx=0)
        uri1 = make_deterministic_png_data_uri(width=64, height=48, frame_idx=1)
        self.assertTrue(uri0.startswith("data:image/png;base64,"))
        raw = base64.b64decode(uri0.split(",", 1)[1])
        self.assertEqual(raw[:8], b"\x89PNG\r\n\x1a\n")
        self.assertNotEqual(uri0, uri1)

    def test_build_dataset_and_multimodal_payload(self) -> None:
        reqs = build_composite_dataset(total_requests=40, seed=42, scale_tokens=0.05, enable_slice_priority=True)
        self.assertEqual(len(reqs), 40)
        self.assertAlmostEqual(sum(s.weight for s in CANONICAL_SLICES), 1.0)
        vis_reqs = [r for r in reqs if r.has_vision_frame]
        self.assertGreater(len(vis_reqs), 0)
        payload = _build_chat_payload("qwen4", vis_reqs[0], include_vision_payload=True, vision_width=64, vision_height=48)
        content = payload["messages"][0]["content"]
        self.assertIsInstance(content, list)
        self.assertEqual(content[0]["type"], "image_url")
        self.assertTrue(content[0]["image_url"]["url"].startswith("data:image/png;base64,"))
        self.assertEqual(payload["priority"], -20)

    def test_open_loop_fault_hook_and_cache_reset(self) -> None:
        _MockOpenAIHandler.seen_payloads = []
        _MockOpenAIHandler.reset_hits = 0
        _MockOpenAIHandler.rebind_payloads = []
        srv = ThreadingHTTPServer(("127.0.0.1", 0), _MockOpenAIHandler)
        port = srv.server_address[1]
        th = threading.Thread(target=srv.serve_forever, daemon=True)
        th.start()
        try:
            url = f"http://127.0.0.1:{port}"
            hook = make_routeserver_rebind_hook(
                url,
                instance_name="b1",
                ip="127.0.0.1",
                port=21107,
                from_role="decode",
                to_role="prefill",
                drain_timeout_ms=3000,
            )
            res = run_cc_bench_v1(
                url,
                "qwen4-35b-a3b",
                concurrency=4,
                total_requests=12,
                seed=7,
                include_vision_payload=True,
                vision_width=64,
                vision_height=48,
                arrival_rate_qps=200.0,
                fault_hook=hook,
                enable_slice_priority=True,
                reset_urls=[url],
            )
            self.assertEqual(res["dataset_id"], DATASET_ID)
            self.assertEqual(res["errors"], 0)
            self.assertEqual(res["arrival_mode"], "poisson_open_loop")
            self.assertEqual(res["cache_reset"], {url: True})
            self.assertEqual(_MockOpenAIHandler.reset_hits, 1)
            self.assertTrue(res["fault_event"]["triggered"])
            self.assertTrue(res["fault_event"]["ok"])
            self.assertEqual(len(_MockOpenAIHandler.rebind_payloads), 1)
            self.assertEqual(_MockOpenAIHandler.rebind_payloads[0]["instance_name"], "b1")
            self.assertEqual(_MockOpenAIHandler.rebind_payloads[0]["to_role"], "prefill")
            self.assertTrue(any(isinstance(p["messages"][0]["content"], list) for p in _MockOpenAIHandler.seen_payloads))
        finally:
            srv.shutdown()
            srv.server_close()

    def test_apples_to_apples_validator_rejects_dataset_drift(self) -> None:
        p0 = EvolutionPoint("B0", "Stock", "atlas_a5", "img1", "qwen4", "8d", "cc_bench_v1.1", 10.0, 5.0, 0.5, 1e5, 500, 20)
        p1 = EvolutionPoint("S1", "Opt", "atlas_a5", "img1", "qwen4", "8d", "cc_bench_v1", 20.0, 18.0, 0.9, 2e5, 300, 10)
        chk = validate_apples_to_apples([p0, p1])
        self.assertFalse(chk["ok"])

    def test_aggregate_cluster_power_sums_real_nodes_without_doubling(self) -> None:
        from infer_rsi.bench.commercial_composite import aggregate_cluster_power_w

        agg = aggregate_cluster_power_w({"node_p": [4700.0, 4900.0], "node_d": [3100.0, 3300.0]}, min_nodes=2)
        self.assertTrue(agg["all_nodes_measured"])
        self.assertEqual(agg["node_count"], 2)
        self.assertEqual(agg["total_power_w"], 8000.0)
        self.assertEqual(agg["per_node_avg_w"], {"node_d": 3200.0, "node_p": 4800.0})


if __name__ == "__main__":
    unittest.main()
