# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Contract tests for Benchmark v3 core: Keep-Alive SSE, .so power telemetry, CJK degeneracy, peer_compare & trace_replay."""
from __future__ import annotations

import json
import threading
import time
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from unittest.mock import patch

from infer_rsi.bench import peer_compare, power_telemetry, trace_replay
from infer_rsi.bench.http_client import close_thread_connections, estimate_prompt_tokens, stream_openai_chat
from infer_rsi.bench.proofs import is_degenerate_output


class _SSEServer:
    def __init__(self, chunks: list[str], finish_reason: str = "stop", delay_s: float = 0.015) -> None:
        self.chunks = chunks
        self.finish_reason = finish_reason
        self.delay_s = delay_s
        self.seen_stream_flags: list[bool] = []
        self._srv: ThreadingHTTPServer | None = None
        self._th: threading.Thread | None = None
        self.url = ""

    def __enter__(self) -> "_SSEServer":
        parent = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, fmt: str, *args) -> None:
                return

            def do_POST(self) -> None:
                ln = int(self.headers.get("Content-Length", "0"))
                body = json.loads(self.rfile.read(ln).decode("utf-8"))
                parent.seen_stream_flags.append(bool(body.get("stream")))
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Transfer-Encoding", "chunked")
                self.end_headers()

                def send_chunk(text: str) -> None:
                    data = text.encode("utf-8")
                    self.wfile.write(f"{len(data):x}\r\n".encode("ascii") + data + b"\r\n")
                    self.wfile.flush()

                for i, tok in enumerate(parent.chunks):
                    if i > 0:
                        time.sleep(parent.delay_s)
                    ev = {"choices": [{"delta": {"content": tok}, "finish_reason": None}]}
                    send_chunk(f"data: {json.dumps(ev, ensure_ascii=False)}\n\n")
                end_ev = {
                    "choices": [{"delta": {}, "finish_reason": parent.finish_reason}],
                    "usage": {"prompt_tokens": 42, "completion_tokens": len(parent.chunks), "prompt_tokens_details": {"cached_tokens": 16}},
                }
                send_chunk(f"data: {json.dumps(end_ev)}\n\n")
                send_chunk("data: [DONE]\n\n")
                self.wfile.write(b"0\r\n\r\n")
                self.wfile.flush()

        self._srv = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        port = self._srv.server_address[1]
        self.url = f"http://127.0.0.1:{port}"
        self._th = threading.Thread(target=self._srv.serve_forever, daemon=True)
        self._th.start()
        return self

    def __exit__(self, *args) -> None:
        close_thread_connections()
        if self._srv is not None:
            self._srv.shutdown()
            self._srv.server_close()


class TestBenchV3Core(unittest.TestCase):
    def test_cjk_and_english_degeneracy_detection(self) -> None:
        self.assertTrue(is_degenerate_output("好的，我为您打开空调。" * 20))
        self.assertTrue(is_degenerate_output("请立即减速靠边停车并开启双闪。" * 30))
        self.assertTrue(is_degenerate_output("hello world foo bar " * 10))
        self.assertFalse(is_degenerate_output("车辆前方约50米处有一辆白色轿车正在右转，建议适当减速保持安全车距并关注右侧非机动车道动态。"))
        self.assertFalse(is_degenerate_output('{"tool": "set_hvac_zone_temp", "zone": "driver", "temp_c": 22.5}'))

    def test_prompt_token_estimator_distinguishes_cjk_and_images(self) -> None:
        en_est = estimate_prompt_tokens("a" * 100, num_images=0)
        zh_est = estimate_prompt_tokens("测" * 100, num_images=0)
        mm_est = estimate_prompt_tokens("hi", num_images=4)
        self.assertGreater(zh_est, en_est * 2)
        self.assertGreater(mm_est, 8000)

    def test_http_client_records_itl_finish_reason_and_reuses_conn(self) -> None:
        with _SSEServer(["你", "好", "世", "界"], finish_reason="length", delay_s=0.01) as srv:
            r1 = stream_openai_chat(srv.url, "m", prompt="hi", max_tokens=4)
            r2 = stream_openai_chat(srv.url, "m", prompt="hi2", max_tokens=4)
            self.assertTrue(r1["ok"] and r2["ok"])
            self.assertEqual(r1["finish_reason"], "length")
            self.assertEqual(len(r1["itl_ms"]), 3)
            self.assertGreater(r1["itl_p99_ms"], 0.0)
            self.assertEqual(r1["cached_prompt_tokens"], 16)
            self.assertFalse(r1["usage_estimated"])

    def test_peer_compare_uses_streaming_sse(self) -> None:
        with _SSEServer(["tok1", "tok2", "tok3"], finish_reason="stop", delay_s=0.02) as srv:
            m = peer_compare.probe_openai_endpoint("svc", srv.url, model="m", prompts=["p1"], max_tokens=8)
            self.assertTrue(srv.seen_stream_flags and all(srv.seen_stream_flags))
            self.assertEqual(m.requests_ok, 1)
            self.assertGreater(m.itl_p99_ms, 0.0)

    def test_trace_replay_reports_real_truncated_ratio_and_blocks_1tok_bypass(self) -> None:
        prompts = [{"prompt": "hello", "max_tokens": 3, "target_input_tokens": 10}]
        with _SSEServer(["a", "b", "c"], finish_reason="length", delay_s=0.005) as srv:
            rep = trace_replay.run_replay(srv.url, "m", prompts, concurrency=1, ttft_sla_ms=5000.0, tpot_sla_ms=500.0)
            self.assertEqual(rep["truncated_ratio"], 1.0)
            self.assertGreater(rep["itl_p99_ms"], 0.0)

        with patch.object(trace_replay, "_send", return_value={
            "ok": True, "ttft_ms": 50.0, "tpot_ms": 999.0, "itl_ms": [], "out_tokens": 1,
            "expected_output_tokens": 64, "finish_reason": "length", "error": "", "text": "x",
        }):
            rep2 = trace_replay.run_replay("http://x", "m", prompts, concurrency=1, ttft_sla_ms=500.0, tpot_sla_ms=50.0)
            self.assertEqual(rep2["sla_pass_rate"], 0.0)

    def test_power_telemetry_topology_aware_dsmi_dedup_and_mismatch_fallback(self) -> None:
        # 1. A3 16-die dual-die topology with 0.2W/0.3W/0.7W pair jitter -> MUST dedup per-pair (~1316.9W, NOT 2633.8W).
        power_telemetry.reset_power_calibration_cache()
        a3_dsmi_raw = {
            0: {"power_w": 164.0}, 1: {"power_w": 164.0},
            2: {"power_w": 165.0}, 3: {"power_w": 165.2},
            4: {"power_w": 164.2}, 5: {"power_w": 164.5},
            6: {"power_w": 163.8}, 7: {"power_w": 163.8},
            8: {"power_w": 164.5}, 9: {"power_w": 164.5},
            10: {"power_w": 165.0}, 11: {"power_w": 165.7},
            12: {"power_w": 164.1}, 13: {"power_w": 164.1},
            14: {"power_w": 165.3}, 15: {"power_w": 165.3},
        }
        with patch.object(power_telemetry, "_detect_npu_dies_per_chip", return_value=(2, 1316.85)), \
             patch("infer_rsi.hardware.npu_telemetry.collect_dsmi_live", return_value=a3_dsmi_raw), \
             patch("infer_rsi.hardware.npu_telemetry.collect_dcmi_live", return_value={0: {"power_w": 999.0}}):
            w, backend = power_telemetry.sample_npu_power_once()
            self.assertEqual(backend, "dsmi")
            self.assertAlmostEqual(w, 1317.5, delta=1.5)

        # 2. A5 8-die single-die topology (384..396 W/card) -> MUST NEVER falsely halve!
        power_telemetry.reset_power_calibration_cache()
        a5_dsmi_raw = {i: {"power_w": pw} for i, pw in enumerate([384.4, 385.1, 386.0, 387.2, 388.0, 389.5, 390.1, 392.0])}
        with patch.object(power_telemetry, "_detect_npu_dies_per_chip", return_value=(1, 3102.6)), \
             patch("infer_rsi.hardware.npu_telemetry.collect_dsmi_live", return_value=a5_dsmi_raw):
            w, backend = power_telemetry.sample_npu_power_once()
            self.assertEqual(backend, "dsmi")
            self.assertAlmostEqual(w, 3102.3, delta=0.5)

        # 3. >12% mismatch vs npu-smi MUST fall back to npu-smi chip total.
        power_telemetry.reset_power_calibration_cache()
        bad_dsmi = {0: {"power_w": 500.0}, 1: {"power_w": 500.0}}
        smi_ref = {0: {"power_w": 150.0}, 1: {"power_w": 150.0}}
        with patch.object(power_telemetry, "_detect_npu_dies_per_chip", return_value=(1, 300.0)), \
             patch("infer_rsi.hardware.npu_telemetry.collect_dsmi_live", return_value=bad_dsmi), \
             patch("infer_rsi.hardware.npu_telemetry.collect_npu_smi_live", return_value=smi_ref):
            w, backend = power_telemetry.sample_npu_power_once()
            self.assertEqual(backend, "npu-smi-fallback")
            self.assertAlmostEqual(w, 300.0, places=1)
        power_telemetry.reset_power_calibration_cache()

    def test_a5_950dt_npu_smi_parser_and_single_die_detection(self) -> None:
        from infer_rsi.hardware import npu_telemetry

        sample_a5 = "\n".join([
            "+------------------------------------------------------------------------------------------------------------------+",
            "| npu-smi 25.1.rc3.2                               Version: 25.1.rc3.2                                             |",
            "+--------+------------------+---------------+----------------------------------------------------------------------+",
            "| 0      | Ascend950DT      | OK            | 388.0                 51                       0     / 0             |",
            "|        |                  | NA            | 0                     0     / 0                40021 / 98304         |",
            "+===========================+===============+======================================================================+",
            "| 1      | Ascend950DT      | OK            | 387.5                 50                       0     / 0             |",
            "|        |                  | NA            | 0                     0     / 0                37556 / 98304         |",
            "+===========================+===============+======================================================================+",
        ])
        parsed = npu_telemetry.parse_npu_smi_output(sample_a5)
        self.assertEqual(sorted(parsed.keys()), [0, 1])
        self.assertAlmostEqual(parsed[0]["power_w"], 388.0, places=1)
        self.assertAlmostEqual(parsed[1]["power_w"], 387.5, places=1)
        self.assertAlmostEqual(parsed[0]["hbm_used_mb"], 40021.0, places=1)
        dpc, total_w = power_telemetry._detect_npu_dies_per_chip(sample_a5)
        self.assertEqual(dpc, 1)
        self.assertAlmostEqual(total_w, 775.5, places=1)

    def test_a3_two_section_npu_smi_and_load_skew_dual_die_dedup(self) -> None:
        # Reproduce A3 npu-smi info with per-NPU summary + duplicate per-Chip rows (8 unique NPUs, 16 dies).
        lines = []
        for npu_id in range(8):
            lines.append(f"| {npu_id}   910C            | OK   | 164.5  38  0      |")
            for chip_id in (0, 1):
                lines.append(f"| {npu_id}   Ascend910       | OK   | 164.5  38  0      |")
                lines.append(f"| {chip_id}   Ascend910       | 0000:0{npu_id}:0{chip_id}.0 | 0  0  1000 / 65536 |")
        sample = "\n".join(lines)
        dpc, tot = power_telemetry._detect_npu_dies_per_chip(sample)
        self.assertEqual(dpc, 2)
        self.assertAlmostEqual(tot, 164.5 * 8, delta=2.0)

        # Load-time polling skew (190W vs 205W on dual-die pair) MUST still dedup cleanly when dpc=2.
        skew_raw = {0: {"power_w": 190.0}, 1: {"power_w": 205.0}, 2: {"power_w": 180.0}, 3: {"power_w": 182.0}}
        deduped = power_telemetry._dedup_dsmi_dual_die(skew_raw, dies_per_chip=2)
        self.assertAlmostEqual(sum(v["power_w"] for v in deduped.values()), 378.5, delta=0.5)


if __name__ == "__main__":
    unittest.main()
