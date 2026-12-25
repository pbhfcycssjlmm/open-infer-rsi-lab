# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Zero-NPU unit tests for CC-Bench v2 per-stage runner (`cc_stage_score`)."""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from infer_rsi.bench import cc_stage_score as runner
from infer_rsi.bench.cc_scorecard import COMPOSITE_LADDER, LADDER_BY_ID


class TestCCStageScore(unittest.TestCase):
    def test_warmup_and_measured_prefix_keys_are_strictly_disjoint(self) -> None:
        for sub in COMPOSITE_LADDER:
            w = runner.build_subdataset_requests(sub, 4, seed=101, prefix_tag="WARMUP")
            m = runner.build_subdataset_requests(sub, 8, seed=202, prefix_tag="MEAS")
            w_keys = {r.shared_prefix_key for r in w}
            m_keys = {r.shared_prefix_key for r in m}
            self.assertTrue(w_keys.isdisjoint(m_keys), f"warmup/measured overlap in {sub.sub_id}")

    def test_apc_reset_called_before_and_after_each_subset(self) -> None:
        sub = LADDER_BY_ID["basic_short_chat"]
        calls: list[list[str]] = []

        def fake_send(_url, _model, req):
            return {
                "req_id": req.req_id, "ok": True, "error": "",
                "ttft_ms": 120.0, "tpot_ms": 12.0, "output_tokens": 32,
                "max_tokens": req.max_tokens, "text": "Concise valid engineering explanation.",
            }

        with patch.object(runner.cc, "reset_prefix_cache", side_effect=lambda urls: calls.append(list(urls))):
            res = runner.run_one_subdataset(
                "http://127.0.0.1:9999", "qwen4", sub,
                count=6, concurrency=2, seed=42, warmup=2,
                reset_urls=["http://127.0.0.1:9999"], sender=fake_send,
            )
        self.assertEqual(len(calls), 2)
        self.assertTrue(res["apc_reset_pre"])
        self.assertTrue(res["apc_reset_post"])
        self.assertEqual(res["warmup_reqs_excluded"], 2)
        self.assertEqual(res["total_requests"], 6)
        self.assertEqual(res["sla_pass_rate"], 1.0)

    def test_empty_or_error_responses_fail_sla_automatically(self) -> None:
        sub = LADDER_BY_ID["basic_short_chat"]

        def fake_send(_url, _model, req):
            if req.req_id == 0:
                return {"req_id": 0, "ok": False, "error": "HTTP 500", "ttft_ms": 0.0, "tpot_ms": 0.0, "output_tokens": 0, "max_tokens": 128, "text": ""}
            if req.req_id == 1:
                return {"req_id": 1, "ok": True, "error": "", "ttft_ms": 50.0, "tpot_ms": 10.0, "output_tokens": 10, "max_tokens": 128, "text": "   "}
            return {"req_id": req.req_id, "ok": True, "error": "", "ttft_ms": 100.0, "tpot_ms": 10.0, "output_tokens": 32, "max_tokens": 128, "text": "Valid detailed answer on Raft consensus."}

        res = runner.run_one_subdataset(
            "http://127.0.0.1:9999", "qwen4", sub,
            count=4, concurrency=2, seed=7, warmup=0, sender=fake_send,
        )
        self.assertEqual(res["errors"], 1)
        self.assertAlmostEqual(res["sla_pass_rate"], 0.5, places=3)
        m = runner.aggregate_rounds([res], sub, "atlas_a5_950dt_8die")
        self.assertAlmostEqual(m.degenerate_ratio, 1 / 3, places=2)

    def test_gpu_power_sampler_parses_nvidia_smi_csv(self) -> None:
        import threading
        samples: list[float] = []
        stop = threading.Event()
        fake_csv = "0, 310.5\n1, 320.5\n2, 999.0\n4, 300.0\n5, 305.0\n"

        def fake_check_output(*_a, **_kw):
            stop.set()
            return fake_csv

        with patch.object(runner.subprocess, "check_output", side_effect=fake_check_output):
            runner.sample_gpu_power(stop, samples, {0, 1, 4, 5})
        self.assertEqual(len(samples), 1)
        self.assertAlmostEqual(samples[0], 1236.0, places=1)

    def test_tidal_phase_shift_is_ordered_blackbox_p_d_p(self) -> None:
        sub = LADDER_BY_ID["high_tidal_phase_shift"]
        self.assertFalse(sub.fault_injection)
        reqs = runner.build_subdataset_requests(sub, 9, seed=11, prefix_tag="MEAS")
        # Phase A (0..2): Prefill-dominant (long prompt, short 48-tok output)
        # Phase B (3..5): Decode-dominant (short prompt, long 512-tok output)
        # Phase C (6..8): Back to Prefill-dominant
        self.assertTrue(all(r.max_tokens == 48 and len(r.prompt) > 5000 for r in reqs[:3]))
        self.assertTrue(all(r.max_tokens == 512 and len(r.prompt) < 1000 for r in reqs[3:6]))
        self.assertTrue(all(r.max_tokens == 48 and len(r.prompt) > 5000 for r in reqs[6:]))

    def test_stream_openai_chat_multimodal_builds_valid_png_data_uri(self) -> None:
        import json

        sub = LADDER_BY_ID["adv_multimodal"]
        req = next(r for r in runner.build_subdataset_requests(sub, 4, seed=7) if r.has_vision_frame)
        captured: list[dict] = []

        class _FakeResp:
            def __enter__(self):
                return self

            def __exit__(self, *_a):
                return False

            def __iter__(self):
                yield b'data: {"choices":[{"delta":{"content":"Lane clear."}}]}\n'
                yield b'data: {"choices":[],"usage":{"completion_tokens":3}}\n'
                yield b"data: [DONE]\n"

        def fake_urlopen(http_req, timeout=180.0):
            captured.append(json.loads(http_req.data.decode("utf-8")))
            return _FakeResp()

        with patch.object(runner.urllib.request, "urlopen", side_effect=fake_urlopen):
            out = runner.stream_openai_chat("http://127.0.0.1:9999", "qwen4", req)
        self.assertTrue(out["ok"], out)
        self.assertEqual(out["output_tokens"], 3)
        parts = captured[0]["messages"][0]["content"]
        self.assertIsInstance(parts, list)
        # Prefix hygiene: shared text precedes dynamic vision image frame
        self.assertEqual(parts[0]["type"], "text")
        self.assertTrue(parts[1]["image_url"]["url"].startswith("data:image/png;base64,"))

    def test_calibrated_longctx_prompts_stay_within_32k_context_budget(self) -> None:
        sub = LADDER_BY_ID["adv_longctx_rag"]
        reqs = runner.build_subdataset_requests(sub, 4, seed=42, prefix_tag="MEAS")
        for r in reqs:
            words = len(r.prompt.split())
            # 16K target tokens (~12-16K words), strictly well below 32768-token context ceiling
            self.assertGreater(words, 10000)
            self.assertLess(words, 20000)
            self.assertLess(len(r.prompt), 120000)

    def test_mixed_interference_rotates_four_distinct_long_prefixes(self) -> None:
        sub = LADDER_BY_ID["high_mixed_interference"]
        reqs = runner.build_subdataset_requests(sub, 16, seed=7, prefix_tag="MEAS")
        long_keys = {r.shared_prefix_key for r in reqs if ":mix_long:" in r.shared_prefix_key}
        self.assertEqual(len(long_keys), 4)

    def test_markdown_rules_and_tables_not_flagged_degenerate(self) -> None:
        from infer_rsi.bench.proofs import audit_output_quality, is_degenerate_output

        md = (
            "## Raft Leader Election\n"
            "----------------------------------------\n"
            "| Field | Value |\n"
            "| ----- | ----- |\n"
            "| Term  | 1     |\n"
            "──────────────────────────────\n"
            "│ a │ b │ c │ d │ e │ f │ g │ h │ i │ j │ k │ l │\n"
            "Nodes transition cleanly when heartbeat timeouts expire."
        )
        self.assertFalse(is_degenerate_output(md))
        self.assertEqual(audit_output_quality([md])["degenerate_ratio"], 0.0)
        self.assertTrue(is_degenerate_output("aaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"))

    def test_infer_num_dies_handles_6p2d_and_fails_closed(self) -> None:
        self.assertEqual(runner.infer_num_dies("atlas_a5_950dt_8die", "6P2D_urma"), 8)
        self.assertEqual(runner.infer_num_dies("custom_hw", "6p2d_urma"), 8)
        self.assertEqual(runner.infer_num_dies("nvidia_h800", "2P+2D_nixl"), 4)
        with self.assertRaises(ValueError):
            runner.infer_num_dies("unknown_hw", "unknown_topo")

    def test_v21_round_isolation_preserves_length_multiset_and_salts_prefixes(self) -> None:
        sub = LADDER_BY_ID["high_hotspot_skew"]
        r1 = runner.build_subdataset_requests(sub, 64, seed=20261225, prefix_tag="MEAS-R1", shuffle_seed=101)
        r2 = runner.build_subdataset_requests(sub, 64, seed=20261225, prefix_tag="MEAS-R2", shuffle_seed=202)
        self.assertEqual(sorted(len(x.prompt) for x in r1), sorted(len(x.prompt) for x in r2))
        self.assertEqual({x.shared_prefix_key for x in r1}.intersection({x.shared_prefix_key for x in r2}), set())

    def test_v21_tidal_phase_shift_guarantees_full_width_phases(self) -> None:
        sub = LADDER_BY_ID["high_tidal_phase_shift"]
        reqs = runner.build_subdataset_requests(sub, 48, seed=7, prefix_tag="MEAS-R1", concurrency=48)
        self.assertEqual(len(reqs), 144)
        self.assertTrue(all(":tidal_p:" in r.shared_prefix_key for r in reqs[:48]))
        self.assertTrue(all(":tidal_d:" in r.shared_prefix_key for r in reqs[48:96]))
        self.assertTrue(all(":tidal_p:" in r.shared_prefix_key for r in reqs[96:]))


if __name__ == "__main__":
    unittest.main()
