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

    def test_fault_hook_fires_once_at_midpoint(self) -> None:
        sub = LADDER_BY_ID["high_elastic_resilience"]
        fired = {"n": 0}

        def hook():
            fired["n"] += 1
            return {"accepted": True}

        def fake_send(_url, _model, req):
            return {"req_id": req.req_id, "ok": True, "error": "", "ttft_ms": 200.0, "tpot_ms": 15.0, "output_tokens": 32, "max_tokens": 192, "text": "Healthy response after elastic rebind."}

        res = runner.run_one_subdataset(
            "http://127.0.0.1:9999", "qwen4", sub,
            count=6, concurrency=2, seed=9, warmup=0, fault_hook=hook, sender=fake_send,
        )
        self.assertEqual(fired["n"], 1)
        self.assertTrue(res["fault_event"]["triggered"])
        self.assertTrue(res["fault_event"]["ok"])


if __name__ == "__main__":
    unittest.main()
