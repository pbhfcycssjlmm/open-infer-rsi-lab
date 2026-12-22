# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Zero-NPU unit tests for V2.0-alpha research-discovery detectors."""

from __future__ import annotations

import unittest

from ascend_vllm.devtools.advisor import (
    DoctorRequest,
    check_mamba_chunk_alignment,
    run_preflight_doctor,
)
from ascend_vllm.devtools.bench import BenchRunConfig, run_serving_bench
from ascend_vllm.devtools.testing import BUILTIN_POSTMORTEM_CASES, run_red_green_selftest


class TestV20ResearchDiscovery(unittest.TestCase):
    def test_mamba_chunk_alignment_error_warn_and_silent(self) -> None:
        # 2048 vs 1152 -> 43.75% wasted -> hard ERROR recommending 2304
        err = check_mamba_chunk_alignment(2048, 1152, enable_prefix_caching=True)
        self.assertIsNotNone(err)
        self.assertEqual(err.code, "MALLM-E009")
        self.assertEqual(err.severity.value, "error")
        self.assertEqual(err.evidence["effective_chunk"], 1152)
        self.assertEqual(err.evidence["recommended_mbt"], 2304)

        # 2048 vs 1600 -> 21.88% wasted -> WARN recommending 3200
        warn = check_mamba_chunk_alignment(2048, 1600, enable_prefix_caching=True)
        self.assertIsNotNone(warn)
        self.assertEqual(warn.severity.value, "warn")
        self.assertEqual(warn.evidence["recommended_mbt"], 3200)

        # Aligned multiples, small remainder, sub-block, or APC=False stay silent
        self.assertIsNone(check_mamba_chunk_alignment(2304, 1152, enable_prefix_caching=True))
        self.assertIsNone(check_mamba_chunk_alignment(4608, 1152, enable_prefix_caching=True))
        self.assertIsNone(check_mamba_chunk_alignment(8192, 1152, enable_prefix_caching=True))
        self.assertIsNone(check_mamba_chunk_alignment(1024, 1152, enable_prefix_caching=True))
        self.assertIsNone(check_mamba_chunk_alignment(2048, 1152, max_model_len=1152, enable_prefix_caching=True))
        self.assertIsNone(check_mamba_chunk_alignment(2048, 1152, enable_prefix_caching=False))

    def test_doctor_flags_mamba_truncation(self) -> None:
        clean_env = {
            "ACLNN_CACHE_LIMIT": "2048",
            "MALLOC_ARENA_MAX": "4",
            "MALLOC_TRIM_THRESHOLD_": "131072",
        }
        bad = run_preflight_doctor(
            DoctorRequest(
                spec_mode="mtp",
                driver_version="25.5.1",
                cann_version="9.3.0.P253",
                max_num_batched_tokens=2048,
                enable_prefix_caching=True,
                mamba_block_size=1152,
            ),
            env=clean_env,
        )
        self.assertEqual(int(bad.exit_code), 2)
        self.assertIn("MALLM-E009", [f.code for f in bad.findings])

        good = run_preflight_doctor(
            DoctorRequest(
                spec_mode="mtp",
                driver_version="25.5.1",
                cann_version="9.3.0.P253",
                max_num_batched_tokens=2304,
                enable_prefix_caching=True,
                mamba_block_size=1152,
            ),
            env=clean_env,
        )
        self.assertEqual(int(good.exit_code), 0)

    def test_bench_cold_jit_ttft_spike_detector(self) -> None:
        ttfts = iter([100.0, 110.0, 105.0, 4500.0])
        cfg = BenchRunConfig(
            base_url="http://127.0.0.1:9999",
            model="qwen4-35b-a3b",
            arm="jit_test",
            host_profile="320vcpu_a3_910c",
            concurrencies=(4,),
            num_requests_per_c=4,
            dies=4,
            warmup_requests=0,
        )
        rep = run_serving_bench(
            cfg,
            health_fn=lambda _: True,
            metrics_fn=lambda _: {},
            request_fn=lambda _c, _i: {
                "ok": True,
                "out_tokens": 64,
                "ttft_ms": next(ttfts),
                "wall_ms": 200.0,
                "text": "Normal text output",
            },
        )
        self.assertEqual(int(rep.exit_code), 1)
        self.assertIn("ANOMALY_COLD_JIT_CONTAMINATION", [f.code for f in rep.findings])

    def test_red_021_in_postmortem_suite(self) -> None:
        target = [c for c in BUILTIN_POSTMORTEM_CASES if c.case_id in ("RED-021", "RED-022")]
        self.assertEqual(len(target), 2)
        rep = run_red_green_selftest(cases=target)
        self.assertTrue(rep.all_passed)
        self.assertEqual(len(rep.outcomes), 2)

    def test_mme_upper_tail_and_mooncake_blhnc_guard(self) -> None:
        from ascend_vllm.devtools.verify import evaluate_mme_gate

        clean_env = {
            "ACLNN_CACHE_LIMIT": "2048",
            "MALLOC_ARENA_MAX": "4",
            "MALLOC_TRIM_THRESHOLD_": "131072",
        }
        warn_unset = run_preflight_doctor(
            DoctorRequest(
                spec_mode="mtp",
                driver_version="25.5.1",
                cann_version="9.3.0.P253",
                is_pd=True,
                enable_prefix_caching=True,
                max_num_batched_tokens=4608,
            ),
            env=clean_env,
        )
        self.assertEqual(int(warn_unset.exit_code), 1)
        self.assertIn("MALLM-E010", [f.code for f in warn_unset.findings])

        ok_blhnc = run_preflight_doctor(
            DoctorRequest(
                spec_mode="mtp",
                driver_version="25.5.1",
                cann_version="9.3.0.P253",
                is_pd=True,
                enable_prefix_caching=True,
                max_num_batched_tokens=4608,
            ),
            env={**clean_env, "VLLM_KV_CACHE_LAYOUT": "BLHNC"},
        )
        self.assertEqual(int(ok_blhnc.exit_code), 0)

        hi_mme = evaluate_mme_gate(total_score=2223.15, errors=0, unparsed=1, claim_lossless=True)
        self.assertEqual(int(hi_mme.exit_code), 0)
        lo_mme = evaluate_mme_gate(total_score=2134.01, errors=0, unparsed=1, claim_lossless=True)
        self.assertEqual(int(lo_mme.exit_code), 2)


if __name__ == "__main__":
    unittest.main()
