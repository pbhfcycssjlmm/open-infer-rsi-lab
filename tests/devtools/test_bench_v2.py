# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unit tests for Bench V2 generational workload, APC anti-confound, thinking & power SDK."""

from __future__ import annotations

import io
import json
import unittest
from contextlib import redirect_stdout

from ascend_vllm.devtools.bench import (
    BENCH_V2_ARCHETYPES,
    DIVERSE_SHORT_PROMPTS,
    audit_apc_drift,
    build_bench_v2_plan,
    build_controlled_apc_prompts,
    list_agent_harnesses,
    parse_npu_smi_package_power,
    summarize_power_telemetry,
    summarize_thinking_outputs,
)
from ascend_vllm.devtools.cli import main as cli_main
from ascend_vllm.devtools.core.types import Severity


class TestBenchV2(unittest.TestCase):
    def test_diverse_short_prompts_and_controlled_apc_generator(self) -> None:
        self.assertGreaterEqual(len(set(DIVERSE_SHORT_PROMPTS)), 16)
        cold = build_controlled_apc_prompts("fixed_apc_0pct_16k", 4, run_salt="t0")
        self.assertEqual(cold["shared_words"], 0)
        self.assertEqual(cold["seed_prompts"], [])
        self.assertEqual(len(set(cold["eval_prompts"])), 4)

        steady = build_controlled_apc_prompts("fixed_apc_80pct_16k", 4, run_salt="t80", seed_count=6)
        self.assertEqual(steady["shared_words"], 1280)
        self.assertEqual(steady["unique_tail_words"], 320)
        self.assertEqual(len(steady["seed_prompts"]), 6)
        self.assertEqual(len(steady["dataset_sha256"]), 64)
        self.assertEqual(steady["prefix_source"], "agent_harness")
        self.assertNotIn("ctx_t80_0_tok", steady["eval_prompts"][0])

    def test_real_agent_harness_corpus_and_synthetic_control(self) -> None:
        harnesses = list_agent_harnesses()
        names = {h["harness"] for h in harnesses}
        self.assertTrue({"codex_cli", "gemini_cli", "cline", "aider", "swe_agent"}.issubset(names))
        for h in harnesses:
            self.assertIn(h["license"], ("Apache-2.0", "MIT"))
            self.assertGreater(h["words"], 500)

        codex = build_controlled_apc_prompts("fixed_apc_98pct_16k", 3, harness_name="codex_cli", run_salt="cx")
        self.assertEqual(codex["prefix_source"], "agent_harness")
        self.assertEqual(codex["used_harnesses"], ["codex_cli"])
        self.assertEqual(codex["harness_licenses"], {"codex_cli": "Apache-2.0"})
        self.assertNotIn("ctx_cx_0_tok", codex["eval_prompts"][0])

        synth = build_controlled_apc_prompts("fixed_apc_80pct_16k", 2, prefix_source="synthetic", run_salt="sy")
        self.assertEqual(synth["prefix_source"], "synthetic")
        self.assertIn("ctx_sy_0_tok", synth["eval_prompts"][0])

    def test_apc_drift_anti_confound_guard(self) -> None:
        ok_f = audit_apc_drift(0.80, 0.8215)
        self.assertEqual(ok_f.severity, Severity.OK)
        self.assertEqual(ok_f.code, "BENCH_V2_APC_CONTROLLED_OK")

        bad_f = audit_apc_drift(0.0, 0.49)
        self.assertEqual(bad_f.severity, Severity.ERROR)
        self.assertEqual(bad_f.code, "BENCH_V2_APC_CONFOUND_DETECTED")

    def test_npu_smi_power_parser_and_pool_asymmetry(self) -> None:
        sample_out = """
| 0     Ascend910           | OK            | 164.2       48                0    / 0             |
| 0     Ascend910           | OK            | -           49                0    / 0             |
| 1     Ascend910           | OK            | 168.4       47                0    / 0             |
| 4     Ascend910           | Alarm         | 220.0       55                0    / 0             |
| 6     Ascend910           | OK            | 240.0       54                0    / 0             |
"""
        w = parse_npu_smi_package_power(sample_out, target_npus={0, 1, 4, 6})
        self.assertEqual(w, {0: 164.2, 1: 168.4, 4: 220.0, 6: 240.0})
        summary = summarize_power_telemetry([w, w], tok_s=4000.0, prefill_npus=(0, 1), decode_npus=(4, 6))
        self.assertAlmostEqual(summary["avg_power_w"], 792.6, places=1)
        self.assertAlmostEqual(summary["prefill_pool_w"], 332.6, places=1)
        self.assertAlmostEqual(summary["decode_pool_w"], 460.0, places=1)
        self.assertGreater(summary["tok_per_mw"], 5_000_000)

    def test_thinking_telemetry_catches_unclosed_think_and_truncation(self) -> None:
        recs = [
            {"raw_text": "<think>step1 step2</think>Yes", "finish_reason": "stop", "completion_tokens": 120},
            {"raw_text": "<think>long chain cut off", "finish_reason": "length", "completion_tokens": 4096},
        ]
        t = summarize_thinking_outputs(recs)
        self.assertEqual(t["unclosed_think_count"], 1)
        self.assertEqual(t["length_truncated_count"], 1)
        self.assertAlmostEqual(t["truncation_rate"], 0.5)
        self.assertEqual(t["max_completion_tokens"], 4096)

    def test_model_to_workload_fit_and_cli(self) -> None:
        # Authentic workhorse workload on 35B-A3B -> PASS with 4P+4D topology
        rep_ok = build_bench_v2_plan("agent_rag_multiturn", total_dies=8, model_profile="qwen4-35b-a3b")
        self.assertEqual(rep_ok.status, "PASS")
        self.assertEqual(rep_ok.data["topology"]["topology_label"], "4P+4D")

        # Heavy 2K-output Coding archetype on 35B-A3B -> explicit WARN enforcing Model-to-Workload Fit
        rep_warn = build_bench_v2_plan("coding_long_output_27b", total_dies=8, model_profile="qwen4-35b-a3b")
        self.assertEqual(rep_warn.status, "WARN")
        self.assertTrue(any(f.code == "BENCH_V2_MODEL_WORKLOAD_MISMATCH" for f in rep_warn.findings))

        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = cli_main(["bench", "v2", "--list-archetypes", "--json"])
        self.assertEqual(rc, 0)
        listed = json.loads(buf.getvalue())
        self.assertEqual(len(listed), len(BENCH_V2_ARCHETYPES))

    def test_oracle_prefix_ceiling_and_capture_efficiency(self) -> None:
        from ascend_vllm.devtools.bench import (
            compute_oracle_prefix_ceiling,
            evaluate_cache_capture_efficiency,
        )

        # 4 workspaces x 2 turns each, 640-token prefix + 64-token unique suffix -> r_oracle for 2nd turn = 640/704
        # Across 2 turns: 4 cold turns + 4 warm turns -> oracle_hits = 4*640 / (8*704) = 0.4545
        seqs = []
        for turn in range(2):
            for ws in range(4):
                prefix = [ws * 10000 + i for i in range(640)]
                suffix = [900000 + turn * 1000 + ws * 100 + j for j in range(64)]
                seqs.append(prefix + suffix)
        prof = compute_oracle_prefix_ceiling(seqs, block_size=640, single_die_kv_tokens=2000, pool_dies=4)
        self.assertEqual(prof["unique_blocks"], 4)
        self.assertEqual(prof["working_set_tokens"], 2560)
        self.assertTrue(prof["multi_tenant_lru_cliff_regime"])
        self.assertAlmostEqual(prof["r_oracle"], (4 * 640) / (8 * 704), places=4)

        eff = evaluate_cache_capture_efficiency(0.9837, 0.9837, 0.9836)
        self.assertEqual(eff["eta_p_pct"], 100.0)
        self.assertAlmostEqual(eff["eta_d_pct"], 99.99, places=2)

    def test_authentic_single_harness_multitenant_workspaces_and_schedule(self) -> None:
        from ascend_vllm.devtools.bench import (
            BENCH_V2_ARCHETYPES,
            build_authentic_agent_workspaces,
            build_request_schedule,
        )

        self.assertIn("multitenant_uniform_120ws", BENCH_V2_ARCHETYPES)
        self.assertIn("multitenant_zipf_flashcrowd_s130", BENCH_V2_ARCHETYPES)
        ws = build_authentic_agent_workspaces(num_workspaces=10, target_prefix_words=1200)
        self.assertEqual(len(ws), 10)
        # Verify each workspace carries exactly ONE single Agent Harness system section + real repo files
        for item in ws:
            self.assertEqual(item["prefix_text"].count("## System Instructions ("), 1)
            self.assertIn("### File: `", item["prefix_text"])
            self.assertGreaterEqual(item["prefix_words"], 900)
        # Verify Zipf schedule is genuinely skewed while uniform is balanced
        u_sched = build_request_schedule(10, 100, distribution="uniform", seed=42)
        z_sched = build_request_schedule(10, 200, distribution="zipf", zipf_s=1.30, seed=42)
        self.assertEqual(u_sched.count(0), 10)
        self.assertGreater(z_sched.count(0), 40)

    def test_dual_window_oracle_and_repro_presets(self) -> None:
        from ascend_vllm.devtools.bench.multitenant import MULTITENANT_PRESETS
        from ascend_vllm.devtools.bench.v2 import compute_oracle_prefix_ceiling

        seqs = []
        for w in range(4):
            seqs.append(list(range((w + 1) * 10000, (w + 1) * 10000 + 1920)) + list(range(900000 + w * 100, 900000 + w * 100 + 80)))
        for r in range(12):
            w = r % 4
            seqs.append(list(range((w + 1) * 10000, (w + 1) * 10000 + 1920)) + list(range(950000 + r * 100, 950000 + r * 100 + 80)))
        prof = compute_oracle_prefix_ceiling(seqs, block_size=640, warmup_count=4)
        self.assertAlmostEqual(prof["r_oracle"], (12 * 1920) / (16 * 2000), places=4)
        self.assertAlmostEqual(prof["r_oracle_steady"], 1920 / 2000, places=4)
        self.assertIn("flash_crowd_24k_4d", MULTITENANT_PRESETS)
        self.assertIn("flash_crowd_24k_6d_8d", MULTITENANT_PRESETS)


if __name__ == "__main__":
    unittest.main()
