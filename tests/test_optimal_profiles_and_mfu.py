# SPDX-License-Identifier: Apache-2.0
"""Unit tests for unified optimal profiles, runner parity guard, MFU/MBU, and cross-hw anomaly alarm."""
from __future__ import annotations

import unittest
from pathlib import Path

from infer_rsi.bench.cc_scorecard import HW_ROOFLINE_SPEC, compute_mfu_mbu
from infer_rsi.ops.optimal_profiles import (
    HW_DELTA_OVERRIDES,
    audit_runner_config_parity,
    resolve_optimal_profile,
)
from infer_rsi.ops.self_audit import audit_scorecard_payload


class OptimalProfilesAndMfuTest(unittest.TestCase):
    def test_resolve_all_hw_profiles_share_common_optimal_knobs(self) -> None:
        for hw in HW_DELTA_OVERRIDES:
            prof = resolve_optimal_profile(hw)
            if hw == "atlas_a5_950dt":
                self.assertEqual(prof["engine"]["ec_cpu_bytes"], 0)
                self.assertFalse(prof["engine"]["enable_npugraph_ex"])
                self.assertEqual(prof["env"]["VLLM_ASCEND_HC_DECOMPOSED_PREFILL_MIN_ROWS"], "2048")
                self.assertEqual(prof["env"]["VLLM_ASCEND_QSA_META_TRITON"], "1")
            else:
                self.assertEqual(prof["engine"]["ec_cpu_bytes"], 2147483648)
            if hw == "atlas_a3_910c":
                self.assertTrue(prof["engine"]["engram_cpu_offload"])
                self.assertEqual(prof["engine"]["prefill_max_num_batched_tokens"], 6400)
                self.assertEqual(prof["engine"]["encoder_cudagraph_token_budgets"], [256, 512, 1024, 4096, 8192])
                self.assertEqual(prof["engine"]["gdn_internal_prefill_checkpoints"], "pure_p")
                self.assertEqual(prof["env"]["VLLM_ASCEND_GDN_PREFILL_VFIRST_FALSE"], "0")
                self.assertEqual(prof["router"]["swing_count"], 2)
            else:
                self.assertFalse(prof["engine"]["engram_cpu_offload"])
                self.assertEqual(prof["env"]["VLLM_ASCEND_GDN_PREFILL_VFIRST_FALSE"], "1")
            self.assertEqual(prof["engine"]["num_speculative_tokens"], 1)
            self.assertEqual(prof["env"]["TASK_QUEUE_ENABLE"], "1")
            self.assertEqual(prof["env"]["VLLM_ASCEND_HC_DECOMPOSED_PERSISTENT"], "1")
            self.assertEqual(prof["env"]["VLLM_ASCEND_PREFILL_MTP_ATTN_ONLY"], "1")
            if hw == "atlas_a5_950dt":
                self.assertEqual(prof["router"]["auto_rebind_sustain_ticks"], 4)
                self.assertEqual(prof["router"]["auto_rebind_cooldown_secs"], 4)
                self.assertEqual(prof["router"]["auto_rebind_d_overload_reqs"], 36)
            else:
                self.assertEqual(prof["router"]["auto_rebind_sustain_ticks"], 8)

    def test_runner_config_parity_clean_after_a3_alignment(self) -> None:
        import subprocess
        import tempfile

        repo_root = Path(__file__).resolve().parents[1]
        findings = audit_runner_config_parity(repo_root)
        self.assertEqual(findings, [], f"Unexpected runner config drift: {findings}")
        a5_runner = repo_root / "infer_rsi" / "bench" / "runners" / "a5_cc_ladder.sh"
        a5_src = a5_runner.read_text(encoding="utf-8")
        for token in (
            'PRESET:-}" = "s36_champion"',
            "ENABLE_NPUGRAPH_EX:=false",
            "HC_DECOMPOSED_PREFILL_MIN_ROWS:=2048",
            "PREFILL_MTP_ATTN_ONLY:=1",
            "AUTO_REBIND:=1",
            "AUTO_REBIND_D_REQS:=36",
            "AUTO_REBIND_SUSTAIN_TICKS:=4",
            "AUTO_REBIND_COOLDOWN:=4",
            "SPECULATIVE_TOKENS:=1",
            "VLLM_ASCEND_QSA_META_TRITON=1",
            "VLLM_ASCEND_GDN_PREFILL_VFIRST_FALSE:-1",
            "vfirst_f=",
            "qsa_meta=",
            '"pure_p"',
            "EFFECTIVE_ENV",
            'EC_CPU_BYTES:=0',
            'EC_BYTES_EFF="${EC_CPU_BYTES:-0}"',
            'QSA_META_TRITON:=1',
            'swing=${SWING_COUNT:-3}',
        ):
            self.assertIn(token, a5_src, f"a5_cc_ladder.sh missing guardrail token {token!r}")
        self.assertNotIn("2147483648", a5_src)
        self.assertNotIn("VLLM_ASCEND_GDN_PREFILL_VFIRST_FALSE=1", a5_src)
        res = subprocess.run(["bash", "-n", str(a5_runner)], capture_output=True, text=True, check=False)
        self.assertEqual(res.returncode, 0, f"bash -n failed: {res.stderr}")
        a3_runner = repo_root / "infer_rsi" / "bench" / "runners" / "a3_cc_ladder.sh"
        a3_src = a3_runner.read_text(encoding="utf-8")
        for token in (
            'PRESET:-}" = "s53a_champion"',
            'PRESET:-}" = "s54a_champion"',
            'PRESET:-}" = "s57_champion"',
            'PRESET:-}" = "s61_champion"',
            'PREFILL_MBT:=6400',
            'ENCODER_CUDAGRAPH_TOKEN_BUDGETS:=256,512,1024,4096,8192',
            'SWING_COUNT:=2',
            'moe_qreuse=${VLLM_ASCEND_MOE_SHARED_ROUTED_QUANT_REUSE:-0}',
            'VLLM_ASCEND_MOE_SHARED_ROUTED_QUANT_REUSE=1',
            'swing=${SWING_COUNT:-auto}',
            'min_p=${AUTO_REBIND_MIN_P:-auto}',
            'min_d=${AUTO_REBIND_MIN_D:-auto}',
            'ec_bytes=${EC_CPU_BYTES:-auto}',
            "VLLM_ASCEND_GDN_PREFILL_VFIRST_FALSE:-0",
            "pure_p)",
            "GDN_CKPT_P_JSON",
            "GDN_CKPT_B_JSON",
        ):
            self.assertIn(token, a3_src, f"a3_cc_ladder.sh missing guardrail token {token!r}")
        self.assertNotIn("VLLM_ASCEND_GDN_PREFILL_VFIRST_FALSE=1", a3_src)
        res_a3 = subprocess.run(["bash", "-n", str(a3_runner)], capture_output=True, text=True, check=False)
        self.assertEqual(res_a3.returncode, 0, f"a3 bash -n failed: {res_a3.stderr}")
        with tempfile.TemporaryDirectory() as td:
            fake_runners = Path(td) / "infer_rsi" / "bench" / "runners"
            fake_runners.mkdir(parents=True)
            (fake_runners / "a5_cc_ladder.sh").write_text("ECCPUConnector\nTASK_QUEUE_ENABLE=1\n", encoding="utf-8")
            drift = audit_runner_config_parity(Path(td))
            self.assertTrue(any("EFFECTIVE_ENV" in f["title"] for f in drift))

    def test_runner_spec_json_preserves_caller_env_and_a5_ec_default_zero(self) -> None:
        import json
        import os
        import re
        import subprocess
        import tempfile

        repo_root = Path(__file__).resolve().parents[1]
        for fname in ("a5_cc_ladder.sh", "a3_cc_ladder.sh"):
            src = (repo_root / "infer_rsi" / "bench" / "runners" / fname).read_text(encoding="utf-8")
            m = re.search(r"eval \"\$\(python3 - \"\$SPEC_JSON\" <<'PY'\n(.*?)\nPY\n\)\"", src, re.S)
            self.assertIsNotNone(m, f"Missing SPEC_JSON loader in {fname}")
            py_body = m.group(1)
            with tempfile.TemporaryDirectory() as td:
                spec_p = Path(td) / "spec.json"
                spec_p.write_text(json.dumps({"run_id": "probe", "use_opt": 1}), encoding="utf-8")
                env = dict(os.environ)
                env["AUTO_REBIND"] = "1"
                env["KV_CACHE_LAYOUT"] = "BLHNC"
                env.pop("EC_CPU_BYTES", None)
                out = subprocess.check_output(["python3", "-c", py_body, str(spec_p)], env=env, text=True)
                self.assertIn("AUTO_REBIND=1", out, f"{fname} overwrote caller AUTO_REBIND")
                if fname == "a5_cc_ladder.sh":
                    self.assertIn("KV_CACHE_LAYOUT=BLHNC", out, f"{fname} overwrote caller KV_CACHE_LAYOUT")
                    # Explicit EC_CPU_BYTES in caller env survives; omitted defaults to 0 under PRESET=s36_champion.
                    sh_check = (
                        "set -euo pipefail; "
                        f"SPEC_JSON={str(spec_p)!r}; "
                        f'eval "$(python3 - "$SPEC_JSON" <<\'PY\'\n{py_body}\nPY\n)"; '
                        ': "${EC_CPU_BYTES:=0}"; echo "EC=$EC_CPU_BYTES"'
                    )
                    res_def = subprocess.check_output(["bash", "-c", sh_check], env=env, text=True).strip()
                    self.assertEqual(res_def, "EC=0")
                    env_custom = dict(env, EC_CPU_BYTES="2147483648")
                    res_ovr = subprocess.check_output(["bash", "-c", sh_check], env=env_custom, text=True).strip()
                    self.assertEqual(res_ovr, "EC=2147483648")

    def test_compute_mfu_mbu_bounds_and_headroom(self) -> None:
        r = compute_mfu_mbu(
            "atlas_a3_910c_8die",
            num_dies=8,
            prompt_tok_s=100_000.0,
            output_tok_s=3_000.0,
            tpot_p95_ms=20.0,
        )
        self.assertGreater(r["prefill_mfu_pct"], 15.0)
        self.assertLess(r["prefill_mfu_pct"], 30.0)
        self.assertGreater(r["decode_mbu_pct"], 5.0)
        self.assertGreater(r["mfu_headroom_pct"], 15.0)
        # Tidal-accurate dynamic N_P / N_D + APC prefix-cache split
        r_tidal = compute_mfu_mbu(
            "atlas_a3_910c_8die",
            num_dies=8,
            prompt_tok_s=100_000.0,
            cached_prompt_tok_s=60_000.0,
            output_tok_s=3_000.0,
            tpot_p95_ms=20.0,
            avg_p_dies=4.2,
            avg_d_dies=3.8,
        )
        self.assertEqual(r_tidal["prefill_mfu_pct"], r["prefill_mfu_pct"])
        self.assertLess(r_tidal["physical_mfu_pct"], r_tidal["prefill_mfu_pct"])
        self.assertGreater(r_tidal["pool_prefill_mfu_pct"], r_tidal["physical_mfu_pct"])
        self.assertEqual(
            r_tidal["mfu_headroom_pct"],
            round(max(0.0, HW_ROOFLINE_SPEC["atlas_a3_910c_8die"][2] - r_tidal["pool_prefill_mfu_pct"]), 2),
        )

    def test_cross_hw_efficiency_anomaly_catches_unexplained_gap(self) -> None:
        payload = {
            "loads": {
                "all_hw": {
                    "entries": [
                        {
                            "entry_id": "a5_best",
                            "hardware_profile": "atlas_a5_950dt_8die",
                            "total_errors": 0,
                            "confidence": "medium",
                            "subdatasets": [
                                {"sub_id": "adv_multimodal", "dimensions": {"sla": 98.8}, "measured": {"effective_goodput_qps": 41.86, "num_dies": 8}},
                            ],
                        },
                        {
                            "entry_id": "a3_missing_ec",
                            "hardware_profile": "atlas_a3_910c_8die",
                            "total_errors": 0,
                            "confidence": "medium",
                            "subdatasets": [
                                {"sub_id": "adv_multimodal", "dimensions": {"sla": 40.1}, "measured": {"effective_goodput_qps": 6.69, "num_dies": 8}},
                            ],
                        },
                    ]
                }
            }
        }
        findings = audit_scorecard_payload(payload)
        codes = [f["code"] for f in findings]
        self.assertIn("HW_EFFICIENCY_ANOMALY", codes)

    def test_h800_profile_slack4_and_runner_parity_guard(self) -> None:
        import tempfile

        prof = resolve_optimal_profile("nvidia_h800_141g")
        self.assertEqual(prof["router"]["prefill_affinity_max_slack"], 4)
        with tempfile.TemporaryDirectory() as td:
            fake_runners = Path(td) / "infer_rsi" / "bench" / "runners"
            fake_runners.mkdir(parents=True)
            (fake_runners / "h800_cc_ladder.sh").write_text("EFFECTIVE_ENV\n", encoding="utf-8")
            drift = audit_runner_config_parity(Path(td))
            titles = " | ".join(f["title"] for f in drift)
            self.assertIn("VLLM_SSM_CONV_STATE_LAYOUT=DS", titles)
            self.assertIn("MM_WARMUP_PER_PREFILL", titles)

    def test_mfu_prefix_reuse_fallback_and_apc_inflation_guard(self) -> None:
        from infer_rsi.bench.cc_scorecard import LADDER_BY_ID, SubMeasurement, build_scorecard

        # 1. prefix_reuse_fallback discounts APC hits when cached_prompt_tok_s == 0,
        #    while explicit cached_prompt_tok_s takes precedence when > 0.
        raw = compute_mfu_mbu(
            "atlas_a5_950dt_8die",
            num_dies=8,
            prompt_tok_s=528_122.5,
            output_tok_s=6_992.2,
            tpot_p95_ms=10.5,
            avg_p_dies=5.0,
            avg_d_dies=3.0,
        )
        disc = compute_mfu_mbu(
            "atlas_a5_950dt_8die",
            num_dies=8,
            prompt_tok_s=528_122.5,
            output_tok_s=6_992.2,
            tpot_p95_ms=10.5,
            prefix_reuse_fallback=0.80,
            avg_p_dies=5.0,
            avg_d_dies=3.0,
        )
        self.assertGreater(raw["pool_prefill_mfu_pct"], 95.0)
        self.assertAlmostEqual(disc["pool_prefill_mfu_pct"], 19.80, places=1)
        self.assertEqual(disc["prefill_mfu_pct"], raw["prefill_mfu_pct"])
        explicit = compute_mfu_mbu(
            "atlas_a5_950dt_8die",
            num_dies=8,
            prompt_tok_s=528_122.5,
            cached_prompt_tok_s=264_061.25,
            prefix_reuse_fallback=0.80,
            output_tok_s=6_992.2,
            tpot_p95_ms=10.5,
            avg_p_dies=5.0,
            avg_d_dies=3.0,
        )
        self.assertAlmostEqual(explicit["pool_prefill_mfu_pct"], 49.51, places=1)

        # 2. build_scorecard auto-decontaminates legacy pre-populated APC-inflated MFU
        rag = LADDER_BY_ID["adv_longctx_rag"]
        card = build_scorecard(
            [rag],
            [
                SubMeasurement(
                    sub_id=rag.sub_id,
                    hardware_profile="atlas_a5_950dt_8die",
                    offered_qps=31.17,
                    effective_goodput_qps=31.17,
                    sla_pass_rate=1.0,
                    ttft_p95_ms=900.0,
                    tpot_p95_ms=10.5,
                    tok_per_mw=1_500_000.0,
                    errors=0,
                    total_requests=100,
                    num_dies=8,
                    prompt_tok_s=528_122.5,
                    cached_prompt_tok_s=0.0,
                    output_tok_s=6_992.2,
                    avg_p_dies=5.0,
                    avg_d_dies=3.0,
                    pool_prefill_mfu_pct=99.02,
                    decode_mbu_pct=6.79,
                )
            ],
            hardware_profile="atlas_a5_950dt_8die",
            service_label="a5-apc-decontam-test",
        )
        self.assertAlmostEqual(card["pool_prefill_mfu_pct"], 19.80, places=1)

        # 3. audit_scorecard_payload catches UNACCOUNTED_APC_MFU_INFLATION as must_fix
        bad_payload = {
            "loads": {
                "all_hw": {
                    "entries": [
                        {
                            "entry_id": "a5_inflated",
                            "hardware_profile": "atlas_a5_950dt_8die",
                            "total_errors": 0,
                            "confidence": "high",
                            "subdatasets": [
                                {
                                    "sub_id": "adv_longctx_rag",
                                    "dimensions": {"sla": 100.0},
                                    "measured": {
                                        "num_dies": 8,
                                        "avg_p_dies": 5.0,
                                        "prompt_tok_s": 528_122.5,
                                        "cached_prompt_tok_s": 0.0,
                                        "pool_prefill_mfu_pct": 99.02,
                                    },
                                }
                            ],
                        }
                    ]
                }
            }
        }
        findings = audit_scorecard_payload(bad_payload)
        self.assertIn("UNACCOUNTED_APC_MFU_INFLATION", [f["code"] for f in findings])
        # Clean card passes without UNACCOUNTED_APC_MFU_INFLATION
        clean_findings = audit_scorecard_payload({"loads": {"all_hw": {"entries": [card]}}})
        self.assertNotIn("UNACCOUNTED_APC_MFU_INFLATION", [f["code"] for f in clean_findings])


if __name__ == "__main__":
    unittest.main()
