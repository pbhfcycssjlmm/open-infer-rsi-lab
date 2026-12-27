# SPDX-License-Identifier: Apache-2.0
"""Unit tests for unified optimal profiles, runner parity guard, MFU/MBU, and cross-hw anomaly alarm."""
from __future__ import annotations

import unittest
from pathlib import Path

from infer_rsi.bench.cc_scorecard import compute_mfu_mbu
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
            else:
                self.assertEqual(prof["engine"]["ec_cpu_bytes"], 2147483648)
            if hw == "atlas_a3_910c":
                self.assertTrue(prof["engine"]["engram_cpu_offload"])
                self.assertEqual(prof["engine"]["prefill_max_num_batched_tokens"], 8192)
            else:
                self.assertFalse(prof["engine"]["engram_cpu_offload"])
            self.assertEqual(prof["env"]["TASK_QUEUE_ENABLE"], "1")
            self.assertEqual(prof["env"]["VLLM_ASCEND_HC_DECOMPOSED_PERSISTENT"], "1")
            self.assertEqual(prof["env"]["VLLM_ASCEND_PREFILL_MTP_ATTN_ONLY"], "1")
            if hw == "atlas_a5_950dt":
                self.assertEqual(prof["router"]["auto_rebind_sustain_ticks"], 4)
                self.assertEqual(prof["router"]["auto_rebind_d_overload_reqs"], 24)
            else:
                self.assertEqual(prof["router"]["auto_rebind_sustain_ticks"], 8)

    def test_runner_config_parity_clean_after_a3_alignment(self) -> None:
        repo_root = Path(__file__).resolve().parents[1]
        findings = audit_runner_config_parity(repo_root)
        self.assertEqual(findings, [], f"Unexpected runner config drift: {findings}")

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


if __name__ == "__main__":
    unittest.main()
