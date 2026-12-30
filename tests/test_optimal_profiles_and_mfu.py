# SPDX-License-Identifier: Apache-2.0
"""Unit tests for optimal profile templates, runner parity guard, MFU/MBU, and cross-hw anomaly alarm."""
from __future__ import annotations

import subprocess
import tempfile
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
    def test_resolve_all_hw_profiles_share_common_defaults(self) -> None:
        for hw in HW_DELTA_OVERRIDES:
            prof = resolve_optimal_profile(hw)
            self.assertTrue(prof["engine"]["enable_chunked_prefill"])
            self.assertTrue(prof["engine"]["enable_prefix_caching"])
            self.assertEqual(prof["env"]["TASK_QUEUE_ENABLE"], "1")
            self.assertIn("decode_tpot_slo_ms", prof["router"])

    def test_runner_config_parity_and_bash_syntax(self) -> None:
        repo_root = Path(__file__).resolve().parents[1]
        findings = audit_runner_config_parity(repo_root)
        self.assertEqual(findings, [], f"Unexpected runner config drift: {findings}")
        for fname in ("a3_cc_ladder.sh", "a5_cc_ladder.sh", "h800_cc_ladder.sh"):
            runner = repo_root / "infer_rsi" / "bench" / "runners" / fname
            if runner.is_file():
                res = subprocess.run(["bash", "-n", str(runner)], capture_output=True, text=True, check=False)
                self.assertEqual(res.returncode, 0, f"{fname} bash -n failed: {res.stderr}")
        with tempfile.TemporaryDirectory() as td:
            fake_runners = Path(td) / "infer_rsi" / "bench" / "runners"
            fake_runners.mkdir(parents=True)
            (fake_runners / "a5_cc_ladder.sh").write_text("TASK_QUEUE_ENABLE=1\n", encoding="utf-8")
            drift = audit_runner_config_parity(Path(td))
            self.assertTrue(any("EFFECTIVE_ENV" in f["title"] for f in drift))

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
        self.assertLess(r_tidal["physical_mfu_pct"], r_tidal["prefill_mfu_pct"])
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
                            "entry_id": "hw_a",
                            "hardware_profile": "atlas_a5_950dt_8die",
                            "total_errors": 0,
                            "confidence": "medium",
                            "subdatasets": [
                                {"sub_id": "adv_multimodal", "dimensions": {"sla": 95.0}, "measured": {"effective_goodput_qps": 40.0, "num_dies": 8}},
                            ],
                        },
                        {
                            "entry_id": "hw_b",
                            "hardware_profile": "atlas_a3_910c_8die",
                            "total_errors": 0,
                            "confidence": "medium",
                            "subdatasets": [
                                {"sub_id": "adv_multimodal", "dimensions": {"sla": 40.0}, "measured": {"effective_goodput_qps": 6.0, "num_dies": 8}},
                            ],
                        },
                    ]
                }
            }
        }
        findings = audit_scorecard_payload(payload)
        self.assertIn("HW_EFFICIENCY_ANOMALY", [f["code"] for f in findings])


if __name__ == "__main__":
    unittest.main()
