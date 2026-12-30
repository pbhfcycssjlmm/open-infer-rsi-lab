# SPDX-License-Identifier: Apache-2.0
"""Unit tests for cloud-service prefix harness audit, SuperKernel guard, and RSI oracles."""

from __future__ import annotations

import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest

from infer_rsi.advisor import (
    audit_agent_harness_history,
    audit_decode_roofline,
    check_pd_tool_parser_parity,
    check_superkernel_multistream_guard,
    evaluate_speculation_oracle,
)
from infer_rsi.cli import main as cli_main


class TestCloudDifferentiationAndOracles(unittest.TestCase):
    def test_append_only_agent_history_has_zero_breaks(self) -> None:
        sys_msg = {"role": "system", "content": "You are a coding assistant." * 200}
        u1 = {"role": "user", "content": "Analyze kernel profile." * 200}
        a1 = {"role": "assistant", "content": "Found lm_head hotspot." * 200}
        u2 = {"role": "user", "content": "Now run Stage-2 microbench."}
        report = audit_agent_harness_history([[sys_msg, u1], [sys_msg, u1, a1, u2]])
        self.assertEqual(report["break_count"], 0)
        self.assertEqual(report["total_wasted_tokens_hybrid_ssm"], 0)
        self.assertIsNone(report["finding"])

    def test_dropping_earlier_repair_note_triggers_e015(self) -> None:
        sys_msg = {"role": "system", "content": "System instructions. " * 1500}
        note = {"role": "user", "content": "Temporary repair note: fix lint."}
        tool = {"role": "tool", "content": "Build output " * 1500}
        next_u = {"role": "user", "content": "Continue."}
        # Turn 2 deletes `note` -> breaks prefix right after sys_msg!
        report = audit_agent_harness_history([[sys_msg, note, tool], [sys_msg, tool, next_u]], block_size=640)
        self.assertEqual(report["break_count"], 1)
        self.assertGreater(report["total_wasted_tokens_hybrid_ssm"], 1000)
        self.assertIsNotNone(report["finding"])
        self.assertEqual(report["finding"].code, "INFER-RSI-E015")

    def test_superkernel_multistream_guard_e014(self) -> None:
        bad = check_superkernel_multistream_guard(
            {"ascend_compilation_config": {"enable_static_kernel": True}, "multistream_overlap_shared_expert": True},
            tp_size=1,
        )
        self.assertIsNotNone(bad)
        assert bad is not None
        self.assertEqual(bad.code, "INFER-RSI-E014")
        self.assertIsNone(
            check_superkernel_multistream_guard(
                {"ascend_compilation_config": {"enable_static_kernel": True}, "multistream_overlap_shared_expert": False},
                tp_size=1,
            )
        )
        # Next-gen non-npugraph_ex (Arm1) unlocks O32 without SuperKernel fragmentation (-0.68ms)
        self.assertIsNone(
            check_superkernel_multistream_guard(
                {
                    "ascend_compilation_config": {"enable_npugraph_ex": False, "enable_static_kernel": False},
                    "multistream_overlap_shared_expert": True,
                },
                tp_size=1,
            )
        )

    def test_pd_tool_parser_parity_e016(self) -> None:
        # Both disabled -> OK
        self.assertIsNone(check_pd_tool_parser_parity(["--port", "8000"], ["--port", "8001"]))
        # Symmetric P+D -> OK
        self.assertIsNone(
            check_pd_tool_parser_parity(
                "--enable-auto-tool-choice --tool-call-parser qwen3_coder",
                ["--enable-auto-tool-choice", "--tool-call-parser=qwen3_coder"],
            )
        )
        # Prefill-only -> INFER-RSI-E016 ERROR
        p_only = check_pd_tool_parser_parity(
            "--enable-auto-tool-choice --tool-call-parser qwen3_coder",
            "--port 8001",
        )
        self.assertIsNotNone(p_only)
        assert p_only is not None
        self.assertEqual(p_only.code, "INFER-RSI-E016")
        # Parser mismatch -> INFER-RSI-E016 ERROR
        mismatch = check_pd_tool_parser_parity(
            prefill_enable_auto_tool_choice=True,
            decode_enable_auto_tool_choice=True,
            prefill_tool_call_parser="qwen3_coder",
            decode_tool_call_parser="hermes",
        )
        self.assertIsNotNone(mismatch)
        assert mismatch is not None
        self.assertEqual(mismatch.code, "INFER-RSI-E016")

    def test_decode_roofline_filters_superkernel_and_launch_floor(self) -> None:
        ops = [
            {"name": "aclnnMatmul_MatMulCommon_MatMulV2", "ms": 260.95, "n": 13419, "avg_us": 19.45},
            {"name": "_hc_combine_final_kernel", "ms": 21.75, "n": 5658, "avg_us": 3.84},
            {"name": "sk_2189_full_model_start_static_kernel_TextGatedResidual", "ms": 13.03, "n": 69, "avg_us": 188.83},
        ]
        res = audit_decode_roofline(ops, total_kern_ms=1270.09)
        by_name = {r["name"]: r["status"] for r in res["all_ranked"]}
        self.assertEqual(by_name["aclnnMatmul_MatMulCommon_MatMulV2"], "ELIGIBLE")
        self.assertEqual(by_name["_hc_combine_final_kernel"], "LAUNCH_FLOOR_BOUND")
        self.assertEqual(by_name["sk_2189_full_model_start_static_kernel_TextGatedResidual"], "NO_TOUCH_SUPERKERNEL")

    def test_speculation_oracle_captures_o34_c1_vs_c64_crossover(self) -> None:
        # c=1: 20.9 ms step, O34 saves 0.262 ms; at 99.2% coverage -> PROMOTE
        c1 = evaluate_speculation_oracle(step_ms=20.9, accept_rate=0.85, draft_saving_ms=0.262, draft_coverage=0.992)
        self.assertEqual(c1["verdict"], "PROMOTE")
        self.assertLess(c1["breakeven_coverage"], 0.98)
        # c=64: 70.8 ms step, O34 saves 0.285 ms; uncalibrated 94% ZH coverage -> REJECT
        c64_zh = evaluate_speculation_oracle(step_ms=70.8, accept_rate=0.85, draft_saving_ms=0.285, draft_coverage=0.94)
        self.assertEqual(c64_zh["verdict"], "REJECT")
        self.assertGreater(c64_zh["breakeven_coverage"], 0.99)

    def test_cli_roofline_spec_oracle_and_prefix_audit(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            ops_p = Path(td) / "ops.json"
            ops_p.write_text(json.dumps([{"name": "aclnnMatmul_V2", "ms": 200.0, "n": 2000, "avg_us": 100.0}]), encoding="utf-8")
            turns_p = Path(td) / "turns.json"
            sys_m = {"role": "system", "content": "sys " * 400}
            u1 = {"role": "user", "content": "hello " * 400}
            turns_p.write_text(json.dumps([[sys_m, u1], [{"role": "system", "content": "MUTATED " * 400}, u1]]), encoding="utf-8")

            b1, b2, b3 = io.StringIO(), io.StringIO(), io.StringIO()
            with contextlib.redirect_stdout(b1):
                rc1 = cli_main(["advise", "roofline-audit", "--ops-json", str(ops_p), "--total-kern-ms", "1000"])
            with contextlib.redirect_stdout(b2):
                rc2 = cli_main(["spec", "oracle", "--step-ms", "20.9", "--accept-rate", "0.85", "--draft-saving-ms", "0.262", "--draft-coverage", "1.0"])
            with contextlib.redirect_stdout(b3):
                rc3 = cli_main(["advise", "prefix-audit", "--turns-json", str(turns_p)])
            self.assertEqual(rc1, 0)
            self.assertEqual(json.loads(b1.getvalue())["eligible_count"], 1)
            self.assertEqual(rc2, 0)
            self.assertEqual(json.loads(b2.getvalue())["verdict"], "PROMOTE")
            self.assertEqual(rc3, 2)
            self.assertGreater(json.loads(b3.getvalue())["break_count"], 0)


if __name__ == "__main__":
    unittest.main()
