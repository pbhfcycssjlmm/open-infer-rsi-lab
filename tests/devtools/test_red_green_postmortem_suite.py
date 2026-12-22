# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""CI tests for the Red-Green Postmortem Replay SDK Component (mallm selftest)."""

from __future__ import annotations

import io
import json
import unittest
from contextlib import redirect_stdout

from ascend_vllm.devtools.cli import main as devtools_cli_main
from ascend_vllm.devtools.testing import (
    CaseExecutionResult,
    PostmortemCase,
    format_red_green_markdown,
    run_red_green_selftest,
)


class TestRedGreenPostmortemSuite(unittest.TestCase):
    def test_all_builtin_red_and_green_cases_pass(self) -> None:
        rep = run_red_green_selftest()
        self.assertGreaterEqual(rep.red_total, 14)
        self.assertGreaterEqual(rep.green_total, 6)
        self.assertEqual(rep.red_passed, rep.red_total, format_red_green_markdown(rep))
        self.assertEqual(rep.green_passed, rep.green_total, format_red_green_markdown(rep))
        self.assertTrue(rep.all_passed)
        env = rep.to_envelope()
        self.assertEqual(env.status, "PASS")
        self.assertEqual(int(env.exit_code), 0)

    def test_polarity_and_domain_filtering(self) -> None:
        red_only = run_red_green_selftest(polarity="red")
        self.assertEqual(red_only.green_total, 0)
        self.assertGreaterEqual(red_only.red_total, 14)
        self.assertTrue(red_only.all_passed)

        spec_only = run_red_green_selftest(domain="spec")
        self.assertTrue(all(o.domain == "spec" for o in spec_only.outcomes))
        self.assertTrue(spec_only.all_passed)

    def test_harness_catches_silently_bypassed_red_case(self) -> None:
        # Prove the test harness itself fails loudly if a broken guardrail allows a known pitfall.
        broken = PostmortemCase(
            case_id="RED-SYNTH-BROKEN",
            polarity="RED",
            domain="advisor",
            title="Synthetic guardrail regression",
            incident_ref="synthetic",
            expected_exit_codes=(2,),
            expected_codes=("MALLM-E006",),
            run_fn=lambda: CaseExecutionResult(0, (), "incorrectly allowed"),
        )
        rep = run_red_green_selftest(cases=(broken,))
        self.assertFalse(rep.all_passed)
        self.assertEqual(rep.red_passed, 0)
        env = rep.to_envelope()
        self.assertEqual(int(env.exit_code), 2)
        self.assertEqual(env.findings[0].code, "SELFTEST_RED_REGRESSION")

    def test_cli_selftest_json_and_markdown(self) -> None:
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = devtools_cli_main(["selftest", "--json"])
        self.assertEqual(rc, 0)
        data = json.loads(buf.getvalue())
        self.assertEqual(data["status"], "PASS")
        self.assertEqual(data["data"]["failed"], 0)
        self.assertGreaterEqual(data["data"]["red_passed"], 14)
        self.assertGreaterEqual(data["data"]["green_passed"], 6)


if __name__ == "__main__":
    unittest.main()
