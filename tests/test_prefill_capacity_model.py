#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unit tests for infer_rsi.ops.prefill_capacity_model and warmup_gate steady-state integration."""
from __future__ import annotations

import json
import math
from pathlib import Path
import subprocess
import sys
import unittest

from infer_rsi.ops.prefill_capacity_model import (
    K_CONC,
    R_MAX_TOK_S,
    predict,
    predict_throughput,
    predict_ttft,
    rate_per_die,
    steady_state_gate,
    validate,
)
from infer_rsi.ops.warmup_gate import (
    check_steady_state_gate,
    steady_state_gate as warmup_steady_state_gate,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


class TestPrefillCapacityModel(unittest.TestCase):
    def test_validate_passes_under_3pct_mape(self) -> None:
        res = validate(verbose=False)
        self.assertEqual(res["verdict"], "PASS")
        self.assertLess(res["throughput_mape_pct"], 3.0)
        self.assertLess(res["frontend_mape_pct"], 3.0)
        self.assertLess(res["ttft_mape_pct"], 3.0)
        self.assertEqual(len(res["throughput_rows"]), 10)
        self.assertEqual(len(res["frontend_rows"]), 5)
        self.assertEqual(len(res["ttft_rows"]), 3)

    def test_validate_cli(self) -> None:
        proc = subprocess.run(
            [sys.executable, "-m", "infer_rsi.ops.prefill_capacity_model", "--validate"],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, msg=proc.stderr)
        data = json.loads(proc.stdout)
        self.assertEqual(data["verdict"], "PASS")
        self.assertLess(data["throughput_mape_pct"], 3.0)
        self.assertLess(data["frontend_mape_pct"], 3.0)
        self.assertLess(data["ttft_mape_pct"], 3.0)

    def test_steady_state_gate_real_10_round_curve(self) -> None:
        rounds = [
            94165.0,
            245849.0,
            248368.0,
            249649.0,
            250132.0,
            251447.0,
            249820.0,
            250410.0,
            250190.0,
            250310.0,
        ]
        res = steady_state_gate(rounds)
        self.assertTrue(res["ok"])
        self.assertEqual(res["steady_from_round"], 3)
        self.assertGreater(res["first_round_penalty_x"], 2.5)
        self.assertEqual(len(res["rounds_used"]), 10)

        # Verify warmup_gate opt-in re-exports match identically.
        self.assertEqual(warmup_steady_state_gate(rounds), res)
        self.assertEqual(check_steady_state_gate(rounds, steady_tol=0.02), res)

    def test_steady_state_gate_unconverged_and_short(self) -> None:
        short = steady_state_gate([94165.0, 245849.0])
        self.assertFalse(short["ok"])
        self.assertIn(">=3", short["reason"])

        unconverged = steady_state_gate([94165.0, 180000.0, 220000.0, 250000.0])
        self.assertFalse(unconverged["ok"])
        self.assertIn("2%", unconverged["reason"])

        # CLI returns exit code 2 when unconverged.
        proc = subprocess.run(
            [
                sys.executable,
                "-m",
                "infer_rsi.ops.prefill_capacity_model",
                "--gate",
                "94165",
                "180000",
                "220000",
                "250000",
            ],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 2)
        self.assertFalse(json.loads(proc.stdout)["ok"])

    def test_single_point_and_wave_vs_burst_tradeoff(self) -> None:
        wave = predict(dies=16, c_per_die=1.0, prompt_len=7834, apc_hit=0.0)
        burst = predict(dies=16, c_per_die=6.0, prompt_len=7834, apc_hit=0.0)

        # Wave admission (c=1) cuts TTFT ~5x (passes 1.5s SLA) at modest throughput cost (~17%).
        self.assertEqual(wave["sla_1_5s"], "PASS")
        self.assertEqual(burst["sla_1_5s"], "FAIL")
        self.assertLess(wave["ttft_pred_s"], 0.7)
        self.assertGreater(burst["ttft_pred_s"], 2.8)
        self.assertGreater(wave["aggregate_tok_s"] / burst["aggregate_tok_s"], 0.80)

        # Direct helper functions match R(c) = R_max * c / (c + k).
        expected_r1 = R_MAX_TOK_S * 1.0 / (1.0 + K_CONC)
        self.assertAlmostEqual(rate_per_die(1.0), expected_r1, places=6)
        self.assertAlmostEqual(predict_throughput(16, 1.0), 16 * expected_r1, places=6)
        self.assertAlmostEqual(predict_ttft(1.0, 7834), 7834 / expected_r1, places=6)

        # APC hit scales throughput up and TTFT down by 1/(1-h) and (1-h).
        warm = predict(dies=16, c_per_die=6.0, prompt_len=7834, apc_hit=0.8)
        self.assertAlmostEqual(warm["aggregate_tok_s"] / burst["aggregate_tok_s"], 5.0, places=2)
        self.assertLess(warm["ttft_pred_s"], burst["ttft_pred_s"] * 0.21)

        # Non-positive concurrency edge case.
        self.assertEqual(rate_per_die(0.0), 0.0)
        self.assertTrue(math.isinf(predict_ttft(0.0, 7834)))

    def test_frontend_proxy_ceiling_and_affinity_knee(self) -> None:
        py_zipf = predict(
            dies=16, c_per_die=6.0, prompt_len=8000, apc_hit=0.80,
            frontend="py-proxy", hotspot_set_gib=0.96,
        )
        self.assertEqual(py_zipf["affinity_verdict"], "SCATTER_WINS")
        self.assertAlmostEqual(py_zipf["req_per_s"], 89.0, places=1)
        self.assertTrue(any("SINGLE_PROCESS_PY_PROXY_CEILING" in w for w in py_zipf["warnings"]))

        sr_scatter = predict(
            dies=16, c_per_die=6.0, prompt_len=8000, apc_hit=0.80,
            frontend="smart-router", hotspot_set_gib=0.96,
        )
        self.assertEqual(sr_scatter["affinity_verdict"], "SCATTER_WINS")
        self.assertLess(sr_scatter["aggregate_tok_s"], py_zipf["aggregate_tok_s"])
        self.assertTrue(any("PREFIX_AFFINITY_HURTS" in w for w in sr_scatter["warnings"]))

        sr_affinity = predict(
            dies=16, c_per_die=6.0, prompt_len=8000, apc_hit=0.80,
            frontend="smart-router", hotspot_set_gib=40.0,
        )
        self.assertEqual(sr_affinity["affinity_verdict"], "AFFINITY_WINS")
        self.assertGreater(sr_affinity["aggregate_tok_s"], py_zipf["aggregate_tok_s"])
        self.assertTrue(any("PREFIX_AFFINITY_EXPECTED_TO_HELP" in w for w in sr_affinity["warnings"]))

        # CLI check with v2 frontend flags.
        proc = subprocess.run(
            [
                sys.executable, "-m", "infer_rsi.ops.prefill_capacity_model",
                "--dies", "16", "--c-per-die", "6", "--prompt-len", "8000",
                "--apc-hit", "0.8", "--frontend", "py-proxy", "--hotspot-set-gib", "0.96",
            ],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, msg=proc.stderr)
        cli_out = json.loads(proc.stdout)
        self.assertEqual(cli_out["affinity_verdict"], "SCATTER_WINS")
        self.assertAlmostEqual(cli_out["req_per_s"], 89.0, places=1)

    def test_script_registry_entry(self) -> None:
        reg = json.loads((REPO_ROOT / "infer_rsi" / "ops" / "SCRIPT_REGISTRY.json").read_text(encoding="utf-8"))
        entry = reg["scripts"]["prefill_capacity_model"]
        self.assertEqual(entry["path"], "infer_rsi/ops/prefill_capacity_model.py")
        self.assertEqual(entry["status"], "active")
        self.assertIn("validate", entry["args_schema"])
        self.assertIn("gate", entry["args_schema"])


if __name__ == "__main__":
    unittest.main()
