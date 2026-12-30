#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unit tests for infer_rsi.ops.prefill_capacity_model template and warmup_gate steady-state integration."""
from __future__ import annotations

import json
import math
from pathlib import Path
import subprocess
import sys
import unittest

from infer_rsi.ops.prefill_capacity_model import (
    K_CONC,
    PY_PROXY_REQ_S_CEIL,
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
    def test_validate_template_uncalibrated(self) -> None:
        res = validate(verbose=False)
        self.assertEqual(res["verdict"], "UNCALIBRATED")
        self.assertEqual(res["throughput_rows"], [])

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
        self.assertIn(data["verdict"], ("PASS", "UNCALIBRATED"))

    def test_steady_state_gate_convergence_and_rejection(self) -> None:
        rounds = [50_000.0, 120_000.0, 121_500.0, 121_200.0]
        res = steady_state_gate(rounds)
        self.assertTrue(res["ok"])
        self.assertEqual(res["steady_from_round"], 3)
        self.assertGreater(res["first_round_penalty_x"], 2.0)
        self.assertEqual(warmup_steady_state_gate(rounds), res)
        self.assertEqual(check_steady_state_gate(rounds, steady_tol=0.02), res)

        short = steady_state_gate([50_000.0, 120_000.0])
        self.assertFalse(short["ok"])
        unconverged = steady_state_gate([50_000.0, 80_000.0, 100_000.0, 120_000.0])
        self.assertFalse(unconverged["ok"])

        proc = subprocess.run(
            [sys.executable, "-m", "infer_rsi.ops.prefill_capacity_model", "--gate", "50000", "80000", "100000"],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 2)
        self.assertFalse(json.loads(proc.stdout)["ok"])

    def test_predict_formulas_and_frontend_affinity_knee(self) -> None:
        expected_r1 = R_MAX_TOK_S * 1.0 / (1.0 + K_CONC)
        self.assertAlmostEqual(rate_per_die(1.0), expected_r1, places=6)
        self.assertAlmostEqual(predict_throughput(8, 1.0), 8 * expected_r1, places=6)
        self.assertAlmostEqual(predict_ttft(1.0, 8000), 8000 / expected_r1, places=6)
        self.assertEqual(rate_per_die(0.0), 0.0)
        self.assertTrue(math.isinf(predict_ttft(0.0, 8000)))

        py_zipf = predict(
            dies=16, c_per_die=6.0, prompt_len=8000, apc_hit=0.80,
            frontend="py-proxy", hotspot_set_gib=1.0, die_kv_gib=24.0,
        )
        self.assertEqual(py_zipf["affinity_verdict"], "SCATTER_WINS")
        self.assertAlmostEqual(py_zipf["req_per_s"], PY_PROXY_REQ_S_CEIL, places=1)
        self.assertTrue(any("SINGLE_PROCESS_PY_PROXY_CEILING" in w for w in py_zipf["warnings"]))

        sr_scatter = predict(
            dies=16, c_per_die=6.0, prompt_len=8000, apc_hit=0.80,
            frontend="smart-router", hotspot_set_gib=1.0, die_kv_gib=24.0,
        )
        self.assertLess(sr_scatter["aggregate_tok_s"], py_zipf["aggregate_tok_s"])

        sr_affinity = predict(
            dies=16, c_per_die=6.0, prompt_len=8000, apc_hit=0.80,
            frontend="smart-router", hotspot_set_gib=40.0, die_kv_gib=24.0,
        )
        self.assertEqual(sr_affinity["affinity_verdict"], "AFFINITY_WINS")
        self.assertGreater(sr_affinity["aggregate_tok_s"], py_zipf["aggregate_tok_s"])

    def test_script_registry_entry(self) -> None:
        reg = json.loads((REPO_ROOT / "infer_rsi" / "ops" / "SCRIPT_REGISTRY.json").read_text(encoding="utf-8"))
        entry = reg["scripts"]["prefill_capacity_model"]
        self.assertEqual(entry["path"], "infer_rsi/ops/prefill_capacity_model.py")
        self.assertEqual(entry["status"], "active")


if __name__ == "__main__":
    unittest.main()
