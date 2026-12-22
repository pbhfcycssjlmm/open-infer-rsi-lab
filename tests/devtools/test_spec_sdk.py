# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Zero-NPU unit tests for ``ascend_vllm.devtools`` SDK (Core + Spec Workshop + CLI)."""

from __future__ import annotations

import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

from ascend_vllm.devtools import (
    DraftBillRow,
    DraftVariantSpec,
    ExitCode,
    ModelProfile,
    Severity,
    SpecConfig,
    SpecLab,
    get_profile,
    list_profiles,
    register_profile,
)
from ascend_vllm.devtools.cli import main as cli_main
from ascend_vllm.devtools.spec import (
    compute_safe_partial_rotary_factor,
    expected_acceptance_length,
    solve_uniform_p_for_al,
)


class TestDevtoolsSpecSDK(unittest.TestCase):
    def test_builtin_and_custom_profiles(self) -> None:
        names = [p.name for p in list_profiles()]
        self.assertIn("qwen4-35b-a3b", names)
        q4 = get_profile("QWEN4-35B-A3B")
        self.assertEqual(q4.default_block_size, 1152)
        custom = register_profile(
            ModelProfile(
                name="demo-next-70b",
                family="demo",
                default_block_size=128,
                kernel_page_size=128,
                target_shared_page_bytes=1_048_576,
                target_shared_slots=8,
                target_ple_bytes_per_block=0,
                default_sota_method="mtp",
                default_sota_k=1,
                default_sota_al=1.80,
                default_sota_step_ms_by_c={1: 20.0},
            )
        )
        self.assertEqual(get_profile("demo-next-70b"), custom)

    def test_breakeven_math_and_strict_guard(self) -> None:
        lab = SpecLab("qwen4-35b-a3b")
        rep = lab.breakeven(
            {1: 21.54, 4: 28.33, 8: 32.54, 12: 37.24},
            cand_k=3,
            pos_rates=[0.82, 0.72, 0.60],
        )
        self.assertAlmostEqual(rep.points[0].breakeven_al, 2.0492, places=3)
        self.assertAlmostEqual(expected_acceptance_length([0.82, 0.72, 0.60]), 2.76464, places=4)
        self.assertTrue(rep.strict_guard_passed)
        self.assertGreater(rep.points[-1].projected_speedup_pct or 0.0, 15.0)
        p_star = solve_uniform_p_for_al(2.34, 3)
        self.assertIsNotNone(p_star)
        self.assertAlmostEqual(expected_acceptance_length([p_star] * 3), 2.34, places=4)

    def test_draft_config_synthesizer_and_rope_guard(self) -> None:
        self.assertAlmostEqual(compute_safe_partial_rotary_factor(128, (11, 11, 10)), 0.5)
        self.assertAlmostEqual(compute_safe_partial_rotary_factor(256, (11, 11, 10)), 0.25)
        base = {"num_hidden_layers": 5, "rope_scaling": {"mrope_section": [11, 11, 10]}, "dflash_config": {}}
        lab = SpecLab("qwen4-35b-a3b")
        cfg = lab.synthesize_draft_config(
            base,
            DraftVariantSpec(name="3L_allswa_hd128", num_layers=3, full_attention_layer_ids=(), head_dim=128),
        )
        self.assertEqual(cfg["num_hidden_layers"], 3)
        self.assertEqual(cfg["partial_rotary_factor"], 0.5)
        self.assertEqual(cfg["dflash_config"]["full_attention_layer_ids"], [])
        self.assertEqual(cfg["layer_types"], ["sliding_attention"] * 3)
        with self.assertRaises(ValueError):
            lab.synthesize_draft_config(
                base,
                DraftVariantSpec(name="bad_rope", num_layers=3, head_dim=128, partial_rotary_factor=0.25),
            )

    def test_kv_budget_and_hardware_bill(self) -> None:
        lab = SpecLab("qwen4-35b-a3b")
        padded = lab.kv_budget(label="5L_padded", num_draft_layers=5, full_attention_layers=1, kv_dtype="bfloat16", real_page_kv=False)
        c8_3l = lab.kv_budget(label="3L_allswa_c8", num_draft_layers=3, full_attention_layers=0, kv_dtype="int8", real_page_kv=True)
        self.assertGreater(c8_3l.est_kv_tokens, padded.est_kv_tokens * 1.9)
        self.assertEqual(c8_3l.kv_groups, 7)

        bill = lab.analyze_bill(
            [
                DraftBillRow(name="mtp1_base", k=1, step_ms_by_c={1: 18.50, 12: 27.98}, kv_tokens=931405),
                DraftBillRow(name="5L_4swa1full", k=3, step_ms_by_c={1: 22.28, 12: 38.19}, kv_tokens=229376),
                DraftBillRow(name="3L_allswa", k=3, step_ms_by_c={1: 21.54, 12: 37.24}, kv_tokens=478466),
            ],
            target_al=2.65,
        )
        self.assertEqual(bill["ranked_candidates"][0]["name"], "3L_allswa")

    def test_backend_doctor_guardrails(self) -> None:
        lab = SpecLab("qwen4-35b-a3b")
        bad = lab.doctor(
            SpecConfig(method="dmtp", k=3, backend="fa3", pd_mode=True, kv_connector="MooncakeConnectorV2", driver_version="26.1.3"),
            env={"VLLM_PLUGINS": "ascend", "VLLM_ASCEND_DMTP_C8_HEADFOLD": "1", "VLLM_ASCEND_DMTP_DFLASH_FA3": "1"},
        )
        codes = {f.code for f in bad.findings if f.severity is Severity.ERROR}
        self.assertEqual(bad.exit_code, ExitCode.FAIL)
        self.assertTrue({"SPEC_FA3_MOONCAKE_0X2A", "SPEC_DRIVER_507035", "SPEC_ENV_PLUGINS_TRAP", "SPEC_C8_FA3_MUTUAL_EXCLUSION"} <= codes)

        good = lab.doctor(
            SpecConfig(method="dmtp", k=3, backend="c8_headfold", pd_mode=True, real_page_kv=True, full_attention_layers=0, driver_version="25.5.1"),
            env={"VLLM_ASCEND_DMTP_C8_HEADFOLD": "1", "VLLM_ASCEND_DMTP_DFLASH_FA3": "0"},
        )
        self.assertEqual(good.exit_code, ExitCode.OK)

    def test_eval_suite_parity_and_cli_roundtrip(self) -> None:
        rep = SpecLab.check_parity(["abc1", "def2", "ghi3", "jkl4"], ["abc1", "def2", "ghi3", "jklX"])
        self.assertEqual(rep.exit_code, ExitCode.OK)
        self.assertEqual(rep.data["exact"], 3)
        self.assertEqual(rep.data["prefix_match"], 4)

        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = cli_main(["spec", "doctor", "--backend", "c8_headfold", "--pd-mode", "--real-page-kv", "--json"])
        self.assertEqual(rc, int(ExitCode.OK))
        payload = json.loads(buf.getvalue())
        self.assertEqual(payload["domain"], "spec")
        self.assertEqual(payload["status"], "PASS")

        with tempfile.TemporaryDirectory() as td:
            in_p = Path(td) / "base.json"
            out_p = Path(td) / "variant.json"
            in_p.write_text(json.dumps({"num_hidden_layers": 5, "dflash_config": {}}), encoding="utf-8")
            rc2 = cli_main(["spec", "draft-config", "--base-config", str(in_p), "--name", "3L", "--layers", "3", "--out", str(out_p)])
            self.assertEqual(rc2, 0)
            self.assertEqual(json.loads(out_p.read_text(encoding="utf-8"))["num_hidden_layers"], 3)


if __name__ == "__main__":
    unittest.main()
