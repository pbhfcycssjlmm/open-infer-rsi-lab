# SPDX-License-Identifier: Apache-2.0
"""Unit tests for Empirical Roofline micro-benchmark and cc_scorecard headroom calibration."""
from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import types
import unittest
from pathlib import Path

from infer_rsi.bench.cc_scorecard import (
    EMPIRICAL_ROOFLINE_SPEC,
    HW_ROOFLINE_SPEC,
    compute_mfu_mbu,
    get_empirical_roofline,
    load_empirical_roofline_spec,
    resolve_hw_roofline,
)
from infer_rsi.bench.empirical_roofline import (
    EMPIRICAL_ROOFLINE_SCHEMA_VERSION,
    detect_backend,
    main as roofline_main,
    run_empirical_roofline,
)

REQUIRED_KEYS = (
    "schema_version",
    "hardware_profile",
    "backend",
    "device_name",
    "gemm_peak_tflops",
    "moe_grouped_gemm_tflops",
    "hbm_stream_tb_s",
    "theoretical_tflops",
    "theoretical_hbm_tb_s",
    "achievable_compute_ratio_pct",
    "achievable_bw_ratio_pct",
    "ridge_point_flops_per_byte",
    "cases",
)


class EmpiricalRooflineTest(unittest.TestCase):
    def test_dry_run_schema_and_ratios(self) -> None:
        report = run_empirical_roofline(
            hardware_profile="atlas_a3_910c_8die",
            backend="cpu",
            warmup_iters=1,
            measure_iters=5,
            dry_run=True,
        )
        for key in REQUIRED_KEYS:
            self.assertIn(key, report, f"Missing required key: {key}")
        self.assertEqual(report["schema_version"], EMPIRICAL_ROOFLINE_SCHEMA_VERSION)
        self.assertEqual(report["backend"], "cpu")
        self.assertTrue(report["dry_run"])
        self.assertEqual(report["theoretical_tflops"], 376.0)
        self.assertEqual(report["theoretical_hbm_tb_s"], 1.6)
        self.assertGreater(report["gemm_peak_tflops"], 0.0)
        self.assertGreater(report["moe_grouped_gemm_tflops"], 0.0)
        self.assertGreater(report["hbm_stream_tb_s"], 0.0)
        self.assertGreater(report["achievable_compute_ratio_pct"], 50.0)
        self.assertLessEqual(report["achievable_compute_ratio_pct"], 100.0)
        self.assertGreater(report["achievable_bw_ratio_pct"], 50.0)
        self.assertLessEqual(report["achievable_bw_ratio_pct"], 100.0)
        expected_ridge = round(report["gemm_peak_tflops"] / report["hbm_stream_tb_s"], 2)
        self.assertEqual(report["ridge_point_flops_per_byte"], expected_ridge)
        categories = {c["category"] for c in report["cases"]}
        self.assertEqual(categories, {"dense_gemm", "moe_grouped_gemm", "hbm_stream"})
        stream_ops = {c["op"] for c in report["cases"] if c["category"] == "hbm_stream"}
        self.assertEqual(stream_ops, {"copy", "triad"})

    def test_cli_cpu_dry_run_writes_out_json(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            out_path = Path(td) / "roofline_a5.json"
            rc = roofline_main(
                [
                    "--hardware-profile",
                    "atlas_a5_950dt_8die",
                    "--backend",
                    "cpu",
                    "--dry-run",
                    "--warmup-iters",
                    "1",
                    "--measure-iters",
                    "4",
                    "--out",
                    str(out_path),
                ]
            )
            self.assertEqual(rc, 0)
            self.assertTrue(out_path.exists())
            data = json.loads(out_path.read_text(encoding="utf-8"))
            self.assertEqual(data["hardware_profile"], "atlas_a5_950dt_8die")
            self.assertEqual(data["theoretical_tflops"], 640.0)
            # Verify cc_scorecard can load the generated JSON file directly
            loaded = load_empirical_roofline_spec(out_path)
            self.assertIn("atlas_a5_950dt_8die", loaded)
            self.assertAlmostEqual(loaded["atlas_a5_950dt_8die"]["gemm_peak_tflops"], data["gemm_peak_tflops"])

    def test_detect_backend_auto_and_explicit_errors(self) -> None:
        fake_npu_torch = types.SimpleNamespace(
            npu=types.SimpleNamespace(is_available=lambda: True, get_device_name=lambda i: "MockNPU"),
            cuda=types.SimpleNamespace(is_available=lambda: False),
        )
        self.assertEqual(detect_backend("auto", torch_mod=fake_npu_torch), ("npu", "MockNPU"))
        self.assertEqual(detect_backend("npu", torch_mod=fake_npu_torch), ("npu", "MockNPU"))
        with self.assertRaises(RuntimeError):
            detect_backend("cuda", torch_mod=fake_npu_torch)

        fake_cuda_torch = types.SimpleNamespace(
            npu=types.SimpleNamespace(is_available=lambda: False),
            cuda=types.SimpleNamespace(is_available=lambda: True, get_device_name=lambda i: "MockCUDA"),
        )
        self.assertEqual(detect_backend("auto", torch_mod=fake_cuda_torch), ("cuda", "MockCUDA"))
        self.assertEqual(detect_backend("cuda", torch_mod=fake_cuda_torch), ("cuda", "MockCUDA"))
        with self.assertRaises(RuntimeError):
            detect_backend("npu", torch_mod=fake_cuda_torch)

    def test_headroom_uses_pool_prefill_mfu_when_avg_p_dies_present(self) -> None:
        target_mfu = HW_ROOFLINE_SPEC["atlas_a3_910c_8die"][2]
        r_no_pool = compute_mfu_mbu(
            "atlas_a3_910c_8die",
            num_dies=8,
            prompt_tok_s=100_000.0,
            cached_prompt_tok_s=60_000.0,
            output_tok_s=3_000.0,
            tpot_p95_ms=20.0,
        )
        self.assertEqual(
            r_no_pool["mfu_headroom_pct"],
            round(max(0.0, target_mfu - r_no_pool["physical_mfu_pct"]), 2),
        )

        r_with_pool = compute_mfu_mbu(
            "atlas_a3_910c_8die",
            num_dies=8,
            prompt_tok_s=100_000.0,
            cached_prompt_tok_s=60_000.0,
            output_tok_s=3_000.0,
            tpot_p95_ms=20.0,
            avg_p_dies=4.0,
            avg_d_dies=4.0,
        )
        self.assertEqual(
            r_with_pool["mfu_headroom_pct"],
            round(max(0.0, target_mfu - r_with_pool["pool_prefill_mfu_pct"]), 2),
        )
        self.assertLess(r_with_pool["mfu_headroom_pct"], r_no_pool["mfu_headroom_pct"])

    def test_compute_mfu_mbu_with_empirical_roofline_override(self) -> None:
        base = compute_mfu_mbu(
            "atlas_a3_910c_8die",
            num_dies=8,
            prompt_tok_s=80_000.0,
            output_tok_s=2_000.0,
            tpot_p95_ms=20.0,
            avg_p_dies=4.0,
            avg_d_dies=4.0,
        )
        cal = {
            "hardware_profile": "atlas_a3_910c_8die",
            "gemm_peak_tflops": 280.0,
            "hbm_stream_tb_s": 1.25,
        }
        expected_target = HW_ROOFLINE_SPEC["atlas_a3_910c_8die"][2]
        self.assertEqual(resolve_hw_roofline("atlas_a3_910c_8die"), HW_ROOFLINE_SPEC["atlas_a3_910c_8die"])
        self.assertEqual(resolve_hw_roofline("atlas_a3_910c_8die", empirical_roofline=cal), (280.0, 1.25, expected_target))
        # Single-die calibration measured on 16die profile automatically applies to 8die sibling
        cal_16 = {"hardware_profile": "atlas_a3_910c_16die", "gemm_peak_tflops": 302.341, "hbm_stream_tb_s": 1.1913}
        self.assertEqual(resolve_hw_roofline("atlas_a3_910c_8die", empirical_roofline=cal_16), (302.341, 1.1913, expected_target))
        emp = compute_mfu_mbu(
            "atlas_a3_910c_8die",
            num_dies=8,
            prompt_tok_s=80_000.0,
            output_tok_s=2_000.0,
            tpot_p95_ms=20.0,
            avg_p_dies=4.0,
            avg_d_dies=4.0,
            empirical_roofline=cal,
        )
        # Lower empirical peak than theoretical nameplate raises achieved MFU/MBU and shrinks headroom
        self.assertGreater(emp["pool_prefill_mfu_pct"], base["pool_prefill_mfu_pct"])
        self.assertGreater(emp["decode_mbu_pct"], base["decode_mbu_pct"])
        self.assertLess(emp["mfu_headroom_pct"], base["mfu_headroom_pct"])

    def test_builtin_empirical_roofline_spec_and_corrected_hbm_denominators(self) -> None:
        # 8die and 16die profiles share the exact same single-die empirical measurements
        self.assertIs(EMPIRICAL_ROOFLINE_SPEC["atlas_a3_910c_8die"], EMPIRICAL_ROOFLINE_SPEC["atlas_a3_910c_16die"])
        self.assertIs(EMPIRICAL_ROOFLINE_SPEC["atlas_a5_950dt_8die"], EMPIRICAL_ROOFLINE_SPEC["atlas_a5_950dt_16die"])
        self.assertEqual(get_empirical_roofline("atlas_a3_910c_4die"), EMPIRICAL_ROOFLINE_SPEC["atlas_a3_910c_8die"])

        # Corrected HBM BW denominators: H800 141GB HBM3e = 4.80 TB/s, A5 STREAM lower bound = 3.12 TB/s
        self.assertEqual(HW_ROOFLINE_SPEC["nvidia_h800_141g_8die"][1], 4.80)
        self.assertEqual(HW_ROOFLINE_SPEC["nvidia_h800_141gb_hbm3e_2p2d"], HW_ROOFLINE_SPEC["nvidia_h800_141g_8die"])
        self.assertEqual(HW_ROOFLINE_SPEC["atlas_a5_950dt_8die"][1], 3.12)
        self.assertEqual(HW_ROOFLINE_SPEC["atlas_a5_950dt_16die"][1], 3.12)
        self.assertEqual(HW_ROOFLINE_SPEC["atlas_a3_910c_8die"][1], 1.60)

        # Verify physically valid achievable ratios (<= 100%) and target_prefill_mfu_pct formula
        for hw, (theo_tf, theo_bw, target_mfu) in HW_ROOFLINE_SPEC.items():
            emp = EMPIRICAL_ROOFLINE_SPEC[hw]
            self.assertLessEqual(emp["gemm_peak_tflops"], theo_tf, f"{hw} dense GEMM > theoretical")
            self.assertLessEqual(emp["hbm_stream_tb_s"], theo_bw, f"{hw} HBM STREAM > denominator")
            expected_target = round(emp["moe_grouped_gemm_tflops"] / theo_tf * 100.0, 2)
            self.assertEqual(target_mfu, expected_target, f"{hw} target_prefill_mfu_pct mismatch")

    def test_script_registered_and_module_cli_runs(self) -> None:
        repo_root = Path(__file__).resolve().parents[1]
        reg = json.loads((repo_root / "infer_rsi" / "ops" / "SCRIPT_REGISTRY.json").read_text(encoding="utf-8"))
        self.assertIn("empirical_roofline", reg["scripts"])
        proc = subprocess.run(
            [
                sys.executable,
                "-m",
                "infer_rsi.bench.empirical_roofline",
                "--backend",
                "cpu",
                "--dry-run",
                "--warmup-iters",
                "1",
                "--measure-iters",
                "3",
            ],
            cwd=str(repo_root),
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, f"CLI failed: {proc.stderr}")
        parsed = json.loads(proc.stdout)
        self.assertEqual(parsed["backend"], "cpu")


if __name__ == "__main__":
    unittest.main()
