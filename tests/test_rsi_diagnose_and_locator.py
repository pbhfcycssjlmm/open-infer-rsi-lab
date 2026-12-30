# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Zero-NPU unit tests for `rsi_diagnose_and_prescribe`, `source_hotspot_locator`, and safe `overlay_source_tree`."""
from __future__ import annotations

from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from infer_rsi.ops.overlay_source_tree import (
    apply_source_patch,
    main as overlay_main,
    rollback_overlay,
    sync_prebuilt_assets,
    verify_python_syntax,
)
from infer_rsi.ops.rsi_diagnose_and_prescribe import (
    REGIME_AICPU_OR_SYNC,
    REGIME_COMPUTE_BOUND,
    REGIME_MM_WARMUP,
    REGIME_QUEUE_OR_PROXY,
    diagnose_and_prescribe,
    format_human_summary,
    main as diagnose_main,
)
from infer_rsi.ops.source_hotspot_locator import (
    expand_op_variants,
    locate_hotspots,
    main as locator_main,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


class TestSourceHotspotLocator(unittest.TestCase):
    def test_camel_snake_variant_expansion(self) -> None:
        v1 = expand_op_variants("MoeTokenUnpermute")
        self.assertIn("MoeTokenUnpermute", v1)
        self.assertIn("moe_token_unpermute", v1)
        self.assertIn("token_unpermute", v1)

        v2 = expand_op_variants("aclrtMemcpyAsync")
        self.assertIn("aclrtMemcpyAsync", v2)
        self.assertIn("memcpy_async", v2)
        self.assertIn("MemcpyAsync", v2)

        v3 = expand_op_variants("ArgSort")
        self.assertIn("arg_sort", v3)
        self.assertIn("argsort", v3)

    def test_ast_locator_matches_variants_and_switches(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td) / "src"
            (root / "ops" / "fused_moe").mkdir(parents=True)
            (root / "worker" / "v2").mkdir(parents=True)

            (root / "ops" / "fused_moe" / "unpermute.py").write_text(
                "import os\n"
                "USE_FUSED = os.environ.get('VLLM_FUSED_UNPERMUTE', '0') == '1'\n"
                "class ExpertDispatcher:\n"
                "    def dispatch(self, x, idx, vllm_config):\n"
                "        if vllm_config.additional_config.get('enable_fast_moe'):\n"
                "            return moe_token_unpermute(x, idx)\n"
                "        return x\n"
                "def moe_token_unpermute(x, idx):\n"
                "    flag = os.getenv('VLLM_MOE_TRITON_KERNEL', '0')\n"
                "    return x\n",
                encoding="utf-8",
            )
            (root / "worker" / "v2" / "model_runner.py").write_text(
                "import os\n"
                "def sync_tokens(buf):\n"
                "    if os.environ['VLLM_ASYNC_SCHEDULING'] == '0':\n"
                "        return memcpy_async(buf)\n"
                "    return buf.argsort()\n",
                encoding="utf-8",
            )

            res = locate_hotspots(
                [root],
                ops=["MoeTokenUnpermute", "ArgSort", "aclrtMemcpyAsync"],
                top_k=10,
            )
            self.assertTrue(res["ok"])
            self.assertGreaterEqual(res["total_matches"], 4)
            syms = {h["symbol"] for h in res["hotspots"]}
            self.assertIn("moe_token_unpermute", syms)
            self.assertIn("ExpertDispatcher.dispatch", syms)
            self.assertIn("sync_tokens", syms)
            self.assertIn("VLLM_MOE_TRITON_KERNEL", res["env_switches"])
            self.assertIn("VLLM_FUSED_UNPERMUTE", res["env_switches"])
            self.assertIn("VLLM_ASYNC_SCHEDULING", res["env_switches"])
            self.assertIn("enable_fast_moe", res["config_switches"])

            # Subsystem CLI JSON check
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = locator_main([
                    "--source-root", str(root),
                    "--op", "MoeTokenUnpermute",
                    "--subsystem", "moe",
                    "--top-k", "5",
                    "--json",
                ])
            self.assertEqual(rc, 0)
            payload = json.loads(buf.getvalue())
            self.assertEqual(payload["hotspots"][0]["symbol"], "moe_token_unpermute")
            self.assertEqual(payload["hotspots"][0]["kind"], "function_def")


class TestRsiDiagnoseAndPrescribe(unittest.TestCase):
    def test_multimodal_and_queueing_regimes(self) -> None:
        scorecard = {
            "metadata": {
                "mm_warmup_cold_spike": True,
                "mm_warmup_first_frame_ms": 6200.0,
                "mm_warmup_last_frame_ms": 420.0,
                "mm_warmup_cold_delta_ms": 5780.0,
                "hotspot_set_gib": 12.5,
            },
            "subdatasets": [
                {"sub_id": "base_short_chat", "ttft_p50_ms": 90.0, "ttft_p95_ms": 140.0, "effective_goodput_qps": 40.0},
                {"sub_id": "adv_multimodal", "ttft_p50_ms": 300.0, "ttft_p95_ms": 1850.0, "effective_goodput_qps": 12.0},
                {
                    "sub_id": "high_hotspot_skew",
                    "ttft_p50_ms": 110.0,
                    "ttft_p95_ms": 480.0,
                    "sla_pass_rate": 0.78,
                    "effective_goodput_qps": 86.0,
                },
            ],
        }
        rep = diagnose_and_prescribe(scorecard=scorecard, die_kv_gib=29.84)
        regimes = [r["regime"] for r in rep["prescriptions"]]
        self.assertIn(REGIME_MM_WARMUP, regimes)
        self.assertIn(REGIME_QUEUE_OR_PROXY, regimes)

        q_rx = next(r for r in rep["prescriptions"] if r["regime"] == REGIME_QUEUE_OR_PROXY)
        self.assertEqual(q_rx["priority"], "P0")
        self.assertEqual(q_rx["affinity_inflection"], "SCATTER_WINS")
        self.assertTrue(any("/metrics_lite" in c for c in q_rx["recommended_commands"]))

        # Exceeding die_kv_gib flips to AFFINITY_WINS
        scorecard["metadata"]["hotspot_set_gib"] = 48.0
        rep2 = diagnose_and_prescribe(scorecard=scorecard, die_kv_gib=29.84)
        q_rx2 = next(r for r in rep2["prescriptions"] if r["regime"] == REGIME_QUEUE_OR_PROXY)
        self.assertEqual(q_rx2["affinity_inflection"], "AFFINITY_WINS")

    def test_aicpu_host_sync_joint_ranking_wiki_and_source_linkage(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            src_dir = root / "src"
            wiki_dir = root / "wiki"
            (src_dir / "ops").mkdir(parents=True)
            wiki_dir.mkdir(parents=True)

            (src_dir / "ops" / "moe_kernels.py").write_text(
                "import os\n"
                "def moe_token_unpermute(x):\n"
                "    _ = os.getenv('ENABLE_FUSED_UNPERMUTE', '0')\n"
                "    return x\n",
                encoding="utf-8",
            )
            (wiki_dir / "aicpu_eliminator.md").write_text(
                "# Eliminating AiCPU Fallbacks & Host Sync Bubbles\n"
                "Replace AiCPU fallback ops with Triton kernels and remove D2H sync stalls.\n",
                encoding="utf-8",
            )

            profile = {
                "diagnosis": {
                    "ok": True,
                    "total_compute_ms": 100.0,
                    "aicpu_total_ms": 12.5,
                    "top_aicpu_fallbacks": [
                        {"op_type": "MoeTokenUnpermute", "name": "MoeTokenUnpermute", "total_ms": 12.5}
                    ],
                    "host_d2h_sync_wall": {
                        "npu_free_bubble_pct": 38.0,
                        "wall_share_pct": 41.0,
                        "true_sync_barrier_ms": 18.0,
                        "attribution_verdict": "TRUE_SYNC_OR_D2H_BARRIER",
                        "sync_ops": [{"op_type": "aclrtMemcpyDtoH", "total_ms": 18.0}],
                    },
                }
            }
            scorecard = {
                "subdatasets": [
                    {
                        "sub_id": "high_mixed_interference",
                        "ttft_p50_ms": 100.0,
                        "ttft_p95_ms": 300.0,
                        "sla_pass_rate": 0.92,
                        "effective_goodput_qps": 35.0,
                    }
                ]
            }

            sc_path = root / "scorecard.json"
            prof_path = root / "profile.json"
            out_path = root / "diag_out.json"
            sc_path.write_text(json.dumps(scorecard), encoding="utf-8")
            prof_path.write_text(json.dumps(profile), encoding="utf-8")

            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = diagnose_main([
                    "--scorecard", str(sc_path),
                    "--profile", str(prof_path),
                    "--wiki-dir", str(wiki_dir),
                    "--source-root", str(src_dir),
                    "--out", str(out_path),
                ])
            self.assertEqual(rc, 0)
            rep = json.loads(out_path.read_text(encoding="utf-8"))
            self.assertEqual(rep["prescriptions"][0]["regime"], REGIME_AICPU_OR_SYNC)
            self.assertEqual(rep["prescriptions"][0]["priority"], "P0")
            self.assertEqual(rep["prescriptions"][1]["regime"], REGIME_QUEUE_OR_PROXY)
            self.assertEqual(rep["prescriptions"][1]["priority"], "P1")
            self.assertTrue(any("moe_token_unpermute" == h["symbol"] for h in rep["prescriptions"][0]["source_hotspots"]))
            self.assertEqual(rep["wiki_recommendations"][0]["path"], "aicpu_eliminator.md")
            self.assertIn("[RSI_DIAGNOSE]", format_human_summary(rep))

            # Verify standalone script invocation without package PYTHONPATH
            proc = subprocess.run(
                [sys.executable, str(REPO_ROOT / "infer_rsi" / "ops" / "rsi_diagnose_and_prescribe.py"),
                 "--profile", str(prof_path), "--json"],
                capture_output=True, text=True, check=False,
            )
            self.assertEqual(proc.returncode, 0, msg=proc.stderr)
            standalone_rep = json.loads(proc.stdout)
            self.assertEqual(standalone_rep["dominant_regime"], REGIME_AICPU_OR_SYNC)

    def test_compute_bound_saturation_regime(self) -> None:
        profile = {
            "total_compute_ms": 200.0,
            "aicpu_total_ms": 0.0,
            "top_aicpu_fallbacks": [],
            "host_d2h_sync_wall": {
                "npu_free_bubble_pct": 8.0,
                "wall_share_pct": 8.0,
                "true_sync_barrier_ms": 1.0,
                "attribution_verdict": "COMPUTE_BOUND_LOW_IDLE",
            },
            "top_compute_hotspots": [{"op_type": "GroupedMatmul", "total_ms": 120.0}],
        }
        rep = diagnose_and_prescribe(profile=profile)
        self.assertEqual(rep["dominant_regime"], REGIME_COMPUTE_BOUND)
        rx = rep["prescriptions"][0]
        self.assertEqual(rx["priority"], "P1")
        self.assertTrue(any("wiki_gate" in c for c in rx["recommended_commands"]))


class TestOverlaySyntaxAndRollback(unittest.TestCase):
    def test_syntax_gate_aborts_broken_python_before_overwrite(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            img_dir = root / "img"
            ovl_dir = root / "ovl"
            patch_dir = root / "patch"
            img_dir.mkdir()
            ovl_dir.mkdir()
            patch_dir.mkdir()

            (img_dir / "_build_info.py").write_text("BUILD_OK = 1\n", encoding="utf-8")
            (ovl_dir / "runner.py").write_text("def broken(:\n    pass\n", encoding="utf-8")

            # CLI defaults to --verify-syntax and aborts with rc != 0 before copying _build_info.py
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = overlay_main([
                    "--image-pkg-dir", str(img_dir),
                    "--overlay-pkg-dir", str(ovl_dir),
                    "--verify-syntax",
                    "--json",
                ])
            self.assertNotEqual(rc, 0)
            payload = json.loads(buf.getvalue())
            self.assertFalse(payload["ok"])
            self.assertFalse(payload["asset_sync"]["ok"])
            self.assertGreaterEqual(payload["asset_sync"]["syntax_check"]["error_count"], 1)
            self.assertFalse((ovl_dir / "_build_info.py").exists())

            # Patch mode also blocks broken .py patch without overwriting target
            (ovl_dir / "runner.py").write_text("VAL = 'good'\n", encoding="utf-8")
            (patch_dir / "runner.py").write_text("VAL = (\n", encoding="utf-8")
            pres = apply_source_patch(patch_dir, ovl_dir, verify_syntax=True)
            self.assertFalse(pres["ok"])
            self.assertEqual((ovl_dir / "runner.py").read_text(encoding="utf-8"), "VAL = 'good'\n")

    def test_backup_and_one_second_rollback_restores_exact_state(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            img_dir = root / "img"
            ovl_dir = root / "ovl"
            patch_dir = root / "patch"
            backup_sync = root / "backup_sync"
            backup_patch = root / "backup_patch"
            (img_dir / "csrc").mkdir(parents=True)
            (ovl_dir / "csrc").mkdir(parents=True)
            patch_dir.mkdir()

            # Initial overlay state
            (ovl_dir / "_build_info.py").write_text("BUILD_TAG = 'old_v1'\n", encoding="utf-8")
            (ovl_dir / "worker.py").write_text("VERSION = 1\n", encoding="utf-8")

            # Image has updated _build_info.py and a brand-new .so
            (img_dir / "_build_info.py").write_text("BUILD_TAG = 'new_v2'\n", encoding="utf-8")
            (img_dir / "csrc" / "ext.so").write_bytes(b"\x7fELF_v2")

            # Sync with syntax check + backup
            sync_res = sync_prebuilt_assets(
                img_dir, ovl_dir, dry_run=False, verify_syntax=True, backup_dir=backup_sync
            )
            self.assertTrue(sync_res["ok"])
            self.assertTrue((backup_sync / "manifest.json").is_file())
            self.assertEqual((ovl_dir / "_build_info.py").read_text(encoding="utf-8"), "BUILD_TAG = 'new_v2'\n")
            self.assertTrue((ovl_dir / "csrc" / "ext.so").is_file())

            # Rollback via CLI restores _build_info.py and deletes newly created csrc/ext.so
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = overlay_main(["--rollback", str(backup_sync), "--json"])
            self.assertEqual(rc, 0)
            rb_payload = json.loads(buf.getvalue())["rollback"]
            self.assertEqual(rb_payload["restored_count"], 1)
            self.assertEqual(rb_payload["removed_count"], 1)
            self.assertEqual((ovl_dir / "_build_info.py").read_text(encoding="utf-8"), "BUILD_TAG = 'old_v1'\n")
            self.assertFalse((ovl_dir / "csrc" / "ext.so").exists())

            # Apply source patch + backup + rollback
            (patch_dir / "worker.py").write_text("VERSION = 2\n", encoding="utf-8")
            (patch_dir / "extra_opt.py").write_text("ENABLED = True\n", encoding="utf-8")
            buf2 = io.StringIO()
            with redirect_stdout(buf2):
                rc2 = overlay_main([
                    "--patch-dir", str(patch_dir),
                    "--overlay-pkg-dir", str(ovl_dir),
                    "--verify-syntax",
                    "--backup-dir", str(backup_patch),
                    "--json",
                ])
            self.assertEqual(rc2, 0)
            self.assertEqual((ovl_dir / "worker.py").read_text(encoding="utf-8"), "VERSION = 2\n")
            self.assertTrue((ovl_dir / "extra_opt.py").is_file())

            rb2 = rollback_overlay(backup_patch)
            self.assertTrue(rb2["ok"])
            self.assertEqual((ovl_dir / "worker.py").read_text(encoding="utf-8"), "VERSION = 1\n")
            self.assertFalse((ovl_dir / "extra_opt.py").exists())
            self.assertTrue(verify_python_syntax([ovl_dir])["ok"])

    def test_source_hotspot_locator_accepts_root_alias_and_positional(self) -> None:
        from infer_rsi.ops.source_hotspot_locator import main as locator_main
        with tempfile.TemporaryDirectory() as td:
            src = Path(td) / "pkg"
            src.mkdir()
            (src / "sample.py").write_text("def run_arg_sort(x):\n    return x\n", encoding="utf-8")
            for argv in (
                ["--root", str(src), "--op", "ArgSort", "--json"],
                [str(src), "--op", "ArgSort", "--json"],
            ):
                buf = io.StringIO()
                with redirect_stdout(buf):
                    rc = locator_main(argv)
                self.assertEqual(rc, 0)
                data = json.loads(buf.getvalue())
                self.assertGreaterEqual(data["total_matches"], 1)


if __name__ == "__main__":
    unittest.main()
