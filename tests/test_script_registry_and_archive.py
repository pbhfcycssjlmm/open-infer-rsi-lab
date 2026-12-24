# SPDX-License-Identifier: Apache-2.0
"""Unit tests for Zero-Ad-Hoc-Script registry, retired-flag circuit breaker, and Run-Manifest archive."""
from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

from infer_rsi.ops.run_archive import (
    archive_run_manifest,
    audit_unregistered_scripts,
    check_retired_flags,
    diff_run_manifests,
    verify_registered_script,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


class TestScriptRegistryAndArchive(unittest.TestCase):
    def test_all_registered_scripts_exist_and_gate9_clean(self) -> None:
        self.assertEqual(audit_unregistered_scripts(REPO_ROOT), [])
        for sid in ("cc_bench_v1_1", "cc_fair_sweep", "reprofile_4regime", "a5_cc_ladder", "a3_cc_ladder"):
            meta = verify_registered_script(sid, repo_root=REPO_ROOT)
            self.assertEqual(meta["status"], "active")
            self.assertTrue(meta["script_sha256"])

    def test_unregistered_script_rejected_and_detected_by_gate9(self) -> None:
        with self.assertRaises(ValueError):
            verify_registered_script("adhoc_temp_script")
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "scripts").mkdir()
            (root / "scripts" / "tmp_hack.sh").write_text("#!/bin/sh\necho hi\n", encoding="utf-8")
            issues = audit_unregistered_scripts(root)
            checks = {i["check"] for i in issues}
            self.assertIn("UNREGISTERED_AD_HOC_SCRIPT", checks)

    def test_retired_flag_circuit_breaker_blocks_fused_shared_gate(self) -> None:
        hits = check_retired_flags({"env_vars": {"VLLM_ASCEND_FUSED_SHARED_GATE": "1"}})
        self.assertEqual([h["flag"] for h in hits], ["VLLM_ASCEND_FUSED_SHARED_GATE"])
        self.assertEqual(check_retired_flags({"env_vars": {"VLLM_ASCEND_FUSED_SHARED_GATE": "0"}}), [])

    def test_archive_sanitizes_and_diff_enforces_single_variable(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            p_a = archive_run_manifest(
                run_id="a5_b0_stock",
                script_id="cc_fair_sweep",
                code_provenance={"repo": "vllm-ascend", "git_sha": "92b59f88ac"},
                hardware_fingerprint={"hardware_profile": "atlas_a5_950dt_8die", "image_tag": "648228eb5ba7", "model_id": "qwen4-35b-a3b"},
                params_snapshot={"topology": "DP8_EP8", "use_opt": False, "host": "192.168.1.9", "path": "/Users/alice/tmp"},
                result_summary={"c64_goodput": 10.0},
                archive_dir=td,
                repo_root=REPO_ROOT,
            )
            p_b = archive_run_manifest(
                run_id="a5_s1_opt",
                script_id="cc_fair_sweep",
                code_provenance={"repo": "vllm-ascend", "git_sha": "92b59f88ac"},
                hardware_fingerprint={"hardware_profile": "atlas_a5_950dt_8die", "image_tag": "648228eb5ba7", "model_id": "qwen4-35b-a3b"},
                params_snapshot={"topology": "DP8_EP8", "use_opt": True, "host": "192.168.1.9", "path": "/Users/alice/tmp"},
                result_summary={"c64_goodput": 12.5},
                archive_dir=td,
                repo_root=REPO_ROOT,
            )
            ma = json.loads(p_a.read_text(encoding="utf-8"))
            mb = json.loads(p_b.read_text(encoding="utf-8"))
            self.assertNotIn("192.168.1.9", p_a.read_text(encoding="utf-8"))
            self.assertNotIn("/Users/alice/", p_a.read_text(encoding="utf-8"))
            diff = diff_run_manifests(ma, mb, allowed_diff_keys=("params.use_opt",))
            self.assertTrue(diff["apples_to_apples_ok"])
            self.assertEqual(diff["unexpected_diffs"], [])


if __name__ == "__main__":
    unittest.main()
