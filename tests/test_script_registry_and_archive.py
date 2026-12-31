# SPDX-License-Identifier: Apache-2.0
"""Unit tests for Zero-Ad-Hoc-Script registry, retired-flag circuit breaker, and Run-Manifest archive."""
from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

from infer_rsi.bench.reprofile_4regime import parse_regimes_csv
from infer_rsi.ops.run_archive import (
    archive_run_manifest,
    audit_and_clean_scratch,
    audit_ladder_manifests,
    audit_run_id_provenance,
    audit_unregistered_scripts,
    build_run_manifests_index,
    check_retired_flags,
    diff_run_manifests,
    verify_registered_script,
    verify_run_spec,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


class TestScriptRegistryAndArchive(unittest.TestCase):
    def test_all_registered_scripts_exist_and_gate9_clean(self) -> None:
        self.assertEqual(audit_unregistered_scripts(REPO_ROOT), [])
        for sid in ("cc_stage_score", "pareto_sweeper", "reprofile_4regime", "h800_cc_ladder"):
            meta = verify_registered_script(sid, repo_root=REPO_ROOT)
            self.assertEqual(meta["status"], "active")
            self.assertTrue(meta["script_sha256"])
        for dep_sid in (
            "cc_bench_v1_1",
            "gpu_fair_sweep",
            "a5_2die_reprofile_ab",
            "a3_cc_ladder",
            "a5_cc_ladder",
            "a5_dsv41_cc_ladder",
            "cc_fair_sweep",
            "cc_elasticity_bench",
        ):
            with self.assertRaises(ValueError):
                verify_registered_script(dep_sid, repo_root=REPO_ROOT)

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
                script_id="pareto_sweeper",
                code_provenance={"repo": "vllm-ascend", "git_sha": "92b59f88ac"},
                hardware_fingerprint={"hardware_profile": "atlas_a5_950dt_8die", "image_tag": "648228eb5ba7", "model_id": "qwen4-35b-a3b"},
                params_snapshot={"topology": "DP8_EP8", "use_opt": False, "host": "192.168.1.9", "path": "/Users/alice/tmp"},
                result_summary={"c64_goodput": 10.0},
                archive_dir=td,
                repo_root=REPO_ROOT,
            )
            p_b = archive_run_manifest(
                run_id="a5_s1_opt",
                script_id="pareto_sweeper",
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
            self.assertEqual(diff["verdict"], "FAIRNESS_OK")
            self.assertEqual(diff["unexpected_diffs"], [])
            # Without allowlist for a 2-key drift, verdict MUST be FAIRNESS_VIOLATION
            mb["hardware_fingerprint"]["image_tag"] = "drifted_img"
            bad = diff_run_manifests(ma, mb, allowed_diff_keys=("params.use_opt",))
            self.assertFalse(bad["apples_to_apples_ok"])
            self.assertEqual(bad["verdict"], "FAIRNESS_VIOLATION")
            self.assertTrue(bad["violations"])

    def test_verify_run_spec_ladder_audit_provenance_and_scratch_hygiene(self) -> None:
        self.assertEqual([r.name for r in parse_regimes_csv("1k_c16,4k_c64")], ["1k_c16", "4k_c64"])
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            # Item 2: verify_run_spec blocks retired flag BEFORE NPU boot
            good_spec = root / "good.json"
            bad_spec = root / "bad.json"
            good_spec.write_text(json.dumps({"run_id": "r1", "use_opt": 1}), encoding="utf-8")
            bad_spec.write_text(json.dumps({"run_id": "r2", "env_vars": {"VLLM_ASCEND_FUSED_SHARED_GATE": "1"}}), encoding="utf-8")
            self.assertTrue(verify_run_spec(good_spec, script_id="h800_cc_ladder", repo_root=REPO_ROOT)["ok"])
            self.assertEqual(verify_run_spec(bad_spec, script_id="h800_cc_ladder", repo_root=REPO_ROOT)["verdict"], "RETIRED_FLAG_BLOCKED")

            # Item 1 & 3: ladder audit + run_manifests_index + Gate 10 provenance
            arch = root / "manifests"
            for rid, topo in (("r_base", "DP8"), ("r_cand", "5P3D")):
                archive_run_manifest(
                    run_id=rid,
                    script_id="pareto_sweeper",
                    code_provenance={"repo": "vllm-ascend", "git_sha": "92b59f88ac"},
                    hardware_fingerprint={"hardware_profile": "atlas_a5_950dt_8die", "image_tag": "648228eb5ba7", "model_id": "qwen4-35b-a3b"},
                    params_snapshot={"topology": topo},
                    result_summary={"c64_goodput": 14.0},
                    archive_dir=arch,
                    repo_root=REPO_ROOT,
                )
            lad = audit_ladder_manifests(arch, baseline_run_id="r_base", allowed_diff_keys=("params.topology",))
            self.assertEqual(lad["verdict"], "FAIRNESS_OK")
            (root / "docs" / "series").mkdir(parents=True)
            build_run_manifests_index([arch], out_path=root / "docs" / "run_manifests_index.json")
            (root / "docs" / "series" / "index.html").write_text('<div data-run-id="r_base">ok</div>', encoding="utf-8")
            self.assertEqual(audit_run_id_provenance(root), [])
            (root / "docs" / "series" / "bad.html").write_text('<div data-run-id="r_missing">bad</div>', encoding="utf-8")
            self.assertEqual(audit_run_id_provenance(root)[0]["check"], "UNVERIFIED_RUN_ID_CITATION")

            # Item 4: scratch hygiene archives stale *.sh and marks logs read-only while honoring keep_names
            sdir = root / "scratch"
            sdir.mkdir()
            (sdir / "old_tmp.sh").write_text("#!/bin/sh\necho old\n", encoding="utf-8")
            (sdir / "keep_helper.sh").write_text("#!/bin/sh\necho keep\n", encoding="utf-8")
            (sdir / "note.log").write_text("log", encoding="utf-8")
            rep = audit_and_clean_scratch(sdir, max_age_days=0, apply=True, keep_names={"keep_helper.sh"})
            self.assertEqual(rep["stale_scripts"], ["old_tmp.sh"])
            self.assertTrue(Path(rep["archived_tar"]).is_file())
            self.assertFalse((sdir / "old_tmp.sh").exists())
            self.assertTrue((sdir / "keep_helper.sh").exists())
            self.assertEqual(rep["readonly_marked"], 1)


    def test_flag_conflict_linter_and_regression_confound_gate(self) -> None:
        from infer_rsi.ops.run_archive import audit_regression_confound, check_flag_conflicts
        hits = check_flag_conflicts({"use_opt": 1, "skip_textgr_nz_prefill": 1})
        self.assertEqual([h["rule_id"] for h in hits], ["TEXTGR_NZ_STRIP_VS_PERSISTENT_PREFILL"])
        oom_hits = check_flag_conflicts({"hardware_profile": "atlas_a3_910c_8die", "cudagraph_mm_encoder": 1, "gpu_memory_utilization": 0.90})
        self.assertEqual([h["rule_id"] for h in oom_hits], ["A3_64GB_CUDAGRAPH_MM_ENCODER_OOM"])
        self.assertEqual(check_flag_conflicts({"use_opt": 1, "skip_textgr_nz_prefill": 0}), [])

        ma = {"run_id": "base", "script_id": "a5_cc_ladder", "code_provenance": {"git_sha": "a"}, "hardware_fingerprint": {"hardware_profile": "atlas_a5_950dt_8die"}, "params_snapshot": {"o31": 0, "skip_nz": 0}}
        mb = {"run_id": "cand", "script_id": "a5_cc_ladder", "code_provenance": {"git_sha": "a"}, "hardware_fingerprint": {"hardware_profile": "atlas_a5_950dt_8die"}, "params_snapshot": {"o31": 1, "skip_nz": 1}}
        rep = audit_regression_confound(ma, mb, score_delta_pct=-7.5)
        self.assertTrue(rep["confounded"])
        self.assertEqual(rep["verdict"], "FORENSIC_BISECT_REQUIRED")
        self.assertEqual(rep["diff_count"], 2)


if __name__ == "__main__":
    unittest.main()
