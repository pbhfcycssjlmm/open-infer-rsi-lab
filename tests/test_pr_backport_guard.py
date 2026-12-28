# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unit tests for infer_rsi.ops.pr_backport_guard (drift detection + L1/L2/L3 verifier)."""

from __future__ import annotations

import io
import json
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

from infer_rsi.ops.pr_backport_guard import (
    audit_backport_manifest,
    check_target_markers,
    is_hot_path_files,
    main as guard_main,
    update_manifest_upstream_shas,
    verify_backport_target,
)
from infer_rsi.ops.self_audit import audit_pr_backport_drift, run_mechanical_audit


def _write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


class TestPrBackportGuard(unittest.TestCase):
    def test_hot_path_detection_ignores_tests_and_docs(self) -> None:
        self.assertTrue(is_hot_path_files(["vllm_ascend/attention/gdn_attn_builder.py"]))
        self.assertTrue(is_hot_path_files(["vllm_ascend/worker/v2/spec_decode/lmhead_tp_utils.py"]))
        self.assertTrue(is_hot_path_files(["vllm_ascend/device/hardware_profile.py"]))
        self.assertFalse(is_hot_path_files(["tests/ut/ops/test_gdn_attn_builder.py", "docs/guide.md", "release_notes/fragments/1.yaml"]))

    def test_check_target_markers_supports_literal_regex_and_ast(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            _write(
                root / "mod.py",
                "class Builder:\n    _ASYNC_H2D_RING_SIZE: int = 16\n    def _wait_ring_slot(self):\n        return True\n",
            )
            miss_f, miss_m = check_target_markers(
                root,
                ["mod.py"],
                {
                    "mod.py": [
                        "ast:Builder",
                        "ast:_ASYNC_H2D_RING_SIZE",
                        "ast:_wait_ring_slot",
                        "re:RING_SIZE:\\s*int\\s*=\\s*16",
                        "return True",
                    ]
                },
            )
            self.assertEqual(miss_f, [])
            self.assertEqual(miss_m, [])

            miss_f2, miss_m2 = check_target_markers(
                root,
                ["mod.py", "missing.py"],
                ["ast:nonexistent_symbol", "re:NOT_HERE_\\d+"],
            )
            self.assertEqual(miss_f2, ["missing.py"])
            self.assertEqual(len(miss_m2), 2)

    def test_audit_detects_sha_drift_missing_marker_cross_repo_drift_and_hw_smoke(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            repo_a = root / "repo_a"
            repo_b = root / "repo_b"
            _write(repo_a / "vllm_ascend/attention/gdn.py", "def keep_me():\n    return 1\n")
            _write(repo_b / "ascend_vllm/qwen4_opt/gdn.py", "def stub():\n    return 0\n")

            manifest = {
                "schema_version": "1.0.0",
                "entries": [
                    {
                        "pr_number": 25863,
                        "repo": "org/vllm-ascend",
                        "upstream_head_sha": "aaaaaaa111111111111111111111111111111111",
                        "hot_path": True,
                        "targets": [
                            {
                                "repo_key": "va",
                                "branch": "feat/opt",
                                "mode": "sync",
                                "reason": "direct",
                                "files": ["vllm_ascend/attention/gdn.py"],
                                "required_markers": ["ast:keep_me"],
                                "synced_upstream_sha": "aaaaaaa111111111111111111111111111111111",
                                "synced_local_sha": "1111111",
                                "unit_test_cmd": "",
                                "needs_hw_smoke": True,
                                "hw_smoke_verified_sha": "",
                            },
                            {
                                "repo_key": "ml",
                                "branch": "feat/opt",
                                "mode": "sync",
                                "reason": "mirror",
                                "files": ["ascend_vllm/qwen4_opt/gdn.py"],
                                "required_markers": ["ast:missing_guard"],
                                "synced_upstream_sha": "bbbbbbb222222222222222222222222222222222",
                                "synced_local_sha": "2222222",
                                "unit_test_cmd": "",
                                "needs_hw_smoke": False,
                            },
                        ],
                    },
                    {
                        "pr_number": 77194,
                        "repo": "org/vllm",
                        "upstream_head_sha": "ccccccc333333333333333333333333333333333",
                        "hot_path": False,
                        "targets": [
                            {
                                "repo_key": "va",
                                "branch": "feat/opt",
                                "mode": "na_not_present",
                                "reason": "Lives in upstream vllm core only.",
                                "files": [],
                                "required_markers": [],
                                "synced_upstream_sha": "",
                                "synced_local_sha": "",
                                "unit_test_cmd": "",
                                "needs_hw_smoke": False,
                            }
                        ],
                    },
                ],
            }
            findings = audit_backport_manifest(manifest, repo_roots={"va": repo_a, "ml": repo_b})
            codes = {f["code"] for f in findings}
            self.assertIn("UPSTREAM_PR_BACKPORT_DRIFT", codes)
            self.assertIn("BACKPORT_MARKER_MISSING", codes)
            self.assertIn("CROSS_REPO_SYNC_DRIFT", codes)
            self.assertIn("BACKPORT_HW_SMOKE_PENDING", codes)
            # na_not_present target with objective reason must not emit any error
            self.assertFalse(any("77194" in f["title"] for f in findings))

    def test_verify_backport_target_l1_l2_l3_pass_and_fail_gates(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            repo = root / "va"
            _write(repo / "vllm_ascend/worker/v2/spec_decode/helper.py", "def validate_guard():\n    return True\n")
            subprocess.run(["git", "init", "-q", str(repo)], check=True)

            entry = {
                "pr_number": 26964,
                "repo": "org/vllm-ascend",
                "upstream_head_sha": "deadbeef01",
                "hot_path": True,
                "targets": [
                    {
                        "repo_key": "va",
                        "branch": "feat/opt",
                        "mode": "sync",
                        "reason": "synced",
                        "files": ["vllm_ascend/worker/v2/spec_decode/helper.py"],
                        "required_markers": ["ast:validate_guard"],
                        "synced_upstream_sha": "deadbeef01",
                        "synced_local_sha": "cafebabe01",
                        "unit_test_cmd": f"{sys.executable} -c \"assert True\"",
                        "needs_hw_smoke": True,
                        "hw_smoke_verified_sha": "",
                    },
                    {
                        "repo_key": "ml",
                        "branch": "feat/opt",
                        "mode": "sync",
                        "reason": "synced",
                        "files": [],
                        "required_markers": [],
                        "synced_upstream_sha": "deadbeef01",
                        "synced_local_sha": "cafebabe02",
                        "unit_test_cmd": "",
                        "needs_hw_smoke": False,
                    },
                ],
            }
            res = verify_backport_target(entry, entry["targets"][0], repo)
            self.assertTrue(res["ok"])
            self.assertTrue(res["l1"]["ok"])
            self.assertTrue(res["l1"]["unit_test_ran"])
            self.assertTrue(res["l1"]["sanitization_ok"])
            self.assertTrue(res["l2"]["in_sync"])
            self.assertTrue(res["l3"]["hot_path"])
            self.assertTrue(res["l3"]["needs_hw_smoke"])
            self.assertEqual(res["l3"]["policy"], "hw_smoke_required_0err")

            # Inject a synthetic private IP literal -> sanitization redline must fail L1
            synthetic_ip = ".".join(("10", "0", "0", "1"))
            _write(repo / "vllm_ascend/worker/v2/spec_decode/helper.py", f"def validate_guard():\n    return {synthetic_ip!r}\n")
            res_bad = verify_backport_target(entry, entry["targets"][0], repo)
            self.assertFalse(res_bad["ok"])
            self.assertFalse(res_bad["l1"]["sanitization_ok"])
            self.assertTrue(res_bad["l1"]["sanitization_violations"])

    def test_update_manifest_cli_and_self_audit_integration(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            repo = root / "va"
            _write(repo / "vllm_ascend/ops/triton/k.py", "def kernel_fn():\n    return 42\n")
            mp = root / "pr_backport_manifest.json"
            doc = {
                "schema_version": "1.0.0",
                "entries": [
                    {
                        "pr_number": 28171,
                        "repo": "org/vllm-ascend",
                        "upstream_head_sha": "1111111aaaa",
                        "hot_path": True,
                        "targets": [
                            {
                                "repo_key": "va",
                                "branch": "feat/opt",
                                "mode": "sync",
                                "reason": "ok",
                                "files": ["vllm_ascend/ops/triton/k.py"],
                                "required_markers": ["ast:kernel_fn"],
                                "synced_upstream_sha": "1111111aaaa",
                                "synced_local_sha": "2222222bbbb",
                                "unit_test_cmd": "",
                                "needs_hw_smoke": False,
                                "hw_smoke_verified_sha": "2222222bbbb",
                            }
                        ],
                    }
                ],
            }
            mp.write_text(json.dumps(doc), encoding="utf-8")

            # Clean pass via CLI strict audit + verify
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc_ok = guard_main(["audit", "--manifest", str(mp), "--repo-root", f"va={repo}", "--strict", "--json"])
            self.assertEqual(rc_ok, 0)
            self.assertEqual(json.loads(buf.getvalue())["must_fix"], 0)

            # Simulate upstream push updating head SHA -> triggers UPSTREAM_PR_BACKPORT_DRIFT
            changed = update_manifest_upstream_shas(mp, {"org/vllm-ascend#28171": "9999999ffff"})
            self.assertEqual(changed, ["org/vllm-ascend#28171"])

            buf2 = io.StringIO()
            with redirect_stdout(buf2):
                rc_fail = guard_main(["audit", "--manifest", str(mp), "--repo-root", f"va={repo}", "--strict", "--json"])
            self.assertEqual(rc_fail, 1)
            self.assertEqual(json.loads(buf2.getvalue())["must_fix"], 1)

            # self_audit graceful skip on absent file & drift detection on real file
            self.assertEqual(audit_pr_backport_drift(root / "nonexistent.json"), [])
            sa_findings = audit_pr_backport_drift(mp, repo_roots={"va": repo})
            self.assertTrue(any(f["code"] == "UPSTREAM_PR_BACKPORT_DRIFT" for f in sa_findings))

            # Full run_mechanical_audit integration
            fake_repo = root / "lab"
            _write(fake_repo / "infer_rsi/ops/SCRIPT_REGISTRY.json", "{}")
            rep = run_mechanical_audit(
                fake_repo,
                backport_manifest_path=mp,
                backport_repo_roots={"va": repo},
            )
            self.assertTrue(any(f["code"] == "UPSTREAM_PR_BACKPORT_DRIFT" for f in rep["findings"]))
            self.assertGreaterEqual(rep["summary"]["must_fix"], 1)


if __name__ == "__main__":
    unittest.main()
