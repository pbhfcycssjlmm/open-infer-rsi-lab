# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Red-Green tests for infer-rsi anti-rot governance & upstream PR 7-gate preflight."""

from __future__ import annotations

import io
import json
import subprocess
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

from devtools.cli import main as devtools_cli_main
from devtools.quality_guard import (
    audit_layer_inversion_and_code_hygiene,
    audit_patch_lifecycle,
    audit_repo_anti_rot,
    audit_run_manifests_index_integrity,
    audit_unit_tests_anti_tautology,
    audit_upstream_architecture_half_life,
    audit_upstream_pr_preflight,
)
from infer_rsi.core.paths import resolve_repo_root


class TestQualityAndAntiRotGuard(unittest.TestCase):
    def test_live_repo_passes_anti_rot_gate(self) -> None:
        rep = audit_repo_anti_rot(resolve_repo_root())
        self.assertTrue(rep["ok"], msg=f"Live anti-rot gate failed: {rep['errors']}")
        self.assertEqual(rep["verdict"], "ANTI_ROT_OK")
        self.assertGreaterEqual(rep["checked_code_files"], 80)
        if (resolve_repo_root() / "tools/mm_bench/qwen4_lossless_pack").is_dir():
            self.assertGreaterEqual(rep["checked_patches"], 6)

    def test_blocks_unregistered_or_ungated_experimental_patch(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            pack = Path(td)
            (pack / "apply_o99.py").write_text("print('always on hack')\n", encoding="utf-8")
            (pack / "PATCH_LIFECYCLE.json").write_text(json.dumps({"patches": {}}), encoding="utf-8")
            issues, count = audit_patch_lifecycle(pack)
            self.assertEqual(count, 1)
            self.assertIn("PATCH_UNREGISTERED", {i["check"] for i in issues})

            # Registered but missing opt-in env guard in code
            (pack / "PATCH_LIFECYCLE.json").write_text(
                json.dumps(
                    {
                        "patches": {
                            "apply_o99.py": {
                                "env_flag": "O99_FLAG",
                                "upstream_replacement": "vllm-ascend#99999",
                                "abstraction_target": "ops/triton",
                                "sunset_condition": "Delete after #99999 merges",
                            }
                        }
                    }
                ),
                encoding="utf-8",
            )
            issues2, _ = audit_patch_lifecycle(pack)
            checks2 = {i["check"] for i in issues2}
            self.assertIn("PATCH_MISSING_OPT_IN_GATE", checks2)
            self.assertIn("PATCH_NO_ENV_GUARD", checks2)

    def test_blocks_layer_inversion_markdownlint_and_redline_leaks(self) -> None:
        files = [
            (
                "vllm_ascend/ops/fused_moe/shared_experts.py",
                "from vllm_ascend.models.qwen4_exp.moe_gate_add import shared_expert_gate_add\n",
            ),
            (
                "vllm_ascend/ops/triton/docs/my_op.md",
                "- **Formula**:\n  - nested two-space bullet breaks markdownlint\n",
            ),
            (
                "vllm_ascend/models/qwen4_exp/model.py",
                "class M:\n    def __call__(self):\n        self._defer_copy = True\n",
            ),
            (
                "vllm_ascend/ops/foo.py",
                "# synced from private-wiki on " + "10." + "99.88.77\n",
            ),
        ]
        issues = audit_layer_inversion_and_code_hygiene(files, external_pr=True)
        checks = {i["check"] for i in issues}
        self.assertIn("LAYER_INVERSION_OPS_TO_MODEL", checks)
        self.assertIn("MD_TWO_SPACE_NESTED_BULLET", checks)
        self.assertIn("CALL_OVERRIDE_WITHOUT_COMPILE_GUARD", checks)
        self.assertIn("REDLINE_PRIVATE_KB_MENTION", checks)
        self.assertIn("REDLINE_PRIVATE_IPV4", checks)

    def test_catches_tautology_and_ci_ut_traps(self) -> None:
        files = [
            (
                "tests/ut/worker/v2/test_recapture.py",
                "from types import SimpleNamespace\ndef test_a():\n    m = Mgr(descs=[SimpleNamespace(a=1)])\n",
            ),
            (
                "tests/ut/ops/test_my_op.py",
                "import torch\ndef test_npu():\n    x = torch.npu.current_device()\n",
            ),
            (
                "tests/ut/device/test_gdn.py",
                "import torch\ndef test_t():\n    state_v_first = False\n    s = torch.full((2,2,4,4), 3.0).transpose(-2, -1)\n",
            ),
        ]
        issues = audit_unit_tests_anti_tautology(files)
        checks = {i["check"] for i in issues}
        self.assertIn("UT_UNHASHABLE_SIMPLENAMESPACE_KEY", checks)
        self.assertIn("UT_UNGUARDED_TORCH_NPU_IN_CPU_TEST", checks)
        self.assertIn("UT_CONSTANT_TRANSPOSE_STATE", checks)

    def test_pr_preflight_blocks_missing_dco_and_release_note(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            repo = Path(td)
            subprocess.run(["git", "init", "-q", "-b", "main"], cwd=repo, check=True)
            subprocess.run(["git", "config", "user.email", "dev@example.com"], cwd=repo, check=True)
            subprocess.run(["git", "config", "user.name", "Dev"], cwd=repo, check=True)
            (repo / "README.md").write_text("# Base\n", encoding="utf-8")
            subprocess.run(["git", "add", "README.md"], cwd=repo, check=True)
            subprocess.run(["git", "commit", "-q", "-s", "-m", "chore: initial commit"], cwd=repo, check=True)
            subprocess.run(["git", "branch", "base-main"], cwd=repo, check=True)

            # Bad commit: missing -s DCO, missing release note, layer inversion
            src = repo / "vllm_ascend/ops/fused_moe/bad.py"
            src.parent.mkdir(parents=True)
            src.write_text("from vllm_ascend.models.qwen4_exp import x\n", encoding="utf-8")
            subprocess.run(["git", "add", "."], cwd=repo, check=True)
            subprocess.run(["git", "commit", "-q", "-m", "feat: bad commit without dco"], cwd=repo, check=True)

            rep = audit_upstream_pr_preflight(repo, base_ref="base-main", check_online=False)
            self.assertFalse(rep["ok"])
            checks = {i["check"] for i in rep["errors"]}
            self.assertIn("PR_MISSING_DCO", checks)
            self.assertIn("PR_MISSING_RELEASE_NOTE", checks)
            self.assertIn("LAYER_INVERSION_OPS_TO_MODEL", checks)

    def test_gate8_blocks_retiring_subsystems_and_allows_expanding_layers(self) -> None:
        retiring = [
            ("vllm_ascend/compilation/static_kernel.py", "def freeze_static_kernel():\n    pass\n"),
            ("vllm_ascend/worker/encoder_acl_graph.py", "def skip_fia_update():\n    return True\n"),
            ("vllm_ascend/worker/model_runner_v1.py", "class NPUModelRunnerV1:\n    pass\n"),
            ("vllm_ascend/attention/attention_v1.py", "out = npu_fused_infer_attention_score(q, k, v)\n"),
        ]
        issues = audit_upstream_architecture_half_life(retiring)
        checks = {i["check"] for i in issues}
        self.assertEqual(checks, {
            "PR_RETIRING_SUBSYSTEM_NPUGRAPH_EX",
            "PR_RETIRING_SUBSYSTEM_FIA_HOST_GRAPH",
            "PR_RETIRING_SUBSYSTEM_MRV1",
        })
        self.assertTrue(all(i["severity"] == "error" for i in issues))

        # Pure deletion / empty added-line set is allowed (migrating away from legacy paths!)
        empty_added = {rel: set() for rel, _ in retiring}
        self.assertEqual(audit_upstream_architecture_half_life(retiring, added_lines_by_file=empty_added), [])

        # Expanding layers (FA3, VllmInductorPass, Triton-Ascend, MRV2) pass cleanly!
        expanding = [
            ("vllm_ascend/attention/flash_attention_v3.py", "meta = get_scheduler_metadata(batch_size=1)\n"),
            ("vllm_ascend/compilation/passes/my_fusion_pass.py", "class MyFusionPass(VllmInductorPass): pass\n"),
            ("vllm_ascend/models/qwen4_exp/hc_persistent.py", "@triton.jit(do_not_specialize=['rows'])\n"),
            ("vllm_ascend/worker/v2/spec_decode/aclgraph.py", "class SpecAclGraph: pass\n"),
        ]
        self.assertEqual(audit_upstream_architecture_half_life(expanding), [])

        # Escape hatch downgrades to warning instead of blocking
        warn_only = audit_upstream_architecture_half_life(retiring[:1], allow_retiring_subsystem=True)
        self.assertEqual(len(warn_only), 1)
        self.assertEqual(warn_only[0]["severity"], "warning")

    def test_devtools_cli_quality_guard_and_console_audit(self) -> None:
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = devtools_cli_main(["quality-guard", "--json"])
        self.assertEqual(rc, 0)
        self.assertTrue(json.loads(buf.getvalue())["ok"])

        buf2 = io.StringIO()
        with redirect_stdout(buf2):
            rc2 = devtools_cli_main(["console-audit", "--json"])
        self.assertEqual(rc2, 0)
        self.assertTrue(json.loads(buf2.getvalue())["ok"])

    def test_run_manifests_index_integrity_catches_count_mismatch_and_duplicate_key(self) -> None:
        self.assertEqual(audit_run_manifests_index_integrity(resolve_repo_root()), [])
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "docs").mkdir()
            (root / "docs" / "run_manifests_index.json").write_text(
                json.dumps({"schema_version": "1.0", "run_count": 1, "count": 2, "runs": {"a": {}, "b": {}}}),
                encoding="utf-8",
            )
            issues = audit_run_manifests_index_integrity(root)
            checks = {i["check"] for i in issues}
            self.assertIn("RUN_MANIFESTS_COUNT_MISMATCH", checks)
            self.assertIn("RUN_MANIFESTS_DUPLICATE_COUNT_KEY", checks)


if __name__ == "__main__":
    unittest.main()
