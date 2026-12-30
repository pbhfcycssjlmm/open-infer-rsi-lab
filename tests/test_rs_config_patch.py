# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Zero-card unit tests for rs_config_patch fail-closed preset patching."""
from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

from infer_rsi.ops.rs_config_patch import patch_routeserver_config


class TestRSConfigPatch(unittest.TestCase):
    def _make_tree(self, root: Path) -> None:
        (root / "config/pipelines").mkdir(parents=True)
        (root / "config/pipelines/pd_separate.yaml").write_text(
            "steps:\n  - prefill_prepare_request\ntype: default_fail\n", encoding="utf-8"
        )
        (root / "config/metrics_config_vllm_0.11.0.yaml").write_text(
            "collect_from_uniq_ip: true\n", encoding="utf-8"
        )
        (root / "config/route-server.yaml").write_text(
            "log:\n  level: info\n  schedulers:\n    - instance-role: prefill\n      scheduler-name: apc\n"
            "  remote-schedule:\n    enabled: true\nfake-request:\n  enable: true\n",
            encoding="utf-8",
        )

    def test_unknown_mode_raises(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            self._make_tree(Path(td))
            with self.assertRaises(ValueError):
                patch_routeserver_config(td, "sr_bring_typo")

    def test_valid_mode_patches_and_is_idempotent(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            self._make_tree(root)
            patch_routeserver_config(root, "sr_bring_v6_pfix")
            patch_routeserver_config(root, "sr_bring_v6_pfix")
            pd_txt = (root / "config/pipelines/pd_separate.yaml").read_text(encoding="utf-8")
            self.assertEqual(pd_txt.count("vllm_ascend_prepare_request"), 1)
            self.assertIn("vllm_ascend_fail", pd_txt)
            rs_txt = (root / "config/route-server.yaml").read_text(encoding="utf-8")
            self.assertIn("max-token-slack: 180000", rs_txt)
            self.assertIn("scheduler-name: abc6", rs_txt)
            self.assertIn("auto-fanout-concentration: 0.40", rs_txt)


if __name__ == "__main__":
    unittest.main()
