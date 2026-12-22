# SPDX-License-Identifier: Apache-2.0
"""Unit tests for hardware/model-adaptive workspace_profile & live console."""

from __future__ import annotations

import json
import os
import tempfile
import unittest
from pathlib import Path

from ascend_vllm.devtools.graph_lifecycle.console_overview_data import (
    build_console_overview_payload,
)
from ascend_vllm.devtools.graph_lifecycle.live_demo_dashboard import (
    render_live_dashboard_html,
)
from ascend_vllm.devtools.graph_lifecycle.workspace_profile import (
    DEFAULT_WORKSPACE_PROFILE,
    load_workspace_profile,
)


class TestWorkspaceProfileAdaptiveConsole(unittest.TestCase):
    def test_default_profile_fallback_and_auto_ref_detection(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            p_def = load_workspace_profile(root / "nonexistent.json")
            self.assertEqual(p_def["accelerator_vendor"], DEFAULT_WORKSPACE_PROFILE["accelerator_vendor"])
            self.assertTrue(p_def["is_reference_qwen4_a3"])

            custom_path = root / "workspace_profile.json"
            custom_path.write_text(
                json.dumps(
                    {
                        "hardware_name": "NVIDIA H100 80GB SXM5",
                        "accelerator_vendor": "nvidia",
                        "num_cards": 8,
                        "model_name": "DeepSeek-R1-Distill-Qwen-32B",
                        "scenario": "code_agent",
                        "tpot_sla_ms": 25.0,
                    }
                ),
                encoding="utf-8",
            )
            p_loaded = load_workspace_profile(custom_path)
            self.assertEqual(p_loaded["accelerator_vendor"], "nvidia")
            self.assertEqual(p_loaded["model_name"], "DeepSeek-R1-Distill-Qwen-32B")
            self.assertFalse(p_loaded["is_reference_qwen4_a3"])

    def test_dashboard_and_overview_adapt_for_non_a3_profile(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            prof = Path(td) / "workspace_profile.json"
            prof.write_text(
                json.dumps(
                    {
                        "hardware_name": "Atlas A5",
                        "accelerator_vendor": "ascend",
                        "num_cards": 8,
                        "model_name": "Custom-MoE-70B",
                        "scenario": "rag_long_context",
                    }
                ),
                encoding="utf-8",
            )
            prev = os.environ.get("OPEN_INFER_PROFILE")
            os.environ["OPEN_INFER_PROFILE"] = str(prof)
            try:
                ov = build_console_overview_payload()
                self.assertEqual(ov["workspace_profile"]["hardware_name"], "Atlas A5")
                self.assertFalse(ov["workspace_profile"]["is_reference_qwen4_a3"])
                html = render_live_dashboard_html(live=False)
                self.assertIn("Atlas A5", html)
                self.assertIn("Custom-MoE-70B", html)
                self.assertIn("持续迭代开发", html)
            finally:
                if prev is None:
                    os.environ.pop("OPEN_INFER_PROFILE", None)
                else:
                    os.environ["OPEN_INFER_PROFILE"] = prev


if __name__ == "__main__":
    unittest.main()
