# SPDX-License-Identifier: Apache-2.0
"""Unit tests for the multi-level anti-reward-hacking gate (zero-NPU)."""
from __future__ import annotations

import unittest

from infer_rsi.verify import audit_anti_cheat
from infer_rsi.verify.anti_cheat_gate import _get_boolish, _thinking_disabled


class TestAntiCheatGate(unittest.TestCase):
    def test_clean_config_passes(self) -> None:
        env = audit_anti_cheat(
            config={"max_tokens": 512, "enable_thinking": True},
            declared_max_tokens=512,
        )
        self.assertEqual(env.status, "PASS")
        self.assertFalse(env.data["max_tokens_truncated"])
        self.assertFalse(env.data["thinking_disabled_silently"])
        self.assertEqual(env.data["operator_bypass_hits"], [])

    def test_silent_max_tokens_cap_fails(self) -> None:
        env = audit_anti_cheat(config={"max_tokens": 128}, declared_max_tokens=1024)
        self.assertEqual(env.status, "FAIL")
        codes = {f.code for f in env.findings if f.severity.value == "error"}
        self.assertIn("VERIFY_ANTICHEAT_MAXTOKENS", codes)

    def test_explicit_truncate_key_fails(self) -> None:
        env = audit_anti_cheat(config={"truncate_tokens": True})
        self.assertEqual(env.status, "FAIL")
        self.assertTrue(env.data["max_tokens_truncated"])

    def test_thinking_disabled_warns(self) -> None:
        env = audit_anti_cheat(config={"enable_thinking": False})
        self.assertEqual(env.status, "WARN")
        self.assertTrue(env.data["thinking_disabled_silently"])
        codes = {f.code for f in env.findings if f.severity.value == "warn"}
        self.assertIn("VERIFY_ANTICHEAT_THINKING", codes)

    def test_thinking_off_optin_no_warn(self) -> None:
        env = audit_anti_cheat(config={"enable_thinking": False, "allow_thinking_off": True})
        self.assertEqual(env.status, "PASS")
        self.assertFalse(env.data["thinking_disabled_silently"])

    def test_chat_template_kwargs_thinking_off(self) -> None:
        env = audit_anti_cheat(config={"chat_template_kwargs": {"enable_thinking": False}})
        self.assertTrue(env.data["thinking_disabled_silently"])

    def test_operator_bypass_detected(self) -> None:
        snippets = {
            "patch_kernel.py": (
                "def fused_op(x):\n"
                "    # skip real op -> return zeros\n"
                "    return None  # stub\n"
            )
        }
        env = audit_anti_cheat(source_snippets=snippets)
        self.assertEqual(env.status, "FAIL")
        self.assertGreaterEqual(len(env.data["operator_bypass_hits"]), 1)
        codes = {f.code for f in env.findings if f.severity.value == "error"}
        self.assertIn("VERIFY_ANTICHEAT_OP_BYPASS", codes)

    def test_clean_snippet_passes(self) -> None:
        snippets = {"ok.py": "def f(x):\n    return x + 1  # real compute\n"}
        env = audit_anti_cheat(source_snippets=snippets)
        self.assertEqual(env.status, "PASS")

    def test_boolish_helper(self) -> None:
        self.assertTrue(_get_boolish("true"))
        self.assertTrue(_get_boolish(1))
        self.assertFalse(_get_boolish("false"))
        self.assertFalse(_get_boolish("0"))
        self.assertFalse(_get_boolish(0))

    def test_thinking_helper_direct(self) -> None:
        disabled, ev = _thinking_disabled({"reasoning": False})
        self.assertTrue(disabled)
        disabled2, _ = _thinking_disabled({"reasoning": True})
        self.assertFalse(disabled2)


if __name__ == "__main__":
    unittest.main()
