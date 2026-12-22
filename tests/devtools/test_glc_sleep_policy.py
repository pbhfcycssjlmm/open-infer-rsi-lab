# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Red-Green tests for Track G-LC Phase 3 Fail-Before-Release FRACTAL_NZ Sleep/Wake policy."""

from __future__ import annotations

import unittest

from ascend_vllm.devtools.graph_lifecycle import (
    evaluate_nz_sleep_preflight,
    evaluate_nz_wakeup_gate,
)


class TestGlcSleepPolicy(unittest.TestCase):
    def test_inference_level1_nz_sleep_and_wake_allowed(self) -> None:
        s = evaluate_nz_sleep_preflight(level=1, weight_nz_mode=1, rl_enabled=False)
        self.assertTrue(s.allowed)
        self.assertTrue(s.preserve_nz_raw_bytes)

        w = evaluate_nz_wakeup_gate(tags=None, last_sleep_level=1, weight_nz_mode=1, rl_enabled=False)
        self.assertTrue(w.allowed)
        self.assertTrue(w.preserve_nz_raw_bytes)

    def test_fail_before_release_rejects_level2_or_rl_nz_before_unmap(self) -> None:
        # Must reject BEFORE releasing HBM so worker can never brick on wake_up().
        s_l2 = evaluate_nz_sleep_preflight(level=2, weight_nz_mode=1, rl_enabled=False)
        self.assertFalse(s_l2.allowed)
        self.assertIn("NZ_SLEEP_REJECTED_BEFORE_RELEASE", s_l2.reason)

        s_rl = evaluate_nz_sleep_preflight(level=1, weight_nz_mode=1, rl_enabled=True)
        self.assertFalse(s_rl.allowed)

        w_l2 = evaluate_nz_wakeup_gate(tags=["weights"], last_sleep_level=2, weight_nz_mode=1, rl_enabled=False)
        self.assertFalse(w_l2.allowed)

    def test_kv_only_wake_or_nz_disabled_always_allowed(self) -> None:
        w_kv = evaluate_nz_wakeup_gate(tags=["kv_cache"], last_sleep_level=2, weight_nz_mode=1, rl_enabled=True)
        self.assertTrue(w_kv.allowed)

        s_off = evaluate_nz_sleep_preflight(level=2, weight_nz_mode=0, rl_enabled=True)
        self.assertTrue(s_off.allowed)


if __name__ == "__main__":
    unittest.main()
