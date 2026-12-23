# SPDX-License-Identifier: Apache-2.0
"""Unit tests for the W1.2 device-seconds compute-cost ledger (zero-NPU)."""
from __future__ import annotations

import unittest

from infer_rsi.campaign import CampaignArm, summarize_device_seconds


def _arm(arm_id: str, tok: float, dies: int | None, wall: float | None) -> CampaignArm:
    return CampaignArm(
        arm_id=arm_id,
        model_profile="qwen4-35b-a3b",
        host_profile="320vcpu_a3_910c",
        image_ref="qwen4:v2@sha256:0123456789abcdef",
        git_sha="deadbeef",
        topology="8p8d",
        workload="mixed",
        tok_s_per_die=tok,
        num_dies=dies,
        wall_seconds=wall,
    )


class TestCampaignDeviceSeconds(unittest.TestCase):
    def test_device_seconds_property(self) -> None:
        a = _arm("a", 100.0, 16, 60.0)
        self.assertEqual(a.device_seconds, 960.0)
        self.assertAlmostEqual(a.tok_per_device_second, 100.0 / 960.0, places=6)

    def test_missing_cost_none(self) -> None:
        a = _arm("a", 100.0, None, 60.0)
        self.assertIsNone(a.device_seconds)
        self.assertIsNone(a.tok_per_device_second)

    def test_summary_decouples_terminal_vs_efficiency(self) -> None:
        # arm "slow_expensive": highest raw tok but huge device-seconds
        # arm "fast_cheap": lower raw tok but tiny device-seconds (best ROI)
        slow = _arm("slow_expensive", 500.0, 16, 3600.0)   # ds=57600, roi~0.00868
        cheap = _arm("fast_cheap", 300.0, 2, 30.0)          # ds=60, roi=5.0
        mid = _arm("mid", 400.0, 16, 60.0)                  # ds=960, roi~0.4167
        env = summarize_device_seconds([slow, cheap, mid])
        self.assertEqual(env.action, "device_seconds")
        order_terminal = [r["arm_id"] for r in env.data["terminal_performance"]]
        self.assertEqual(order_terminal[0], "slow_expensive")
        order_eff = [r["arm_id"] for r in env.data["cost_efficiency"]]
        self.assertEqual(order_eff[0], "fast_cheap")
        self.assertEqual(env.data["n_scored"], 3)
        self.assertAlmostEqual(env.data["total_device_seconds"], 57600.0 + 60.0 + 960.0, places=1)

    def test_missing_arms_reported(self) -> None:
        a = _arm("a", 100.0, 16, 60.0)
        b = _arm("b", 90.0, None, None)
        env = summarize_device_seconds([a, b])
        self.assertIn("b", env.data["missing_cost_accounting"])
        codes = {f.code for f in env.findings}
        self.assertIn("CAMPAIGN_DEVICE_SECONDS_MISSING", codes)

    def test_roundtrip_from_dict(self) -> None:
        a = _arm("a", 123.0, 8, 45.5)
        d = a.to_dict()
        b = CampaignArm.from_dict(d)
        self.assertEqual(b.num_dies, 8)
        self.assertEqual(b.wall_seconds, 45.5)
        self.assertEqual(b.device_seconds, 8 * 45.5)


if __name__ == "__main__":
    unittest.main()
