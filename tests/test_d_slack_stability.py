# SPDX-License-Identifier: Apache-2.0
"""Unit tests for the two-level adaptive D_slack stability verifier (zero-NPU)."""
from __future__ import annotations

import json
import unittest

from infer_rsi.advisor.d_slack_stability import (
    SlackConfig,
    evaluate_d_slack_stability,
    simulate,
    workload_periodic_tide,
    workload_step_surge,
    workload_zipf_spike,
)

_KEYS = {
    "steps", "max_tpot_ms", "max_overshoot_ms", "max_queue", "final_backlog",
    "recovered", "recovery_steps", "lyapunov_drift_mean",
    "slack_min_seen", "slack_max_seen", "bounded",
}


class TestDSlackStability(unittest.TestCase):
    def test_metrics_shape(self) -> None:
        m = simulate(workload_step_surge(steps=80), adaptive=True)
        self.assertEqual(set(m.keys()), _KEYS)

    def test_adaptive_bounded_fixed_not_under_surge(self) -> None:
        sig = workload_step_surge(steps=120, pre=8.0, surge=24.0, onset=40, length=30)
        a = simulate(sig, adaptive=True)
        f = simulate(sig, adaptive=False)
        self.assertTrue(a["bounded"])
        self.assertFalse(f["bounded"])
        self.assertGreater(f["max_overshoot_ms"], a["max_overshoot_ms"])

    def test_adaptive_recovers_fixed_does_not(self) -> None:
        sig = workload_zipf_spike(steps=120, pre=8.0, spike=28.0, at=60, length=8)
        a = simulate(sig, adaptive=True)
        f = simulate(sig, adaptive=False)
        self.assertTrue(a["recovered"])
        self.assertFalse(f["recovered"])

    def test_periodic_tide_adaptive_lower_overshoot(self) -> None:
        sig = workload_periodic_tide(steps=160, base=8.0, amp=7.0, period=40)
        a = simulate(sig, adaptive=True)
        f = simulate(sig, adaptive=False)
        self.assertLess(a["max_overshoot_ms"], f["max_overshoot_ms"])

    def test_slack_within_bounds(self) -> None:
        cfg = SlackConfig(slack_min=4, slack_max=32)
        m = simulate(workload_step_surge(), cfg=cfg, adaptive=True)
        self.assertGreaterEqual(m["slack_min_seen"], cfg.slack_min)
        self.assertLessEqual(m["slack_max_seen"], cfg.slack_max)

    def test_deterministic(self) -> None:
        sig = workload_step_surge()
        self.assertEqual(simulate(sig, adaptive=True), simulate(sig, adaptive=True))

    def test_evaluate_all_workloads_better_or_equal_and_json(self) -> None:
        res = evaluate_d_slack_stability()
        self.assertTrue(res["summary"]["all_adaptive_bounded"])
        self.assertTrue(res["summary"]["all_adaptive_better_or_equal"])
        self.assertEqual(set(res["workloads"].keys()), {"step_surge", "periodic_tide", "zipf_spike"})
        for w, r in res["workloads"].items():
            self.assertEqual(set(r.keys()), {"adaptive", "fixed", "compare"})
            self.assertTrue(r["compare"]["adaptive_better_or_equal"], w)
        json.dumps(res)  # serialisable

    def test_lyapunov_drift_finite(self) -> None:
        m = simulate(workload_step_surge(), adaptive=True)
        self.assertIsInstance(m["lyapunov_drift_mean"], float)


if __name__ == "__main__":
    unittest.main()
