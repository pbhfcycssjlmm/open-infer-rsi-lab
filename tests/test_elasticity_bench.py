# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Zero-GPU unit tests for CC-Elasticity Bench v1.0 wave schedules and pass/fail gates."""

from __future__ import annotations

import unittest

from infer_rsi.bench.elasticity_bench import (
    SCENARIOS,
    ReqSample,
    build_scenario_waves,
    evaluate_elasticity_results,
    extract_rebind_total,
    parse_standby_endpoints,
)


class TestElasticityBench(unittest.TestCase):
    def test_extract_rebind_total_and_standby_parser(self) -> None:
        self.assertEqual(extract_rebind_total({}), 0)
        self.assertEqual(extract_rebind_total({"tidal_controller": {"p_to_d_rebinds": 3, "d_to_p_rebinds": 2}}), 5)
        self.assertEqual(
            parse_standby_endpoints("prefill=127.0.0.1:24804, decode=127.0.0.1:24807"),
            [("prefill", "127.0.0.1", 24804), ("decode", "127.0.0.1", 24807)],
        )
        with self.assertRaises(ValueError):
            parse_standby_endpoints("badrole=127.0.0.1:8000")
    def test_all_scenarios_generate_valid_waves(self) -> None:
        for sc in SCENARIOS:
            waves = build_scenario_waves(sc, base_concurrency=24, surge_multiplier=2.5)
            self.assertGreaterEqual(len(waves), 2)
            for w in waves:
                self.assertGreater(w.duration_s, 0.0)
                self.assertGreater(w.concurrency, 0)
        with self.assertRaises(ValueError):
            build_scenario_waves("nonexistent_scenario")

    def test_fast_jitter_fails_when_controller_thrashes(self) -> None:
        samples = [ReqSample("p_jitter_0", "high", 0.0, 0.5, 200, 400.0, 15.0, True) for _ in range(20)]
        ok_res = evaluate_elasticity_results("fast_jitter_anti_thrash", samples, rebind_count_delta=0)
        self.assertTrue(ok_res["passed"])
        thrash_res = evaluate_elasticity_results("fast_jitter_anti_thrash", samples, rebind_count_delta=4)
        self.assertFalse(thrash_res["passed"])
        self.assertFalse(thrash_res["gates"]["zero_thrash_rebinds"])

    def test_overload_qos_shedding_passes_with_clean_429_and_high_prio_sla(self) -> None:
        samples = [ReqSample("online_high_prio", "high", 0.0, 0.4, 200, 500.0, 14.0, True) for _ in range(30)]
        samples += [ReqSample("bulk_flood", "bulk", 5.0, 5.01, 429, 0.0, 0.0, False) for _ in range(10)]
        samples += [ReqSample("bulk_flood", "bulk", 5.0, 6.0, 200, 1200.0, 20.0, True) for _ in range(10)]
        res = evaluate_elasticity_results("overload_qos_shedding", samples)
        self.assertTrue(res["passed"])
        self.assertEqual(res["hard_errors"], 0)
        self.assertEqual(res["shed_429"], 10)
        self.assertEqual(res["high_priority_sla_rate"], 1.0)

    def test_dual_surge_scaleout_requires_fast_recovery_and_no_blind_rebind(self) -> None:
        samples = [ReqSample("dual_pd_surge_p", "high", 20.0, 21.0, 200, 800.0, 18.0, True) for _ in range(20)]
        pass_res = evaluate_elasticity_results(
            "dual_surge_scaleout", samples, rebind_count_delta=0, scaleout_recovery_s=5.4
        )
        self.assertTrue(pass_res["passed"])
        slow_res = evaluate_elasticity_results(
            "dual_surge_scaleout", samples, rebind_count_delta=0, scaleout_recovery_s=22.0
        )
        self.assertFalse(slow_res["passed"])
        self.assertFalse(slow_res["gates"]["recovery_within_8s"])


if __name__ == "__main__":
    unittest.main()
