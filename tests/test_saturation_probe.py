"""Unit tests for the 3-stage closed-loop saturation probe."""

from __future__ import annotations

import unittest

from infer_rsi.bench.saturation_probe import (
    HARDWARE_PRESETS,
    MODEL_PRESETS,
    WORKLOAD_PRESETS,
    ClosedLoopSaturationController,
    TelemetryPoint,
    WorkloadSpec,
    analyze_existing_sweep,
    build_probe_wave_plan,
    classify_saturation_regime,
    precompute_capacity_envelope,
    run_closed_loop_probe,
)


class SaturationProbeTests(unittest.TestCase):
    def test_precompute_a5_a3_h800_ordering_and_alignment(self) -> None:
        wl = WORKLOAD_PRESETS["cc_bench_v2_composite"]
        a5 = precompute_capacity_envelope(
            HARDWARE_PRESETS["atlas_a5_950dt_8die_5p3d"],
            MODEL_PRESETS["qwen4_35b_a3b"],
            wl,
        )
        a3 = precompute_capacity_envelope(
            HARDWARE_PRESETS["atlas_a3_910c_8die_5p3d"],
            MODEL_PRESETS["qwen4_35b_a3b"],
            wl,
        )
        dp8 = precompute_capacity_envelope(
            HARDWARE_PRESETS["atlas_a5_950dt_8die_dp8"],
            MODEL_PRESETS["qwen4_35b_a3b"],
            wl,
        )
        self.assertGreater(a5["c_theoretical_max"], a3["c_theoretical_max"])
        # Without arbitrary 0.28 colocation fudge factor, pure physical DP8 envelope >= 5P+3D envelope.
        self.assertGreaterEqual(dp8["c_theoretical_max"], a5["c_theoretical_max"])
        for env in (a5, a3, dp8):
            b = env["recommended_bracket"]
            dies = env["num_dies"]
            self.assertEqual(b["c_low"] % dies, 0)
            self.assertEqual(b["c_knee_est"] % dies, 0)
            self.assertEqual(b["c_high"] % dies, 0)
            self.assertLess(b["c_low"], b["c_knee_est"])
            self.assertLess(b["c_knee_est"], b["c_high"])

    def test_classify_regimes_and_bottlenecks(self) -> None:
        light = TelemetryPoint(
            concurrency=32, num_dies=8, sla_pass_rate=0.96, goodput_per_die=1.6,
            ttft_p95_ms=700, tpot_p95_ms=8.0, ttft_sla_ms=2000, tpot_sla_ms=35.0,
            avg_power_w=4200, cluster_tdp_w=6000,
        )
        r_light = classify_saturation_regime(light, target_sla=0.86)
        self.assertEqual(r_light["regime"], "UNDER_UTILIZED")
        self.assertEqual(r_light["bottleneck"], "HEALTHY_HEADROOM")

        knee = TelemetryPoint(
            concurrency=96, num_dies=8, sla_pass_rate=0.86, goodput_per_die=3.4,
            ttft_p95_ms=1750, tpot_p95_ms=10.5, ttft_sla_ms=2000, tpot_sla_ms=35.0,
            avg_power_w=5000, cluster_tdp_w=6000,
        )
        r_knee = classify_saturation_regime(knee, light, target_sla=0.86)
        self.assertEqual(r_knee["regime"], "KNEE_OPTIMAL")
        self.assertEqual(r_knee["bottleneck"], "POWER_THERMAL_BOUND")

        over = TelemetryPoint(
            concurrency=128, num_dies=8, sla_pass_rate=0.62, goodput_per_die=3.2,
            ttft_p95_ms=3500, tpot_p95_ms=12.0, ttft_sla_ms=2000, tpot_sla_ms=35.0,
            avg_power_w=5400, cluster_tdp_w=6000,
        )
        r_over = classify_saturation_regime(over, knee, target_sla=0.86)
        self.assertEqual(r_over["regime"], "OVERLOADED")
        self.assertEqual(r_over["bottleneck"], "PREFILL_TTFT_BOUND")

    def test_closed_loop_converges_to_true_knee_without_guessing(self) -> None:
        hw = HARDWARE_PRESETS["atlas_a5_950dt_8die_5p3d"]
        model = MODEL_PRESETS["qwen4_35b_a3b"]
        wl = WORKLOAD_PRESETS["cc_bench_v2_composite"]

        # Synthetic physical plant whose real knee is around c=96 (12 req/die)
        def synthetic_plant(c: int) -> TelemetryPoint:
            ratio = c / 96.0
            sla = max(0.20, min(0.99, 1.0 - 0.14 * (ratio ** 2.4)))
            gpd = (c / 8.0) * 0.36 * sla
            ttft = 600.0 * (1.0 + 1.8 * (ratio ** 2.2))
            tpot = 7.5 + 3.5 * ratio
            pwr = min(5900.0, 3400.0 + 1500.0 * ratio)
            return TelemetryPoint(
                concurrency=c, num_dies=8, sla_pass_rate=sla, goodput_per_die=gpd,
                ttft_p95_ms=ttft, tpot_p95_ms=tpot,
                ttft_sla_ms=wl.ttft_sla_ms, tpot_sla_ms=wl.tpot_sla_ms,
                avg_power_w=pwr, cluster_tdp_w=6000.0,
            )

        res = run_closed_loop_probe(hw, model, wl, synthetic_plant, max_steps=6)
        self.assertLessEqual(res["probes_executed"], 6)
        self.assertGreaterEqual(res["c_knee_recommended"], 80)
        self.assertLessEqual(res["c_knee_recommended"], 112)
        self.assertIn("--concurrency-per-die", res["recommended_ccv2_flags"])

    def test_retrospective_sweep_analysis(self) -> None:
        hw = HARDWARE_PRESETS["atlas_a5_950dt_8die_5p3d"]
        model = MODEL_PRESETS["qwen4_35b_a3b"]
        wl = WORKLOAD_PRESETS["cc_bench_v2_composite"]
        pts = [
            TelemetryPoint(32, 8, 0.95, 1.62, 1450, 7.8, 2000, 35, 4360, 6000),
            TelemetryPoint(96, 8, 0.86, 3.44, 1850, 10.2, 2000, 35, 4950, 6000),
            TelemetryPoint(128, 8, 0.72, 3.41, 3100, 11.6, 2000, 35, 5150, 6000),
        ]
        rep = analyze_existing_sweep(hw, model, wl, pts)
        self.assertEqual(rep["c_knee_recommended"], 96)
        self.assertEqual(rep["concurrency_per_die_recommended"], 12)
        env3 = rep["three_point_envelope"]
        self.assertEqual(env3["c_sla_sweetspot"], 96)
        self.assertEqual(env3["c_goodput_peak"], 96)
        self.assertEqual(env3["c_overload_ceiling"], 128)
        self.assertFalse(env3["ceiling_verified"])  # gap = 4 req/die > 2

    def test_retrospective_peak_anchor_verifies_ceiling_when_sla_below_target(self) -> None:
        hw = HARDWARE_PRESETS["atlas_a5_950dt_8die_5p3d"]
        model = MODEL_PRESETS["qwen4_35b_a3b"]
        wl = WORKLOAD_PRESETS["cc_bench_v2_composite"]
        pts = [
            TelemetryPoint(96, 8, 0.77, 2.99, 1850, 11.4, 2000, 35, 4600, 6000),
            TelemetryPoint(112, 8, 0.78, 3.45, 1950, 11.8, 2000, 35, 4760, 6000),
            TelemetryPoint(128, 8, 0.71, 3.20, 2100, 13.1, 2000, 35, 4700, 6000),
        ]
        rep = analyze_existing_sweep(hw, model, wl, pts)
        env3 = rep["three_point_envelope"]
        self.assertEqual(env3["c_goodput_peak"], 112)
        self.assertEqual(env3["c_overload_ceiling"], 128)
        self.assertEqual(env3["bracket_gap_per_die"], 2.0)
        self.assertTrue(env3["ceiling_verified"])

    def test_bracket_tightening_prevents_early_stop_and_verifies_ceiling(self) -> None:
        hw = HARDWARE_PRESETS["nvidia_h800_141g_8die_dp8"]
        model = MODEL_PRESETS["qwen4_35b_a3b"]
        wl = WORKLOAD_PRESETS["cc_bench_v2_composite"]

        # Plant whose true overload cliff is right above c=128 (c<=128 passes SLA, c>=136 fails).
        def cliff_plant(c: int) -> TelemetryPoint:
            if c <= 128:
                return TelemetryPoint(c, 8, 0.92, 3.3 + c / 1000.0, 1650, 10.0, 2000, 35, 4900, 5600)
            return TelemetryPoint(c, 8, 0.55, 2.1, 4200, 18.0, 2000, 35, 5200, 5600)

        rep = run_closed_loop_probe(hw, model, wl, cliff_plant, max_steps=8, tighten_gap_per_die=2)
        env3 = rep["three_point_envelope"]
        self.assertTrue(env3["ceiling_verified"])
        self.assertLessEqual(env3["bracket_gap_per_die"], 2.0)
        self.assertGreaterEqual(env3["c_sla_sweetspot"], 112)
        self.assertLessEqual(env3["c_sla_sweetspot"], 128)
        self.assertGreaterEqual(env3["c_overload_ceiling"], 128)

    def test_mixed_probe_wave_plan_distribution(self) -> None:
        wl = WORKLOAD_PRESETS["cc_bench_v2_composite"]
        wave = build_probe_wave_plan(64, wl, probe_mode="mixed", wave_salt=7)
        self.assertEqual(len(wave), 64)
        short_n = sum(1 for pc, _, _, _ in wave if pc < 5000)
        rag_n = sum(1 for pc, _, _, _ in wave if 5000 <= pc < 35000)
        heavy_n = sum(1 for pc, _, _, _ in wave if pc >= 35000)
        self.assertEqual((short_n, rag_n, heavy_n), (32, 16, 16))


if __name__ == "__main__":
    unittest.main()
