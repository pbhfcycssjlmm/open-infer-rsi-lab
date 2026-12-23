# SPDX-License-Identifier: Apache-2.0
"""Unit tests for Auto-B2 — 24h tidal traffic + TCO/utilization model (zero-NPU)."""
from __future__ import annotations

import json
import unittest

from infer_rsi.bench.auto_cockpit_tidal import (
    TidalConfig,
    _active_dies,
    simulate_fleet_day,
    tidal_curve,
)

_HOURLY_KEYS = {
    "hour", "demand", "active_dies", "idle_dies", "power_kw", "energy_kwh",
    "utilization_pct", "throttled", "trough", "annotation_jobs", "freed_hbm_gib",
}
_SUMMARY_KEYS = {
    "peak_demand", "daily_energy_kwh", "energy_cost", "amortized_cost",
    "sleep_penalty", "tco", "tco_index_per_demand_unit", "avg_utilization_pct",
    "peak_utilization_pct", "trough_hours", "annotation_hbm_gib_hours",
    "sleep_transitions",
}


class TestAutoCockpitTidal(unittest.TestCase):
    def test_curve_is_24h_with_dual_commute_peaks_and_pre_dawn_trough(self) -> None:
        curve = tidal_curve()
        self.assertEqual(len(curve), 24)
        self.assertEqual(max(curve), 3.0)
        self.assertEqual(curve.index(3.0), 18)  # evening peak @18:00
        self.assertGreaterEqual(curve[8], 2.9)  # morning peak @08:00
        trough = min(curve)
        self.assertLessEqual(trough, 0.15)  # pre-dawn trough
        self.assertIn(curve.index(trough), (3, 4))

    def test_curve_scaling(self) -> None:
        base = tidal_curve()
        doubled = tidal_curve(2.0)
        self.assertEqual(len(doubled), 24)
        for b, d in zip(base, doubled):
            self.assertAlmostEqual(d, b * 2.0, places=4)

    def test_hourly_shape_and_invariants(self) -> None:
        res = simulate_fleet_day()
        hourly = res["hourly"]
        self.assertEqual(len(hourly), 24)
        self.assertEqual([h["hour"] for h in hourly], list(range(24)))
        self.assertEqual(res["curve"], tidal_curve())
        for h in hourly:
            self.assertEqual(set(h.keys()), _HOURLY_KEYS)
            self.assertEqual(h["active_dies"] + h["idle_dies"], 16)
            self.assertGreaterEqual(h["active_dies"], 0)
            self.assertLessEqual(h["active_dies"], 16)
            self.assertGreaterEqual(h["utilization_pct"], 0.0)
            self.assertLessEqual(h["utilization_pct"], 100.0)
            # one-hour bucket: energy == power
            self.assertAlmostEqual(h["energy_kwh"], h["power_kw"], places=4)

    def test_active_dies_mapping(self) -> None:
        cfg = TidalConfig()
        self.assertEqual(_active_dies(0.0, cfg), 0)
        self.assertEqual(_active_dies(cfg.nominal_capacity, cfg), cfg.n_dies)
        self.assertEqual(_active_dies(cfg.nominal_capacity * 3.0, cfg), cfg.n_dies)  # capped
        # fractional demand rounds up (ceil) so capacity is covered
        self.assertEqual(_active_dies(cfg.nominal_capacity / 16.0, cfg), 1)
        self.assertEqual(_active_dies(cfg.nominal_capacity / 8.0, cfg), 2)

    def test_trough_hours_release_hbm_for_annotation(self) -> None:
        res = simulate_fleet_day()
        s = res["summary"]
        trough = [h for h in res["hourly"] if h["trough"]]
        self.assertTrue(trough)
        self.assertEqual(s["trough_hours"], [h["hour"] for h in trough])
        for h in trough:
            self.assertLessEqual(h["demand"], TidalConfig().trough_threshold)
            self.assertGreater(h["freed_hbm_gib"], 0.0)
            self.assertEqual(h["annotation_jobs"], int(h["freed_hbm_gib"] // 8.0))
        # non-trough hours never release HBM to annotation
        for h in res["hourly"]:
            if not h["trough"]:
                self.assertEqual(h["freed_hbm_gib"], 0.0)
                self.assertEqual(h["annotation_jobs"], 0)

    def test_peak_hours_saturate_fleet(self) -> None:
        res = simulate_fleet_day()
        for h in res["hourly"]:
            if h["demand"] >= 1.0:
                self.assertEqual(h["active_dies"], 16)
                self.assertEqual(h["utilization_pct"], 100.0)
                self.assertTrue(h["throttled"])

    def test_summary_accounting_reconciles(self) -> None:
        cfg = TidalConfig()
        res = simulate_fleet_day(cfg)
        s = res["summary"]
        self.assertEqual(set(s.keys()), _SUMMARY_KEYS)
        energy = sum(h["energy_kwh"] for h in res["hourly"])
        self.assertAlmostEqual(s["daily_energy_kwh"], energy, places=2)
        self.assertAlmostEqual(s["energy_cost"], s["daily_energy_kwh"] * cfg.energy_price_per_kwh, places=3)
        self.assertAlmostEqual(s["amortized_cost"], cfg.amortized_cost_per_hour * 24, places=3)
        self.assertAlmostEqual(
            s["tco"], s["energy_cost"] + s["amortized_cost"] + s["sleep_penalty"], places=4
        )
        # demand above nominal capacity is throttled to capacity for the TCO ratio
        served = sum(min(d, cfg.nominal_capacity) for d in tidal_curve())
        self.assertAlmostEqual(s["tco_index_per_demand_unit"], s["tco"] / served, places=3)
        self.assertEqual(s["peak_demand"], max(tidal_curve()))
        self.assertAlmostEqual(
            s["avg_utilization_pct"],
            sum(h["utilization_pct"] for h in res["hourly"]) / 24.0,
            places=1,
        )
        self.assertGreaterEqual(s["annotation_hbm_gib_hours"], 0.0)
        self.assertGreaterEqual(s["sleep_transitions"], 0)

    def test_deterministic_and_json_serialisable(self) -> None:
        self.assertEqual(simulate_fleet_day(), simulate_fleet_day())
        json.dumps(simulate_fleet_day())  # must not raise

    def test_config_knobs_shift_trough(self) -> None:
        high = simulate_fleet_day(TidalConfig(trough_threshold=0.40))
        low = simulate_fleet_day(TidalConfig(trough_threshold=0.10))
        self.assertGreater(len(high["summary"]["trough_hours"]), len(low["summary"]["trough_hours"]))
        self.assertGreater(
            high["summary"]["annotation_hbm_gib_hours"],
            low["summary"]["annotation_hbm_gib_hours"],
        )


if __name__ == "__main__":
    unittest.main()
