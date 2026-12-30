# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Auto-Bench 1.0 Auto-B2 — 24h tidal traffic generator + TCO / utilization model.

Models a full-day cockpit inference fleet demand curve with the classic **two
rush-hour peaks (×3) + a small-hours trough** (auto-driving-annotation co-tenancy
window), then computes a deterministic TCO / utilization accounting model:

  * ``tidal_curve``            — 24 hourly relative-demand values (0..3×),
                                 morning & evening commute peaks, pre-dawn trough.
  * ``simulate_fleet_day``     — per hour: active-die count, power draw, utilization,
                                 and (during trough) HBM released for co-located
                                 autonomous-driving annotation batch work.
  * TCO / summary: daily energy (kWh), peak/avg utilization, trough hours, freed
    HBM-GiB-hours available to annotation, and a normalized TCO index.

Pure standard library, fully deterministic (no RNG). Auto-B2 is the tidal axis of
Auto-Bench 1.0 (alongside Auto-B1 fleet QPS ramp and Auto-T5 FC/vision).
"""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import dataclass


@dataclass(frozen=True)
class TidalConfig:
    n_dies: int = 16
    hbm_per_die_gib: float = 64.0
    active_power_kw_per_die: float = 0.55   # draw per active serving die
    idle_power_kw_per_die: float = 0.12     # draw per sleeping/idle die
    lifecycle_penalty: float = 0.0          # optional sleep/wake energy penalty per transition
    trough_threshold: float = 0.20          # demand below this -> sleepable for annotation
    annotation_hbm_per_job_gib: float = 8.0 # HBM needed per co-located annotation job
    nominal_capacity: float = 1.0           # demand 1.0 == fleet nominal serving capacity
    energy_price_per_kwh: float = 1.0       # relative price
    amortized_cost_per_hour: float = 100.0  # fleet amortization per hour (relative)


# 24-hour relative demand (index = hour). Two ×3 commute peaks (~08 & ~18),
# a pre-dawn trough (~03–05) and moderate daytime/evening shoulders.
_TIDAL_24H: tuple[float, ...] = (
    0.35, 0.25, 0.18, 0.14, 0.12, 0.18,  # 00-05 trough
    0.45, 1.10, 2.90, 2.30, 1.20, 0.95,  # 06-11 morning peak @08
    0.85, 0.90, 1.05, 1.25, 1.80, 2.80,  # 12-17 evening ramp
    3.00, 2.10, 1.30, 0.80, 0.55, 0.42,  # 18-23 evening peak @18
)


def tidal_curve(scale: float = 1.0) -> list[float]:
    """Return the deterministic 24h relative-demand curve (hour 0..23)."""
    return [round(v * scale, 4) for v in _TIDAL_24H]


def _active_dies(demand: float, cfg: TidalConfig) -> int:
    """Dies needed to serve ``demand`` (nominal 1.0 == full fleet at red-line)."""
    if demand <= 0:
        return 0
    frac = min(demand / cfg.nominal_capacity, 1.0)  # over-nominal → capped (throttle)
    return max(0, min(cfg.n_dies, math.ceil(frac * cfg.n_dies - 1e-9)))


def simulate_fleet_day(cfg: TidalConfig | None = None, curve: list[float] | None = None) -> dict:
    """Simulate 24h power / utilization / annotation co-tenancy and TCO summary."""
    cfg = cfg or TidalConfig()
    load = curve if curve is not None else tidal_curve()
    hourly: list[dict] = []
    total_energy_kwh = 0.0
    total_demand = 0.0
    total_capacity = 0.0
    trough_hours: list[int] = []
    annotation_hbm_gib_hours = 0.0
    transitions = 0
    prev_active = None

    for hour, demand in enumerate(load):
        active = _active_dies(demand, cfg)
        idle = cfg.n_dies - active
        power_kw = active * cfg.active_power_kw_per_die + idle * cfg.idle_power_kw_per_die
        energy_kwh = power_kw * 1.0  # one hour
        total_energy_kwh += energy_kwh
        # demand beyond nominal capacity -> throttled (served at capacity)
        served = min(demand, cfg.nominal_capacity)
        total_demand += served
        total_capacity += cfg.nominal_capacity if cfg.nominal_capacity > 0 else 0.0
        util = served / 1.0 if cfg.nominal_capacity > 0 else 0.0  # per-fleet-of-capacity unit
        util_frac = (active / cfg.n_dies) if cfg.n_dies else 0.0
        throttled = demand > cfg.nominal_capacity
        is_trough = demand <= cfg.trough_threshold
        freed_hbm = idle * cfg.hbm_per_die_gib if is_trough else 0.0
        annotation_jobs = int(freed_hbm // cfg.annotation_hbm_per_job_gib) if cfg.annotation_hbm_per_job_gib > 0 else 0
        if is_trough:
            trough_hours.append(hour)
            annotation_hbm_gib_hours += freed_hbm
        if prev_active is not None and prev_active != active:
            transitions += 1
        prev_active = active
        hourly.append(
            {
                "hour": hour,
                "demand": round(demand, 4),
                "active_dies": active,
                "idle_dies": idle,
                "power_kw": round(power_kw, 4),
                "energy_kwh": round(energy_kwh, 4),
                "utilization_pct": round(util_frac * 100.0, 2),
                "throttled": throttled,
                "trough": is_trough,
                "annotation_jobs": annotation_jobs,
                "freed_hbm_gib": round(freed_hbm, 2),
            }
        )

    peak_demand = max(load) if load else 0.0
    avg_util = (sum(h["utilization_pct"] for h in hourly) / len(hourly)) if hourly else 0.0
    peak_util = max((h["utilization_pct"] for h in hourly), default=0.0)
    energy_cost = total_energy_kwh * cfg.energy_price_per_kwh
    amortized = cfg.amortized_cost_per_hour * len(load)
    sleep_penalty = transitions * cfg.lifecycle_penalty
    tco = energy_cost + amortized + sleep_penalty
    # TCO index: cost per unit of served demand (lower is better)
    tco_index = tco / total_demand if total_demand > 0 else 0.0

    return {
        "config": {
            "n_dies": cfg.n_dies,
            "hbm_per_die_gib": cfg.hbm_per_die_gib,
            "nominal_capacity": cfg.nominal_capacity,
        },
        "curve": load,
        "hourly": hourly,
        "summary": {
            "peak_demand": round(peak_demand, 4),
            "daily_energy_kwh": round(total_energy_kwh, 4),
            "energy_cost": round(energy_cost, 4),
            "amortized_cost": round(amortized, 4),
            "sleep_penalty": round(sleep_penalty, 4),
            "tco": round(tco, 4),
            "tco_index_per_demand_unit": round(tco_index, 4),
            "avg_utilization_pct": round(avg_util, 2),
            "peak_utilization_pct": round(peak_util, 2),
            "trough_hours": trough_hours,
            "annotation_hbm_gib_hours": round(annotation_hbm_gib_hours, 2),
            "sleep_transitions": transitions,
        },
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Auto-B2 24h tidal TCO/utilization model (zero-NPU)")
    ap.add_argument("--dies", type=int, default=16)
    ap.add_argument("--hbm-per-die", type=float, default=64.0)
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args(argv)
    res = simulate_fleet_day(TidalConfig(n_dies=a.dies, hbm_per_die_gib=a.hbm_per_die))
    if a.json:
        print(json.dumps(res, indent=2))
    else:
        s = res["summary"]
        print(
            f"24h tidal: peak={s['peak_demand']}x energy={s['daily_energy_kwh']}kWh "
            f"avg_util={s['avg_utilization_pct']}% trough_hours={s['trough_hours']} "
            f"annotation_HBM_GiB·h={s['annotation_hbm_gib_hours']} tco_index={s['tco_index_per_demand_unit']}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
