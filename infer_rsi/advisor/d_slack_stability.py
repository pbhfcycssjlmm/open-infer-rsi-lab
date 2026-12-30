# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Two-level adaptive D_slack stability numeric verifier (deterministic, zero-NPU).

The PD router uses a **two-level** decode affinity slack:

  * a *wide default* ``d_slack`` (e.g. 8) that tolerates load skew without
    thrashing affinity, plus
  * an **EWMA TPOT closed loop** that widens/narrows the effective slack to keep
    decode TPOT near target under transients.

This module numerically verifies the loop stays **bounded and convergent** under
three non-stationary workloads:

  * ``step_surge``     — a sudden demand step (heavy-tailed burst) then release
  * ``periodic_tide``  — sinusoidal demand (rush-hour tide)
  * ``zipf_spike``     — a short high-concentration spike

Metrics per run: ``max_queue`` / ``max_tpot`` / ``max_overshoot`` (vs target) /
``recovery_steps`` (steps to return within ``+5%`` of target after the transient
ends) / ``lyapunov_drift_mean`` (mean of ``V_{k+1}-V_k`` with ``V=(tpot-target)^2``)
/ ``bounded`` (finite queue + slack within ``[min,max]``). The adaptive loop is
compared against a *fixed* ``d_slack`` baseline so the improvement is explicit.

Pure standard library, fully deterministic (no RNG).
"""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import dataclass
from typing import Callable


@dataclass(frozen=True)
class SlackConfig:
    target_tpot_ms: float = 35.0
    alpha: float = 0.30          # EWMA smoothing for TPOT
    slack_min: int = 4
    slack_max: int = 32
    slack_default: int = 8       # wide default (fixed baseline uses this)
    tpot_cap_ratio: float = 3.0  # bound: tpot must stay < cap_ratio * target
    recovery_band: float = 1.05  # within +5% of target = recovered


def simulate(
    signal: list[float],
    *,
    cfg: SlackConfig | None = None,
    adaptive: bool = True,
) -> dict:
    """Two-level EWMA loop (adaptive) vs fixed baseline over a demand signal.

    Plant (per step): ``backlog += demand``; up to ``slack`` slot-units are served
    per step (slack = concurrent decode affinity slots); ``TPOT = target *
    (1 + backlog/slack)``. A demand above ``slack`` accumulates backlog and grows
    TPOT; the adaptive loop widens slack (up to ``slack_max``) to drain it.
    """
    cfg = cfg or SlackConfig()
    ewma = cfg.target_tpot_ms
    slack = cfg.slack_default
    backlog = 0.0
    tpot_trace: list[float] = []
    slack_trace: list[int] = []
    queue_trace: list[float] = []
    for demand in signal:
        backlog += demand
        served = min(backlog, float(slack))
        backlog -= served
        per_slot = backlog / float(slack)
        tpot = cfg.target_tpot_ms * (1.0 + per_slot)
        queue_trace.append(backlog)
        tpot_trace.append(tpot)
        slack_trace.append(slack)
        if adaptive:
            ewma = cfg.alpha * tpot + (1.0 - cfg.alpha) * ewma
            if ewma > cfg.target_tpot_ms * 1.02:
                slack = min(cfg.slack_max, slack + 1)
            elif ewma < cfg.target_tpot_ms * 0.80:
                slack = max(cfg.slack_min, slack - 1)
    return _metrics(tpot_trace, slack_trace, queue_trace, cfg, final_slack=slack)


def _metrics(tpot: list[float], slack: list[int], queue: list[float], cfg: SlackConfig, *, final_slack: int) -> dict:
    n = len(tpot)
    max_tpot = max(tpot) if tpot else 0.0
    max_overshoot = max((t - cfg.target_tpot_ms for t in tpot), default=0.0)
    max_queue = max(queue) if queue else 0.0
    final_backlog = queue[-1] if queue else 0.0
    # Lyapunov drift on V=(tpot-target)^2
    v = [(t - cfg.target_tpot_ms) ** 2 for t in tpot]
    drift = [v[i + 1] - v[i] for i in range(len(v) - 1)]
    drift_mean = sum(drift) / len(drift) if drift else 0.0
    # recovery: steps from the peak TPOT to the first subsequent step back within band.
    band = cfg.target_tpot_ms * cfg.recovery_band
    peak_i = max(range(n), key=lambda i: tpot[i]) if n else 0
    recovery = -1
    for j in range(peak_i, n):
        if tpot[j] <= band:
            recovery = j - peak_i
            break
    recovered = recovery >= 0
    # Bounded / stable: backlog drains back to ~zero by end and stays finite.
    bounded = (
        math.isfinite(max_queue)
        and math.isfinite(max_tpot)
        and final_backlog <= max(1.0, float(final_slack))
        and all(cfg.slack_min <= s <= cfg.slack_max for s in slack)
    )
    return {
        "steps": n,
        "max_tpot_ms": round(max_tpot, 4),
        "max_overshoot_ms": round(max_overshoot, 4),
        "max_queue": round(max_queue, 4),
        "final_backlog": round(final_backlog, 4),
        "recovered": recovered,
        "recovery_steps": recovery,
        "lyapunov_drift_mean": round(drift_mean, 6),
        "slack_min_seen": min(slack) if slack else None,
        "slack_max_seen": max(slack) if slack else None,
        "bounded": bounded,
    }


def _cmp(adaptive: dict, fixed: dict) -> dict:
    def rec_key(m: dict) -> int:
        return m["recovery_steps"] if m["recovered"] else 10**9

    return {
        "adaptive_bounded": adaptive["bounded"],
        "fixed_bounded": fixed["bounded"],
        "overshoot_reduction_ms": round(fixed["max_overshoot_ms"] - adaptive["max_overshoot_ms"], 4),
        "recovery_improvement_steps": (
            rec_key(fixed) - rec_key(adaptive) if adaptive["recovered"] and fixed["recovered"] else (1 if adaptive["recovered"] and not fixed["recovered"] else 0)
        ),
        "adaptive_better_or_equal": (
            adaptive["max_overshoot_ms"] <= fixed["max_overshoot_ms"] + 1e-9
            and rec_key(adaptive) <= rec_key(fixed)
            and (adaptive["bounded"] or not fixed["bounded"])
        ),
    }


def workload_step_surge(steps: int = 120, pre: float = 8.0, surge: float = 24.0, onset: int = 40, length: int = 30) -> list[float]:
    return [surge if onset <= i < onset + length else pre for i in range(steps)]


def workload_periodic_tide(steps: int = 160, base: float = 8.0, amp: float = 7.0, period: int = 40) -> list[float]:
    return [base + amp * math.sin(2.0 * math.pi * i / period) for i in range(steps)]


def workload_zipf_spike(steps: int = 120, pre: float = 8.0, spike: float = 28.0, at: int = 60, length: int = 8) -> list[float]:
    return [spike if at <= i < at + length else pre for i in range(steps)]


_WORKLOADS: dict[str, Callable[[], list[float]]] = {
    "step_surge": workload_step_surge,
    "periodic_tide": workload_periodic_tide,
    "zipf_spike": workload_zipf_spike,
}


def evaluate_d_slack_stability(
    cfg: SlackConfig | None = None,
    workloads: dict[str, Callable[[], list[float]]] | None = None,
) -> dict:
    """Compare adaptive (two-level EWMA) vs fixed D_slack across all non-stationary workloads."""
    cfg = cfg or SlackConfig()
    workloads = workloads or _WORKLOADS
    out: dict = {"target_tpot_ms": cfg.target_tpot_ms, "workloads": {}}
    all_bounded = True
    all_better = True
    for name, gen in workloads.items():
        sig = gen()
        adaptive = simulate(sig, cfg=cfg, adaptive=True)
        fixed = simulate(sig, cfg=cfg, adaptive=False)
        cmp = _cmp(adaptive, fixed)
        all_bounded = all_bounded and adaptive["bounded"]
        all_better = all_better and cmp["adaptive_better_or_equal"]
        out["workloads"][name] = {"adaptive": adaptive, "fixed": fixed, "compare": cmp}
    out["summary"] = {
        "all_adaptive_bounded": all_bounded,
        "all_adaptive_better_or_equal": all_better,
    }
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Two-level adaptive D_slack stability verifier (zero-NPU)")
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args(argv)
    res = evaluate_d_slack_stability()
    if a.json:
        print(json.dumps(res, indent=2))
    else:
        for name, r in res["workloads"].items():
            a_m, f_m, c = r["adaptive"], r["fixed"], r["compare"]
            print(
                f"{name:14s} adaptive[bounded={a_m['bounded']} overshoot={a_m['max_overshoot_ms']:.1f} "
                f"recovery={a_m['recovery_steps']}] fixed[overshoot={f_m['max_overshoot_ms']:.1f} "
                f"recovery={f_m['recovery_steps']}] {c}"
            )
        print("SUMMARY", res["summary"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
