# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""Theil-Sen 95%-CI slope, TTE forecaster, Zero-Return gate, and optimal stopping rules."""

from __future__ import annotations

import math
from dataclasses import dataclass, field


@dataclass(frozen=True)
class MetricLimit:
    name: str
    limit: float
    unit: str
    idle_delta_tol: float


DEFAULT_LIMITS: dict[str, MetricLimit] = {
    "npu_hbm_max_mb": MetricLimit("npu_hbm_max_mb", 64000.0, "MB", 64.0),
    "host_rss_mb": MetricLimit("host_rss_mb", 65536.0, "MB", 128.0),
    "open_fds": MetricLimit("open_fds", 65536.0, "fds", 8.0),
    "kv_cache_usage_pct": MetricLimit("kv_cache_usage_pct", 95.0, "%", 0.5),
    "tmp_shm_files": MetricLimit("tmp_shm_files", 10000.0, "files", 4.0),
    "itl_p99_ms": MetricLimit("itl_p99_ms", 50.0, "ms", 5.0),
}


def build_scaled_limits(
    num_pids: int,
    base_limits: dict[str, MetricLimit] | None = None,
) -> dict[str, MetricLimit]:
    """Scale multi-process RSS/FD limits linearly with watched PID count."""
    lim = dict(base_limits or DEFAULT_LIMITS)
    n = max(1, int(num_pids))
    if n > 1:
        rss = lim["host_rss_mb"]
        lim["host_rss_mb"] = MetricLimit(
            rss.name, max(rss.limit, 12288.0 * n), rss.unit, max(rss.idle_delta_tol, 64.0 * n),
        )
        fds = lim["open_fds"]
        lim["open_fds"] = MetricLimit(
            fds.name, fds.limit, fds.unit, max(fds.idle_delta_tol, 4.0 * n),
        )
    return lim


@dataclass
class SlopeForecast:
    metric: str
    unit: str
    n_samples: int
    latest: float
    limit: float
    slope_per_hour: float
    slope_upper95_per_hour: float
    tte_hours_upper95: float | None
    leak_detected: bool
    raw_slope_per_hour: float | None = None
    raw_slope_upper95_per_hour: float | None = None
    raw_tte_hours_upper95: float | None = None
    warmup_trim_samples: int = 0
    steady_net_rise: float | None = None


def theil_sen_slope_ci95(times_s: list[float], values: list[float]) -> tuple[float, float]:
    """Return (median_slope_per_hour, upper_95_ci_slope_per_hour) via Theil-Sen."""
    n = min(len(times_s), len(values))
    if n < 2:
        return 0.0, 0.0
    slopes_hr = [
        (values[j] - values[i]) / (times_s[j] - times_s[i]) * 3600.0
        for i in range(n)
        for j in range(i + 1, n)
        if (times_s[j] - times_s[i]) > 1e-6
    ]
    if not slopes_hr:
        return 0.0, 0.0
    slopes_hr.sort()
    m = len(slopes_hr)
    med = slopes_hr[m // 2] if (m % 2 == 1) else 0.5 * (slopes_hr[m // 2 - 1] + slopes_hr[m // 2])
    if n < 4:
        return med, slopes_hr[-1]
    var_s = n * (n - 1) * (2 * n + 5) / 18.0
    c_alpha = 1.96 * math.sqrt(var_s)
    hi_idx = min(m - 1, max(0, int(math.ceil(0.5 * (m + c_alpha))) - 1))
    return med, slopes_hr[hi_idx]


def forecast_metric_tte(
    metric: str,
    times_s: list[float],
    values: list[float],
    limit_cfg: MetricLimit,
    min_tte_hours: float = 168.0,
    warmup_trim_frac: float = 0.2,
) -> SlopeForecast:
    latest = float(values[-1]) if values else 0.0
    headroom = limit_cfg.limit - latest
    n = len(values)
    raw_slope, raw_upper95 = theil_sen_slope_ci95(times_s, values)
    if headroom <= 0.0:
        raw_tte: float | None = 0.0
    elif raw_upper95 > 1e-6:
        raw_tte = headroom / raw_upper95
    else:
        raw_tte = None

    decelerating = cold_start_step = False
    warmup_cut = max(1, int(n * warmup_trim_frac)) if (n >= 7 and warmup_trim_frac > 0.0) else 0
    if n >= 4:
        deltas = [values[i] - values[i - 1] for i in range(1, n)]
        if deltas[0] > 0.0 and deltas[-1] >= 0.0 and deltas[-1] < 0.65 * deltas[0] and deltas[-1] < deltas[-2]:
            decelerating = True
        head_end = max(1, warmup_cut) if warmup_cut > 0 else 1
        tail_deltas = deltas[head_end:] if len(deltas) > head_end else deltas[1:]
        tail_sorted = sorted(tail_deltas)
        med_tail = tail_sorted[len(tail_sorted) // 2]
        if max(deltas[:head_end]) > max(16.0, 2.0 * max(1.0, med_tail)):
            cold_start_step = True
    eval_times, eval_values = times_s, values
    trimmed = 0
    if n >= 7 and (decelerating or cold_start_step):
        cut = max(warmup_cut, n // 2) if decelerating else max(1, warmup_cut)
        eval_times, eval_values = times_s[cut:], values[cut:]
        trimmed = cut
    elif n >= 4 and headroom > 0.0:
        tail_vals = values[1:]
        if (max(tail_vals) - min(tail_vals)) <= 0.5 * limit_cfg.idle_delta_tol:
            tail_slope, tail_u95 = theil_sen_slope_ci95(times_s[1:], tail_vals)
            tail_tte = (headroom / tail_u95) if tail_u95 > 1e-6 else None
            if tail_slope <= 1e-6 or tail_tte is None or tail_tte >= min_tte_hours:
                eval_times, eval_values = times_s[1:], tail_vals
                trimmed = 1
    steady_net_rise = (eval_values[-1] - eval_values[0]) if len(eval_values) >= 2 else 0.0
    quant_noise = len(eval_values) >= 2 and steady_net_rise <= min(8.0, 0.25 * limit_cfg.idle_delta_tol)
    slope, upper95 = theil_sen_slope_ci95(eval_times, eval_values)
    if headroom <= 0.0:
        tte: float | None = 0.0
        leak = True
    elif upper95 > 1e-6:
        tte = headroom / upper95
        min_n = 7 if decelerating else 4
        latest_safe = False
        if decelerating and n >= 7:
            dt_last = max(times_s[-1] - times_s[-2], 1e-6)
            last_slope_hr = (values[-1] - values[-2]) / dt_last * 3600.0
            latest_safe = last_slope_hr <= 1e-6 or (headroom / last_slope_hr) >= min_tte_hours
        leak = (
            n >= min_n and not quant_noise and not latest_safe
            and ((slope > 1e-6 and tte < min_tte_hours) or (tte < min_tte_hours * 0.25))
        )
    else:
        tte = None
        leak = False
    return SlopeForecast(
        metric=metric, unit=limit_cfg.unit, n_samples=n, latest=round(latest, 4),
        limit=limit_cfg.limit, slope_per_hour=round(slope, 4),
        slope_upper95_per_hour=round(upper95, 4),
        tte_hours_upper95=None if tte is None else round(tte, 2), leak_detected=leak,
        raw_slope_per_hour=round(raw_slope, 4),
        raw_slope_upper95_per_hour=round(raw_upper95, 4),
        raw_tte_hours_upper95=None if raw_tte is None else round(raw_tte, 2),
        warmup_trim_samples=trimmed,
        steady_net_rise=round(steady_net_rise, 4),
    )


def min_requests_poisson(target_err_rate: float = 1e-4, confidence: float = 0.95) -> int:
    """Rule-of-3 generalization: N_min = ceil(-ln(1 - conf) / p_max)."""
    if not (0.0 < target_err_rate < 1.0):
        raise ValueError("target_err_rate must be in (0, 1)")
    if not (0.0 < confidence < 1.0):
        raise ValueError("confidence must be in (0, 1)")
    return int(math.ceil(-math.log(1.0 - confidence) / target_err_rate))


def check_plateau(values: list[float], window: int = 3, max_rel_drift: float = 0.01) -> bool:
    if len(values) < window:
        return False
    tail = values[-window:]
    mean_v = sum(tail) / len(tail)
    denom = max(abs(mean_v), 1.0)
    return (max(tail) - min(tail)) / denom <= max_rel_drift


@dataclass
class IdleSnapshot:
    timestamp_s: float
    pulse_idx: int
    npu_hbm_max_mb: float
    npu_temp_max_c: float
    host_rss_mb: float
    open_fds: int
    kv_cache_usage_pct: float
    free_kv_blocks: float | None
    recompute_events: float
    tmp_shm_files: int
    golden_text: str | None = None
    golden_ok: bool = True
    per_pid_rss_mb: dict[str, float] = field(default_factory=dict)


def check_zero_return(
    baseline: IdleSnapshot,
    current: IdleSnapshot,
    limits: dict[str, MetricLimit] | None = None,
    history: list[IdleSnapshot] | None = None,
    *,
    apc_enabled: bool = False,
    warmup_trim_frac: float = 0.2,
) -> tuple[bool, list[str]]:
    lim = limits or DEFAULT_LIMITS
    failures: list[str] = []
    if not current.golden_ok or (
        baseline.golden_text is not None
        and current.golden_text is not None
        and current.golden_text != baseline.golden_text
    ):
        failures.append("SILENT_STATE_ROT: golden T=0 probe output drifted from baseline")
    warmup_idx = (
        max(1, int(len(history) * warmup_trim_frac))
        if (history and len(history) >= 7 and warmup_trim_frac > 0.0)
        else 0
    )
    kv_ref_snap = (
        history[warmup_idx if warmup_idx > 0 else 1]
        if (apc_enabled and history and len(history) >= 4)
        else baseline
    )
    if kv_ref_snap.free_kv_blocks is not None and current.free_kv_blocks is not None:
        lost_blocks = kv_ref_snap.free_kv_blocks - current.free_kv_blocks
        if lost_blocks > 0.5:
            failures.append(f"KV_BLOCK_LEAK: lost {lost_blocks:.1f} free KV blocks at idle")
    for field_name in ("npu_hbm_max_mb", "host_rss_mb", "open_fds", "kv_cache_usage_pct", "tmp_shm_files"):
        tol = lim[field_name].idle_delta_tol
        cur_val = float(getattr(current, field_name))
        if field_name == "kv_cache_usage_pct" and apc_enabled and history and len(history) >= 4:
            ref_end = (warmup_idx + 1) if warmup_idx > 0 else 2
            ref_val = min(float(h.kv_cache_usage_pct) for h in history[1:ref_end])
            delta = cur_val - ref_val
        elif field_name == "npu_hbm_max_mb" and history and warmup_idx > 0:
            ref_val = float(history[warmup_idx].npu_hbm_max_mb)
            delta = cur_val - ref_val
        else:
            ref_val = float(getattr(baseline, field_name))
            delta = cur_val - ref_val
        if delta > tol:
            failures.append(
                f"ZERO_RETURN_FAIL({field_name}): idle delta +{delta:.2f} {lim[field_name].unit} > tol {tol:.2f}"
            )
    if history and len(history) >= 3:
        climb_fields = ("npu_hbm_max_mb", "host_rss_mb", "kv_cache_usage_pct") if apc_enabled else ("npu_hbm_max_mb", "host_rss_mb")
        for field_name in climb_fields:
            min_step = lim[field_name].idle_delta_tol if field_name == "kv_cache_usage_pct" else lim[field_name].idle_delta_tol / 8.0
            vals = [float(getattr(h, field_name)) for h in history[-3:]]
            if vals[1] - vals[0] >= min_step and vals[2] - vals[1] >= min_step:
                failures.append(
                    f"MONOTONIC_IDLE_CLIMB({field_name}): {vals[0]:.1f} -> {vals[1]:.1f} -> {vals[2]:.1f}"
                )
    return len(failures) == 0, failures


@dataclass
class SoakVerdict:
    status: str  # EARLY_STOP_PASS | CONTINUE | FAIL_FAST
    completed_requests: int
    min_requests_required: int
    error_count: int
    observed_qps: float
    predicted_total_soak_min: float | None
    predicted_remaining_min: float | None
    thermal_plateau: bool
    zero_return_pass: bool
    forecasts: list[SlopeForecast] = field(default_factory=list)
    reasons: list[str] = field(default_factory=list)
    mindstudio_forensic_hint: str | None = None


def evaluate_stopping_rule(
    idle_snaps: list[IdleSnapshot],
    completed_requests: int,
    error_count: int,
    elapsed_s: float,
    *,
    target_err_rate: float = 1e-4,
    confidence: float = 0.95,
    min_tte_hours: float = 168.0,
    min_pulses: int = 2,
    limits: dict[str, MetricLimit] | None = None,
    apc_enabled: bool = False,
    warmup_trim_frac: float = 0.2,
) -> SoakVerdict:
    lim = limits or DEFAULT_LIMITS
    n_min = min_requests_poisson(target_err_rate, confidence)
    qps = completed_requests / max(elapsed_s, 1e-3)
    pred_total_min = round(n_min / qps / 60.0, 2) if qps > 1e-6 else None
    pred_rem_min = round(max(0, n_min - completed_requests) / qps / 60.0, 2) if qps > 1e-6 else None

    reasons: list[str] = []
    if error_count > 0:
        reasons.append(f"NONZERO_ERRORS: {error_count} failed requests")
    zero_ok = True
    if len(idle_snaps) >= 2:
        zero_ok, zr_fails = check_zero_return(
            idle_snaps[0], idle_snaps[-1], lim, idle_snaps,
            apc_enabled=apc_enabled, warmup_trim_frac=warmup_trim_frac,
        )
        reasons.extend(zr_fails)

    times = [s.timestamp_s for s in idle_snaps]
    forecasts: list[SlopeForecast] = []
    for key in ("npu_hbm_max_mb", "host_rss_mb", "open_fds", "kv_cache_usage_pct", "tmp_shm_files"):
        vals = [float(getattr(s, key)) for s in idle_snaps]
        fc = forecast_metric_tte(
            key, times, vals, lim[key],
            min_tte_hours=min_tte_hours, warmup_trim_frac=warmup_trim_frac,
        )
        forecasts.append(fc)
        if fc.leak_detected:
            reasons.append(
                f"TTE_BREACH({key}): +{fc.slope_per_hour:.2f} {fc.unit}/h "
                f"(95% upper +{fc.slope_upper95_per_hour:.2f}, TTE={fc.tte_hours_upper95}h < {min_tte_hours}h)"
            )
    temps = [s.npu_temp_max_c for s in idle_snaps]
    thermal_ok = check_plateau(temps, window=3, max_rel_drift=0.02) if len(temps) >= 3 else False

    if reasons:
        extra = (
            " For Ascend C++ host RSS climb (Python tracemalloc <1%), bound CANN aclOpExecutor cache via "
            "ACLNN_CACHE_LIMIT=2048 MALLOC_ARENA_MAX=4 MALLOC_TRIM_THRESHOLD_=131072 (3-arm silicon sweet spot)."
            if any("host_rss_mb" in r for r in reasons)
            else ""
        )
        hint = (
            "Trigger MindStudio forensic capture: "
            "msmemscope --output=./memscope_out <serve_cmd> (load .db in MindStudio Insight Memory view) "
            "and enable msserviceprofiler (export kvcache.csv -> MindStudio Insight Serving view)." + extra
        )
        return SoakVerdict(
            status="FAIL_FAST", completed_requests=completed_requests, min_requests_required=n_min,
            error_count=error_count, observed_qps=round(qps, 3), predicted_total_soak_min=pred_total_min,
            predicted_remaining_min=pred_rem_min, thermal_plateau=thermal_ok, zero_return_pass=zero_ok,
            forecasts=forecasts, reasons=reasons, mindstudio_forensic_hint=hint,
        )
    if (len(idle_snaps) - 1 >= min_pulses) and (completed_requests >= n_min) and (thermal_ok or len(idle_snaps) >= 4):
        return SoakVerdict(
            status="EARLY_STOP_PASS", completed_requests=completed_requests, min_requests_required=n_min,
            error_count=0, observed_qps=round(qps, 3), predicted_total_soak_min=pred_total_min,
            predicted_remaining_min=0.0, thermal_plateau=thermal_ok, zero_return_pass=True,
            forecasts=forecasts, reasons=["ALL_GATES_CONVERGED"],
        )
    return SoakVerdict(
        status="CONTINUE", completed_requests=completed_requests, min_requests_required=n_min,
        error_count=0, observed_qps=round(qps, 3), predicted_total_soak_min=pred_total_min,
        predicted_remaining_min=pred_rem_min, thermal_plateau=thermal_ok, zero_return_pass=zero_ok,
        forecasts=forecasts, reasons=[],
    )
