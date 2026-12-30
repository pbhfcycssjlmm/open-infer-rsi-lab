"""Closed-Loop Hardware Utilization & Saturation Envelope Probe.

Eliminates manual trial-and-error concurrency sweeps (e.g. guessing c=32->96->128)
by uniting three interlocking stages:
  1. Analytical Roofline & Capacity Pre-Calculator (hardware x model x workload)
  2. Live Telemetry Saturation Monitor (NPU/GPU power, HBM, AICore/SM, KV cache, SLA)
  3. Closed-Loop AIMD / Binary-Search Feedback Controller to lock onto the exact
     SLA-compliant saturation knee (c*_knee) and maximum SLA concurrency (c*_sla_max).
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import math
import os
import re
import subprocess
import sys
import threading
import time
import urllib.request
from dataclasses import asdict, dataclass, field
from typing import Any, Callable

from infer_rsi.bench._common import percentile_or_zero


@dataclass(frozen=True)
class HardwareSpec:
    profile_id: str
    num_dies: int
    hbm_gb_per_die: float
    hbm_bw_gbps_per_die: float
    bf16_tflops_per_die: float
    tdp_w_per_die: float
    prefill_dies: int
    decode_dies: int
    mode: str = "disaggregated"  # "disaggregated" | "colocated"
    eta_bw: float = 0.52
    eta_compute: float = 0.38
    kv_headroom_frac: float = 0.85


@dataclass(frozen=True)
class ModelSpec:
    model_id: str
    total_params_b: float
    active_params_b: float
    weight_bytes_per_param: float = 1.15  # W8A8/FP8 mixed with BF16 norms/heads
    kv_bytes_per_token: int = 32768       # hybrid sparse full-attn KV bytes/tok
    recurrent_state_mb_per_req: float = 8.0


@dataclass(frozen=True)
class WorkloadSpec:
    mean_in_tokens: float = 4096.0
    mean_out_tokens: float = 256.0
    ttft_sla_ms: float = 2000.0
    tpot_sla_ms: float = 35.0
    prefix_hit_rate: float = 0.25
    target_sla_pass_rate: float = 0.88


HARDWARE_PRESETS: dict[str, HardwareSpec] = {
    "atlas_a5_950dt_8die_5p3d": HardwareSpec(
        profile_id="atlas_a5_950dt_8die_5p3d",
        num_dies=8,
        hbm_gb_per_die=144.0,
        hbm_bw_gbps_per_die=3120.0,
        bf16_tflops_per_die=640.0,
        tdp_w_per_die=750.0,
        prefill_dies=5,
        decode_dies=3,
        mode="disaggregated",
    ),
    "atlas_a5_950dt_8die_dp8": HardwareSpec(
        profile_id="atlas_a5_950dt_8die_dp8",
        num_dies=8,
        hbm_gb_per_die=144.0,
        hbm_bw_gbps_per_die=3120.0,
        bf16_tflops_per_die=640.0,
        tdp_w_per_die=750.0,
        prefill_dies=8,
        decode_dies=8,
        mode="colocated",
    ),
    "atlas_a3_910c_8die_5p3d": HardwareSpec(
        profile_id="atlas_a3_910c_8die_5p3d",
        num_dies=8,
        hbm_gb_per_die=64.0,
        hbm_bw_gbps_per_die=1600.0,
        bf16_tflops_per_die=376.0,
        tdp_w_per_die=175.0,  # Atlas A3 dual-die NPU module (~350W per 2-die module => 175W/die)
        prefill_dies=5,
        decode_dies=3,
        mode="disaggregated",
    ),
    "atlas_a3_910c_8die_dp8": HardwareSpec(
        profile_id="atlas_a3_910c_8die_dp8",
        num_dies=8,
        hbm_gb_per_die=64.0,
        hbm_bw_gbps_per_die=1600.0,
        bf16_tflops_per_die=376.0,
        tdp_w_per_die=175.0,
        prefill_dies=8,
        decode_dies=8,
        mode="colocated",
    ),
    "nvidia_h800_141g_8die_5p3d": HardwareSpec(
        profile_id="nvidia_h800_141g_8die_5p3d",
        num_dies=8,
        hbm_gb_per_die=141.0,
        hbm_bw_gbps_per_die=4800.0,
        bf16_tflops_per_die=989.0,
        tdp_w_per_die=700.0,
        prefill_dies=5,
        decode_dies=3,
        mode="disaggregated",
    ),
    "nvidia_h800_141g_8die_dp8": HardwareSpec(
        profile_id="nvidia_h800_141g_8die_dp8",
        num_dies=8,
        hbm_gb_per_die=141.0,
        hbm_bw_gbps_per_die=4800.0,
        bf16_tflops_per_die=989.0,
        tdp_w_per_die=700.0,
        prefill_dies=8,
        decode_dies=8,
        mode="colocated",
    ),
    "nvidia_h800_141g_4die_2p2d": HardwareSpec(
        profile_id="nvidia_h800_141g_4die_2p2d",
        num_dies=4,
        hbm_gb_per_die=141.0,
        hbm_bw_gbps_per_die=4800.0,
        bf16_tflops_per_die=989.0,
        tdp_w_per_die=700.0,
        prefill_dies=2,
        decode_dies=2,
        mode="disaggregated",
    ),
}

MODEL_PRESETS: dict[str, ModelSpec] = {
    "qwen4_35b_a3b": ModelSpec(
        model_id="qwen4_35b_a3b",
        total_params_b=35.0,
        active_params_b=3.0,
        weight_bytes_per_param=1.15,
        kv_bytes_per_token=32768,
        recurrent_state_mb_per_req=8.0,
    ),
    "dsv4_552b_a37b": ModelSpec(
        model_id="dsv4_552b_a37b",
        total_params_b=552.0,
        active_params_b=37.0,
        weight_bytes_per_param=1.05,
        kv_bytes_per_token=70272,
        recurrent_state_mb_per_req=0.0,
    ),
}

WORKLOAD_PRESETS: dict[str, WorkloadSpec] = {
    "cc_bench_v2_composite": WorkloadSpec(
        mean_in_tokens=5600.0,   # weighted mean across 8 CC-Bench v2 subdatasets incl. 12-16K RAG/mixed/tidal + ViT tokens
        mean_out_tokens=224.0,
        ttft_sla_ms=2000.0,
        tpot_sla_ms=35.0,
        prefix_hit_rate=0.22,
        target_sla_pass_rate=0.86,
    ),
    "short_chat_online": WorkloadSpec(
        mean_in_tokens=320.0,
        mean_out_tokens=128.0,
        ttft_sla_ms=800.0,
        tpot_sla_ms=35.0,
        prefix_hit_rate=0.0,
        target_sla_pass_rate=0.92,
    ),
    "longctx_rag_16k": WorkloadSpec(
        mean_in_tokens=14000.0,
        mean_out_tokens=256.0,
        ttft_sla_ms=3000.0,
        tpot_sla_ms=35.0,
        prefix_hit_rate=0.45,
        target_sla_pass_rate=0.90,
    ),
}


def _round_to_dies(val: float, num_dies: int, min_per_die: int = 2) -> int:
    d = max(1, int(num_dies))
    per_die = max(min_per_die, int(round(val / d)))
    return per_die * d


# ---------------------------------------------------------------------------
# Stage 1: Analytical Roofline & Capacity Pre-Calculator
# ---------------------------------------------------------------------------
def precompute_capacity_envelope(
    hw: HardwareSpec,
    model: ModelSpec,
    wl: WorkloadSpec,
) -> dict[str, Any]:
    """Analytically estimate KV, decode-BW, and prefill-compute concurrency caps."""
    if hw.num_dies <= 0:
        raise ValueError("num_dies must be positive")
    total_ctx = max(64.0, wl.mean_in_tokens + wl.mean_out_tokens)
    weight_gb_per_die = model.total_params_b * model.weight_bytes_per_param
    if hw.mode == "disaggregated":
        p_dies = max(1, hw.prefill_dies)
        d_dies = max(1, hw.decode_dies)
    else:
        p_dies = hw.num_dies
        d_dies = hw.num_dies

    # 1) KV-Memory Ceiling (active sequences across decode pool)
    usable_kv_gb_per_die = max(
        4.0, hw.hbm_gb_per_die * hw.kv_headroom_frac - weight_gb_per_die
    )
    kv_gb_per_req = (
        (total_ctx * model.kv_bytes_per_token) / (1024.0 ** 3)
        + model.recurrent_state_mb_per_req / 1024.0
    )
    c_kv_max = (d_dies * usable_kv_gb_per_die) / max(1e-6, kv_gb_per_req)

    # 2) Decode Bandwidth Ceiling (at 75% of TPOT SLA budget for P95 headroom)
    tpot_budget_s = max(1e-4, (wl.tpot_sla_ms * 0.75) / 1000.0)
    eff_bw_gbps = hw.hbm_bw_gbps_per_die * hw.eta_bw
    active_w_gb = model.active_params_b * model.weight_bytes_per_param
    kv_read_gb_per_req = (total_ctx * model.kv_bytes_per_token) / (1024.0 ** 3)
    rem_bw_gb_per_step = max(0.1, eff_bw_gbps * tpot_budget_s - active_w_gb)
    c_decode_max = d_dies * (rem_bw_gb_per_step / max(1e-6, kv_read_gb_per_req))

    # 3) Prefill Compute Ceiling (Little's Law with queueing utilization rho=0.78)
    eff_tflops = hw.bf16_tflops_per_die * hw.eta_compute
    prefill_tok_s_per_die = (eff_tflops * 1e12) / max(1.0, 2.0 * model.active_params_b * 1e9)
    cold_in_tok = max(64.0, wl.mean_in_tokens * (1.0 - wl.prefix_hit_rate))
    qps_prefill_cap = p_dies * (prefill_tok_s_per_die / cold_in_tok) * 0.78
    # Mean residence time = TTFT_budget*0.45 + decode_tokens * tpot_sla*0.35
    est_service_s = (wl.ttft_sla_ms * 0.45 + wl.mean_out_tokens * wl.tpot_sla_ms * 0.35) / 1000.0
    c_prefill_max = qps_prefill_cap * max(0.5, est_service_s)

    # Colocation HoL derating: prefill chunks stall decode batches
    coloc_factor = 0.28 if hw.mode == "colocated" else 1.0
    caps = {
        "kv_memory": round(c_kv_max * coloc_factor, 1),
        "decode_bw": round(c_decode_max * coloc_factor, 1),
        "prefill_compute": round(c_prefill_max * coloc_factor, 1),
    }
    bottleneck = min(caps, key=lambda k: caps[k])
    c_theo = max(float(hw.num_dies * 2), caps[bottleneck])

    # Bracket aligned to multiples of num_dies so per-die load is exact integer
    c_low = _round_to_dies(c_theo * 0.35, hw.num_dies, min_per_die=2)
    c_knee_est = _round_to_dies(c_theo * 0.75, hw.num_dies, min_per_die=4)
    c_high = _round_to_dies(c_theo * 1.05, hw.num_dies, min_per_die=6)
    if c_knee_est <= c_low:
        c_knee_est = c_low + hw.num_dies * 2
    if c_high <= c_knee_est:
        c_high = c_knee_est + hw.num_dies * 2

    return {
        "hardware_profile": hw.profile_id,
        "model_id": model.model_id,
        "mode": hw.mode,
        "num_dies": hw.num_dies,
        "cluster_tdp_w": round(hw.num_dies * hw.tdp_w_per_die, 1),
        "ceilings": caps,
        "bottleneck_factor": bottleneck,
        "c_theoretical_max": round(c_theo, 1),
        "recommended_bracket": {
            "c_low": c_low,
            "c_knee_est": c_knee_est,
            "c_high": c_high,
            "per_die": [c_low // hw.num_dies, c_knee_est // hw.num_dies, c_high // hw.num_dies],
        },
    }


# ---------------------------------------------------------------------------
# Stage 2: Live Telemetry Saturation Monitor & Regime Classifier
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class TelemetryPoint:
    concurrency: int
    num_dies: int
    sla_pass_rate: float
    goodput_per_die: float
    ttft_p95_ms: float
    tpot_p95_ms: float
    ttft_sla_ms: float
    tpot_sla_ms: float
    avg_power_w: float
    cluster_tdp_w: float
    aicore_or_sm_util_pct: float | None = None
    hbm_util_pct: float | None = None
    kv_cache_usage_pct: float | None = None
    waiting_queue_mean: float | None = None
    errors: int = 0

    @property
    def power_util_pct(self) -> float:
        if self.cluster_tdp_w <= 0 or self.avg_power_w <= 0:
            return 0.0
        return round(min(100.0, 100.0 * self.avg_power_w / self.cluster_tdp_w), 1)


def classify_saturation_regime(
    pt: TelemetryPoint,
    prev: TelemetryPoint | None = None,
    *,
    target_sla: float = 0.88,
    min_marginal_gain: float = 0.05,
) -> dict[str, Any]:
    """Classify a single telemetry sample into UNDER_UTILIZED / KNEE_OPTIMAL / OVERLOADED."""
    ttft_ratio = pt.ttft_p95_ms / max(1.0, pt.ttft_sla_ms)
    tpot_ratio = pt.tpot_p95_ms / max(1.0, pt.tpot_sla_ms)
    pwr_u = pt.power_util_pct
    hw_u = max(
        pwr_u,
        pt.aicore_or_sm_util_pct or 0.0,
        pt.hbm_util_pct or 0.0,
        pt.kv_cache_usage_pct or 0.0,
    )
    marginal_gain: float | None = None
    if prev is not None and pt.concurrency > prev.concurrency and prev.goodput_per_die > 1e-6:
        dc_frac = (pt.concurrency - prev.concurrency) / float(prev.concurrency)
        dg_frac = (pt.goodput_per_die - prev.goodput_per_die) / prev.goodput_per_die
        marginal_gain = round(dg_frac / max(1e-6, dc_frac), 3)

    # Identify dominant physical bottleneck
    if pt.errors > 0:
        bottleneck = "ERROR_OR_OOM"
    elif (pt.kv_cache_usage_pct or 0.0) >= 88.0:
        bottleneck = "KV_MEMORY_BOUND"
    elif tpot_ratio >= 0.90 and tpot_ratio >= ttft_ratio:
        bottleneck = "DECODE_TPOT_BOUND"
    elif ttft_ratio >= 0.90:
        bottleneck = "PREFILL_TTFT_BOUND"
    elif pwr_u >= 82.0:
        bottleneck = "POWER_THERMAL_BOUND"
    else:
        bottleneck = "HEALTHY_HEADROOM"

    # Classify operating regime
    if pt.errors > 0 or pt.sla_pass_rate < (target_sla - 0.12):
        regime = "OVERLOADED"
    elif (
        (target_sla - 0.12) <= pt.sla_pass_rate <= min(0.96, target_sla + 0.06)
        and (hw_u >= 72.0 or ttft_ratio >= 0.80 or tpot_ratio >= 0.75)
    ):
        regime = "KNEE_OPTIMAL"
    elif marginal_gain is not None and marginal_gain < min_marginal_gain and pt.sla_pass_rate < 0.95:
        regime = "KNEE_OPTIMAL"
    elif hw_u >= 82.0 and pt.sla_pass_rate >= (target_sla - 0.12):
        regime = "KNEE_OPTIMAL"
    else:
        regime = "UNDER_UTILIZED"

    return {
        "concurrency": pt.concurrency,
        "concurrency_per_die": round(pt.concurrency / max(1, pt.num_dies), 2),
        "regime": regime,
        "bottleneck": bottleneck,
        "sla_pass_rate": round(pt.sla_pass_rate, 4),
        "goodput_per_die": round(pt.goodput_per_die, 4),
        "power_util_pct": pwr_u,
        "max_hw_util_pct": round(hw_u, 1),
        "ttft_sla_ratio": round(ttft_ratio, 3),
        "tpot_sla_ratio": round(tpot_ratio, 3),
        "marginal_gain": marginal_gain,
        "errors": pt.errors,
    }


# ---------------------------------------------------------------------------
# Stage 3: Closed-Loop AIMD / Binary-Search Saturation Knee Finder
# ---------------------------------------------------------------------------
class ClosedLoopSaturationController:
    """Feedback loop that converges onto c*_sla_max and c*_knee in <= 6 probes."""

    def __init__(
        self,
        envelope: dict[str, Any],
        *,
        target_sla: float = 0.88,
        max_steps: int = 6,
        tighten_gap_per_die: int = 2,
    ) -> None:
        self.envelope = envelope
        self.num_dies = int(envelope["num_dies"])
        self.target_sla = float(target_sla)
        self.max_steps = max(2, int(max_steps))
        self.tighten_gap_per_die = max(1, int(tighten_gap_per_die))
        self.history: list[dict[str, Any]] = []
        self.points: list[TelemetryPoint] = []
        self._lo_ok: int = 0
        self._hi_over: int | None = None
        self._best_knee: dict[str, Any] | None = None

    def initial_concurrency(self) -> int:
        return int(self.envelope["recommended_bracket"]["c_knee_est"])

    def record_and_next(self, pt: TelemetryPoint) -> tuple[dict[str, Any], int | None]:
        prev = self.points[-1] if self.points else None
        verdict = classify_saturation_regime(pt, prev, target_sla=self.target_sla)
        self.points.append(pt)
        self.history.append(verdict)

        c = pt.concurrency
        if pt.errors == 0 and pt.sla_pass_rate >= self.target_sla:
            self._lo_ok = max(self._lo_ok, c)
        if verdict["regime"] == "OVERLOADED":
            self._hi_over = c if self._hi_over is None else min(self._hi_over, c)
        if verdict["regime"] == "KNEE_OPTIMAL":
            if self._best_knee is None or pt.goodput_per_die >= self._best_knee["goodput_per_die"]:
                self._best_knee = verdict

        if len(self.points) >= self.max_steps:
            return verdict, None

        seen = {p.concurrency for p in self.points}
        if verdict["regime"] == "KNEE_OPTIMAL":
            # Confirm upper boundary once if we haven't probed above c yet
            if self._hi_over is None and len(self.points) < self.max_steps:
                nxt = _round_to_dies(c * 1.33, self.num_dies, min_per_die=2)
                if nxt == c:
                    nxt = c + self.num_dies * 2
                if nxt not in seen:
                    return verdict, nxt
            # Tighten (lo_ok, hi_over) bracket until gap <= tighten_gap_per_die req/die
            if self._hi_over is not None and (self._hi_over - max(self._lo_ok, c)) > self.num_dies * self.tighten_gap_per_die:
                mid = _round_to_dies((max(self._lo_ok, c) + self._hi_over) / 2.0, self.num_dies, min_per_die=2)
                if mid not in seen and max(self._lo_ok, c) < mid < self._hi_over:
                    return verdict, mid
            return verdict, None

        if verdict["regime"] == "UNDER_UTILIZED":
            if self._hi_over is not None:
                mid = _round_to_dies((max(self._lo_ok, c) + self._hi_over) / 2.0, self.num_dies)
                if mid not in seen and c < mid < self._hi_over:
                    return verdict, mid
                return verdict, None
            nxt = _round_to_dies(c * 1.5, self.num_dies, min_per_die=2)
            if nxt <= c:
                nxt = c + self.num_dies * 2
            return verdict, (nxt if nxt not in seen else None)

        # OVERLOADED -> step down via binary search
        lo = self._lo_ok if self._lo_ok > 0 else max(self.num_dies * 2, c // 2)
        mid = _round_to_dies((lo + c) / 2.0, self.num_dies, min_per_die=2)
        if mid >= c:
            mid = max(self.num_dies * 2, c - self.num_dies * 2)
        if mid in seen or mid == c:
            return verdict, None
        return verdict, mid

    def summary(self) -> dict[str, Any]:
        valid = [h for h in self.history if h["errors"] == 0]
        sla_ok = [h for h in valid if h["sla_pass_rate"] >= self.target_sla]
        c_sla_max = max((h["concurrency"] for h in sla_ok), default=0)
        if self._best_knee is not None:
            rec = self._best_knee
        elif sla_ok:
            rec = max(sla_ok, key=lambda h: h["goodput_per_die"])
        elif valid:
            rec = max(valid, key=lambda h: h["sla_pass_rate"])
        else:
            rec = self.history[-1] if self.history else {"concurrency": self.initial_concurrency(), "bottleneck": "UNKNOWN"}

        c_rec = int(rec["concurrency"])
        per_die = max(1, c_rec // self.num_dies)
        peak_gp = max(valid, key=lambda h: h["goodput_per_die"]) if valid else rec
        c_goodput_peak = int(peak_gp["concurrency"])
        c_overload = int(self._hi_over) if self._hi_over is not None else None
        c_anchor = c_sla_max if c_sla_max > 0 else c_goodput_peak
        gap_pd = (
            round((c_overload - c_anchor) / self.num_dies, 2)
            if (c_overload is not None and c_anchor > 0 and c_overload > c_anchor)
            else None
        )
        ceiling_verified = bool(
            c_overload is not None and gap_pd is not None and gap_pd <= float(self.tighten_gap_per_die)
        )
        return {
            "schema_version": "1.1.0",
            "tool": "infer_rsi.bench.saturation_probe",
            "precompute": self.envelope,
            "target_sla": self.target_sla,
            "probes_executed": len(self.history),
            "c_sla_max": c_sla_max,
            "c_knee_recommended": c_rec,
            "concurrency_per_die_recommended": per_die,
            "dominant_bottleneck": rec.get("bottleneck", "UNKNOWN"),
            "recommended_ccv2_flags": f"--concurrency-per-die {per_die} --requests {max(64, c_rec * 2)} --warmup {max(16, c_rec // 2)}",
            "three_point_envelope": {
                "c_sla_sweetspot": c_rec,
                "c_sla_sweetspot_per_die": per_die,
                "c_goodput_peak": c_goodput_peak,
                "c_goodput_peak_per_die": max(1, c_goodput_peak // self.num_dies),
                "c_overload_ceiling": c_overload,
                "c_overload_ceiling_per_die": (c_overload // self.num_dies) if c_overload is not None else None,
                "bracket_gap_per_die": gap_pd,
                "ceiling_verified": ceiling_verified,
            },
            "probe_trace": self.history,
        }


def run_closed_loop_probe(
    hw: HardwareSpec,
    model: ModelSpec,
    wl: WorkloadSpec,
    probe_fn: Callable[[int], TelemetryPoint],
    *,
    max_steps: int = 6,
    tighten_gap_per_die: int = 2,
) -> dict[str, Any]:
    """Execute the full 3-stage Pre-Calc -> Live Telemetry -> Feedback loop."""
    env = precompute_capacity_envelope(hw, model, wl)
    ctrl = ClosedLoopSaturationController(
        env, target_sla=wl.target_sla_pass_rate, max_steps=max_steps, tighten_gap_per_die=tighten_gap_per_die
    )
    c: int | None = ctrl.initial_concurrency()
    while c is not None:
        pt = probe_fn(c)
        _, c = ctrl.record_and_next(pt)
    return ctrl.summary()


# ---------------------------------------------------------------------------
# Live Telemetry Helpers (NPU/GPU Power+Util + vLLM Prometheus /metrics)
# ---------------------------------------------------------------------------
def sample_vllm_metrics(metrics_url: str, timeout_s: float = 3.0) -> dict[str, float | None]:
    """Scrape vLLM /metrics for KV cache utilization and waiting queue depth."""
    out: dict[str, float | None] = {"kv_cache_usage_pct": None, "waiting_queue_mean": None}
    try:
        with urllib.request.urlopen(metrics_url, timeout=timeout_s) as resp:
            text = resp.read().decode("utf-8", errors="ignore")
        for line in text.splitlines():
            if line.startswith("#"):
                continue
            if "gpu_cache_usage_perc" in line or "kv_cache_usage_perc" in line:
                val = float(line.strip().split()[-1])
                out["kv_cache_usage_pct"] = round(val * 100.0 if val <= 1.0 else val, 2)
            elif "num_requests_waiting" in line:
                out["waiting_queue_mean"] = round(float(line.strip().split()[-1]), 2)
    except Exception:
        pass
    return out


def sample_hardware_telemetry(backend: str = "auto") -> dict[str, float | None]:
    """Sample live NPU (npu-smi) or GPU (nvidia-smi) power, compute & HBM util."""
    res: dict[str, float | None] = {
        "avg_power_w": None,
        "aicore_or_sm_util_pct": None,
        "hbm_util_pct": None,
    }
    if backend in ("auto", "nvidia"):
        try:
            proc = subprocess.run(
                [
                    "nvidia-smi",
                    "--query-gpu=power.draw,utilization.gpu,memory.used,memory.total",
                    "--format=csv,noheader,nounits",
                ],
                capture_output=True,
                text=True,
                timeout=3.0,
                check=False,
            )
            if proc.returncode == 0 and proc.stdout.strip():
                pwrs, utils, hbms = [], [], []
                for ln in proc.stdout.strip().splitlines():
                    parts = [p.strip() for p in ln.split(",")]
                    if len(parts) >= 4:
                        pwrs.append(float(parts[0]))
                        utils.append(float(parts[1]))
                        hbms.append(100.0 * float(parts[2]) / max(1.0, float(parts[3])))
                if pwrs:
                    res["avg_power_w"] = round(sum(pwrs), 1)
                    res["aicore_or_sm_util_pct"] = round(sum(utils) / len(utils), 1)
                    res["hbm_util_pct"] = round(sum(hbms) / len(hbms), 1)
                    return res
        except Exception:
            pass
    if backend in ("auto", "ascend"):
        try:
            proc = subprocess.run(
                ["npu-smi", "info"],
                capture_output=True,
                text=True,
                timeout=3.0,
                check=False,
            )
            if proc.returncode == 0 and proc.stdout.strip():
                try:
                    from infer_rsi.bench.v2 import parse_npu_smi_package_power
                    parsed = parse_npu_smi_package_power(proc.stdout)
                    if parsed and parsed.get("total_power_w", 0.0) > 0:
                        res["avg_power_w"] = round(float(parsed["total_power_w"]), 1)
                except Exception:
                    pass
                aics, hbms = [], []
                for ln in proc.stdout.splitlines():
                    if "|" not in ln:
                        continue
                    cols = [c.strip() for c in ln.split("|") if c.strip()]
                    if len(cols) >= 3 and "/" in cols[-1]:
                        try:
                            mem_tok = [t for t in cols[-1].split() if "/" in t]
                            if mem_tok:
                                used, tot = mem_tok[-1].split("/", 1)
                                if float(tot) > 0:
                                    hbms.append(100.0 * float(used) / float(tot))
                            num_toks = [t for t in cols[-1].split() if t.isdigit()]
                            if num_toks:
                                aics.append(float(num_toks[0]))
                        except Exception:
                            continue
                if aics:
                    res["aicore_or_sm_util_pct"] = round(sum(aics) / len(aics), 1)
                if hbms:
                    res["hbm_util_pct"] = round(sum(hbms) / len(hbms), 1)
        except Exception:
            pass
    return res


def _send_stream_probe(
    url: str,
    model_name: str,
    prompt_chars: int,
    max_tokens: int,
    *,
    prefix_tag: str = "",
    timeout_s: float = 90.0,
) -> tuple[float, float, int, bool]:
    """Send one streaming chat request and return (ttft_ms, tpot_ms, out_toks, ok)."""
    lead = f"[PROBE:{prefix_tag}] " if prefix_tag else ""
    filler = "Explain inference saturation across prefill and decode pools. "
    body_text = (lead + filler * max(1, (prompt_chars // len(filler)) + 1))[:prompt_chars]
    body = json.dumps(
        {
            "model": model_name,
            "messages": [{"role": "user", "content": body_text}],
            "max_tokens": max_tokens,
            "temperature": 0.0,
            "stream": True,
            "stream_options": {"include_usage": True},
            "chat_template_kwargs": {"enable_thinking": False},
        }
    ).encode("utf-8")
    req = urllib.request.Request(
        f"{url.rstrip('/')}/v1/chat/completions",
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.perf_counter()
    first_t: float | None = None
    chunks = 0
    comp_toks = 0
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            for raw_ln in resp:
                ln = raw_ln.decode("utf-8", errors="ignore").strip()
                if not ln.startswith("data:") or ln == "data: [DONE]":
                    continue
                payload = ln[5:].strip()
                try:
                    ev = json.loads(payload)
                except Exception:
                    ev = {}
                usage = ev.get("usage")
                if isinstance(usage, dict) and usage.get("completion_tokens"):
                    comp_toks = int(usage["completion_tokens"])
                choices = ev.get("choices") or []
                delta = choices[0].get("delta") if choices and isinstance(choices[0], dict) else None
                if isinstance(delta, dict) and (delta.get("content") or delta.get("reasoning_content")):
                    now = time.perf_counter()
                    if first_t is None:
                        first_t = now
                    chunks += 1
        t1 = time.perf_counter()
        eff_toks = max(comp_toks, chunks)
        if first_t is None or eff_toks == 0:
            return 0.0, 0.0, 0, False
        ttft_ms = (first_t - t0) * 1000.0
        tpot_ms = ((t1 - first_t) * 1000.0) / max(1, eff_toks - 1) if eff_toks > 1 else 0.0
        return ttft_ms, tpot_ms, eff_toks, True
    except Exception:
        return 0.0, 0.0, 0, False


def build_probe_wave_plan(
    n_reqs: int,
    wl: WorkloadSpec,
    *,
    probe_mode: str = "mixed",
    wave_salt: int = 0,
) -> list[tuple[int, int, float, str]]:
    """Return list of (prompt_chars, max_tokens, ttft_sla_ms, prefix_tag) for a probe wave.

    `mixed` interleaves 50% short interactive (512 tok), 25% long RAG (8192 tok), and
    25% heavy interference (12288 tok) so Prefill HoL contention is captured realistically.
    """
    n_shared = int(round(n_reqs * max(0.0, min(1.0, wl.prefix_hit_rate))))
    max_toks = max(32, min(256, int(wl.mean_out_tokens)))
    plan: list[tuple[int, int, float, str]] = []
    for i in range(n_reqs):
        tag = f"S-{wave_salt}" if i < n_shared else f"C-{wave_salt}-{i}"
        if probe_mode == "mixed":
            slot = i % 4
            if slot in (0, 2):
                p_chars, t_sla = int(512 * 3.5), wl.ttft_sla_ms * 0.75
            elif slot == 1:
                p_chars, t_sla = int(8192 * 3.5), wl.ttft_sla_ms * 1.25
            else:
                p_chars, t_sla = int(12288 * 3.5), wl.ttft_sla_ms * 1.75
        else:
            p_chars, t_sla = max(128, int(wl.mean_in_tokens * 3.5)), wl.ttft_sla_ms
        plan.append((p_chars, max_toks, t_sla, tag))
    return plan


def make_live_http_probe(
    url: str,
    model_name: str,
    hw: HardwareSpec,
    wl: WorkloadSpec,
    *,
    metrics_url: str = "",
    probe_requests: int = 32,
    hw_backend: str = "auto",
    probe_mode: str = "mixed",
) -> Callable[[int], TelemetryPoint]:
    """Create a live probe callable combining client SLA + NPU/GPU + /metrics telemetry."""

    def _probe(concurrency: int) -> TelemetryPoint:
        n_reqs = max(probe_requests, concurrency * 2)
        wave_salt = int(time.time() * 1000) % 1000000
        wave = build_probe_wave_plan(n_reqs, wl, probe_mode=probe_mode, wave_salt=wave_salt)
        t_start = time.perf_counter()
        ttfts: list[float] = []
        tpots: list[float] = []
        ok_sla = 0
        errs = 0
        stop_ev = threading.Event()
        hw_samples: list[dict[str, float | None]] = []
        eng_samples: list[dict[str, float | None]] = []

        def _bg_sampler() -> None:
            while not stop_ev.wait(1.0):
                hw_samples.append(sample_hardware_telemetry(hw_backend))
                if metrics_url:
                    eng_samples.append(sample_vllm_metrics(metrics_url))

        sampler = threading.Thread(target=_bg_sampler, daemon=True)
        sampler.start()
        try:
            with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as pool:
                fut_map = {
                    pool.submit(_send_stream_probe, url, model_name, pc, mt, prefix_tag=tag): t_sla
                    for (pc, mt, t_sla, tag) in wave
                }
                for fut in concurrent.futures.as_completed(fut_map):
                    req_ttft_sla = fut_map[fut]
                    ttft, tpot, _, ok = fut.result()
                    if not ok:
                        errs += 1
                        continue
                    ttfts.append(ttft)
                    tpots.append(tpot)
                    if ttft <= req_ttft_sla and tpot <= wl.tpot_sla_ms:
                        ok_sla += 1
        finally:
            stop_ev.set()
            sampler.join(timeout=2.0)
        if not hw_samples:
            hw_samples.append(sample_hardware_telemetry(hw_backend))
        if metrics_url and not eng_samples:
            eng_samples.append(sample_vllm_metrics(metrics_url))

        def _mean_key(rows: list[dict[str, float | None]], key: str) -> float | None:
            vals = [float(r[key]) for r in rows if r.get(key) is not None and float(r[key] or 0.0) > 0.0]
            return round(sum(vals) / len(vals), 2) if vals else None

        elapsed = max(0.1, time.perf_counter() - t_start)
        p95_ttft = percentile_or_zero(ttfts, 0.95) if ttfts else wl.ttft_sla_ms * 2.0
        p95_tpot = percentile_or_zero(tpots, 0.95) if tpots else wl.tpot_sla_ms * 2.0
        sla_rate = ok_sla / max(1, n_reqs)
        goodput_per_die = (ok_sla / elapsed) / max(1, hw.num_dies)
        return TelemetryPoint(
            concurrency=concurrency,
            num_dies=hw.num_dies,
            sla_pass_rate=sla_rate,
            goodput_per_die=goodput_per_die,
            ttft_p95_ms=round(p95_ttft, 2),
            tpot_p95_ms=round(p95_tpot, 2),
            ttft_sla_ms=wl.ttft_sla_ms,
            tpot_sla_ms=wl.tpot_sla_ms,
            avg_power_w=float(_mean_key(hw_samples, "avg_power_w") or 0.0),
            cluster_tdp_w=hw.num_dies * hw.tdp_w_per_die,
            aicore_or_sm_util_pct=_mean_key(hw_samples, "aicore_or_sm_util_pct"),
            hbm_util_pct=_mean_key(hw_samples, "hbm_util_pct"),
            kv_cache_usage_pct=_mean_key(eng_samples, "kv_cache_usage_pct"),
            waiting_queue_mean=_mean_key(eng_samples, "waiting_queue_mean"),
            errors=errs,
        )

    return _probe


def analyze_existing_sweep(
    hw: HardwareSpec,
    model: ModelSpec,
    wl: WorkloadSpec,
    points: list[TelemetryPoint],
) -> dict[str, Any]:
    """Retrospectively feed measured concurrency points through the 3-stage loop."""
    env = precompute_capacity_envelope(hw, model, wl)
    ctrl = ClosedLoopSaturationController(
        env, target_sla=wl.target_sla_pass_rate, max_steps=max(6, len(points))
    )
    for pt in sorted(points, key=lambda p: p.concurrency):
        ctrl.record_and_next(pt)
    return ctrl.summary()


def _main_impl(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="3-Stage Closed-Loop Saturation Envelope & Hardware Utilization Probe"
    )
    ap.add_argument("--hardware", default="atlas_a5_950dt_8die_5p3d", choices=sorted(HARDWARE_PRESETS))
    ap.add_argument("--model", default="qwen4_35b_a3b", choices=sorted(MODEL_PRESETS))
    ap.add_argument("--workload", default="cc_bench_v2_composite", choices=sorted(WORKLOAD_PRESETS))
    ap.add_argument("--mean-in", type=float, default=None)
    ap.add_argument("--mean-out", type=float, default=None)
    ap.add_argument("--ttft-sla-ms", type=float, default=None)
    ap.add_argument("--tpot-sla-ms", type=float, default=None)
    ap.add_argument("--prefix-hit", type=float, default=None)
    ap.add_argument("--target-sla", type=float, default=None)
    ap.add_argument("--url", default="", help="Optional live OpenAI-compatible endpoint URL for closed-loop probing")
    ap.add_argument("--model-name", default="qwen4-35b-a3b", help="Served model name for --url live probing")
    ap.add_argument("--metrics-url", default="", help="Optional Prometheus /metrics URL for KV cache & queue depth")
    ap.add_argument("--probe-requests", type=int, default=32, help="Min requests per closed-loop probe wave")
    ap.add_argument("--probe-mode", default="mixed", choices=["mixed", "uniform"], help="Wave mix: mixed (50% short / 25% 8K / 25% 12K) or uniform")
    ap.add_argument("--tighten-gap-per-die", type=int, default=2, help="Max allowed (c_overload - c_ok)/die gap before declaring ceiling verified")
    ap.add_argument("--max-steps", type=int, default=6, help="Max closed-loop probe steps")
    ap.add_argument("--from-scorecards", nargs="*", help="Optional CC-Bench v2 scorecard JSONs at different concurrencies")
    ap.add_argument("--output-json", default="")
    args = ap.parse_args(argv)

    hw = HARDWARE_PRESETS[args.hardware]
    model = MODEL_PRESETS[args.model]
    base_wl = WORKLOAD_PRESETS[args.workload]
    wl = WorkloadSpec(
        mean_in_tokens=base_wl.mean_in_tokens if args.mean_in is None else args.mean_in,
        mean_out_tokens=base_wl.mean_out_tokens if args.mean_out is None else args.mean_out,
        ttft_sla_ms=base_wl.ttft_sla_ms if args.ttft_sla_ms is None else args.ttft_sla_ms,
        tpot_sla_ms=base_wl.tpot_sla_ms if args.tpot_sla_ms is None else args.tpot_sla_ms,
        prefix_hit_rate=base_wl.prefix_hit_rate if args.prefix_hit is None else args.prefix_hit,
        target_sla_pass_rate=base_wl.target_sla_pass_rate if args.target_sla is None else args.target_sla,
    )
    if args.url:
        probe_fn = make_live_http_probe(
            args.url,
            args.model_name,
            hw,
            wl,
            metrics_url=args.metrics_url,
            probe_requests=args.probe_requests,
            probe_mode=args.probe_mode,
        )
        report = run_closed_loop_probe(
            hw, model, wl, probe_fn, max_steps=args.max_steps, tighten_gap_per_die=args.tighten_gap_per_die
        )
    elif args.from_scorecards:
        pts: list[TelemetryPoint] = []
        for sp in args.from_scorecards:
            c_override: int | None = None
            path_str = sp
            if "=" in sp and ":" in sp and sp.split(":", 1)[0].startswith("c="):
                c_override = int(sp.split(":", 1)[0].split("=", 1)[1])
                path_str = sp.split(":", 1)[1]
            raw = json.loads(open(path_str, encoding="utf-8").read())
            subs = raw.get("subdatasets", [])
            if not subs:
                continue
            meta = raw.get("meta") or {}
            c = c_override or int(meta.get("concurrency") or raw.get("concurrency") or 0)
            if not c and (meta.get("concurrency_per_die") or raw.get("concurrency_per_die")):
                c = int(meta.get("concurrency_per_die") or raw.get("concurrency_per_die")) * hw.num_dies
            if not c:
                ident = f"{path_str} {raw.get('entry_id', '')} {raw.get('stage_id', '')}"
                m = re.search(r"_c(\d+)(?:\b|_|\.)", ident)
                c = int(m.group(1)) if m else hw.num_dies * 4
            sla_avg = sum(s["measured"]["sla_pass_rate"] for s in subs) / len(subs)
            gpd_avg = sum(s["goodput_per_die"] for s in subs) / len(subs)
            ttft_avg = sum(s["measured"]["ttft_p95_ms"] for s in subs) / len(subs)
            tpot_avg = sum(s["measured"]["tpot_p95_ms"] for s in subs) / len(subs)
            pwr_avg = sum(s["measured"]["avg_power_w"] for s in subs) / len(subs)
            errs = sum(int(s["measured"].get("errors", 0)) for s in subs)
            pts.append(
                TelemetryPoint(
                    concurrency=c,
                    num_dies=hw.num_dies,
                    sla_pass_rate=sla_avg,
                    goodput_per_die=gpd_avg,
                    ttft_p95_ms=ttft_avg,
                    tpot_p95_ms=tpot_avg,
                    ttft_sla_ms=wl.ttft_sla_ms,
                    tpot_sla_ms=wl.tpot_sla_ms,
                    avg_power_w=pwr_avg,
                    cluster_tdp_w=hw.num_dies * hw.tdp_w_per_die,
                    errors=errs,
                )
            )
        report = analyze_existing_sweep(hw, model, wl, pts)
    else:
        report = {
            "schema_version": "1.0.0",
            "tool": "infer_rsi.bench.saturation_probe",
            "mode": "precompute_only",
            "precompute": precompute_capacity_envelope(hw, model, wl),
        }
    text = json.dumps(report, indent=2, ensure_ascii=False)
    if args.output_json:
        open(args.output_json, "w", encoding="utf-8").write(text + "\n")
    print(text)
    return 0


def main(argv: list[str] | None = None) -> int:
    if os.environ.get("INFER_RSI_PROFILE_LOG"):
        try:
            from infer_rsi.ops.tool_kb_profiler import profile_cli_main
            return profile_cli_main("saturation_probe", _main_impl, argv)
        except ImportError:
            pass
    return _main_impl(argv)


if __name__ == "__main__":
    raise SystemExit(main())
