# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Dual-Wall (KV HBM x TPOT SLA) Pareto & Full Hardware Sizing Advisor.

Computes:
1. Effective max concurrency `C_eff = min(C_max_kv, C_max_sla)` across 4K-128K
   contexts, quantifying exact concurrency & throughput gains from HBM savings
   such as O30B v3 (-0.804 GB/die), O34 v2 (-1.27 GB/die), and O31-V2 (-1.90 GB/die).
2. End-to-end infrastructure sizing: NPU die count & P:D ratio, host CPU vCPUs,
   host DRAM (including 53 GiB/die level=1 sleep & KV/GDN checkpoint offload),
   RDMA fabric bandwidth, and NVMe SSD tiered cache requirements.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from typing import Any

# Empirical Atlas A3 910C Qwen4-35B-A3B constants (aligned with certified 320vcpu measurements).
DEFAULT_BASE_KV_POOL_GB = 25.4  # ~988K tokens on 64 GiB die at gmu=0.90
DEFAULT_KV_BYTES_PER_TOKEN = 27_000.0  # ~26.4 KiB/token effective KV+GDN footprint
DEFAULT_SLEEP_PIN_GIB_PER_DIE = 53.0
DEFAULT_BASE_TPOT_MS = 10.6
DEFAULT_TPOT_SLOPE_PER_SEQ = 0.062  # ms/seq around c=1..96 on TP=1 Qwen4


@dataclass
class DualWallParetoPoint:
    label: str
    context_tokens: int
    kv_pool_gb: float
    hbm_saved_gb: float
    c_max_kv: int
    c_max_sla: int
    c_effective: int
    bottleneck_wall: str  # kv_memory_wall | tpot_sla_wall
    est_tpot_ms_at_ceff: float
    tok_s_per_user: float
    est_tok_s_per_die: float
    sla_capacity_label: str = ""
    delta_c_vs_base: int = 0
    delta_tok_s_pct: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def evaluate_dual_wall_kv_pareto(
    *,
    context_tokens: int = 24576,
    tpot_slo_ms: float = 30.0,
    base_kv_pool_gb: float = DEFAULT_BASE_KV_POOL_GB,
    kv_bytes_per_token: float = DEFAULT_KV_BYTES_PER_TOKEN,
    base_tpot_ms: float = DEFAULT_BASE_TPOT_MS,
    tpot_slope_ms_per_seq: float = DEFAULT_TPOT_SLOPE_PER_SEQ,
    presets: list[tuple[str, float, float]] | None = None,
) -> dict[str, Any]:
    """Evaluate C_eff = min(C_max_kv, C_max_sla) across baseline and HBM-saving packs.

    Each preset tuple is `(label, hbm_saved_gb, extra_tpot_overhead_ms)`.
    """
    if presets is None:
        presets = [
            ("Baseline (Arm1+O32)", 0.0, 0.0),
            ("+O30B v3 (All-Lang Lossless)", 0.804, 0.20),
            ("+O30B v3 + O34 v2 (32K/49K)", 2.074, 0.25),
        ]
    ctx = max(int(context_tokens), 512)
    req_kv_gb = (ctx * kv_bytes_per_token) / (1024.0 ** 3)
    rows: list[DualWallParetoPoint] = []

    for label, saved_gb, extra_ms in presets:
        kv_pool = max(base_kv_pool_gb + saved_gb, 1.0)
        c_max_kv = max(1, int(math.floor(kv_pool / max(req_kv_gb, 1e-6))))
        headroom_ms = max(0.0, tpot_slo_ms - (base_tpot_ms + extra_ms) - 0.03 * (ctx / 1024.0))
        c_max_sla = max(1, int(math.floor(1.0 + headroom_ms / max(tpot_slope_ms_per_seq, 1e-4))))
        c_eff = min(c_max_kv, c_max_sla)
        wall = "kv_memory_wall" if c_max_kv < c_max_sla else "tpot_sla_wall"
        tpot_at_c = round(base_tpot_ms + extra_ms + 0.03 * (ctx / 1024.0) + tpot_slope_ms_per_seq * max(c_eff - 1, 0), 2)
        tok_s_user = round(1000.0 / max(tpot_at_c, 1.0), 1)
        tok_s = round((c_eff * 1000.0) / max(tpot_at_c, 1.0), 1)
        rows.append(
            DualWallParetoPoint(
                label=label,
                context_tokens=ctx,
                kv_pool_gb=round(kv_pool, 3),
                hbm_saved_gb=round(saved_gb, 3),
                c_max_kv=c_max_kv,
                c_max_sla=c_max_sla,
                c_effective=c_eff,
                bottleneck_wall=wall,
                est_tpot_ms_at_ceff=tpot_at_c,
                tok_s_per_user=tok_s_user,
                est_tok_s_per_die=tok_s,
                sla_capacity_label=f"{c_eff} 同时服务用户/卡 @ {tok_s_user} tokens/s/user",
            )
        )

    base = rows[0]
    for r in rows[1:]:
        r.delta_c_vs_base = r.c_effective - base.c_effective
        r.delta_tok_s_pct = round(100.0 * (r.est_tok_s_per_die - base.est_tok_s_per_die) / max(base.est_tok_s_per_die, 1.0), 2)

    # Crossover context where C_max_kv == C_max_sla for baseline
    crossover_ctx = int((base_kv_pool_gb * (1024.0 ** 3)) / max(base.c_max_sla * kv_bytes_per_token, 1.0))
    return {
        "context_tokens": ctx,
        "tpot_slo_ms": tpot_slo_ms,
        "req_kv_gb_per_seq": round(req_kv_gb, 4),
        "kv_wall_crossover_context_tokens": crossover_ctx,
        "recommendation": (
            "KV memory wall dominates: enable O30B v3 (+ O34 v2 if domain-calibrated) to expand max 0-preempt concurrency & throughput."
            if base.bottleneck_wall == "kv_memory_wall"
            else "TPOT/compute SLA wall dominates: prioritize low-TPOT stack (Arm1+O32); HBM pruning is optional."
        ),
        "points": [r.to_dict() for r in rows],
    }


def diagnose_hardware_requirements(
    *,
    target_qps: float = 16.0,
    context_tokens: int = 24576,
    output_tokens: int = 256,
    tpot_slo_ms: float = 30.0,
    apc_hit_rate: float = 0.80,
    num_tenants: int = 120,
    avg_think_time_s: float = 10.0,
    enable_sleep_elasticity: bool = True,
    is_hybrid_gdn: bool = True,
    hbm_opt_saved_gb: float = 2.074,
) -> dict[str, Any]:
    """Diagnose end-to-end NPU, Host CPU, Host DRAM, RDMA, and NVMe SSD sizing."""
    dw = evaluate_dual_wall_kv_pareto(context_tokens=context_tokens, tpot_slo_ms=tpot_slo_ms)
    best_pt = dw["points"][-1] if hbm_opt_saved_gb > 0 else dw["points"][0]
    d_tok_s = max(float(best_pt["est_tok_s_per_die"]), 100.0)
    req_out_tok_s = max(target_qps * output_tokens, 1.0)
    d_dies = max(1, math.ceil((req_out_tok_s / d_tok_s) * 1.15))

    uncached_in_tok_s = max(target_qps * context_tokens * max(1.0 - apc_hit_rate, 0.05), 1.0)
    p_tok_s_per_die = 15500.0 if context_tokens <= 32768 else 11500.0
    p_dies = max(1, math.ceil((uncached_in_tok_s / p_tok_s_per_die) * 1.2))
    total_dies = p_dies + d_dies

    # Host CPU & DRAM sizing
    rec_vcpus = 320 if total_dies >= 8 else 192
    sleep_dram_gib = total_dies * DEFAULT_SLEEP_PIN_GIB_PER_DIE if enable_sleep_elasticity else 0.0
    suspended_sessions = max(num_tenants, int(math.ceil(target_qps * avg_think_time_s)))
    per_sess_kv_gib = (context_tokens * DEFAULT_KV_BYTES_PER_TOKEN) / (1024.0 ** 3)
    gdn_ckpt_mult = 1.18 if is_hybrid_gdn else 1.0
    offload_pool_gib = round(suspended_sessions * per_sess_kv_gib * gdn_ckpt_mult, 1)
    host_dram_gib = int(math.ceil(128.0 + sleep_dram_gib + min(offload_pool_gib, 512.0)))

    # RDMA & NVMe SSD tiered cache diagnosis
    kv_xfer_gb_s = round(target_qps * per_sess_kv_gib * gdn_ckpt_mult, 2)
    need_nvme_tier = offload_pool_gib > (total_dies * (DEFAULT_BASE_KV_POOL_GB + hbm_opt_saved_gb))
    nvme_ssd_gib = int(math.ceil(offload_pool_gib * 2.0)) if need_nvme_tier else 0

    warnings: list[str] = []
    if enable_sleep_elasticity and host_dram_gib > 1024:
        warnings.append(f"Full-cluster level=1 sleep needs ~{int(sleep_dram_gib)} GiB host DRAM; stagger standby count if host DRAM < {host_dram_gib} GiB.")
    if is_hybrid_gdn and avg_think_time_s >= 5.0:
        warnings.append("Hybrid Attention+GDN with multi-turn think-time requires turn-boundary GDN checkpointing + recovery-obligation admission guard to prevent HBM<->DRAM/SSD thrashing.")

    return {
        "workload": {
            "target_qps": target_qps,
            "context_tokens": context_tokens,
            "output_tokens": output_tokens,
            "tpot_slo_ms": tpot_slo_ms,
            "apc_hit_rate": apc_hit_rate,
            "num_tenants": num_tenants,
            "avg_think_time_s": avg_think_time_s,
            "is_hybrid_gdn": is_hybrid_gdn,
        },
        "recommended_hardware": {
            "npu_total_dies": total_dies,
            "pd_topology": f"{p_dies}P+{d_dies}D",
            "host_vcpus_min": rec_vcpus,
            "host_dram_gib_min": host_dram_gib,
            "sleep_pin_dram_gib": round(sleep_dram_gib, 1),
            "rdma_fabric_gb_s_min": max(25.0, round(kv_xfer_gb_s * 2.5, 1)),
            "nvme_ssd_kv_tier_required": need_nvme_tier,
            "nvme_ssd_kv_tier_gib": nvme_ssd_gib,
        },
        "dual_wall_analysis": dw,
        "offload_working_set_gib": offload_pool_gib,
        "warnings": warnings,
    }
