# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Hardware-calibrated Atlas A3 PD vs Hybrid Pareto predictor (zero-NPU)."""

from __future__ import annotations

from dataclasses import dataclass

from ascend_vllm.devtools.advisor.schema import ParetoPoint

_KV_STATE_MIB_PER_TOKEN = 0.112
_HANDSHAKE_MS = 3.5
_SLA_ITL_P99_MS = 200.0
_SLA_TTFT_P95_MS = 3000.0
_SLA_TPOT_MS = 35.0


@dataclass(frozen=True)
class TopologySpec:
    name: str
    mode: str
    dies_per_group: int
    p_dies: int
    d_dies: int
    p_tp: int
    base_tpot_ms: float
    decode_cap_per_die: float
    prefill_tok_s_per_die: float
    note: str
    p_pp: int = 1
    mtp_tokens: int = 1


TOPOLOGIES: dict[str, TopologySpec] = {
    "hybrid_dp2": TopologySpec("hybrid_dp2", "hybrid", 2, 2, 2, 1, 11.23, 295.0, 14200.0, "2-die DP2xTP1+EP2"),
    "pd_1p1d_mtp2_ep0": TopologySpec("pd_1p1d_mtp2_ep0", "pd", 2, 1, 1, 1, 9.93, 530.0, 17400.0, "2-die 1P+1D MTP=2", mtp_tokens=2),
    "pd_2p2d_sn_mtp2_ep0": TopologySpec("pd_2p2d_sn_mtp2_ep0", "pd", 4, 2, 2, 1, 10.06, 565.0, 17400.0, "4-die Shared-Nothing 2P+2D", mtp_tokens=2),
    "pd_3p1d_4die_mtp2_ep0": TopologySpec("pd_3p1d_4die_mtp2_ep0", "pd", 4, 3, 1, 1, 10.05, 550.0, 17400.0, "4-die 3P+1D Crown V23.1", mtp_tokens=2),
    "pd_6p2d_8die_mtp2_ep0": TopologySpec("pd_6p2d_8die_mtp2_ep0", "pd", 8, 6, 2, 1, 10.17, 565.0, 17400.0, "8-die Shared-Nothing 6P+2D", mtp_tokens=2),
    "pd_5p3d_8die_035_bf16": TopologySpec("pd_5p3d_8die_035_bf16", "pd", 8, 5, 3, 1, 10.10, 1891.0, 17400.0, "8-die 0.35.0 Dual-APC BF16 SSM 5P+3D", mtp_tokens=2),
    "pd_4p4d_8die_035_bf16": TopologySpec("pd_4p4d_8die_035_bf16", "pd", 8, 4, 4, 1, 10.10, 1782.0, 17400.0, "8-die 0.35.0 Dual-APC BF16 SSM 4P+4D", mtp_tokens=2),
}


@dataclass(frozen=True)
class StateAsymmetricTopologyAdvice:
    """Atlas A3 vLLM 0.35.0+ State-Asymmetric PD topology recommendation."""

    regime: str
    total_dies: int
    p_dies: int
    d_dies: int
    topology_label: str
    apc_hit_rate: float
    dual_side_apc: bool
    bf16_ssm: bool
    mamba_block_size: int
    recommended_mbt: int
    estimated_rdma_mb: float
    rdma_reduction_pct: float
    expected_suite2_qps_8die: float
    expected_tok_s_per_die: float
    guardrails: tuple[str, ...]

    def to_dict(self) -> dict[str, object]:
        return {
            "regime": self.regime,
            "total_dies": self.total_dies,
            "p_dies": self.p_dies,
            "d_dies": self.d_dies,
            "topology_label": self.topology_label,
            "apc_hit_rate": self.apc_hit_rate,
            "dual_side_apc": self.dual_side_apc,
            "bf16_ssm": self.bf16_ssm,
            "mamba_block_size": self.mamba_block_size,
            "recommended_mbt": self.recommended_mbt,
            "estimated_rdma_mb": self.estimated_rdma_mb,
            "rdma_reduction_pct": self.rdma_reduction_pct,
            "expected_suite2_qps_8die": self.expected_suite2_qps_8die,
            "expected_tok_s_per_die": self.expected_tok_s_per_die,
            "guardrails": list(self.guardrails),
        }


def estimate_kv_transfer_ms(context_tokens: int, fabric_bw_gb_s: float = 65.5) -> float:
    """Estimate Mooncake Fabric D2D KV+state transfer latency in milliseconds."""
    gb = (context_tokens * _KV_STATE_MIB_PER_TOKEN) / 1024.0
    return round(_HANDSHAKE_MS + (gb / max(fabric_bw_gb_s, 1.0)) * 1000.0, 2)


def predict_pd_point(
    topo_name: str,
    *,
    context_tokens: int,
    concurrency: int,
    fabric_bw_gb_s: float = 65.5,
) -> ParetoPoint:
    """Predict TTFT P95, TPOT, ITL P99, per-die throughput, and SLA pass."""
    if topo_name not in TOPOLOGIES:
        raise KeyError(f"Unknown topology {topo_name!r}; known: {sorted(TOPOLOGIES)}")
    spec = TOPOLOGIES[topo_name]
    ctx_k = context_tokens / 1000.0
    out_tok = 256.0 if context_tokens <= 4096 else 128.0
    c_per_d = concurrency / max(spec.d_dies, 1)
    c_per_p = concurrency / max(spec.p_dies, 1)
    kv_xfer_ms = 0.0
    if spec.mode == "hybrid":
        prefill_ms = 230.0 + 70.0 * ctx_k
        ttft_p95 = prefill_ms * (1.0 + 0.14 * min(c_per_p, 8.0)) + (260.0 * min(c_per_p - 0.5, 2.0) if c_per_p > 0.5 else 0.0)
        chunk_pen = 0.0 if concurrency == 1 else (0.95 * c_per_d * (0.25 + 0.35 * ctx_k) + (18.0 if ctx_k >= 7.5 and c_per_d >= 1.5 else 0.0))
        tpot = spec.base_tpot_ms * (1.0 + 0.08 * max(c_per_d - 0.5, 0.0)) + chunk_pen
        itl_p99 = 21.5 + 0.7 * ctx_k if c_per_d <= 0.5 else 158.0 + 9.0 * min(c_per_d, 6.0) + 17.0 * min(ctx_k, 6.0)
        eff_dies = spec.dies_per_group
    else:
        kv_xfer_ms = estimate_kv_transfer_ms(context_tokens, fabric_bw_gb_s)
        pp_oh = 48.0 * max(spec.p_pp - 1, 0)
        prefill_ms = 90.0 + (1000.0 * context_tokens / spec.prefill_tok_s_per_die) * (1.0 / (0.85 + 0.15 * min(spec.p_tp, 2))) + pp_oh
        ttft_p95 = prefill_ms * (1.0 + 0.34 * max(c_per_p - 1.0, 0.0) * (1.0 + 0.08 * ctx_k)) + kv_xfer_ms
        tpot_slope = 0.050 if spec.mtp_tokens >= 2 else 0.042
        tpot = spec.base_tpot_ms * (1.0 + tpot_slope * max(c_per_d - 1.0, 0.0)) + 0.04 * ctx_k
        itl_p99 = tpot * (2.35 + 0.008 * min(c_per_d, 16.0)) + 1.0
        eff_dies = spec.d_dies

    req_s = concurrency / (0.85 * ttft_p95 / 1000.0 + out_tok * tpot / 1000.0)
    cap_per_die = spec.decode_cap_per_die * (0.90 if context_tokens <= 4096 else 0.65)
    group_tok_s = min(req_s * out_tok, eff_dies * cap_per_die)
    tok_s_die = group_tok_s / spec.dies_per_group
    sla_ok = itl_p99 < _SLA_ITL_P99_MS and ttft_p95 <= _SLA_TTFT_P95_MS and tpot <= _SLA_TPOT_MS
    return ParetoPoint(
        topology=spec.name,
        mode=spec.mode,
        dies_per_group=spec.dies_per_group,
        context_tokens=context_tokens,
        concurrency=concurrency,
        ttft_p95_ms=round(ttft_p95, 2),
        tpot_ms=round(tpot, 2),
        itl_p99_ms=round(itl_p99, 2),
        kv_transfer_ms=kv_xfer_ms,
        group_tok_s=round(group_tok_s, 2),
        tok_s_per_die=round(tok_s_die, 2),
        sla_pass=sla_ok,
        note=spec.note,
    )


def recommend_pd_topology(*, context_tokens: int, concurrency: int) -> list[ParetoPoint]:
    """Rank all registered topologies by SLA pass then per-die goodput."""
    pts = [predict_pd_point(name, context_tokens=context_tokens, concurrency=concurrency) for name in TOPOLOGIES]
    pts.sort(key=lambda p: (not p.sla_pass, -p.tok_s_per_die))
    return pts


def recommend_state_asymmetric_topology(
    *,
    total_dies: int = 8,
    apc_hit_rate: float = 0.0,
    context_tokens: int = 16384,
    dual_side_apc: bool = True,
    bf16_ssm: bool = True,
) -> StateAsymmetricTopologyAdvice:
    """Recommend P:D die split from empirical Atlas A3 State-Asymmetric phase boundaries.

    Grounded in same-8-die Atlas A3 vLLM 0.35.0 measurements (O9B/O10B/O11):
      - Regime I  (apc_hit < 0.62 or no dual-APC): Prefill-bound -> ~3:1 (6P+2D)
      - Regime II (0.62 <= apc_hit < 0.76):        Warm multi-turn -> ~5:3 (5P+3D)
      - Regime III (apc_hit >= 0.76):              High-reuse agentic -> 1:1 (4P+4D)
    """
    if total_dies < 2:
        raise ValueError(f"total_dies must be >= 2, got {total_dies}")
    if not (0.0 <= apc_hit_rate <= 1.0):
        raise ValueError(f"apc_hit_rate must be in [0.0, 1.0], got {apc_hit_rate}")

    effective_hit = apc_hit_rate if dual_side_apc else 0.0
    if effective_hit < 0.62:
        regime = "regime_1_cold_prefill_bound"
        d_frac = 0.25
        exp_qps, exp_tput = 19.0, 230.53
    elif effective_hit < 0.76:
        regime = "regime_2_warm_multiturn"
        d_frac = 0.375
        exp_qps, exp_tput = 31.0, 275.88
    else:
        regime = "regime_3_high_reuse_agentic"
        d_frac = 0.50
        exp_qps, exp_tput = 35.0, 305.35

    d_dies = max(1, min(total_dies - 1, int(round(total_dies * d_frac))))
    p_dies = total_dies - d_dies

    mamba_block = 640 if bf16_ssm else 1152
    recommended_mbt = (8960 // mamba_block) * mamba_block if bf16_ssm else (9216 // mamba_block) * mamba_block

    # Calibrated 16K Mooncake RDMA transfer bytes: 493.3 MB cold -> 91.8 MB FP32 dual-APC -> 48.99 MB BF16 dual-APC
    ctx_scale = max(context_tokens, 1024) / 16384.0
    cold_mb = 493.3 * ctx_scale
    if dual_side_apc and apc_hit_rate >= 0.50:
        hit_mb = 48.99 if bf16_ssm else 91.80
        est_mb = round(cold_mb * (1.0 - apc_hit_rate) + hit_mb * apc_hit_rate, 2)
    else:
        est_mb = round(cold_mb, 2)
    red_pct = round(max(0.0, (1.0 - est_mb / max(cold_mb, 1e-6)) * 100.0), 1)

    guardrails = [
        "Set VLLM_KV_CACHE_LAYOUT=BLHNC on both Prefill and Decode (prevents Mooncake NHD crash).",
        f"Align --max-num-batched-tokens={recommended_mbt} to k * {mamba_block} (MALLM-E009).",
        "Set ACLNN_CACHE_LIMIT=2048 MALLOC_ARENA_MAX=4 MALLOC_TRIM_THRESHOLD_=131072.",
        "Enable post-capture static-kernel freeze (MALLM-E012) when using enable_static_kernel=true + MTP.",
        "Mount persistent /workspace/static_kernel_compile_outputs across Decode nodes (~3.4x faster boot).",
    ]
    return StateAsymmetricTopologyAdvice(
        regime=regime,
        total_dies=total_dies,
        p_dies=p_dies,
        d_dies=d_dies,
        topology_label=f"{p_dies}P+{d_dies}D",
        apc_hit_rate=round(apc_hit_rate, 4),
        dual_side_apc=dual_side_apc,
        bf16_ssm=bf16_ssm,
        mamba_block_size=mamba_block,
        recommended_mbt=recommended_mbt,
        estimated_rdma_mb=est_mb,
        rdma_reduction_pct=red_pct,
        expected_suite2_qps_8die=exp_qps,
        expected_tok_s_per_die=exp_tput,
        guardrails=tuple(guardrails),
    )
