# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unified Business-Goal Launch Profiles (`infer-rsi ops goal-profile`).

Eliminates manual flag cobbling: an Agent or platform selects ONE business goal
(`cloud_sla_agent`, `long_context_kv`, `tidal_elastic`, `max_throughput`) and
`infer-rsi` SDK outputs the complete, integrated stack bundle (engine flags, lossless
kernel env vars, `proxy_rs` V2.13 router config, Tier-2 `libdcmi.so` telemetry,
closed-loop `auto-calibrate` policy, and paired Technical/Commercial bench IDs).
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any


@dataclass(frozen=True)
class UnifiedGoalProfile:
    goal_id: str
    name_zh: str
    summary_zh: str
    recommended_topology: str
    tpot_slo_ms: float
    engine_flags: tuple[str, ...]
    env_vars: dict[str, str]
    router_flags: tuple[str, ...]
    telemetry_tiers: tuple[str, ...]
    auto_calibrate_enabled: bool
    live_dashboard_enabled: bool
    technical_benches: tuple[str, ...]
    commercial_benches: tuple[str, ...]


GOAL_PROFILES: dict[str, UnifiedGoalProfile] = {
    "cloud_sla_agent": UnifiedGoalProfile(
        goal_id="cloud_sla_agent",
        name_zh="多租户在线 Agent 云服务（30ms SLA 主力档）",
        summary_zh="兼顾最大同时服务用户数 × ≥33.3 tok/s/user、防爆单与高能效 M tok/MW",
        recommended_topology="8P+8D",
        tpot_slo_ms=30.0,
        engine_flags=(
            "--enable-prefix-caching",
            "--mamba-cache-mode=align",
            "--gpu-memory-utilization=0.90",
            "--additional-config={\"enable_npugraph_ex\":false}",
        ),
        env_vars={
            "ACLNN_CACHE_LIMIT": "2048",
            "MALLOC_ARENA_MAX": "4",
            "O27E_MTP_BUF_OUTSIDE_COMPILE": "1",
            "O27F_GDN_PREFILL_VFIRST_FALSE": "1",
            "O28_QSA_META_TRITON": "1",
            "O29A_FUSED_SHARED_GATE": "1",
            "O30A_MTP_LMHEAD_W8A8_NZ": "1",
            "O31_PREFILL_MTP_ATTN_ONLY": "1",
        },
        router_flags=(
            "--scheduler dual_balanced",
            "--enable-dual-ledger-prefix",
            "--p-prefix-chunk-bytes 2048",
        ),
        telemetry_tiers=("npu-exporter", "libdcmi.so", "npu-smi"),
        auto_calibrate_enabled=True,
        live_dashboard_enabled=True,
        technical_benches=("tech_proxy_dual_ledger_aimd", "tech_media_url_prefix_weight"),
        commercial_benches=("comm_multitenant_24k_zipf", "comm_suite2_mixed_prod_soak"),
    ),
    "long_context_kv": UnifiedGoalProfile(
        goal_id="long_context_kv",
        name_zh="24K–1M 超长上下文 / 代码仓高并发档（KV 墙突破）",
        summary_zh="释放 ~2.08 GB/卡权重显存直转 KV 容量，24K 满载 +10.9%、零抢占",
        recommended_topology="8P+8D",
        tpot_slo_ms=60.0,
        engine_flags=(
            "--enable-prefix-caching",
            "--mamba-cache-mode=align",
            "--gpu-memory-utilization=0.90",
            "--additional-config={\"enable_npugraph_ex\":false}",
        ),
        env_vars={
            "ACLNN_CACHE_LIMIT": "2048",
            "O27F_GDN_PREFILL_VFIRST_FALSE": "1",
            "O28_QSA_META_TRITON": "1",
            "O30B_MTP_MOE_W8A8_NZ": "1",
            "O34_MTP_TRUNC_VOCAB_MAP": "auto_calibrated_32k.json",
            "O31_PREFILL_MTP_ATTN_ONLY": "1",
            "O31_V2_KV_ONLY": "1",
        },
        router_flags=(
            "--scheduler dual_balanced",
            "--enable-dual-ledger-prefix",
            "--p-prefix-chunk-bytes 2048",
        ),
        telemetry_tiers=("npu-exporter", "libdcmi.so", "npu-smi"),
        auto_calibrate_enabled=True,
        live_dashboard_enabled=True,
        technical_benches=("tech_w1_24k_kv_wall", "tech_o31_v2_prefill_prune"),
        commercial_benches=("comm_multitenant_24k_zipf", "comm_mm_40k_agent_fc"),
    ),
    "tidal_elastic": UnifiedGoalProfile(
        goal_id="tidal_elastic",
        name_zh="早晚潮汐弹性与闲时显存变现档（0.3ms 热切 + 53 GiB 休眠）",
        summary_zh="低谷 3s 释放 53 GiB/卡混部变现，突发 2.68s 唤醒 + 0.296ms 原生图 kv_both 切池",
        recommended_topology="8P+8D (4x kv_both elastic slots)",
        tpot_slo_ms=30.0,
        engine_flags=(
            "--enable-prefix-caching",
            "--mamba-cache-mode=align",
            "--enable-sleep-mode",
            "--gpu-memory-utilization=0.90",
            "--additional-config={\"enable_npugraph_ex\":false}",
        ),
        env_vars={
            "ACLNN_CACHE_LIMIT": "2048",
            "GLC_LEVEL1_NZ_SLEEP_ENABLE": "1",
            "O35_MOONCAKE_KV_BOTH": "1",
            "O27E_MTP_BUF_OUTSIDE_COMPILE": "1",
            "O28_QSA_META_TRITON": "1",
            "O29A_FUSED_SHARED_GATE": "1",
            "O30A_MTP_LMHEAD_W8A8_NZ": "1",
        },
        router_flags=(
            "--scheduler dual_balanced",
            "--enable-dual-ledger-prefix",
            "--enable-rebind-role",
        ),
        telemetry_tiers=("npu-exporter", "libdcmi.so", "npu-smi"),
        auto_calibrate_enabled=True,
        live_dashboard_enabled=True,
        technical_benches=("tech_o35_kv_both_rebind_probe", "tech_glc_sleep_wake_audit"),
        commercial_benches=("comm_tidal_elastic_4phase", "comm_mooncake_open_agent"),
    ),
    "max_throughput": UnifiedGoalProfile(
        goal_id="max_throughput",
        name_zh="极速短文 / 高频 IDE 补全极限吞吐与能效档（近千 tok/s/卡）",
        summary_zh="压榨原生 ACLGraph + MTP 全图吞吐，冲击 7.6M tok/MW 能效上限",
        recommended_topology="4P+4D",
        tpot_slo_ms=35.0,
        engine_flags=(
            "--enable-prefix-caching",
            "--gpu-memory-utilization=0.90",
            "--additional-config={\"enable_npugraph_ex\":false}",
        ),
        env_vars={
            "ACLNN_CACHE_LIMIT": "2048",
            "O27E_MTP_BUF_OUTSIDE_COMPILE": "1",
            "O28_QSA_META_TRITON": "1",
            "O29A_FUSED_SHARED_GATE": "1",
            "O30A_MTP_LMHEAD_W8A8_NZ": "1",
        },
        router_flags=("--scheduler dual_balanced", "--enable-dual-ledger-prefix"),
        telemetry_tiers=("npu-exporter", "libdcmi.so", "npu-smi"),
        auto_calibrate_enabled=True,
        live_dashboard_enabled=True,
        technical_benches=("tech_fa3_vs_fia_micro", "tech_glc_sleep_wake_audit"),
        commercial_benches=("comm_suite2_mixed_prod_soak", "comm_multitenant_24k_zipf"),
    ),
}


def resolve_unified_goal_profile(goal_id: str) -> dict[str, Any]:
    """Return the complete integrated SDK configuration bundle for a single business goal."""
    key = goal_id.strip().lower()
    if key not in GOAL_PROFILES:
        raise ValueError(f"Unknown goal_id={goal_id!r}; expected one of {sorted(GOAL_PROFILES)}")
    return asdict(GOAL_PROFILES[key])


def list_unified_goal_profiles() -> list[dict[str, Any]]:
    return [asdict(p) for p in GOAL_PROFILES.values()]
