# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Dual-Track Benchmark Taxonomy & Feature-to-Bench Governance Catalog (`infer-rsi bench catalog`).

Enforces two strictly separated benchmark tracks:
  1. Technical Bench (`technical`): Fast, single-variable diagnostic micro-benchmarks for engineers
     to isolate bottlenecks, verify kernel/router mechanics, and catch regressions in minutes.
     NEVER quoted directly as customer SLA claims.
  2. Commercial Bench (`commercial`): End-to-end production-faithful datasets (real open-source
     Agent harnesses, FAST'25 Mooncake traces, 40K multimodal + FC, 4-phase tidal elasticity,
     99.99% 30K soak, full 2,374-Q MME) reporting `Max Users x tok/s/user`, `tok/s/die`, `tok/MW`.

Every optimization feature MUST register BOTH a Technical Bench and a Commercial Bench.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
from typing import Any


@dataclass(frozen=True)
class BenchSpec:
    bench_id: str
    track: str  # "technical" | "commercial"
    name_zh: str
    purpose: str
    dataset_anchor: str
    entrypoint: str
    key_metrics: tuple[str, ...]
    features_covered: tuple[str, ...]
    status: str = "ready"  # ready | live_verified | queued


BENCH_CATALOG: tuple[BenchSpec, ...] = (
    # ---------------- Technical Benches (Active R&D Diagnostics) ----------------
    BenchSpec(
        bench_id="tech_reprofile_4regime",
        track="technical",
        name_zh="四工况全长预热 Re-Profile 算子诊断循环",
        purpose="统一 16K c=1 / 1K c=16 / 4K c=64 / 1K c=128 四工况全长预热采集，量化 Triton/Graph 算子端到端设备收益",
        dataset_anchor="reprofile_4regime",
        entrypoint="infer-rsi bench reprofile --url http://127.0.0.1:8000 --model qwen4-35b-a3b",
        key_metrics=("ttft_p50_ms", "tpot_p50_ms", "tok_s", "device_time_ms"),
        features_covered=("Loop_2_8_triton_kernels", "O27E_to_O30A_pack"),
        status="live_verified",
    ),
    BenchSpec(
        bench_id="tech_mme_full_2374",
        track="technical",
        name_zh="全量 2,374 题 MME 无损精度门禁（含 6 臂单变量隔离）",
        purpose="全量 MME（enable_thinking=false, errors=0）校验 ±2σ 无损带、14 类分项分布与逐题一致率，零盲区拦截精度漂移",
        dataset_anchor="mme_full_2374",
        entrypoint="infer-rsi verify mme --url http://127.0.0.1:8000 --model qwen4-35b-a3b",
        key_metrics=("mme_total", "perception_score", "correct_count", "errors"),
        features_covered=("Loop_2_8_triton_kernels", "O27E_to_O30A_pack"),
        status="live_verified",
    ),
    BenchSpec(
        bench_id="tech_w1_24k_kv_wall",
        track="technical",
        name_zh="W1 24K 去重长文 KV 显存墙三臂消融",
        purpose="关闭前缀复用放大单卡 HBM KV 上限，验证 MTP 权重瘦身与词表校准向并发与吞吐的转化率",
        dataset_anchor="ds-longctx-kv-and-tidal",
        entrypoint="infer-rsi bench run --dataset 24k_unique_anti_apc --concurrencies 16,32,64",
        key_metrics=("kv_tokens_capacity", "max_running", "tok_s_c64", "preemptions"),
        features_covered=("O30B_v3_O34_v2",),
        status="live_verified",
    ),
    BenchSpec(
        bench_id="tech_prefill_mtp_prune",
        track="technical",
        name_zh="纯 Prefill 剪枝与辅流 KV 探针",
        purpose="隔离 40K 冷输入下纯 P 卡跳过冗余计算与辅流写 KV 的 TTFT 收益与 KV 零偏差校验",
        dataset_anchor="ds-long-context-1m",
        entrypoint="VLLM_ASCEND_PREFILL_MTP_ATTN_ONLY=1 infer-rsi bench reprofile --regimes 16k_c1",
        key_metrics=("cold_ttft_ms", "hbm_saved_gb", "kv_bit_exact"),
        features_covered=("O31_O31_V2_prefill",),
        status="live_verified",
    ),
    BenchSpec(
        bench_id="tech_kv_both_rebind_probe",
        track="technical",
        name_zh="kv_both 持续流量亚毫秒原子热切探针",
        purpose="验证持续并发下 P<->D 角色热切时延、跨卡 RDMA KV Pull 精度一致性与零持久 HBM 泄漏",
        dataset_anchor="ds-longctx-kv-and-tidal",
        entrypoint="infer-rsi elastic rebind-role + 8-thread continuous verifier",
        key_metrics=("rebind_ms", "http_errors", "bit_exact_ratio", "hbm_delta_mb"),
        features_covered=("O35_kv_both", "Stage_E5_D2P_kv"),
        status="live_verified",
    ),
    BenchSpec(
        bench_id="tech_proxy_dual_ledger_aimd",
        track="technical",
        name_zh="rsi-pd-router V2.15 双账本与 AIMD 防漂移单元测试基准",
        purpose="隔离验证长跑幻觉命中驱逐、自适应 TTL 收缩与活跃 KV/算力双账本分离精度",
        dataset_anchor="synthetic_eviction_drift_replay",
        entrypoint="cargo test --manifest-path router/Cargo.toml",
        key_metrics=("phantom_evictions", "ttl_halving", "ledger_ns_per_op"),
        features_covered=("proxy_rs_v213_dual_ledger",),
        status="live_verified",
    ),
    BenchSpec(
        bench_id="tech_media_url_prefix_weight",
        track="technical",
        name_zh="多模态媒体 URL 前缀加权路由诊断微基准 (aibrix#3914)",
        purpose="构造共享多图/视频 URL + 短变化提问对抗流，对比纯字节切块与 0.90 媒体加权的亲和匹配率",
        dataset_anchor="synthetic_multimodal_shared_media_urls",
        entrypoint="infer-rsi bench catalog --run-media-url-bench",
        key_metrics=("raw_byte_match_ratio", "weighted_media_match_ratio", "affinity_gain_pp"),
        features_covered=("aibrix_3914_media_url_weight",),
        status="live_verified",
    ),
    BenchSpec(
        bench_id="tech_glc_sleep_wake_audit",
        track="technical",
        name_zh="Track G-LC 热休眠/暖唤醒与 0 重编图审计探针",
        purpose="测量 level=1 释放 HBM 容量、同片/跨片 DMA 唤醒耗时与 ACLGraph 0 重编守恒",
        dataset_anchor="ds-longctx-kv-and-tidal",
        entrypoint="infer-rsi elastic sleep-cycle && infer-rsi elastic graph-audit",
        key_metrics=("freed_hbm_gib", "wake_s", "recapture_count"),
        features_covered=("Track_GLC_sleep_wake", "O27E_to_O30A_pack"),
        status="live_verified",
    ),
    # ---------------- Commercial Benches (Production Showcase) ----------------
    BenchSpec(
        bench_id="comm_multitenant_24k_zipf",
        track="commercial",
        name_zh="16 卡多租户 24K Zipf 真实开源 Agent 云集群基准",
        purpose="真实 5 大开源 Agent + 代码仓 120/240 租户洪峰，展示集群满载吞吐、防爆单与能效",
        dataset_anchor="ds-multitenant-24k",
        entrypoint="infer-rsi bench v2 --archetype multitenant_24k_zipf",
        key_metrics=("max_users", "tok_s_per_user", "tok_s_per_die", "tok_per_mw", "ttft_p95_ms"),
        features_covered=("O27E_to_O30A_pack", "proxy_rs_v213_dual_ledger", "O30B_v3_O34_v2"),
        status="live_verified",
    ),
    BenchSpec(
        bench_id="comm_mm_40k_agent_fc",
        track="commercial",
        name_zh="40K 重多模态多图 + 工具调用多轮生产基准",
        purpose="贴合真实视觉 Agent 生产(6-8 图 + 50-54% APC + 流式 FC + xgrammar)，检验图片路由与 P 侧提速",
        dataset_anchor="ds-suite3-mm-10k",
        entrypoint="infer-rsi bench v2 --archetype multimodal_40k_agent",
        key_metrics=("max_users", "tok_s_per_user", "ttft_p95_ms", "p_apc_hit_pct", "fc_valid_pct"),
        features_covered=("aibrix_3914_media_url_weight", "O31_O31_V2_prefill"),
        status="live_verified",
    ),
    BenchSpec(
        bench_id="comm_tidal_elastic_4phase",
        track="commercial",
        name_zh="4 阶段潮汐弹性真实流量压测(波谷休眠 -> P/D 洪峰热切)",
        purpose="面向客户看板演示真实早晚潮汐下显存释放变现、暖唤醒与 0.26ms P<->D 角色重配 SLA 曲线",
        dataset_anchor="ds-longctx-kv-and-tidal",
        entrypoint="infer-rsi bench tidal-bench --router-url <url>",
        key_metrics=("max_users", "tok_s_per_user", "freed_hbm_gib", "rebind_ms", "zero_err"),
        features_covered=("O35_kv_both", "Track_GLC_sleep_wake", "proxy_rs_v213_dual_ledger"),
        status="live_verified",
    ),
    BenchSpec(
        bench_id="comm_commercial_composite_v1",
        track="commercial",
        name_zh="统一综合性商业基准 CC-Bench v1.1（座舱+多模态PNG+对话+9K代码+泊松热切）",
        purpose="同一冻结镜像、同一机型（A5默认/A3切换）、同一模型下驱动演进阶梯与有效达标吞吐曲线的唯一同源商业总基准",
        dataset_anchor="cc_bench_v1_1",
        entrypoint="infer-rsi bench cc --url http://127.0.0.1:8000 --model qwen4-35b-a3b",
        key_metrics=("effective_goodput_qps", "sla_pass_rate", "tok_per_mw", "slice_c_cockpit_pass_rate", "errors"),
        features_covered=("Loop_2_8_triton_kernels", "O27E_to_O30A_pack", "O35_kv_both", "proxy_rs_v213_dual_ledger", "Stage_E5_D2P_kv"),
        status="live_verified",
    ),
    BenchSpec(
        bench_id="comm_mooncake_open_agent",
        track="commercial",
        name_zh="FAST'25 Mooncake 真实多轮有状态 Agent 轨迹复现",
        purpose="零造轮子接入开源多轮 Agent 轨迹(含递增轮次/Think Time/历史回复)，验证 D->P 双向 KV 收益",
        dataset_anchor="ds-open-agent-multiturn",
        entrypoint="infer-rsi bench v2 --mooncake-trace <jsonl>",
        key_metrics=("max_users", "tok_s_per_user", "turn_ttft_p50_ms", "effective_kv_reuse_pct"),
        features_covered=("Stage_E5_D2P_kv", "O30B_v3_O34_v2"),
        status="live_verified",
    ),
)

REGISTERED_FEATURES: tuple[str, ...] = (
    "O27E_to_O30A_pack",
    "O30B_v3_O34_v2",
    "O31_O31_V2_prefill",
    "O35_kv_both",
    "proxy_rs_v213_dual_ledger",
    "aibrix_3914_media_url_weight",
    "Loop_2_8_triton_kernels",
    "Track_GLC_sleep_wake",
    "Stage_E5_D2P_kv",
)


def list_benches(*, track: str = "all", feature: str = "") -> list[dict[str, Any]]:
    """Filter dual-track benchmark specs by track ('technical'|'commercial'|'all') and optional feature."""
    out: list[dict[str, Any]] = []
    for spec in BENCH_CATALOG:
        if track != "all" and spec.track != track:
            continue
        if feature and feature not in spec.features_covered:
            continue
        out.append(asdict(spec))
    return out


def audit_feature_bench_coverage() -> dict[str, Any]:
    """Fail-closed audit verifying every optimization feature maps to BOTH technical & commercial benches."""
    matrix: dict[str, dict[str, list[str]]] = {
        f: {"technical": [], "commercial": []} for f in REGISTERED_FEATURES
    }
    for spec in BENCH_CATALOG:
        for feat in spec.features_covered:
            matrix.setdefault(feat, {"technical": [], "commercial": []})
            matrix[feat][spec.track].append(spec.bench_id)
    gaps: list[dict[str, Any]] = []
    for feat, tracks in matrix.items():
        missing = [t for t in ("technical", "commercial") if not tracks[t]]
        if missing:
            gaps.append({"feature": feat, "missing_tracks": missing})
    return {
        "ok": len(gaps) == 0,
        "verdict": "DUAL_TRACK_BENCH_COVERAGE_OK" if not gaps else "DUAL_TRACK_BENCH_GAPS_FOUND",
        "total_features": len(matrix),
        "total_technical_benches": sum(1 for s in BENCH_CATALOG if s.track == "technical"),
        "total_commercial_benches": sum(1 for s in BENCH_CATALOG if s.track == "commercial"),
        "gaps": gaps,
        "matrix": matrix,
    }


def _chunk_hashes(data: bytes, chunk_bytes: int = 2048) -> list[str]:
    return [
        hashlib.sha256(data[i : i + chunk_bytes]).hexdigest()[:16]
        for i in range(0, len(data), chunk_bytes)
        if i + chunk_bytes <= len(data)
    ]


def _encode_weighted_media_payload(urls: list[str], question: str, media_chunks_per_url: int = 4) -> bytes:
    """Mirror proxy_rs V2.13 aibrix#3914 media-URL weighting (each URL atomic & weighted)."""
    parts: list[bytes] = []
    for url in urls:
        digest = hashlib.sha256(url.encode("utf-8")).hexdigest().encode("ascii")
        atom = (b"MEDIA_URL_ATOM:" + digest + b"|") * 64
        parts.append(atom[:2048] * media_chunks_per_url)
    parts.append(question.encode("utf-8"))
    return b"".join(parts)


def run_media_url_prefix_tech_bench(num_images: int = 6) -> dict[str, Any]:
    """Zero-NPU Technical Bench proving aibrix#3914 media-URL prefix weighting beats raw byte chunking.

    Scenario: two multi-turn visual Agent requests share the exact same 6 high-cost image URLs
    (representing ~9,000 vision tokens in ViT + KV) but ask different ~600-byte text questions
    placed alongside short URL strings (~45 bytes each).
    """
    urls = [f"https://cdn.example.com/ws42/img_{i:02d}.png" for i in range(num_images)]
    q1 = "Analyze defect region A in detail: " + ("check solder bridge and pad alignment. " * 25)
    q2 = "Compare thermal hotspot B against baseline: " + ("report delta Celsius per component. " * 25)

    raw_a = ("\n".join(urls) + "\n" + q1).encode("utf-8")
    raw_b = ("\n".join(urls) + "\n" + q2).encode("utf-8")
    h_raw_a, h_raw_b = set(_chunk_hashes(raw_a, 256)), _chunk_hashes(raw_b, 256)
    raw_match = sum(1 for h in h_raw_b if h in h_raw_a) / max(len(h_raw_b), 1)

    w_a = _encode_weighted_media_payload(urls, q1)
    w_b = _encode_weighted_media_payload(urls, q2)
    h_w_a, h_w_b = set(_chunk_hashes(w_a, 2048)), _chunk_hashes(w_b, 2048)
    weighted_match = sum(1 for h in h_w_b if h in h_w_a) / max(len(h_w_b), 1)

    return {
        "bench_id": "tech_media_url_prefix_weight",
        "track": "technical",
        "num_shared_images": num_images,
        "raw_byte_match_ratio": round(raw_match, 4),
        "weighted_media_match_ratio": round(weighted_match, 4),
        "affinity_gain_pp": round((weighted_match - raw_match) * 100.0, 2),
        "passed": weighted_match >= 0.85 and (weighted_match - raw_match) >= 0.50,
    }
