# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CC-Bench v2 Composite Scorecard: Artificial-Analysis-style service capability index.

Two-layer reporting for an inference *service* across a ladder of 100% commercial
sub-datasets ordered simple -> complex (technical micro-benches live on the drilldown
side for root-cause analysis, never mixed into the commercial score):

  Layer 1  one composite number + overall verdict (Service Capability Index, 0-100)
  Layer 2  per-dimension & per-subdataset breakdown with BOTH text verdicts and numbers

Scoring philosophy (transparent, intuitive, zero bureaucratic cliffs):
  * 3 core dimensions:
      - `sla` (50%): SLA pass rate. Errors, dropped packets, and empty/degenerate
        completions automatically fail SLA.
      - `throughput` (30%): per-die SLA-passing Goodput (`g = goodput / num_dies`)
        mapped via uncapped half-saturation `100 * g / (g + g_ref)` — eliminates
        card-count bias and preserves headroom for future optimization.
      - `experience_efficiency` (20%): latency headroom vs SLA (60%) + physical
        `tok/MW` mapped via `100 * e / (e + e_ref)` (40%; falls back to latency if
        power is unsampled).
  * Confidence (rounds & spread) is reported separately as metadata; it NEVER caps or
    distorts scores or stacked bar segment widths.
  * Cross-hardware comparison is supported on the same transparent commercial scale
    (flagged `cross_hardware=True` in comparison output with topology/scale context).
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

SCORECARD_SCHEMA_VERSION = "2.2.0"
DATASET_ID = "cc_bench_v2_scorecard"

TIER_ZH = {1: "基础能力", 2: "进阶能力", 3: "高阶能力"}

DIMENSIONS: tuple[str, ...] = (
    "sla",
    "throughput",
    "experience_efficiency",
)
DIM_ZH = {
    "sla": "SLA 达标率",
    "throughput": "单卡有效吞吐",
    "experience_efficiency": "时延与能效",
}
DIM_WEIGHTS: dict[str, float] = {
    "sla": 0.50,
    "throughput": 0.30,
    "experience_efficiency": 0.20,
}

GRADE_BANDS: tuple[tuple[float, str], ...] = (
    (90.0, "S"),
    (80.0, "A"),
    (70.0, "B"),
    (55.0, "C"),
    (0.0, "D"),
)


@dataclass(frozen=True)
class SubDataset:
    """One commercial sub-dataset in the composite ladder (simple -> complex)."""

    sub_id: str
    name_zh: str
    tier: int
    difficulty: float
    capability_zh: str
    input_tokens: tuple[int, int]
    output_tokens: int
    ttft_sla_ms: float
    tpot_sla_ms: float
    ref_goodput_per_die: float = 1.0
    ref_tok_per_mw: float = 600_000.0
    prefix_reuse: float = 0.0
    multimodal: bool = False
    fault_injection: bool = False
    data_source_type: str = "diverse_qa"
    drilldown_tech_bench: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class Anchor:
    """Optional custom reference scale override for a sub-dataset."""

    sub_id: str
    hardware_profile: str
    ref_goodput_qps: float
    ref_tok_per_mw: float
    rounds: int = 0
    calibrated: bool = True
    note: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class SubMeasurement:
    """Measured result for one sub-dataset (already aggregated over rounds)."""

    sub_id: str
    hardware_profile: str
    offered_qps: float
    effective_goodput_qps: float
    sla_pass_rate: float
    ttft_p95_ms: float
    tpot_p95_ms: float
    tok_per_mw: float
    errors: int
    total_requests: int
    degenerate_ratio: float = 0.0
    truncated_ratio: float = 0.0
    rounds: int = 1
    spread_pct: float = 0.0
    fault_leave_ms: float = 0.0
    lost_packets: int = 0
    avg_power_w: float = 0.0
    num_dies: int = 1

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _clamp(v: float, lo: float = 0.0, hi: float = 100.0) -> float:
    return round(max(lo, min(hi, v)), 2)


def grade_for(score: float) -> str:
    for floor, grade in GRADE_BANDS:
        if score >= floor:
            return grade
    return "D"


def score_sla(m: SubMeasurement) -> float:
    """SLA pass rate (0-100). Errors, dropped packets & degenerate outputs fail SLA."""
    return _clamp(m.sla_pass_rate * 100.0)


def score_latency(m: SubMeasurement, sub: SubDataset) -> float:
    """Smooth latency headroom vs SLA: <=0.5x -> 100, 1.0x -> 50, >=2.0x -> 0."""
    if m.ttft_p95_ms <= 0 and m.tpot_p95_ms <= 0:
        return 0.0
    ttft_r = m.ttft_p95_ms / max(sub.ttft_sla_ms, 1e-6) if m.ttft_p95_ms > 0 else 0.0
    tpot_r = m.tpot_p95_ms / max(sub.tpot_sla_ms, 1e-6) if m.tpot_p95_ms > 0 else 0.0
    worst = max(ttft_r, tpot_r)
    if worst <= 0.5:
        return 100.0
    if worst <= 1.0:
        return _clamp(100.0 - (worst - 0.5) * 100.0)
    if worst >= 2.0:
        return 0.0
    return _clamp(50.0 * (2.0 - worst))


def _half_sat(val: float, ref: float) -> float:
    """Smooth, uncapped, strictly monotonic 0-100 mapping: val == ref -> 50.0."""
    if val <= 0.0 or ref <= 0.0:
        return 0.0
    return _clamp(100.0 * val / (val + ref))


def score_throughput(m: SubMeasurement, sub: SubDataset, a: Anchor | None = None) -> float:
    """Per-die SLA-passing Goodput QPS via uncapped half-saturation (card-count fair)."""
    per_die = m.effective_goodput_qps / max(int(m.num_dies), 1)
    ref = a.ref_goodput_qps if (a is not None and a.calibrated and a.ref_goodput_qps > 0) else sub.ref_goodput_per_die
    return _half_sat(per_die, ref)


def score_efficiency(m: SubMeasurement, sub: SubDataset, a: Anchor | None = None) -> float | None:
    """Physical tok/MW efficiency via uncapped half-saturation (None if unsampled)."""
    if m.tok_per_mw <= 0:
        return None
    ref = a.ref_tok_per_mw if (a is not None and a.calibrated and a.ref_tok_per_mw > 0) else sub.ref_tok_per_mw
    return _half_sat(m.tok_per_mw, ref)


def score_experience_efficiency(m: SubMeasurement, sub: SubDataset, a: Anchor | None = None) -> float:
    """Combined experience (60% latency headroom) + physical efficiency (40% tok/MW)."""
    lat = score_latency(m, sub)
    eff = score_efficiency(m, sub, a)
    if eff is None:
        return lat
    return _clamp(0.60 * lat + 0.40 * eff)


def confidence_for(m: SubMeasurement) -> str:
    """Repeatability metadata; reported independently and NEVER distorts scores."""
    if m.rounds >= 3 and m.spread_pct <= 15.0:
        return "high"
    if m.rounds >= 2 and m.spread_pct <= 30.0:
        return "medium"
    return "low"


def score_subdataset(
    sub: SubDataset, m: SubMeasurement, anchor: Anchor | None = None
) -> dict[str, Any]:
    """Score one commercial sub-dataset across the 3 core capability dimensions."""
    if sub.sub_id != m.sub_id:
        raise ValueError(f"sub_id mismatch: {sub.sub_id!r} vs {m.sub_id!r}")
    dims: dict[str, float] = {
        "sla": score_sla(m),
        "throughput": score_throughput(m, sub, anchor),
        "experience_efficiency": score_experience_efficiency(m, sub, anchor),
    }
    weighted = sum(DIM_WEIGHTS[k] * dims[k] for k in DIMENSIONS)
    conf = confidence_for(m)
    return {
        "sub_id": sub.sub_id,
        "name_zh": sub.name_zh,
        "tier": sub.tier,
        "tier_zh": TIER_ZH.get(sub.tier, ""),
        "difficulty": sub.difficulty,
        "capability_zh": sub.capability_zh,
        "data_source_type": sub.data_source_type,
        "drilldown_tech_bench": sub.drilldown_tech_bench,
        "dimensions": dims,
        "latency_score": score_latency(m, sub),
        "efficiency_score": score_efficiency(m, sub, anchor),
        "sub_score": round(weighted, 2),
        "grade": grade_for(weighted),
        "confidence": conf,
        "rounds": m.rounds,
        "spread_pct": round(m.spread_pct, 2),
        "measured": m.to_dict(),
        "anchor": anchor.to_dict() if anchor else None,
    }


def _dim_verdict_zh(dim: str, score: float, rows: list[dict[str, Any]]) -> str:
    """One concise Chinese sentence for a capability dimension backed by real numbers."""
    band = "优秀" if score >= 90 else "良好" if score >= 80 else "及格" if score >= 70 else "偏弱"
    worst = min(rows, key=lambda r: r["dimensions"][dim])
    best = max(rows, key=lambda r: r["dimensions"][dim])
    if worst["sub_id"] == best["sub_id"]:
        return f"{DIM_ZH[dim]}整体{band}（{score:.1f} 分），各子集表现均衡。"
    return (
        f"{DIM_ZH[dim]}整体{band}（{score:.1f} 分）；最强在「{best['name_zh']}」"
        f"（{best['dimensions'][dim]:.1f} 分），最弱在「{worst['name_zh']}」"
        f"（{worst['dimensions'][dim]:.1f} 分）。"
    )


def build_scorecard(
    subs: list[SubDataset],
    measurements: list[SubMeasurement],
    anchors: list[Anchor] | None = None,
    *,
    hardware_profile: str,
    service_label: str,
) -> dict[str, Any]:
    """Aggregate commercial sub-dataset scores into one composite index + multi-dim report."""
    if not subs:
        raise ValueError("subs must not be empty")
    meas_by_id = {m.sub_id: m for m in measurements}
    anchor_by_key = {(a.sub_id, a.hardware_profile): a for a in (anchors or [])}
    missing = [s.sub_id for s in subs if s.sub_id not in meas_by_id]
    if missing:
        raise ValueError(f"missing measurements for sub-datasets: {missing}")

    rows: list[dict[str, Any]] = []
    for s in subs:
        m = meas_by_id[s.sub_id]
        anchor = anchor_by_key.get((s.sub_id, hardware_profile))
        rows.append(score_subdataset(s, m, anchor))

    dsum = sum(r["difficulty"] for r in rows)
    if dsum <= 0:
        raise ValueError("difficulty weights must be positive")
    composite = round(sum(r["difficulty"] * r["sub_score"] for r in rows) / dsum, 2)
    conf_rank = {"low": 0, "medium": 1, "high": 2}
    overall_conf = min((r["confidence"] for r in rows), key=lambda c: conf_rank[c])

    dimensions: dict[str, dict[str, Any]] = {}
    for dim in DIMENSIONS:
        dim_score = round(sum(r["difficulty"] * r["dimensions"][dim] for r in rows) / dsum, 2)
        dimensions[dim] = {
            "name_zh": DIM_ZH[dim],
            "score": dim_score,
            "grade": grade_for(dim_score),
            "verdict_zh": _dim_verdict_zh(dim, dim_score, rows),
            "weight": DIM_WEIGHTS[dim],
        }

    weakest = min(rows, key=lambda r: r["sub_score"])
    strongest = max(rows, key=lambda r: r["sub_score"])
    tiers: dict[str, dict[str, Any]] = {}
    for r in rows:
        t = tiers.setdefault(str(r["tier"]), {"tier_zh": r["tier_zh"], "subs": [], "score": 0.0})
        t["subs"].append(r["sub_id"])
    for t in tiers.values():
        sel = [r for r in rows if r["sub_id"] in t["subs"]]
        tw = sum(r["difficulty"] for r in sel)
        t["score"] = round(sum(r["difficulty"] * r["sub_score"] for r in sel) / tw, 2)
        t["grade"] = grade_for(t["score"])

    total_errs = sum(int(r["measured"]["errors"]) for r in rows)
    total_reqs = sum(int(r["measured"]["total_requests"]) for r in rows)
    spread = strongest["sub_score"] - weakest["sub_score"]
    range_zh = (
        f"各子集表现均衡（均在 {weakest['sub_score']:.1f} 分附近）。"
        if spread < 0.05
        else f"最强子集「{strongest['name_zh']}」{strongest['sub_score']:.1f} 分，"
        f"最弱子集「{weakest['name_zh']}」{weakest['sub_score']:.1f} 分。"
    )
    verdict = (
        f"综合服务能力指数 {composite:.1f} 分（{grade_for(composite)} 级 · "
        f"总计 {total_reqs} 请求、报错 {total_errs} 次 · 置信度 {overall_conf}）。" + range_zh
    )
    return {
        "schema_version": SCORECARD_SCHEMA_VERSION,
        "dataset_id": DATASET_ID,
        "service_label": service_label,
        "hardware_profile": hardware_profile,
        "composite_score": composite,
        "composite_grade": grade_for(composite),
        "confidence": overall_conf,
        "total_requests": total_reqs,
        "total_errors": total_errs,
        "verdict_zh": verdict,
        "dimensions": dimensions,
        "tiers": tiers,
        "subdatasets": rows,
        "weakest_sub_id": weakest["sub_id"],
        "strongest_sub_id": strongest["sub_id"],
        "subdataset_count": len(rows),
    }


def compare_scorecards(base: dict[str, Any], cand: dict[str, Any]) -> dict[str, Any]:
    """Compare two scorecards (same-hardware optimization progression or cross-hardware view)."""
    if base["dataset_id"] != cand["dataset_id"]:
        raise ValueError("dataset_id mismatch; re-run on the same composite dataset")
    base_subs = {r["sub_id"]: r for r in base["subdatasets"]}
    cand_subs = {r["sub_id"]: r for r in cand["subdatasets"]}
    shared_ids = [r["sub_id"] for r in cand["subdatasets"] if r["sub_id"] in base_subs]
    if not shared_ids:
        raise ValueError("no overlapping sub-datasets between base and candidate scorecards")
    cross_hw = base["hardware_profile"] != cand["hardware_profile"]
    delta = round(cand["composite_score"] - base["composite_score"], 2)
    per_sub = {
        sid: {
            "name_zh": cand_subs[sid]["name_zh"],
            "base": base_subs[sid]["sub_score"],
            "cand": cand_subs[sid]["sub_score"],
            "delta": round(cand_subs[sid]["sub_score"] - base_subs[sid]["sub_score"], 2),
        }
        for sid in shared_ids
    }
    per_dim = {
        dim: {
            "name_zh": DIM_ZH[dim],
            "base": base["dimensions"][dim]["score"],
            "cand": cand["dimensions"][dim]["score"],
            "delta": round(cand["dimensions"][dim]["score"] - base["dimensions"][dim]["score"], 2),
        }
        for dim in DIMENSIONS
        if dim in base["dimensions"] and dim in cand["dimensions"]
    }
    scope_zh = (
        f"跨硬件同尺子横向对照（{base['hardware_profile']} vs {cand['hardware_profile']}，请注意节点卡数与功耗差异）"
        if cross_hw
        else f"同硬件档位（{base['hardware_profile']}）优化演进对照"
    )
    return {
        "base_service": base["service_label"],
        "cand_service": cand["service_label"],
        "base_hardware_profile": base["hardware_profile"],
        "cand_hardware_profile": cand["hardware_profile"],
        "cross_hardware": cross_hw,
        "composite_base": base["composite_score"],
        "composite_cand": cand["composite_score"],
        "composite_delta": delta,
        "verdict_zh": (
            f"{scope_zh}：综合指数 {delta:+.1f} 分"
            f"（{base['composite_score']:.1f} → {cand['composite_score']:.1f}）。"
        ),
        "per_dimension": per_dim,
        "per_subdataset": per_sub,
    }


# --- 100% Commercial Composite Ladder (simple -> complex) ----------------------
# Technical micro-benches live on the `drilldown_tech_bench` attribute for root-cause
# attribution, never mixed into the commercial score itself.
COMPOSITE_LADDER: tuple[SubDataset, ...] = (
    SubDataset(
        sub_id="basic_short_chat",
        name_zh="短对话基线",
        tier=1,
        difficulty=1.0,
        capability_zh="16 域多样问答基线：短输入、短输出、0% 纯冷缓存",
        input_tokens=(64, 512),
        output_tokens=128,
        ttft_sla_ms=800.0,
        tpot_sla_ms=35.0,
        ref_goodput_per_die=1.5,
        ref_tok_per_mw=600_000.0,
        prefix_reuse=0.0,
        data_source_type="diverse_qa",
        drilldown_tech_bench="tech_short_decode_roofline",
    ),
    SubDataset(
        sub_id="basic_batch_decode",
        name_zh="纯解码吞吐基线",
        tier=1,
        difficulty=1.0,
        capability_zh="验证长输出解码吞吐与吐字稳定性（0% 纯冷缓存）",
        input_tokens=(256, 512),
        output_tokens=512,
        ttft_sla_ms=2000.0,
        tpot_sla_ms=50.0,
        ref_goodput_per_die=0.8,
        ref_tok_per_mw=800_000.0,
        prefix_reuse=0.0,
        data_source_type="diverse_qa",
        drilldown_tech_bench="tech_fa3_vs_fia_micro",
    ),
    SubDataset(
        sub_id="adv_longctx_rag",
        name_zh="长上下文 RAG",
        tier=2,
        difficulty=1.5,
        capability_zh="验证 12–16K 长上下文首字时延、前缀复用与 KV 显存墙",
        input_tokens=(12288, 16384),
        output_tokens=256,
        ttft_sla_ms=3000.0,
        tpot_sla_ms=50.0,
        ref_goodput_per_die=0.6,
        ref_tok_per_mw=500_000.0,
        prefix_reuse=0.8,
        data_source_type="longctx_rag",
        drilldown_tech_bench="tech_w1_24k_kv_wall",
    ),
    SubDataset(
        sub_id="adv_code_agent",
        name_zh="代码 Agent 真实轨迹",
        tier=2,
        difficulty=1.5,
        capability_zh="复用 Mooncake FAST'25 生产轨迹 / Zipf 多租户前缀，校验跨机缓存捕获率",
        input_tokens=(8192, 16384),
        output_tokens=256,
        ttft_sla_ms=1500.0,
        tpot_sla_ms=50.0,
        ref_goodput_per_die=1.2,
        ref_tok_per_mw=600_000.0,
        prefix_reuse=0.8,
        data_source_type="mooncake_trace",
        drilldown_tech_bench="tech_proxy_dual_ledger_aimd",
    ),
    SubDataset(
        sub_id="adv_multimodal",
        name_zh="多模态视觉交互",
        tier=2,
        difficulty=1.5,
        capability_zh="真实无损 PNG 帧 + 文本混跑，校验座舱级亚秒首字与低抖动吐字",
        input_tokens=(3584, 4608),
        output_tokens=160,
        ttft_sla_ms=800.0,
        tpot_sla_ms=25.0,
        ref_goodput_per_die=0.8,
        ref_tok_per_mw=500_000.0,
        prefix_reuse=0.9,
        multimodal=True,
        data_source_type="multimodal_png",
        drilldown_tech_bench="tech_media_url_prefix_weight",
    ),
    SubDataset(
        sub_id="high_hotspot_skew",
        name_zh="热点偏斜洪峰",
        tier=3,
        difficulty=2.0,
        capability_zh="高偏斜 Zipf α=1.3 多租户热点打爆单卡时的防爆单与快车道调度",
        input_tokens=(7168, 10240),
        output_tokens=128,
        ttft_sla_ms=1500.0,
        tpot_sla_ms=50.0,
        ref_goodput_per_die=1.8,
        ref_tok_per_mw=600_000.0,
        prefix_reuse=0.9,
        data_source_type="zipf_hotspot",
        drilldown_tech_bench="tech_srbring_fanout_crossover",
    ),
    SubDataset(
        sub_id="high_mixed_interference",
        name_zh="短长混跑防头阻",
        tier=3,
        difficulty=2.0,
        capability_zh="短对话与 12K 长文同池并发，检验长请求是否压垮在线短流 SLA",
        input_tokens=(512, 12288),
        output_tokens=192,
        ttft_sla_ms=1500.0,
        tpot_sla_ms=50.0,
        ref_goodput_per_die=1.0,
        ref_tok_per_mw=600_000.0,
        prefix_reuse=0.5,
        data_source_type="mixed_hol",
        drilldown_tech_bench="tech_lane_isolation_hol",
    ),
    SubDataset(
        sub_id="high_tidal_phase_shift",
        name_zh="潮汐相变（P↔D 轮换）",
        tier=3,
        difficulty=2.0,
        capability_zh="纯黑盒流量在 Prefill 优势战场（长冷输入/短输出）与 Decode 优势战场（短输入/长输出）间轮番切换，检验弹性适应能力",
        input_tokens=(128, 16384),
        output_tokens=512,
        ttft_sla_ms=2500.0,
        tpot_sla_ms=50.0,
        ref_goodput_per_die=0.8,
        ref_tok_per_mw=500_000.0,
        prefix_reuse=0.0,
        fault_injection=False,
        data_source_type="tidal_phase_shift",
        drilldown_tech_bench="tech_o35_kv_both_rebind_probe",
    ),
)

LADDER_BY_ID: dict[str, SubDataset] = {s.sub_id: s for s in COMPOSITE_LADDER}

SUB_COLORS: dict[str, str] = {
    "basic_short_chat": "#94a3b8",
    "basic_batch_decode": "#64748b",
    "adv_longctx_rag": "#163a5f",
    "adv_code_agent": "#1d4ed8",
    "adv_multimodal": "#0e7490",
    "high_hotspot_skew": "#9a5b13",
    "high_mixed_interference": "#0f766e",
    "high_tidal_phase_shift": "#a82828",
}


def build_stacked_bar(scorecard: dict[str, Any]) -> dict[str, Any]:
    """Decompose the composite score into per-subdataset segments summing directly to total."""
    rows = scorecard["subdatasets"]
    dsum = sum(r["difficulty"] for r in rows)
    if dsum <= 0:
        raise ValueError("difficulty weights must be positive")
    segments: list[dict[str, Any]] = []
    cursor = 0.0
    for r in rows:
        contribution = r["difficulty"] * r["sub_score"] / dsum
        segments.append(
            {
                "sub_id": r["sub_id"],
                "name_zh": r["name_zh"],
                "tier": r["tier"],
                "tier_zh": r["tier_zh"],
                "color": SUB_COLORS.get(r["sub_id"], "#64748b"),
                "difficulty": r["difficulty"],
                "weight_share_pct": round(r["difficulty"] / dsum * 100.0, 2),
                "sub_score": r["sub_score"],
                "grade": r["grade"],
                "contribution": round(contribution, 2),
                "start": round(cursor, 2),
                "end": round(cursor + contribution, 2),
                "measured": True,
            }
        )
        cursor += contribution
    return {
        "total": scorecard["composite_score"],
        "total_grade": scorecard["composite_grade"],
        "scale_max": 100.0,
        "segments": segments,
        "segment_count": len(segments),
    }
