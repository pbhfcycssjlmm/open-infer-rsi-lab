# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CC-Bench v2 Composite Scorecard: difficulty-weighted service capability index.

Artificial-Analysis-style two-layer reporting for an inference *service* (not a model):

  Layer 1  one composite number + one overall verdict (Service Capability Index, 0-100)
  Layer 2  per-capability-dimension breakdown with BOTH a text verdict and real numbers

The composite dataset is a ladder of sub-datasets ordered simple -> complex. Each
sub-dataset declares a difficulty weight and an SLA budget; a service is scored on
six capability dimensions per sub-dataset, then aggregated difficulty-weighted so a
hard sub-dataset moves the composite more than an easy one.

Design rules (anti-reward-hacking):
  * Every score is bounded 0-100 and derived only from measured values.
  * Reference anchors for throughput/efficiency MUST be supplied explicitly; an
    uncalibrated dimension is reported as `uncalibrated` and excluded, never guessed.
  * Zero-error sub-datasets score 0 on reliability on the first error.
  * Single-round measurements are capped to `low` confidence and cannot reach grade S.
  * Cross-hardware composites are refused unless both sides share anchor + profile.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

SCORECARD_SCHEMA_VERSION = "2.0.0"
DATASET_ID = "cc_bench_v2_scorecard"

TIER_ZH = {1: "基础能力", 2: "进阶能力", 3: "高阶能力"}

DIMENSIONS: tuple[str, ...] = (
    "sla",
    "latency",
    "throughput",
    "efficiency",
    "reliability",
    "quality",
)
DIM_ZH = {
    "sla": "SLA 达标率",
    "latency": "时延余量",
    "throughput": "有效吞吐",
    "efficiency": "物理能效",
    "reliability": "可靠性",
    "quality": "输出质量",
}
DIM_WEIGHTS: dict[str, float] = {
    "sla": 0.30,
    "latency": 0.20,
    "throughput": 0.15,
    "efficiency": 0.10,
    "reliability": 0.15,
    "quality": 0.10,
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
    """One sub-dataset of the composite ladder (simple -> complex)."""

    sub_id: str
    name_zh: str
    tier: int
    difficulty: float
    capability_zh: str
    input_tokens: tuple[int, int]
    output_tokens: int
    ttft_sla_ms: float
    tpot_sla_ms: float
    prefix_reuse: float = 0.0
    multimodal: bool = False
    fault_injection: bool = False
    zero_error_required: bool = True
    soak_minutes: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class Anchor:
    """Reference ceiling for one sub-dataset on one hardware profile."""

    sub_id: str
    hardware_profile: str
    ref_goodput_qps: float
    ref_tok_per_mw: float
    rounds: int = 0
    calibrated: bool = False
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
    """SLA pass rate maps linearly to 0-100."""
    return _clamp(m.sla_pass_rate * 100.0)


def score_latency(m: SubMeasurement, sub: SubDataset) -> float:
    """Headroom against the SLA budget: 100 at <=50% of budget, 0 at >=100%."""
    if m.ttft_p95_ms <= 0 or m.tpot_p95_ms <= 0:
        return 0.0
    ttft_r = m.ttft_p95_ms / max(sub.ttft_sla_ms, 1e-6)
    tpot_r = m.tpot_p95_ms / max(sub.tpot_sla_ms, 1e-6)
    worst = max(ttft_r, tpot_r)
    if worst >= 1.0:
        return 0.0
    return _clamp((1.0 - worst) / 0.5 * 100.0)


def score_throughput(m: SubMeasurement, a: Anchor | None) -> tuple[float, bool]:
    """Goodput relative to the calibrated anchor ceiling (100 at >=100% of anchor)."""
    if a is None or not a.calibrated or a.ref_goodput_qps <= 0:
        return 0.0, False
    return _clamp(m.effective_goodput_qps / a.ref_goodput_qps * 100.0), True


def score_efficiency(m: SubMeasurement, a: Anchor | None) -> tuple[float, bool]:
    """Physical energy efficiency (tok/MW) relative to the calibrated anchor ceiling."""
    if a is None or not a.calibrated or a.ref_tok_per_mw <= 0 or m.tok_per_mw <= 0:
        return 0.0, False
    return _clamp(m.tok_per_mw / a.ref_tok_per_mw * 100.0), True


def score_reliability(m: SubMeasurement, sub: SubDataset) -> float:
    """100 for zero errors; one error on a zero-error sub-dataset scores 0."""
    if m.total_requests <= 0:
        return 0.0
    err_rate = m.errors / m.total_requests
    if sub.zero_error_required and m.errors > 0:
        return 0.0
    if sub.fault_injection and m.lost_packets > 0:
        return 0.0
    return _clamp((1.0 - err_rate) * 100.0)


def score_quality(m: SubMeasurement) -> float:
    """Output health: penalise degenerate (empty/looping) and truncated completions."""
    return _clamp((1.0 - m.degenerate_ratio) * 100.0 - m.truncated_ratio * 50.0)


def confidence_for(m: SubMeasurement) -> str:
    """Repeatability-derived confidence; single-round or high-spread runs are `low`."""
    if m.rounds >= 3 and m.spread_pct <= 10.0:
        return "high"
    if m.rounds >= 2 and m.spread_pct <= 25.0:
        return "medium"
    return "low"


def score_subdataset(
    sub: SubDataset, m: SubMeasurement, anchor: Anchor | None
) -> dict[str, Any]:
    """Score one sub-dataset across all six capability dimensions."""
    if sub.sub_id != m.sub_id:
        raise ValueError(f"sub_id mismatch: {sub.sub_id!r} vs {m.sub_id!r}")
    thr, thr_ok = score_throughput(m, anchor)
    eff, eff_ok = score_efficiency(m, anchor)
    dims: dict[str, float | None] = {
        "sla": score_sla(m),
        "latency": score_latency(m, sub),
        "throughput": thr if thr_ok else None,
        "efficiency": eff if eff_ok else None,
        "reliability": score_reliability(m, sub),
        "quality": score_quality(m),
    }
    active = {k: v for k, v in dims.items() if v is not None}
    wsum = sum(DIM_WEIGHTS[k] for k in active)
    if wsum <= 0:
        raise ValueError(f"no scorable dimension for {sub.sub_id!r}")
    weighted = sum(DIM_WEIGHTS[k] * v for k, v in active.items()) / wsum
    conf = confidence_for(m)
    if conf == "low":
        weighted = min(weighted, 79.9)  # single-round runs cannot reach grade A/S
    return {
        "sub_id": sub.sub_id,
        "name_zh": sub.name_zh,
        "tier": sub.tier,
        "tier_zh": TIER_ZH.get(sub.tier, ""),
        "difficulty": sub.difficulty,
        "capability_zh": sub.capability_zh,
        "dimensions": dims,
        "uncalibrated_dimensions": [k for k, v in dims.items() if v is None],
        "sub_score": round(weighted, 2),
        "grade": grade_for(weighted),
        "confidence": conf,
        "rounds": m.rounds,
        "spread_pct": round(m.spread_pct, 2),
        "measured": m.to_dict(),
        "anchor": anchor.to_dict() if anchor else None,
    }


def _dim_verdict_zh(dim: str, score: float | None, rows: list[dict[str, Any]]) -> str:
    """One plain-Chinese sentence for a capability dimension, backed by real numbers."""
    if score is None:
        return f"{DIM_ZH[dim]}缺少校准锚点，本维度不计入综合分（不做猜测）。"
    band = "优秀" if score >= 90 else "良好" if score >= 80 else "及格" if score >= 70 else "偏弱"
    worst = min(rows, key=lambda r: r["dimensions"][dim] if r["dimensions"][dim] is not None else 999.0)
    best = max(rows, key=lambda r: r["dimensions"][dim] if r["dimensions"][dim] is not None else -1.0)
    if worst["sub_id"] == best["sub_id"]:
        return f"{DIM_ZH[dim]}整体{band}（{score:.1f} 分），各子集表现均衡。"
    return (
        f"{DIM_ZH[dim]}整体{band}（{score:.1f} 分）；最弱在「{worst['name_zh']}」"
        f"（{worst['dimensions'][dim]:.1f} 分），最强在「{best['name_zh']}」"
        f"（{best['dimensions'][dim]:.1f} 分）。"
    )


def build_scorecard(
    subs: list[SubDataset],
    measurements: list[SubMeasurement],
    anchors: list[Anchor],
    *,
    hardware_profile: str,
    service_label: str,
) -> dict[str, Any]:
    """Aggregate per-sub-dataset scores into one composite index + multi-dimension report."""
    if not subs:
        raise ValueError("subs must not be empty")
    sub_by_id = {s.sub_id: s for s in subs}
    meas_by_id = {m.sub_id: m for m in measurements}
    anchor_by_key = {(a.sub_id, a.hardware_profile): a for a in anchors}

    missing = [s.sub_id for s in subs if s.sub_id not in meas_by_id]
    if missing:
        raise ValueError(f"missing measurements for sub-datasets: {missing}")

    rows: list[dict[str, Any]] = []
    for s in subs:
        m = meas_by_id[s.sub_id]
        if m.hardware_profile != hardware_profile:
            raise ValueError(
                f"cross-profile measurement refused: {s.sub_id} measured on "
                f"{m.hardware_profile!r}, scorecard is {hardware_profile!r}"
            )
        anchor = anchor_by_key.get((s.sub_id, hardware_profile))
        if anchor is None and any(a.sub_id == s.sub_id for a in anchors):
            supplied = sorted({a.hardware_profile for a in anchors if a.sub_id == s.sub_id})
            raise ValueError(
                f"anchor hardware mismatch for {s.sub_id}: scorecard is "
                f"{hardware_profile!r}, supplied anchors are for {supplied}; "
                "calibrate this hardware explicitly rather than treating it as uncalibrated"
            )
        rows.append(score_subdataset(s, m, anchor))

    dsum = sum(r["difficulty"] for r in rows)
    if dsum <= 0:
        raise ValueError("difficulty weights must be positive")
    composite = sum(r["difficulty"] * r["sub_score"] for r in rows) / dsum
    conf_rank = {"low": 0, "medium": 1, "high": 2}
    overall_conf = min((r["confidence"] for r in rows), key=lambda c: conf_rank[c])
    if overall_conf == "low":
        composite = min(composite, 79.9)
    composite = round(composite, 2)

    dimensions: dict[str, dict[str, Any]] = {}
    for dim in DIMENSIONS:
        vals = [(r["difficulty"], r["dimensions"][dim]) for r in rows if r["dimensions"][dim] is not None]
        if not vals:
            dimensions[dim] = {
                "name_zh": DIM_ZH[dim],
                "score": None,
                "verdict_zh": _dim_verdict_zh(dim, None, rows),
                "calibrated": False,
            }
            continue
        w = sum(d for d, _ in vals)
        dim_score = round(sum(d * v for d, v in vals) / w, 2)
        dimensions[dim] = {
            "name_zh": DIM_ZH[dim],
            "score": dim_score,
            "grade": grade_for(dim_score),
            "verdict_zh": _dim_verdict_zh(dim, dim_score, rows),
            "calibrated": True,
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

    uncal = sorted({d for r in rows for d in r["uncalibrated_dimensions"]})
    spread = strongest["sub_score"] - weakest["sub_score"]
    if spread < 0.05:
        range_zh = f"各子集表现均衡（均在 {weakest['sub_score']:.1f} 分附近）。"
    else:
        range_zh = (
            f"最强子集「{strongest['name_zh']}」{strongest['sub_score']:.1f} 分，"
            f"最弱子集「{weakest['name_zh']}」{weakest['sub_score']:.1f} 分。"
        )
    verdict = (
        f"综合服务能力指数 {composite:.1f} 分（{grade_for(composite)} 级，置信度 {overall_conf}）。"
        + range_zh
        + (f"未校准维度（不计入）：{', '.join(DIM_ZH[d] for d in uncal)}。" if uncal else "")
    )
    return {
        "schema_version": SCORECARD_SCHEMA_VERSION,
        "dataset_id": DATASET_ID,
        "service_label": service_label,
        "hardware_profile": hardware_profile,
        "composite_score": composite,
        "composite_grade": grade_for(composite),
        "confidence": overall_conf,
        "verdict_zh": verdict,
        "dimensions": dimensions,
        "tiers": tiers,
        "subdatasets": rows,
        "weakest_sub_id": weakest["sub_id"],
        "strongest_sub_id": strongest["sub_id"],
        "uncalibrated_dimensions": uncal,
        "subdataset_count": len(rows),
    }


def compare_scorecards(base: dict[str, Any], cand: dict[str, Any]) -> dict[str, Any]:
    """Compare two scorecards, refusing cross-hardware-profile or cross-anchor deltas."""
    if base["hardware_profile"] != cand["hardware_profile"]:
        raise ValueError(
            "cross-hardware composite comparison refused: "
            f"{base['hardware_profile']!r} vs {cand['hardware_profile']!r}"
        )
    if base["dataset_id"] != cand["dataset_id"]:
        raise ValueError("dataset_id mismatch; re-run on the same composite dataset")
    base_subs = {r["sub_id"]: r for r in base["subdatasets"]}
    cand_subs = {r["sub_id"]: r for r in cand["subdatasets"]}
    if set(base_subs) != set(cand_subs):
        raise ValueError(
            "sub-dataset set mismatch; scorecards must cover the same sub-datasets, "
            "not just their intersection"
        )
    for sid, brow in base_subs.items():
        if brow.get("anchor") != cand_subs[sid].get("anchor"):
            raise ValueError(
                f"anchor mismatch for {sid}; calibrate both scorecards with the same "
                "reference ceiling before comparing scores"
            )
    delta = round(cand["composite_score"] - base["composite_score"], 2)
    per_sub: dict[str, dict[str, Any]] = {}
    base_subs = {r["sub_id"]: r for r in base["subdatasets"]}
    for r in cand["subdatasets"]:
        b = base_subs.get(r["sub_id"])
        if b is None:
            continue
        per_sub[r["sub_id"]] = {
            "name_zh": r["name_zh"],
            "base": b["sub_score"],
            "cand": r["sub_score"],
            "delta": round(r["sub_score"] - b["sub_score"], 2),
        }
    per_dim: dict[str, dict[str, Any]] = {}
    for dim in DIMENSIONS:
        bs = base["dimensions"][dim].get("score")
        cs = cand["dimensions"][dim].get("score")
        if bs is None or cs is None:
            continue
        per_dim[dim] = {"name_zh": DIM_ZH[dim], "base": bs, "cand": cs, "delta": round(cs - bs, 2)}
    return {
        "base_service": base["service_label"],
        "cand_service": cand["service_label"],
        "hardware_profile": base["hardware_profile"],
        "composite_base": base["composite_score"],
        "composite_cand": cand["composite_score"],
        "composite_delta": delta,
        "verdict_zh": (
            f"同一硬件档位下综合指数 {delta:+.1f} 分"
            f"（{base['composite_score']:.1f} → {cand['composite_score']:.1f}）。"
        ),
        "per_dimension": per_dim,
        "per_subdataset": per_sub,
    }


# --- Composite ladder: simple -> complex sub-datasets (weights = difficulty) -----
COMPOSITE_LADDER: tuple[SubDataset, ...] = (
    SubDataset(
        sub_id="basic_short_chat",
        name_zh="短对话基线",
        tier=1,
        difficulty=1.0,
        capability_zh="验证服务最基础的可用性：短输入、短输出、无缓存复用",
        input_tokens=(512, 1024),
        output_tokens=128,
        ttft_sla_ms=800.0,
        tpot_sla_ms=35.0,
        prefix_reuse=0.0,
    ),
    SubDataset(
        sub_id="basic_batch_decode",
        name_zh="纯解码吞吐基线",
        tier=1,
        difficulty=1.0,
        capability_zh="验证解码阶段吞吐与吐字稳定性（长输出、短输入）",
        input_tokens=(256, 512),
        output_tokens=512,
        ttft_sla_ms=2000.0,
        tpot_sla_ms=50.0,
        prefix_reuse=0.0,
    ),
    SubDataset(
        sub_id="adv_longctx_rag",
        name_zh="长上下文 RAG",
        tier=2,
        difficulty=1.5,
        capability_zh="验证长上下文首字时延与 KV 显存墙（16K 输入 + 高前缀复用）",
        input_tokens=(12288, 16384),
        output_tokens=256,
        ttft_sla_ms=3000.0,
        tpot_sla_ms=50.0,
        prefix_reuse=0.8,
    ),
    SubDataset(
        sub_id="adv_code_agent",
        name_zh="代码 Agent 前缀复用",
        tier=2,
        difficulty=1.5,
        capability_zh="验证 Zipf 多租户前缀复用下的跨机缓存命中与头阻抑制",
        input_tokens=(8192, 16384),
        output_tokens=256,
        ttft_sla_ms=1500.0,
        tpot_sla_ms=50.0,
        prefix_reuse=0.8,
    ),
    SubDataset(
        sub_id="adv_multimodal",
        name_zh="多模态视觉交互",
        tier=2,
        difficulty=1.5,
        capability_zh="验证视觉编码与文本混跑的严格低时延（座舱级 SLA）",
        input_tokens=(3584, 4608),
        output_tokens=160,
        ttft_sla_ms=800.0,
        tpot_sla_ms=25.0,
        prefix_reuse=0.9,
        multimodal=True,
    ),
    SubDataset(
        sub_id="high_tidal_burst",
        name_zh="潮汐峰谷相变与在线自愈",
        tier=3,
        difficulty=2.0,
        capability_zh="验证峰谷剧变下的排队/空转抑制与在线故障零丢包自愈",
        input_tokens=(2048, 10240),
        output_tokens=192,
        ttft_sla_ms=1500.0,
        tpot_sla_ms=50.0,
        prefix_reuse=0.5,
        fault_injection=True,
    ),
    SubDataset(
        sub_id="high_hotspot_skew",
        name_zh="热点偏斜洪峰",
        tier=3,
        difficulty=2.0,
        capability_zh="验证高偏斜（Zipf α=1.3）热点打爆单卡时的调度相变能力",
        input_tokens=(7168, 10240),
        output_tokens=24,
        ttft_sla_ms=1500.0,
        tpot_sla_ms=50.0,
        prefix_reuse=0.9,
    ),
    SubDataset(
        sub_id="high_soak_elasticity",
        name_zh="长稳浸泡与弹性热切",
        tier=3,
        difficulty=2.0,
        capability_zh="验证长周期零错稳定性、显存防泄漏与在线 P↔D 热切",
        input_tokens=(2048, 4096),
        output_tokens=256,
        ttft_sla_ms=1500.0,
        tpot_sla_ms=50.0,
        prefix_reuse=0.5,
        fault_injection=True,
        soak_minutes=30.0,
    ),
)

LADDER_BY_ID: dict[str, SubDataset] = {s.sub_id: s for s in COMPOSITE_LADDER}

# Distinct per-sub-dataset colours for the stacked composite bar (colour-blind friendly).
SUB_COLORS: dict[str, str] = {
    "basic_short_chat": "#94a3b8",
    "basic_batch_decode": "#64748b",
    "adv_longctx_rag": "#163a5f",
    "adv_code_agent": "#1d4ed8",
    "adv_multimodal": "#0e7490",
    "high_tidal_burst": "#0f766e",
    "high_hotspot_skew": "#9a5b13",
    "high_soak_elasticity": "#a82828",
}


def build_stacked_bar(scorecard: dict[str, Any]) -> dict[str, Any]:
    """Decompose the composite score into per-sub-dataset segments that stack to the total.

    Each segment's width is that sub-dataset's difficulty-weighted contribution, scaled
    when a low-confidence composite cap applies, so segments sum to `composite_score`.
    """
    rows = scorecard["subdatasets"]
    dsum = sum(r["difficulty"] for r in rows)
    if dsum <= 0:
        raise ValueError("difficulty weights must be positive")
    segments: list[dict[str, Any]] = []
    cursor = 0.0
    raw_total = sum(r["difficulty"] * r["sub_score"] for r in rows) / dsum
    total = scorecard["composite_score"]
    scale = total / raw_total if raw_total > 0 else 1.0
    for r in rows:
        contribution = r["difficulty"] * r["sub_score"] / dsum * scale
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
