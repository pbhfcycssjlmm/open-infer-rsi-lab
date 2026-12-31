# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CC-Bench v2 Composite Scorecard: Artificial-Analysis-style service capability index.

Two-layer reporting for an inference *service* across a ladder of 100% commercial
sub-datasets ordered simple -> complex (technical micro-benches live on the drilldown
side for root-cause analysis, never mixed into the commercial score):

  Layer 1  one composite number + overall verdict (Service Capability Index, 0-100)
  Layer 2  per-dimension & per-subdataset breakdown with BOTH text verdicts and numbers

Scoring philosophy (pure business dimensions, zero magic curves):
  * 3 orthogonal business dimensions:
      - `sla` (60%): canonical SLA pass rate (`sla_pass_rate * 100`).
      - `throughput` (25%): per-die SLA-passing Goodput (`g = goodput / num_dies`).
        In leaderboard mode (`build_leaderboard`), scored relative to the best entry
        per sub-dataset (`100 * g / g_max`, best = 100).
      - `efficiency` (15%): physical `tok/MW`. In leaderboard mode, `100 * e / e_max`
        (best = 100); omitted cleanly when power is unsampled.
  * Confidence (rounds & spread) is reported separately as metadata; it NEVER caps or
    distorts scores or stacked bar segment widths.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, replace
import json
from pathlib import Path
from typing import Any

SCORECARD_SCHEMA_VERSION = "2.4.0"
DATASET_ID = "cc_bench_v2_scorecard"

TIER_ZH = {1: "基础能力", 2: "进阶能力", 3: "高阶能力"}

DIMENSIONS: tuple[str, ...] = (
    "sla",
    "throughput",
    "efficiency",
)
DIM_ZH = {
    "sla": "SLA 达标率",
    "throughput": "单卡并发承载",
    "efficiency": "物理能效",
}
DIM_WEIGHTS: dict[str, float] = {
    "sla": 0.60,
    "throughput": 0.25,
    "efficiency": 0.15,
}

# Transparent default relative per-die hardware TCO multipliers (H800 = 1.00x baseline).
# Customers can override these live in the Chuxin UI sliders with their own contract pricing.
DEFAULT_HW_RELATIVE_COST: dict[str, float] = {
    "nvidia_h800_141g_8die": 1.00,
    "atlas_a5_950dt_8die": 0.55,
    "atlas_a5_950dt_16die": 0.55,
    "atlas_a3_910c_8die": 0.35,
}

# Verified single-die empirical roofline baselines measured via `infer_rsi.bench.empirical_roofline`
# (BF16 Dense GEMM, MoE Grouped GEMM 8x512x2048x4096, HBM STREAM Copy/Triad 256/512 MiB).
# Shared across 8die / 16die profiles of the same silicon die.
_A3_910C_EMPIRICAL: dict[str, float] = {
    "gemm_peak_tflops": 302.341,        # 80.41% of 376.0 TFLOPs theoretical BF16
    "moe_grouped_gemm_tflops": 248.910, # 66.20% of 376.0 TFLOPs -> target_prefill_mfu_pct
    "hbm_stream_tb_s": 1.1913,          # 74.46% of 1.60 TB/s theoretical HBM
    "ridge_point_flops_per_byte": 253.79,
}
_A5_950DT_EMPIRICAL: dict[str, float] = {
    "gemm_peak_tflops": 397.712,        # 62.14% of 640.0 TFLOPs theoretical BF16
    "moe_grouped_gemm_tflops": 362.693, # 56.67% of 640.0 TFLOPs (91.2% of Dense) -> target_prefill_mfu_pct
    "hbm_stream_tb_s": 3.1174,          # 99.92% of 3.12 TB/s empirical STREAM lower bound
    "ridge_point_flops_per_byte": 127.58,
}
_H800_141G_EMPIRICAL: dict[str, float] = {
    "gemm_peak_tflops": 704.861,        # 71.27% of 989.0 TFLOPs theoretical BF16
    "moe_grouped_gemm_tflops": 632.071, # 63.91% of 989.0 TFLOPs -> target_prefill_mfu_pct
    "hbm_stream_tb_s": 4.2216,          # 87.95% of 4.80 TB/s official 141GB HBM3e spec
    "ridge_point_flops_per_byte": 166.97,
}

EMPIRICAL_ROOFLINE_SPEC: dict[str, dict[str, float]] = {
    "atlas_a3_910c_8die": _A3_910C_EMPIRICAL,
    "atlas_a3_910c_16die": _A3_910C_EMPIRICAL,
    "atlas_a5_950dt_8die": _A5_950DT_EMPIRICAL,
    "atlas_a5_950dt_16die": _A5_950DT_EMPIRICAL,
    "nvidia_h800_141g_8die": _H800_141G_EMPIRICAL,
    "nvidia_h800_141gb_hbm3e_2p2d": _H800_141G_EMPIRICAL,
}

# Physical per-die roofline specs: (bf16_tflops_per_die, hbm_bw_tb_s_per_die, target_prefill_mfu_pct)
# - `target_prefill_mfu_pct` is calibrated directly from single-die empirical MoE Grouped GEMM:
#     target_prefill_mfu_pct = round(moe_grouped_gemm_tflops / bf16_tflops_per_die * 100, 2)
#   replacing empirical heuristic 45/50/55% so `mfu_headroom_pct` is physically falsifiable.
# - `atlas_a5_950dt_*` HBM BW uses measured single-die STREAM peak 3.12 TB/s (3.1174 TB/s) as a
#   conservative lower bound because no authoritative official theoretical HBM bandwidth is published.
# - `nvidia_h800_141g_8die` HBM BW is corrected from 80GB 3.35 TB/s to 141GB HBM3e official 4.80 TB/s.
HW_ROOFLINE_SPEC: dict[str, tuple[float, float, float]] = {
    "atlas_a3_910c_8die": (376.0, 1.60, round(_A3_910C_EMPIRICAL["moe_grouped_gemm_tflops"] / 376.0 * 100.0, 2)),
    "atlas_a3_910c_16die": (376.0, 1.60, round(_A3_910C_EMPIRICAL["moe_grouped_gemm_tflops"] / 376.0 * 100.0, 2)),
    "atlas_a5_950dt_8die": (640.0, 3.12, round(_A5_950DT_EMPIRICAL["moe_grouped_gemm_tflops"] / 640.0 * 100.0, 2)),
    "atlas_a5_950dt_16die": (640.0, 3.12, round(_A5_950DT_EMPIRICAL["moe_grouped_gemm_tflops"] / 640.0 * 100.0, 2)),
    "nvidia_h800_141g_8die": (989.0, 4.80, round(_H800_141G_EMPIRICAL["moe_grouped_gemm_tflops"] / 989.0 * 100.0, 2)),
    "nvidia_h800_141gb_hbm3e_2p2d": (989.0, 4.80, round(_H800_141G_EMPIRICAL["moe_grouped_gemm_tflops"] / 989.0 * 100.0, 2)),
}


def _hw_die_family(hardware_profile: str) -> str:
    """Normalize die-count suffix (`_8die`/`_16die`) so single-die roofline specs are shared."""
    parts = hardware_profile.rsplit("_", 1)
    if len(parts) == 2 and parts[1].endswith("die") and parts[1][:-3].isdigit():
        return parts[0]
    return hardware_profile


def get_empirical_roofline(hardware_profile: str) -> dict[str, float] | None:
    """Return built-in single-die empirical roofline spec for `hardware_profile` (shared across die counts)."""
    if hardware_profile in EMPIRICAL_ROOFLINE_SPEC:
        return dict(EMPIRICAL_ROOFLINE_SPEC[hardware_profile])
    fam = _hw_die_family(hardware_profile)
    for k, v in EMPIRICAL_ROOFLINE_SPEC.items():
        if _hw_die_family(k) == fam:
            return dict(v)
    return None


def load_empirical_roofline_spec(
    source: str | Path | dict[str, Any],
) -> dict[str, dict[str, float]]:
    """Load optional Empirical Roofline calibration JSON/dict keyed by hardware_profile.

    Accepts either a single `empirical_roofline.py` report dict/file (containing
    `hardware_profile`, `gemm_peak_tflops`, `hbm_stream_tb_s`) or a multi-hardware
    mapping `{hardware_profile: {gemm_peak_tflops, hbm_stream_tb_s, ...}}`.
    """
    raw: Any = source
    if isinstance(source, (str, Path)):
        raw = json.loads(Path(source).read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError("Empirical roofline source must be a dict or JSON object file.")

    def _extract(entry: dict[str, Any]) -> dict[str, float]:
        out: dict[str, float] = {}
        for key in (
            "gemm_peak_tflops",
            "moe_grouped_gemm_tflops",
            "hbm_stream_tb_s",
            "ridge_point_flops_per_byte",
            "target_prefill_mfu_pct",
        ):
            val = entry.get(key)
            if isinstance(val, (int, float)) and not isinstance(val, bool) and float(val) > 0.0:
                out[key] = float(val)
        return out

    if "gemm_peak_tflops" in raw or "hbm_stream_tb_s" in raw:
        hw = str(raw.get("hardware_profile") or "").strip()
        if not hw:
            raise ValueError("Single empirical roofline report must define non-empty 'hardware_profile'.")
        return {hw: _extract(raw)}

    specs: dict[str, dict[str, float]] = {}
    for hw, val in raw.items():
        if isinstance(val, dict):
            parsed = _extract(val)
            if parsed:
                specs[str(hw)] = parsed
    return specs


def resolve_hw_roofline(
    hardware_profile: str,
    *,
    empirical_roofline: dict[str, Any] | str | Path | None = None,
) -> tuple[float, float, float]:
    """Return `(tflops_per_die, hbm_bw_tb_s_per_die, target_prefill_mfu_pct)` with optional empirical override."""
    tflops_die, bw_tb_s_die, target_mfu = HW_ROOFLINE_SPEC.get(hardware_profile, (0.0, 0.0, 45.0))
    if empirical_roofline is None:
        return tflops_die, bw_tb_s_die, target_mfu
    specs = load_empirical_roofline_spec(empirical_roofline)
    cal = specs.get(hardware_profile)
    if not cal:
        fam = _hw_die_family(hardware_profile)
        cal = next((v for k, v in specs.items() if _hw_die_family(k) == fam), None)
    if not cal:
        return tflops_die, bw_tb_s_die, target_mfu
    return (
        float(cal.get("gemm_peak_tflops", tflops_die)) if cal.get("gemm_peak_tflops", 0.0) > 0.0 else tflops_die,
        float(cal.get("hbm_stream_tb_s", bw_tb_s_die)) if cal.get("hbm_stream_tb_s", 0.0) > 0.0 else bw_tb_s_die,
        float(cal.get("target_prefill_mfu_pct", target_mfu)) if cal.get("target_prefill_mfu_pct", 0.0) > 0.0 else target_mfu,
    )

# Physical packaging: number of logical NPU/GPU dies per physical accelerator card.
# Atlas A3 (910C) is a dual-die module (2 dies per physical card); A5 (950DT) and H800 are 1 die/card.
HW_DIES_PER_CARD: dict[str, int] = {
    "atlas_a3_910c_4die": 2,
    "atlas_a3_910c_8die": 2,
    "atlas_a3_910c_16die": 2,
    "atlas_a5_950dt_8die": 1,
    "atlas_a5_950dt_16die": 1,
    "nvidia_h800_141g_8die": 1,
    "nvidia_h800_141gb_hbm3e_2p2d": 1,
}


def dies_per_card_for(hardware_profile: str) -> int:
    if hardware_profile in HW_DIES_PER_CARD:
        return HW_DIES_PER_CARD[hardware_profile]
    if "a3_910c" in hardware_profile or "910c" in hardware_profile:
        return 2
    return 1


def physical_cards_for(hardware_profile: str, num_dies: int) -> float:
    return max(float(max(int(num_dies), 1)) / float(dies_per_card_for(hardware_profile)), 0.5)

# Per-model active parameter & active weight specs: (prefill_active_b, decode_active_b, active_weight_gb)
MODEL_ROOFLINE_SPEC: dict[str, tuple[float, float, float]] = {
    "qwen4_35b_a3b": (3.0, 3.0, 1.8),
    "deepseek_v41_flash": (8.0, 16.0, 9.5),
}

# Detailed physics profiles (kv_bytes_per_token assumes BF16 cache unless overridden by caller).
MODEL_PHYSICS_PROFILES: dict[str, dict[str, float]] = {
    "qwen4_35b_a3b": {"prefill_active_b": 3.0, "decode_active_b": 3.0, "active_weight_gb": 1.8, "kv_bytes_per_token": 40_960.0},
    "qwen4-35b-a3b": {"prefill_active_b": 3.0, "decode_active_b": 3.0, "active_weight_gb": 1.8, "kv_bytes_per_token": 40_960.0},
    "deepseek_v41_flash": {"prefill_active_b": 8.0, "decode_active_b": 16.0, "active_weight_gb": 9.5, "kv_bytes_per_token": 70_272.0},
    "deepseek-v3": {"prefill_active_b": 37.0, "decode_active_b": 37.0, "active_weight_gb": 37.0, "kv_bytes_per_token": 70_272.0},
}


def compute_mfu_mbu(
    hardware_profile: str,
    *,
    num_dies: int,
    prompt_tok_s: float,
    output_tok_s: float,
    tpot_p95_ms: float = 0.0,
    cached_prompt_tok_s: float = 0.0,
    prefix_reuse_fallback: float = 0.0,
    avg_p_dies: float = 0.0,
    avg_d_dies: float = 0.0,
    active_params_b: float = 3.0,
    decode_active_params_b: float | None = None,
    active_weight_gb: float = 1.8,
    model_family: str = "",
    model_profile: str = "",
    avg_seq_len: float = 0.0,
    kv_bytes_per_token: float = 0.0,
    empirical_roofline: dict[str, Any] | str | Path | None = None,
) -> dict[str, float]:
    """Compute Effective & Physical GEMM MFU (%), Decode HBM MBU (%), and roofline headroom (%)."""
    prof_key = model_profile or model_family
    if prof_key and prof_key in MODEL_PHYSICS_PROFILES:
        spec = MODEL_PHYSICS_PROFILES[prof_key]
        active_params_b = spec["prefill_active_b"]
        decode_active_params_b = spec["decode_active_b"]
        active_weight_gb = spec["active_weight_gb"]
        if kv_bytes_per_token <= 0.0:
            kv_bytes_per_token = spec["kv_bytes_per_token"]
    elif model_family and model_family in MODEL_ROOFLINE_SPEC:
        p_b, d_b, w_gb = MODEL_ROOFLINE_SPEC[model_family]
        active_params_b = p_b
        decode_active_params_b = d_b
        active_weight_gb = w_gb
    d_active_b = active_params_b if decode_active_params_b is None else decode_active_params_b
    tflops_die, bw_tb_s_die, target_mfu = resolve_hw_roofline(
        hardware_profile, empirical_roofline=empirical_roofline
    )
    dies = max(int(num_dies), 1)
    if tflops_die <= 0.0:
        return {
            "prefill_mfu_pct": 0.0,
            "physical_mfu_pct": 0.0,
            "pool_prefill_mfu_pct": 0.0,
            "decode_mbu_pct": 0.0,
            "mfu_headroom_pct": 0.0,
        }
    p_tok_s = max(0.0, float(prompt_tok_s))
    o_tok_s = max(0.0, float(output_tok_s))
    raw_cached = max(0.0, float(cached_prompt_tok_s))
    if raw_cached > 0.0:
        c_tok_s = min(p_tok_s, raw_cached)
    elif prefix_reuse_fallback > 0.0:
        c_tok_s = p_tok_s * min(0.95, max(0.0, float(prefix_reuse_fallback)))
    else:
        c_tok_s = 0.0
    uncached_p_tok_s = max(0.0, p_tok_s - c_tok_s)
    p_flops_per_tok = 2.0 * active_params_b * 1e9
    d_flops_per_tok = 2.0 * d_active_b * 1e9
    eff_tflops = (p_tok_s * p_flops_per_tok + o_tok_s * d_flops_per_tok) / 1e12
    phys_tflops = (uncached_p_tok_s * p_flops_per_tok + o_tok_s * d_flops_per_tok) / 1e12
    mfu_pct = round(min(100.0, 100.0 * eff_tflops / (dies * tflops_die)), 2)
    phys_mfu_pct = round(min(100.0, 100.0 * phys_tflops / (dies * tflops_die)), 2)
    p_denom = float(avg_p_dies) if avg_p_dies > 0.1 else float(dies)
    pool_p_tflops = uncached_p_tok_s * p_flops_per_tok / 1e12
    pool_p_mfu = round(min(100.0, 100.0 * pool_p_tflops / (p_denom * tflops_die)), 2)
    # Decode HBM bandwidth: per-die step rate * active weight read + sequence-length-aware KV read traffic
    step_hz = (1000.0 / tpot_p95_ms) if tpot_p95_ms > 0.5 else 0.0
    d_denom = float(avg_d_dies) if avg_d_dies > 0.1 else max(1.0, float(dies) * 0.5)
    eff_kv_bytes = kv_bytes_per_token if kv_bytes_per_token > 0.0 else 40_960.0
    kv_read_gb_per_tok = (avg_seq_len * eff_kv_bytes / 1e9) if avg_seq_len > 0.0 else 0.004
    mbu_gb_s = step_hz * active_weight_gb + (o_tok_s / d_denom) * kv_read_gb_per_tok
    peak_bw_gb_s = bw_tb_s_die * 1000.0
    mbu_pct = round(min(100.0, 100.0 * mbu_gb_s / max(peak_bw_gb_s, 1e-6)), 2) if step_hz > 0 else 0.0
    headroom_base = pool_p_mfu if avg_p_dies > 0.1 else phys_mfu_pct
    headroom = round(max(0.0, target_mfu - headroom_base), 2)
    return {
        "prefill_mfu_pct": mfu_pct,
        "physical_mfu_pct": phys_mfu_pct,
        "pool_prefill_mfu_pct": pool_p_mfu,
        "decode_mbu_pct": mbu_pct,
        "mfu_headroom_pct": headroom,
    }

# Three unified, hardware-agnostic commercial SLA evaluation profiles:
#   - `standard`: frozen CC-Bench v2.1 per-request measured SLA & 60/25/15 weights.
#   - `ultra_low_latency`: tight 15ms TPOT P95 cockpit/voice tier via continuous factor min(1, (15/tpot_p95)^2).
#   - `economy_throughput`: batch/TCO priority weights (35/40/25) highlighting Goodput/TCO & tok/MW without inflating SLA.
SLA_PROFILES: dict[str, dict[str, Any]] = {
    "standard": {
        "name_zh": "标准在线（默认 · 冻结实测）",
        "tpot_strict_ms": None,
        "weights": {"sla": 0.60, "throughput": 0.25, "efficiency": 0.15},
    },
    "ultra_low_latency": {
        "name_zh": "极速交互（TPOT ≤ 15ms · 座舱/语音）",
        "tpot_strict_ms": 15.0,
        "weights": {"sla": 0.60, "throughput": 0.25, "efficiency": 0.15},
    },
    "economy_throughput": {
        "name_zh": "绿色高吞吐（批量/TCO · 35/40/25）",
        "tpot_strict_ms": None,
        "weights": {"sla": 0.35, "throughput": 0.40, "efficiency": 0.25},
    },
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
    ref_goodput_per_card: float = 0.0
    ref_tok_per_mw: float = 600_000.0
    itl_sla_ms: float = 0.0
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
    prompt_tok_s: float = 0.0
    cached_prompt_tok_s: float = 0.0
    output_tok_s: float = 0.0
    avg_p_dies: float = 0.0
    avg_d_dies: float = 0.0
    prefill_mfu_pct: float = 0.0
    physical_mfu_pct: float = 0.0
    pool_prefill_mfu_pct: float = 0.0
    decode_mbu_pct: float = 0.0
    mfu_headroom_pct: float = 0.0
    itl_p95_ms: float = 0.0
    itl_p99_ms: float = 0.0
    power_backend: str = "none"
    arrival_mode: str = "closed_loop"
    max_goodput_qps_at_slo: float = 0.0
    max_concurrent_users_at_slo: int = 0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _clamp(v: float, lo: float = 0.0, hi: float = 100.0) -> float:
    return round(max(lo, min(hi, v)), 2)


def grade_for(score: float) -> str:
    for floor, grade in GRADE_BANDS:
        if score >= floor:
            return grade
    return "D"


def _fmt1(v: float) -> str:
    """Half-up 1-decimal formatter matching JavaScript Number.prototype.toFixed(1)."""
    from decimal import Decimal, ROUND_HALF_UP

    return str(Decimal(str(v)).quantize(Decimal("0.1"), rounding=ROUND_HALF_UP))


def tpot_profile_factor(m: SubMeasurement, sla_profile: str = "standard") -> float:
    """Hardware-agnostic P95 TPOT compliance factor in (0, 1] for strict low-latency tiers."""
    prof = SLA_PROFILES.get(sla_profile)
    if prof is None:
        raise ValueError(f"Unknown sla_profile: {sla_profile!r} (expected one of {tuple(SLA_PROFILES)})")
    limit = prof["tpot_strict_ms"]
    if limit is None or m.tpot_p95_ms <= 0.0 or m.tpot_p95_ms <= limit:
        return 1.0
    ratio = limit / m.tpot_p95_ms
    return max(0.0, min(1.0, ratio * ratio))


def score_sla(m: SubMeasurement, *, sla_profile: str = "standard") -> float:
    """SLA pass rate (0-100). Errors, dropped packets & degenerate outputs fail SLA."""
    return _clamp(m.sla_pass_rate * tpot_profile_factor(m, sla_profile) * 100.0)


def _half_sat(val: float, ref: float) -> float:
    """Smooth, uncapped, strictly monotonic 0-100 mapping: val == ref -> 50.0."""
    if val <= 0.0 or ref <= 0.0:
        return 0.0
    return _clamp(100.0 * val / (val + ref))


def score_throughput(
    m: SubMeasurement,
    sub: SubDataset,
    a: Anchor | None = None,
    *,
    peer_max_per_die: float | None = None,
    sla_profile: str = "standard",
    hw_cost_factor: float = 1.0,
    unit_mode: str = "die",
) -> float:
    """Pillar 2: per-die or per-physical-card (or per-TCO-unit) Goodput. Best-in-leaderboard=100 when peer_max given."""
    cost = max(float(hw_cost_factor), 1e-6)
    denom = physical_cards_for(m.hardware_profile, m.num_dies) if unit_mode == "card" else float(max(int(m.num_dies), 1))
    per_unit = (m.effective_goodput_qps / denom) * tpot_profile_factor(m, sla_profile) / cost
    if peer_max_per_die is not None:
        return _clamp(per_unit / peer_max_per_die * 100.0) if peer_max_per_die > 0 else 0.0
    if a is not None and a.calibrated and a.ref_goodput_qps > 0:
        ref = a.ref_goodput_qps
    elif unit_mode == "card":
        ref = sub.ref_goodput_per_card if sub.ref_goodput_per_card > 0 else sub.ref_goodput_per_die * 2.0
    else:
        ref = sub.ref_goodput_per_die
    return _half_sat(per_unit, ref)


def score_efficiency(
    m: SubMeasurement,
    sub: SubDataset,
    a: Anchor | None = None,
    *,
    peer_max_tok_per_mw: float | None = None,
) -> float | None:
    """Pillar 3 (15%): physical tok/MW. Best-in-leaderboard=100 when peer_max_tok_per_mw given."""
    if m.tok_per_mw <= 0:
        return None
    if peer_max_tok_per_mw is not None:
        return _clamp(m.tok_per_mw / peer_max_tok_per_mw * 100.0) if peer_max_tok_per_mw > 0 else 0.0
    ref = a.ref_tok_per_mw if (a is not None and a.calibrated and a.ref_tok_per_mw > 0) else sub.ref_tok_per_mw
    return _half_sat(m.tok_per_mw, ref)


def confidence_for(m: SubMeasurement) -> str:
    """Repeatability metadata; reported independently and NEVER distorts scores."""
    if m.rounds >= 3 and m.spread_pct <= 15.0:
        return "high"
    if m.rounds >= 2 and m.spread_pct <= 30.0:
        return "medium"
    return "low"


def score_subdataset(
    sub: SubDataset,
    m: SubMeasurement,
    anchor: Anchor | None = None,
    *,
    peer_max_per_die: float | None = None,
    peer_max_tok_per_mw: float | None = None,
    sla_profile: str = "standard",
    hw_cost_factor: float = 1.0,
    unit_mode: str = "die",
) -> dict[str, Any]:
    """Score one commercial sub-dataset across the 3 orthogonal business pillars."""
    if sub.sub_id != m.sub_id:
        raise ValueError(f"sub_id mismatch: {sub.sub_id!r} vs {m.sub_id!r}")
    weights = SLA_PROFILES[sla_profile]["weights"]
    eff = score_efficiency(m, sub, anchor, peer_max_tok_per_mw=peer_max_tok_per_mw)
    dims: dict[str, float | None] = {
        "sla": score_sla(m, sla_profile=sla_profile),
        "throughput": score_throughput(
            m,
            sub,
            anchor,
            peer_max_per_die=peer_max_per_die,
            sla_profile=sla_profile,
            hw_cost_factor=hw_cost_factor,
            unit_mode=unit_mode,
        ),
        "efficiency": eff,
    }
    # Service Capability composite NEVER re-normalizes when physical power is absent,
    # guaranteeing identical scoring weights across H800, A3, A5, and black-box APIs.
    svc_wsum = weights["sla"] + weights["throughput"]
    service_score = (
        weights["sla"] * float(dims["sla"]) + weights["throughput"] * float(dims["throughput"])
    ) / max(svc_wsum, 1e-6)
    with_eff_score: float | None = None
    if eff is not None:
        w_all = weights["sla"] + weights["throughput"] + weights["efficiency"]
        with_eff_score = round(
            (weights["sla"] * float(dims["sla"]) + weights["throughput"] * float(dims["throughput"]) + weights["efficiency"] * eff) / max(w_all, 1e-6),
            2,
        )
    weighted = service_score
    conf = confidence_for(m)
    cost = max(float(hw_cost_factor), 1e-6)
    gp_die = m.effective_goodput_qps / max(int(m.num_dies), 1)
    dpc = dies_per_card_for(m.hardware_profile)
    num_cards = physical_cards_for(m.hardware_profile, m.num_dies)
    gp_card = m.effective_goodput_qps / num_cards
    gp_base = gp_card if unit_mode == "card" else gp_die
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
        "service_score": round(service_score, 2),
        "efficiency_score": eff,
        "sub_score_with_efficiency": with_eff_score,
        "goodput_per_die": round(gp_die, 4),
        "goodput_per_card": round(gp_card, 4),
        "num_cards": round(num_cards, 2),
        "dies_per_card": dpc,
        "goodput_per_tco": round(gp_base * tpot_profile_factor(m, sla_profile) / cost, 4),
        "sub_score": round(weighted, 2),
        "grade": grade_for(weighted),
        "confidence": conf,
        "rounds": m.rounds,
        "spread_pct": round(m.spread_pct, 2),
        "measured": m.to_dict(),
        "anchor": anchor.to_dict() if anchor else None,
    }


def _dim_verdict_zh(dim: str, score: float | None, rows: list[dict[str, Any]]) -> str:
    """One concise Chinese sentence for a business pillar backed by real numbers."""
    if score is None:
        return f"{DIM_ZH[dim]}未采集物理功耗（标为 N/A，不改变主分权重）。"
    band = "优秀" if score >= 90 else "良好" if score >= 80 else "及格" if score >= 70 else "偏弱"
    valid = [r for r in rows if r["dimensions"][dim] is not None]
    worst = min(valid, key=lambda r: r["dimensions"][dim])
    best = max(valid, key=lambda r: r["dimensions"][dim])
    if worst["sub_id"] == best["sub_id"]:
        return f"{DIM_ZH[dim]}整体{band}（{_fmt1(score)} 分），各子集表现均衡。"
    return (
        f"{DIM_ZH[dim]}整体{band}（{_fmt1(score)} 分）；最强在「{best['name_zh']}」"
        f"（{_fmt1(best['dimensions'][dim])} 分），最弱在「{worst['name_zh']}」"
        f"（{_fmt1(worst['dimensions'][dim])} 分）。"
    )


def build_scorecard(
    subs: list[SubDataset],
    measurements: list[SubMeasurement],
    anchors: list[Anchor] | None = None,
    *,
    hardware_profile: str,
    service_label: str,
    peer_max_by_sub: dict[str, tuple[float, float]] | None = None,
    sla_profile: str = "standard",
    hw_cost_factor: float = 1.0,
    unit_mode: str = "die",
) -> dict[str, Any]:
    """Aggregate commercial sub-dataset scores into one composite index + multi-dim report.

    When `peer_max_by_sub` is supplied (`{sub_id: (max_goodput_metric, max_tok_per_mw)}`),
    throughput and efficiency are normalized dynamically against the best-in-leaderboard
    entry (= 100.0).
    """
    if not subs:
        raise ValueError("subs must not be empty")
    if sla_profile not in SLA_PROFILES:
        raise ValueError(f"Unknown sla_profile: {sla_profile!r}")
    weights = SLA_PROFILES[sla_profile]["weights"]
    meas_by_id = {m.sub_id: m for m in measurements}
    anchor_by_key = {(a.sub_id, a.hardware_profile): a for a in (anchors or [])}
    missing = [s.sub_id for s in subs if s.sub_id not in meas_by_id]
    if missing:
        raise ValueError(f"missing measurements for sub-datasets: {missing}")

    rows: list[dict[str, Any]] = []
    for s in subs:
        m = meas_by_id[s.sub_id]
        needs_backfill = m.pool_prefill_mfu_pct <= 0.0 and m.decode_mbu_pct <= 0.0
        needs_apc_discount = s.prefix_reuse > 0.0 and m.cached_prompt_tok_s <= 0.0 and m.prompt_tok_s > 0.0
        if (needs_backfill or needs_apc_discount) and (m.prompt_tok_s > 0.0 or m.output_tok_s > 0.0):
            mfu = compute_mfu_mbu(
                hardware_profile,
                num_dies=m.num_dies,
                prompt_tok_s=m.prompt_tok_s,
                output_tok_s=m.output_tok_s,
                tpot_p95_ms=m.tpot_p95_ms,
                cached_prompt_tok_s=m.cached_prompt_tok_s,
                prefix_reuse_fallback=s.prefix_reuse,
                avg_p_dies=m.avg_p_dies,
                avg_d_dies=m.avg_d_dies,
            )
            m = replace(m, **mfu)
        anchor = anchor_by_key.get((s.sub_id, hardware_profile))
        p_g, p_e = peer_max_by_sub[s.sub_id] if (peer_max_by_sub and s.sub_id in peer_max_by_sub) else (None, None)
        rows.append(
            score_subdataset(
                s,
                m,
                anchor,
                peer_max_per_die=p_g,
                peer_max_tok_per_mw=p_e,
                sla_profile=sla_profile,
                hw_cost_factor=hw_cost_factor,
                unit_mode=unit_mode,
            )
        )

    dsum = sum(r["difficulty"] for r in rows)
    if dsum <= 0:
        raise ValueError("difficulty weights must be positive")
    composite = round(sum(r["difficulty"] * r["sub_score"] for r in rows) / dsum, 2)
    eff_rows = [(r["difficulty"], r["sub_score_with_efficiency"]) for r in rows if r.get("sub_score_with_efficiency") is not None]
    composite_with_eff = (
        round(sum(d * s for d, s in eff_rows) / sum(d for d, _ in eff_rows), 2)
        if len(eff_rows) == len(rows) and eff_rows
        else None
    )
    conf_rank = {"low": 0, "medium": 1, "high": 2}
    overall_conf = min((r["confidence"] for r in rows), key=lambda c: conf_rank[c])

    dimensions: dict[str, dict[str, Any]] = {}
    for dim in DIMENSIONS:
        vals = [(r["difficulty"], r["dimensions"][dim]) for r in rows if r["dimensions"][dim] is not None]
        if not vals:
            dimensions[dim] = {
                "name_zh": DIM_ZH[dim],
                "score": None,
                "grade": "—",
                "verdict_zh": _dim_verdict_zh(dim, None, rows),
                "weight": weights[dim],
            }
            continue
        w = sum(d for d, _ in vals)
        dim_score = round(sum(d * v for d, v in vals) / w, 2)
        dimensions[dim] = {
            "name_zh": DIM_ZH[dim],
            "score": dim_score,
            "grade": grade_for(dim_score),
            "verdict_zh": _dim_verdict_zh(dim, dim_score, rows),
            "weight": weights[dim],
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
        f"各子集表现均衡（均在 {_fmt1(weakest['sub_score'])} 分附近）。"
        if spread < 0.05
        else f"最强子集「{strongest['name_zh']}」{_fmt1(strongest['sub_score'])} 分，"
        f"最弱子集「{weakest['name_zh']}」{_fmt1(weakest['sub_score'])} 分。"
    )
    verdict = (
        f"综合服务能力指数 {_fmt1(composite)} 分（{grade_for(composite)} 级 · "
        f"总计 {total_reqs} 请求、报错 {total_errs} 次 · 置信度 {overall_conf}）。" + range_zh
    )
    peak_pool_mfu = round(max((float(r["measured"].get("pool_prefill_mfu_pct") or 0.0) for r in rows), default=0.0), 2)
    peak_decode_mbu = round(max((float(r["measured"].get("decode_mbu_pct") or 0.0) for r in rows), default=0.0), 2)
    out: dict[str, Any] = {
        "schema_version": SCORECARD_SCHEMA_VERSION,
        "dataset_id": DATASET_ID,
        "service_label": service_label,
        "hardware_profile": hardware_profile,
        "composite_score": composite,
        "composite_grade": grade_for(composite),
        "service_score": composite,
        "composite_with_efficiency_score": composite_with_eff,
        "efficiency_decoupled": True,
        "confidence": overall_conf,
        "total_requests": total_reqs,
        "total_errors": total_errs,
        "pool_prefill_mfu_pct": peak_pool_mfu,
        "decode_mbu_pct": peak_decode_mbu,
        "verdict_zh": verdict,
        "dimensions": dimensions,
        "tiers": tiers,
        "subdatasets": rows,
        "weakest_sub_id": weakest["sub_id"],
        "strongest_sub_id": strongest["sub_id"],
        "subdataset_count": len(rows),
        "unit_mode": unit_mode,
        "normalization_mode": "leaderboard_best_100" if peer_max_by_sub else "standalone_half_sat",
    }
    sub_ids_set = {s.sub_id for s in subs}
    if sub_ids_set and sub_ids_set.issubset(set(AD6_LADDER_BY_ID)):
        out["exam_profile"] = "ad_6_unified"
        out["prerequisite_gates"] = dict(AD6_PREREQUISITE_GATES)
        out["offline_certifications"] = list(AD6_OFFLINE_CERTIFICATIONS)
    return out


def build_leaderboard(
    subs: list[SubDataset],
    entries: list[dict[str, Any]],
    *,
    sla_profile: str = "standard",
    hw_cost_map: dict[str, float] | None = None,
    unit_mode: str = "die",
) -> dict[str, Any]:
    """Score multiple services/stages together with per-subdataset best-in-class = 100.

    Each item in `entries` must contain:
      `entry_id`, `service_label`, `hardware_profile`, `measurements` (list[SubMeasurement]).
    Optional `hw_cost_map` normalizes Goodput per TCO unit (`goodput_per_unit / cost_factor`),
    `unit_mode` selects `"die"` (default) or `"card"` (physical-card alignment: 1x A3 dual-die card = 2 dies),
    and `sla_profile` selects `standard`, `ultra_low_latency` (15ms TPOT), or `economy_throughput`.
    """
    if not entries:
        raise ValueError("entries must not be empty")
    if sla_profile not in SLA_PROFILES:
        raise ValueError(f"Unknown sla_profile: {sla_profile!r}")
    if unit_mode not in ("die", "card"):
        raise ValueError(f"Unknown unit_mode: {unit_mode!r}")
    peer_max: dict[str, tuple[float, float]] = {}
    leaders: dict[str, dict[str, Any]] = {}
    for s in subs:
        best_g, best_g_id = 0.0, ""
        best_e, best_e_id = 0.0, ""
        for ent in entries:
            m = next((x for x in ent["measurements"] if x.sub_id == s.sub_id), None)
            if m is None:
                continue
            cost = max(float((hw_cost_map or {}).get(ent["hardware_profile"], 1.0)), 1e-6)
            denom = physical_cards_for(ent["hardware_profile"], m.num_dies) if unit_mode == "card" else float(max(int(m.num_dies), 1))
            g = (m.effective_goodput_qps / denom) * tpot_profile_factor(m, sla_profile) / cost
            if g > best_g:
                best_g, best_g_id = g, ent["entry_id"]
            if m.tok_per_mw > best_e:
                best_e, best_e_id = m.tok_per_mw, ent["entry_id"]
        peer_max[s.sub_id] = (best_g, best_e)
        leaders[s.sub_id] = {
            "best_goodput_per_die": round(best_g, 4),
            "best_goodput_per_unit": round(best_g, 4),
            "best_goodput_entry_id": best_g_id,
            "best_tok_per_mw": round(best_e, 1),
            "best_efficiency_entry_id": best_e_id,
        }
    cards: list[dict[str, Any]] = []
    for ent in entries:
        cost = max(float((hw_cost_map or {}).get(ent["hardware_profile"], 1.0)), 1e-6)
        card = build_scorecard(
            subs,
            ent["measurements"],
            hardware_profile=ent["hardware_profile"],
            service_label=ent["service_label"],
            peer_max_by_sub=peer_max,
            sla_profile=sla_profile,
            hw_cost_factor=cost,
            unit_mode=unit_mode,
        )
        card["entry_id"] = ent["entry_id"]
        card["hw_cost_factor"] = round(cost, 3)
        card["unit_mode"] = unit_mode
        card["dies_per_card"] = dies_per_card_for(ent["hardware_profile"])
        if isinstance(ent.get("metadata"), dict):
            card["metadata"] = dict(ent["metadata"])
        for wk in ("mm_warmup_frames", "mm_warmup_per_prefill"):
            if wk in ent:
                card[wk] = ent[wk]
        card["stacked_bar"] = build_stacked_bar(card)
        cards.append(card)
    cards.sort(key=lambda c: c["composite_score"], reverse=True)
    for rank, c in enumerate(cards, start=1):
        c["rank"] = rank
    warmed_ids: list[str] = []
    cold_ids: list[str] = []
    for c in cards:
        meta = c.get("metadata") if isinstance(c.get("metadata"), dict) else {}
        w_val = 0
        for raw in (c.get("mm_warmup_frames"), c.get("mm_warmup_per_prefill"), meta.get("mm_warmup_frames"), meta.get("mm_warmup_per_prefill")):
            if raw is not None and not isinstance(raw, bool):
                try:
                    if int(raw) > 0:
                        w_val = int(raw)
                        break
                except (TypeError, ValueError):
                    pass
        if w_val > 0:
            warmed_ids.append(str(c["entry_id"]))
        else:
            cold_ids.append(str(c["entry_id"]))
    warnings: list[dict[str, str]] = []
    if warmed_ids and cold_ids:
        warnings.append(
            {
                "severity": "should_fix",
                "code": "MIXED_WARMUP_COHORT",
                "title": f"Leaderboard mixes warmed ({len(warmed_ids)}) and cold/legacy ({len(cold_ids)}) arms",
                "detail": (
                    f"Warmed: {', '.join(warmed_ids)} vs cold/unwarmed: {', '.join(cold_ids)}. "
                    "Separate post-readiness warmed arms from legacy cold-boot arms."
                ),
            }
        )
    return {
        "schema_version": SCORECARD_SCHEMA_VERSION,
        "dataset_id": DATASET_ID,
        "normalization_mode": "leaderboard_best_100_tco" if hw_cost_map else "leaderboard_best_100",
        "unit_mode": unit_mode,
        "sla_profile": sla_profile,
        "hw_cost_map": dict(hw_cost_map) if hw_cost_map else None,
        "entry_count": len(cards),
        "leaders": leaders,
        "entries": cards,
        "warnings": warnings,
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
    per_dim = {}
    for dim in DIMENSIONS:
        if dim in base["dimensions"] and dim in cand["dimensions"]:
            b_sc = base["dimensions"][dim]["score"]
            c_sc = cand["dimensions"][dim]["score"]
            per_dim[dim] = {
                "name_zh": DIM_ZH[dim],
                "base": b_sc,
                "cand": c_sc,
                "delta": None if (b_sc is None or c_sc is None) else round(c_sc - b_sc, 2),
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

# --- AD-6 Unified Autonomous Driving & Smart Cockpit Benchmark (6 sub-datasets, sum=1.00) ---
AD6_PREREQUISITE_GATES: dict[str, dict[str, Any]] = {
    "mme_2374": {
        "name_zh": "全量 MME 2,374 题精度硬门禁",
        "required_questions": 2374,
        "min_score": 2120.64,
        "max_errors": 0,
        "enable_thinking": False,
        "veto": True,
    },
    "cockpit_200_func_call": {
        "name_zh": "座舱 200 车控 Function-Call AST 回归门禁",
        "required_cases": 200,
        "min_pass_rate": 0.99,
        "max_errors": 0,
        "veto": True,
    },
    "anti_cheat_and_warmup": {
        "name_zh": "6 道防作弊硬门禁 + 首轮预热丢弃稳态验收",
        "anti_cheat_gates": 6,
        "round_1_warmup_discard": True,
        "forbid_synthetic_vision": True,
        "veto": True,
    },
}

AD6_OFFLINE_CERTIFICATIONS: tuple[str, ...] = (
    "512k_to_1m_driving_log_replay",
)

AD6_LADDER: tuple[SubDataset, ...] = (
    SubDataset(
        sub_id="ad_1_short_cmd",
        name_zh="高频短交互与车控响应",
        tier=1,
        difficulty=0.15,
        capability_zh="真实车控语音与 Function-Call 响应（128–512 输入、128 输出、0% 纯冷缓存）",
        input_tokens=(128, 512),
        output_tokens=128,
        ttft_sla_ms=800.0,
        tpot_sla_ms=35.0,
        ref_goodput_per_die=1.5,
        ref_goodput_per_card=3.0,
        ref_tok_per_mw=600_000.0,
        itl_sla_ms=80.0,
        prefix_reuse=0.0,
        data_source_type="ad6_short_cmd",
        drilldown_tech_bench="tech_short_decode_roofline",
    ),
    SubDataset(
        sub_id="ad_2_long_gen",
        name_zh="长篇播报与连续吐字稳态",
        tier=1,
        difficulty=0.10,
        capability_zh="真实故障排查与行程播报连续长吐字稳态（256–512 输入、512 输出、0% 纯冷缓存）",
        input_tokens=(256, 512),
        output_tokens=512,
        ttft_sla_ms=2000.0,
        tpot_sla_ms=50.0,
        ref_goodput_per_die=0.8,
        ref_goodput_per_card=1.6,
        ref_tok_per_mw=800_000.0,
        itl_sla_ms=120.0,
        prefix_reuse=0.0,
        data_source_type="ad6_long_gen",
        drilldown_tech_bench="tech_fa3_vs_fia_micro",
    ),
    SubDataset(
        sub_id="ad_3_vision_cockpit",
        name_zh="车端多模态视觉并发",
        tier=2,
        difficulty=0.25,
        capability_zh="真实 4 路 1080P 环视实拍（PandaSet CC BY 4.0 / nuScenes，实测 ~8,198 tokens）+ 文本并发，校验 2.5s 首字与低抖动吐字",
        input_tokens=(6144, 9216),
        output_tokens=160,
        ttft_sla_ms=2500.0,
        tpot_sla_ms=30.0,
        ref_goodput_per_die=0.8,
        ref_goodput_per_card=1.6,
        ref_tok_per_mw=500_000.0,
        itl_sla_ms=75.0,
        prefix_reuse=0.0,
        multimodal=True,
        data_source_type="ad6_vision_cockpit",
        drilldown_tech_bench="tech_media_url_prefix_weight",
    ),
    SubDataset(
        sub_id="ad_4_longctx_hol",
        name_zh="长文手册/复盘与抗队头阻塞",
        tier=2,
        difficulty=0.20,
        capability_zh="短车控（512，TTFT≤800ms）与长手册/冷行车日志（16K–32K，TTFT≤3000ms）同池混跑分档判定 SLA",
        input_tokens=(512, 32768),
        output_tokens=192,
        ttft_sla_ms=3000.0,
        tpot_sla_ms=50.0,
        ref_goodput_per_die=1.0,
        ref_goodput_per_card=2.0,
        ref_tok_per_mw=600_000.0,
        itl_sla_ms=120.0,
        prefix_reuse=0.5,
        data_source_type="ad6_longctx_hol",
        drilldown_tech_bench="tech_lane_isolation_hol",
    ),
    SubDataset(
        sub_id="ad_5_fleet_hotspot",
        name_zh="车队多租户热点与前缀复用",
        tier=3,
        difficulty=0.15,
        capability_zh="Zipf α=1.3 车队多租户热点洪峰，共享 24 项车控 Schema 与突发天气/拥堵 V2X 预警（APC 90%）",
        input_tokens=(7168, 10240),
        output_tokens=128,
        ttft_sla_ms=1500.0,
        tpot_sla_ms=50.0,
        ref_goodput_per_die=1.8,
        ref_goodput_per_card=3.6,
        ref_tok_per_mw=600_000.0,
        itl_sla_ms=120.0,
        prefix_reuse=0.9,
        data_source_type="ad6_fleet_hotspot",
        drilldown_tech_bench="tech_srbring_fanout_crossover",
    ),
    SubDataset(
        sub_id="ad_6_tidal_elastic",
        name_zh="早晚高峰潮汐弹性切换",
        tier=3,
        difficulty=0.15,
        capability_zh="纯黑盒车联网潮汐流量在早晚高峰长预填（12K–16K）与夜间长复盘（512 tok）间相变轮换",
        input_tokens=(128, 16384),
        output_tokens=512,
        ttft_sla_ms=2500.0,
        tpot_sla_ms=50.0,
        ref_goodput_per_die=0.8,
        ref_goodput_per_card=1.6,
        ref_tok_per_mw=500_000.0,
        itl_sla_ms=120.0,
        prefix_reuse=0.0,
        fault_injection=False,
        data_source_type="ad6_tidal_elastic",
        drilldown_tech_bench="tech_o35_kv_both_rebind_probe",
    ),
)

AD6_LADDER_BY_ID: dict[str, SubDataset] = {s.sub_id: s for s in AD6_LADDER}
ALL_SUBDATASETS_BY_ID: dict[str, SubDataset] = {**LADDER_BY_ID, **AD6_LADDER_BY_ID}

# Business-aligned Exam Profiles: select the exact commercial sub-datasets matching
# the model's target production workload (raw 8-subset manifests stay archived for audit).
EXAM_PROFILES: dict[str, dict[str, Any]] = {
    "qwen4_multimodal_online": {
        "name_zh": "Qwen4 多模态在线业务考卷（7 场景 · 不含 Coding Agent）",
        "sub_ids": (
            "basic_short_chat",
            "basic_batch_decode",
            "adv_longctx_rag",
            "adv_multimodal",
            "high_hotspot_skew",
            "high_mixed_interference",
            "high_tidal_phase_shift",
        ),
        "excluded_sub_ids": ("adv_code_agent",),
        "rationale_zh": "Qwen4-35B-A3B 瞄准在线对话、长文 RAG、视觉多模态、热点洪峰与潮汐弹性，不以 Coding Agent 为主战场，故剔除 adv_code_agent。",
    },
    "full_8_suite": {
        "name_zh": "全量 8 场景归档考卷（含 Coding Agent）",
        "sub_ids": tuple(s.sub_id for s in COMPOSITE_LADDER),
        "excluded_sub_ids": (),
        "rationale_zh": "保留全部 8 商业子集，供 Coding/Agent 旗舰模型与历史全量归档对照。",
    },
    "ad_6_unified": {
        "name_zh": "智驾云推理统一考卷（AD-6 · 6 场景 1 对 1 · 单物理卡对齐）",
        "sub_ids": tuple(s.sub_id for s in AD6_LADDER),
        "excluded_sub_ids": (),
        "default_unit_mode": "card",
        "prerequisite_gates": AD6_PREREQUISITE_GATES,
        "offline_certifications": AD6_OFFLINE_CERTIFICATIONS,
        "rationale_zh": "面向智能驾驶与智能座舱云推理服务的 6 维严格 1 对 1 统一考卷（权重和 1.00），叠加 3 项前置一票否决精度/合规门禁与 512K–1M 离线日志复盘认证。",
    },
}


def ladder_for_exam(exam_profile: str = "qwen4_multimodal_online") -> tuple[SubDataset, ...]:
    """Return the ordered commercial sub-dataset ladder for a named Exam Profile."""
    prof = EXAM_PROFILES.get(exam_profile)
    if prof is None:
        raise ValueError(f"Unknown exam_profile: {exam_profile!r} (expected one of {tuple(EXAM_PROFILES)})")
    return tuple(ALL_SUBDATASETS_BY_ID[sid] for sid in prof["sub_ids"])

SUB_COLORS: dict[str, str] = {
    "basic_short_chat": "#94a3b8",
    "basic_batch_decode": "#64748b",
    "adv_longctx_rag": "#163a5f",
    "adv_code_agent": "#1d4ed8",
    "adv_multimodal": "#0e7490",
    "high_hotspot_skew": "#9a5b13",
    "high_mixed_interference": "#0f766e",
    "high_tidal_phase_shift": "#a82828",
    "ad_1_short_cmd": "#3b82f6",
    "ad_2_long_gen": "#6366f1",
    "ad_3_vision_cockpit": "#0891b2",
    "ad_4_longctx_hol": "#0f766e",
    "ad_5_fleet_hotspot": "#d97706",
    "ad_6_tidal_elastic": "#dc2626",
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
