# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Automated RSI pre-gates: Decode Roofline Headroom & Speculation Upside Oracle.

Prior-art attribution:
- Methodology patterns inspired by `roofline-bytes-per-token-decode-model` and
  `speculation-upside-oracle` in `lxe/inference-optimization` (CC0-1.0), adapted
  for Ascend Atlas A3 (910C) SuperKernel boundaries and MTP speculative decoding.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

_SUPERKERNEL_PREFIXES = ("sk_", "TextGatedResidual", "GroupedMatmul")


def audit_decode_roofline(
    top_ops: Sequence[Mapping[str, Any]],
    *,
    total_kern_ms: float,
    launch_floor_us: float = 3.5,
    min_headroom_pct: float = 1.0,
) -> dict[str, Any]:
    """Rank profile hotspots by SuperKernel boundary safety and realistic headroom.

    Filters out kernels that sit inside SuperKernel boundaries (`NO_TOUCH`),
    already sit at the Ascend launch floor (`avg_us <= launch_floor_us * 1.2`),
    or contribute less than `min_headroom_pct` of total decode time.
    """
    denom = max(float(total_kern_ms), 1e-6)
    ranked: list[dict[str, Any]] = []
    for op in top_ops:
        name = str(op.get("name", ""))
        ms = float(op.get("ms", 0.0))
        cnt = max(int(op.get("n", 1)), 1)
        avg_us = float(op.get("avg_us", ms * 1000.0 / cnt))
        share_pct = ms / denom * 100.0
        inside_sk = any(tok in name for tok in _SUPERKERNEL_PREFIXES)
        if inside_sk:
            status = "NO_TOUCH_SUPERKERNEL"
            est_max_gain_pct = 0.0
        elif avg_us <= launch_floor_us * 1.2:
            status = "LAUNCH_FLOOR_BOUND"
            est_max_gain_pct = 0.0
        else:
            reducible = max(0.0, (avg_us - launch_floor_us) / avg_us)
            est_max_gain_pct = round(share_pct * min(0.55, reducible), 2)
            status = "ELIGIBLE" if est_max_gain_pct >= min_headroom_pct else "LOW_HEADROOM"
        ranked.append(
            {
                "name": name,
                "ms": round(ms, 3),
                "n": cnt,
                "avg_us": round(avg_us, 2),
                "share_pct": round(share_pct, 2),
                "est_max_gain_pct": est_max_gain_pct,
                "status": status,
            }
        )
    ranked.sort(key=lambda r: (-r["est_max_gain_pct"], -r["ms"]))
    eligible = [r for r in ranked if r["status"] == "ELIGIBLE"]
    return {
        "total_kern_ms": round(denom, 3),
        "launch_floor_us": launch_floor_us,
        "eligible_count": len(eligible),
        "eligible": eligible,
        "all_ranked": ranked,
    }


def evaluate_speculation_oracle(
    *,
    step_ms: float,
    accept_rate: float,
    draft_saving_ms: float,
    draft_coverage: float = 1.0,
    num_spec_tokens: int = 1,
) -> dict[str, Any]:
    """Compute exact speculation throughput delta & break-even draft coverage.

    Models expected committed tokens per verify step as the truncated geometric
    series sum_{i=0..K} (alpha_eff)^i where alpha_eff = accept_rate * draft_coverage,
    and step wall time as step_ms - num_spec_tokens * draft_saving_ms.
    """
    k = max(1, int(num_spec_tokens))
    a0 = min(max(float(accept_rate), 0.0), 0.9999)
    cov = min(max(float(draft_coverage), 0.0), 1.0)
    base_step = max(float(step_ms), 1e-6)
    cand_step = max(base_step - k * float(draft_saving_ms), 1e-6)

    def _exp_toks(alpha: float) -> float:
        total = 1.0
        p = 1.0
        for _ in range(k):
            p *= alpha
            total += p
        return total

    base_toks = _exp_toks(a0)
    cand_toks = _exp_toks(a0 * cov)
    base_tps = base_toks * 1000.0 / base_step
    cand_tps = cand_toks * 1000.0 / cand_step
    net_gain_pct = (cand_tps / base_tps - 1.0) * 100.0

    # Binary-search exact break-even draft_coverage in [0.0, 1.0]
    lo, hi = 0.0, 1.0
    target_toks = base_toks * (cand_step / base_step)
    if _exp_toks(a0 * 1.0) < target_toks:
        breakeven_cov = 1.01
    else:
        for _ in range(40):
            mid = 0.5 * (lo + hi)
            if _exp_toks(a0 * mid) >= target_toks:
                hi = mid
            else:
                lo = mid
        breakeven_cov = round(hi, 4)

    return {
        "num_spec_tokens": k,
        "base_step_ms": round(base_step, 3),
        "cand_step_ms": round(cand_step, 3),
        "base_exp_tokens": round(base_toks, 4),
        "cand_exp_tokens": round(cand_toks, 4),
        "base_tok_s_per_seq": round(base_tps, 2),
        "cand_tok_s_per_seq": round(cand_tps, 2),
        "net_gain_pct": round(net_gain_pct, 2),
        "breakeven_coverage": breakeven_cov,
        "verdict": "PROMOTE" if net_gain_pct > 0.25 else "REJECT",
    }


def classify_live_roofline_regime(
    *,
    active_d_reqs_per_die: float,
    avg_ctx_tokens: float = 16384.0,
    tpot_ms: float = 15.0,
    kv_usage_pct: float = 60.0,
    p_active_compute_tokens_per_die: float = 2048.0,
    mtp_k: int = 2,
    peak_tflops: float = 376.0,
    hbm_bw_gbs: float = 1600.0,
) -> dict[str, Any]:
    """Classify live NPU Decode & Prefill operating points on the Atlas A3 Roofline."""
    ridge_oi = round((peak_tflops * 1e12) / max(hbm_bw_gbs * 1e9, 1.0), 1)
    d_batch = max(float(active_d_reqs_per_die), 1.0)
    verify_tokens = d_batch * (1.0 + max(int(mtp_k), 0))
    d_flops = 6.0e9 * verify_tokens
    # W4A8/W8A8 Qwen4-35B-A3B active weight union per step (~2.2 GB at c=1, caps ~10.5 GB at high batch).
    active_weight_gb = min(10.5, 2.2 + 0.14 * d_batch)
    kv_read_gb = (6800.0 * max(float(avg_ctx_tokens), 512.0) * d_batch) / 1e9
    d_bytes = (active_weight_gb + kv_read_gb) * 1e9
    d_oi = round(d_flops / max(d_bytes, 1.0), 1)

    step_s = max(float(tpot_ms) * (1.0 + 0.65 * max(int(mtp_k), 0)), 1.0) / 1000.0
    achieved_bw_gbs = min(hbm_bw_gbs, (d_bytes / 1e9) / step_s)
    achieved_tflops = min(peak_tflops, (d_flops / 1e12) / step_s)
    bw_util_pct = round(100.0 * achieved_bw_gbs / max(hbm_bw_gbs, 1.0), 1)
    cube_util_pct = round(100.0 * achieved_tflops / max(peak_tflops, 1.0), 1)

    p_toks = max(float(p_active_compute_tokens_per_die), 256.0)
    p_flops = 6.0e9 * p_toks
    p_bytes = (10.5 + (6800.0 * p_toks) / 1e9) * 1e9
    p_oi = round(p_flops / max(p_bytes, 1.0), 1)

    if kv_usage_pct >= 90.0:
        regime = "KV_MEMORY_WALL"
        regime_cn = "容量墙 · KV 显存受限"
        advice = f"D 侧 KV 达 {kv_usage_pct:.1f}% 先撞显存墙 → 优先启用 MTP 权重瘦身+词表校准省显存扩并发或 1ms 切 kv_both 增 D。"
    elif d_oi < ridge_oi * 0.85:
        regime = "MEMORY_BANDWIDTH_SLOPE"
        regime_cn = "斜屋顶 · 显存带宽受限"
        advice = f"Decode OI={d_oi} < 拐点 {ridge_oi} FLOPs/B，属访存斜屋顶 → W4A8/W8A8 NZ + 领域词表校准 + 分解图融合最提效。"
    else:
        regime = "COMPUTE_ROOF_FLAT"
        regime_cn = "平屋顶 · 算力受限"
        advice = f"Decode OI={d_oi} ≥ 拐点 {ridge_oi} FLOPs/B，进入 Cube 算力平屋顶 → 扩容 D 卡或切 kv_both 增算力最有效。"

    return {
        "hardware": "Atlas A3 (910C)",
        "peak_tflops": peak_tflops,
        "hbm_bw_gbs": hbm_bw_gbs,
        "ridge_oi": ridge_oi,
        "decode_oi": d_oi,
        "prefill_oi": p_oi,
        "decode_bw_util_pct": bw_util_pct,
        "decode_cube_util_pct": cube_util_pct,
        "kv_usage_pct": round(float(kv_usage_pct), 1),
        "regime": regime,
        "regime_cn": regime_cn,
        "advice": advice,
    }
