# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Speculative decoding break-even physics & optimal recipe selector."""

from __future__ import annotations

import math
from typing import Any

from ascend_vllm.devtools.spec.schema import BreakevenPoint, BreakevenReport


def expected_acceptance_length(pos_rates: list[float]) -> float:
    """Return E[tokens/step] = 1 + sum_{k=0}^{K-1} prod_{j=0}^{k} p_j."""
    if not pos_rates:
        return 1.0
    total = 1.0
    cum = 1.0
    for p in pos_rates:
        cum *= min(1.0, max(0.0, float(p)))
        total += cum
    return total


def solve_uniform_p_for_al(target_al: float, k: int) -> float | None:
    """Solve 1 + sum_{j=1..K} p^j = target_al for p in [0, 1]; None if unreachable."""
    if k <= 0:
        return None
    if target_al <= 1.0:
        return 0.0
    if target_al > k + 1.0:
        return None
    if math.isclose(target_al, k + 1.0, abs_tol=1e-12):
        return 1.0
    lo, hi = 0.0, 1.0
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if expected_acceptance_length([mid] * k) < target_al:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def build_synthetic_spec_config(
    pos_rates: list[float],
    method: str = "mtp",
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build a vLLM ``--speculative-config`` payload using synthetic per-position rates."""
    clean = [round(min(1.0, max(0.0, float(p))), 6) for p in pos_rates]
    cfg: dict[str, Any] = {
        "method": method,
        "num_speculative_tokens": len(clean),
        "rejection_sample_method": "synthetic",
        "synthetic_acceptance_rates": clean,
    }
    if extra:
        cfg.update(extra)
    return cfg


def evaluate_point(
    concurrency: int,
    sota_step_ms: float,
    sota_al: float,
    cand_step_ms: float,
    cand_k: int,
    pos_rates: list[float] | None = None,
) -> BreakevenPoint:
    """Compute exact AL* and optional projected speedup for one concurrency point."""
    if sota_step_ms <= 0 or cand_step_ms <= 0 or concurrency <= 0:
        raise ValueError("step times and concurrency must be positive")
    if cand_k <= 0:
        raise ValueError("cand_k must be positive")
    sota_tok_s = concurrency * sota_al * 1000.0 / sota_step_ms
    breakeven_al = sota_al * (cand_step_ms / sota_step_ms)
    p_star = solve_uniform_p_for_al(breakeven_al, cand_k)
    proj_al = proj_tok_s = proj_pct = None
    if pos_rates is not None:
        proj_al = expected_acceptance_length(pos_rates)
        proj_tok_s = concurrency * proj_al * 1000.0 / cand_step_ms
        proj_pct = (proj_tok_s / sota_tok_s - 1.0) * 100.0
    return BreakevenPoint(
        concurrency=concurrency,
        sota_step_ms=round(sota_step_ms, 3),
        sota_al=round(sota_al, 4),
        cand_step_ms=round(cand_step_ms, 3),
        cand_k=cand_k,
        sota_tok_s=round(sota_tok_s, 2),
        breakeven_al=round(breakeven_al, 4),
        breakeven_uniform_p=round(p_star, 4) if p_star is not None else None,
        reachable=p_star is not None,
        projected_al=round(proj_al, 4) if proj_al is not None else None,
        projected_tok_s=round(proj_tok_s, 2) if proj_tok_s is not None else None,
        projected_speedup_pct=round(proj_pct, 2) if proj_pct is not None else None,
    )


def evaluate_breakeven(
    sota_step_ms_by_c: dict[int, float],
    cand_step_ms_by_c: dict[int, float],
    *,
    cand_k: int,
    sota_al: float,
    pos_rates: list[float] | None = None,
    min_speedup_pct: float = 0.0,
    profile_name: str = "custom",
    method: str = "mtp",
) -> BreakevenReport:
    """Evaluate AL* across all shared concurrencies with strict-guard verdict."""
    shared = sorted(set(sota_step_ms_by_c) & set(cand_step_ms_by_c))
    if not shared:
        raise ValueError("sota_step_ms_by_c and cand_step_ms_by_c share no concurrencies")
    points = [
        evaluate_point(
            c,
            float(sota_step_ms_by_c[c]),
            sota_al,
            float(cand_step_ms_by_c[c]),
            cand_k,
            pos_rates=pos_rates,
        )
        for c in shared
    ]
    strict_ok = all(pt.reachable for pt in points)
    if pos_rates is not None:
        strict_ok = strict_ok and all(
            pt.projected_speedup_pct is not None and pt.projected_speedup_pct >= min_speedup_pct
            for pt in points
        )
    synth = build_synthetic_spec_config(pos_rates, method=method) if pos_rates is not None else None
    return BreakevenReport(
        profile=profile_name,
        sota_al=round(sota_al, 4),
        cand_k=cand_k,
        points=points,
        strict_guard_passed=strict_ok,
        min_speedup_pct=min_speedup_pct,
        synthetic_spec_config=synth,
    )


def select_optimal_spec_recipe(concurrency: int, candidates: list[dict[str, Any]]) -> dict[str, Any]:
    """Pick the highest-throughput speculative recipe for a target concurrency."""
    if concurrency <= 0 or not candidates:
        raise ValueError("concurrency must be positive and candidates non-empty")
    scored: list[dict[str, Any]] = []
    for c in candidates:
        step_ms = float(c["step_ms"])
        if step_ms <= 0:
            raise ValueError("step_ms must be positive")
        al = float(c["al"]) if "al" in c else expected_acceptance_length(list(c.get("pos_rates") or []))
        tok_s = concurrency * al * 1000.0 / step_ms
        scored.append({**c, "al": round(al, 4), "tok_s": round(tok_s, 2)})
    scored.sort(key=lambda r: r["tok_s"], reverse=True)
    return {"concurrency": concurrency, "winner": scored[0], "ranking": scored}


def format_breakeven_markdown(report: BreakevenReport) -> str:
    """Render a compact Markdown comparison table for human/report consumption."""
    hdr = "| c | SOTA ms | SOTA AL | SOTA tok/s | Cand ms (K) | AL* | p*(unif) | Proj AL | Proj tok/s | Delta |"
    sep = "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"
    lines = [hdr, sep]
    for pt in report.points:
        p_s = f"{pt.breakeven_uniform_p:.3f}" if pt.breakeven_uniform_p is not None else "UNREACH"
        pal = f"{pt.projected_al:.3f}" if pt.projected_al is not None else "-"
        ptk = f"{pt.projected_tok_s:.1f}" if pt.projected_tok_s is not None else "-"
        dp = f"{pt.projected_speedup_pct:+.2f}%" if pt.projected_speedup_pct is not None else "-"
        lines.append(
            f"| {pt.concurrency} | {pt.sota_step_ms:.2f} | {pt.sota_al:.2f} | {pt.sota_tok_s:.1f} | "
            f"{pt.cand_step_ms:.2f} ({pt.cand_k}) | {pt.breakeven_al:.3f} | {p_s} | {pal} | {ptk} | {dp} |"
        )
    return "\n".join(lines)
