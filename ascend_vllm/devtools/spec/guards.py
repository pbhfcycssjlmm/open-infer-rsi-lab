# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Foolproof concurrency-regression and K-truncation guards for speculative decoding."""

from __future__ import annotations

from typing import Any

from ascend_vllm.devtools.spec.breakeven import expected_acceptance_length


def select_optimal_spec_recipe_detailed(concurrency: int, candidates: list[dict[str, Any]]) -> dict[str, Any]:
    """Rank speculative candidates with tok/s, TPOT, and runner-up margin."""
    if concurrency <= 0 or not candidates:
        raise ValueError("concurrency must be positive and candidates non-empty")
    scored: list[dict[str, Any]] = []
    for c in candidates:
        step_ms = float(c["step_ms"])
        if step_ms <= 0:
            raise ValueError("step_ms must be positive")
        k = int(c["k"])
        al = (
            float(c["al"])
            if "al" in c and c["al"] is not None
            else expected_acceptance_length(list(c["pos_rates"])[:k])
        )
        tok_s = concurrency * al * 1000.0 / step_ms
        tpot_ms = 1000.0 * concurrency / tok_s
        scored.append(
            {
                "mode": str(c["mode"]),
                "k": k,
                "step_ms": round(step_ms, 3),
                "al": round(al, 4),
                "tok_s": round(tok_s, 2),
                "tpot_ms": round(tpot_ms, 3),
                "recipe": c.get("recipe", ""),
            }
        )
    scored.sort(key=lambda x: x["tok_s"], reverse=True)
    winner = scored[0]
    runner_up = scored[1] if len(scored) > 1 else None
    margin_pct = ((winner["tok_s"] / runner_up["tok_s"] - 1.0) * 100.0) if runner_up else 0.0
    return {
        "concurrency": concurrency,
        "winner": winner,
        "margin_vs_runner_up_pct": round(margin_pct, 2),
        "all_candidates": scored,
    }


def guard_spec_concurrency(
    concurrency: int,
    requested_mode: str,
    requested_k: int,
    candidates: list[dict[str, Any]],
    tolerance_pct: float = 1.0,
) -> dict[str, Any]:
    """Block speculative configs that regress behind SOTA at concurrency ``c``."""
    sel = select_optimal_spec_recipe_detailed(concurrency, candidates)
    winner = sel["winner"]
    req = next(
        (x for x in sel["all_candidates"] if x["mode"].lower() == requested_mode.lower() and x["k"] == int(requested_k)),
        None,
    )
    if req is None:
        return {
            "guard_status": "WARN_UNMEASURED",
            "concurrency": concurrency,
            "requested": {"mode": requested_mode, "k": int(requested_k)},
            "recommended_sota": winner,
            "reason": (
                f"Requested {requested_mode}(K={requested_k}) not found in calibrated table for c={concurrency}; "
                f"use SOTA {winner['mode']}(K={winner['k']})."
            ),
        }
    delta_pct = (req["tok_s"] / winner["tok_s"] - 1.0) * 100.0
    if delta_pct < -abs(tolerance_pct):
        req_al_star = winner["al"] * (req["step_ms"] / winner["step_ms"])
        return {
            "guard_status": "BLOCK_REGRESSION",
            "concurrency": concurrency,
            "requested": req,
            "recommended_sota": winner,
            "regression_pct": round(delta_pct, 2),
            "required_breakeven_al": round(req_al_star, 3),
            "reason": (
                f"FOOLPROOF GUARD: {req['mode']}(K={req['k']}) at c={concurrency} regresses {delta_pct:+.2f}% "
                f"behind {winner['mode']}(K={winner['k']}) ({req['tok_s']} vs {winner['tok_s']} tok/s; "
                f"AL={req['al']:.2f} < AL*={req_al_star:.2f}). Switch to {winner['mode']}(K={winner['k']})."
            ),
        }
    return {
        "guard_status": "PASS_SOTA",
        "concurrency": concurrency,
        "requested": req,
        "recommended_sota": winner,
        "regression_pct": round(delta_pct, 2),
        "reason": f"PASS: {req['mode']}(K={req['k']}) achieves SOTA ({req['tok_s']} tok/s) at c={concurrency}.",
    }


def guard_k_truncation(
    mode: str,
    k: int,
    measured_al: float,
    tested_ks: list[int] | None = None,
    *,
    max_k: int = 7,
    saturation_ratio: float = 0.85,
) -> dict[str, Any]:
    """Anti-truncation guard: block locking small K when AL hugs the K+1 ceiling."""
    m = mode.lower()
    if m not in ("dmtp", "dflash", "dflash2") or k >= max_k:
        return {
            "guard_status": "PASS_NO_TRUNCATION",
            "mode": m,
            "k": k,
            "measured_al": round(float(measured_al), 4),
            "ceiling_al": k + 1,
            "reason": "Mode does not use decoupled K or already at max_k.",
        }
    ceiling = float(k + 1)
    ratio = float(measured_al) / ceiling
    tested_set = {int(x) for x in (tested_ks or [k])}
    higher_tested = sorted(x for x in tested_set if x > k)
    if ratio >= saturation_ratio and not higher_tested:
        next_ks = [x for x in (2, 3, 4, 5, 7) if k < x <= max_k]
        return {
            "guard_status": "EXPAND_K_REQUIRED",
            "mode": m,
            "k": k,
            "measured_al": round(float(measured_al), 4),
            "ceiling_al": k + 1,
            "saturation_ratio": round(ratio, 4),
            "next_k_candidates": next_ks,
            "reason": (
                f"FOOLPROOF K-SATURATION GUARD: {m.upper()}(K={k}) measured AL={measured_al:.2f} "
                f"reaches {ratio * 100:.1f}% of hard ceiling K+1={k + 1} with no higher K tested. "
                f"Sweep K in {next_ks} before locking K={k} to avoid truncating high-AL weights."
            ),
        }
    return {
        "guard_status": "PASS_NO_TRUNCATION",
        "mode": m,
        "k": k,
        "measured_al": round(float(measured_al), 4),
        "ceiling_al": k + 1,
        "saturation_ratio": round(ratio, 4),
        "higher_ks_tested": higher_tested,
        "reason": (
            f"PASS: {m.upper()}(K={k}) AL={measured_al:.2f} vs ceiling {k + 1} "
            f"({'higher K already tested' if higher_tested else 'below saturation threshold'})."
        ),
    }


def format_customer_sota_table(tiers: list[dict[str, Any]]) -> str:
    """Format customer-facing SOTA playbook: one winning mode + recipe per concurrency."""
    hdr = "| 并发档 (c) | SOTA 投机方案 | K | 实测吞吐 (tok/s) | TPOT (ms) | 方案关键细节 |"
    sep = "|---:|---|---:|---:|---:|---|"
    rows = [hdr, sep]
    for t in tiers:
        w = t["winner"]
        rows.append(
            f"| c={t['concurrency']} | **{w['mode'].upper()}** | {w['k']} | **{w['tok_s']:.2f}** | "
            f"{w['tpot_ms']:.2f} | {w.get('recipe') or '-'} |"
        )
    return "\n".join(rows)
