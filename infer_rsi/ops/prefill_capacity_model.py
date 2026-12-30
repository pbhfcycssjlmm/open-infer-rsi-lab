#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Official Registered Ops Tool (`prefill_capacity_model`): analytical prefill capacity template.

Clean-slate template: populate `R_MAX_TOK_S`, `K_CONC`, `DIE_KV_GIB_DEFAULT`,
and the `MEASURED*` tables with single-variable measurements from your target
hardware and model before running `--validate`.

Core saturation law:
    R(c) = R_max * c / (c + k)                  [prompt tokens / s / die]
    throughput(D, c, h) = D * R(c) / (1 - h)    [h = APC hit rate]
    ttft(c, L, h)       = c * L * (1 - h) / R(c)

Steady-state gate (mandatory before cross-arm comparisons):
    Discard round 1; require two consecutive rounds within `tol` (default 2%).
"""
from __future__ import annotations

import argparse
import json
import math
import os
from typing import Any, Sequence

# Placeholder defaults (replace with your calibrated hardware/model values)
R_MAX_TOK_S = 10_000.0
K_CONC = 0.25
MNBT = 16384

# Generic frontend admission principles (re-calibrate on target host CPU)
PY_PROXY_REQ_S_CEIL = 90.0
ROUTER_FACTOR_SCATTER_WINS = 0.80
ROUTER_FACTOR_AFFINITY_WINS = 1.05
DIE_KV_GIB_DEFAULT = 24.0

# Fill with your measured points: (dies, c_per_die, prompt_len, apc_hit, measured_tok_s, note)
MEASURED: list[tuple[int, int, int, float, float, str]] = []
# Fill with measured frontend points: (dies, c_per_die, prompt_len, apc_hit, hotspot_gib, frontend, measured_tok_s, note)
MEASURED_FRONTEND: list[tuple[int, int, int, float, float | None, str, float, str]] = []
# Fill with measured TTFT points: (dies, c_per_die, prompt_len, apc_hit, measured_ttft_s, note)
MEASURED_TTFT: list[tuple[int, int, int, float, float, str]] = []


def rate_per_die(c: float, r_max: float = R_MAX_TOK_S, k: float = K_CONC) -> float:
    """Per-die prompt-token throughput at per-die admission concurrency c."""
    if c <= 0:
        return 0.0
    return r_max * c / (c + k)


def predict_throughput(
    dies: int,
    c_per_die: float,
    apc_hit: float = 0.0,
    r_max: float = R_MAX_TOK_S,
    k: float = K_CONC,
) -> float:
    """Predict aggregate prompt throughput (tok/s) across `dies` dies."""
    r = rate_per_die(float(c_per_die), r_max, k)
    return dies * r / max(1e-9, 1.0 - apc_hit)


def predict_ttft(
    c_per_die: float,
    prompt_len: int,
    apc_hit: float = 0.0,
    r_max: float = R_MAX_TOK_S,
    k: float = K_CONC,
) -> float:
    """Predict request TTFT (seconds) when `c_per_die` prompts of length `prompt_len` arrive together."""
    c = float(c_per_die)
    r = rate_per_die(c, r_max, k)
    if r <= 0:
        return float("inf")
    return c * prompt_len * (1.0 - apc_hit) / r


def predict(
    dies: int,
    c_per_die: float,
    prompt_len: int,
    apc_hit: float = 0.0,
    r_max: float = R_MAX_TOK_S,
    k: float = K_CONC,
    frontend: str = "direct",
    hotspot_set_gib: float | None = None,
    die_kv_gib: float = DIE_KV_GIB_DEFAULT,
) -> dict[str, Any]:
    """Predict throughput, TTFT, frontend feasibility, affinity verdict, and SLA verdicts."""
    c = float(c_per_die)
    r = rate_per_die(c, r_max, k)
    core_tok_s = predict_throughput(dies, c, apc_hit=apc_hit, r_max=r_max, k=k)
    ttft = predict_ttft(c, prompt_len, apc_hit=apc_hit, r_max=r_max, k=k)

    warnings: list[str] = []
    affinity = "N/A"
    if hotspot_set_gib is not None:
        affinity = "SCATTER_WINS" if hotspot_set_gib <= die_kv_gib else "AFFINITY_WINS"

    eff = core_tok_s
    if frontend == "py-proxy":
        cap = PY_PROXY_REQ_S_CEIL * prompt_len
        if core_tok_s > cap:
            eff = cap
            warnings.append(
                f"SINGLE_PROCESS_PY_PROXY_CEILING: core {core_tok_s:.0f} tok/s exceeds the "
                f"~{PY_PROXY_REQ_S_CEIL:.0f} req/s Python-proxy ceiling ({cap:.0f} tok/s). "
                "Use direct connections, a multi-process proxy, or a compiled proxy."
            )
    elif frontend == "smart-router":
        cap = PY_PROXY_REQ_S_CEIL * prompt_len
        base = min(core_tok_s, cap)
        if core_tok_s > cap:
            warnings.append(
                f"SINGLE_PROCESS_PY_PROXY_CEILING: same ~{PY_PROXY_REQ_S_CEIL:.0f} req/s cap applies."
            )
        if affinity == "SCATTER_WINS":
            eff = base * ROUTER_FACTOR_SCATTER_WINS
            warnings.append(
                "PREFIX_AFFINITY_HURTS: hot prefix set fits inside one die KV, so scattering "
                "already hits APC on every die; pinning hot traffic to few dies adds queueing."
            )
        elif affinity == "AFFINITY_WINS":
            eff = base * ROUTER_FACTOR_AFFINITY_WINS
            warnings.append(
                "PREFIX_AFFINITY_EXPECTED_TO_HELP: hot set exceeds one die KV (cross-die "
                "recompute), bounded-load affinity should win; calibrate empirically."
            )
        else:
            eff = base

    steps = math.ceil(c * prompt_len / MNBT) if c * prompt_len > MNBT else 1
    return {
        "dies": dies,
        "concurrency": int(round(dies * c)),
        "c_per_die": round(c, 3),
        "prompt_len": prompt_len,
        "apc_hit": apc_hit,
        "frontend": frontend,
        "per_die_tok_s": round(r, 1),
        "core_aggregate_tok_s": round(core_tok_s, 1),
        "aggregate_tok_s": round(eff, 1),
        "req_per_s": round(eff / prompt_len, 1) if prompt_len else None,
        "ttft_pred_s": round(ttft, 3),
        "mnbt_steps": steps,
        "affinity_verdict": affinity,
        "sla_1_5s": "PASS" if ttft <= 1.5 else "FAIL",
        "sla_3_0s": "PASS" if ttft <= 3.0 else "FAIL",
        "warnings": warnings,
    }


def validate(verbose: bool = True) -> dict[str, Any]:
    """Compute throughput and TTFT MAPE against populated empirical reference points."""
    if not MEASURED and not MEASURED_FRONTEND and not MEASURED_TTFT:
        out: dict[str, Any] = {
            "throughput_mape_pct": None,
            "frontend_mape_pct": None,
            "ttft_mape_pct": None,
            "throughput_rows": [],
            "frontend_rows": [],
            "ttft_rows": [],
            "verdict": "UNCALIBRATED",
            "message": "Populate MEASURED / MEASURED_FRONTEND / MEASURED_TTFT with target measurements first.",
        }
        if verbose:
            print(json.dumps(out, indent=1, ensure_ascii=False))
        return out
    errs, rows = [], []
    for dies, conc, ln, h, measured, note in MEASURED:
        pred = predict(dies, conc, ln, h)["aggregate_tok_s"]
        ape = abs(pred - measured) / measured * 100.0
        errs.append(ape)
        rows.append({"note": note, "measured": measured, "predicted": pred, "ape_pct": round(ape, 2)})
    terr, trows = [], []
    for dies, conc, ln, h, measured, note in MEASURED_TTFT:
        pred = predict(dies, conc, ln, h)["ttft_pred_s"]
        ape = abs(pred - measured) / measured * 100.0
        terr.append(ape)
        trows.append({"note": note, "measured_s": measured, "predicted_s": pred, "ape_pct": round(ape, 2)})
    ferr, frows = [], []
    for dies, conc, ln, h, hs, fe, measured, note in MEASURED_FRONTEND:
        p = predict(dies, conc, ln, h, frontend=fe, hotspot_set_gib=hs)
        pred = p["aggregate_tok_s"]
        ape = abs(pred - measured) / measured * 100.0
        ferr.append(ape)
        frows.append({
            "note": note,
            "measured": measured,
            "predicted": pred,
            "ape_pct": round(ape, 2),
            "verdict": p["affinity_verdict"],
        })
    t_mape = (sum(errs) / len(errs)) if errs else 0.0
    f_mape = (sum(ferr) / len(ferr)) if ferr else 0.0
    ttft_mape = (sum(terr) / len(terr)) if terr else 0.0
    out = {
        "throughput_mape_pct": round(t_mape, 2),
        "frontend_mape_pct": round(f_mape, 2),
        "ttft_mape_pct": round(ttft_mape, 2),
        "throughput_rows": rows,
        "frontend_rows": frows,
        "ttft_rows": trows,
        "verdict": "PASS" if (t_mape <= 10.0 and f_mape <= 10.0 and ttft_mape <= 10.0) else "FAIL",
    }
    if verbose:
        print(json.dumps(out, indent=1, ensure_ascii=False))
    return out


def steady_state_gate(rounds: Sequence[float], tol: float = 0.02) -> dict[str, Any]:
    """Discard round 1; find the first round where two consecutive rounds agree within `tol`."""
    vals = [float(x) for x in rounds]
    if len(vals) < 3:
        return {"ok": False, "reason": "need >=3 rounds (1 discard + 2 to compare)"}
    for i in range(2, len(vals)):
        a, b = vals[i - 1], vals[i]
        if a > 0 and abs(b - a) / a <= tol:
            return {
                "ok": True,
                "steady_from_round": i + 1,
                "steady_value": round(b, 1),
                "first_round_penalty_x": round(vals[-1] / vals[0], 3) if vals[0] > 0 else None,
                "rounds_used": vals,
            }
    return {"ok": False, "reason": f"no two consecutive rounds within {tol:.0%}"}


def _main_impl(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Prefill capacity & TTFT-budget analytical model")
    ap.add_argument("--dies", type=int, default=8)
    ap.add_argument("--c-per-die", type=float, default=4.0)
    ap.add_argument("--prompt-len", type=int, default=8192)
    ap.add_argument("--apc-hit", type=float, default=0.0)
    ap.add_argument("--frontend", choices=["direct", "py-proxy", "smart-router"], default="direct")
    ap.add_argument("--hotspot-set-gib", type=float, default=None)
    ap.add_argument("--die-kv-gib", type=float, default=DIE_KV_GIB_DEFAULT)
    ap.add_argument("--validate", action="store_true")
    ap.add_argument("--gate", nargs="*", type=float, default=None)
    ap.add_argument("--steady-tol", type=float, default=0.02)
    args = ap.parse_args(argv)
    if args.validate:
        res = validate(verbose=True)
        return 0 if res["verdict"] in ("PASS", "UNCALIBRATED") else 2
    if args.gate is not None:
        res = steady_state_gate(args.gate, tol=args.steady_tol)
        print(json.dumps(res, ensure_ascii=False, indent=1))
        return 0 if res["ok"] else 2
    print(
        json.dumps(
            predict(
                args.dies,
                args.c_per_die,
                args.prompt_len,
                args.apc_hit,
                frontend=args.frontend,
                hotspot_set_gib=args.hotspot_set_gib,
                die_kv_gib=args.die_kv_gib,
            ),
            ensure_ascii=False,
            indent=1,
        )
    )
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    if os.environ.get("INFER_RSI_PROFILE_LOG"):
        try:
            from infer_rsi.ops.tool_kb_profiler import profile_cli_main
            return profile_cli_main("prefill_capacity_model", _main_impl, argv)
        except ImportError:
            pass
    return _main_impl(argv)


if __name__ == "__main__":
    raise SystemExit(main())
