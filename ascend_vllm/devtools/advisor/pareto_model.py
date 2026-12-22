# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""Hardware-calibrated Atlas A3 (910C) PD vs Hybrid Pareto frontier predictor (stdlib-only)."""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

# Empirical R1-R8 Atlas A3 (910C, 64 GiB HBM/Die) calibration constants for Qwen4-35B-A3B W4A8.
EMPIRICAL_R8_CONSTANTS: dict[str, float] = {
    "die_hbm_gib": 64.0,
    "node_dies": 16.0,
    "ep1_weights_gib": 18.37,
    "dp2_kv_gib_per_die": 32.64,
    "ep1_kv_gib_per_die": 34.45,
    "hybrid_c1_tpot_ms": 11.23,
    "ep1_c1_tpot_ms": 10.33,
    "hybrid_msprof_c1_compute_pct": 95.15,
    "hybrid_msprof_c16_compute_pct": 93.25,
    "mooncake_fabric_bw_gb_s_min": 58.0,
    "mooncake_fabric_bw_gb_s_nom": 65.5,
    "mooncake_fabric_bw_gb_s_max": 73.0,
    "kv_state_mib_per_token": 0.112,
    "mooncake_handshake_ms": 3.5,
    "sla_itl_p99_ms": 200.0,
    "sla_ttft_p95_ms": 3000.0,
    "sla_tpot_ms": 35.0,
}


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
    "hybrid_dp2": TopologySpec("hybrid_dp2", "hybrid", 2, 2, 2, 1, 11.23, 295.0, 14200.0, "2-die DP2xTP1+EP2 r8_best"),
    "hybrid_dp4": TopologySpec("hybrid_dp4", "hybrid", 8, 8, 8, 1, 11.23, 292.0, 14200.0, "8-die 4x(DP2xTP1+EP2) dp4_2die"),
    "hybrid_dp8": TopologySpec("hybrid_dp8", "hybrid", 16, 16, 16, 1, 11.23, 289.0, 14200.0, "16-die 8x(DP2xTP1+EP2) dp8_2die"),
    "pd_1p1d": TopologySpec("pd_1p1d", "pd", 2, 1, 1, 1, 11.68, 520.0, 16600.0, "2-die 1P(DP1)+1D(DP1,EP=1)"),
    "pd_1p1d_mtp2_ep0": TopologySpec("pd_1p1d_mtp2_ep0", "pd", 2, 1, 1, 1, 9.93, 530.0, 17400.0, "2-die 1P(DP1,EP1)+1D(DP1,EP0,MC2=0,MTP=2)", mtp_tokens=2),
    "pd_2p2d": TopologySpec("pd_2p2d", "pd", 4, 2, 2, 1, 11.98, 510.0, 16600.0, "4-die 2P(PP2)+2D(DP2xTP1)", p_pp=2),
    "pd_2p2d_mtp2_ep0": TopologySpec("pd_2p2d_mtp2_ep0", "pd", 4, 2, 2, 1, 9.79, 525.0, 16600.0, "4-die 2P(PP2,EP1)+2D(DP2xTP1,EP0,MC2=0,MTP=2)", p_pp=2, mtp_tokens=2),
    "pd_2p2d_dp_mtp2_ep0": TopologySpec("pd_2p2d_dp_mtp2_ep0", "pd", 4, 2, 2, 1, 9.75, 515.0, 10800.0, "4-die 2P(DP2,EP1)+2D(DP2xTP1,EP0,MC2=0,MTP=2)", mtp_tokens=2),
    "pd_2p2d_sn_mtp2_ep0": TopologySpec("pd_2p2d_sn_mtp2_ep0", "pd", 4, 2, 2, 1, 10.06, 565.0, 17400.0, "4-die Shared-Nothing 2x1P(EP1)+2x1D(EP0,MC2=0,MTP=2); 2.0 QPS SLA", mtp_tokens=2),
    "pd_3p1d_4die_mtp2_ep0": TopologySpec("pd_3p1d_4die_mtp2_ep0", "pd", 4, 3, 1, 1, 10.05, 550.0, 17400.0, "4-die 3x1P(EP1)+1D(DP1,EP0,MC2=0,MTP=2); 3.0 QPS 100% SLA", mtp_tokens=2),
    "pd_3p1d": TopologySpec("pd_3p1d", "pd", 8, 6, 2, 2, 10.78, 515.0, 17200.0, "8-die asymmetric 3xTP2 P + 1xTP2 D"),
    "pd_4p4d": TopologySpec("pd_4p4d", "pd", 8, 4, 4, 2, 11.98, 520.0, 17000.0, "8-die 4P(TP2xPP2)+4D(DP4xTP1)", p_pp=2),
    "pd_6p2d_8die_mtp2_ep0": TopologySpec("pd_6p2d_8die_mtp2_ep0", "pd", 8, 6, 2, 1, 10.17, 565.0, 17400.0, "8-die Shared-Nothing 6x1P(EP1)+2x1D(EP0,MC2=0,MTP=2); <=6.0 QPS 100% SLA", mtp_tokens=2),
}

CONTEXT_REGIMES: tuple[int, ...] = (512, 4096, 8192, 16384)
CONCURRENCY_REGIMES: tuple[int, ...] = (1, 4, 8, 16, 32)
CUSTOMER_TIERS: tuple[dict[str, Any], ...] = (
    {"model": "Qwen4-35B-A3B (W4A8)", "active_params_b": 3.0, "min_dies_910c": 2, "rel_decode_bw_cost": 1.0, "role": "Agent/RAG & <200ms SLA workhorse"},
    {"model": "Qwen4-27B Dense", "active_params_b": 27.0, "min_dies_910c": 4, "rel_decode_bw_cost": 9.0, "role": "Low-concurrency deep reasoning (9x decode BW)"},
    {"model": "Qwen4-Max (Flagship)", "active_params_b": 100.0, "min_dies_910c": 8, "rel_decode_bw_cost": 7.5, "role": "Multi-node escalation for hardest planning"},
)


def estimate_kv_transfer_ms(context_tokens: int, fabric_bw_gb_s: float = 65.5) -> float:
    """Estimate Mooncake Fabric D2D KV+state transfer latency in ms."""
    gb = (context_tokens * EMPIRICAL_R8_CONSTANTS["kv_state_mib_per_token"]) / 1024.0
    return round(EMPIRICAL_R8_CONSTANTS["mooncake_handshake_ms"] + (gb / max(fabric_bw_gb_s, 1.0)) * 1000.0, 2)


def predict_point(topo_name: str, context_tokens: int, concurrency: int, fabric_bw_gb_s: float = 65.5) -> dict[str, Any]:
    """Predict TTFT P95, TPOT, ITL P99, cluster tok/s/node, and <200ms SLA pass for one operating point."""
    spec = TOPOLOGIES[topo_name]
    groups_per_node = int(EMPIRICAL_R8_CONSTANTS["node_dies"] // spec.dies_per_group)
    ctx_k = context_tokens / 1000.0
    out_tok = 256.0 if context_tokens <= 4096 else 128.0
    c_per_d = concurrency / max(spec.d_dies, 1)
    c_per_p = concurrency / max(spec.p_dies, 1)

    if spec.mode == "hybrid":
        prefill_ms = 230.0 + 70.0 * ctx_k
        ttft_p95_ms = prefill_ms * (1.0 + 0.14 * min(c_per_p, 8.0)) + (260.0 * min(c_per_p - 0.5, 2.0) if c_per_p > 0.5 else 0.0)
        chunk_pen = 0.0 if concurrency == 1 else (0.95 * c_per_d * (0.25 + 0.35 * ctx_k) + (18.0 if ctx_k >= 7.5 and c_per_d >= 1.5 else 0.0))
        tpot_ms = spec.base_tpot_ms * (1.0 + 0.08 * max(c_per_d - 0.5, 0.0)) + chunk_pen
        itl_p99_ms = 21.5 + 0.7 * ctx_k if c_per_d <= 0.5 else 158.0 + 9.0 * min(c_per_d, 6.0) + 17.0 * min(ctx_k, 6.0)
        eff_dies = spec.dies_per_group
    else:
        kv_xfer_ms = estimate_kv_transfer_ms(context_tokens, fabric_bw_gb_s)
        pp_overhead_ms = 48.0 * max(spec.p_pp - 1, 0)
        prefill_ms = 90.0 + (1000.0 * context_tokens / spec.prefill_tok_s_per_die) * (1.0 / (0.85 + 0.15 * min(spec.p_tp, 2))) + pp_overhead_ms
        q_coeff = 0.34 if spec.p_pp == 1 else 0.325
        ttft_p95_ms = prefill_ms * (1.0 + q_coeff * max(c_per_p - 1.0, 0.0) * (1.0 + 0.08 * ctx_k)) + kv_xfer_ms
        tpot_slope = 0.050 if spec.mtp_tokens >= 2 else (0.042 if spec.d_dies == 1 else 0.036)
        tpot_ms = spec.base_tpot_ms * (1.0 + tpot_slope * max(c_per_d - 1.0, 0.0)) + 0.04 * ctx_k
        itl_mult = (2.35 + 0.008 * min(c_per_d, 16.0)) if spec.mtp_tokens >= 2 else (1.82 + 0.01 * min(c_per_d, 16.0))
        itl_p99_ms = tpot_ms * itl_mult + (1.0 if spec.mtp_tokens >= 2 else 1.5)
        eff_dies = spec.d_dies

    req_s = concurrency / (0.85 * ttft_p95_ms / 1000.0 + out_tok * tpot_ms / 1000.0)
    cap_per_die = spec.decode_cap_per_die * (0.90 if context_tokens <= 4096 else 0.65)
    if spec.mode == "pd" and spec.d_dies > 1 and concurrency > 1:
        cap_per_die *= (c_per_d / (c_per_d + 9.0)) * 1.24
    elif spec.mode == "pd" and spec.d_dies == 1 and c_per_d > 16.0:
        cap_per_die *= 1.0 + 0.32 * min((c_per_d - 16.0) / 16.0, 1.0)
    group_tok_s = min(req_s * out_tok, eff_dies * cap_per_die)
    cluster_tok_s_node = group_tok_s * groups_per_node
    sla_itl = itl_p99_ms < EMPIRICAL_R8_CONSTANTS["sla_itl_p99_ms"]
    sla_full = sla_itl and ttft_p95_ms <= EMPIRICAL_R8_CONSTANTS["sla_ttft_p95_ms"] and tpot_ms <= EMPIRICAL_R8_CONSTANTS["sla_tpot_ms"]
    return {
        "topology": spec.name,
        "mode": spec.mode,
        "dies_per_group": spec.dies_per_group,
        "groups_per_node": groups_per_node,
        "context_tokens": context_tokens,
        "concurrency": concurrency,
        "ttft_p95_ms": round(ttft_p95_ms, 1),
        "tpot_ms": round(tpot_ms, 2),
        "itl_p99_ms": round(itl_p99_ms, 1),
        "group_tok_s": round(group_tok_s, 1),
        "cluster_tok_s_node": round(cluster_tok_s_node, 1),
        "tok_s_per_die": round(group_tok_s / spec.dies_per_group, 2),
        "sla_itl_200ms_pass": sla_itl,
        "sla_full_pass": sla_full,
    }


def compute_pareto_frontier(points: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Return non-dominated points maximizing cluster_tok_s_node while minimizing ttft_p95_ms and itl_p99_ms."""
    frontier: list[dict[str, Any]] = []
    for p in points:
        dominated = any(
            q is not p
            and q["cluster_tok_s_node"] >= p["cluster_tok_s_node"]
            and q["ttft_p95_ms"] <= p["ttft_p95_ms"]
            and q["itl_p99_ms"] <= p["itl_p99_ms"]
            and (
                q["cluster_tok_s_node"] > p["cluster_tok_s_node"]
                or q["ttft_p95_ms"] < p["ttft_p95_ms"]
                or q["itl_p99_ms"] < p["itl_p99_ms"]
            )
            for q in points
        )
        if not dominated:
            frontier.append(p)
    return sorted(frontier, key=lambda r: (r["context_tokens"], r["concurrency"], -r["cluster_tok_s_node"]))


def build_tco_sla_summary(points: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Summarize <200ms ITL P99 pass rate, max SLA cluster tok/s/node, and customer positioning."""
    rows: list[dict[str, Any]] = []
    for topo_name, spec in TOPOLOGIES.items():
        subset = [p for p in points if p["topology"] == topo_name]
        itl_pass = [p for p in subset if p["sla_itl_200ms_pass"]]
        full_pass = [p for p in subset if p["sla_full_pass"]]
        rows.append(
            {
                "topology": topo_name,
                "mode": spec.mode,
                "dies_per_group": spec.dies_per_group,
                "itl_200ms_pass_regimes": f"{len(itl_pass)}/{len(subset)}",
                "full_sla_pass_regimes": f"{len(full_pass)}/{len(subset)}",
                "max_sla_cluster_tok_s_node": round(max((p["cluster_tok_s_node"] for p in full_pass), default=0.0), 1),
                "recommendation": spec.note,
            }
        )
    return rows


def compute_calibration_error(observed: list[dict[str, Any]], fabric_bw_gb_s: float = 65.5) -> dict[str, Any]:
    """Compare observed live measurements against predictor outputs (APE% per metric)."""
    comparisons: list[dict[str, Any]] = []
    for obs in observed:
        pred = predict_point(obs["topology"], int(obs["context_tokens"]), int(obs["concurrency"]), fabric_bw_gb_s)
        entry: dict[str, Any] = {"topology": obs["topology"], "context_tokens": obs["context_tokens"], "concurrency": obs["concurrency"]}
        for key in ("ttft_p95_ms", "tpot_ms", "itl_p99_ms", "tok_s_per_die"):
            if key in obs and obs[key]:
                actual = float(obs[key])
                entry[key] = {"pred": pred[key], "actual": round(actual, 2), "ape_pct": round(abs(pred[key] - actual) / max(actual, 1e-6) * 100.0, 2)}
        comparisons.append(entry)
    return {"comparisons": comparisons}


def format_markdown_report(points: list[dict[str, Any]], frontier: list[dict[str, Any]]) -> str:
    """Render concise Markdown summary covering SLA boundaries, Pareto points, and customer TCO tiers."""
    lines = [
        "### Atlas A3 (910C) Qwen4-35B-A3B Pareto & TCO/SLA Predictor",
        "",
        "| Topology | Mode | Dies | ITL<200ms | Full SLA | Max SLA Node tok/s | Role |",
        "|---|---|---:|---:|---:|---:|---|",
    ]
    for row in build_tco_sla_summary(points):
        lines.append(f"| `{row['topology']}` | {row['mode']} | {row['dies_per_group']} | {row['itl_200ms_pass_regimes']} | {row['full_sla_pass_regimes']} | {row['max_sla_cluster_tok_s_node']} | {row['recommendation']} |")
    lines.extend(["", "| Model Tier | Active | Min Dies | Rel Decode BW | Positioning |", "|---|---:|---:|---:|---|"])
    for t in CUSTOMER_TIERS:
        lines.append(f"| `{t['model']}` | {t['active_params_b']}B | {t['min_dies_910c']} | {t['rel_decode_bw_cost']}x | {t['role']} |")
    lines.append(f"\nPareto-optimal operating points: {len(frontier)} / {len(points)} grid combinations.")
    return "\n".join(lines) + "\n"


def run_pareto_predictor_cli(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Atlas A3 910C PD vs Hybrid Pareto predictor")
    parser.add_argument("--format", choices=("markdown", "json"), default="markdown")
    parser.add_argument("--fabric-bw", type=float, default=EMPIRICAL_R8_CONSTANTS["mooncake_fabric_bw_gb_s_nom"])
    parser.add_argument("--save-json", type=Path, default=None)
    parser.add_argument("--calibrate-json", type=Path, default=None)
    args = parser.parse_args(argv)
    points = [predict_point(t, ctx, c, fabric_bw_gb_s=args.fabric_bw) for t in TOPOLOGIES for ctx in CONTEXT_REGIMES for c in CONCURRENCY_REGIMES]
    frontier = compute_pareto_frontier(points)
    payload: dict[str, Any] = {"constants": EMPIRICAL_R8_CONSTANTS, "summary": build_tco_sla_summary(points), "customer_tiers": list(CUSTOMER_TIERS), "pareto_frontier": frontier, "grid": points}
    if args.calibrate_json is not None:
        payload["calibration"] = compute_calibration_error(json.loads(args.calibrate_json.read_text(encoding="utf-8")), fabric_bw_gb_s=args.fabric_bw)
    if args.save_json is not None:
        args.save_json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(payload, indent=2) if args.format == "json" else format_markdown_report(points, frontier))
    return 0
