# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Official Registered Runner (`pareto_sweeper`): Open-Loop SLO Capacity Frontier Sweeper.

Finds the true production KPI from `PHILOSOPHY.md` §3:
  - ``max_qps_at_slo`` / ``max_goodput_per_card_at_slo``
  - ``max_concurrent_users_at_slo``
  - Optional ``1.3x`` overload resilience probe point

Uses best-of-breed engine routing (`loadgen_engines`), verified APC reset
(`apc_reset_failures == 0`), and `.so`-first physical power telemetry (`power_telemetry`)
reported independently (`tok_per_mw`) without altering SLO pass/capacity verdicts.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from infer_rsi.bench.cc_scorecard import physical_cards_for
from infer_rsi.bench.loadgen_engines import (
    BenchRequestSpec,
    execute_with_engine,
    run_open_loop_window,
    select_best_engine,
    workload_kind_for_scenario,
)
from infer_rsi.bench.power_telemetry import DevicePowerSampler
from infer_rsi.bench.real_workloads import build_real_scenario_specs, evaluate_fc_ast_rate


def _is_point_passing(
    summary: dict[str, Any],
    *,
    min_sla_rate: float,
    max_error_rate: float = 0.0,
) -> bool:
    total = max(1, int(summary.get("total_requests", 0)))
    err_rate = int(summary.get("errors", 0)) / total
    return float(summary.get("sla_pass_rate", 0.0)) >= min_sla_rate and err_rate <= max_error_rate


def sweep_slo_frontier(
    eval_qps_fn: Callable[[float], dict[str, Any]],
    *,
    qps_low: float = 1.0,
    qps_high: float = 64.0,
    num_cards: float = 1.0,
    min_sla_rate: float = 0.90,
    max_steps: int = 7,
    tolerance_qps: float = 0.5,
    probe_overload: bool = True,
) -> dict[str, Any]:
    """Exponential ramp + binary search to pinpoint `Max Goodput/Card @ SLO`."""
    points: list[dict[str, Any]] = []

    def _probe(qps: float, label: str) -> dict[str, Any]:
        rep = dict(eval_qps_fn(round(float(qps), 3)))
        rep["target_qps"] = round(float(qps), 3)
        rep["phase"] = label
        rep["passed_slo"] = _is_point_passing(rep, min_sla_rate=min_sla_rate)
        points.append(rep)
        return rep

    lo_q = max(0.1, float(qps_low))
    hi_q = max(lo_q, float(qps_high))
    best_pass: dict[str, Any] | None = None
    first_fail: dict[str, Any] | None = None

    p_lo = _probe(lo_q, "ramp_low")
    if p_lo["passed_slo"]:
        best_pass = p_lo
    else:
        return {
            "max_qps_at_slo": 0.0,
            "max_goodput_per_card_at_slo": 0.0,
            "max_concurrent_users_at_slo": 0,
            "slo_ceiling_found": False,
            "overload_point": None,
            "frontier_points": points,
        }

    # Ramp upward until SLO fails or qps_high is reached.
    cur = lo_q
    while len(points) < max_steps and cur < hi_q:
        nxt = min(hi_q, round(cur * 2.0, 3))
        if nxt <= cur:
            break
        rep = _probe(nxt, "ramp_up")
        if rep["passed_slo"]:
            best_pass = rep
            cur = nxt
        else:
            first_fail = rep
            break

    # Binary search between best_pass and first_fail to tighten the SLO cliff.
    if first_fail is not None:
        lo_s = float(best_pass["target_qps"])
        hi_s = float(first_fail["target_qps"])
        while len(points) < max_steps and (hi_s - lo_s) > tolerance_qps:
            mid = round((lo_s + hi_s) / 2.0, 3)
            if mid <= lo_s or mid >= hi_s:
                break
            rep = _probe(mid, "binary_tighten")
            if rep["passed_slo"]:
                best_pass = rep
                lo_s = mid
            else:
                first_fail = rep
                hi_s = mid

    overload_pt: dict[str, Any] | None = None
    if probe_overload and best_pass is not None:
        ov_qps = round(float(best_pass["target_qps"]) * 1.30, 3)
        overload_pt = _probe(ov_qps, "overload_1.3x")

    max_qps = float(best_pass["effective_goodput_qps"]) if best_pass else 0.0
    max_users = int(best_pass.get("max_active_users", 0)) if best_pass else 0
    return {
        "primary_kpi": "max_goodput_per_card_at_slo",
        "max_qps_at_slo": round(max_qps, 3),
        "max_target_qps_at_slo": round(float(best_pass["target_qps"]), 3) if best_pass else 0.0,
        "max_goodput_per_card_at_slo": round(max_qps / max(num_cards, 0.5), 4),
        "in_flight_concurrency_at_slo": max_users,
        "max_concurrent_users_at_slo": max_users,  # deprecated alias for in_flight_concurrency_at_slo
        "slo_ceiling_found": first_fail is not None,
        "min_sla_rate": min_sla_rate,
        "num_cards": round(float(num_cards), 2),
        "overload_point": overload_pt,
        "frontier_points": sorted(points, key=lambda r: float(r["target_qps"])),
    }


def _reset_apc_strict(reset_urls: list[str]) -> tuple[int, int]:
    """Reset APC caches and report `(reset_ok_count, reset_failure_count)`."""
    if not reset_urls:
        return 0, 0
    from infer_rsi.bench.cc_stage_score import _execute_verified_apc_reset

    rep = _execute_verified_apc_reset(reset_urls, context="pareto_sweeper")
    return (len(reset_urls), 0) if rep.get("ok") else (0, max(1, int(rep.get("failed_count", 1))))


def _main_impl(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Open-Loop SLO Capacity Frontier Sweeper (Benchmark v3)")
    ap.add_argument("--url", required=True)
    ap.add_argument("--model", default="qwen4-35b-a3b")
    ap.add_argument("--tokenizer", default="")
    ap.add_argument("--scenario", default="short_fc_online")
    ap.add_argument("--hw-profile", required=True)
    ap.add_argument("--num-dies", type=int, default=8)
    ap.add_argument("--count", type=int, default=120)
    ap.add_argument("--qps-low", type=float, default=1.0)
    ap.add_argument("--qps-high", type=float, default=64.0)
    ap.add_argument("--max-steps", type=int, default=7)
    ap.add_argument("--min-sla-rate", type=float, default=0.90)
    ap.add_argument("--warmup-s", type=float, default=10.0)
    ap.add_argument("--steady-s", type=float, default=60.0)
    ap.add_argument("--max-concurrency", type=int, default=256)
    ap.add_argument("--burstiness", type=float, default=1.0)
    ap.add_argument("--no-probe-overload", action="store_true")
    ap.add_argument("--engine", choices=("auto", "vllm", "aiperf", "builtin"), default="auto")
    ap.add_argument("--power-source", choices=("auto", "npu", "gpu", "none"), default="auto")
    ap.add_argument("--dev-ids", default="")
    ap.add_argument("--reset-url", action="append", default=[])
    ap.add_argument("--dataset-path", default="")
    ap.add_argument("--vision-dataset-dir", default="")
    ap.add_argument("--seed", type=int, default=20261231)
    ap.add_argument("--archive-dir", default="")
    ap.add_argument("--run-id", default="")
    ap.add_argument("--git-sha", default="unknown")
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)

    specs = build_real_scenario_specs(
        args.scenario,
        count=args.count,
        seed=args.seed,
        dataset_path=args.dataset_path or None,
        vision_dataset_dir=args.vision_dataset_dir or None,
    )
    wk = workload_kind_for_scenario(args.scenario)
    engine, rationale = select_best_engine(wk, preferred=args.engine)
    specs_by_id = {s.req_id: s for s in specs}
    num_cards = physical_cards_for(args.hw_profile, args.num_dies)
    dev_ids = {int(x) for x in args.dev_ids.split(",") if x.strip()} if args.dev_ids else None
    reset_urls = [u.strip() for item in args.reset_url for u in str(item).split(",") if u.strip()]
    total_reset_ok = 0
    total_reset_fail = 0
    probe_idx = 0
    t_start = datetime.now(timezone.utc).isoformat()

    def _specs_for_qps(qps: float, *, current_probe_idx: int) -> tuple[list[BenchRequestSpec], dict[int, BenchRequestSpec], int]:
        needed = min(5000, max(int(args.count), int(math.ceil(qps * (args.warmup_s + args.steady_s) * 1.15))))
        if args.scenario == "cold_longctx_hol":
            # Rebuild with a strictly incrementing per-probe seed so P-side KV blocks
            # cannot leak across probe points or wrap within a high-QPS window.
            probe_seed = int(args.seed) + current_probe_idx * 1009
            fresh = build_real_scenario_specs(
                args.scenario,
                count=needed,
                seed=probe_seed,
                dataset_path=args.dataset_path or None,
                vision_dataset_dir=args.vision_dataset_dir or None,
            )
            return fresh, {s.req_id: s for s in fresh}, probe_seed
        if needed <= len(specs):
            return specs, specs_by_id, int(args.seed)
        from dataclasses import replace
        expanded = [replace(specs[i % len(specs)], req_id=i) for i in range(needed)]
        return expanded, {s.req_id: s for s in expanded}, int(args.seed)

    def _eval_at_qps(qps: float) -> dict[str, Any]:
        nonlocal total_reset_ok, total_reset_fail, probe_idx
        current_probe = probe_idx
        probe_idx += 1
        r_ok, r_fail = _reset_apc_strict(reset_urls)
        total_reset_ok += r_ok
        total_reset_fail += r_fail
        if r_fail > 0:
            raise SystemExit(f"[PARETO_APC_RESET_FAILED] qps={qps} apc_reset_failures={r_fail}")
        run_specs, run_by_id, run_seed = _specs_for_qps(qps, current_probe_idx=current_probe)
        sampler = DevicePowerSampler(args.power_source, dev_ids=dev_ids)
        sampler.start()
        res = execute_with_engine(
            engine,
            args.url,
            args.model,
            run_specs,
            tokenizer=args.tokenizer or None,
            workload_kind=wk,
            arrival_mode="poisson",
            arrival_rate_qps=qps,
            burstiness=args.burstiness,
            max_concurrency=args.max_concurrency,
            warmup_s=args.warmup_s,
            steady_s=args.steady_s,
            seed=run_seed,
        )
        pwr = sampler.stop_summary()
        avg_w = float(pwr.get("avg_w") or 0.0)
        res["avg_power_w"] = avg_w
        res["power_backend"] = pwr.get("backend", "none")
        res["num_requests_dispatched"] = len(run_specs)
        out_tps = float(res.get("output_tok_s") or 0.0)
        res["tok_per_mw"] = round(out_tps / (avg_w / 1e6), 1) if avg_w > 0 else 0.0
        fc_rate = evaluate_fc_ast_rate(res.get("raw_observations") or [], run_by_id)
        if fc_rate is not None:
            res["fc_ast_pass_rate"] = fc_rate
        return res

    frontier = sweep_slo_frontier(
        _eval_at_qps,
        qps_low=args.qps_low,
        qps_high=args.qps_high,
        num_cards=num_cards,
        min_sla_rate=args.min_sla_rate,
        max_steps=args.max_steps,
        probe_overload=not args.no_probe_overload,
    )
    report: dict[str, Any] = {
        "schema_version": "bench_v3_frontier",
        "scenario": args.scenario,
        "hardware_profile": args.hw_profile,
        "num_dies": args.num_dies,
        "num_cards": num_cards,
        "engine_selected": engine,
        "engine_rationale": rationale,
        "started_at_utc": t_start,
        "ended_at_utc": datetime.now(timezone.utc).isoformat(),
        "apc_reset_count": total_reset_ok,
        "apc_reset_failures": total_reset_fail,
        "efficiency_decoupled": True,
        **frontier,
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    if args.archive_dir and args.run_id:
        from infer_rsi.ops.run_archive import archive_run_manifest

        archive_run_manifest(
            run_id=args.run_id,
            script_id="pareto_sweeper",
            code_provenance={"repo": "open-infer-rsi-lab", "git_sha": args.git_sha},
            hardware_fingerprint={"hardware_profile": args.hw_profile, "model_id": args.model},
            params_snapshot={
                "scenario": args.scenario, "qps_low": args.qps_low, "qps_high": args.qps_high,
                "min_sla_rate": args.min_sla_rate, "warmup_s": args.warmup_s, "steady_s": args.steady_s,
                "engine": engine, "power_source": args.power_source,
            },
            result_summary=report,
            archive_dir=args.archive_dir,
        )
    print(
        f"[PARETO_SAVED] {args.out} max_goodput_per_card={report['max_goodput_per_card_at_slo']} "
        f"in_flight_conc={report['in_flight_concurrency_at_slo']} engine={engine}",
        flush=True,
    )
    return 0


def main(argv: list[str] | None = None) -> int:
    if os.environ.get("INFER_RSI_PROFILE_LOG", "").strip().lower() not in {"0", "off", "false", "none"}:
        try:
            from infer_rsi.ops.tool_kb_profiler import profile_cli_main
            return profile_cli_main("pareto_sweeper", _main_impl, argv)
        except ImportError:
            pass
    return _main_impl(argv)


if __name__ == "__main__":
    raise SystemExit(main())
