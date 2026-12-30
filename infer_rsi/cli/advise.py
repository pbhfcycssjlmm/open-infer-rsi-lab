# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CLI domain ``infer-rsi advise`` (scenario, topology, sizing, doctor & calibration)."""

from __future__ import annotations

import argparse
from dataclasses import asdict, is_dataclass
import json
from pathlib import Path

from infer_rsi.advisor import (
    DeploymentAdvisor,
    DoctorRequest,
    ScenarioSpec,
    audit_agent_harness_history,
    audit_decode_roofline,
    diagnose_hardware_requirements,
    list_unified_goal_profiles,
    recommend_pd_topology,
    recommend_state_asymmetric_topology,
    resolve_unified_goal_profile,
)
from infer_rsi.advisor.auto_calibrator import (
    ObservedTrafficSample,
    PriorWorkloadSpec,
    run_closed_loop_calibration,
)
from infer_rsi.core.types import ExitCode


def _cmd_scenario(args: argparse.Namespace) -> int:
    plan = DeploymentAdvisor(args.profile).advise(
        ScenarioSpec(
            host_profile=args.host_profile,
            driver_version=args.driver,
            max_model_len=args.max_model_len,
            workload=args.workload,
            concurrency=args.concurrency,
        )
    )
    if args.json:
        print(json.dumps(plan.to_dict(), indent=2, ensure_ascii=False))
    else:
        print(f"[{plan.tier}] {plan.topology} (spec={plan.spec_mode} K={plan.num_speculative_tokens})")
        print(f"  yield: {plan.expected_yield}")
    return int(ExitCode.OK)


def _cmd_doctor(args: argparse.Namespace) -> int:
    rep = DeploymentAdvisor(args.profile).doctor(
        DoctorRequest(
            spec_mode=args.spec_mode,
            driver_version=args.driver,
            cann_version=args.cann,
            strict_env=args.strict_env,
            max_num_seqs=args.max_num_seqs,
            max_model_len=args.max_model_len,
            max_num_batched_tokens=args.max_num_batched_tokens,
            decode_cg_max=args.decode_cg_max,
            is_pd=args.is_pd,
            enable_prefix_caching=args.enable_prefix_caching,
            mamba_block_size=args.mamba_block_size,
            host_profile=args.host_profile,
        )
    )
    if args.json:
        print(rep.to_json())
    else:
        print(f"[{rep.status}] {rep.summary}")
        for f in rep.findings:
            print(f"  - [{f.severity.value.upper():5s}] {f.code}: {f.message}")
    return int(rep.exit_code)


def _cmd_pareto(args: argparse.Namespace) -> int:
    pts = recommend_pd_topology(context_tokens=args.context_tokens, concurrency=args.concurrency)
    if args.json:
        print(json.dumps([p.to_dict() for p in pts], indent=2, ensure_ascii=False))
    else:
        for idx, p in enumerate(pts, 1):
            sla = "PASS" if p.sla_pass else "MISS"
            print(f"  {idx}. {p.topology:24s} {p.tok_s_per_die:6.1f} tok/s/die TTFT={p.ttft_p95_ms:.0f}ms TPOT={p.tpot_ms:.1f}ms SLA={sla}")
    return int(ExitCode.OK)


def _cmd_topology(args: argparse.Namespace) -> int:
    adv = recommend_state_asymmetric_topology(
        total_dies=args.dies,
        apc_hit_rate=args.apc_hit,
        context_tokens=args.context_tokens,
        dual_side_apc=not args.no_dual_apc,
        bf16_ssm=not args.fp32_ssm,
    )
    if args.json:
        print(json.dumps(adv.to_dict(), indent=2, ensure_ascii=False))
    else:
        print(
            f"[{adv.regime}] {adv.topology_label} ({adv.total_dies} dies) "
            f"MBT={adv.recommended_mbt} (B={adv.mamba_block_size}) "
            f"RDMA~{adv.estimated_rdma_mb}MB (-{adv.rdma_reduction_pct}%) "
            f"ref_8die~{adv.expected_tok_s_per_die} tok/s/die @ {adv.expected_suite2_qps_8die} QPS"
        )
        for g in adv.guardrails:
            print(f"  - {g}")
    return int(ExitCode.OK)


def _cmd_hardware_sizing(args: argparse.Namespace) -> int:
    rep = diagnose_hardware_requirements(
        target_qps=args.qps,
        context_tokens=args.context_tokens,
        output_tokens=args.output_tokens,
        tpot_slo_ms=args.tpot_slo_ms,
        apc_hit_rate=args.apc_hit,
        num_tenants=args.tenants,
        avg_think_time_s=args.think_time_s,
        enable_sleep_elasticity=not args.no_sleep,
        is_hybrid_gdn=not args.pure_attention,
        hbm_opt_saved_gb=args.hbm_saved_gb,
    )
    print(json.dumps(rep, indent=2, ensure_ascii=False))
    return 0


def _cmd_prefix_audit(args: argparse.Namespace) -> int:
    turns = json.loads(Path(args.turns_json).read_text(encoding="utf-8"))
    rep = audit_agent_harness_history(turns, block_size=args.block_size, prefill_tok_per_s=args.prefill_tok_s)

    def _ser(obj: object) -> object:
        if hasattr(obj, "to_dict"):
            return obj.to_dict()
        if is_dataclass(obj) and not isinstance(obj, type):
            return asdict(obj)
        return getattr(obj, "value", str(obj))

    print(json.dumps(rep, indent=2, ensure_ascii=False, default=_ser))
    return 0 if rep.get("break_count", 0) == 0 else 2


def _cmd_roofline_audit(args: argparse.Namespace) -> int:
    ops = json.loads(Path(args.ops_json).read_text(encoding="utf-8"))
    rep = audit_decode_roofline(
        ops,
        total_kern_ms=args.total_kern_ms,
        launch_floor_us=args.launch_floor_us,
        min_headroom_pct=args.min_headroom_pct,
    )
    print(json.dumps(rep, indent=2, ensure_ascii=False))
    return 0


def _cmd_auto_calibrate(args: argparse.Namespace) -> int:
    prior = PriorWorkloadSpec(
        total_dies=args.total_dies,
        target_qps=args.target_qps,
        context_tokens=args.ctx_tokens,
        tpot_slo_ms=args.tpot_slo_ms,
        prefix_hit_pct=args.prefix_hit_pct,
        domain_vocab_calibratable=not args.no_domain_vocab,
    )
    obs = ObservedTrafficSample(
        obs_qps=args.obs_qps,
        obs_context_tokens=args.obs_ctx_tokens,
        obs_prefix_hit_pct=args.obs_prefix_hit_pct,
        obs_kv_usage_pct=args.obs_kv_pct,
        obs_tpot_p95_ms=args.obs_tpot_ms,
        obs_p_queue=args.obs_p_queue,
        obs_d_queue=args.obs_d_queue,
        obs_active_p=args.obs_p_dies,
        obs_active_d=args.obs_d_dies,
    )
    res = run_closed_loop_calibration(
        prior, obs, router_url=args.router_url, dry_run=args.dry_run or not bool(args.router_url)
    )
    if args.out:
        out_p = Path(args.out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(res, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(res, indent=2, ensure_ascii=False))
    return 0 if res.get("ok") else 2


def _cmd_goal_profile(args: argparse.Namespace) -> int:
    payload = (
        {"goals": list_unified_goal_profiles()}
        if args.goal == "list"
        else resolve_unified_goal_profile(args.goal)
    )
    print(json.dumps(payload, indent=2, ensure_ascii=False))
    return 0


def register_advise_subparser(top: argparse._SubParsersAction) -> None:
    p_adv = top.add_parser("advise", help="Deployment sizing, topology, diagnostics & closed-loop calibration")
    ap = p_adv.add_subparsers(dest="action", required=True)

    a_sc = ap.add_parser("scenario", help="Pre-deployment scenario recommendation")
    a_sc.add_argument("--profile", default="qwen4-35b-a3b")
    a_sc.add_argument("--host-profile", default="320vcpu_a3_910c")
    a_sc.add_argument("--driver", default="25.5.1")
    a_sc.add_argument("--max-model-len", type=int, default=131072)
    a_sc.add_argument("--workload", default="prod_pd")
    a_sc.add_argument("--concurrency", type=int, default=8)
    a_sc.add_argument("--json", action="store_true")
    a_sc.set_defaults(func=_cmd_scenario)

    a_top = ap.add_parser("topology", help="State-Asymmetric P:D topology ratio advisor (Dual-APC)")
    a_top.add_argument("--dies", type=int, default=8)
    a_top.add_argument("--apc-hit", type=float, default=0.70, help="Expected prefix-cache hit rate in [0.0, 1.0]")
    a_top.add_argument("--context-tokens", type=int, default=16384)
    a_top.add_argument("--no-dual-apc", action="store_true")
    a_top.add_argument("--fp32-ssm", action="store_true")
    a_top.add_argument("--json", action="store_true")
    a_top.set_defaults(func=_cmd_topology)

    a_hw = ap.add_parser("hardware-sizing", help="Dual-Wall KV x SLA Pareto & NPU/CPU/DRAM/RDMA/SSD sizing advisor")
    a_hw.add_argument("--qps", type=float, default=16.0)
    a_hw.add_argument("--context-tokens", type=int, default=24576)
    a_hw.add_argument("--output-tokens", type=int, default=256)
    a_hw.add_argument("--tpot-slo-ms", type=float, default=30.0)
    a_hw.add_argument("--apc-hit", type=float, default=0.80)
    a_hw.add_argument("--tenants", type=int, default=120)
    a_hw.add_argument("--think-time-s", type=float, default=10.0)
    a_hw.add_argument("--hbm-saved-gb", type=float, default=2.074)
    a_hw.add_argument("--no-sleep", action="store_true")
    a_hw.add_argument("--pure-attention", action="store_true")
    a_hw.set_defaults(func=_cmd_hardware_sizing)

    a_par = ap.add_parser("pareto", help="Predict PD vs Hybrid Pareto topology ranking")
    a_par.add_argument("--context-tokens", type=int, default=4096)
    a_par.add_argument("--concurrency", type=int, default=16)
    a_par.add_argument("--json", action="store_true")
    a_par.set_defaults(func=_cmd_pareto)

    a_doc = ap.add_parser("doctor", help="Pre-flight environment & config safety doctor")
    a_doc.add_argument("--profile", default="qwen4-35b-a3b")
    a_doc.add_argument("--host-profile", default="320vcpu_a3_910c")
    a_doc.add_argument("--spec-mode", default="mtp", choices=["mtp", "dmtp", "none"])
    a_doc.add_argument("--driver", default="auto")
    a_doc.add_argument("--cann", default="auto")
    a_doc.add_argument("--strict-env", action="store_true")
    a_doc.add_argument("--max-num-seqs", type=int, default=16)
    a_doc.add_argument("--max-model-len", type=int, default=65536)
    a_doc.add_argument("--max-num-batched-tokens", type=int, default=2048)
    a_doc.add_argument("--decode-cg-max", type=int, default=16)
    a_doc.add_argument("--is-pd", action="store_true")
    a_doc.add_argument("--enable-prefix-caching", action="store_true")
    a_doc.add_argument("--mamba-block-size", type=int, default=1152)
    a_doc.add_argument("--json", action="store_true")
    a_doc.set_defaults(func=_cmd_doctor)

    a_pa = ap.add_parser("prefix-audit", help="Detect non-append-only Agent history breaks collapsing prefix cache (INFER-RSI-E015)")
    a_pa.add_argument("--turns-json", required=True, help="JSON list of multi-turn OpenAI messages lists")
    a_pa.add_argument("--block-size", type=int, default=640)
    a_pa.add_argument("--prefill-tok-s", type=float, default=12000.0)
    a_pa.set_defaults(func=_cmd_prefix_audit)

    a_rf = ap.add_parser("roofline-audit", help="Rank NPU decode profile hotspots by SuperKernel boundary and headroom")
    a_rf.add_argument("--ops-json", required=True, help="JSON list of {name, ms, n[, avg_us]} profile ops")
    a_rf.add_argument("--total-kern-ms", type=float, required=True)
    a_rf.add_argument("--launch-floor-us", type=float, default=3.5)
    a_rf.add_argument("--min-headroom-pct", type=float, default=1.0)
    a_rf.set_defaults(func=_cmd_roofline_audit)

    a_ac = ap.add_parser("auto-calibrate", help="Closed-loop Prior -> Live Traffic Drift -> Auto-Calibration optimizer")
    a_ac.add_argument("--router-url", default="")
    a_ac.add_argument("--dry-run", action="store_true")
    a_ac.add_argument("--total-dies", type=int, default=16)
    a_ac.add_argument("--target-qps", type=float, default=18.0)
    a_ac.add_argument("--ctx-tokens", type=int, default=8192)
    a_ac.add_argument("--tpot-slo-ms", type=float, default=30.0)
    a_ac.add_argument("--prefix-hit-pct", type=float, default=55.0)
    a_ac.add_argument("--no-domain-vocab", action="store_true")
    a_ac.add_argument("--obs-qps", type=float, default=24.8)
    a_ac.add_argument("--obs-ctx-tokens", type=int, default=24576)
    a_ac.add_argument("--obs-prefix-hit-pct", type=float, default=93.2)
    a_ac.add_argument("--obs-kv-pct", type=float, default=94.5)
    a_ac.add_argument("--obs-tpot-ms", type=float, default=28.8)
    a_ac.add_argument("--obs-p-queue", type=int, default=1)
    a_ac.add_argument("--obs-d-queue", type=int, default=14)
    a_ac.add_argument("--obs-p-dies", type=int, default=8)
    a_ac.add_argument("--obs-d-dies", type=int, default=8)
    a_ac.add_argument("--out", default="")
    a_ac.set_defaults(func=_cmd_auto_calibrate)

    a_gp = ap.add_parser("goal-profile", help="Resolve one-stop integrated SDK bundle by business goal")
    a_gp.add_argument(
        "--goal",
        default="list",
        choices=["list", "cloud_sla_agent", "long_context_kv", "tidal_elastic", "max_throughput"],
    )
    a_gp.set_defaults(func=_cmd_goal_profile)
