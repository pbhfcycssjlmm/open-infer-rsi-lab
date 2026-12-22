# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CLI handlers & parser registration for Phase-2 domains (advisor, doctor, bench, verify)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from ascend_vllm.devtools.advisor import (
    DeploymentAdvisor,
    DoctorRequest,
    ScenarioSpec,
    diagnose_hardware_requirements,
    evaluate_dual_wall_kv_pareto,
    recommend_pd_topology,
    recommend_state_asymmetric_topology,
)
from ascend_vllm.devtools.bench import (
    BENCH_V2_ARCHETYPES,
    BenchRunConfig,
    active_workload_scope,
    audit_feature_bench_coverage,
    build_active_workload_payload,
    build_bench_v2_plan,
    build_peer_comparison_report,
    clear_active_workload,
    compare_bench_runs,
    list_benches,
    load_bench_arms,
    load_bench_proof,
    load_peer_metrics_json,
    probe_openai_endpoint,
    read_active_workload,
    render_peer_comparison_markdown,
    run_media_url_prefix_tech_bench,
    run_multitenant_benchmark,
    run_serving_bench,
    write_active_workload,
)
from ascend_vllm.devtools.core.types import ExitCode
from ascend_vllm.devtools.verify import (
    SoakSample,
    analyze_rss_soak,
    evaluate_mme_gate,
    run_preflight_check,
)


def _cmd_advise(args: argparse.Namespace) -> int:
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


def _cmd_bench_compare(args: argparse.Namespace) -> int:
    base = load_bench_arms(args.baseline)
    cand = load_bench_arms(args.candidate)
    rep = compare_bench_runs(
        base,
        cand,
        min_gain_pct=args.min_gain_pct,
        baseline_proof=load_bench_proof(args.baseline),
        candidate_proof=load_bench_proof(args.candidate),
        allow_harness_diff=args.allow_harness_diff,
    )
    if args.json:
        print(rep.to_json())
    else:
        print(f"[{rep.status}] {rep.summary}")
        for f in rep.findings:
            print(f"  - [{f.severity.value.upper():5s}] {f.code}: {f.message}")
    return int(rep.exit_code)


def _cmd_bench_run(args: argparse.Namespace) -> int:
    concs = tuple(int(x.strip()) for x in args.concurrencies.split(",") if x.strip())
    cfg = BenchRunConfig(
        base_url=args.base_url,
        model=args.model,
        arm=args.arm,
        host_profile=args.host_profile,
        concurrencies=concs,
        num_requests_per_c=args.num_requests,
        max_tokens=args.max_tokens,
        dies=args.dies,
        endpoint_mode=args.endpoint_mode,
        enable_thinking=args.enable_thinking,
        timeout_s=args.timeout_s,
        warmup_requests=args.warmup,
        warmup_concurrency=args.warmup_concurrency,
        dataset_path=args.dataset or None,
        per_domain=args.per_domain,
        commit_sha=args.commit_sha,
        image_digest=args.image_digest,
    )
    if args.dry_run:
        print(json.dumps({"dry_run": True, "config": cfg.to_dict()}, indent=2, ensure_ascii=False))
        return int(ExitCode.OK)
    ds_name = Path(args.dataset).name if args.dataset else ""
    with active_workload_scope(
        bench_id=getattr(args, "bench_id", "") or "",
        custom_label=f"在线压测 · {args.arm}" + (f" ({ds_name})" if ds_name else ""),
        dataset_spec=f"并发 {args.concurrencies} · max_tokens={args.max_tokens}" + (f" · 数据集 {ds_name}" if ds_name else ""),
        command_summary=f"mallm bench run --arm {args.arm} --concurrencies {args.concurrencies}",
    ):
        rep = run_serving_bench(cfg)
    if args.out:
        out_p = Path(args.out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(rep.to_json() + "\n", encoding="utf-8")
    if args.json:
        print(rep.to_json())
    else:
        print(f"[{rep.status}] {rep.summary}")
        for f in rep.findings:
            print(f"  - [{f.severity.value.upper():5s}] {f.code}: {f.message}")
    return int(rep.exit_code)


def _cmd_bench_v2(args: argparse.Namespace) -> int:
    if args.list_archetypes or not args.archetype:
        items = [v.to_dict() for v in BENCH_V2_ARCHETYPES.values()]
        if args.json:
            print(json.dumps(items, indent=2, ensure_ascii=False))
        else:
            for a in BENCH_V2_ARCHETYPES.values():
                print(
                    f"- {a.name:24s} [{a.category:24s}] apc={a.target_apc_hit:.0%} "
                    f"out={a.max_tokens:4d} think={a.enable_thinking!s:5s} models={','.join(a.recommended_models)}"
                )
        return int(ExitCode.OK)
    rep = build_bench_v2_plan(
        args.archetype,
        total_dies=args.dies,
        host_profile=args.host_profile,
        model_profile=args.model_profile,
    )
    if args.json:
        print(rep.to_json())
    else:
        print(f"[{rep.status}] {rep.summary}")
        for f in rep.findings:
            print(f"  - [{f.severity.value.upper():5s}] {f.code}: {f.message}")
    return int(rep.exit_code)


def _cmd_bench_multitenant(args: argparse.Namespace) -> int:
    p_ports = [int(x) for x in args.prefill_ports.split(",") if x.strip()] if args.prefill_ports else []
    d_ports = [int(x) for x in args.decode_ports.split(",") if x.strip()] if args.decode_ports else []
    with active_workload_scope(
        bench_id="comm_multitenant_24k_zipf",
        dataset_spec=f"{args.workspaces} 租户 {args.distribution} (s={args.zipf_s}) · c={args.concurrency} · max_tokens={args.max_tokens}",
        command_summary=f"mallm bench multitenant --workspaces {args.workspaces} --concurrency {args.concurrency}",
    ):
        rep = run_multitenant_benchmark(
            host=args.host,
            port=args.port,
            model=args.model,
            total_dies=args.dies,
            num_workspaces=args.workspaces,
            num_steady_requests=args.requests,
            concurrency=args.concurrency,
            warm_concurrency=args.warm_concurrency,
            max_tokens=args.max_tokens,
            target_prefix_words=args.prefix_words,
            distribution=args.distribution,
            zipf_s=args.zipf_s,
            seed=args.seed,
            mode_tag=args.mode_tag,
            prefill_ports=p_ports,
            decode_ports=d_ports,
            repo_dir=args.repo_dir or None,
            enable_thinking=bool(args.enable_thinking),
            timeout_s=args.timeout_s,
            reset_prefix_cache=bool(args.reset_prefix_cache),
            preset=args.preset or None,
        )
    if args.out:
        Path(args.out).write_text(json.dumps(rep, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(rep, indent=2, ensure_ascii=False))
    return 0 if rep["steady"]["errors"] == 0 else 2


def _cmd_verify_mme(args: argparse.Namespace) -> int:
    if args.score_json:
        obj = json.loads(Path(args.score_json).read_text(encoding="utf-8"))
        total = float(obj.get("total") or obj.get("total_score") or 0.0)
        errors = int(obj.get("error_records", obj.get("errors", 0)) or 0)
        unparsed = int(obj.get("unparsed_responses", obj.get("unparsed", 0)) or 0)
    else:
        total, errors, unparsed = float(args.score), int(args.errors), int(args.unparsed)
    rep = evaluate_mme_gate(
        total_score=total,
        errors=errors,
        unparsed=unparsed,
        profile=args.profile,
        cand_preds_path=args.cand_preds,
        ref_preds_path=args.ref_preds,
        claim_lossless=args.claim_lossless,
        sequential=args.sequential,
        alpha=args.alpha,
        host_profile=args.host_profile,
    )
    print(rep.to_json() if args.json else f"[{rep.status}] {rep.summary}")
    return int(rep.exit_code)


def _cmd_verify_soak(args: argparse.Namespace) -> int:
    raw = json.loads(Path(args.samples).read_text(encoding="utf-8"))
    samples = [
        SoakSample(
            elapsed_s=float(s["elapsed_s"]),
            requests=int(s["requests"]),
            rss_mb=float(s["rss_mb"]),
            hbm_mb=float(s["hbm_mb"]) if s.get("hbm_mb") is not None else None,
        )
        for s in raw
    ]
    rep = analyze_rss_soak(
        samples,
        headroom_gb=args.headroom_gb,
        sla_hours=args.sla_hours,
        max_kb_per_req=args.max_kb_per_req,
        host_profile=args.host_profile,
    )
    print(rep.to_json() if args.json else f"[{rep.status}] {rep.summary}")
    return int(rep.exit_code)


def _cmd_verify_soak_preflight(args: argparse.Namespace) -> int:
    pf = run_preflight_check(base_url=args.base_url or "")
    print(json.dumps(pf, indent=2, ensure_ascii=False))
    return 0 if pf.get("core_ready") else 1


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


def _cmd_bench_peer_compare(args: argparse.Namespace) -> int:
    if args.ours_json and args.peer_json:
        ours = load_peer_metrics_json(args.ours_json)
        peer = load_peer_metrics_json(args.peer_json)
    elif args.url_ours and args.url_peer:
        prompts = [f"Summarize key systems trade-offs in cloud LLM serving (probe {i})." for i in range(args.num_prompts)]
        ours = probe_openai_endpoint(args.name_ours, args.url_ours, model=args.model, prompts=prompts, max_tokens=args.max_tokens)
        peer = probe_openai_endpoint(args.name_peer, args.url_peer, model=args.peer_model or args.model, prompts=prompts, max_tokens=args.max_tokens)
    else:
        raise SystemExit("mallm bench peer-compare requires (--ours-json & --peer-json) or (--url-ours & --url-peer)")
    rep = build_peer_comparison_report(ours, peer, dataset_name=args.dataset)
    if args.markdown:
        print(render_peer_comparison_markdown(rep))
    else:
        print(json.dumps(rep, indent=2, ensure_ascii=False))
    return 0


def _cmd_bench_catalog(args: argparse.Namespace) -> int:
    payload: dict[str, object] = {
        "track": args.track,
        "feature": args.feature,
        "benches": list_benches(track=args.track, feature=args.feature),
    }
    exit_code = 0
    if args.audit:
        audit = audit_feature_bench_coverage()
        payload["audit"] = audit
        if not audit["ok"]:
            exit_code = 2
    if args.run_media_url_bench:
        mb = run_media_url_prefix_tech_bench(num_images=args.num_images)
        payload["media_url_tech_bench"] = mb
        if not mb["passed"]:
            exit_code = 2
    if args.json:
        print(json.dumps(payload, indent=2, ensure_ascii=False))
    else:
        for b in payload["benches"]:  # type: ignore[union-attr]
            print(f"[{b['track']:10s}] {b['bench_id']:30s} | {b['name_zh']} | status={b['status']}")
        if "audit" in payload:
            a = payload["audit"]  # type: ignore[assignment]
            print(f"AUDIT: {a['verdict']} (features={a['total_features']}, tech={a['total_technical_benches']}, comm={a['total_commercial_benches']})")
        if "media_url_tech_bench" in payload:
            m = payload["media_url_tech_bench"]  # type: ignore[assignment]
            print(f"MEDIA_URL_BENCH: raw={m['raw_byte_match_ratio']:.2%} -> weighted={m['weighted_media_match_ratio']:.2%} (+{m['affinity_gain_pp']}pp) passed={m['passed']}")
    return exit_code


def _cmd_bench_active(args: argparse.Namespace) -> int:
    if args.show:
        print(json.dumps(read_active_workload(state_file=args.state_file or None), indent=2, ensure_ascii=False))
        return 0
    if args.clear:
        res = clear_active_workload(state_file=args.state_file or None, dashboard_url=args.dashboard_url)
        print(json.dumps(res, indent=2, ensure_ascii=False))
        return 0
    payload = build_active_workload_payload(
        bench_id=args.bench_id,
        custom_label=args.custom_label,
        dataset_spec=args.dataset_spec,
        expected_effect=args.expected_effect,
        status=args.status,
        goal_profile=args.goal_profile,
        command_summary=args.command_summary,
    )
    res = write_active_workload(payload, state_file=args.state_file or None, dashboard_url=args.dashboard_url)
    print(json.dumps(res, indent=2, ensure_ascii=False))
    return 0


def register_phase2_subparsers(top: argparse._SubParsersAction) -> None:
    """Attach advise, doctor, pareto, bench, and verify commands to root CLI parser."""
    p_adv = top.add_parser("advise", help="Pre-deployment scenario advisor")
    p_adv.add_argument("--profile", default="qwen4-35b-a3b")
    p_adv.add_argument("--host-profile", default="320vcpu_a3_910c")
    p_adv.add_argument("--driver", default="25.5.1")
    p_adv.add_argument("--max-model-len", type=int, default=131072)
    p_adv.add_argument("--workload", default="prod_pd")
    p_adv.add_argument("--concurrency", type=int, default=8)
    p_adv.add_argument("--json", action="store_true")
    p_adv.set_defaults(func=_cmd_advise)

    p_doc = top.add_parser("doctor", help="Pre-flight environment & config safety doctor")
    p_doc.add_argument("--profile", default="qwen4-35b-a3b")
    p_doc.add_argument("--host-profile", default="320vcpu_a3_910c")
    p_doc.add_argument("--spec-mode", default="mtp", choices=["mtp", "dmtp", "none"])
    p_doc.add_argument("--driver", default="auto", help="HDK driver version or 'auto' to probe host")
    p_doc.add_argument("--cann", default="auto", help="CANN version or 'auto' to probe container")
    p_doc.add_argument("--strict-env", action="store_true", help="Escalate driver/CANN drift to hard ERROR")
    p_doc.add_argument("--max-num-seqs", type=int, default=16)
    p_doc.add_argument("--max-model-len", type=int, default=65536)
    p_doc.add_argument("--max-num-batched-tokens", type=int, default=2048)
    p_doc.add_argument("--decode-cg-max", type=int, default=16)
    p_doc.add_argument("--is-pd", action="store_true")
    p_doc.add_argument("--enable-prefix-caching", action="store_true")
    p_doc.add_argument("--mamba-block-size", type=int, default=1152)
    p_doc.add_argument("--json", action="store_true")
    p_doc.set_defaults(func=_cmd_doctor)

    p_par = top.add_parser("pareto", help="Predict PD vs Hybrid Pareto topology ranking")
    p_par.add_argument("--context-tokens", type=int, default=4096)
    p_par.add_argument("--concurrency", type=int, default=16)
    p_par.add_argument("--json", action="store_true")
    p_par.set_defaults(func=_cmd_pareto)

    p_top = top.add_parser("topology", help="State-Asymmetric P:D topology ratio advisor (0.35.0+ Dual-APC)")
    p_top.add_argument("--dies", type=int, default=8)
    p_top.add_argument("--apc-hit", type=float, default=0.70, help="Expected prefix-cache hit rate in [0.0, 1.0]")
    p_top.add_argument("--context-tokens", type=int, default=16384)
    p_top.add_argument("--no-dual-apc", action="store_true")
    p_top.add_argument("--fp32-ssm", action="store_true")
    p_top.add_argument("--json", action="store_true")
    p_top.set_defaults(func=_cmd_topology)

    p_hw = top.add_parser("hardware-sizing", help="Dual-Wall KV x SLA Pareto & NPU/CPU/DRAM/RDMA/SSD hardware sizing advisor")
    p_hw.add_argument("--qps", type=float, default=16.0)
    p_hw.add_argument("--context-tokens", type=int, default=24576)
    p_hw.add_argument("--output-tokens", type=int, default=256)
    p_hw.add_argument("--tpot-slo-ms", type=float, default=30.0)
    p_hw.add_argument("--apc-hit", type=float, default=0.80)
    p_hw.add_argument("--tenants", type=int, default=120)
    p_hw.add_argument("--think-time-s", type=float, default=10.0)
    p_hw.add_argument("--hbm-saved-gb", type=float, default=2.074)
    p_hw.add_argument("--no-sleep", action="store_true")
    p_hw.add_argument("--pure-attention", action="store_true")
    p_hw.set_defaults(func=_cmd_hardware_sizing)

    p_bench = top.add_parser("bench", help="Standardized same-host benchmark ledger SDK")
    bp = p_bench.add_subparsers(dest="action", required=True)
    b_cmp = bp.add_parser("compare", help="Compare two bench arm JSON files (forbids cross-host deltas)")
    b_cmp.add_argument("--baseline", required=True)
    b_cmp.add_argument("--candidate", required=True)
    b_cmp.add_argument("--min-gain-pct", type=float, default=0.0)
    b_cmp.add_argument("--allow-harness-diff", action="store_true")
    b_cmp.add_argument("--json", action="store_true")
    b_cmp.set_defaults(func=_cmd_bench_compare)

    b_pc = bp.add_parser("peer-compare", help="Black-box same-dataset A-vs-B comparison against peer/external endpoints")
    b_pc.add_argument("--ours-json", default="")
    b_pc.add_argument("--peer-json", default="")
    b_pc.add_argument("--url-ours", default="")
    b_pc.add_argument("--url-peer", default="")
    b_pc.add_argument("--name-ours", default="open-infer-Cloud")
    b_pc.add_argument("--name-peer", default="Peer-Service")
    b_pc.add_argument("--model", default="qwen4-35b-a3b")
    b_pc.add_argument("--peer-model", default="")
    b_pc.add_argument("--dataset", default="standard_blackbox_suite")
    b_pc.add_argument("--num-prompts", type=int, default=5)
    b_pc.add_argument("--max-tokens", type=int, default=64)
    b_pc.add_argument("--markdown", action="store_true")
    b_pc.set_defaults(func=_cmd_bench_peer_compare)

    b_cat = bp.add_parser("catalog", help="Dual-track Technical vs Commercial bench catalog & feature coverage audit")
    b_cat.add_argument("--track", choices=["all", "technical", "commercial"], default="all")
    b_cat.add_argument("--feature", default="")
    b_cat.add_argument("--audit", action="store_true", help="Fail-closed check that every feature has both technical & commercial benches")
    b_cat.add_argument("--run-media-url-bench", action="store_true", help="Run zero-NPU aibrix#3914 multimodal media-URL prefix weighting tech bench")
    b_cat.add_argument("--num-images", type=int, default=6)
    b_cat.add_argument("--json", action="store_true")
    b_cat.set_defaults(func=_cmd_bench_catalog)

    b_run = bp.add_parser("run", help="Run online OpenAI-compatible serving benchmark & Prometheus AL sweep")
    b_run.add_argument("--base-url", required=True, help="Target server URL, e.g. http://127.0.0.1:8000")
    b_run.add_argument("--model", required=True, help="Served model name")
    b_run.add_argument("--arm", default="candidate")
    b_run.add_argument("--host-profile", required=True, help="Mandatory host_profile (e.g. 320vcpu_a3_910c)")
    b_run.add_argument("--concurrencies", default="1,4,8,12")
    b_run.add_argument("--num-requests", type=int, default=8)
    b_run.add_argument("--max-tokens", type=int, default=256)
    b_run.add_argument("--dies", type=int, default=1)
    b_run.add_argument("--endpoint-mode", choices=["chat", "completions"], default="chat")
    b_run.add_argument("--enable-thinking", action="store_true")
    b_run.add_argument("--timeout-s", type=float, default=180.0)
    b_run.add_argument("--warmup", type=int, default=1)
    b_run.add_argument("--warmup-concurrency", type=int, default=0, help="0=auto min(warmup, dies)")
    b_run.add_argument("--dataset", default="")
    b_run.add_argument("--per-domain", type=int, default=0)
    b_run.add_argument("--commit-sha", default="")
    b_run.add_argument("--image-digest", default="")
    b_run.add_argument("--out", default="")
    b_run.add_argument("--dry-run", action="store_true")
    b_run.add_argument("--json", action="store_true")
    b_run.set_defaults(func=_cmd_bench_run)

    b_v2 = bp.add_parser("v2", help="Bench V2 generational workload archetypes, Fixed-APC & topology planner")
    b_v2.add_argument("--archetype", default="", help="Bench V2 archetype name (omit or --list-archetypes to list)")
    b_v2.add_argument("--list-archetypes", action="store_true")
    b_v2.add_argument("--dies", type=int, default=8)
    b_v2.add_argument("--host-profile", default="320vcpu_a3_910c")
    b_v2.add_argument("--model-profile", default="qwen4-35b-a3b")
    b_v2.add_argument("--json", action="store_true")
    b_v2.set_defaults(func=_cmd_bench_v2)

    b_mt = bp.add_parser("multitenant", help="Run authentic single-harness+repo multi-tenant Uniform/Zipf benchmark")
    b_mt.add_argument("--host", default="127.0.0.1")
    b_mt.add_argument("--port", type=int, default=19910)
    b_mt.add_argument("--model", default="qwen4-35b-a3b")
    b_mt.add_argument("--dies", type=int, default=8)
    b_mt.add_argument("--workspaces", type=int, default=120)
    b_mt.add_argument("--requests", type=int, default=360)
    b_mt.add_argument("--concurrency", type=int, default=128)
    b_mt.add_argument("--warm-concurrency", type=int, default=64)
    b_mt.add_argument("--max-tokens", type=int, default=256)
    b_mt.add_argument("--prefix-words", type=int, default=11500)
    b_mt.add_argument("--distribution", choices=("uniform", "zipf"), default="zipf")
    b_mt.add_argument("--zipf-s", type=float, default=1.30)
    b_mt.add_argument("--seed", type=int, default=20261220)
    b_mt.add_argument("--mode-tag", default="default")
    b_mt.add_argument("--prefill-ports", default="")
    b_mt.add_argument("--decode-ports", default="")
    b_mt.add_argument("--repo-dir", default="")
    b_mt.add_argument("--enable-thinking", action="store_true")
    b_mt.add_argument("--timeout-s", type=float, default=300.0)
    b_mt.add_argument("--reset-prefix-cache", action="store_true", help="Call POST /reset_prefix_cache on workers (requires VLLM_SERVER_DEV_MODE=1)")
    b_mt.add_argument("--preset", default="", choices=("", "uniform_16k_4d", "flash_crowd_24k_4d", "flash_crowd_24k_6d_8d"))
    b_mt.add_argument("--out", default="")
    b_mt.set_defaults(func=_cmd_bench_multitenant)

    b_act = bp.add_parser("active", help="Publish, inspect, or clear active bench context for Live Console")
    b_act.add_argument("--bench-id", default="", help="Registered bench_id from `mallm bench catalog`")
    b_act.add_argument("--custom-label", default="", help="Custom traffic label if not using a registered bench_id")
    b_act.add_argument("--dataset-spec", default="")
    b_act.add_argument("--expected-effect", default="")
    b_act.add_argument("--goal-profile", default="")
    b_act.add_argument("--command-summary", default="")
    b_act.add_argument("--status", default="running", choices=("running", "completed", "idle"))
    b_act.add_argument("--state-file", default="")
    b_act.add_argument("--dashboard-url", default="")
    b_act.add_argument("--clear", action="store_true")
    b_act.add_argument("--show", action="store_true")
    b_act.set_defaults(func=_cmd_bench_active)

    p_ver = top.add_parser("verify", help="Precision gate & long-soak RSS verifier SDK")
    vp = p_ver.add_subparsers(dest="action", required=True)
    v_mme = vp.add_parser("mme", help="Evaluate MME hard gate & +/-2 sigma lossless band")
    v_mme.add_argument("--profile", default="qwen4-35b-a3b")
    v_mme.add_argument("--host-profile", default="320vcpu_a3_910c")
    v_mme.add_argument("--score-json", default="")
    v_mme.add_argument("--score", type=float, default=0.0)
    v_mme.add_argument("--errors", type=int, default=0)
    v_mme.add_argument("--unparsed", type=int, default=0)
    v_mme.add_argument("--cand-preds", default="")
    v_mme.add_argument("--ref-preds", default="")
    v_mme.add_argument("--claim-lossless", action="store_true")
    v_mme.add_argument("--sequential", action="store_true", help="Compute anytime-valid finite-population betting CS")
    v_mme.add_argument("--alpha", type=float, default=0.01)
    v_mme.add_argument("--json", action="store_true")
    v_mme.set_defaults(func=_cmd_verify_mme)

    v_sk = vp.add_parser("soak", help="Analyze host RSS slope (KB/req, MB/h) & TTE vs SLA")
    v_sk.add_argument("--samples", required=True, help="JSON list of {elapsed_s, requests, rss_mb}")
    v_sk.add_argument("--headroom-gb", type=float, default=128.0)
    v_sk.add_argument("--sla-hours", type=float, default=168.0)
    v_sk.add_argument("--max-kb-per-req", type=float, default=10.0)
    v_sk.add_argument("--host-profile", default="320vcpu_a3_910c")
    v_sk.add_argument("--json", action="store_true")
    v_sk.set_defaults(func=_cmd_verify_soak)

    v_pf = vp.add_parser("soak-preflight", help="Read-only MindStudio/soak environment preflight")
    v_pf.add_argument("--base-url", default="")
    v_pf.add_argument("--json", action="store_true")
    v_pf.set_defaults(func=_cmd_verify_soak_preflight)
