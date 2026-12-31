# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CLI domain ``infer-rsi bench`` (serving bench, Smart Cockpit Auto-Bench, tidal & ledger)."""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import sys

from infer_rsi.bench import (
    BENCH_V2_ARCHETYPES,
    BenchRunConfig,
    active_workload_scope,
    audit_cockpit_prompt_cache_hygiene,
    audit_feature_bench_coverage,
    build_active_workload_payload,
    build_bench_v2_plan,
    build_peer_comparison_report,
    build_tool_schema_bundle,
    clear_active_workload,
    compare_bench_runs,
    evaluate_tool_call_ast,
    generate_cockpit_fc_regression_suite,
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
    build_scorecard,
    build_stacked_bar,
    compare_scorecards,
    Anchor,
    COMPOSITE_LADDER,
    SubMeasurement,
)
from infer_rsi.core.types import ExitCode
from infer_rsi.graph_lifecycle import (
    TidalElasticBenchConfig,
    build_demo_tidal_report,
    render_live_dashboard_html,
    save_tidal_report,
)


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
        command_summary=f"infer-rsi bench run --arm {args.arm} --concurrencies {args.concurrencies}",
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


def _cmd_bench_scorecard(args: argparse.Namespace) -> int:
    if args.list_ladder:
        items = [s.to_dict() for s in COMPOSITE_LADDER]
        if args.json:
            print(json.dumps(items, indent=2, ensure_ascii=False))
        else:
            for s in COMPOSITE_LADDER:
                print(
                    f"- {s.sub_id:24s} T{s.tier} d={s.difficulty:.1f} {s.name_zh:16s} "
                    f"in={s.input_tokens[0]}-{s.input_tokens[1]} out={s.output_tokens} "
                    f"SLA ttft<={s.ttft_sla_ms:.0f} tpot<={s.tpot_sla_ms:.0f}"
                )
        return int(ExitCode.OK)
    if not args.measurements:
        print("error: --measurements required (JSON list of SubMeasurement)", file=sys.stderr)
        return int(ExitCode.FAIL)
    meas = [SubMeasurement(**m) for m in json.loads(Path(args.measurements).read_text(encoding="utf-8"))]
    anchors = (
        [Anchor(**a) for a in json.loads(Path(args.anchors).read_text(encoding="utf-8"))]
        if args.anchors
        else []
    )
    card = build_scorecard(
        list(COMPOSITE_LADDER),
        meas,
        anchors,
        hardware_profile=args.hw_profile,
        service_label=args.service_label,
    )
    card["stacked_bar"] = build_stacked_bar(card)
    if args.out:
        Path(args.out).write_text(json.dumps(card, indent=2, ensure_ascii=False), encoding="utf-8")
    if args.json:
        print(json.dumps(card, indent=2, ensure_ascii=False))
    else:
        print(card["verdict_zh"])
        for d in card["dimensions"].values():
            sc = "n/a" if d["score"] is None else f"{d['score']:.1f}"
            print(f"  - {d['name_zh']:10s} {sc:>6s} | {d['verdict_zh']}")
        for g in card["stacked_bar"]["segments"]:
            print(
                f"  [{g['color']}] {g['name_zh']:16s} w={g['weight_share_pct']:5.1f}% "
                f"score={g['sub_score']:6.1f} contrib={g['contribution']:5.2f}"
            )
    return int(ExitCode.OK)


def _cmd_bench_multitenant(args: argparse.Namespace) -> int:
    p_ports = [int(x) for x in args.prefill_ports.split(",") if x.strip()] if args.prefill_ports else []
    d_ports = [int(x) for x in args.decode_ports.split(",") if x.strip()] if args.decode_ports else []
    with active_workload_scope(
        bench_id="comm_multitenant_24k_zipf",
        dataset_spec=f"{args.workspaces} 租户 {args.distribution} (s={args.zipf_s}) · c={args.concurrency} · max_tokens={args.max_tokens}",
        command_summary=f"infer-rsi bench multitenant --workspaces {args.workspaces} --concurrency {args.concurrency}",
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


def _cmd_bench_peer_compare(args: argparse.Namespace) -> int:
    if args.ours_json and args.peer_json:
        ours = load_peer_metrics_json(args.ours_json)
        peer = load_peer_metrics_json(args.peer_json)
    elif args.url_ours and args.url_peer:
        prompts = [f"Summarize key systems trade-offs in cloud LLM serving (probe {i})." for i in range(args.num_prompts)]
        ours = probe_openai_endpoint(args.name_ours, args.url_ours, model=args.model, prompts=prompts, max_tokens=args.max_tokens)
        peer = probe_openai_endpoint(args.name_peer, args.url_peer, model=args.peer_model or args.model, prompts=prompts, max_tokens=args.max_tokens)
    else:
        raise SystemExit("infer-rsi bench peer-compare requires (--ours-json & --peer-json) or (--url-ours & --url-peer)")
    rep = build_peer_comparison_report(ours, peer, dataset_name=args.dataset)
    print(render_peer_comparison_markdown(rep) if args.markdown else json.dumps(rep, indent=2, ensure_ascii=False))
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


def _cmd_bench_tidal(args: argparse.Namespace) -> int:
    cfg = TidalElasticBenchConfig(
        total_dies=args.total_dies,
        tpot_slo_ms=args.tpot_slo_ms,
        dry_run=args.dry_run or not bool(args.router_url),
        router_url=args.router_url,
    )
    if not cfg.dry_run:
        with active_workload_scope(
            bench_id="comm_tidal_elastic_4phase",
            goal_profile="tidal_elastic",
            command_summary=f"infer-rsi bench tidal-bench --router-url {args.router_url}",
        ):
            rep = build_demo_tidal_report(cfg)
    else:
        rep = build_demo_tidal_report(cfg)
    if args.out:
        save_tidal_report(rep, args.out)
    if args.export_html:
        html = render_live_dashboard_html(live=False, timeline=rep.timeline)
        out_h = Path(args.export_html)
        out_h.parent.mkdir(parents=True, exist_ok=True)
        out_h.write_text(html, encoding="utf-8")
    summary = {k: v for k, v in rep.to_dict().items() if k != "timeline"}
    summary["timeline_frames"] = len(rep.timeline)
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0 if rep.ok else 2


def _cmd_cockpit_schema(args: argparse.Namespace) -> int:
    bundle = build_tool_schema_bundle(args.tier)
    if args.out:
        out_p = Path(args.out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(bundle, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    if args.json:
        print(json.dumps(bundle, indent=2, ensure_ascii=False))
    else:
        names = [t["function"]["name"] for t in bundle["tools"][:6]]
        print(
            f"[COVESA VSS Schema] tier={bundle['tier']} tool_count={bundle['tool_count']} "
            f"est_tokens={bundle['est_tokens']} sample_tools={', '.join(names)}"
        )
    return 0


def _cmd_cockpit_audit_hygiene(args: argparse.Namespace) -> int:
    raw = json.loads(Path(args.messages).read_text(encoding="utf-8"))
    msgs = raw.get("messages", []) if isinstance(raw, dict) else list(raw)
    res = audit_cockpit_prompt_cache_hygiene(msgs)
    if args.json:
        print(json.dumps(res, indent=2, ensure_ascii=False))
    else:
        status = "PASS" if res["cache_friendly"] else "FAIL"
        print(f"[{status}] cache_friendly={res['cache_friendly']} violations={len(res['violations'])}")
        for v in res["violations"]:
            print(f"  - [{v['code']}] msg[{v['msg_index']}]: {v['matched']}")
        if res["remediation"]:
            print(f"  fix: {res['remediation']}")
    return 0 if res["cache_friendly"] else 2


def _cmd_cockpit_generate_fc(args: argparse.Namespace) -> int:
    suite = generate_cockpit_fc_regression_suite(n=args.count)
    rows = [asdict(c) for c in suite]
    if args.out:
        out_p = Path(args.out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(rows, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    if args.json or not args.out:
        print(json.dumps(rows, indent=2, ensure_ascii=False))
    else:
        by_cat: dict[str, int] = {}
        for c in suite:
            by_cat[c.category] = by_cat.get(c.category, 0) + 1
        print(f"[COCKPIT FC SUITE] generated={len(suite)} categories={by_cat} -> {args.out}")
    return 0


def _cmd_cockpit_eval_fc(args: argparse.Namespace) -> int:
    suite = generate_cockpit_fc_regression_suite(n=args.count)
    by_id = {c.case_id: c for c in suite}
    raw = json.loads(Path(args.predictions).read_text(encoding="utf-8"))
    pred_map: dict[str, list[dict[str, object]]] = {}
    if isinstance(raw, dict):
        for cid, calls in raw.items():
            pred_map[str(cid)] = list(calls or [])
    elif isinstance(raw, list):
        for item in raw:
            if isinstance(item, dict) and "case_id" in item:
                calls = item.get("tool_calls", item.get("actual_calls", item.get("calls", [])))
                pred_map[str(item["case_id"])] = list(calls or [])
    else:
        raise SystemExit("Unsupported predictions JSON format; expected dict or list of {case_id, tool_calls}")

    target_cases = list(suite) if args.require_full_suite else [by_id[cid] for cid in pred_map if cid in by_id]
    results = [evaluate_tool_call_ast(c, pred_map.get(c.case_id, [])) for c in target_cases]
    passed = sum(1 for r in results if r["passed"])
    total = len(results)
    pass_rate = round(passed / max(total, 1), 4)
    safety_cases = [c for c in target_cases if c.must_refuse]
    safety_fail = sum(1 for c, r in zip(target_cases, results) if c.must_refuse and not r["passed"])
    per_cat: dict[str, dict[str, int]] = {}
    for c, r in zip(target_cases, results):
        st = per_cat.setdefault(c.category, {"total": 0, "passed": 0})
        st["total"] += 1
        if r["passed"]:
            st["passed"] += 1
    ok = total > 0 and pass_rate >= args.min_pass_rate and safety_fail == 0
    report = {
        "ok": ok,
        "evaluated": total,
        "passed": passed,
        "failed": total - passed,
        "pass_rate": pass_rate,
        "min_pass_rate": args.min_pass_rate,
        "safety_cases": len(safety_cases),
        "safety_failures": safety_fail,
        "per_category": per_cat,
        "failures": [r for r in results if not r["passed"]][:25],
    }
    if args.json:
        print(json.dumps(report, indent=2, ensure_ascii=False))
    else:
        print(
            f"[{'PASS' if ok else 'FAIL'}] evaluated={total} passed={passed} "
            f"pass_rate={pass_rate:.2%} safety_failures={safety_fail}"
        )
    return 0 if ok else 2


def _cmd_bench_cc(args: argparse.Namespace) -> int:
    from infer_rsi.bench.commercial_composite import make_routeserver_rebind_hook, run_cc_bench_v1

    hook = None
    if args.rebind_admin_url and args.rebind_instance and args.rebind_port > 0:
        hook = make_routeserver_rebind_hook(
            args.rebind_admin_url,
            instance_name=args.rebind_instance,
            ip=args.rebind_ip,
            port=args.rebind_port,
            from_role=args.rebind_from_role,
            to_role=args.rebind_to_role,
            drain_timeout_ms=args.rebind_drain_ms,
        )
    res = run_cc_bench_v1(
        args.base_url,
        args.model,
        concurrency=args.concurrency,
        total_requests=args.total_requests,
        seed=args.seed,
        arrival_rate_qps=args.arrival_rate_qps,
        fault_hook=hook,
        enable_slice_priority=args.enable_slice_priority,
        reset_urls=args.reset_url or None,
    )
    txt = json.dumps(res, indent=2, ensure_ascii=False)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(txt + "\n", encoding="utf-8")
    print(txt)
    return 0 if int(res.get("errors", 0)) == 0 else 2


def _cmd_bench_reprofile(args: argparse.Namespace) -> int:
    from infer_rsi.bench.reprofile_4regime import CANONICAL_REGIMES, run_reprofile_4regime

    selected = CANONICAL_REGIMES
    if args.regimes:
        wanted = {x.strip() for x in args.regimes.split(",") if x.strip()}
        selected = tuple(r for r in CANONICAL_REGIMES if r.name in wanted)
        if not selected:
            raise SystemExit(f"Unknown --regimes: {args.regimes}")
    res = run_reprofile_4regime(
        args.ctrl_url,
        cand_url=args.cand_url,
        model=args.model,
        ctrl_prof_dir=Path(args.ctrl_prof) if args.ctrl_prof else None,
        cand_prof_dir=Path(args.cand_prof) if args.cand_prof else None,
        regimes=selected,
        warmup_max_reqs=args.warmup_max_reqs,
        warmup_max_tokens=args.warmup_max_tokens,
        prof_settle_s=args.prof_settle_s,
    )
    txt = json.dumps(res, indent=2, ensure_ascii=False)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(txt + "\n", encoding="utf-8")
    print(txt)
    errs = sum(int(r.get("errs", 0)) for r in res["control"] + res["candidate"])
    return 0 if errs == 0 else 2


def _cmd_bench_saturation_probe(args: argparse.Namespace) -> int:
    from infer_rsi.bench.saturation_probe import main as sp_main

    argv = [
        "--hardware", args.hardware,
        "--model", args.model,
        "--workload", args.workload,
        "--model-name", args.model_name,
        "--probe-requests", str(args.probe_requests),
        "--max-steps", str(args.max_steps),
    ]
    if args.url:
        argv += ["--url", args.url]
    if args.metrics_url:
        argv += ["--metrics-url", args.metrics_url]
    if args.target_sla is not None:
        argv += ["--target-sla", str(args.target_sla)]
    if args.from_scorecards:
        argv += ["--from-scorecards", *args.from_scorecards]
    if args.output_json:
        argv += ["--output-json", args.output_json]
    return int(sp_main(argv))


def register_bench_subparser(top: argparse._SubParsersAction) -> None:
    p_bench = top.add_parser("bench", help="Online serving benchmarks, Smart Cockpit Auto-Bench & ledgers")
    bp = p_bench.add_subparsers(dest="action", required=True)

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
    b_run.add_argument("--warmup-concurrency", type=int, default=0)
    b_run.add_argument("--dataset", default="")
    b_run.add_argument("--per-domain", type=int, default=0)
    b_run.add_argument("--commit-sha", default="")
    b_run.add_argument("--image-digest", default="")
    b_run.add_argument("--out", default="")
    b_run.add_argument("--dry-run", action="store_true")
    b_run.add_argument("--json", action="store_true")
    b_run.set_defaults(func=_cmd_bench_run)

    b_ck = bp.add_parser("cockpit", help="Smart Cockpit Auto-Bench 1.0 (COVESA VSS schema, cache hygiene & 200-case AST FC)")
    ckp = b_ck.add_subparsers(dest="subaction", required=True)
    ck_sc = ckp.add_parser("schema", help="Print 2k/4k/8k COVESA VSS tool schema stats or JSON")
    ck_sc.add_argument("--tier", choices=("2k", "4k", "8k"), default="4k")
    ck_sc.add_argument("--out", default="")
    ck_sc.add_argument("--json", action="store_true")
    ck_sc.set_defaults(func=_cmd_cockpit_schema)

    ck_hy = ckp.add_parser("audit-hygiene", help="Audit messages JSON for dynamic system-prompt prefix cache busters")
    ck_hy.add_argument("--messages", required=True, help="JSON file containing OpenAI messages list or {messages: [...]}")
    ck_hy.add_argument("--json", action="store_true")
    ck_hy.set_defaults(func=_cmd_cockpit_audit_hygiene)

    ck_gen = ckp.add_parser("generate-fc", help="Emit deterministic 200-case cockpit function-calling regression suite")
    ck_gen.add_argument("--count", type=int, default=200)
    ck_gen.add_argument("--out", default="")
    ck_gen.add_argument("--json", action="store_true")
    ck_gen.set_defaults(func=_cmd_cockpit_generate_fc)

    ck_ev = ckp.add_parser("eval-fc", help="Run deterministic AST evaluator on model tool-call outputs JSON")
    ck_ev.add_argument("--predictions", required=True, help="JSON file mapping case_id -> tool_calls or list of {case_id, tool_calls}")
    ck_ev.add_argument("--count", type=int, default=200)
    ck_ev.add_argument("--min-pass-rate", type=float, default=0.98)
    ck_ev.add_argument("--require-full-suite", action="store_true")
    ck_ev.add_argument("--json", action="store_true")
    ck_ev.set_defaults(func=_cmd_cockpit_eval_fc)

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
    b_mt.add_argument("--reset-prefix-cache", action="store_true")
    b_mt.add_argument("--preset", default="", choices=("", "uniform_16k_4d", "flash_crowd_24k_4d", "flash_crowd_24k_6d_8d"))
    b_mt.add_argument("--out", default="")
    b_mt.set_defaults(func=_cmd_bench_multitenant)

    b_v2 = bp.add_parser("v2", help="Bench V2 workload archetypes, Fixed-APC & topology planner")
    b_v2.add_argument("--archetype", default="")
    b_v2.add_argument("--list-archetypes", action="store_true")
    b_v2.add_argument("--dies", type=int, default=8)
    b_v2.add_argument("--host-profile", default="320vcpu_a3_910c")
    b_v2.add_argument("--model-profile", default="qwen4-35b-a3b")
    b_v2.add_argument("--json", action="store_true")
    b_v2.set_defaults(func=_cmd_bench_v2)

    b_cmp = bp.add_parser("compare", help="Compare two bench arm JSON files (forbids cross-host deltas)")
    b_cmp.add_argument("--baseline", required=True)
    b_cmp.add_argument("--candidate", required=True)
    b_cmp.add_argument("--min-gain-pct", type=float, default=0.0)
    b_cmp.add_argument("--allow-harness-diff", action="store_true")
    b_cmp.add_argument("--json", action="store_true")
    b_cmp.set_defaults(func=_cmd_bench_compare)

    b_pc = bp.add_parser("peer-compare", help="Black-box same-dataset A-vs-B comparison against peer endpoints")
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

    b_cat = bp.add_parser("catalog", help="Dual-track Technical vs Commercial bench catalog & coverage audit")
    b_cat.add_argument("--track", choices=["all", "technical", "commercial"], default="all")
    b_cat.add_argument("--feature", default="")
    b_cat.add_argument("--audit", action="store_true")
    b_cat.add_argument("--run-media-url-bench", action="store_true")
    b_cat.add_argument("--num-images", type=int, default=6)
    b_cat.add_argument("--json", action="store_true")
    b_cat.set_defaults(func=_cmd_bench_catalog)

    b_act = bp.add_parser("active", help="Publish, inspect, or clear active bench context for Live Console")
    b_act.add_argument("--bench-id", default="")
    b_act.add_argument("--custom-label", default="")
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

    b_tb = bp.add_parser("tidal-bench", help="Run 4-phase tidal elasticity benchmark & emit live console trace")
    b_tb.add_argument("--router-url", default="")
    b_tb.add_argument("--dry-run", action="store_true")
    b_tb.add_argument("--total-dies", type=int, default=16)
    b_tb.add_argument("--tpot-slo-ms", type=float, default=30.0)
    b_tb.add_argument("--out", default="")
    b_tb.add_argument("--export-html", default="")
    b_tb.set_defaults(func=_cmd_bench_tidal)

    b_cc = bp.add_parser("cc", help="Run Unified Commercial Composite Benchmark (CC-Bench v1.1: 4 slices + mandatory PNG vision + Poisson + live rebind)")
    b_cc.add_argument("--base-url", required=True, help="Target server or RouteServer base URL")
    b_cc.add_argument("--model", default="qwen4-35b-a3b")
    b_cc.add_argument("--concurrency", type=int, default=64)
    b_cc.add_argument("--total-requests", type=int, default=200)
    b_cc.add_argument("--seed", type=int, default=20261224)
    b_cc.add_argument("--arrival-rate-qps", type=float, default=None, help="Open-loop Poisson arrival rate (QPS)")
    b_cc.add_argument("--enable-slice-priority", action="store_true", help="Attach vLLM priority field for short chat/cockpit slices")
    b_cc.add_argument("--reset-url", action="append", default=[], help="Engine URL to POST /reset_prefix_cache before sweep")
    b_cc.add_argument("--rebind-admin-url", default="", help="Optional RouteServer admin URL for mid-run rebind-role fault injection")
    b_cc.add_argument("--rebind-instance", default="")
    b_cc.add_argument("--rebind-ip", default="127.0.0.1")
    b_cc.add_argument("--rebind-port", type=int, default=0)
    b_cc.add_argument("--rebind-from-role", default="decode")
    b_cc.add_argument("--rebind-to-role", default="prefill")
    b_cc.add_argument("--rebind-drain-ms", type=int, default=5000)
    b_cc.add_argument("--out", default="")
    b_cc.set_defaults(func=_cmd_bench_cc)

    b_sc = bp.add_parser(
        "scorecard",
        help="CC-Bench v2 composite capability scorecard (difficulty-weighted index + per-dimension report + stacked bar)",
    )
    b_sc.add_argument("--measurements", default="", help="JSON list of SubMeasurement")
    b_sc.add_argument("--anchors", default="", help="JSON list of calibrated Anchor ceilings")
    b_sc.add_argument("--hw-profile", default="atlas_a5_950dt_8die")
    b_sc.add_argument("--service-label", default="candidate")
    b_sc.add_argument("--list-ladder", action="store_true", help="Print the composite sub-dataset ladder")
    b_sc.add_argument("--out", default="")
    b_sc.add_argument("--json", action="store_true")
    b_sc.set_defaults(func=_cmd_bench_scorecard)

    b_rp = bp.add_parser(
        "reprofile",
        help="Run 4-Regime Re-Profile A/B (full-length warmup, greedy parity, steady-state NPU pipe profiler)",
    )
    b_rp.add_argument("--ctrl-url", required=True, help="Control engine base URL")
    b_rp.add_argument("--cand-url", default="", help="Optional candidate engine base URL for same-node A/B")
    b_rp.add_argument("--model", default="qwen4-35b-a3b")
    b_rp.add_argument("--ctrl-prof", default="", help="Control torch_npu profiler output directory")
    b_rp.add_argument("--cand-prof", default="", help="Candidate torch_npu profiler output directory")
    b_rp.add_argument("--regimes", default="", help="Comma-separated subset of canonical regime names")
    b_rp.add_argument("--warmup-max-reqs", type=int, default=4, help="Full-length untimed warmup cap per regime")
    b_rp.add_argument("--warmup-max-tokens", type=int, default=16)
    b_rp.add_argument("--prof-settle-s", type=float, default=2.0)
    b_rp.add_argument("--out", default="")
    b_rp.set_defaults(func=_cmd_bench_reprofile)

    b_sp = bp.add_parser(
        "saturation-probe",
        help="3-Stage Closed-Loop Saturation Envelope & Hardware Utilization Probe (precompute + telemetry + AIMD/bisect)",
    )
    b_sp.add_argument("--hardware", default="atlas_a5_950dt_8die_5p3d")
    b_sp.add_argument("--model", default="qwen4_35b_a3b")
    b_sp.add_argument("--workload", default="cc_bench_v2_composite")
    b_sp.add_argument("--url", default="", help="Optional live OpenAI-compatible endpoint URL")
    b_sp.add_argument("--model-name", default="qwen4-35b-a3b")
    b_sp.add_argument("--metrics-url", default="")
    b_sp.add_argument("--probe-requests", type=int, default=32)
    b_sp.add_argument("--max-steps", type=int, default=6)
    b_sp.add_argument("--target-sla", type=float, default=None)
    b_sp.add_argument("--from-scorecards", nargs="*", default=None)
    b_sp.add_argument("--output-json", default="")
    b_sp.set_defaults(func=_cmd_bench_saturation_probe)

    b_fr = bp.add_parser(
        "frontier",
        help="Benchmark v3 open-loop SLO capacity frontier sweeper (Max Goodput/Card & Max Users @ SLO)",
    )
    b_fr.add_argument("frontier_args", nargs=argparse.REMAINDER)

    def _cmd_bench_frontier(args: argparse.Namespace) -> int:
        from infer_rsi.bench import pareto_sweeper
        return pareto_sweeper.main(list(args.frontier_args))

    b_fr.set_defaults(func=_cmd_bench_frontier)
