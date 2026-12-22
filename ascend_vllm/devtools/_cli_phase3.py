# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CLI handlers & parser registration for Phase-3 domains (trace, ops)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from ascend_vllm.devtools.advisor import (
    audit_agent_harness_history,
    audit_decode_roofline,
    evaluate_speculation_oracle,
)
from ascend_vllm.devtools.graph_lifecycle import (
    PersistentAddressPin,
    PoolSpan,
    StandbyWorker,
    TidalElasticBenchConfig,
    audit_persistent_pool_invariants,
    audit_worker_log_for_recapture_invariants,
    build_demo_tidal_report,
    create_live_dashboard_server,
    plan_elastic_transition,
    render_live_dashboard_html,
    run_elastic_daemon,
    run_elastic_role_rebind,
    run_elastic_sleep_cycle,
    save_tidal_report,
)
from ascend_vllm.devtools.graph_lifecycle.elastic_controller import _http_json
from ascend_vllm.devtools.ops import (
    O34_DOMAIN_PRESETS,
    audit_mallm_anti_rot,
    audit_upstream_pr_preflight,
    auto_select_o34_vocab,
    build_bundle_manifest,
    build_committer_routing_plan,
    build_warmup_config_template,
    calibrate_draft_vocab_map,
    capture_env_fingerprint,
    check_docs_pipeline,
    diff_fingerprints,
    format_agent_alert_card,
    list_warmup_profiles,
    load_private_directory,
    load_token_counts_json,
    pack_static_kernel_artifact,
    probe_nextgen_substrate,
    render_committer_routing_assets,
    render_committer_routing_html,
    render_committer_routing_markdown,
    run_warmup_gate,
    scan_sanitization,
    unpack_static_kernel_artifact,
    verify_release_bundle,
    verify_static_kernel_artifact,
)
from ascend_vllm.devtools.advisor.auto_calibrator import (
    ObservedTrafficSample,
    PriorWorkloadSpec,
    run_closed_loop_calibration,
)
from ascend_vllm.devtools.ops.docs_sync import resolve_repo_root, run_docs_sync_cli
from ascend_vllm.devtools.trace import (
    AuditThresholds,
    audit_npu_trace_file,
    audit_profiler_dir,
    format_markdown,
    summarize_trace_dir,
)


def _cmd_trace_audit(args: argparse.Namespace) -> int:
    rep = audit_npu_trace_file(
        args.trace, top_k=args.top_k, max_sync_pct=args.max_sync_pct, host_profile=args.host_profile,
    )
    if args.json:
        print(rep.to_json())
    else:
        print(f"[{rep.status}] {rep.summary} (total={rep.data['total_ms']} ms)")
        for op in rep.data.get("top_ops", [])[:5]:
            print(f"  - {op['name']:40s} [{op['category']:9s}] {op['total_ms']:8.2f} ms ({op['share_pct']:5.2f}%)")
    return int(rep.exit_code)


def _cmd_trace_summarize(args: argparse.Namespace) -> int:
    summary = summarize_trace_dir(Path(args.trace_dir), top_k=args.top_k)
    print(json.dumps(summary, indent=2, ensure_ascii=False) if args.json else format_markdown(summary))
    return 0


def _cmd_trace_audit_dir(args: argparse.Namespace) -> int:
    cfg = AuditThresholds(min_npu_busy_pct=args.min_npu_busy_pct, max_aicpu_us_per_step=args.max_aicpu_us_per_step)
    try:
        rep = audit_profiler_dir(Path(args.prof_dir), thresholds=cfg)
    except ValueError as exc:
        err = {
            "gate_pass": False,
            "error": str(exc),
            "remediation": "Pass a directory containing ASCEND_PROFILER_OUTPUT, or use `mallm trace audit --trace <file.json>` for standalone Chrome traces.",
        }
        print(json.dumps(err, indent=2, ensure_ascii=False))
        return 2
    print(json.dumps(rep, indent=2, ensure_ascii=False))
    return 0 if rep["gate_pass"] else 1


def _cmd_ops_sanitize(args: argparse.Namespace) -> int:
    rep = scan_sanitization(args.paths)
    if args.json:
        print(rep.to_json())
    else:
        print(f"[{rep.status}] {rep.summary}")
        for f in rep.findings:
            if f.severity.value == "error":
                print(f"  - [{f.code}] {f.evidence.get('file')}:{f.evidence.get('line')} {f.message}")
    return int(rep.exit_code)


def _cmd_ops_verify_bundle(args: argparse.Namespace) -> int:
    rep = verify_release_bundle(args.bundle_dir)
    print(rep.to_json() if args.json else f"[{rep.status}] {rep.summary}")
    return int(rep.exit_code)


def _cmd_ops_build_manifest(args: argparse.Namespace) -> int:
    res = build_bundle_manifest(Path(args.bundle_dir), release_tag=args.release_tag, git_sha=args.git_sha)
    print(json.dumps(res, indent=2, ensure_ascii=False))
    return 1 if res["missing_subdirs"] else 0


def _cmd_ops_fingerprint(args: argparse.Namespace) -> int:
    cur = capture_env_fingerprint(frozen_release=bool(args.seal))
    if args.lockfile:
        base = json.loads(Path(args.lockfile).read_text(encoding="utf-8"))
        rep = diff_fingerprints(base, cur)
        print(json.dumps(rep, indent=2, ensure_ascii=False) if args.json else format_agent_alert_card(rep))
        return 3 if rep["drifted"] else 0
    txt = json.dumps(cur, indent=2, ensure_ascii=False)
    if args.out:
        Path(args.out).write_text(txt + "\n", encoding="utf-8")
    print(txt)
    return 0


def _cmd_ops_docs_sync(args: argparse.Namespace) -> int:
    if args.generate:
        argv = ["--generate"] + (["--repo-root", args.repo_root] if args.repo_root else [])
        return run_docs_sync_cli(argv)
    root = Path(args.repo_root).resolve() if args.repo_root else resolve_repo_root()
    rep = check_docs_pipeline(root)
    print(json.dumps(rep, indent=2, ensure_ascii=False))
    return 0 if rep["ok"] else 2


def _cmd_ops_anti_rot(args: argparse.Namespace) -> int:
    root = Path(args.repo_root).resolve() if args.repo_root else resolve_repo_root()
    rep = audit_mallm_anti_rot(root)
    print(json.dumps(rep, indent=2, ensure_ascii=False))
    return 0 if rep["ok"] else 2


def _cmd_ops_pr_guard(args: argparse.Namespace) -> int:
    rep = audit_upstream_pr_preflight(
        Path(args.repo_dir).resolve(),
        base_ref=args.base_ref,
        pr_number=args.pr or None,
        check_online=bool(args.online),
        target_repo=args.target_repo,
        allow_retiring_subsystem=bool(args.allow_retiring_subsystem),
    )
    print(json.dumps(rep, indent=2, ensure_ascii=False))
    return 0 if rep["ok"] else 2


def _cmd_ops_graph_audit(args: argparse.Namespace) -> int:
    if args.log:
        txt = Path(args.log).read_text(encoding="utf-8", errors="replace")
        rep = audit_worker_log_for_recapture_invariants(
            txt,
            require_freeze_witness=not bool(args.allow_no_freeze_witness),
        )
    elif args.snapshot:
        snap = json.loads(Path(args.snapshot).read_text(encoding="utf-8"))
        after_pins = [PersistentAddressPin(**p) for p in snap.get("after_pins", [])]
        before_raw = snap.get("before_pins")
        before_pins = [PersistentAddressPin(**p) for p in before_raw] if before_raw is not None else None
        eph = [PoolSpan(**s) for s in snap.get("ephemeral_spans", [])]
        rep = audit_persistent_pool_invariants(
            after_pins,
            before_pins=before_pins,
            pin_sizes_bytes=snap.get("pin_sizes_bytes"),
            ephemeral_spans=eph,
            post_freeze_compiles=int(snap.get("post_freeze_compiles", 0)),
        ).to_dict()
    else:
        rep = {"ok": False, "verdict": "GLC_AUDIT_USAGE_ERROR", "errors": ["Pass --log or --snapshot."]}
    print(json.dumps(rep, indent=2, ensure_ascii=False))
    return 0 if rep.get("ok") else 2


def _cmd_ops_sleep_cycle(args: argparse.Namespace) -> int:
    rep = run_elastic_sleep_cycle(
        router_url=args.router_url,
        worker_host=args.worker_host,
        worker_port=args.worker_port,
        role=args.role,
        level=args.level,
        weight_nz_mode=args.weight_nz_mode,
        rl_enabled=bool(args.rl_enabled),
        min_remaining_peers=args.min_remaining_peers,
        drain_timeout_s=args.drain_timeout,
        sleep_dwell_s=args.dwell_s,
        remove_while_asleep=not bool(args.keep_slot_while_asleep),
        worker_log_path=args.worker_log or None,
        golden_model=args.golden_model,
        golden_prompt=args.golden_prompt,
        expected_golden_substring=args.expected_golden,
    )
    print(json.dumps(rep.to_dict(), indent=2, ensure_ascii=False))
    return 0 if rep.ok else 2


def _cmd_ops_elastic_plan(args: argparse.Namespace) -> int:
    if args.router_url:
        base = args.router_url.rstrip("/")
        sc, stats = _http_json("GET", f"{base}/stats", timeout_s=args.timeout)
        fc, forecast = _http_json(
            "GET",
            f"{base}/v1/capacity/drain-forecast?boot_time_ms={args.boot_time_ms}&avg_remaining_tokens={args.avg_remaining_tokens}",
            timeout_s=args.timeout,
        )
        if sc != 200 or fc != 200 or not isinstance(stats, dict) or not isinstance(forecast, dict):
            print(json.dumps({"ok": False, "error": f"router query failed: stats={sc}, forecast={fc}"}, indent=2))
            return 2
    else:
        stats = json.loads(Path(args.stats_json).read_text(encoding="utf-8"))
        forecast = json.loads(Path(args.forecast_json).read_text(encoding="utf-8"))
    standby = []
    for raw in args.standby or []:
        parts = raw.split(":")
        role_s = parts[0] if len(parts) == 3 else "decode"
        host_s, port_s = (parts[1], parts[2]) if len(parts) == 3 else (parts[0], parts[1])
        standby.append(StandbyWorker(role=role_s, host=host_s, port=int(port_s)))
    plan = plan_elastic_transition(
        stats=stats,
        forecast=forecast,
        standby_workers=standby,
        apc_hit_rate=args.apc_hit_rate,
        avg_l_out=args.avg_l_out,
        min_prefill_peers=args.min_prefill_peers,
        min_decode_peers=args.min_decode_peers,
        allow_role_shift=bool(args.allow_role_shift),
        weight_nz_mode=args.weight_nz_mode,
        rl_enabled=bool(args.rl_enabled),
        wake_time_ms=args.wake_time_ms,
    )
    print(json.dumps(plan.to_dict(), indent=2, ensure_ascii=False))
    return 0 if plan.preflight_ok else 2


def _cmd_ops_elastic_daemon(args: argparse.Namespace) -> int:
    standby = []
    for raw in args.standby or []:
        parts = raw.split(":")
        role_s = parts[0] if len(parts) == 3 else "decode"
        host_s, port_s = (parts[1], parts[2]) if len(parts) == 3 else (parts[0], parts[1])
        standby.append(StandbyWorker(role=role_s, host=host_s, port=int(port_s)))
    rep = run_elastic_daemon(
        router_url=args.router_url,
        max_ticks=args.max_ticks,
        tick_interval_s=args.tick_interval,
        cooldown_s=args.cooldown,
        scale_in_confirm_ticks=args.confirm_ticks,
        dry_run=not bool(args.live),
        initial_standby=standby,
        min_decode_peers=args.min_decode_peers,
        weight_nz_mode=args.weight_nz_mode,
        rl_enabled=bool(args.rl_enabled),
        wake_time_ms=args.wake_time_ms,
        drain_timeout_s=args.drain_timeout,
        health_timeout_s=args.health_timeout,
    )
    print(json.dumps(rep.to_dict(), indent=2, ensure_ascii=False))
    return 0 if rep.ok else 2


def _cmd_ops_rebind_role(args: argparse.Namespace) -> int:
    rep = run_elastic_role_rebind(
        router_url=args.router_url,
        worker_host=args.worker_host,
        worker_port=args.worker_port,
        from_role=args.from_role,
        to_role=args.to_role,
        min_remaining_peers=args.min_remaining_peers,
        drain_timeout_s=args.drain_timeout,
    )
    print(json.dumps(rep.to_dict(), indent=2, ensure_ascii=False))
    return 0 if rep.ok else 2


def _cmd_ops_nextgen_probe(args: argparse.Namespace) -> int:
    import os
    pkgs = [p.strip() for p in args.packages.split(",") if p.strip()] if args.packages else None
    rep = probe_nextgen_substrate(
        vllm_ascend_root=args.vllm_ascend_root or None,
        installed_packages=pkgs,
        active_env=dict(os.environ),
    )
    print(json.dumps(rep.to_dict(), indent=2, ensure_ascii=False))
    return 0


def _cmd_ops_roofline_audit(args: argparse.Namespace) -> int:
    ops = json.loads(Path(args.ops_json).read_text(encoding="utf-8"))
    rep = audit_decode_roofline(
        ops,
        total_kern_ms=args.total_kern_ms,
        launch_floor_us=args.launch_floor_us,
        min_headroom_pct=args.min_headroom_pct,
    )
    print(json.dumps(rep, indent=2, ensure_ascii=False))
    return 0


def _cmd_ops_spec_oracle(args: argparse.Namespace) -> int:
    rep = evaluate_speculation_oracle(
        step_ms=args.step_ms,
        accept_rate=args.accept_rate,
        draft_saving_ms=args.draft_saving_ms,
        draft_coverage=args.draft_coverage,
        num_spec_tokens=args.num_spec_tokens,
    )
    print(json.dumps(rep, indent=2, ensure_ascii=False))
    return 0 if rep.get("net_gain_pct", 0.0) >= 0.0 else 2


def _cmd_ops_prefix_audit(args: argparse.Namespace) -> int:
    from dataclasses import asdict, is_dataclass
    turns = json.loads(Path(args.turns_json).read_text(encoding="utf-8"))
    rep = audit_agent_harness_history(
        turns,
        block_size=args.block_size,
        prefill_tok_per_s=args.prefill_tok_s,
    )
    def _ser(obj: object) -> object:
        if hasattr(obj, "to_dict"):
            return obj.to_dict()
        if is_dataclass(obj) and not isinstance(obj, type):
            return asdict(obj)
        return getattr(obj, "value", str(obj))
    print(json.dumps(rep, indent=2, ensure_ascii=False, default=_ser))
    return 0 if rep.get("break_count", 0) == 0 else 2


def _cmd_ops_pr_route(args: argparse.Namespace) -> int:
    raw = json.loads(Path(args.input).read_text(encoding="utf-8"))
    if isinstance(raw, dict):
        prs = raw.get("prs", [])
        extra_sections = raw.get("extra_sections")
        footnote_html = raw.get("footnote_html", "")
        refreshed_at = raw.get("refreshed_at") or None
        bucket_labels = raw.get("bucket_labels") or {}
    else:
        prs = raw
        extra_sections, footnote_html, refreshed_at, bucket_labels = None, "", None, {}
    co_text = None
    if args.codeowners:
        co_text = Path(args.codeowners).read_text(encoding="utf-8")
    elif args.repo_dir:
        co_path = Path(args.repo_dir).resolve() / ".github" / "CODEOWNERS"
        if co_path.exists():
            co_text = co_path.read_text(encoding="utf-8")
    group_by = getattr(args, "group_by", "auto")
    if group_by == "auto":
        group_by = "domain" if any(p.get("domain_bucket") for p in prs) else "algo"
    plan = build_committer_routing_plan(prs, codeowners_text=co_text, group_by=group_by)
    for b in plan["buckets"]:
        key = str(b["bucket_id"])
        if key in bucket_labels:
            b["label"] = bucket_labels[key]
    if args.format == "json" or args.json:
        rendered = json.dumps(plan, indent=2, ensure_ascii=False)
    elif args.format == "html":
        priv_dir = load_private_directory(args.private_directory) if args.private_directory else None
        if getattr(args, "split_js", False):
            out_path = Path(args.out) if args.out else Path("committer_pr_contact_list.html")
            js_path = Path(args.js_out) if getattr(args, "js_out", "") else out_path.with_suffix(".js")
            rendered, app_js = render_committer_routing_assets(
                plan,
                repo_slug=args.target_repo,
                refreshed_at=refreshed_at,
                extra_sections=extra_sections,
                footnote_html=footnote_html,
                private_directory=priv_dir,
                js_filename=js_path.name,
            )
            js_path.write_text(app_js + ("\n" if not app_js.endswith("\n") else ""), encoding="utf-8")
        else:
            rendered = render_committer_routing_html(
                plan,
                repo_slug=args.target_repo,
                refreshed_at=refreshed_at,
                extra_sections=extra_sections,
                footnote_html=footnote_html,
                private_directory=priv_dir,
            )
    else:
        rendered = render_committer_routing_markdown(plan, repo_slug=args.target_repo)
    if args.out:
        Path(args.out).write_text(rendered + ("\n" if not rendered.endswith("\n") else ""), encoding="utf-8")
    print(rendered)
    return 0


def _cmd_ops_sk_artifact(args: argparse.Namespace) -> int:
    expected = {
        "cann_version": getattr(args, "expect_cann", None),
        "device_name": getattr(args, "expect_device", None),
        "mtp_depth": getattr(args, "expect_mtp", None),
        "dp_size": getattr(args, "expect_dp_size", None),
        "tp_size": getattr(args, "expect_tp_size", None),
        "vllm_plugins": getattr(args, "expect_vllm_plugins", None),
        "kv_cache_memory_bytes": getattr(args, "expect_kv_bytes", None),
        "kv_num_blocks": getattr(args, "expect_kv_blocks", None),
        "model_id": getattr(args, "expect_model", None),
    }
    if args.subaction == "pack":
        caps = [int(x) for x in args.capture_sizes.split(",") if x.strip()] if args.capture_sizes else []
        res = pack_static_kernel_artifact(
            args.source_sk_dir,
            args.out,
            model_id=args.model_id,
            mtp_depth=args.mtp_depth,
            dp_size=args.dp_size,
            tp_size=args.tp_size,
            vllm_plugins=args.vllm_plugins,
            kv_cache_memory_bytes=args.kv_cache_memory_bytes,
            kv_num_blocks=args.kv_num_blocks,
            capture_sizes=caps,
            vllm_cache_dir=args.vllm_cache_dir or None,
            triton_cache_dir=args.triton_cache_dir or None,
        )
    elif args.subaction == "verify":
        res = verify_static_kernel_artifact(args.artifact, expected=expected)
    else:
        res = unpack_static_kernel_artifact(
            args.artifact,
            args.target_dir,
            expected=expected,
            container_sk_root=args.container_sk_root or None,
            clean_target=bool(args.clean),
        )
    print(json.dumps(res, indent=2, ensure_ascii=False))
    return 0 if res.get("ok") else 2


def _cmd_ops_calibrate_o34(args: argparse.Namespace) -> int:
    if args.list_presets:
        print(json.dumps(O34_DOMAIN_PRESETS, indent=2, ensure_ascii=False))
        return 0
    if not args.input_counts or not args.out:
        raise SystemExit("mallm ops calibrate-o34 requires --input-counts and --out (or --list-presets)")
    counts = load_token_counts_json(args.input_counts)
    if args.auto:
        sel = auto_select_o34_vocab(
            counts,
            full_vocab_size=args.full_vocab_size,
            concurrency=args.concurrency,
        )
        res = sel.get("result")
        if not sel["selected"] or res is None:
            print(json.dumps({k: v for k, v in sel.items() if k != "result"}, indent=2, ensure_ascii=False))
            return 2
        out_p = Path(args.out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(res, separators=(",", ":")), encoding="utf-8")
        print(json.dumps({k: v for k, v in sel.items() if k != "result"}, indent=2, ensure_ascii=False))
        return 0
    preset = O34_DOMAIN_PRESETS.get(args.preset) if args.preset else None
    draft_size = args.draft_vocab_size or (preset["draft_vocab_size"] if preset else 32768)
    min_cov = args.min_coverage if args.min_coverage is not None else (preset["min_coverage"] if preset else 0.980)
    res = calibrate_draft_vocab_map(
        counts,
        draft_vocab_size=draft_size,
        full_vocab_size=args.full_vocab_size,
        min_coverage=min_cov,
    )
    summary = {k: v for k, v in res.items() if k != "vocab_map"}
    if not res["gate_ok"] and not args.allow_low_coverage:
        print(json.dumps(summary, indent=2, ensure_ascii=False))
        return 2
    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(res, separators=(",", ":")), encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


def _cmd_ops_warmup_gate(args: argparse.Namespace) -> int:
    if args.list_profiles:
        print(json.dumps(list_warmup_profiles(), indent=2, ensure_ascii=False))
        return 0
    if args.print_config_template:
        print(json.dumps(build_warmup_config_template(args.profile), indent=2, ensure_ascii=False))
        return 0
    if not args.base_url:
        raise SystemExit("mallm ops warmup-gate requires --base-url unless --list-profiles or --print-config-template is set")
    res = run_warmup_gate(
        args.base_url,
        model=args.model,
        profile=args.profile,
        config_path=args.config or None,
        system_prompt_files=args.system_prompt_file or None,
        num_probes=args.num_probes,
        concurrency=args.concurrency,
        max_tokens=args.max_tokens,
        health_timeout_s=args.health_timeout,
        request_timeout_s=args.request_timeout,
        enable_thinking=True if args.enable_thinking else None,
    )
    print(json.dumps(res, indent=2, ensure_ascii=False))
    return 0 if res.get("passed") else 2


def _cmd_ops_live_dashboard(args: argparse.Namespace) -> int:
    if args.export_html:
        timeline = None
        if args.trace_file:
            raw = json.loads(Path(args.trace_file).read_text(encoding="utf-8"))
            timeline = raw.get("timeline") if isinstance(raw, dict) else list(raw)
        html = render_live_dashboard_html(live=False, timeline=timeline)
        out_p = Path(args.export_html)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(html, encoding="utf-8")
        print(json.dumps({"ok": True, "exported_html": str(out_p), "bytes": len(html)}, ensure_ascii=False))
        return 0
    srv = create_live_dashboard_server(
        host=args.host,
        port=args.port,
        router_url="" if args.demo else args.router_url,
        trace_file=args.trace_file,
        total_dies=args.total_dies,
        tpot_slo_ms=args.tpot_slo_ms,
        poll_ms=args.poll_ms,
    )
    print(f"LIVE_DEMO_DASHBOARD_READY url=http://{args.host}:{args.port} mode={'live' if (args.router_url and not args.demo) else 'demo'}")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()
    return 0


def _cmd_ops_tidal_bench(args: argparse.Namespace) -> int:
    from ascend_vllm.devtools.bench.active_workload import active_workload_scope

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
            command_summary=f"mallm ops tidal-bench --router-url {args.router_url}",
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


def _cmd_ops_auto_calibrate(args: argparse.Namespace) -> int:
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


def _cmd_ops_goal_profile(args: argparse.Namespace) -> int:
    from ascend_vllm.devtools.advisor import list_unified_goal_profiles, resolve_unified_goal_profile

    payload = (
        {"goals": list_unified_goal_profiles()}
        if args.goal == "list"
        else resolve_unified_goal_profile(args.goal)
    )
    print(json.dumps(payload, indent=2, ensure_ascii=False))
    return 0


def register_phase3_subparsers(top: argparse._SubParsersAction) -> None:
    """Attach trace and ops commands to the unified CLI parser."""
    p_tr = top.add_parser("trace", help="NPU msprof / Chrome / SQLite trace auditor SDK")
    tp = p_tr.add_subparsers(dest="action", required=True)
    t_aud = tp.add_parser("audit", help="Summarize op hotspots & detect host-sync stalls")
    t_aud.add_argument("--trace", required=True)
    t_aud.add_argument("--top-k", type=int, default=10)
    t_aud.add_argument("--max-sync-pct", type=float, default=5.0)
    t_aud.add_argument("--host-profile", default="320vcpu_a3_910c")
    t_aud.add_argument("--json", action="store_true")
    t_aud.set_defaults(func=_cmd_trace_audit)

    t_sum = tp.add_parser("summarize", help="Rank Top-N NPU kernels across a profiler trace dir")
    t_sum.add_argument("trace_dir")
    t_sum.add_argument("--top-k", type=int, default=20)
    t_sum.add_argument("--json", action="store_true")
    t_sum.set_defaults(func=_cmd_trace_summarize)

    t_dir = tp.add_parser("audit-dir", help="Run Gate-2 SQLite/CSV NPU trace silent-degradation audit")
    t_dir.add_argument("--prof-dir", required=True)
    t_dir.add_argument("--min-npu-busy-pct", type=float, default=90.0)
    t_dir.add_argument("--max-aicpu-us-per-step", type=float, default=0.0)
    t_dir.add_argument("--json", action="store_true")
    t_dir.set_defaults(func=_cmd_trace_audit_dir)

    p_ops = top.add_parser("ops", help="Governance, fingerprint, docs-sync, sanitization & bundle SDK")
    op = p_ops.add_subparsers(dest="action", required=True)
    o_san = op.add_parser("sanitize", help="Scan files/dirs for IP/path/secret redline leaks")
    o_san.add_argument("paths", nargs="+")
    o_san.add_argument("--json", action="store_true")
    o_san.set_defaults(func=_cmd_ops_sanitize)

    o_bun = op.add_parser("verify-bundle", help="Verify certified release bundle SHA256SUMS.txt")
    o_bun.add_argument("bundle_dir")
    o_bun.add_argument("--json", action="store_true")
    o_bun.set_defaults(func=_cmd_ops_verify_bundle)

    o_man = op.add_parser("build-manifest", help="Generate SHA256SUMS.txt & README_RELEASE.md")
    o_man.add_argument("--bundle-dir", required=True)
    o_man.add_argument("--release-tag", default="v1.0.0-qwen4-a3")
    o_man.add_argument("--git-sha", default="HEAD")
    o_man.add_argument("--json", action="store_true")
    o_man.set_defaults(func=_cmd_ops_build_manifest)

    o_fp = op.add_parser("fingerprint", help="Capture or verify SHA-256 stack fingerprint (MALLM-E008)")
    o_fp.add_argument("mode", nargs="?", choices=("capture", "check"), default=None)
    o_fp.add_argument("--lockfile", default="")
    o_fp.add_argument("--out", default="")
    o_fp.add_argument("--seal", action="store_true")
    o_fp.add_argument("--json", action="store_true")
    o_fp.set_defaults(func=_cmd_ops_fingerprint)

    o_ds = op.add_parser("docs-sync", help="Run SSOT error-catalog & dual-track docs anti-drift gate")
    o_ds.add_argument("--repo-root", default="")
    o_ds.add_argument("--generate", action="store_true")
    o_ds.add_argument("--json", action="store_true")
    o_ds.set_defaults(func=_cmd_ops_docs_sync)

    o_ar = op.add_parser("anti-rot", help="Run mallm patch-lifecycle, layer-inversion, and anti-tautology UT gate")
    o_ar.add_argument("--repo-root", default="")
    o_ar.add_argument("--json", action="store_true")
    o_ar.set_defaults(func=_cmd_ops_anti_rot)

    o_pg = op.add_parser("pr-guard", help="Run 8-gate upstream PR preflight guard (incl. architecture half-life) before push/open")
    o_pg.add_argument("--repo-dir", required=True, help="Path to local upstream fork checkout")
    o_pg.add_argument("--base-ref", default="upstream/main")
    o_pg.add_argument("--pr", type=int, default=0, help="Optional PR number to validate fragment naming")
    o_pg.add_argument("--online", action="store_true", help="Also query GitHub open PRs for prior-art overlap")
    o_pg.add_argument("--target-repo", default="vllm-project/vllm-ascend")
    o_pg.add_argument("--allow-retiring-subsystem", action="store_true", help="Downgrade Gate-8 retiring-subsystem check (FIA/npugraph_ex/MRV1) to warning")
    o_pg.add_argument("--json", action="store_true")
    o_pg.set_defaults(func=_cmd_ops_pr_guard)

    o_ga = op.add_parser("graph-audit", help="Audit Track G-LC persistent-pool & recapture invariants from log or snapshot")
    o_ga.add_argument("--log", default="", help="Path to worker stdout/stderr log to verify freeze & zero-recompile")
    o_ga.add_argument("--snapshot", default="", help="Path to JSON pin/workspace snapshot to verify 2 MiB alignment & stability")
    o_ga.add_argument("--allow-no-freeze-witness", action="store_true", help="Do not fail if log lacks #27248 freeze marker")
    o_ga.add_argument("--json", action="store_true")
    o_ga.set_defaults(func=_cmd_ops_graph_audit)

    o_sc = op.add_parser("sleep-cycle", help="Run fail-closed Track G-LC online drain->sleep->wake->re-admit cycle")
    o_sc.add_argument("--router-url", required=True, help="Rust proxy_rs base URL (e.g. http://127.0.0.1:19910)")
    o_sc.add_argument("--worker-host", default="127.0.0.1")
    o_sc.add_argument("--worker-port", type=int, required=True)
    o_sc.add_argument("--role", choices=("decode", "prefill"), default="decode")
    o_sc.add_argument("--level", type=int, default=1)
    o_sc.add_argument("--weight-nz-mode", type=int, default=1)
    o_sc.add_argument("--rl-enabled", action="store_true")
    o_sc.add_argument("--min-remaining-peers", type=int, default=1)
    o_sc.add_argument("--drain-timeout", type=float, default=30.0)
    o_sc.add_argument("--dwell-s", type=float, default=0.0)
    o_sc.add_argument("--keep-slot-while-asleep", action="store_true")
    o_sc.add_argument("--worker-log", default="", help="Optional worker log path for post-wake zero-recompile audit")
    o_sc.add_argument("--golden-model", default="", help="Optional model ID for pre-readmit deterministic probe")
    o_sc.add_argument("--golden-prompt", default="", help="Optional deterministic prompt verified before re-admission")
    o_sc.add_argument("--expected-golden", default="", help="Optional substring expected in golden probe output")
    o_sc.set_defaults(func=_cmd_ops_sleep_cycle)

    o_ep = op.add_parser("elastic-plan", help="Evaluate Track G-LC Phase 4A elastic sleep/wake & P<->D role-shift plan")
    o_ep.add_argument("--router-url", default="", help="Live proxy_rs base URL (or pass --stats-json + --forecast-json)")
    o_ep.add_argument("--stats-json", default="", help="Offline proxy_rs /stats JSON file")
    o_ep.add_argument("--forecast-json", default="", help="Offline proxy_rs /v1/capacity/drain-forecast JSON file")
    o_ep.add_argument("--standby", action="append", default=[], help="Sleeping standby worker [role:]host:port (repeatable)")
    o_ep.add_argument("--apc-hit-rate", type=float, default=None, help="Measured prefix-cache hit rate in [0,1]")
    o_ep.add_argument("--avg-l-out", type=float, default=256.0)
    o_ep.add_argument("--min-prefill-peers", type=int, default=1)
    o_ep.add_argument("--min-decode-peers", type=int, default=1)
    o_ep.add_argument("--allow-role-shift", action="store_true")
    o_ep.add_argument("--weight-nz-mode", type=int, default=1)
    o_ep.add_argument("--rl-enabled", action="store_true")
    o_ep.add_argument("--wake-time-ms", type=float, default=3000.0)
    o_ep.add_argument("--boot-time-ms", type=float, default=300000.0)
    o_ep.add_argument("--avg-remaining-tokens", type=float, default=256.0)
    o_ep.add_argument("--timeout", type=float, default=10.0)
    o_ep.set_defaults(func=_cmd_ops_elastic_plan)

    o_ed = op.add_parser("elastic-daemon", help="Run Track G-LC Phase 4B closed-loop elastic sleep/wake daemon")
    o_ed.add_argument("--router-url", required=True, help="Live proxy_rs base URL")
    o_ed.add_argument("--max-ticks", type=int, default=10)
    o_ed.add_argument("--tick-interval", type=float, default=5.0)
    o_ed.add_argument("--cooldown", type=float, default=15.0)
    o_ed.add_argument("--confirm-ticks", type=int, default=2)
    o_ed.add_argument("--live", action="store_true", help="Execute live drain/sleep/wake (default is safe dry-run)")
    o_ed.add_argument("--standby", action="append", default=[], help="Initial sleeping standby [role:]host:port")
    o_ed.add_argument("--min-decode-peers", type=int, default=1)
    o_ed.add_argument("--weight-nz-mode", type=int, default=1)
    o_ed.add_argument("--rl-enabled", action="store_true")
    o_ed.add_argument("--wake-time-ms", type=float, default=3000.0)
    o_ed.add_argument("--drain-timeout", type=float, default=30.0)
    o_ed.add_argument("--health-timeout", type=float, default=15.0)
    o_ed.set_defaults(func=_cmd_ops_elastic_daemon)

    o_rb = op.add_parser("rebind-role", help="Atomically rebind a drained worker role via proxy_rs V2.11")
    o_rb.add_argument("--router-url", required=True, help="Live proxy_rs base URL")
    o_rb.add_argument("--worker-host", required=True)
    o_rb.add_argument("--worker-port", type=int, required=True)
    o_rb.add_argument("--from-role", choices=("prefill", "decode"), required=True)
    o_rb.add_argument("--to-role", choices=("prefill", "decode"), required=True)
    o_rb.add_argument("--min-remaining-peers", type=int, default=1)
    o_rb.add_argument("--drain-timeout", type=float, default=30.0)
    o_rb.set_defaults(func=_cmd_ops_rebind_role)

    o_ng = op.add_parser("nextgen-probe", help="Audit next-gen Ascend substrate readiness (FA3/FA_v1/Triton/Inductor/CaMem)")
    o_ng.add_argument("--vllm-ascend-root", default="", help="Optional vllm-ascend source checkout path")
    o_ng.add_argument("--packages", default="", help="Optional comma-separated installed package list for offline audit")
    o_ng.set_defaults(func=_cmd_ops_nextgen_probe)

    o_rf = op.add_parser("roofline-audit", help="Rank NPU decode profile hotspots by SuperKernel boundary and headroom")
    o_rf.add_argument("--ops-json", required=True, help="JSON list of {name, ms, n[, avg_us]} profile ops")
    o_rf.add_argument("--total-kern-ms", type=float, required=True)
    o_rf.add_argument("--launch-floor-us", type=float, default=3.5)
    o_rf.add_argument("--min-headroom-pct", type=float, default=1.0)
    o_rf.set_defaults(func=_cmd_ops_roofline_audit)

    o_so = op.add_parser("spec-oracle", help="Compute exact speculation throughput gain and break-even coverage gate")
    o_so.add_argument("--step-ms", type=float, required=True)
    o_so.add_argument("--accept-rate", type=float, required=True)
    o_so.add_argument("--draft-saving-ms", type=float, required=True)
    o_so.add_argument("--draft-coverage", type=float, default=1.0)
    o_so.add_argument("--num-spec-tokens", type=int, default=1)
    o_so.set_defaults(func=_cmd_ops_spec_oracle)

    o_pa = op.add_parser("prefix-audit", help="Detect non-append-only Agent history breaks collapsing hybrid-SSM prefix cache (MALLM-E015)")
    o_pa.add_argument("--turns-json", required=True, help="JSON list of multi-turn OpenAI messages lists")
    o_pa.add_argument("--block-size", type=int, default=640)
    o_pa.add_argument("--prefill-tok-s", type=float, default=12000.0)
    o_pa.set_defaults(func=_cmd_ops_prefix_audit)

    o_o34 = op.add_parser("calibrate-o34", help="Build Cube-aligned O34 truncated draft vocab map with fail-closed coverage gate")
    o_o34.add_argument("--input-counts", default="", help="JSON dict {token_id: count} or token ID lists")
    o_o34.add_argument("--out", default="", help="Output o34_vocab_map.json path")
    o_o34.add_argument("--preset", choices=tuple(O34_DOMAIN_PRESETS), default="", help="Domain preset size & coverage gate")
    o_o34.add_argument("--draft-vocab-size", type=int, default=0, help="Override 256-aligned draft vocab size")
    o_o34.add_argument("--full-vocab-size", type=int, default=248320)
    o_o34.add_argument("--min-coverage", type=float, default=None)
    o_o34.add_argument("--allow-low-coverage", action="store_true")
    o_o34.add_argument("--list-presets", action="store_true")
    o_o34.add_argument("--auto", action="store_true", help="Auto-compute dynamic gate and pick smallest 256-aligned vocab")
    o_o34.add_argument("--concurrency", type=int, default=64, help="Target concurrency for --auto adaptive gate")
    o_o34.set_defaults(func=_cmd_ops_calibrate_o34)

    o_pr = op.add_parser("pr-route", help="Solve exact ACM-ICPC Set Cover + Dinic/MCMF committer PR routing")
    o_pr.add_argument("--group-by", choices=("auto", "algo", "domain"), default="auto", help="Display bucketing mode")
    o_pr.add_argument("--input", required=True, help="JSON list of PR specs (num, title, basic, src_owners/files)")
    o_pr.add_argument("--codeowners", default="", help="Optional path to CODEOWNERS file")
    o_pr.add_argument("--repo-dir", default="", help="Optional fork dir to auto-load .github/CODEOWNERS")
    o_pr.add_argument("--target-repo", default="vllm-project/vllm-ascend")
    o_pr.add_argument("--format", choices=("markdown", "html", "json"), default="markdown")
    o_pr.add_argument(
        "--private-directory",
        default="",
        help="Optional LOCAL-ONLY CSV/JSON mapping (姓名/工号/github账号/github邮箱/部门); never commit or transmit",
    )
    o_pr.add_argument("--out", default="", help="Optional output file path")
    o_pr.add_argument(
        "--split-js",
        action="store_true",
        help="For --format html, emit standalone HTML shell + sibling <stem>.js file (3-layer separation)",
    )
    o_pr.add_argument("--js-out", default="", help="Optional explicit JS output path when --split-js is set")
    o_pr.add_argument("--json", action="store_true")
    o_pr.set_defaults(func=_cmd_ops_pr_route)

    o_sk = op.add_parser("kernel-artifact", help="Pack, verify, or unpack portable pre-baked static-kernel artifacts")
    skp = o_sk.add_subparsers(dest="subaction", required=True)
    sk_pk = skp.add_parser("pack", help="Prune leaked dumps and pack portable 3-tier static-kernel artifact")
    sk_pk.add_argument("--source-sk-dir", required=True)
    sk_pk.add_argument("--out", required=True)
    sk_pk.add_argument("--model-id", default="qwen4-35b-a3b")
    sk_pk.add_argument("--mtp-depth", type=int, default=1)
    sk_pk.add_argument("--dp-size", type=int, default=1)
    sk_pk.add_argument("--tp-size", type=int, default=1)
    sk_pk.add_argument("--vllm-plugins", default=None, help="VLLM_PLUGINS allowlist (defaults to current env)")
    sk_pk.add_argument("--kv-cache-memory-bytes", type=int, default=None)
    sk_pk.add_argument("--kv-num-blocks", type=int, default=None)
    sk_pk.add_argument("--capture-sizes", default="1,2,4,8,12,16,24,32,48,64")
    sk_pk.add_argument("--vllm-cache-dir", default="")
    sk_pk.add_argument("--triton-cache-dir", default="")
    sk_pk.set_defaults(func=_cmd_ops_sk_artifact)

    for sub_name, help_msg in (("verify", "Verify artifact SHA256 & manifest invariants"), ("unpack", "Verify, unpack & rewrite CANN index paths")):
        sub = skp.add_parser(sub_name, help=help_msg)
        sub.add_argument("--artifact", required=True)
        if sub_name == "unpack":
            sub.add_argument("--target-dir", required=True)
            sub.add_argument("--container-sk-root", default="")
            sub.add_argument("--clean", action="store_true")
        sub.add_argument("--expect-cann", default=None)
        sub.add_argument("--expect-device", default=None)
        sub.add_argument("--expect-mtp", type=int, default=None)
        sub.add_argument("--expect-dp-size", type=int, default=None)
        sub.add_argument("--expect-tp-size", type=int, default=None)
        sub.add_argument("--expect-vllm-plugins", default=None)
        sub.add_argument("--expect-kv-bytes", type=int, default=None)
        sub.add_argument("--expect-kv-blocks", type=int, default=None)
        sub.add_argument("--expect-model", default=None)
        sub.set_defaults(func=_cmd_ops_sk_artifact)

    o_wg = op.add_parser("warmup-gate", help="Run delivery-grade pre-traffic warm-up gate (default / preset / custom)")
    o_wg.add_argument("--base-url", default="", help="Target proxy or vLLM OpenAI base URL")
    o_wg.add_argument("--model", default="qwen4-35b-a3b")
    o_wg.add_argument(
        "--profile",
        default="default",
        choices=(
            "default",
            "agent_rag",
            "mixed_chat",
            "cold_long_qa",
            "long_context_1m",
            "deep_thinking",
            "online_chat",
            "coding_agent",
            "enterprise_rag",
            "reasoning",
        ),
        help="Warmup preset matching customer scenarios (default|agent_rag|mixed_chat|cold_long_qa|long_context_1m|deep_thinking)",
    )
    o_wg.add_argument("--config", default="", help="Optional custom warmup JSON config path")
    o_wg.add_argument("--system-prompt-file", action="append", default=[], help="Fixed customer system prompt file to pre-heat into P/D APC (repeatable)")
    o_wg.add_argument("--list-profiles", action="store_true", help="List all built-in delivery warm-up profiles and exit")
    o_wg.add_argument("--print-config-template", action="store_true", help="Print a customer-editable JSON config template for --profile and exit")
    o_wg.add_argument("--num-probes", type=int, default=None)
    o_wg.add_argument("--concurrency", type=int, default=None)
    o_wg.add_argument("--max-tokens", type=int, default=None)
    o_wg.add_argument("--health-timeout", type=float, default=120.0)
    o_wg.add_argument("--request-timeout", type=float, default=60.0)
    o_wg.add_argument("--enable-thinking", action="store_true")
    o_wg.set_defaults(func=_cmd_ops_warmup_gate)

    o_ld = op.add_parser("live-dashboard", help="Serve or export live Inference x Hardware customer demo console")
    o_ld.add_argument("--host", default="127.0.0.1")
    o_ld.add_argument("--port", type=int, default=18610)
    o_ld.add_argument("--router-url", default="", help="Live proxy_rs URL (e.g. http://127.0.0.1:18510)")
    o_ld.add_argument("--trace-file", default="", help="Recorded tidal_elastic_bench JSON trace for replay")
    o_ld.add_argument("--demo", action="store_true", help="Run built-in 4-phase 16-die tidal elasticity demo")
    o_ld.add_argument("--export-html", default="", help="Export standalone offline interactive HTML demo and exit")
    o_ld.add_argument("--total-dies", type=int, default=16)
    o_ld.add_argument("--tpot-slo-ms", type=float, default=30.0)
    o_ld.add_argument("--poll-ms", type=int, default=1200)
    o_ld.set_defaults(func=_cmd_ops_live_dashboard)

    o_tb = op.add_parser("tidal-bench", help="Run 4-phase tidal elasticity benchmark & emit live dashboard trace")
    o_tb.add_argument("--router-url", default="")
    o_tb.add_argument("--dry-run", action="store_true")
    o_tb.add_argument("--total-dies", type=int, default=16)
    o_tb.add_argument("--tpot-slo-ms", type=float, default=30.0)
    o_tb.add_argument("--out", default="", help="Write JSON trace report path")
    o_tb.add_argument("--export-html", default="", help="Also export interactive replay HTML console")
    o_tb.set_defaults(func=_cmd_ops_tidal_bench)

    o_ac = op.add_parser("auto-calibrate", help="Closed-loop Prior -> Live Traffic Drift -> Auto-Calibration optimizer")
    o_ac.add_argument("--router-url", default="")
    o_ac.add_argument("--dry-run", action="store_true")
    o_ac.add_argument("--total-dies", type=int, default=16)
    o_ac.add_argument("--target-qps", type=float, default=18.0)
    o_ac.add_argument("--ctx-tokens", type=int, default=8192)
    o_ac.add_argument("--tpot-slo-ms", type=float, default=30.0)
    o_ac.add_argument("--prefix-hit-pct", type=float, default=55.0)
    o_ac.add_argument("--no-domain-vocab", action="store_true")
    o_ac.add_argument("--obs-qps", type=float, default=24.8)
    o_ac.add_argument("--obs-ctx-tokens", type=int, default=24576)
    o_ac.add_argument("--obs-prefix-hit-pct", type=float, default=93.2)
    o_ac.add_argument("--obs-kv-pct", type=float, default=94.5)
    o_ac.add_argument("--obs-tpot-ms", type=float, default=28.8)
    o_ac.add_argument("--obs-p-queue", type=int, default=1)
    o_ac.add_argument("--obs-d-queue", type=int, default=14)
    o_ac.add_argument("--obs-p-dies", type=int, default=8)
    o_ac.add_argument("--obs-d-dies", type=int, default=8)
    o_ac.add_argument("--out", default="")
    o_ac.set_defaults(func=_cmd_ops_auto_calibrate)

    o_gp = op.add_parser("goal-profile", help="Resolve one-stop integrated SDK bundle by business goal")
    o_gp.add_argument(
        "--goal",
        default="list",
        choices=["list", "cloud_sla_agent", "long_context_kv", "tidal_elastic", "max_throughput"],
    )
    o_gp.set_defaults(func=_cmd_ops_goal_profile)
