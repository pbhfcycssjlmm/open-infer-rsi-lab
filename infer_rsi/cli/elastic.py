# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CLI domain ``infer-rsi elastic`` (graph lifecycle, sleep/wake, P<->D rebind & dashboard)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from infer_rsi.graph_lifecycle import (
    PersistentAddressPin,
    PoolSpan,
    StandbyWorker,
    audit_persistent_pool_invariants,
    audit_worker_log_for_recapture_invariants,
    create_live_dashboard_server,
    plan_elastic_transition,
    render_live_dashboard_html,
    run_elastic_daemon,
    run_elastic_role_rebind,
    run_elastic_sleep_cycle,
)
from infer_rsi.graph_lifecycle.elastic_controller import _http_json
from infer_rsi.graph_lifecycle.for_docs_exporter import export_for_docs_exporter_js
from infer_rsi.graph_lifecycle.for_docs_parser import export_for_docs_js


def _parse_standby_workers(entries: list[str] | None) -> list[StandbyWorker]:
    standby: list[StandbyWorker] = []
    for raw in entries or []:
        parts = raw.split(":")
        role_s = parts[0] if len(parts) == 3 else "decode"
        host_s, port_s = (parts[1], parts[2]) if len(parts) == 3 else (parts[0], parts[1])
        standby.append(StandbyWorker(role=role_s, host=host_s, port=int(port_s)))
    return standby


def _cmd_graph_audit(args: argparse.Namespace) -> int:
    if args.log:
        txt = Path(args.log).read_text(encoding="utf-8", errors="replace")
        rep = audit_worker_log_for_recapture_invariants(
            txt, require_freeze_witness=not bool(args.allow_no_freeze_witness),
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


def _cmd_sleep_cycle(args: argparse.Namespace) -> int:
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


def _cmd_elastic_plan(args: argparse.Namespace) -> int:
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
    plan = plan_elastic_transition(
        stats=stats,
        forecast=forecast,
        standby_workers=_parse_standby_workers(args.standby),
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


def _cmd_elastic_daemon(args: argparse.Namespace) -> int:
    rep = run_elastic_daemon(
        router_url=args.router_url,
        max_ticks=args.max_ticks,
        tick_interval_s=args.tick_interval,
        cooldown_s=args.cooldown,
        scale_in_confirm_ticks=args.confirm_ticks,
        dry_run=not bool(args.live),
        initial_standby=_parse_standby_workers(args.standby),
        min_decode_peers=args.min_decode_peers,
        weight_nz_mode=args.weight_nz_mode,
        rl_enabled=bool(args.rl_enabled),
        wake_time_ms=args.wake_time_ms,
        drain_timeout_s=args.drain_timeout,
        health_timeout_s=args.health_timeout,
    )
    print(json.dumps(rep.to_dict(), indent=2, ensure_ascii=False))
    return 0 if rep.ok else 2


def _cmd_rebind_role(args: argparse.Namespace) -> int:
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


def _cmd_dashboard(args: argparse.Namespace) -> int:
    if args.export_html:
        timeline = None
        if args.trace_file:
            raw = json.loads(Path(args.trace_file).read_text(encoding="utf-8"))
            timeline = raw.get("timeline") if isinstance(raw, dict) else list(raw)
        html = render_live_dashboard_html(live=False, timeline=timeline)
        out_p = Path(args.export_html)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(html, encoding="utf-8")
        repo_root = Path(__file__).resolve().parents[2]
        js_p = export_for_docs_js(repo_root, out_p.parent / "for_docs_data.js")
        exp_p = export_for_docs_exporter_js(out_p.parent / "for_docs_exporter.js")
        print(json.dumps({"ok": True, "exported_html": str(out_p), "exported_for_docs_js": str(js_p), "exported_zip_js": str(exp_p), "bytes": len(html)}, ensure_ascii=False))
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


def register_elastic_subparser(top: argparse._SubParsersAction) -> None:
    p_el = top.add_parser("elastic", help="Elastic lifecycle: sleep/wake, P<->D role rebind, pool audit & dashboard")
    ep = p_el.add_subparsers(dest="action", required=True)

    e_ga = ep.add_parser("graph-audit", help="Audit persistent-pool & recapture invariants from worker log or snapshot")
    e_ga.add_argument("--log", default="", help="Worker stdout/stderr log path to verify freeze & zero-recompile")
    e_ga.add_argument("--snapshot", default="", help="JSON pin/workspace snapshot path for 2 MiB alignment audit")
    e_ga.add_argument("--allow-no-freeze-witness", action="store_true")
    e_ga.add_argument("--json", action="store_true")
    e_ga.set_defaults(func=_cmd_graph_audit)

    e_sc = ep.add_parser("sleep-cycle", help="Run fail-closed online drain -> sleep -> wake -> re-admit cycle")
    e_sc.add_argument("--router-url", required=True, help="Rust PD router base URL (e.g. http://127.0.0.1:19910)")
    e_sc.add_argument("--worker-host", default="127.0.0.1")
    e_sc.add_argument("--worker-port", type=int, required=True)
    e_sc.add_argument("--role", choices=("decode", "prefill"), default="decode")
    e_sc.add_argument("--level", type=int, default=1)
    e_sc.add_argument("--weight-nz-mode", type=int, default=1)
    e_sc.add_argument("--rl-enabled", action="store_true")
    e_sc.add_argument("--min-remaining-peers", type=int, default=1)
    e_sc.add_argument("--drain-timeout", type=float, default=30.0)
    e_sc.add_argument("--dwell-s", type=float, default=0.0)
    e_sc.add_argument("--keep-slot-while-asleep", action="store_true")
    e_sc.add_argument("--worker-log", default="")
    e_sc.add_argument("--golden-model", default="")
    e_sc.add_argument("--golden-prompt", default="")
    e_sc.add_argument("--expected-golden", default="")
    e_sc.set_defaults(func=_cmd_sleep_cycle)

    e_pl = ep.add_parser("plan", help="Evaluate elastic sleep/wake & P<->D role-shift transition plan")
    e_pl.add_argument("--router-url", default="", help="Live PD router URL (or pass --stats-json + --forecast-json)")
    e_pl.add_argument("--stats-json", default="")
    e_pl.add_argument("--forecast-json", default="")
    e_pl.add_argument("--standby", action="append", default=[], help="Sleeping standby worker [role:]host:port")
    e_pl.add_argument("--apc-hit-rate", type=float, default=None)
    e_pl.add_argument("--avg-l-out", type=float, default=256.0)
    e_pl.add_argument("--min-prefill-peers", type=int, default=1)
    e_pl.add_argument("--min-decode-peers", type=int, default=1)
    e_pl.add_argument("--allow-role-shift", action="store_true")
    e_pl.add_argument("--weight-nz-mode", type=int, default=1)
    e_pl.add_argument("--rl-enabled", action="store_true")
    e_pl.add_argument("--wake-time-ms", type=float, default=3000.0)
    e_pl.add_argument("--boot-time-ms", type=float, default=300000.0)
    e_pl.add_argument("--avg-remaining-tokens", type=float, default=256.0)
    e_pl.add_argument("--timeout", type=float, default=10.0)
    e_pl.set_defaults(func=_cmd_elastic_plan)

    e_dm = ep.add_parser("daemon", help="Run closed-loop elastic sleep/wake controller daemon")
    e_dm.add_argument("--router-url", required=True)
    e_dm.add_argument("--max-ticks", type=int, default=10)
    e_dm.add_argument("--tick-interval", type=float, default=5.0)
    e_dm.add_argument("--cooldown", type=float, default=15.0)
    e_dm.add_argument("--confirm-ticks", type=int, default=2)
    e_dm.add_argument("--live", action="store_true", help="Execute live drain/sleep/wake (default is dry-run)")
    e_dm.add_argument("--standby", action="append", default=[])
    e_dm.add_argument("--min-decode-peers", type=int, default=1)
    e_dm.add_argument("--weight-nz-mode", type=int, default=1)
    e_dm.add_argument("--rl-enabled", action="store_true")
    e_dm.add_argument("--wake-time-ms", type=float, default=3000.0)
    e_dm.add_argument("--drain-timeout", type=float, default=30.0)
    e_dm.add_argument("--health-timeout", type=float, default=15.0)
    e_dm.set_defaults(func=_cmd_elastic_daemon)

    e_rb = ep.add_parser("rebind-role", help="Atomically rebind a drained worker role via PD router")
    e_rb.add_argument("--router-url", required=True)
    e_rb.add_argument("--worker-host", required=True)
    e_rb.add_argument("--worker-port", type=int, required=True)
    e_rb.add_argument("--from-role", choices=("prefill", "decode"), required=True)
    e_rb.add_argument("--to-role", choices=("prefill", "decode"), required=True)
    e_rb.add_argument("--min-remaining-peers", type=int, default=1)
    e_rb.add_argument("--drain-timeout", type=float, default=30.0)
    e_rb.set_defaults(func=_cmd_rebind_role)

    e_db = ep.add_parser("dashboard", help="Serve or export live Inference x Hardware customer operations console")
    e_db.add_argument("--host", default="127.0.0.1")
    e_db.add_argument("--port", type=int, default=18610)
    e_db.add_argument("--router-url", default="", help="Live PD router URL (e.g. http://127.0.0.1:18510)")
    e_db.add_argument("--trace-file", default="", help="Recorded tidal bench JSON trace for replay")
    e_db.add_argument("--demo", action="store_true", help="Run built-in 4-phase tidal elasticity demo")
    e_db.add_argument("--export-html", default="", help="Export standalone offline interactive HTML console and exit")
    e_db.add_argument("--total-dies", type=int, default=16)
    e_db.add_argument("--tpot-slo-ms", type=float, default=30.0)
    e_db.add_argument("--poll-ms", type=int, default=1200)
    e_db.set_defaults(func=_cmd_dashboard)
