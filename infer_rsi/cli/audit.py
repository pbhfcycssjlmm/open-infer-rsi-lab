# SPDX-License-Identifier: Apache-2.0
"""CLI domain ``infer-rsi audit`` — mechanical outer-loop self-audit scanner."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from infer_rsi.ops.self_audit import run_mechanical_audit


def _resolve_state_file(repo_root: Path, explicit: str | None, *, no_write_state: bool) -> Path | None:
    if no_write_state:
        return None
    if explicit:
        return Path(explicit).resolve()
    default_state = repo_root / ".local_private" / "audits" / "audit_state.json"
    if default_state.is_file() or default_state.parent.is_dir():
        return default_state
    return None


def _cmd_audit_run(args: argparse.Namespace) -> int:
    repo_root = Path(args.repo_root).resolve()
    sc = Path(args.scorecard).resolve() if args.scorecard else None
    dg = Path(args.digest).resolve() if args.digest else None
    sf = _resolve_state_file(
        repo_root,
        args.state_file,
        no_write_state=bool(getattr(args, "no_write_state", False)),
    )
    bm = Path(args.backport_manifest).resolve() if args.backport_manifest else None
    rep = run_mechanical_audit(
        repo_root,
        scorecard_path=sc,
        digest_path=dg,
        state_file=sf,
        backport_manifest_path=bm,
        stalled_rounds=args.stalled_rounds,
        hours_since_last_audit=args.hours_since_last_audit,
        cooldown_hours=args.cooldown_hours,
        record_outer_audit=args.record_outer_audit,
    )
    if args.out:
        Path(args.out).write_text(json.dumps(rep, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    if args.json:
        print(json.dumps(rep, ensure_ascii=False, indent=2))
    else:
        s = rep["summary"]
        print(
            f"[SELF_AUDIT] trigger={s['trigger_outer_audit']} action={s['recommended_action']} "
            f"cooldown={s['in_cooldown']} must_fix={s['must_fix']} should_fix={s['should_fix']} total={len(rep['findings'])}"
        )
        for f in rep["findings"]:
            print(f"  [{f['severity'].upper()}] {f['code']}: {f['title']} — {f['detail']}")
    return 1 if (args.strict and rep["summary"]["must_fix"] > 0) else 0


def register_audit_subparser(top: argparse._SubParsersAction) -> None:
    p = top.add_parser("audit", help="Run mechanical outer-loop self-audit checks.")
    sub = p.add_subparsers(dest="audit_cmd", required=True)
    r = sub.add_parser("run", help="Scan repo hygiene, scorecards, accuracy/continuity gates, and intel deltas.")
    r.add_argument("--repo-root", default=".")
    r.add_argument("--scorecard", default=None)
    r.add_argument("--digest", default=None)
    r.add_argument("--state-file", default=None)
    r.add_argument("--no-write-state", action="store_true", help="Do not read or write the default audit_state.json.")
    r.add_argument("--backport-manifest", default=None)
    r.add_argument("--stalled-rounds", type=int, default=0)
    r.add_argument("--hours-since-last-audit", type=float, default=None)
    r.add_argument("--cooldown-hours", type=float, default=4.0)
    r.add_argument("--record-outer-audit", action="store_true")
    r.add_argument("--out", default=None)
    r.add_argument("--json", action="store_true")
    r.add_argument("--strict", action="store_true")
    r.set_defaults(func=_cmd_audit_run)
