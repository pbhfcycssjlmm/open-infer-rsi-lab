# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Maintainer & contributor CLI (``python3 -m devtools <command>``)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

from devtools.console_audit import audit_console_anti_rot
from devtools.docs_sync import check_docs_pipeline, run_docs_sync_cli
from devtools.pr_routing import (
    build_committer_routing_plan,
    render_committer_routing_markdown,
)
from devtools.pr_routing_html import (
    load_private_directory,
    render_committer_routing_assets,
    render_committer_routing_html,
)
from devtools.quality_guard import audit_repo_anti_rot, audit_upstream_pr_preflight
from devtools.upstream_pr_registry import (
    FLAGSHIP_UPSTREAM_ENTRIES,
    summarize_upstream_portfolio,
)
from infer_rsi.core.paths import resolve_repo_root


def _cmd_docs_sync(args: argparse.Namespace) -> int:
    if args.generate:
        argv = ["--generate"] + (["--repo-root", args.repo_root] if args.repo_root else [])
        return run_docs_sync_cli(argv)
    root = Path(args.repo_root).resolve() if args.repo_root else resolve_repo_root()
    rep = check_docs_pipeline(root)
    print(json.dumps(rep, indent=2, ensure_ascii=False))
    return 0 if rep["ok"] else 2


def _cmd_quality_guard(args: argparse.Namespace) -> int:
    root = Path(args.repo_root).resolve() if args.repo_root else resolve_repo_root()
    rep = audit_repo_anti_rot(root)
    print(json.dumps(rep, indent=2, ensure_ascii=False))
    return 0 if rep["ok"] else 2


def _cmd_console_audit(args: argparse.Namespace) -> int:
    root = Path(args.repo_root).resolve() if args.repo_root else resolve_repo_root()
    issues = audit_console_anti_rot(root)
    payload = {"ok": len(issues) == 0, "issues": issues}
    print(json.dumps(payload, indent=2, ensure_ascii=False))
    return 0 if payload["ok"] else 2


def _cmd_pr_guard(args: argparse.Namespace) -> int:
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


def _cmd_pr_registry(_args: argparse.Namespace) -> int:
    summary = summarize_upstream_portfolio(FLAGSHIP_UPSTREAM_ENTRIES)
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


def _cmd_pr_route(args: argparse.Namespace) -> int:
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


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python3 -m devtools",
        description="Internal maintainer & contributor governance CLI.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_ds = sub.add_parser("docs-sync", help="Run SSOT error-catalog & dual-track docs anti-drift gate")
    p_ds.add_argument("--repo-root", default="")
    p_ds.add_argument("--generate", action="store_true")
    p_ds.add_argument("--json", action="store_true")
    p_ds.set_defaults(func=_cmd_docs_sync)

    for alias in ("quality-guard", "anti-rot"):
        p_qg = sub.add_parser(alias, help="Run patch-lifecycle, layer-inversion, console & anti-tautology UT gate")
        p_qg.add_argument("--repo-root", default="")
        p_qg.add_argument("--json", action="store_true")
        p_qg.set_defaults(func=_cmd_quality_guard)

    p_ca = sub.add_parser("console-audit", help="Run mechanical self-audit checks on Live Console & exported HTML")
    p_ca.add_argument("--repo-root", default="")
    p_ca.add_argument("--json", action="store_true")
    p_ca.set_defaults(func=_cmd_console_audit)

    p_pg = sub.add_parser("pr-guard", help="Run 8-gate upstream PR preflight guard before push/open")
    p_pg.add_argument("--repo-dir", required=True, help="Path to local upstream fork checkout")
    p_pg.add_argument("--base-ref", default="upstream/main")
    p_pg.add_argument("--pr", type=int, default=0, help="Optional PR number to validate fragment naming")
    p_pg.add_argument("--online", action="store_true", help="Also query GitHub open PRs for prior-art overlap")
    p_pg.add_argument("--target-repo", default="vllm-project/vllm-ascend")
    p_pg.add_argument("--allow-retiring-subsystem", action="store_true")
    p_pg.add_argument("--json", action="store_true")
    p_pg.set_defaults(func=_cmd_pr_guard)

    p_pr = sub.add_parser("pr-route", help="Solve exact Set Cover + Dinic/MCMF committer PR routing")
    p_pr.add_argument("--group-by", choices=("auto", "algo", "domain"), default="auto")
    p_pr.add_argument("--input", required=True, help="JSON list of PR specs")
    p_pr.add_argument("--codeowners", default="", help="Optional path to CODEOWNERS file")
    p_pr.add_argument("--repo-dir", default="", help="Optional fork dir to auto-load .github/CODEOWNERS")
    p_pr.add_argument("--target-repo", default="vllm-project/vllm-ascend")
    p_pr.add_argument("--format", choices=("markdown", "html", "json"), default="markdown")
    p_pr.add_argument("--private-directory", default="", help="Optional local-only CSV/JSON mapping")
    p_pr.add_argument("--out", default="", help="Optional output file path")
    p_pr.add_argument("--split-js", action="store_true")
    p_pr.add_argument("--js-out", default="")
    p_pr.add_argument("--json", action="store_true")
    p_pr.set_defaults(func=_cmd_pr_route)

    p_reg = sub.add_parser("pr-registry", help="Summarize flagship upstream PR/RFC 4-tier lifecycle states")
    p_reg.add_argument("--json", action="store_true")
    p_reg.set_defaults(func=_cmd_pr_registry)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
