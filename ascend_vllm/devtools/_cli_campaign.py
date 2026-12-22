# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CLI subparsers for ``mallm campaign`` (ledger, Pareto frontier, Markdown export)."""

from __future__ import annotations

import argparse
import json

from ascend_vllm.devtools.campaign import (
    CampaignArm,
    compute_pareto_frontier,
    load_campaign_arms,
    record_campaign_arm,
    render_campaign_markdown,
)
from ascend_vllm.devtools.core.types import ExitCode


def _cmd_campaign_record(args: argparse.Namespace) -> int:
    arm = CampaignArm(
        arm_id=args.arm_id,
        model_profile=args.profile,
        host_profile=args.host_profile,
        image_ref=args.image_ref,
        git_sha=args.git_sha,
        topology=args.topology,
        workload=args.workload,
        tok_s_per_die=args.tok_s_per_die,
        ttft_p95_ms=args.ttft_p95_ms,
        tpot_ms=args.tpot_ms,
        tok_per_mw=args.tok_per_mw,
        mme_score=args.mme_score,
        errors=args.errors,
        status=args.status,
        notes=args.notes,
    )
    env = record_campaign_arm(args.ledger, arm, allow_floating=args.allow_floating)
    print(env.to_json() if args.json else env.format_text())
    return int(env.exit_code)


def _cmd_campaign_frontier(args: argparse.Namespace) -> int:
    arms = load_campaign_arms(args.ledger, host_profile=args.host_profile, workload=args.workload or None)
    env = compute_pareto_frontier(
        arms,
        host_profile=args.host_profile,
        workload=args.workload or None,
        min_mme=args.min_mme,
    )
    print(env.to_json() if args.json else env.format_text())
    return int(env.exit_code)


def _cmd_campaign_export_md(args: argparse.Namespace) -> int:
    arms = load_campaign_arms(args.ledger, host_profile=args.host_profile or None, workload=args.workload or None)
    if args.json:
        print(json.dumps([a.to_dict() for a in arms], indent=2, ensure_ascii=False))
    else:
        print(render_campaign_markdown(arms, title=args.title))
    return int(ExitCode.OK)


def register_campaign_subparsers(top: argparse._SubParsersAction) -> None:
    p_camp = top.add_parser("campaign", help="Experiment campaign ledger & same-host Pareto frontier")
    cp = p_camp.add_subparsers(dest="action", required=True)

    c_rec = cp.add_parser("record", help="Append a verified arm to a campaign JSONL ledger")
    c_rec.add_argument("--ledger", required=True)
    c_rec.add_argument("--arm-id", required=True)
    c_rec.add_argument("--profile", default="qwen4-35b-a3b")
    c_rec.add_argument("--host-profile", required=True)
    c_rec.add_argument("--image-ref", required=True)
    c_rec.add_argument("--git-sha", default="")
    c_rec.add_argument("--topology", default="3P+1D")
    c_rec.add_argument("--workload", default="16k_shared")
    c_rec.add_argument("--tok-s-per-die", type=float, required=True)
    c_rec.add_argument("--ttft-p95-ms", type=float, default=None)
    c_rec.add_argument("--tpot-ms", type=float, default=None)
    c_rec.add_argument("--tok-per-mw", type=float, default=None)
    c_rec.add_argument("--mme-score", type=float, default=None)
    c_rec.add_argument("--errors", type=int, default=0)
    c_rec.add_argument("--status", default="verified")
    c_rec.add_argument("--notes", default="")
    c_rec.add_argument("--allow-floating", action="store_true")
    c_rec.add_argument("--json", action="store_true")
    c_rec.set_defaults(func=_cmd_campaign_record)

    c_fr = cp.add_parser("frontier", help="Compute same-host Pareto-optimal frontier")
    c_fr.add_argument("--ledger", required=True)
    c_fr.add_argument("--host-profile", required=True)
    c_fr.add_argument("--workload", default="")
    c_fr.add_argument("--min-mme", type=float, default=None)
    c_fr.add_argument("--json", action="store_true")
    c_fr.set_defaults(func=_cmd_campaign_frontier)

    c_md = cp.add_parser("export-md", help="Render campaign ledger as a Markdown table")
    c_md.add_argument("--ledger", required=True)
    c_md.add_argument("--host-profile", default="")
    c_md.add_argument("--workload", default="")
    c_md.add_argument("--title", default="Campaign Ledger")
    c_md.add_argument("--json", action="store_true")
    c_md.set_defaults(func=_cmd_campaign_export_md)
