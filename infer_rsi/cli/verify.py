# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CLI domain ``infer-rsi verify`` (MME precision gate, RSS soak guard, selftest)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from infer_rsi.testing import format_red_green_markdown, run_red_green_selftest
from infer_rsi.verify import (
    SoakSample,
    analyze_rss_soak,
    evaluate_mme_gate,
    evaluate_numerical_ruler,
    run_preflight_check,
)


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


def _cmd_verify_numerical_ruler(args: argparse.Namespace) -> int:
    rep = evaluate_numerical_ruler(
        cand_path=args.cand,
        ref_path=args.ref,
        cos_min=args.cos_min,
        max_abs_err_max=args.max_abs_err,
        p99_rel_err_max=args.p99_rel_err,
        allow_nan_inf=args.allow_nan_inf,
        profile=args.profile,
        host_profile=args.host_profile,
    )
    print(rep.to_json() if args.json else f"[{rep.status}] {rep.summary}")
    return int(rep.exit_code)


def _cmd_verify_selftest(args: argparse.Namespace) -> int:
    rep = run_red_green_selftest(polarity=args.polarity or None, domain=args.domain or None)
    env = rep.to_envelope()
    print(env.to_json() if args.json else format_red_green_markdown(rep))
    return int(env.exit_code)


def register_verify_subparser(top: argparse._SubParsersAction) -> None:
    p_ver = top.add_parser("verify", help="Precision gates, soak leak analysis & postmortem selftest")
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

    v_nr = vp.add_parser("numerical-ruler", help="Fast per-layer numeric drift gate (cos/max_abs/p99_rel/NaN-Inf)")
    v_nr.add_argument("--cand", required=True, help="Candidate per-layer vectors JSON or JSONL")
    v_nr.add_argument("--ref", required=True, help="Reference per-layer vectors JSON or JSONL")
    v_nr.add_argument("--cos-min", type=float, default=0.999)
    v_nr.add_argument("--max-abs-err", type=float, default=1e-2)
    v_nr.add_argument("--p99-rel-err", type=float, default=1e-2)
    v_nr.add_argument("--allow-nan-inf", action="store_true")
    v_nr.add_argument("--profile", default=None)
    v_nr.add_argument("--host-profile", default=None)
    v_nr.add_argument("--json", action="store_true")
    v_nr.set_defaults(func=_cmd_verify_numerical_ruler)

    v_st = vp.add_parser("selftest", help="Replay Red-Green postmortem regression suite (zero-NPU)")
    v_st.add_argument("--polarity", choices=["red", "green", ""], default="")
    v_st.add_argument("--domain", default="", help="Optional domain filter (advisor|spec|bench|verify|ops)")
    v_st.add_argument("--json", action="store_true")
    v_st.set_defaults(func=_cmd_verify_selftest)
