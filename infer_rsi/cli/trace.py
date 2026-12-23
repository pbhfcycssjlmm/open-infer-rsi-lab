# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CLI domain ``infer-rsi trace`` (NPU msprof, Chrome & SQLite trace auditing)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from infer_rsi.trace import (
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
            "remediation": (
                "Pass a directory containing ASCEND_PROFILER_OUTPUT, or use "
                "`infer-rsi trace audit --trace <file.json>` for standalone Chrome traces."
            ),
        }
        print(json.dumps(err, indent=2, ensure_ascii=False))
        return 2
    print(json.dumps(rep, indent=2, ensure_ascii=False))
    return 0 if rep["gate_pass"] else 1


def register_trace_subparser(top: argparse._SubParsersAction) -> None:
    p_tr = top.add_parser("trace", help="NPU msprof / Chrome / SQLite trace auditor")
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

    t_dir = tp.add_parser("audit-dir", help="Run SQLite/CSV NPU trace silent-degradation audit")
    t_dir.add_argument("--prof-dir", required=True)
    t_dir.add_argument("--min-npu-busy-pct", type=float, default=90.0)
    t_dir.add_argument("--max-aicpu-us-per-step", type=float, default=0.0)
    t_dir.add_argument("--json", action="store_true")
    t_dir.set_defaults(func=_cmd_trace_audit_dir)
