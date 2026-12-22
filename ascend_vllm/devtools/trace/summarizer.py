# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""Summarize torch_npu.profiler Chrome/Kineto JSON traces into Top-N NPU kernel rankings."""

from __future__ import annotations

import argparse
from collections import defaultdict
import gzip
import json
from pathlib import Path
from typing import Any


def _load_events(path: Path) -> list[dict[str, Any]]:
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8", errors="replace") as fh:
        data = json.load(fh)
    if isinstance(data, dict):
        return list(data.get("traceEvents") or [])
    if isinstance(data, list):
        return data
    return []


def _is_device_kernel(ev: dict[str, Any]) -> bool:
    if ev.get("ph") != "X":
        return False
    dur = ev.get("dur")
    if not isinstance(dur, (int, float)) or dur <= 0:
        return False
    cat = str(ev.get("cat") or "").lower()
    if any(k in cat for k in ("kernel", "ai_core", "ai_cpu", "hccl", "npu", "aclnn")):
        return True
    args = ev.get("args") or {}
    return any(k in args for k in ("Task Type", "stream", "Block Dim", "device"))


def summarize_trace_dir(trace_dir: Path, *, top_k: int = 20) -> dict[str, Any]:
    files = sorted(
        p for p in trace_dir.rglob("*") if p.is_file() and (p.name.endswith(".json") or p.name.endswith(".json.gz"))
    )
    stats: dict[str, list[float]] = defaultdict(lambda: [0.0, 0.0])  # [calls, total_us]
    total_us = 0.0
    for fpath in files:
        try:
            events = _load_events(fpath)
        except Exception:
            continue
        for ev in events:
            if not _is_device_kernel(ev):
                continue
            name = str(ev.get("name") or "unknown")
            dur = float(ev["dur"])
            stats[name][0] += 1.0
            stats[name][1] += dur
            total_us += dur
    ranked = sorted(stats.items(), key=lambda kv: kv[1][1], reverse=True)
    rows = []
    for name, (calls, us) in ranked[:top_k]:
        rows.append(
            {
                "kernel": name,
                "calls": int(calls),
                "total_ms": round(us / 1000.0, 3),
                "avg_us": round(us / max(calls, 1.0), 2),
                "pct": round(100.0 * us / total_us, 2) if total_us > 0 else 0.0,
            }
        )
    return {
        "trace_dir": str(trace_dir),
        "trace_files": len(files),
        "total_device_ms": round(total_us / 1000.0, 3),
        "top_kernels": rows,
    }


def format_markdown(summary: dict[str, Any]) -> str:
    lines = [
        f"Trace dir: {summary['trace_dir']} (files={summary['trace_files']}, total_device_ms={summary['total_device_ms']})",
        "",
        "| Rank | Kernel | Calls | Total (ms) | Avg (us) | Share (%) |",
        "|---:|---|---:|---:|---:|---:|",
    ]
    for idx, row in enumerate(summary["top_kernels"], start=1):
        lines.append(
            f"| {idx} | `{row['kernel']}` | {row['calls']} | {row['total_ms']:.3f} | {row['avg_us']:.2f} | {row['pct']:.2f}% |"
        )
    return "\n".join(lines) + "\n"


def run_trace_summarizer_cli(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Summarize torch_npu.profiler trace directory.")
    ap.add_argument("trace_dir", type=Path)
    ap.add_argument("--top-k", type=int, default=20)
    ap.add_argument("--out-json", type=Path, default=None)
    args = ap.parse_args(argv)
    summary = summarize_trace_dir(args.trace_dir, top_k=args.top_k)
    print(format_markdown(summary))
    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return 0
