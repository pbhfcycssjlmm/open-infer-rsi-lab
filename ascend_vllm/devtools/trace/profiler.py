# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Ascend msprof / Chrome-trace hotspot and host-sync stall auditor (zero-NPU)."""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import Any

from ascend_vllm.devtools.core.types import CheckFinding, ReportEnvelope, Severity

_COMM_HINTS = ("hccl", "allreduce", "allgather", "reducescatter", "alltoall", "dispatch", "combine")
_SYNC_HINTS = ("synchronizestream", "synchronizedevice", "d2h", "memcpydtoh", "hostsync")


def _classify_op(name: str) -> str:
    low = name.lower()
    if any(h in low for h in _SYNC_HINTS):
        return "host_sync"
    if any(h in low for h in _COMM_HINTS):
        return "comm"
    return "compute"


def summarize_trace_events(
    events: list[dict[str, Any]],
    *,
    top_k: int = 10,
    max_sync_pct: float = 5.0,
    host_profile: str | None = None,
) -> ReportEnvelope:
    """Aggregate Chrome/msprof duration events into category share, top-K ops, and sync stall guard."""
    if not events:
        raise ValueError("events must be non-empty")
    by_op_us: dict[str, float] = defaultdict(float)
    by_op_cnt: dict[str, int] = defaultdict(int)
    by_cat_us: dict[str, float] = defaultdict(float)
    total_us = 0.0

    wrapper_only_us = 0.0
    for ev in events:
        if ev.get("ph", "X") != "X":
            continue
        dur = float(ev.get("dur") or 0.0)
        if dur <= 0.0:
            continue
        name = str(ev.get("name") or "unknown")
        cat_raw = str(ev.get("cat") or "").strip().lower()
        if cat_raw == "trace" or name.startswith("PyTorch Profiler"):
            wrapper_only_us += dur
            continue
        cat = _classify_op(name)
        by_op_us[name] += dur
        by_op_cnt[name] += 1
        by_cat_us[cat] += dur
        total_us += dur

    if total_us <= 0.0:
        if wrapper_only_us > 0.0:
            return ReportEnvelope.from_findings(
                domain="trace",
                action="audit",
                host_profile=host_profile,
                findings=[
                    CheckFinding(
                        code="TRACE_EMPTY_WRAPPER_ONLY",
                        severity=Severity.WARN,
                        title="Trace contains only profiler wrapper spans (no operator events)",
                        message=f"Found {wrapper_only_us / 1000.0:.2f} ms of outer profiler wrapper spans and 0 real op events.",
                        evidence={"wrapper_ms": round(wrapper_only_us / 1000.0, 3)},
                        remediation="Inspect the NPU EngineCore worker trace (trace_view.json or ASCEND_PROFILER_OUTPUT) instead of the API-server wrapper trace.",
                    )
                ],
                data={"total_ms": 0.0, "wrapper_ms": round(wrapper_only_us / 1000.0, 3), "category_share_pct": {}, "top_ops": []},
            )
        raise ValueError("No positive-duration 'X' trace events found")

    ranked = sorted(by_op_us.items(), key=lambda kv: kv[1], reverse=True)[: max(1, top_k)]
    top_ops = [
        {
            "name": name,
            "category": _classify_op(name),
            "calls": by_op_cnt[name],
            "total_ms": round(us / 1000.0, 3),
            "avg_us": round(us / max(1, by_op_cnt[name]), 2),
            "share_pct": round(100.0 * us / total_us, 2),
        }
        for name, us in ranked
    ]
    cat_pct = {cat: round(100.0 * us / total_us, 2) for cat, us in sorted(by_cat_us.items())}
    sync_pct = cat_pct.get("host_sync", 0.0)
    findings = [
        CheckFinding(
            code="TRACE_HOST_SYNC_STALL",
            severity=Severity.OK if sync_pct <= max_sync_pct else Severity.WARN,
            title="Host-device synchronization overhead",
            message=f"host_sync share={sync_pct:.2f}% (guard <= {max_sync_pct:.1f}%).",
            evidence={"host_sync_pct": sync_pct, "category_share_pct": cat_pct},
            remediation="" if sync_pct <= max_sync_pct else "Eliminate per-step .item()/D2H copies or enable ACLGraph/device scheduling.",
        ),
        CheckFinding(
            code="TRACE_TOP_HOTSPOT",
            severity=Severity.INFO,
            title="Dominant operator hotspot",
            message=f"Top op: {top_ops[0]['name']} ({top_ops[0]['share_pct']:.2f}%, {top_ops[0]['total_ms']:.2f} ms).",
            evidence=top_ops[0],
        ),
    ]
    return ReportEnvelope.from_findings(
        domain="trace",
        action="audit",
        findings=findings,
        host_profile=host_profile,
        data={
            "total_ms": round(total_us / 1000.0, 3),
            "category_share_pct": cat_pct,
            "top_ops": top_ops,
        },
    )


def audit_npu_trace_file(
    path: str | Path,
    *,
    top_k: int = 10,
    max_sync_pct: float = 5.0,
    host_profile: str | None = None,
) -> ReportEnvelope:
    """Load a Chrome/msprof trace JSON file (list or ``{traceEvents: [...]}``) and audit hotspots."""
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    events = raw["traceEvents"] if isinstance(raw, dict) and "traceEvents" in raw else raw
    if not isinstance(events, list):
        raise ValueError("Trace JSON must be a list of events or a dict containing 'traceEvents'")
    return summarize_trace_events(events, top_k=top_k, max_sync_pct=max_sync_pct, host_profile=host_profile)
