# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""Gate-2 Automated NPU Trace Silent-Degradation Scanner (SQLite DB-first + CSV/JSON fallback)."""

from __future__ import annotations

import argparse
import csv
import json
import shutil
import sqlite3
from collections import defaultdict
from pathlib import Path
from typing import Any

from ascend_vllm.devtools.trace._npu_audit_rules import (
    BENIGN_HARDWARE_METADATA_AICPU_SUBSTRINGS,
    DEFAULT_RULES,
    AuditThresholds,
    RulePlugin,
    _classify_operator_family,
    _is_benign_metadata_aicpu,
    _parse_unaligned_nd_matmul_n,
    _rule_multirank_straggler,
)


def detect_upstream_tools() -> dict[str, str | None]:
    """Detect official Ascend profiling CLIs available in the runtime (Mode 1)."""
    return {
        "msprof": shutil.which("msprof"),
        "msprof_analyze": shutil.which("msprof-analyze"),
        "msserviceprofiler": shutil.which("msserviceprofiler"),
    }


def _read_analysis_db(db_path: Path) -> dict[str, Any]:
    if not db_path.is_file():
        return {}
    out: dict[str, Any] = {}
    con = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    try:
        tables = {r[0] for r in con.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        if "StepTraceTime" in tables:
            row = con.execute(
                "SELECT SUM(computing), SUM(communication_not_overlapped), "
                "SUM(overlapped), SUM(communication), SUM(free), SUM(stage) "
                "FROM StepTraceTime"
            ).fetchone()
            if row and any(v is not None for v in row):
                comp, comm_no, ovlp, comm, free, stage = [float(v or 0.0) for v in row]
                out["step_trace_time"] = {
                    "computing_us": round(comp, 2),
                    "comm_not_overlapped_us": round(comm_no, 2),
                    "overlapped_us": round(ovlp, 2),
                    "communication_us": round(comm, 2),
                    "free_us": round(free, 2),
                    "stage_us": round(stage, 2),
                    "compute_share_pct": round(comp / max(1.0, stage) * 100.0, 2),
                }
        if "CommAnalyzerTime" in tables:
            row = con.execute(
                "SELECT COUNT(*), SUM(elapse_time), SUM(transit_time), "
                "SUM(wait_time), SUM(synchronization_time), SUM(idle_time) "
                "FROM CommAnalyzerTime"
            ).fetchone()
            if row and int(row[0] or 0) > 0:
                cnt = int(row[0])
                elapse, transit, wait, sync, idle = [float(v or 0.0) for v in row[1:]]
                out["comm_analyzer"] = {
                    "op_count": cnt,
                    "elapse_ms": round(elapse, 3),
                    "transit_ms": round(transit, 3),
                    "wait_ms": round(wait, 3),
                    "sync_ms": round(sync, 3),
                    "idle_ms": round(idle, 3),
                    "wait_ratio_pct": round(wait / max(1e-6, elapse) * 100.0, 2),
                }
    finally:
        con.close()
    return out


def _extract_aicpu_callers_from_db(db_path: Path, limit: int = 8) -> list[dict[str, Any]]:
    con = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    try:
        tables = {r[0] for r in con.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        if not {"TASK", "COMPUTE_TASK_INFO", "STRING_IDS"}.issubset(tables):
            return []
        has_api = "PYTORCH_API" in tables
        sel = "s_api.value" if has_api else "NULL"
        api_join = (
            "LEFT JOIN PYTORCH_API p ON t.connectionId = p.connectionId "
            "LEFT JOIN STRING_IDS s_api ON p.name = s_api.id "
            if has_api
            else ""
        )
        q = (
            f"SELECT t.globalTaskId, s_name.value, (t.endNs - t.startNs) / 1000.0 AS dur_us, {sel} "
            "FROM TASK t JOIN COMPUTE_TASK_INFO c ON t.globalTaskId = c.globalTaskId "
            "LEFT JOIN STRING_IDS s_name ON c.name = s_name.id "
            f"LEFT JOIN STRING_IDS s_tt ON c.taskType = s_tt.id {api_join}"
            "WHERE UPPER(COALESCE(s_tt.value, '')) LIKE '%AI_CPU%' "
            "OR LOWER(COALESCE(s_name.value, '')) LIKE '%aicpu%' ORDER BY dur_us DESC LIMIT ?"
        )
        rows = con.execute(q, (limit * 4,)).fetchall()
        seen: set[tuple[str, str]] = set()
        out: list[dict[str, Any]] = []
        for tid, kname, dur_us, api_name in rows:
            ks = str(kname or "")
            key = (ks, str(api_name or ""))
            if key in seen:
                continue
            seen.add(key)
            benign = _is_benign_metadata_aicpu(ks, ks)
            neighbors: list[str] = []
            if not benign and tid is not None:
                n_rows = con.execute(
                    "SELECT t.globalTaskId, s_n.value FROM TASK t "
                    "JOIN COMPUTE_TASK_INFO c ON t.globalTaskId = c.globalTaskId "
                    "LEFT JOIN STRING_IDS s_n ON c.name = s_n.id "
                    "WHERE t.globalTaskId BETWEEN ? AND ? GROUP BY t.globalTaskId ORDER BY t.globalTaskId",
                    (int(tid) - 3, int(tid) + 3),
                ).fetchall()
                neighbors = [f"{'>>' if r[0] == tid else ''}{r[1]}" for r in n_rows]
            out.append({
                "kernel": ks,
                "dur_us": round(float(dur_us or 0.0), 2),
                "classification": "benign_metadata" if benign else "actionable_fallback",
                "callers": [str(api_name)] if api_name else [],
                "neighbors": neighbors,
            })
            if len(out) >= limit:
                break
        return out
    finally:
        con.close()


def _load_kernel_rows_from_pytorch_db(db_path: Path) -> list[dict[str, str]]:
    con = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    try:
        tables = {r[0] for r in con.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        if not {"TASK", "COMPUTE_TASK_INFO", "STRING_IDS"}.issubset(tables):
            return []
        q = """
            SELECT s_name.value, s_op.value, s_tt.value, s_in.value, t.startNs, t.endNs
            FROM TASK t
            JOIN COMPUTE_TASK_INFO c ON t.globalTaskId = c.globalTaskId
            LEFT JOIN STRING_IDS s_name ON c.name = s_name.id
            LEFT JOIN STRING_IDS s_op ON c.opType = s_op.id
            LEFT JOIN STRING_IDS s_tt ON c.taskType = s_tt.id
            LEFT JOIN STRING_IDS s_in ON c.inputShapes = s_in.id
            WHERE t.endNs >= t.startNs
        """
        rows: list[dict[str, str]] = []
        for name, op_type, task_type, in_shapes, s_ns, e_ns in con.execute(q):
            rows.append({
                "Name": str(name or ""),
                "Type": str(op_type or name or "unknown"),
                "Accelerator Core": str(task_type or ""),
                "Input Shapes": str(in_shapes or ""),
                "Start Time(us)": f"{float(s_ns) / 1000.0:.3f}",
                "Duration(us)": f"{max(0.0, float(e_ns - s_ns)) / 1000.0:.3f}",
            })
        return rows
    finally:
        con.close()


def _merge_busy_us(intervals: list[tuple[float, float]]) -> float:
    if not intervals:
        return 0.0
    intervals.sort()
    merged: list[tuple[float, float]] = [intervals[0]]
    for s, e in intervals[1:]:
        if s <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], e))
        else:
            merged.append((s, e))
    return sum(e - s for s, e in merged)


def _extract_aicpu_callers(trace_path: Path, limit: int = 5) -> list[dict[str, Any]]:
    if not trace_path.is_file():
        return []
    data = json.loads(trace_path.read_text(encoding="utf-8"))
    ag = [
        e for e in data
        if "aicpu" in str(e.get("name", "")).lower()
        or str((e.get("args") or {}).get("Task Type", "")).upper() == "AI_CPU"
    ]
    if not ag:
        return []
    by_id_s = {e.get("id"): e for e in data if e.get("ph") == "s"}
    by_ts_f = {(e.get("pid"), e.get("tid"), e.get("ts")): e.get("id") for e in data if e.get("ph") == "f"}
    cpu_ops = [
        e for e in data
        if e.get("ph") == "X" and str(e.get("cat", "")).lower() in ("cpu_op", "python_function", "aclnn")
    ]
    out: list[dict[str, Any]] = []
    for ev in ag[-limit:]:
        fid = by_ts_f.get((ev.get("pid"), ev.get("tid"), ev.get("ts")))
        src = by_id_s.get(fid) if fid is not None else None
        callers: list[str] = []
        if src:
            sts = float(src["ts"])
            cands = sorted(
                (c for c in cpu_ops if float(c["ts"]) <= sts <= float(c["ts"]) + float(c.get("dur", 0))),
                key=lambda x: float(x.get("dur", 0)),
            )
            callers = [str(c.get("name", "")) for c in cands[:4]]
        out.append({
            "kernel": str(ev.get("name", "")),
            "dur_us": round(float(ev.get("dur", 0.0)), 2),
            "callers": callers,
        })
    return out


def _audit_kernel_rows(
    rows: list[dict[str, str]],
    *,
    source_label: str,
    backend: str,
    trace_path: Path | None = None,
    analysis_info: dict[str, Any] | None = None,
    step_anchor_op: str = "RecurrentGatedDeltaRule",
    step_anchor_divisor: int = 30,
    thresholds: AuditThresholds | None = None,
    rules: tuple[RulePlugin, ...] = DEFAULT_RULES,
) -> dict[str, Any]:
    if not rows:
        raise ValueError(f"Empty kernel rows from: {source_label}")
    cfg = thresholds or AuditThresholds()
    last_pf = max((float(r["Start Time(us)"]) for r in rows if "ChunkFwdH" in r.get("Type", "")), default=-1.0)
    dec = [r for r in rows if float(r["Start Time(us)"]) > last_pf + 20000.0] if last_pf >= 0.0 else rows
    if not dec:
        dec = rows

    t0 = min(float(r["Start Time(us)"]) for r in dec)
    t1 = max(float(r["Start Time(us)"]) + float(r["Duration(us)"]) for r in dec)
    wall_us = max(1.0, t1 - t0)
    busy_us = _merge_busy_us([
        (float(r["Start Time(us)"]), float(r["Start Time(us)"]) + float(r["Duration(us)"])) for r in dec
    ])
    busy_pct = busy_us / wall_us * 100.0
    anchor_cnt = sum(1 for r in dec if r.get("Type", "") == step_anchor_op)
    n_steps = max(1, round(anchor_cnt / max(1, step_anchor_divisor))) if anchor_cnt else 1

    by_type: dict[str, list[float]] = defaultdict(lambda: [0.0, 0.0])
    by_family: dict[str, list[float]] = defaultdict(lambda: [0.0, 0.0])
    unaligned_mm: dict[tuple[str, int, int], list[float]] = defaultdict(lambda: [0.0, 0.0])
    megamoe_calls = shared_down_calls = aicpu_calls = aicpu_meta_calls = aicpu_act_calls = 0
    aicpu_us = aicpu_meta_us = aicpu_act_us = skinny_mm_us = 0.0
    for r in dec:
        ktype = r.get("Type") or r.get("Name") or "unknown"
        kname, shapes, dur = str(r.get("Name", "")), str(r.get("Input Shapes", "")), float(r["Duration(us)"])
        by_type[ktype][0] += 1.0
        by_type[ktype][1] += dur
        fam = _classify_operator_family(kname, ktype, shapes)
        by_family[fam][0] += 1.0
        by_family[fam][1] += dur
        if "megamoe" in kname.lower() or "megamoe" in ktype.lower():
            megamoe_calls += 1
        core = str(r.get("Accelerator Core", "")).upper()
        if "AICPU" in core or "AI_CPU" in core or "aicpu" in ktype.lower() or "aicpu" in kname.lower():
            aicpu_calls += 1
            aicpu_us += dur
            if _is_benign_metadata_aicpu(kname, ktype):
                aicpu_meta_calls += 1
                aicpu_meta_us += dur
            else:
                aicpu_act_calls += 1
                aicpu_act_us += dur
        if "MatMul" in ktype or "MatMul" in kname:
            if ";1,2048" in shapes or ";16,2048" in shapes:
                skinny_mm_us += dur
            if ";128,2048" in shapes:
                shared_down_calls += 1
            un = _parse_unaligned_nd_matmul_n(shapes)
            if un is not None:
                unaligned_mm[(shapes.strip().strip('"'), un[0], un[1])][0] += 1.0
                unaligned_mm[(shapes.strip().strip('"'), un[0], un[1])][1] += dur
    return _finalize_audit_report(
        source_label=source_label, backend=backend, dec=dec, n_steps=n_steps,
        wall_us=wall_us, busy_us=busy_us, busy_pct=busy_pct, by_type=by_type,
        by_family=by_family, unaligned_mm=unaligned_mm, megamoe_calls=megamoe_calls,
        shared_down_calls=shared_down_calls, aicpu_calls=aicpu_calls, aicpu_us=aicpu_us,
        aicpu_meta_calls=aicpu_meta_calls, aicpu_meta_us=aicpu_meta_us,
        aicpu_act_calls=aicpu_act_calls, aicpu_act_us=aicpu_act_us,
        skinny_mm_us=skinny_mm_us, trace_path=trace_path, analysis_info=analysis_info,
        cfg=cfg, rules=rules,
    )


def _finalize_audit_report(
    *,
    source_label: str, backend: str, dec: list[dict[str, str]], n_steps: int,
    wall_us: float, busy_us: float, busy_pct: float,
    by_type: dict[str, list[float]], by_family: dict[str, list[float]],
    unaligned_mm: dict[tuple[str, int, int], list[float]],
    megamoe_calls: int, shared_down_calls: int, aicpu_calls: int, aicpu_us: float,
    aicpu_meta_calls: int, aicpu_meta_us: float, aicpu_act_calls: int, aicpu_act_us: float,
    skinny_mm_us: float, trace_path: Path | None, analysis_info: dict[str, Any] | None,
    cfg: AuditThresholds, rules: tuple[RulePlugin, ...],
) -> dict[str, Any]:
    family_pareto = [
        {"family": fam, "calls_per_step": round(c / n_steps, 1),
         "ms_per_step": round(u / 1000.0 / n_steps, 3),
         "share_of_busy_pct": round((u / max(1.0, busy_us)) * 100.0, 2)}
        for fam, (c, u) in sorted(by_family.items(), key=lambda x: -x[1][1])
    ]
    unaligned_list = [
        {"shape": sh, "n_dim": n_dim, "pad_to": ((n_dim + 15) // 16) * 16,
         "calls_per_step": round(c / n_steps, 1), "us_per_step": round(u / n_steps, 1),
         "avg_us": round(u / max(1.0, c), 2)}
        for (sh, n_dim, _k), (c, u) in sorted(unaligned_mm.items(), key=lambda x: -x[1][1])
    ]
    comm_unov_ms = float(
        (analysis_info or {}).get("step_trace_time", {}).get("comm_not_overlapped_us", 0.0)
    ) / 1000.0
    moe_dual_sig = {
        "megamoe_calls_per_step": round(megamoe_calls / n_steps, 1),
        "shared_down_calls_per_step": round(shared_down_calls / n_steps, 1),
        "comm_not_overlapped_ms": round(comm_unov_ms, 3),
        "detected": bool(megamoe_calls / n_steps >= 10.0 and shared_down_calls / n_steps >= 10.0),
    }
    metrics: dict[str, Any] = {
        "source": source_label, "csv": source_label, "backend": backend, "decode_steps": n_steps,
        "step_wall_ms": round(wall_us / 1000.0 / n_steps, 3),
        "npu_busy_ms": round(busy_us / 1000.0 / n_steps, 3),
        "npu_busy_pct": round(busy_pct, 2),
        "kernels_per_step": round(len(dec) / n_steps, 1),
        "aicpu_calls_per_step": round(aicpu_calls / n_steps, 2),
        "aicpu_us_per_step": round(aicpu_us / n_steps, 2),
        "aicpu_metadata_calls_per_step": round(aicpu_meta_calls / n_steps, 2),
        "aicpu_metadata_us_per_step": round(aicpu_meta_us / n_steps, 2),
        "aicpu_actionable_calls_per_step": round(aicpu_act_calls / n_steps, 2),
        "aicpu_actionable_us_per_step": round(aicpu_act_us / n_steps, 2),
        "skinny_bf16_matmul_us_per_step": round(skinny_mm_us / n_steps, 2),
        "family_pareto": family_pareto, "unaligned_matmuls": unaligned_list,
        "moe_dual_collective": moe_dual_sig,
        "aicpu_callers": _extract_aicpu_callers(trace_path) if trace_path else [],
        "upstream_tools": detect_upstream_tools(), "_wall_us": wall_us, "_busy_us": busy_us,
    }
    if analysis_info:
        metrics["analysis_db"] = analysis_info
    findings: list[dict[str, Any]] = []
    for rule_fn in rules:
        findings.extend(rule_fn(metrics, cfg))
    metrics.pop("_wall_us", None)
    metrics.pop("_busy_us", None)
    metrics["findings"] = findings
    metrics["gate_pass"] = not any(f["severity"] == "FAIL" for f in findings)
    metrics["top_ops"] = [
        {"type": k, "calls_per_step": round(cnt / n_steps, 2),
         "ms_per_step": round(tot / 1000.0 / n_steps, 3), "avg_us": round(tot / max(1.0, cnt), 2)}
        for k, (cnt, tot) in sorted(by_type.items(), key=lambda x: -x[1][1])[:12]
    ]
    return metrics


def audit_kernel_csv(
    csv_path: Path, *, trace_path: Path | None = None,
    step_anchor_op: str = "RecurrentGatedDeltaRule", step_anchor_divisor: int = 30,
    min_npu_busy_pct: float = 90.0, max_aicpu_us_per_step: float = 0.0,
    max_kernels_per_step: float = 2500.0,
) -> dict[str, Any]:
    with open(csv_path, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    cfg = AuditThresholds(
        min_npu_busy_pct=min_npu_busy_pct,
        max_aicpu_us_per_step=max_aicpu_us_per_step,
        max_kernels_per_step=max_kernels_per_step,
    )
    return _audit_kernel_rows(
        rows, source_label=str(csv_path), backend="kernel_details.csv", trace_path=trace_path,
        step_anchor_op=step_anchor_op, step_anchor_divisor=step_anchor_divisor, thresholds=cfg,
    )


def _discover_rank_output_dirs(prof_dir: Path) -> list[Path]:
    if (prof_dir / "analysis.db").is_file() or (prof_dir / "kernel_details.csv").is_file():
        return [prof_dir]
    if (prof_dir / "ASCEND_PROFILER_OUTPUT").is_dir():
        return [prof_dir / "ASCEND_PROFILER_OUTPUT"]
    found = sorted(p for p in prof_dir.glob("*_ascend_pt/ASCEND_PROFILER_OUTPUT") if p.is_dir())
    return found if found else sorted(p.parent for p in prof_dir.rglob("kernel_details.csv"))


def audit_profiler_dir(
    prof_dir: Path, *, thresholds: AuditThresholds | None = None,
    step_anchor_op: str = "RecurrentGatedDeltaRule", step_anchor_divisor: int = 30,
) -> dict[str, Any]:
    """Audit an Ascend profiler directory (single-rank or multi-rank) using DB-first Mode 1."""
    cfg = thresholds or AuditThresholds()
    rank_dirs = _discover_rank_output_dirs(prof_dir)
    if not rank_dirs:
        raise ValueError(f"No ASCEND_PROFILER_OUTPUT found under: {prof_dir}")
    rank_reports: list[dict[str, Any]] = []
    for idx, rdir in enumerate(rank_dirs):
        analysis_info = _read_analysis_db(rdir / "analysis.db")
        pt_dbs = sorted(rdir.glob("ascend_pytorch_profiler_*.db"))
        rows: list[dict[str, str]] = []
        backend = "kernel_details.csv"
        if pt_dbs:
            rows = _load_kernel_rows_from_pytorch_db(pt_dbs[0])
            if rows:
                backend = f"sqlite:{pt_dbs[0].name}"
        if not rows and (rdir / "kernel_details.csv").is_file():
            with open(rdir / "kernel_details.csv", encoding="utf-8") as f:
                rows = list(csv.DictReader(f))
        trace_p = rdir / "trace_view.json"
        db_callers = _extract_aicpu_callers_from_db(pt_dbs[0]) if pt_dbs and backend.startswith("sqlite:") else None
        rep = _audit_kernel_rows(
            rows, source_label=str(rdir), backend=backend,
            trace_path=None if db_callers is not None else (trace_p if trace_p.is_file() else None),
            analysis_info=analysis_info, step_anchor_op=step_anchor_op,
            step_anchor_divisor=step_anchor_divisor, thresholds=cfg,
        )
        if db_callers is not None:
            rep["aicpu_callers"] = db_callers
        rep["rank_dir"] = rdir.parent.name if rdir.name == "ASCEND_PROFILER_OUTPUT" else f"rank{idx}"
        rank_reports.append(rep)
    primary = dict(rank_reports[0])
    if len(rank_reports) > 1:
        waits = [(r["rank_dir"], float(r.get("analysis_db", {}).get("comm_analyzer", {}).get("wait_ms", 0.0))) for r in rank_reports]
        max_w, min_w = max(w for _, w in waits), min(w for _, w in waits)
        primary["multirank_straggler"] = {
            "num_ranks": len(rank_reports), "per_rank_wait_ms": {k: round(v, 3) for k, v in waits},
            "max_wait_ms": round(max_w, 3), "min_wait_ms": round(min_w, 3),
            "wait_skew_ratio": round(max_w / max(1e-3, min_w), 2) if max_w > 0 else 1.0,
            "suspected_straggler_rank": min(waits, key=lambda x: x[1])[0],
        }
        primary["findings"] = list(primary["findings"]) + _rule_multirank_straggler(primary, cfg)
        primary["gate_pass"] = all(r["gate_pass"] for r in rank_reports) and not any(f["severity"] == "FAIL" for f in primary["findings"])
    return primary


def run_npu_audit_cli(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Gate-2 Automated NPU Trace Silent-Degradation Scanner (V2)")
    ap.add_argument("--prof-dir", default=None)
    ap.add_argument("--kernel-csv", default=None)
    ap.add_argument("--trace-json", default=None)
    ap.add_argument("--out-json", default=None)
    ap.add_argument("--min-npu-busy-pct", type=float, default=90.0)
    ap.add_argument("--max-aicpu-us-per-step", type=float, default=0.0)
    ap.add_argument("--max-kernels-per-step", type=float, default=2500.0)
    args = ap.parse_args(argv)
    cfg = AuditThresholds(
        min_npu_busy_pct=args.min_npu_busy_pct,
        max_aicpu_us_per_step=args.max_aicpu_us_per_step,
        max_kernels_per_step=args.max_kernels_per_step,
    )
    if args.prof_dir:
        rep = audit_profiler_dir(Path(args.prof_dir), thresholds=cfg)
    elif args.kernel_csv:
        rep = audit_kernel_csv(
            Path(args.kernel_csv), trace_path=Path(args.trace_json) if args.trace_json else None,
            min_npu_busy_pct=args.min_npu_busy_pct, max_aicpu_us_per_step=args.max_aicpu_us_per_step,
            max_kernels_per_step=args.max_kernels_per_step,
        )
    else:
        ap.error("Either --prof-dir or --kernel-csv is required")
    if args.out_json:
        Path(args.out_json).write_text(json.dumps(rep, indent=2), encoding="utf-8")
    print(json.dumps(rep, indent=2))
    return 0 if rep["gate_pass"] else 1
