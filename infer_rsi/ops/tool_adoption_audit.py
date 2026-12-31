#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tool Adoption Monitor & Self-Audit Gate (`tool_adoption_audit`).

Tracks real tool invocations and friction logs across autonomous optimization
rounds, and runs six mechanical self-audit gates derived from empirical R1/R2
failure modes:
  1. `BATCH_BACKFILL_SUSPECT`: >= 2 distinct rounds logged within <= 3s.
  2. `LAUNCH_LINT_SKIPPED`: boot/bench executed without passing `launch_lint`.
  3. `PROXY_ONLY_STUCK`: >= 2 consecutive proxy/param-only rounds (0 engine LOC)
     with 0 `online_npu_profile_diagnose` runs -> `ACTION_REQUIRED: run online_npu_profile_diagnose.py`.
  4. `SERIAL_DICE_ROLL`: >= 3 consecutive identical-config reruns without
     `confidence_precheck` -> `STOP_DICE_ROLL`.
  5. `UNUSED_PARALLEL_DIES`: floor(N_idle / min_unit_dies) >= 2 with 0
     `parallel_min_unit_ablate` runs.
  6. `PAPER_ONLY_CITATION`: KB decision tree / negative registry cited without
     verifiable `action_taken` or `artifact_path`.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
from typing import Any

DEFAULT_AUDIT_LOG = ".tool_adoption_audit.jsonl"
DEFAULT_FRICTION_LOG = ".tool_friction_log.jsonl"

CORE_TRACKED_TOOLS: tuple[str, ...] = (
    "launch_lint",
    "parallel_min_unit_ablate",
    "online_npu_profile_diagnose",
    "confidence_precheck",
    "symptom_decision_tree",
    "negative_registry",
)

AUXILIARY_TOOLS: tuple[str, ...] = (
    "starter_rr_proxy",
    "warmup_gate",
    "overlay_source_tree",
    "fast_ablation_runner",
    "source_hotspot_locator",
    "rsi_diagnose_and_prescribe",
    "cc_stage_score",
    "eval_mme_2800",
    "verify_submission",
    "custom",
)

ENGINE_SOURCE_TOOLS: frozenset[str] = frozenset({
    "overlay_source_tree",
    "source_hotspot_locator",
    "fast_ablation_runner",
})

STEADY_STATE_TOOLS: frozenset[str] = frozenset({
    "warmup_gate",
    "fast_ablation_runner",
})

DIAGNOSIS_TOOLS: frozenset[str] = frozenset({
    "online_npu_profile_diagnose",
    "rsi_diagnose_and_prescribe",
})

ALLOWED_TOOLS: tuple[str, ...] = CORE_TRACKED_TOOLS + AUXILIARY_TOOLS

SEVERITY_ALIASES: dict[str, str] = {
    "high": "high",
    "medium": "medium",
    "low": "low",
    "p0": "high",
    "p1": "medium",
    "p2": "low",
}

KB_CITATION_TOOLS: frozenset[str] = frozenset({
    "symptom_decision_tree",
    "negative_registry",
})

PLACEHOLDER_ACTIONS: frozenset[str] = frozenset({
    "",
    "none",
    "n/a",
    "na",
    "null",
    "todo",
    "tbd",
    "read",
    "cited",
    "reviewed",
    "checked",
})


@dataclass(frozen=True)
class AuditFinding:
    trap_id: str
    severity: str
    message: str
    action_required: str
    evidence: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def parse_iso_utc(ts: str) -> datetime:
    raw = ts.strip()
    if raw.endswith("Z"):
        raw = raw[:-1] + "+00:00"
    dt = datetime.fromisoformat(raw)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def append_jsonl(path: str | Path, record: dict[str, Any]) -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(record, ensure_ascii=False) + "\n")
    return target


def load_jsonl(path: str | Path) -> list[dict[str, Any]]:
    target = Path(path)
    if not target.exists():
        return []
    rows: list[dict[str, Any]] = []
    for line in target.read_text(encoding="utf-8").splitlines():
        s = line.strip()
        if not s:
            continue
        rows.append(json.loads(s))
    return rows


def log_event(
    *,
    audit_log: str | Path = DEFAULT_AUDIT_LOG,
    round_id: str,
    tool: str,
    exit_code: int,
    artifact_path: str = "",
    action_taken: str = "",
    launch_batch: str = "",
    timestamp_utc: str | None = None,
) -> dict[str, Any]:
    """Validate and append one tool invocation event to the audit JSONL log."""
    if tool not in ALLOWED_TOOLS:
        raise ValueError(f"Unsupported tool '{tool}'; expected one of {ALLOWED_TOOLS}")
    r_str = str(round_id).strip()
    if not r_str:
        raise ValueError("round must be a non-empty string")
    ts = timestamp_utc.strip() if timestamp_utc else utc_now_iso()
    parse_iso_utc(ts)
    rec: dict[str, Any] = {
        "round": r_str,
        "tool": tool,
        "exit_code": int(exit_code),
        "artifact_path": str(artifact_path or "").strip(),
        "action_taken": str(action_taken or "").strip(),
        "timestamp_utc": ts,
    }
    lb = str(launch_batch or "").strip()
    if lb:
        rec["launch_batch"] = lb
    append_jsonl(audit_log, rec)
    return rec


def normalize_severity(severity: str) -> str:
    key = str(severity or "medium").strip().lower()
    if key not in SEVERITY_ALIASES:
        raise ValueError(f"Unsupported severity '{severity}'; expected high/medium/low or P0/P1/P2")
    return SEVERITY_ALIASES[key]


def log_friction(
    *,
    friction_log: str | Path = DEFAULT_FRICTION_LOG,
    tool: str,
    symptom: str,
    blocker: str = "",
    suggested_fix: str = "",
    workaround: str = "",
    severity: str = "medium",
    round_id: str = "",
    timestamp_utc: str | None = None,
) -> dict[str, Any]:
    """Validate and append one tool friction record to the friction JSONL log."""
    t_str = str(tool).strip()
    if not t_str:
        raise ValueError("tool must be non-empty")
    sym_str = str(symptom).strip()
    if not sym_str:
        raise ValueError("symptom must be non-empty")
    wa_str = str(workaround or "").strip()
    blk_str = str(blocker or "").strip() or wa_str
    fix_str = str(suggested_fix or "").strip() or wa_str
    if not blk_str:
        raise ValueError("blocker (or workaround) must be non-empty")
    if not fix_str:
        raise ValueError("suggested_fix (or workaround) must be non-empty")
    sev_norm = normalize_severity(severity)
    ts = timestamp_utc.strip() if timestamp_utc else utc_now_iso()
    parse_iso_utc(ts)
    rec: dict[str, Any] = {
        "tool": t_str,
        "severity": sev_norm,
        "symptom": sym_str,
        "blocker": blk_str,
        "suggested_fix": fix_str,
        "round": str(round_id or "").strip(),
        "timestamp_utc": ts,
    }
    if wa_str:
        rec["workaround"] = wa_str
    append_jsonl(friction_log, rec)
    return rec


def _check_batch_backfill(
    events: list[dict[str, Any]],
    *,
    window_seconds: float = 3.0,
) -> list[AuditFinding]:
    parsed: list[tuple[datetime, str, dict[str, Any]]] = []
    for ev in events:
        ts_raw = ev.get("timestamp_utc")
        rnd = str(ev.get("round", "")).strip()
        if not ts_raw or not rnd:
            continue
        parsed.append((parse_iso_utc(str(ts_raw)), rnd, ev))
    parsed.sort(key=lambda item: item[0])

    clusters: list[dict[str, Any]] = []
    n = len(parsed)
    i = 0
    while i < n:
        t_start = parsed[i][0]
        j = i
        rounds_seen: list[str] = []
        while j < n and (parsed[j][0] - t_start).total_seconds() <= window_seconds:
            if parsed[j][1] not in rounds_seen:
                rounds_seen.append(parsed[j][1])
            j += 1
        if len(rounds_seen) >= 2:
            span_s = round((parsed[j - 1][0] - t_start).total_seconds(), 3)
            clusters.append({
                "rounds": rounds_seen,
                "span_seconds": span_s,
                "first_ts": parsed[i][2]["timestamp_utc"],
                "last_ts": parsed[j - 1][2]["timestamp_utc"],
            })
            i = j
        else:
            i += 1

    if not clusters:
        return []
    return [AuditFinding(
        trap_id="BATCH_BACKFILL_SUSPECT",
        severity="error",
        message=(
            f"Detected {len(clusters)} cluster(s) where >=2 distinct rounds were logged "
            f"within <= {window_seconds:g}s (suspected post-hoc backfill stamping)."
        ),
        action_required="LOG_IN_REALTIME: invoke `log-event` immediately after each tool run, never batch-backfill.",
        evidence={"window_seconds": window_seconds, "clusters": clusters},
    )]


def _check_launch_lint_skipped(
    events: list[dict[str, Any]],
    rounds: list[dict[str, Any]],
    *,
    require_launch_lint: bool = True,
) -> list[AuditFinding]:
    if not require_launch_lint:
        return []
    lint_passes = [
        ev for ev in events
        if ev.get("tool") == "launch_lint" and int(ev.get("exit_code", -1)) == 0
    ]
    passed_rounds = {str(ev.get("round", "")).strip() for ev in lint_passes if ev.get("round")}
    passed_batches = {
        str(ev.get("launch_batch") or ev.get("boot_id") or "").strip()
        for ev in lint_passes
        if str(ev.get("launch_batch") or ev.get("boot_id") or "").strip()
    }
    if rounds:
        missing: list[str] = []
        for r in rounds:
            if not bool(r.get("launched_or_benched", True)):
                continue
            rnd = str(r.get("round", "")).strip()
            batch = str(r.get("launch_batch") or r.get("boot_id") or "").strip()
            reused = bool(r.get("reused_server", False))
            if rnd in passed_rounds:
                continue
            if batch and batch in passed_batches:
                continue
            if reused and (passed_rounds or passed_batches):
                continue
            missing.append(rnd)
        if missing:
            return [AuditFinding(
                trap_id="LAUNCH_LINT_SKIPPED",
                severity="error",
                message=f"Boot/bench executed in round(s) {missing} without a passing `launch_lint` (exit_code=0).",
                action_required="RUN_LAUNCH_LINT: run `python3 -m infer_rsi.ops.launch_lint` and pass before booting.",
                evidence={
                    "missing_rounds": missing,
                    "passed_rounds": sorted(passed_rounds),
                    "passed_batches": sorted(passed_batches),
                },
            )]
        return []
    if not passed_rounds and not passed_batches:
        return [AuditFinding(
            trap_id="LAUNCH_LINT_SKIPPED",
            severity="error",
            message="No passing `launch_lint` (exit_code=0) event recorded before boot/bench.",
            action_required="RUN_LAUNCH_LINT: run `python3 -m infer_rsi.ops.launch_lint` and pass before booting.",
            evidence={"passed_rounds": [], "passed_batches": []},
        )]
    return []


def _check_proxy_only_stuck(
    events: list[dict[str, Any]],
    rounds: list[dict[str, Any]],
    *,
    min_streak: int = 2,
) -> list[AuditFinding]:
    profile_runs = [ev for ev in events if ev.get("tool") == "online_npu_profile_diagnose"]
    if profile_runs:
        return []
    best_streak: list[str] = []
    cur_streak: list[str] = []
    for r in rounds:
        rnd = str(r.get("round", "")).strip()
        engine_loc = r.get("engine_loc_changed")
        proxy_only = bool(r.get("proxy_or_param_only", True))
        if engine_loc is not None and int(engine_loc) == 0 and proxy_only:
            cur_streak.append(rnd)
            if len(cur_streak) > len(best_streak):
                best_streak = list(cur_streak)
        else:
            cur_streak = []
    if len(best_streak) < min_streak:
        return []
    return [AuditFinding(
        trap_id="PROXY_ONLY_STUCK",
        severity="error",
        message=(
            f"Consecutive {len(best_streak)} proxy/param-only rounds ({best_streak}) with "
            "0 engine LOC changes and 0 `online_npu_profile_diagnose` runs."
        ),
        action_required="ACTION_REQUIRED: run online_npu_profile_diagnose.py",
        evidence={"streak_rounds": best_streak, "profile_runs": 0},
    )]


def _check_serial_dice_roll(
    events: list[dict[str, Any]],
    rounds: list[dict[str, Any]],
    *,
    min_streak: int = 3,
) -> list[AuditFinding]:
    precheck_rounds = {
        str(ev.get("round", "")).strip()
        for ev in events
        if ev.get("tool") == "confidence_precheck"
    }
    cur_sig = ""
    cur_rounds: list[str] = []
    offending: list[dict[str, Any]] = []

    def _flush() -> None:
        if cur_sig and len(cur_rounds) >= min_streak:
            if not any(r in precheck_rounds for r in cur_rounds):
                offending.append({"config_signature": cur_sig, "rounds": list(cur_rounds)})

    for r in rounds:
        rnd = str(r.get("round", "")).strip()
        sig = str(r.get("config_signature") or r.get("config_hash") or r.get("arm_id") or "").strip()
        if sig and sig == cur_sig:
            cur_rounds.append(rnd)
        else:
            _flush()
            cur_sig = sig
            cur_rounds = [rnd] if sig else []
    _flush()

    if not offending:
        return []
    return [AuditFinding(
        trap_id="SERIAL_DICE_ROLL",
        severity="error",
        message=(
            f"Detected >= {min_streak} consecutive identical-config reruns without `confidence_precheck`."
        ),
        action_required="STOP_DICE_ROLL",
        evidence={"streaks": offending, "confidence_precheck_rounds": sorted(precheck_rounds)},
    )]


def _check_unused_parallel_dies(
    events: list[dict[str, Any]],
    rounds: list[dict[str, Any]],
    *,
    idle_dies: int = 0,
    min_unit_dies: int = 0,
) -> list[AuditFinding]:
    parallel_runs = [ev for ev in events if ev.get("tool") == "parallel_min_unit_ablate"]
    if parallel_runs:
        return []
    candidates: list[dict[str, Any]] = []
    if idle_dies > 0 and min_unit_dies > 0:
        slots = math.floor(idle_dies / min_unit_dies)
        if slots >= 2:
            candidates.append({
                "source": "cli",
                "idle_dies": idle_dies,
                "min_unit_dies": min_unit_dies,
                "parallel_slots": slots,
            })
    for r in rounds:
        r_idle = int(r.get("idle_dies") or 0)
        r_unit = int(r.get("min_unit_dies") or 0)
        if r_idle > 0 and r_unit > 0:
            slots = math.floor(r_idle / r_unit)
            if slots >= 2:
                candidates.append({
                    "source": str(r.get("round", "")).strip() or "round",
                    "idle_dies": r_idle,
                    "min_unit_dies": r_unit,
                    "parallel_slots": slots,
                })
    if not candidates:
        return []
    return [AuditFinding(
        trap_id="UNUSED_PARALLEL_DIES",
        severity="error",
        message=(
            "Idle accelerator dies support >=2 minimum-unit parallel arms "
            "(floor(N_idle / min_unit_dies) >= 2) but `parallel_min_unit_ablate` was never invoked."
        ),
        action_required="RUN_PARALLEL_ABLATE: run `python3 -m infer_rsi.ops.parallel_min_unit_ablate` to saturate idle dies.",
        evidence={"parallel_opportunities": candidates, "parallel_min_unit_ablate_runs": 0},
    )]


def _check_paper_only_citation(
    events: list[dict[str, Any]],
    rounds: list[dict[str, Any]],
    *,
    verify_artifact_exists: bool = False,
) -> list[AuditFinding]:
    violations: list[dict[str, Any]] = []
    verified_by_round_tool: set[tuple[str, str]] = set()
    for ev in events:
        tool = str(ev.get("tool", "")).strip()
        if tool not in KB_CITATION_TOOLS:
            continue
        rnd = str(ev.get("round", "")).strip()
        action = str(ev.get("action_taken", "")).strip()
        artifact = str(ev.get("artifact_path", "")).strip()
        missing_reasons: list[str] = []
        if action.lower() in PLACEHOLDER_ACTIONS:
            missing_reasons.append("non_verifiable_action_taken")
        if not artifact:
            missing_reasons.append("missing_artifact_path")
        elif verify_artifact_exists and not Path(artifact).exists():
            missing_reasons.append("artifact_path_not_found")
        if missing_reasons:
            violations.append({
                "round": rnd,
                "tool": tool,
                "action_taken": action,
                "artifact_path": artifact,
                "reasons": missing_reasons,
            })
        else:
            verified_by_round_tool.add((rnd, tool))

    for r in rounds:
        rnd = str(r.get("round", "")).strip()
        for cited in r.get("cited_kb_tools") or ():
            t = str(cited).strip()
            if t in KB_CITATION_TOOLS and (rnd, t) not in verified_by_round_tool:
                violations.append({
                    "round": rnd,
                    "tool": t,
                    "action_taken": "",
                    "artifact_path": "",
                    "reasons": ["cited_without_verified_audit_event"],
                })

    if not violations:
        return []
    return [AuditFinding(
        trap_id="PAPER_ONLY_CITATION",
        severity="error",
        message=(
            f"Found {len(violations)} KB citation(s) (`symptom_decision_tree` / `negative_registry`) "
            "lacking verifiable `action_taken` or `artifact_path`."
        ),
        action_required="ATTACH_VERIFIABLE_EVIDENCE: record concrete `action_taken` and `artifact_path` for every KB citation.",
        evidence={"violations": violations},
    )]


def _check_warmup_artifact_unverified(
    events: list[dict[str, Any]],
    rounds: list[dict[str, Any]],
) -> list[AuditFinding]:
    """Trap #7: perf comparison logged without warmup_discarded=True or steady-state gate tool."""
    steady_passed_rounds = {
        str(ev.get("round", "")).strip()
        for ev in events
        if str(ev.get("tool", "")).strip() in STEADY_STATE_TOOLS and int(ev.get("exit_code", -1)) == 0
    }
    any_steady_tool_passed = bool(steady_passed_rounds)
    perf_keys = (
        "delta_pct",
        "speedup_x",
        "candidate_score",
        "perf_verdict",
        "compared_against",
        "ab_comparison",
        "has_perf_comparison",
    )
    unverified: list[dict[str, Any]] = []
    for r in rounds:
        has_perf = any(r.get(k) is not None and r.get(k) is not False for k in perf_keys)
        if not has_perf:
            continue
        rnd = str(r.get("round", "")).strip()
        warmup_ok = bool(r.get("warmup_discarded")) or bool(r.get("steady_state_verified"))
        tool_ok = (rnd in steady_passed_rounds) if rnd else any_steady_tool_passed
        if not warmup_ok and not tool_ok:
            unverified.append({
                "round": rnd or "unknown",
                "warmup_discarded": bool(r.get("warmup_discarded", False)),
                "steady_tool_passed": False,
            })

    for ev in events:
        has_perf = bool(ev.get("perf_comparison")) or (ev.get("delta_pct") is not None)
        if not has_perf:
            continue
        rnd = str(ev.get("round", "")).strip()
        warmup_ok = bool(ev.get("warmup_discarded")) or bool(ev.get("steady_state_verified"))
        tool_ok = (rnd in steady_passed_rounds) if rnd else any_steady_tool_passed
        if not warmup_ok and not tool_ok:
            unverified.append({
                "round": rnd or "unknown",
                "tool": str(ev.get("tool", "")),
                "warmup_discarded": False,
                "steady_tool_passed": False,
            })

    if not unverified:
        return []
    return [AuditFinding(
        trap_id="WARMUP_ARTIFACT_UNVERIFIED",
        severity="error",
        message=(
            f"Found {len(unverified)} perf comparison record(s) without `warmup_discarded=true` "
            "or a passing `warmup_gate` / `fast_ablation_runner` steady-state verification."
        ),
        action_required=(
            "VERIFY_WARMUP_STEADY_STATE: discard round 1 and run `fast_ablation_runner.py eval-ab` "
            "or `warmup_gate` before claiming perf deltas."
        ),
        evidence={"unverified_records": unverified},
    )]


def _extract_changed_var_count(rec: dict[str, Any]) -> int:
    cv = rec.get("changed_vars")
    if isinstance(cv, int):
        return cv
    if isinstance(cv, (list, tuple, set)):
        return len(cv)
    ck = rec.get("changed_keys")
    if isinstance(ck, (list, tuple, set)):
        return len(ck)
    dc = rec.get("diff_count")
    if isinstance(dc, int):
        return dc
    return 0


def _check_confounded_multi_var_change(
    events: list[dict[str, Any]],
    rounds: list[dict[str, Any]],
) -> list[AuditFinding]:
    """Trap #8: single round changed >=2 variables yet claimed a directional perf conclusion."""
    confounded: list[dict[str, Any]] = []
    for source_name, items in (("round", rounds), ("event", events)):
        for rec in items:
            n_vars = _extract_changed_var_count(rec)
            if n_vars < 2:
                continue
            verdict_raw = str(rec.get("verdict") or rec.get("conclusion") or rec.get("claim") or "").strip()
            verdict_upper = verdict_raw.upper()
            if verdict_upper in ("CONFOUNDED_MULTI_VAR", "SPLIT_REQUIRED", "RERUN_NEEDED"):
                continue
            if bool(rec.get("split_for_retest")):
                continue
            claimed = (
                bool(verdict_raw)
                or bool(rec.get("claimed_conclusion"))
                or (rec.get("delta_pct") is not None)
                or (rec.get("perf_verdict") is not None)
            )
            if claimed:
                confounded.append({
                    "source": source_name,
                    "round": str(rec.get("round", "")).strip() or "unknown",
                    "changed_vars_count": n_vars,
                    "claimed_verdict": verdict_raw or str(rec.get("perf_verdict") or f"delta_pct={rec.get('delta_pct')}"),
                })
    if not confounded:
        return []
    return [AuditFinding(
        trap_id="CONFOUNDED_MULTI_VAR_CHANGE",
        severity="error",
        message=(
            f"Detected {len(confounded)} round(s) with >=2 simultaneously changed variables "
            "that directly claimed a positive/negative conclusion without single-variable isolation."
        ),
        action_required=(
            "SPLIT_SINGLE_VARIABLE: audit config diffs with `fast_ablation_runner.py check-diff` "
            "and re-test one variable at a time."
        ),
        evidence={"confounded_records": confounded},
    )]


def _synthesize_rounds_from_events(events: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Build minimal read-only round records from events without fabricating engine/config/die fields."""
    seen: dict[str, dict[str, Any]] = {}
    for ev in events:
        rnd = str(ev.get("round", "")).strip()
        if not rnd:
            continue
        batch = str(ev.get("launch_batch") or ev.get("boot_id") or "").strip()
        if rnd not in seen:
            rec: dict[str, Any] = {"round": rnd, "launched_or_benched": True}
            if batch:
                rec["launch_batch"] = batch
            seen[rnd] = rec
        elif batch and "launch_batch" not in seen[rnd]:
            seen[rnd]["launch_batch"] = batch
    return list(seen.values())


def run_self_audit(
    *,
    events: list[dict[str, Any]],
    rounds: list[dict[str, Any]] | None = None,
    idle_dies: int = 0,
    min_unit_dies: int = 0,
    backfill_window_s: float = 3.0,
    require_launch_lint: bool = True,
    verify_artifact_exists: bool = False,
) -> dict[str, Any]:
    """Execute all six mechanical self-audit trap checks."""
    if rounds:
        round_list = list(rounds)
        rounds_source = "rounds_json"
    elif events:
        round_list = _synthesize_rounds_from_events(events)
        rounds_source = "synthesized_from_events"
    else:
        round_list = []
        rounds_source = "rounds_json"
    findings: list[AuditFinding] = []
    findings.extend(_check_batch_backfill(events, window_seconds=backfill_window_s))
    findings.extend(_check_launch_lint_skipped(events, round_list, require_launch_lint=require_launch_lint))
    findings.extend(_check_proxy_only_stuck(events, round_list))
    findings.extend(_check_serial_dice_roll(events, round_list))
    findings.extend(_check_unused_parallel_dies(events, round_list, idle_dies=idle_dies, min_unit_dies=min_unit_dies))
    findings.extend(_check_paper_only_citation(events, round_list, verify_artifact_exists=verify_artifact_exists))
    findings.extend(_check_warmup_artifact_unverified(events, round_list))
    findings.extend(_check_confounded_multi_var_change(events, round_list))

    traps = [f.trap_id for f in findings]
    directives = [f.action_required for f in findings]
    return {
        "ok": len(findings) == 0,
        "verdict": "SELF_AUDIT_PASS" if not findings else "SELF_AUDIT_TRAPS_TRIGGERED",
        "trap_count": len(findings),
        "traps_triggered": traps,
        "action_directives": directives,
        "findings": [f.to_dict() for f in findings],
        "summary": {
            "total_events": len(events),
            "total_rounds_analyzed": len(round_list),
            "distinct_rounds_logged": len({str(e.get("round", "")).strip() for e in events if e.get("round")}),
            "rounds_source": rounds_source,
        },
    }


def render_self_audit_markdown(audit_result: dict[str, Any]) -> str:
    lines = [
        f"## Tool Adoption Self-Audit: `{audit_result['verdict']}`",
        "",
        f"- Events audited: `{audit_result['summary']['total_events']}`",
        f"- Rounds analyzed: `{audit_result['summary']['total_rounds_analyzed']}` "
        f"(logged distinct rounds: `{audit_result['summary']['distinct_rounds_logged']}`, "
        f"source: `{audit_result['summary'].get('rounds_source', 'rounds_json')}`)",
        f"- Traps triggered: `{audit_result['trap_count']}`",
    ]
    if audit_result["findings"]:
        lines.append("")
        lines.append("### Triggered Traps")
        for f in audit_result["findings"]:
            lines.append(f"- **[{f['trap_id']}]** {f['message']}")
            lines.append(f"  - Directive: `{f['action_required']}`")
    else:
        lines.append("")
        lines.append("All 8 mechanical self-audit gates passed with 0 traps triggered.")
    return "\n".join(lines) + "\n"


def evaluate_phase_gate(
    *,
    phase: str,
    events: list[dict[str, Any]],
    rounds: list[dict[str, Any]] | None = None,
    elapsed_min: float = 0.0,
    idle_dies: int = 0,
    min_unit_dies: int = 0,
    backfill_window_s: float = 3.0,
    verify_artifact_exists: bool = False,
) -> dict[str, Any]:
    """Evaluate mid-race 3-stage process gate (G1 Baseline/Diag, G2 Engine/Source, G3 Pre-Submit Steady)."""
    norm_phase = str(phase or "").strip().upper()
    if norm_phase not in ("G1", "G2", "G3"):
        raise ValueError(f"Unsupported phase '{phase}'; expected G1, G2, or G3")

    passed_tools = {
        str(ev.get("tool", "")).strip()
        for ev in events
        if int(ev.get("exit_code", -1)) == 0
    }
    round_list = list(rounds) if rounds else []
    checks: dict[str, bool] = {}
    missing: list[str] = []
    audit_snapshot: dict[str, Any] | None = None

    if norm_phase == "G1":
        has_lint = "launch_lint" in passed_tools
        has_diag = bool(passed_tools & DIAGNOSIS_TOOLS)
        has_conf = "confidence_precheck" in passed_tools
        checks = {
            "launch_lint_passed": has_lint,
            "diagnosis_passed": has_diag,
            "confidence_precheck_passed": has_conf,
        }
        if not has_lint:
            missing.append("Run and pass `launch_lint` (exit_code=0) before booting.")
        if not has_diag:
            missing.append("Run and pass `online_npu_profile_diagnose` or `rsi_diagnose_and_prescribe` (exit_code=0).")
        if not has_conf:
            missing.append("Run and pass `confidence_precheck` (exit_code=0) to establish noise floor.")
    elif norm_phase == "G2":
        has_source_tool = bool(passed_tools & ENGINE_SOURCE_TOOLS)
        has_event_source = any(
            int(ev.get("engine_loc_changed") or 0) > 0 or bool(ev.get("source_level_verified"))
            for ev in events
        )
        has_round_source = any(
            int(r.get("engine_loc_changed") or 0) > 0 or bool(r.get("source_level_verified"))
            for r in round_list
        )
        has_engine_breakthrough = has_source_tool or has_event_source or has_round_source
        checks = {
            "engine_or_source_tool_passed": has_source_tool,
            "source_level_change_recorded": has_event_source or has_round_source,
            "non_proxy_hypothesis_verified": has_engine_breakthrough,
        }
        if not has_engine_breakthrough:
            missing.append(
                "Record >=1 real engine/source hypothesis check (`overlay_source_tree`, "
                "`source_hotspot_locator`, `fast_ablation_runner`, or `engine_loc_changed > 0`) "
                "instead of proxy/param-only iterations."
            )
    else:  # G3
        has_steady_tool = bool(passed_tools & STEADY_STATE_TOOLS)
        has_steady_flag = any(
            bool(r.get("steady_state_verified")) or bool(r.get("warmup_discarded"))
            for r in round_list
        ) or any(
            bool(ev.get("steady_state_verified")) or bool(ev.get("warmup_discarded"))
            for ev in events
        )
        audit_snapshot = run_self_audit(
            events=events,
            rounds=rounds,
            idle_dies=idle_dies,
            min_unit_dies=min_unit_dies,
            backfill_window_s=backfill_window_s,
            require_launch_lint=True,
            verify_artifact_exists=verify_artifact_exists,
        )
        severe_traps = [
            f["trap_id"]
            for f in audit_snapshot["findings"]
            if str(f.get("severity", "error")).lower() in ("error", "high")
        ]
        steady_ok = has_steady_tool or has_steady_flag
        no_severe_traps = len(severe_traps) == 0
        checks = {
            "steady_state_verified": steady_ok,
            "no_unresolved_severe_traps": no_severe_traps,
        }
        if not steady_ok:
            missing.append("Pass steady-state verification (`warmup_gate` or `fast_ablation_runner` exit_code=0).")
        if severe_traps:
            missing.append(f"Resolve severe self-audit trap(s): {', '.join(severe_traps)}.")

    passed = len(missing) == 0
    return {
        "ok": passed,
        "phase": norm_phase,
        "verdict": f"PHASE_GATE_{norm_phase}_PASS" if passed else f"PHASE_GATE_{norm_phase}_BLOCKED",
        "elapsed_min": round(float(elapsed_min), 2),
        "checks": checks,
        "missing": missing,
        "passed_tools": sorted(passed_tools),
        "self_audit": audit_snapshot,
    }


def render_phase_gate_markdown(result: dict[str, Any]) -> str:
    lines = [
        f"## Phase Gate `{result['phase']}`: `{result['verdict']}`",
        "",
        f"- Elapsed: `{result['elapsed_min']} min`",
        f"- Passed tools: `{', '.join(result['passed_tools']) or 'none'}`",
        "",
        "### Checks",
    ]
    for k, v in result["checks"].items():
        lines.append(f"- `{k}`: `{'PASS' if v else 'FAIL'}`")
    if result["missing"]:
        lines.append("")
        lines.append("### Missing Requirements")
        for m in result["missing"]:
            lines.append(f"- {m}")
    return "\n".join(lines) + "\n"


def build_adoption_report(
    *,
    audit_log: str | Path = DEFAULT_AUDIT_LOG,
    friction_log: str | Path = DEFAULT_FRICTION_LOG,
    rounds: list[dict[str, Any]] | None = None,
    idle_dies: int = 0,
    min_unit_dies: int = 0,
    backfill_window_s: float = 3.0,
    require_launch_lint: bool = True,
    verify_artifact_exists: bool = False,
) -> dict[str, Any]:
    """Aggregate tool adoption rate, self-audit traps, and tool friction feedback."""
    events = load_jsonl(audit_log)
    frictions = load_jsonl(friction_log)
    audit = run_self_audit(
        events=events,
        rounds=rounds,
        idle_dies=idle_dies,
        min_unit_dies=min_unit_dies,
        backfill_window_s=backfill_window_s,
        require_launch_lint=require_launch_lint,
        verify_artifact_exists=verify_artifact_exists,
    )
    per_tool: dict[str, dict[str, Any]] = {}
    for t in CORE_TRACKED_TOOLS:
        t_events = [e for e in events if e.get("tool") == t]
        pass_cnt = sum(1 for e in t_events if int(e.get("exit_code", -1)) == 0)
        per_tool[t] = {
            "invocations": len(t_events),
            "passed": pass_cnt,
            "failed": len(t_events) - pass_cnt,
            "adopted": len(t_events) > 0,
        }
    aux_per_tool: dict[str, dict[str, Any]] = {}
    for t in AUXILIARY_TOOLS:
        t_events = [e for e in events if e.get("tool") == t]
        if t_events:
            pass_cnt = sum(1 for e in t_events if int(e.get("exit_code", -1)) == 0)
            aux_per_tool[t] = {
                "invocations": len(t_events),
                "passed": pass_cnt,
                "failed": len(t_events) - pass_cnt,
            }
    adopted_tools = [t for t, stat in per_tool.items() if stat["adopted"]]
    adoption_rate = round(len(adopted_tools) / len(CORE_TRACKED_TOOLS), 4) if CORE_TRACKED_TOOLS else 0.0
    friction_by_tool: dict[str, int] = {}
    friction_by_severity: dict[str, int] = {}
    for fr in frictions:
        tk = str(fr.get("tool", "unknown")).strip() or "unknown"
        friction_by_tool[tk] = friction_by_tool.get(tk, 0) + 1
        sv = str(fr.get("severity", "medium")).strip().lower() or "medium"
        friction_by_severity[sv] = friction_by_severity.get(sv, 0) + 1

    return {
        "adoption": {
            "adopted_tool_count": len(adopted_tools),
            "total_tracked_tools": len(CORE_TRACKED_TOOLS),
            "adoption_rate": adoption_rate,
            "adopted_tools": adopted_tools,
            "unused_tools": [t for t in CORE_TRACKED_TOOLS if t not in adopted_tools],
            "per_tool": per_tool,
            "auxiliary_per_tool": aux_per_tool,
        },
        "self_audit": audit,
        "friction": {
            "total_entries": len(frictions),
            "by_tool": friction_by_tool,
            "by_severity": friction_by_severity,
            "entries": frictions,
        },
    }


def render_report_markdown(report: dict[str, Any]) -> str:
    ad = report["adoption"]
    au = report["self_audit"]
    fr = report["friction"]
    pct = ad["adoption_rate"] * 100.0
    lines = [
        "# Tool Adoption × Self-Audit Traps × Tool Friction Report",
        "",
        f"- **Tool Adoption Rate**: `{ad['adopted_tool_count']}/{ad['total_tracked_tools']}` (`{pct:.1f}%`)",
        f"- **Self-Audit Verdict**: `{au['verdict']}` (traps: `{au['trap_count']}`)",
        f"- **Friction Entries**: `{fr['total_entries']}`",
        "",
        "## 1. Per-Tool Adoption",
        "| Tool | Invocations | Passed | Failed | Adopted |",
        "|---|---:|---:|---:|---|",
    ]
    for t in CORE_TRACKED_TOOLS:
        s = ad["per_tool"][t]
        lines.append(f"| `{t}` | {s['invocations']} | {s['passed']} | {s['failed']} | {'YES' if s['adopted'] else 'NO'} |")
    if ad.get("auxiliary_per_tool"):
        lines.append("")
        lines.append("### Auxiliary Tool Invocations")
        for t, s in sorted(ad["auxiliary_per_tool"].items()):
            lines.append(f"- `{t}`: {s['invocations']} run(s) ({s['passed']} passed, {s['failed']} failed)")
    lines.append("")
    lines.append(render_self_audit_markdown(au).rstrip())
    lines.append("")
    lines.append("## 3. Tool Friction Feedback")
    if fr["entries"]:
        for idx, item in enumerate(fr["entries"], 1):
            rnd_tag = f" ({item['round']})" if item.get("round") else ""
            sev_tag = f"[{item.get('severity', 'medium')}] "
            wa_part = f" | Workaround: {item['workaround']}" if item.get("workaround") else ""
            lines.append(
                f"{idx}. {sev_tag}**`{item['tool']}`{rnd_tag}** — Symptom: {item['symptom']} | "
                f"Blocker: {item['blocker']}{wa_part} | Suggested Fix: {item['suggested_fix']}"
            )
    else:
        lines.append("- No tool friction entries recorded.")
    return "\n".join(lines) + "\n"


def _load_rounds_json(path: str | None) -> list[dict[str, Any]]:
    if not path:
        return []
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    if isinstance(raw, list):
        return raw
    if isinstance(raw, dict) and isinstance(raw.get("rounds"), list):
        return raw["rounds"]
    raise ValueError("--rounds-json must contain a JSON list or an object with a 'rounds' list")


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Tool adoption monitor, mechanical self-audit gate, and friction logger.")
    sub = ap.add_subparsers(dest="subcommand", required=True)

    p_ev = sub.add_parser("log-event", help="Append one real tool invocation to the audit JSONL log.")
    p_ev.add_argument("--audit-log", default=DEFAULT_AUDIT_LOG)
    p_ev.add_argument("--round", required=True, dest="round_id")
    p_ev.add_argument("--tool", required=True, choices=ALLOWED_TOOLS)
    p_ev.add_argument("--exit-code", required=True, type=int)
    p_ev.add_argument("--artifact-path", default="")
    p_ev.add_argument("--action-taken", default="")
    p_ev.add_argument("--launch-batch", "--boot-id", default="", dest="launch_batch")
    p_ev.add_argument("--timestamp-utc", default=None)

    p_au = sub.add_parser("self-audit", help="Run 6 mechanical self-audit trap checks (JSON + Markdown).")
    p_au.add_argument("--audit-log", default=DEFAULT_AUDIT_LOG)
    p_au.add_argument("--rounds-json", default=None)
    p_au.add_argument("--idle-dies", type=int, default=0)
    p_au.add_argument("--min-unit-dies", type=int, default=0)
    p_au.add_argument("--backfill-window-s", type=float, default=3.0)
    p_au.add_argument("--no-require-launch-lint", action="store_true")
    p_au.add_argument("--verify-artifact-exists", action="store_true")
    p_au.add_argument("--json", action="store_true", dest="as_json")
    p_au.add_argument("--out-json", default=None)
    p_au.add_argument("--out-md", default=None)

    p_fr = sub.add_parser("log-friction", help="Append a tool usability friction record to the friction JSONL log.")
    p_fr.add_argument("--friction-log", default=DEFAULT_FRICTION_LOG)
    p_fr.add_argument(
        "--tool",
        required=True,
        help=f"Tool name (known: {', '.join(ALLOWED_TOOLS)}; custom names also accepted).",
    )
    p_fr.add_argument("--symptom", required=True)
    p_fr.add_argument("--blocker", default="")
    p_fr.add_argument("--suggested-fix", default="")
    p_fr.add_argument("--workaround", default="")
    p_fr.add_argument("--severity", default="medium", choices=("high", "medium", "low", "P0", "P1", "P2"))
    p_fr.add_argument("--round", default="", dest="round_id")
    p_fr.add_argument("--timestamp-utc", default=None)

    p_rp = sub.add_parser("report", help="Generate Tool Adoption x Traps x Friction briefing (Markdown + JSON).")
    p_rp.add_argument("--audit-log", default=DEFAULT_AUDIT_LOG)
    p_rp.add_argument("--friction-log", default=DEFAULT_FRICTION_LOG)
    p_rp.add_argument("--rounds-json", default=None)
    p_rp.add_argument("--idle-dies", type=int, default=0)
    p_rp.add_argument("--min-unit-dies", type=int, default=0)
    p_rp.add_argument("--backfill-window-s", type=float, default=3.0)
    p_rp.add_argument("--no-require-launch-lint", action="store_true")
    p_rp.add_argument("--verify-artifact-exists", action="store_true")
    p_rp.add_argument("--json", action="store_true", dest="as_json")
    p_rp.add_argument("--out-json", default=None)
    p_rp.add_argument("--out-md", default=None)

    p_pg = sub.add_parser("phase-gate", help="Evaluate mid-race 3-stage process gate (G1/G2/G3).")
    p_pg.add_argument("--phase", required=True, choices=("G1", "G2", "G3", "g1", "g2", "g3"))
    p_pg.add_argument("--log", "--audit-log", default=DEFAULT_AUDIT_LOG, dest="audit_log")
    p_pg.add_argument("--rounds-json", default=None)
    p_pg.add_argument("--elapsed-min", type=float, default=0.0)
    p_pg.add_argument("--idle-dies", type=int, default=0)
    p_pg.add_argument("--min-unit-dies", type=int, default=0)
    p_pg.add_argument("--backfill-window-s", type=float, default=3.0)
    p_pg.add_argument("--verify-artifact-exists", action="store_true")
    p_pg.add_argument("--json", action="store_true", dest="as_json")
    p_pg.add_argument("--out-json", default=None)
    p_pg.add_argument("--out-md", default=None)
    return ap


def _main_impl(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.subcommand == "log-event":
        rec = log_event(
            audit_log=args.audit_log, round_id=args.round_id, tool=args.tool,
            exit_code=args.exit_code, artifact_path=args.artifact_path,
            action_taken=args.action_taken, launch_batch=args.launch_batch,
            timestamp_utc=args.timestamp_utc,
        )
        print(json.dumps(rec, ensure_ascii=False))
        return 0
    if args.subcommand == "log-friction":
        rec = log_friction(
            friction_log=args.friction_log, tool=args.tool, symptom=args.symptom,
            blocker=args.blocker, suggested_fix=args.suggested_fix,
            workaround=args.workaround, severity=args.severity,
            round_id=args.round_id, timestamp_utc=args.timestamp_utc,
        )
        print(json.dumps(rec, ensure_ascii=False))
        return 0
    if args.subcommand == "self-audit":
        events = load_jsonl(args.audit_log)
        rounds = _load_rounds_json(args.rounds_json)
        res = run_self_audit(
            events=events, rounds=rounds, idle_dies=args.idle_dies,
            min_unit_dies=args.min_unit_dies, backfill_window_s=args.backfill_window_s,
            require_launch_lint=not args.no_require_launch_lint,
            verify_artifact_exists=args.verify_artifact_exists,
        )
        md = render_self_audit_markdown(res)
        if args.out_json:
            Path(args.out_json).write_text(json.dumps(res, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        if args.out_md:
            Path(args.out_md).write_text(md, encoding="utf-8")
        print(json.dumps(res, ensure_ascii=False, indent=2) if args.as_json else md)
        return 0 if res["ok"] else 1
    if args.subcommand == "report":
        rounds = _load_rounds_json(args.rounds_json)
        rep = build_adoption_report(
            audit_log=args.audit_log, friction_log=args.friction_log, rounds=rounds,
            idle_dies=args.idle_dies, min_unit_dies=args.min_unit_dies,
            backfill_window_s=args.backfill_window_s,
            require_launch_lint=not args.no_require_launch_lint,
            verify_artifact_exists=args.verify_artifact_exists,
        )
        md = render_report_markdown(rep)
        if args.out_json:
            Path(args.out_json).write_text(json.dumps(rep, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        if args.out_md:
            Path(args.out_md).write_text(md, encoding="utf-8")
        print(json.dumps(rep, ensure_ascii=False, indent=2) if args.as_json else md)
        return 0
    if args.subcommand == "phase-gate":
        events = load_jsonl(args.audit_log)
        rounds = _load_rounds_json(args.rounds_json)
        res = evaluate_phase_gate(
            phase=args.phase,
            events=events,
            rounds=rounds,
            elapsed_min=args.elapsed_min,
            idle_dies=args.idle_dies,
            min_unit_dies=args.min_unit_dies,
            backfill_window_s=args.backfill_window_s,
            verify_artifact_exists=args.verify_artifact_exists,
        )
        md = render_phase_gate_markdown(res)
        if args.out_json:
            Path(args.out_json).write_text(json.dumps(res, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        if args.out_md:
            Path(args.out_md).write_text(md, encoding="utf-8")
        print(json.dumps(res, ensure_ascii=False, indent=2) if args.as_json else md)
        return 0 if res["ok"] else 1
    return 2


def main(argv: list[str] | None = None) -> int:
    if os.environ.get("INFER_RSI_PROFILE_LOG", "").strip().lower() not in {"0", "off", "false", "none"}:
        try:
            from infer_rsi.ops.tool_kb_profiler import profile_cli_main
            return profile_cli_main("tool_adoption_audit", _main_impl, argv)
        except ImportError:
            pass
    return _main_impl(argv)


if __name__ == "__main__":
    raise SystemExit(main())
