# SPDX-License-Identifier: Apache-2.0
"""Mechanical self-audit scanner for Dual-Loop Infinite RSI (`infer-rsi audit run`).

Automates the ~70% objectively verifiable audit checks so human/agent attention focuses
on the ~30% architectural and research-direction decisions:
  1. Scorecard scientific rigor (0 errors, v2.1 isolation, confidence, MME accuracy veto,
     instance continuity per InferRSI#1876, protected-subset regression per InferRSI#1888).
  2. Intel & RFC comment-delta freshness (catches active RFC comment evolution).
  3. Repo & script-registry hygiene (blocks stray ad-hoc launch/tmp scripts).
  4. Dual-loop outer-audit auto-trigger evaluation.
"""
from __future__ import annotations

import datetime as dt
import json
import re
from pathlib import Path
from typing import Any

MME_HARD_GATE = 2120.64  # <= 3.0% drop vs frozen G0 Pure Stock mean 2186.23
PROTECTED_SLA_REGRESSION_PTS = 5.0


def _finding(severity: str, code: str, title: str, detail: str) -> dict[str, str]:
    return {"severity": severity, "code": code, "title": title, "detail": detail}


def _load_scorecard_js(path: Path) -> dict[str, Any]:
    txt = path.read_text(encoding="utf-8")
    m = re.search(r"window\.SCORECARD_DATA\s*=\s*(\{.*\})\s*;?", txt, re.S)
    if not m:
        return json.loads(txt)
    return json.loads(m.group(1))


def audit_scorecard_payload(payload: dict[str, Any], label: str = "scorecard") -> list[dict[str, str]]:
    """Audit a CC-Bench v2/v2.1 leaderboard or standalone scorecard JSON."""
    findings: list[dict[str, str]] = []
    loads = payload.get("loads")
    boards = loads.items() if isinstance(loads, dict) and loads else [(label, payload)]
    for bkey, board in boards:
        entries = board.get("entries") if isinstance(board, dict) else None
        if not isinstance(entries, list):
            entries = [board] if isinstance(board, dict) and "subdatasets" in board else []
        low_conf_ids: list[str] = []
        for e in entries:
            eid = str(e.get("entry_id") or e.get("stage_id") or bkey)
            errs = int(e.get("total_errors") or 0)
            if errs > 0:
                findings.append(_finding("must_fix", "NONZERO_ERRORS", f"{eid}: {errs} request error(s)", f"Board {bkey} fails hard 0-error gate."))
            mme = e.get("mme_score")
            if mme is not None and float(mme) < MME_HARD_GATE:
                findings.append(_finding("must_fix", "ACCURACY_GATE_VETO", f"{eid}: MME {float(mme):.2f} < {MME_HARD_GATE}", "Accuracy hard veto: entry cannot be ranked."))
            if e.get("instance_continuity") is False or int(e.get("engine_restarts") or 0) > 0:
                findings.append(_finding("must_fix", "INSTANCE_CONTINUITY_BROKEN", f"{eid}: engine restart detected", "Fails InferRSI#1876 single-incarnation continuity requirement."))
            if str(e.get("confidence", "")).lower() == "low":
                low_conf_ids.append(eid)
        if low_conf_ids:
            findings.append(_finding(
                "should_fix", "LOW_CONFIDENCE_BOARD", f"Board '{bkey}' has {len(low_conf_ids)} low-confidence arm(s)",
                f"Re-measure on CC-Bench v2.1 per-round cold isolation ({', '.join(low_conf_ids[:4])}).",
            ))
        # Protected-subset regression check (InferRSI#1888): leader vs runner-up.
        if len(entries) >= 2:
            leader, runner = entries[0], entries[1]
            r_subs = {s["sub_id"]: s for s in runner.get("subdatasets", []) if isinstance(s, dict) and "sub_id" in s}
            for ls in leader.get("subdatasets", []):
                sid = ls.get("sub_id")
                rs = r_subs.get(sid)
                if not rs:
                    continue
                l_sla = float(ls.get("dimensions", {}).get("sla", 0.0))
                r_sla = float(rs.get("dimensions", {}).get("sla", 0.0))
                if (r_sla - l_sla) > PROTECTED_SLA_REGRESSION_PTS:
                    findings.append(_finding(
                        "should_fix", "PROTECTED_SUBSET_REGRESSION",
                        f"Board '{bkey}' leader regresses '{sid}' SLA by -{r_sla - l_sla:.1f} pts",
                        f"{leader.get('entry_id')} ({l_sla:.1f}%) vs {runner.get('entry_id')} ({r_sla:.1f}%): investigate before claiming Pareto dominance (InferRSI#1888).",
                    ))
    return findings


def audit_intel_digest(digest_path: Path, max_age_hours: float = 6.0) -> tuple[list[dict[str, str]], int]:
    """Check intel digest freshness and count unread RFC comment deltas."""
    findings: list[dict[str, str]] = []
    if not digest_path.is_file():
        return [_finding("should_fix", "INTEL_DIGEST_MISSING", "Intel digest not found", str(digest_path))], 0
    mtime = dt.datetime.fromtimestamp(digest_path.stat().st_mtime, tz=dt.timezone.utc)
    age_h = (dt.datetime.now(dt.timezone.utc) - mtime).total_seconds() / 3600.0
    if age_h > max_age_hours:
        findings.append(_finding("should_fix", "INTEL_STALE", f"Intel digest stale ({age_h:.1f}h > {max_age_hours:.0f}h)", "Run sync_intel sync && prune."))
    txt = digest_path.read_text(encoding="utf-8", errors="ignore")
    rfc_deltas = len(re.findall(r"\[\+\d+\s+new comments\]|\[UPDATED\]", txt))
    if rfc_deltas > 0:
        findings.append(_finding("nice_to_have", "RFC_COMMENT_DELTAS", f"{rfc_deltas} RFC update(s) with new comments", "Review new upstream RFC comments for roadmap/gate adoption."))
    return findings, rfc_deltas


def audit_repo_hygiene(repo_root: Path) -> list[dict[str, str]]:
    """Verify SCRIPT_REGISTRY presence and absence of stray ad-hoc scripts."""
    findings: list[dict[str, str]] = []
    reg = repo_root / "infer_rsi" / "ops" / "SCRIPT_REGISTRY.json"
    if not reg.is_file():
        findings.append(_finding("must_fix", "SCRIPT_REGISTRY_MISSING", "SCRIPT_REGISTRY.json missing", str(reg)))
    stray = [p.name for p in repo_root.iterdir() if p.is_file() and re.match(r"^(launch_|tmp_).*\.(sh|py)$", p.name)]
    if stray:
        findings.append(_finding("must_fix", "AD_HOC_SCRIPTS_FOUND", f"Stray ad-hoc script(s) at repo root: {', '.join(sorted(stray))}", "Register under infer_rsi/ or delete."))
    return findings


def evaluate_auto_trigger(
    findings: list[dict[str, str]],
    *,
    stalled_rounds: int = 0,
    hours_since_last_audit: float = 0.0,
    rfc_delta_count: int = 0,
) -> dict[str, Any]:
    """Determine whether the Outer Meta-Audit Loop should trigger automatically."""
    must_n = sum(1 for f in findings if f["severity"] == "must_fix")
    should_n = sum(1 for f in findings if f["severity"] == "should_fix")
    reasons: list[str] = []
    if must_n > 0:
        reasons.append(f"{must_n} must_fix gate violation(s)")
    if stalled_rounds >= 3:
        reasons.append(f"inner loop stalled for {stalled_rounds} consecutive rounds (<1% Pareto gain)")
    if hours_since_last_audit >= 48.0:
        reasons.append(f"{hours_since_last_audit:.1f}h elapsed since last outer audit (>=48h)")
    if rfc_delta_count > 0:
        reasons.append(f"{rfc_delta_count} upstream RFC comment delta(s) require synthesis")
    trigger = bool(reasons)
    return {
        "trigger_outer_audit": trigger,
        "recommended_action": "run_outer_audit_and_pivot" if trigger else "continue_inner_loop",
        "must_fix": must_n,
        "should_fix": should_n,
        "reasons": reasons,
    }


def run_mechanical_audit(
    repo_root: Path,
    *,
    scorecard_path: Path | None = None,
    digest_path: Path | None = None,
    stalled_rounds: int = 0,
    hours_since_last_audit: float = 0.0,
) -> dict[str, Any]:
    """Run all deterministic mechanical audit checks and return structured JSON."""
    findings: list[dict[str, str]] = []
    findings.extend(audit_repo_hygiene(repo_root))
    sc_path = scorecard_path or (repo_root / "docs" / "series" / "scorecard_data.js")
    if sc_path.is_file():
        findings.extend(audit_scorecard_payload(_load_scorecard_js(sc_path), label=sc_path.stem))
    d_path = digest_path or (repo_root / ".local_private" / "intel_state" / "intel_digest_latest.md")
    intel_findings, rfc_deltas = audit_intel_digest(d_path)
    findings.extend(intel_findings)
    trigger = evaluate_auto_trigger(
        findings,
        stalled_rounds=stalled_rounds,
        hours_since_last_audit=hours_since_last_audit,
        rfc_delta_count=rfc_deltas,
    )
    return {
        "schema_version": "1.0.0",
        "generated_at_utc": dt.datetime.now(dt.timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z"),
        "repo_root": str(repo_root),
        "summary": trigger,
        "findings": findings,
    }
