#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Profiler-Grade Tool x Knowledge-Base Telemetry & Anti-Rot Evolution Engine.

Provides zero-overhead opt-in instrumentation for CLI tools and knowledge-base
accesses, plus a 4-quadrant diagnostic engine distinguishing tool defects from
model/gate gaps, tool rot, and graduated scaffolds:

  1. ``TOOL_CEILING_FIX_NOW`` (P0): Cross-model failure rate >= threshold or
     repeated identical error class -> fix the tool itself immediately.
  2. ``MODEL_OR_GATE_GAP`` (P1): Stronger model achieves high adoption and
     conversion while comparison model skips or misuses the tool -> lower
     friction / add pre-flight gate; persistent gap at 100% adoption isolates
     true model ceiling.
  3. ``TOOL_ROT_CANDIDATE`` (P2): Registered active tool has 0 invocations
     across a sufficient sample window -> simplify, merge, or retire.
  4. ``MODEL_OUTGREW_TOOL`` (P2): Higher-performing model bypasses the tool
     with superior outcomes -> mark scaffold as graduated / retire candidate.

Zero third-party dependencies (100% Python stdlib); safe for standalone runs.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import time
from typing import Any, Callable, Sequence
import uuid

try:
    import fcntl
except ImportError:  # pragma: no cover - non-POSIX fallback
    fcntl = None  # type: ignore[assignment]

SCHEMA_VERSION = "tool_kb_profile_v1"
LEDGER_SCHEMA_VERSION = "tool_kb_evolution_ledger_v1"

ENV_PROFILE_LOG = "INFER_RSI_PROFILE_LOG"
ENV_ACTOR_MODEL = "INFER_RSI_ACTOR_MODEL"
ENV_ACTOR_ROLE = "INFER_RSI_ACTOR_ROLE"
ENV_TRACK = "INFER_RSI_TRACK"

_POSITIVE_OUTCOMES: frozenset[str] = frozenset({
    "ok", "pass", "passed", "promoted", "improved", "win", "cited", "applied", "success", "gate_reject",
})
_NEGATIVE_OUTCOMES: frozenset[str] = frozenset({
    "fail", "failed", "error", "rejected", "no_gain", "timeout", "blocked", "misuse",
})
_GATE_LINT_TOOLS: frozenset[str] = frozenset({
    "launch_lint", "verify_submission", "tool_adoption_audit", "confidence_precheck",
    "fast_ablation_runner", "warmup_gate", "self_audit",
})
_ARTIFACT_FLAGS: frozenset[str] = frozenset({
    "--out", "--out-json", "--out-md", "--output", "--output-json",
})
_ERROR_LINE_RE = re.compile(r"\b([A-Z][A-Za-z0-9_]*(?:Error|Exception|Warning))\b")


_DISABLED_PROFILE_VALUES: frozenset[str] = frozenset({"0", "off", "false", "none"})


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def _in_test_runner() -> bool:
    return (
        "unittest" in sys.modules
        or "pytest" in sys.modules
        or bool(os.environ.get("PYTEST_CURRENT_TEST"))
    )


def _resolve_log_path(log_path: str | Path | None = None) -> Path | None:
    if log_path is not None:
        raw_explicit = str(log_path).strip()
        if not raw_explicit or raw_explicit.lower() in _DISABLED_PROFILE_VALUES:
            return None
        return Path(raw_explicit).expanduser()
    if ENV_PROFILE_LOG in os.environ:
        raw = os.environ.get(ENV_PROFILE_LOG, "").strip()
        if not raw or raw.lower() in _DISABLED_PROFILE_VALUES:
            return None
        return Path(raw).expanduser()
    if _in_test_runner():
        return None
    default_state = Path(__file__).resolve().parents[2] / ".local_private" / "state"
    if default_state.is_dir():
        return default_state / "tool_kb_profile.jsonl"
    return None


def discover_profile_logs(repo_root: str | Path) -> list[Path]:
    """Discover deduplicated profile JSONL logs across state/ and results/ (excluding scratch/)."""
    root = Path(repo_root).expanduser()
    found: list[Path] = []
    seen: set[Path] = set()
    candidates: list[Path] = []
    state_dir = root / ".local_private" / "state"
    if state_dir.is_dir():
        candidates.extend(sorted(state_dir.glob("tool_kb_profile*.jsonl")))
    results_dir = root / ".local_private" / "results"
    if results_dir.is_dir():
        candidates.extend(sorted(results_dir.rglob("tool_kb_profile*.jsonl")))
    for p in candidates:
        if not p.is_file():
            continue
        rp = p.resolve()
        if ".local_private/scratch/" in rp.as_posix():
            continue
        if rp not in seen:
            seen.add(rp)
            found.append(p)
    return found


def _args_fingerprint(argv: Sequence[str] | None) -> str:
    if not argv:
        return "empty"
    tokens: list[str] = []
    for tok in argv:
        s = str(tok)
        if s.startswith("-"):
            tokens.append(s.split("=", 1)[0])
        elif "/" in s or "\\" in s:
            tokens.append("<path>")
        elif len(s) > 48:
            tokens.append("<long>")
        else:
            tokens.append(s)
    digest = hashlib.sha256("\x1f".join(tokens).encode("utf-8")).hexdigest()
    return digest[:12]


def _infer_subcommand_and_artifact(argv: Sequence[str] | None) -> tuple[str, str]:
    subcommand = ""
    artifact = ""
    items = list(argv or ())
    i = 0
    while i < len(items):
        tok = str(items[i])
        if tok in _ARTIFACT_FLAGS and i + 1 < len(items):
            artifact = str(items[i + 1])
            i += 2
            continue
        if "=" in tok:
            k, v = tok.split("=", 1)
            if k in _ARTIFACT_FLAGS and v:
                artifact = v
            i += 1
            continue
        if not subcommand and not tok.startswith("-"):
            subcommand = tok
        i += 1
    return subcommand, artifact


def _classify_stderr_error(stderr_text: str, exit_code: int) -> str:
    if exit_code == 0:
        return ""
    for line in reversed(stderr_text.splitlines()):
        m = _ERROR_LINE_RE.search(line)
        if m:
            return m.group(1)
    if "usage:" in stderr_text.lower() or "unrecognized arguments" in stderr_text.lower():
        return "ArgParseError"
    return f"exit_{exit_code}"


def _append_jsonl_locked(path: Path, record: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n"
    with path.open("a", encoding="utf-8") as fh:
        if fcntl is not None:
            fcntl.flock(fh.fileno(), fcntl.LOCK_EX)
        try:
            fh.write(line)
            fh.flush()
        finally:
            if fcntl is not None:
                fcntl.flock(fh.fileno(), fcntl.LOCK_UN)


def _percentile(values: Sequence[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(float(v) for v in values)
    if len(ordered) == 1:
        return round(ordered[0], 3)
    rank = (pct / 100.0) * (len(ordered) - 1)
    lo = int(math.floor(rank))
    hi = min(len(ordered) - 1, int(math.ceil(rank)))
    if lo == hi:
        return round(ordered[lo], 3)
    val = ordered[lo] + (ordered[hi] - ordered[lo]) * (rank - lo)
    return round(val, 3)


def _is_positive_outcome(record: dict[str, Any]) -> bool:
    tag = str(record.get("outcome_tag") or "").strip().lower()
    if tag in _POSITIVE_OUTCOMES:
        return True
    if tag in _NEGATIVE_OUTCOMES:
        return False
    return int(record.get("exit_code", 0)) == 0


def _is_tool_defect_record(record: dict[str, Any]) -> bool:
    """Distinguish real tool crashes/CLI-usage errors from expected gate/linter rejections."""
    otag = str(record.get("outcome_tag") or "").strip().lower()
    if otag == "gate_reject":
        return False
    tname = str(record.get("tool_name") or "").strip()
    rc = int(record.get("exit_code", 0))
    ec = str(record.get("error_class") or "").strip()
    if tname in _GATE_LINT_TOOLS and rc in (1, 2) and ec in ("", "exit_1", "exit_2", "gate_reject_1", "gate_reject_2"):
        return False
    return rc != 0 or bool(ec)


def record_tool_trace(
    tool_name: str,
    *,
    subcommand: str = "",
    kb_docs: Sequence[str] = (),
    duration_ms: float = 0.0,
    exit_code: int = 0,
    error_class: str = "",
    args_fingerprint: str = "",
    artifact_out: str = "",
    outcome_tag: str = "",
    actor_model: str | None = None,
    actor_role: str | None = None,
    track: str | None = None,
    trace_id: str | None = None,
    ts_utc: str | None = None,
    event_type: str = "tool",
    log_path: str | Path | None = None,
) -> dict[str, Any] | None:
    """Append a single ``tool_kb_profile_v1`` record if profiling is enabled."""
    target = _resolve_log_path(log_path)
    if target is None:
        return None
    clean_docs = [str(d).strip() for d in kb_docs if str(d).strip()]
    rec: dict[str, Any] = {
        "schema": SCHEMA_VERSION,
        "event_type": event_type,
        "trace_id": trace_id or uuid.uuid4().hex[:16],
        "ts_utc": ts_utc or _utc_now_iso(),
        "actor_model": (actor_model if actor_model is not None else os.environ.get(ENV_ACTOR_MODEL, "unknown")) or "unknown",
        "actor_role": (actor_role if actor_role is not None else os.environ.get(ENV_ACTOR_ROLE, "agent")) or "agent",
        "track": (track if track is not None else os.environ.get(ENV_TRACK, "default")) or "default",
        "tool_name": str(tool_name).strip(),
        "subcommand": str(subcommand).strip(),
        "kb_docs": clean_docs,
        "duration_ms": round(max(0.0, float(duration_ms)), 3),
        "exit_code": int(exit_code),
        "error_class": str(error_class).strip(),
        "args_fingerprint": str(args_fingerprint).strip(),
        "artifact_out": str(artifact_out).strip(),
        "outcome_tag": str(outcome_tag).strip(),
    }
    _append_jsonl_locked(target, rec)
    return rec


def record_kb_access(
    kb_docs: Sequence[str],
    *,
    action: str = "query",
    tool_name: str = "kb_access",
    cited: bool = False,
    duration_ms: float = 0.0,
    outcome_tag: str = "",
    artifact_out: str = "",
    actor_model: str | None = None,
    actor_role: str | None = None,
    track: str | None = None,
    log_path: str | Path | None = None,
) -> dict[str, Any] | None:
    """Record a knowledge-base lookup or citation event."""
    eff_action = "cite" if cited else (str(action).strip() or "query")
    eff_tag = outcome_tag or ("cited" if (cited or eff_action == "cite") else "ok")
    return record_tool_trace(
        tool_name=tool_name,
        subcommand=eff_action,
        kb_docs=kb_docs,
        duration_ms=duration_ms,
        exit_code=0,
        error_class="",
        args_fingerprint=_args_fingerprint([eff_action, *kb_docs]),
        artifact_out=artifact_out,
        outcome_tag=eff_tag,
        actor_model=actor_model,
        actor_role=actor_role,
        track=track,
        event_type="kb",
        log_path=log_path,
    )


class ToolProfileSpan:
    """Opt-in context manager recording one tool execution span (<1us no-op when disabled)."""

    def __init__(
        self,
        tool_name: str,
        *,
        subcommand: str = "",
        kb_docs: Sequence[str] = (),
        args_fingerprint: str = "",
        artifact_out: str = "",
        outcome_tag: str = "",
        log_path: str | Path | None = None,
    ) -> None:
        self.tool_name = tool_name
        self.subcommand = subcommand
        self.kb_docs: list[str] = [str(d) for d in kb_docs if str(d).strip()]
        self.args_fingerprint = args_fingerprint
        self.artifact_out = artifact_out
        self.outcome_tag = outcome_tag
        self.exit_code: int = 0
        self.error_class: str = ""
        self._log_path = _resolve_log_path(log_path)
        self._t0: float = 0.0
        self.record: dict[str, Any] | None = None

    def __enter__(self) -> "ToolProfileSpan":
        if self._log_path is not None:
            self._t0 = time.perf_counter()
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> bool:
        if self._log_path is None:
            return False
        dur_ms = (time.perf_counter() - self._t0) * 1000.0
        if exc is not None:
            if isinstance(exc, SystemExit):
                code = exc.code if isinstance(exc.code, int) else (0 if exc.code is None else 1)
                self.exit_code = code
                if code != 0 and not self.error_class:
                    self.error_class = f"SystemExit_{code}"
            else:
                self.exit_code = self.exit_code or 1
                self.error_class = self.error_class or type(exc).__name__
        if not self.outcome_tag:
            self.outcome_tag = "ok" if self.exit_code == 0 else "error"
        self.record = record_tool_trace(
            self.tool_name,
            subcommand=self.subcommand,
            kb_docs=self.kb_docs,
            duration_ms=dur_ms,
            exit_code=self.exit_code,
            error_class=self.error_class,
            args_fingerprint=self.args_fingerprint,
            artifact_out=self.artifact_out,
            outcome_tag=self.outcome_tag,
            log_path=self._log_path,
        )
        return False


def profile_cli_main(
    tool_name: str,
    main_fn: Callable[[Any], int],
    argv: Sequence[str] | None = None,
    *,
    subcommand: str = "",
    kb_docs: Sequence[str] = (),
) -> int:
    """Wrap a CLI ``main(argv)`` entrypoint with zero-overhead opt-in/auto span capture."""
    if _resolve_log_path() is None:
        return int(main_fn(argv))
    eff_argv = list(argv) if argv is not None else list(sys.argv[1:])
    inferred_sub, inferred_art = _infer_subcommand_and_artifact(eff_argv)
    with ToolProfileSpan(
        tool_name,
        subcommand=subcommand or inferred_sub,
        kb_docs=kb_docs,
        args_fingerprint=_args_fingerprint(eff_argv),
        artifact_out=inferred_art,
    ) as span:
        rc = int(main_fn(argv))
        span.exit_code = rc
        if rc != 0 and not span.error_class:
            if tool_name in _GATE_LINT_TOOLS and rc in (1, 2):
                span.outcome_tag = "gate_reject"
                span.error_class = f"gate_reject_{rc}"
            else:
                span.error_class = f"exit_{rc}"
        return rc


def load_profile_records(log_paths: str | Path | Sequence[str | Path]) -> list[dict[str, Any]]:
    """Load and deduplicate (by ``trace_id``) ``tool_kb_profile_v1`` JSONL records."""
    paths = [log_paths] if isinstance(log_paths, (str, Path)) else list(log_paths)
    records: list[dict[str, Any]] = []
    seen_trace_ids: set[str] = set()
    for raw in paths:
        p = Path(raw).expanduser()
        if not p.is_file():
            continue
        for line in p.read_text(encoding="utf-8", errors="ignore").splitlines():
            s = line.strip()
            if not s:
                continue
            try:
                obj = json.loads(s)
            except ValueError:
                continue
            if not (isinstance(obj, dict) and obj.get("tool_name")):
                continue
            tid = str(obj.get("trace_id") or "").strip()
            if tid:
                if tid in seen_trace_ids:
                    continue
                seen_trace_ids.add(tid)
            records.append(obj)
    return records


def load_consumed_ledger(ledger_path: str | Path | None) -> dict[str, dict[str, Any]]:
    """Load consumed evolution action ledger (returns empty dict if missing)."""
    if ledger_path is None:
        return {}
    p = Path(ledger_path).expanduser()
    if not p.is_file():
        return {}
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return {}
    consumed = data.get("consumed") if isinstance(data, dict) else None
    if not isinstance(consumed, dict):
        return {}
    return {str(k): v for k, v in consumed.items() if isinstance(v, dict)}


def mark_action_consumed(
    ledger_path: str | Path,
    action_id: str,
    resolution: str,
    ref: str = "",
) -> dict[str, Any]:
    """Record an evolution action as consumed in ``evolution_consumed.json``."""
    p = Path(ledger_path).expanduser()
    p.parent.mkdir(parents=True, exist_ok=True)
    existing = load_consumed_ledger(p)
    entry = {
        "action_id": str(action_id).strip(),
        "resolution": str(resolution).strip(),
        "ref": str(ref).strip(),
        "consumed_at_utc": _utc_now_iso(),
    }
    existing[entry["action_id"]] = entry
    payload = {
        "schema": LEDGER_SCHEMA_VERSION,
        "updated_at_utc": _utc_now_iso(),
        "consumed": existing,
    }
    p.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return entry


def _load_registered_tools_meta(
    registry_path: str | Path | None,
) -> tuple[dict[str, dict[str, str]], dict[str, str]]:
    """Return (active_meta_map, all_scopes_map) from SCRIPT_REGISTRY.json."""
    if registry_path is None:
        return {}, {}
    p = Path(registry_path).expanduser()
    if not p.is_file():
        return {}, {}
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return {}, {}
    scripts = data.get("scripts") if isinstance(data, dict) else None
    if not isinstance(scripts, dict):
        return {}, {}
    active_meta: dict[str, dict[str, str]] = {}
    all_scopes: dict[str, str] = {}
    for name, meta in sorted(scripts.items()):
        if not isinstance(meta, dict):
            continue
        scope = str(meta.get("execution_scope") or "any").strip().lower() or "any"
        cadence = str(meta.get("cadence") or "core_loop").strip().lower() or "core_loop"
        all_scopes[str(name)] = scope
        if str(meta.get("status", "active")).lower() == "active":
            active_meta[str(name)] = {"execution_scope": scope, "cadence": cadence}
    return active_meta, all_scopes


def _load_registered_active_tools(registry_path: str | Path | None) -> list[str]:
    active_meta, _ = _load_registered_tools_meta(registry_path)
    return sorted(active_meta.keys())


def _discover_wiki_docs(wiki_dir: str | Path | None) -> list[str]:
    if wiki_dir is None:
        return []
    root = Path(wiki_dir).expanduser()
    if not root.is_dir():
        return []
    return sorted(p.relative_to(root).as_posix() for p in root.rglob("*.md") if p.is_file())


def _match_wiki_doc(raw_ref: str, discovered_docs: Sequence[str]) -> str:
    norm = raw_ref.replace("\\", "/").lstrip("./")
    if norm in discovered_docs:
        return norm
    base = Path(norm).name
    stem = Path(norm).stem
    for doc in discovered_docs:
        if doc == norm or Path(doc).name == base or Path(doc).stem == stem:
            return doc
    return norm


def _build_action(
    action_id: str,
    quadrant: str,
    priority: str,
    target: str,
    summary: str,
    evidence: str,
    recommended_fix: str,
    consumed_map: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    c_entry = consumed_map.get(action_id)
    return {
        "action_id": action_id,
        "quadrant": quadrant,
        "priority": priority,
        "target": target,
        "summary": summary,
        "evidence": evidence,
        "recommended_fix": recommended_fix,
        "consumed": c_entry is not None,
        "resolution": c_entry.get("resolution", "") if c_entry else "",
        "ref": c_entry.get("ref", "") if c_entry else "",
        "consumed_at_utc": c_entry.get("consumed_at_utc", "") if c_entry else "",
    }


def _aggregate_records(
    records: Sequence[dict[str, Any]],
    discovered_docs: Sequence[str],
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any], int]:
    tool_recs: dict[str, list[dict[str, Any]]] = defaultdict(list)
    model_tool_recs: dict[str, list[dict[str, Any]]] = defaultdict(list)
    kb_hits: Counter[str] = Counter()
    kb_cites: Counter[str] = Counter()
    model_kb_q: Counter[str] = Counter()
    model_kb_c: Counter[str] = Counter()

    tool_call_total = 0
    for r in records:
        ev = str(r.get("event_type") or "tool").lower()
        model = str(r.get("actor_model") or "unknown")
        tname = str(r.get("tool_name") or "").strip()
        docs = r.get("kb_docs") or []
        sub = str(r.get("subcommand") or "").lower()
        otag = str(r.get("outcome_tag") or "").lower()
        is_cite = (otag in {"cited", "applied", "promoted", "win"}) or (sub in {"cite", "citation"}) or (
            ev == "tool" and int(r.get("exit_code", 0)) == 0
        )
        if isinstance(docs, list):
            for raw_doc in docs:
                sdoc = str(raw_doc).strip()
                if not sdoc:
                    continue
                canon = _match_wiki_doc(sdoc, discovered_docs)
                kb_hits[canon] += 1
                model_kb_q[model] += 1
                if is_cite:
                    kb_cites[canon] += 1
                    model_kb_c[model] += 1
        if ev != "kb" and tname and tname != "kb_access":
            tool_call_total += 1
            tool_recs[tname].append(r)
            model_tool_recs[model].append(r)

    tools_summary: dict[str, Any] = {}
    for tname, recs in sorted(tool_recs.items()):
        calls = len(recs)
        errs = [r for r in recs if _is_tool_defect_record(r)]
        ok_n = calls - len(errs)
        pos_n = sum(1 for r in recs if _is_positive_outcome(r))
        durs = [float(r.get("duration_ms") or 0.0) for r in recs]
        err_counter: Counter[str] = Counter()
        by_model_groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for r in recs:
            by_model_groups[str(r.get("actor_model") or "unknown")].append(r)
            if _is_tool_defect_record(r):
                ec = str(r.get("error_class") or "").strip()
                err_counter[ec or f"exit_{int(r.get('exit_code', 1))}"] += 1
        by_model_calls: dict[str, int] = {}
        by_model_err_pct: dict[str, float] = {}
        by_model_conv_pct: dict[str, float] = {}
        for mname, mrecs in sorted(by_model_groups.items()):
            mc = len(mrecs)
            me = sum(1 for r in mrecs if _is_tool_defect_record(r))
            mp = sum(1 for r in mrecs if _is_positive_outcome(r))
            by_model_calls[mname] = mc
            by_model_err_pct[mname] = round(100.0 * me / mc, 2)
            by_model_conv_pct[mname] = round(100.0 * mp / mc, 2)
        tools_summary[tname] = {
            "calls": calls,
            "ok_calls": ok_n,
            "error_calls": len(errs),
            "error_rate_pct": round(100.0 * len(errs) / calls, 2),
            "p50_ms": _percentile(durs, 50.0),
            "p95_ms": _percentile(durs, 95.0),
            "top_errors": [{"error_class": k, "count": v} for k, v in err_counter.most_common(5)],
            "by_model_calls": by_model_calls,
            "by_model_error_rate_pct": by_model_err_pct,
            "by_model_conversion_pct": by_model_conv_pct,
            "outcome_conversion_pct": round(100.0 * pos_n / calls, 2),
        }

    all_models = sorted(set(model_tool_recs) | set(model_kb_q))
    models_summary: dict[str, Any] = {}
    for mname in all_models:
        mrecs = model_tool_recs.get(mname, [])
        mc = len(mrecs)
        me = sum(1 for r in mrecs if _is_tool_defect_record(r))
        mp = sum(1 for r in mrecs if _is_positive_outcome(r))
        models_summary[mname] = {
            "total_calls": mc,
            "unique_tools": len({str(r.get("tool_name")) for r in mrecs}),
            "error_rate_pct": round(100.0 * me / mc, 2) if mc else 0.0,
            "outcome_conversion_pct": round(100.0 * mp / mc, 2) if mc else 0.0,
            "kb_queries": int(model_kb_q.get(mname, 0)),
            "kb_citations": int(model_kb_c.get(mname, 0)),
        }

    all_kb_docs = sorted(set(discovered_docs) | set(kb_hits))
    doc_stats = {
        doc: {"query_hits": int(kb_hits.get(doc, 0)), "citations": int(kb_cites.get(doc, 0))}
        for doc in all_kb_docs
    }
    zero_hit_docs = sorted(doc for doc in discovered_docs if kb_hits.get(doc, 0) == 0)
    kb_summary = {
        "total_query_hits": int(sum(kb_hits.values())),
        "total_citations": int(sum(kb_cites.values())),
        "tracked_docs": len(all_kb_docs),
        "zero_hit_docs": zero_hit_docs,
        "docs": doc_stats,
    }
    return tools_summary, models_summary, kb_summary, tool_call_total


def analyze_profile_logs(
    log_paths: str | Path | Sequence[str | Path],
    *,
    registry_path: str | Path | None = None,
    wiki_dir: str | Path | None = None,
    ledger_path: str | Path | None = None,
    min_rot_sample_calls: int = 5,
    on_demand_rot_sample_calls: int = 300,
    error_ceiling_pct: float = 20.0,
    strong_models: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Analyze tool & KB profile traces into 4-quadrant evolution diagnostics."""
    records = load_profile_records(log_paths)
    registered_meta, tool_scopes = _load_registered_tools_meta(registry_path)
    registered_tools = sorted(registered_meta.keys())
    discovered_docs = _discover_wiki_docs(wiki_dir)
    consumed_map = load_consumed_ledger(ledger_path)

    tools_summary, models_summary, kb_summary, tool_call_total = _aggregate_records(records, discovered_docs)
    total_err_calls = sum(t["error_calls"] for t in tools_summary.values())
    overall_err_pct = round(100.0 * total_err_calls / tool_call_total, 2) if tool_call_total else 0.0

    # Track which execution_scopes each model has actually operated in (calls >= 1)
    # to avoid false-positive cross-domain skip alerts (e.g. control_plane vs hw_runner).
    model_scopes: dict[str, set[str]] = defaultdict(set)
    for tname, tstat in tools_summary.items():
        t_scope = tool_scopes.get(tname, "any")
        for mname, mcalls in tstat["by_model_calls"].items():
            if mcalls > 0:
                model_scopes[mname].add(t_scope)

    # Identify reference strong model(s) vs comparison models when >= 2 named models exist.
    # Never let unattributed `actor_model="unknown"` masquerade as the reference strong model.
    model_names = [m for m, st in models_summary.items() if st["total_calls"] > 0 and m != "unknown"]
    ranked_models = sorted(
        model_names,
        key=lambda m: (
            models_summary[m]["outcome_conversion_pct"],
            -models_summary[m]["error_rate_pct"],
            models_summary[m]["total_calls"],
        ),
        reverse=True,
    )
    strong_set = set(strong_models) if strong_models else ({ranked_models[0]} if len(ranked_models) >= 2 else set())

    actions: list[dict[str, Any]] = []
    seen_ids: set[str] = set()

    def _add(aid: str, quad: str, prio: str, target: str, summary: str, evidence: str, fix: str) -> None:
        if aid in seen_ids:
            return
        seen_ids.add(aid)
        actions.append(_build_action(aid, quad, prio, target, summary, evidence, fix, consumed_map))

    # Quadrant 1: TOOL_CEILING_FIX_NOW (P0)
    ceiling_tools: set[str] = set()
    for tname, tstat in sorted(tools_summary.items()):
        top_err_cnt = tstat["top_errors"][0]["count"] if tstat["top_errors"] else 0
        top_err_name = tstat["top_errors"][0]["error_class"] if tstat["top_errors"] else ""
        models_here = list(tstat["by_model_calls"].keys())
        strong_clean = bool(strong_set) and any(
            m in strong_set
            and tstat["by_model_calls"].get(m, 0) >= 2
            and tstat["by_model_error_rate_pct"].get(m, 100.0) < error_ceiling_pct
            for m in models_here
        )
        weak_only_err = strong_clean and len(models_here) >= 2 and all(
            (m not in strong_set) or tstat["by_model_error_rate_pct"].get(m, 0.0) < error_ceiling_pct
            for m in models_here
        )
        is_ceiling = (
            (tstat["calls"] >= 2 and tstat["error_rate_pct"] >= error_ceiling_pct and not weak_only_err)
            or (top_err_cnt >= 3 and not weak_only_err)
        )
        if is_ceiling:
            ceiling_tools.add(tname)
            _add(
                f"TOOL_CEILING_FIX_NOW:{tname}",
                "TOOL_CEILING_FIX_NOW",
                "P0",
                tname,
                f"Tool '{tname}' hits {tstat['error_rate_pct']}% error rate ({tstat['error_calls']}/{tstat['calls']})",
                f"top_error={top_err_name or 'none'}({top_err_cnt}); by_model_err={tstat['by_model_error_rate_pct']}",
                f"Fix root defect in '{tname}' (input guard, error handling, or schema) and add regression UT.",
            )

    # Quadrant 2 & 4: MODEL_OR_GATE_GAP (P1) and MODEL_OUTGREW_TOOL (P2)
    if len(ranked_models) >= 2:
        ref_models = [m for m in ranked_models if m in strong_set] or [ranked_models[0]]
        comp_models = [m for m in ranked_models if m not in ref_models]
        for ref_m in ref_models:
            ref_conv_all = models_summary[ref_m]["outcome_conversion_pct"]
            for cmp_m in comp_models:
                cmp_conv_all = models_summary[cmp_m]["outcome_conversion_pct"]
                for tname, tstat in sorted(tools_summary.items()):
                    rc = tstat["by_model_calls"].get(ref_m, 0)
                    cc = tstat["by_model_calls"].get(cmp_m, 0)
                    r_conv = tstat["by_model_conversion_pct"].get(ref_m, 0.0)
                    r_err = tstat["by_model_error_rate_pct"].get(ref_m, 0.0)
                    c_err = tstat["by_model_error_rate_pct"].get(cmp_m, 0.0)
                    t_scope = tool_scopes.get(tname, "any")
                    if t_scope == "any":
                        cmp_scope_overlap = (
                            "any" in model_scopes.get(ref_m, set())
                            and "any" in model_scopes.get(cmp_m, set())
                        )
                        ref_scope_overlap = cmp_scope_overlap
                    else:
                        cmp_scope_overlap = t_scope in model_scopes.get(cmp_m, set())
                        ref_scope_overlap = t_scope in model_scopes.get(ref_m, set())
                    if rc >= 2 and r_conv >= 60.0 and (cc == 0 or cc < 0.25 * rc) and cmp_scope_overlap:
                        _add(
                            f"MODEL_OR_GATE_GAP:{tname}:{cmp_m}",
                            "MODEL_OR_GATE_GAP",
                            "P1",
                            tname,
                            f"'{cmp_m}' skips/under-uses '{tname}' ({cc} vs {ref_m}={rc} calls, conv={r_conv}%)",
                            f"scope={t_scope}; {ref_m}: calls={rc}, conv={r_conv}%; {cmp_m}: calls={cc}",
                            f"Lower invocation friction or add pre-flight gate for '{tname}'; if gap persists at 100% adoption, classify as model ceiling.",
                        )
                    elif rc >= 2 and r_err < error_ceiling_pct and cc >= 2 and c_err >= error_ceiling_pct:
                        _add(
                            f"MODEL_OR_GATE_GAP:{tname}:{cmp_m}",
                            "MODEL_OR_GATE_GAP",
                            "P1",
                            tname,
                            f"'{cmp_m}' misuses '{tname}' (err={c_err}% vs {ref_m}={r_err}%)",
                            f"scope={t_scope}; {ref_m}: err={r_err}% ({rc} calls); {cmp_m}: err={c_err}% ({cc} calls)",
                            f"Tighten CLI usage examples/defaults in '{tname}' and re-test '{cmp_m}' to separate gate gap from model ceiling.",
                        )
                    elif (
                        tname not in ceiling_tools
                        and rc == 0
                        and cc >= 2
                        and ref_scope_overlap
                        and models_summary[ref_m]["total_calls"] >= 2
                        and (ref_conv_all - cmp_conv_all) >= 10.0
                    ):
                        _add(
                            f"MODEL_OUTGREW_TOOL:{tname}:{ref_m}",
                            "MODEL_OUTGREW_TOOL",
                            "P2",
                            tname,
                            f"'{ref_m}' bypassed '{tname}' yet achieved higher overall conversion ({ref_conv_all}% vs {cmp_m}={cmp_conv_all}%)",
                            f"{ref_m}: 0 calls to '{tname}', overall_conv={ref_conv_all}%; {cmp_m}: {cc} calls, overall_conv={cmp_conv_all}%",
                            f"Evaluate retiring or simplifying '{tname}' as a graduated scaffold for newer models.",
                        )

    # Explicit bypass signal for Quadrant 4
    for r in records:
        if str(r.get("outcome_tag") or "").lower() == "outgrew_bypass" or (
            str(r.get("subcommand") or "").lower() == "bypass" and int(r.get("exit_code", 0)) == 0
        ):
            tname = str(r.get("tool_name") or "").strip()
            mname = str(r.get("actor_model") or "unknown")
            if tname:
                _add(
                    f"MODEL_OUTGREW_TOOL:{tname}:{mname}",
                    "MODEL_OUTGREW_TOOL",
                    "P2",
                    tname,
                    f"'{mname}' explicitly bypassed '{tname}' with superior outcome",
                    f"trace_id={r.get('trace_id', '')}, outcome_tag={r.get('outcome_tag', '')}",
                    f"Mark '{tname}' as graduated scaffold / retirement candidate.",
                )

    # Quadrant 3: TOOL_ROT_CANDIDATE (P2)
    rot_candidates: list[str] = []
    on_demand_deferred: list[str] = []
    if registered_tools and tool_call_total >= min_rot_sample_calls:
        eff_on_demand_min = max(min_rot_sample_calls, on_demand_rot_sample_calls)
        for reg_name in registered_tools:
            if reg_name not in tools_summary:
                cadence = registered_meta.get(reg_name, {}).get("cadence", "core_loop")
                if cadence == "on_demand" and tool_call_total < eff_on_demand_min:
                    on_demand_deferred.append(reg_name)
                    continue
                rot_candidates.append(reg_name)
                req_calls = eff_on_demand_min if cadence == "on_demand" else min_rot_sample_calls
                _add(
                    f"TOOL_ROT_CANDIDATE:{reg_name}",
                    "TOOL_ROT_CANDIDATE",
                    "P2",
                    reg_name,
                    f"Registered {cadence} tool '{reg_name}' had 0 calls across {tool_call_total} profiled tool invocations",
                    f"cadence={cadence}, sample_calls={tool_call_total} >= threshold={req_calls}",
                    f"Audit '{reg_name}' for anti-rot simplification, merge into core CLI, or sunset.",
                )

    prio_rank = {"P0": 0, "P1": 1, "P2": 2}
    actions.sort(key=lambda a: (prio_rank.get(a["priority"], 9), a["quadrant"], a["action_id"]))
    unconsumed = [a for a in actions if not a["consumed"]]
    consumed = [a for a in actions if a["consumed"]]
    quadrant_counts = Counter(a["quadrant"] for a in actions)

    return {
        "schema": SCHEMA_VERSION,
        "generated_at_utc": _utc_now_iso(),
        "summary": {
            "total_records": len(records),
            "total_tool_calls": tool_call_total,
            "unique_tools_used": len(tools_summary),
            "registered_active_tools": len(registered_tools),
            "models_observed": len(models_summary),
            "overall_error_rate_pct": overall_err_pct,
            "kb_query_hits": kb_summary["total_query_hits"],
            "kb_citations": kb_summary["total_citations"],
            "kb_zero_hit_count": len(kb_summary["zero_hit_docs"]),
            "rot_candidate_count": len(rot_candidates),
            "on_demand_deferred_count": len(on_demand_deferred),
            "total_evolution_actions": len(actions),
            "unconsumed_total_count": len(unconsumed),
            "unconsumed_p0_count": sum(1 for a in unconsumed if a["priority"] == "P0"),
            "consumed_total_count": len(consumed),
            "quadrant_counts": dict(sorted(quadrant_counts.items())),
        },
        "tools": tools_summary,
        "models": models_summary,
        "kb": kb_summary,
        "rot_candidates": rot_candidates,
        "on_demand_deferred": on_demand_deferred,
        "evolution_actions": actions,
        "unconsumed_actions": unconsumed,
        "consumed_actions": consumed,
    }


def render_profile_markdown(report: dict[str, Any]) -> str:
    """Render a scannable Markdown report from ``analyze_profile_logs`` output."""
    s = report.get("summary") or {}
    lines: list[str] = [
        "# Tool x Knowledge-Base Profile & Anti-Rot Report",
        "",
        f"- Generated UTC: `{report.get('generated_at_utc', '')}`",
        f"- Total Tool Calls: **{s.get('total_tool_calls', 0)}** | Unique Tools: **{s.get('unique_tools_used', 0)}** | Overall Error Rate: **{s.get('overall_error_rate_pct', 0.0)}%**",
        f"- Models Observed: **{s.get('models_observed', 0)}** | KB Hits/Citations: **{s.get('kb_query_hits', 0)} / {s.get('kb_citations', 0)}** | Zero-Hit KB Docs: **{s.get('kb_zero_hit_count', 0)}**",
        f"- Anti-Rot Candidates: **{s.get('rot_candidate_count', 0)}** (On-Demand Deferred: **{s.get('on_demand_deferred_count', 0)}**) | Unconsumed Actions: **{s.get('unconsumed_total_count', 0)}** (P0: **{s.get('unconsumed_p0_count', 0)}**) | Consumed: **{s.get('consumed_total_count', 0)}**",
        "",
        "## 1. Per-Tool Telemetry",
        "",
        "| Tool | Calls | P50 (ms) | P95 (ms) | Error % | Conversion % | By Model | Top Errors |",
        "|---|---:|---:|---:|---:|---:|---|---|",
    ]
    tools = report.get("tools") or {}
    if tools:
        for tname, st in sorted(tools.items(), key=lambda kv: (-kv[1]["calls"], kv[0])):
            bm = ", ".join(f"{k}:{v}" for k, v in sorted(st.get("by_model_calls", {}).items()))
            te = ", ".join(f"{e['error_class']}({e['count']})" for e in st.get("top_errors", [])) or "-"
            lines.append(
                f"| `{tname}` | {st['calls']} | {st['p50_ms']} | {st['p95_ms']} | "
                f"{st['error_rate_pct']}% | {st['outcome_conversion_pct']}% | {bm or '-'} | {te} |"
            )
    else:
        lines.append("| *(no tool calls recorded)* | 0 | 0 | 0 | 0% | 0% | - | - |")

    models = report.get("models") or {}
    if models:
        lines.extend([
            "",
            "## 2. Per-Model Comparison",
            "",
            "| Actor Model | Tool Calls | Unique Tools | Error % | Conversion % | KB Queries | KB Citations |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ])
        for mname, ms in sorted(models.items()):
            lines.append(
                f"| `{mname}` | {ms['total_calls']} | {ms['unique_tools']} | {ms['error_rate_pct']}% | "
                f"{ms['outcome_conversion_pct']}% | {ms['kb_queries']} | {ms['kb_citations']} |"
            )

    lines.extend(["", "## 3. 4-Quadrant Evolution Queue (Unconsumed First)", ""])
    unconsumed = report.get("unconsumed_actions") or []
    consumed = report.get("consumed_actions") or []
    if unconsumed:
        lines.append("| Priority | Quadrant | Action ID | Summary | Recommended Fix |")
        lines.append("|---|---|---|---|---|")
        for a in unconsumed:
            lines.append(
                f"| **{a['priority']}** | `{a['quadrant']}` | `{a['action_id']}` | {a['summary']} | {a['recommended_fix']} |"
            )
    else:
        lines.append("_No unconsumed evolution actions._")

    if consumed:
        lines.extend(["", "### Consumed Evolution Actions", "", "| Action ID | Resolution | Ref | Consumed At |", "|---|---|---|---|"])
        for a in consumed:
            lines.append(f"| `{a['action_id']}` | {a['resolution']} | `{a['ref'] or '-'}` | `{a['consumed_at_utc']}` |")

    kb = report.get("kb") or {}
    lines.extend(["", "## 4. Knowledge-Base Utilization & Zero-Hit Decay", ""])
    kb_docs = kb.get("docs") or {}
    if kb_docs:
        lines.append("| Document | Query Hits | Citations |")
        lines.append("|---|---:|---:|")
        for doc, ds in sorted(kb_docs.items(), key=lambda kv: (-kv[1]["query_hits"], kv[0]))[:30]:
            lines.append(f"| `{doc}` | {ds['query_hits']} | {ds['citations']} |")
    else:
        lines.append("_No KB document accesses recorded._")
    zero_docs = kb.get("zero_hit_docs") or []
    if zero_docs:
        lines.append("")
        lines.append(f"- Zero-hit KB docs ({len(zero_docs)}): " + ", ".join(f"`{d}`" for d in zero_docs[:20]))
    return "\n".join(lines) + "\n"


def _cmd_run(args: argparse.Namespace) -> int:
    cmd = list(args.cmd or [])
    if cmd and cmd[0] == "--":
        cmd = cmd[1:]
    if not cmd:
        print("ERROR: specify command after `--`", file=sys.stderr)
        return 2
    t0 = time.perf_counter()
    proc = subprocess.run(cmd, text=True, capture_output=True)
    dur_ms = (time.perf_counter() - t0) * 1000.0
    if proc.stdout:
        sys.stdout.write(proc.stdout)
    if proc.stderr:
        sys.stderr.write(proc.stderr)
    err_cls = _classify_stderr_error(proc.stderr or "", proc.returncode)
    sub, art = _infer_subcommand_and_artifact(cmd[1:])
    record_tool_trace(
        tool_name=args.tool,
        subcommand=args.subcommand or sub,
        kb_docs=args.kb_doc or (),
        duration_ms=dur_ms,
        exit_code=proc.returncode,
        error_class=err_cls,
        args_fingerprint=_args_fingerprint(cmd[1:]),
        artifact_out=args.artifact_out or art,
        outcome_tag=args.outcome_tag or ("ok" if proc.returncode == 0 else "error"),
        log_path=args.log,
    )
    return int(proc.returncode)


def _cmd_record_kb(args: argparse.Namespace) -> int:
    rec = record_kb_access(
        args.doc,
        action=args.action,
        tool_name=args.tool,
        cited=(args.action == "cite"),
        outcome_tag=args.outcome_tag,
        artifact_out=args.artifact_out,
        log_path=args.log,
    )
    if args.as_json:
        print(json.dumps(rec or {}, ensure_ascii=False, indent=2))
    else:
        print(f"[KB_RECORDED] docs={len(args.doc)} action={args.action} logged={rec is not None}")
    return 0


def _cmd_analyze(args: argparse.Namespace) -> int:
    rep = analyze_profile_logs(
        args.log,
        registry_path=args.registry,
        wiki_dir=args.wiki_dir,
        ledger_path=args.ledger,
        min_rot_sample_calls=args.min_rot_calls,
        on_demand_rot_sample_calls=args.on_demand_rot_calls,
        error_ceiling_pct=args.error_ceiling_pct,
        strong_models=args.strong_model or None,
    )
    md = render_profile_markdown(rep)
    if args.out_json:
        p = Path(args.out_json).expanduser()
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(rep, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    if args.out_md:
        p = Path(args.out_md).expanduser()
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(md, encoding="utf-8")
    print(json.dumps(rep, ensure_ascii=False, indent=2) if args.as_json else md)
    return 0


def _cmd_record(args: argparse.Namespace) -> int:
    rec = record_tool_trace(
        tool_name=args.tool,
        subcommand=args.subcommand,
        kb_docs=args.kb_doc or (),
        duration_ms=args.duration_ms,
        exit_code=args.exit_code,
        error_class=args.error_class,
        artifact_out=args.artifact_out,
        outcome_tag=args.outcome_tag or ("ok" if int(args.exit_code) == 0 else "error"),
        log_path=args.log,
    )
    if args.as_json:
        print(json.dumps(rec or {}, ensure_ascii=False, indent=2))
    return 0


def _cmd_consume(args: argparse.Namespace) -> int:
    entry = mark_action_consumed(args.ledger, args.action_id, args.resolution, ref=args.ref)
    print(json.dumps(entry, ensure_ascii=False, indent=2))
    return 0


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Profiler-grade Tool x KB telemetry & 4-quadrant anti-rot analyzer.")
    sub = ap.add_subparsers(dest="subcommand_cli", required=True)

    p_run = sub.add_parser("run", help="Wrap any external command and append a tool_kb_profile_v1 span.")
    p_run.add_argument("--tool", required=True, help="Logical tool name to record.")
    p_run.add_argument("--subcommand", default="")
    p_run.add_argument("--kb-doc", action="append", default=[])
    p_run.add_argument("--artifact-out", default="")
    p_run.add_argument("--outcome-tag", default="")
    p_run.add_argument("--log", default=None, help="Override INFER_RSI_PROFILE_LOG path.")
    p_run.add_argument("cmd", nargs=argparse.REMAINDER, help="Command to execute after `--`.")
    p_run.set_defaults(func=_cmd_run)

    p_kb = sub.add_parser("record-kb", help="Record knowledge-base query or citation access.")
    p_kb.add_argument("--doc", action="append", required=True, help="KB document path/identifier (repeatable).")
    p_kb.add_argument("--action", choices=["query", "cite"], default="query")
    p_kb.add_argument("--tool", default="kb_access")
    p_kb.add_argument("--outcome-tag", default="")
    p_kb.add_argument("--artifact-out", default="")
    p_kb.add_argument("--log", default=None)
    p_kb.add_argument("--json", dest="as_json", action="store_true")
    p_kb.set_defaults(func=_cmd_record_kb)

    p_an = sub.add_parser("analyze", help="Analyze one or more profile JSONL logs into 4-quadrant actions.")
    p_an.add_argument("--log", action="append", required=True, help="Profile JSONL file(s) to analyze.")
    p_an.add_argument("--registry", default=None, help="Optional SCRIPT_REGISTRY.json path for rot detection.")
    p_an.add_argument("--wiki-dir", default=None, help="Optional wiki directory for zero-hit KB doc detection.")
    p_an.add_argument("--ledger", default=None, help="Optional evolution_consumed.json path.")
    p_an.add_argument("--min-rot-calls", type=int, default=5)
    p_an.add_argument("--on-demand-rot-calls", type=int, default=300)
    p_an.add_argument("--error-ceiling-pct", type=float, default=20.0)
    p_an.add_argument("--strong-model", action="append", default=[])
    p_an.add_argument("--out-json", default=None)
    p_an.add_argument("--out-md", default=None)
    p_an.add_argument("--json", dest="as_json", action="store_true")
    p_an.set_defaults(func=_cmd_analyze)

    p_rec = sub.add_parser("record", help="Append a pre-measured tool execution span (e.g. from shell EXIT traps).")
    p_rec.add_argument("--tool", required=True)
    p_rec.add_argument("--exit-code", type=int, default=0)
    p_rec.add_argument("--duration-ms", type=float, default=0.0)
    p_rec.add_argument("--subcommand", default="")
    p_rec.add_argument("--error-class", default="")
    p_rec.add_argument("--outcome-tag", default="")
    p_rec.add_argument("--artifact-out", default="")
    p_rec.add_argument("--kb-doc", action="append", default=[])
    p_rec.add_argument("--log", default=None)
    p_rec.add_argument("--json", dest="as_json", action="store_true")
    p_rec.set_defaults(func=_cmd_record)

    p_co = sub.add_parser("consume", help="Mark an evolution action as consumed in evolution_consumed.json.")
    p_co.add_argument("--ledger", required=True)
    p_co.add_argument("--action-id", required=True)
    p_co.add_argument("--resolution", required=True)
    p_co.add_argument("--ref", default="")
    p_co.set_defaults(func=_cmd_consume)
    return ap


def _main_impl(argv: Sequence[str] | None = None) -> int:
    ap = build_parser()
    args = ap.parse_args(list(argv) if argv is not None else None)
    return int(args.func(args))


def main(argv: Sequence[str] | None = None) -> int:
    eff = list(argv) if argv is not None else list(sys.argv[1:])
    if eff and eff[0] == "record":
        return _main_impl(eff)
    return profile_cli_main("tool_kb_profiler", _main_impl, eff)


if __name__ == "__main__":
    raise SystemExit(main())
