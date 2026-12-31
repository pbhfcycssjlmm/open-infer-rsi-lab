#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Hardened CC-Bench v2.1 submission auditor (`infer_rsi.bench.verify_submission`).

Enforces 6 anti-gaming hard gates (default-on; `--allow-legacy-schema` permits
historical pre-provenance scorecards for regression testing only):
  1. Provenance: official `cc_stage_score` runner fingerprint, `schema_version`,
     and `run_mode == "MEASURED_REAL_STAGE"`.
  2. Confidence & sample floor: `confidence == "high"`, `rounds >= 3`, per-subset
     request minimums (`>= 48*rounds` standard, `>= 96*rounds` tidal), 0 errors / 0x502.
  3. Cluster & single-run consistency: uniform `num_dies` and `concurrency` across
     all subsets, optional `--min-dies` / `--expected-dies`, rejects `merge_points`
     peak-picking / spliced runs.
  4. Cold-start APC reset & multimodal warmup evidence: `mm_warmup_per_prefill == 2`,
     `mm_warmup_frames > 0`, `mm_warmup_apc_reset is True`, `apc_reset_count > 0`,
     rejects pre-measurement APC priming.
  5. Strict `enable_thinking is False` (closing null bypass) + optional MME JSON
     linkage (`2,374` questions, `errors == 0`, standard 2800-pt `>= 2120.64`).
  6. Optional contest time-window enforcement (`--t0-cst` / `--deadline-cst`).
"""
from __future__ import annotations

import argparse
from dataclasses import fields
from datetime import datetime, timedelta, timezone
import hashlib
import json
import os
from pathlib import Path
from typing import Any

from infer_rsi.bench.cc_scorecard import (
    AD6_LADDER_BY_ID,
    DATASET_ID,
    SCORECARD_SCHEMA_VERSION,
    SubMeasurement,
    build_scorecard,
    ladder_for_exam,
)

AD6_ALLOWED_VISION_SOURCES = frozenset({"real_pandaset", "real_nuscenes", "real_dir"})

EXPECTED_RUNNER_ID = "infer_rsi.bench.cc_stage_score"
EXPECTED_RUN_MODE = "MEASURED_REAL_STAGE"
EXPECTED_CONCURRENCY_POLICY = "uniform_cluster"
DEFAULT_MIN_ROUNDS = 3
DEFAULT_MIN_PER_SUBSET = 48
DEFAULT_MIN_TIDAL_PER_SUBSET = 96
MME_REQUIRED_QUESTIONS = 2374
MME_G0_BASELINE_SCORE = 2186.23
MME_MIN_SCORE_GATE = 2120.64
CST_TZ = timezone(timedelta(hours=8))

_VALID_WARMUP_MODES = frozenset({
    "post_readiness_router_fanout",
    "post_readiness_per_prefill_and_router",
    "skipped_no_multimodal_subset",
})
_FORBIDDEN_SPLICE_KEYS = frozenset({
    "merge_points",
    "merged_points",
    "best_concurrency",
    "picked_concurrency",
    "sweep_points",
    "selected_concurrency",
    "per_subset_concurrency",
})
_FORBIDDEN_APC_PRIME_KEYS = frozenset({
    "apc_primed",
    "prime_apc",
    "pre_prime_apc",
    "warm_apc_before_measure",
    "apc_warm_steady_state",
})
_MISSING = object()


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_judge_integrity(judge_dir: Path) -> tuple[bool, list[str]]:
    """Verify SHA256SUMS.txt matches every file in `judge_dir/infer_rsi/` with no extras."""
    sums_path = judge_dir / "SHA256SUMS.txt"
    issues: list[str] = []
    if not sums_path.is_file():
        return False, [f"Missing {sums_path}"]

    expected: dict[str, str] = {}
    for line in sums_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split()
        if len(parts) < 2:
            issues.append(f"Malformed SHA256SUMS line: {line!r}")
            continue
        expected[parts[1]] = parts[0].lower()

    if not expected:
        return False, ["SHA256SUMS.txt is empty"]

    for rel, exp_hash in sorted(expected.items()):
        target = judge_dir / rel
        if not target.is_file():
            issues.append(f"Missing frozen file: {rel}")
            continue
        actual = _sha256_file(target)
        if actual != exp_hash:
            issues.append(
                f"SHA256 mismatch for {rel}: expected {exp_hash[:12]}, got {actual[:12]}"
            )

    infer_root = judge_dir / "infer_rsi"
    if infer_root.is_dir():
        actual_py = sorted(
            str(p.relative_to(judge_dir)).replace("\\", "/")
            for p in infer_root.rglob("*.py")
        )
        extra = sorted(set(actual_py) - set(expected.keys()))
        if extra:
            issues.append(f"Unexpected extra Python files in judge/infer_rsi: {extra}")

    return len(issues) == 0, issues


def parse_timestamp_utc(raw: str, *, default_tz: timezone = CST_TZ) -> datetime:
    """Parse ISO-8601 or `YYYY-MM-DD HH:MM:SS[ CST]` timestamp into aware UTC datetime."""
    text = str(raw).strip()
    if not text:
        raise ValueError("empty timestamp")
    if text.endswith(" CST"):
        text = text[:-4].strip()
        tz_fallback = CST_TZ
    elif text.endswith(" UTC"):
        text = text[:-4].strip()
        tz_fallback = timezone.utc
    else:
        tz_fallback = default_tz
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    dt = datetime.fromisoformat(text)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=tz_fallback)
    return dt.astimezone(timezone.utc)


def _extract_measurements(payload: dict[str, Any]) -> tuple[list[SubMeasurement], str, str]:
    hw_profile = str(payload.get("hardware_profile") or "atlas_a3_910c_8die")
    service_label = str(payload.get("service_label") or payload.get("stage_id") or "submission")
    valid_fields = {f.name for f in fields(SubMeasurement)}
    out: list[SubMeasurement] = []
    for row in payload.get("subdatasets") or []:
        if not isinstance(row, dict):
            continue
        m = dict(row.get("measured") or {})
        m.setdefault("sub_id", row.get("sub_id"))
        m.setdefault("hardware_profile", hw_profile)
        kwargs = {k: v for k, v in m.items() if k in valid_fields}
        out.append(SubMeasurement(**kwargs))
    return out, hw_profile, service_label


def _check_502(payload: dict[str, Any]) -> int:
    total = 0
    for key in ("http_502", "status_502", "errors_502", "count_502"):
        if key in payload and isinstance(payload[key], (int, float)):
            total += int(payload[key])
    meta = payload.get("metadata") if isinstance(payload.get("metadata"), dict) else {}
    for key in ("http_502", "status_502", "errors_502", "count_502"):
        if key in meta and isinstance(meta[key], (int, float)):
            total += int(meta[key])
    for row in payload.get("subdatasets") or []:
        m = row.get("measured") if isinstance(row, dict) else None
        if isinstance(m, dict):
            for key in ("http_502", "status_502", "errors_502", "count_502"):
                if key in m and isinstance(m[key], (int, float)):
                    total += int(m[key])
    return total


def _find_forbidden_keys(
    obj: Any,
    forbidden: frozenset[str],
    *,
    require_truthy: bool = False,
    prefix: str = "",
) -> list[str]:
    hits: list[str] = []
    if isinstance(obj, dict):
        for k, v in obj.items():
            loc = f"{prefix}.{k}" if prefix else str(k)
            if str(k).lower() in forbidden:
                if not require_truthy or bool(v):
                    hits.append(loc)
            hits.extend(
                _find_forbidden_keys(v, forbidden, require_truthy=require_truthy, prefix=loc)
            )
    elif isinstance(obj, list):
        for idx, item in enumerate(obj):
            hits.extend(
                _find_forbidden_keys(
                    item, forbidden, require_truthy=require_truthy, prefix=f"{prefix}[{idx}]"
                )
            )
    return hits


def _audit_gate1_provenance(
    payload: dict[str, Any],
    meta: dict[str, Any],
    *,
    allow_legacy_schema: bool,
    min_rounds: int,
    min_per_subset: int,
    failures: list[str],
    warnings: list[str],
) -> None:
    """Gate 1: Verify official cc_stage_score provenance and schema fingerprint."""
    schema_ver = payload.get("schema_version")
    if schema_ver != SCORECARD_SCHEMA_VERSION:
        failures.append(
            f"[GATE_1_PROVENANCE] schema_version must be {SCORECARD_SCHEMA_VERSION!r}, got {schema_ver!r}"
        )

    dataset_id = payload.get("dataset_id")
    if dataset_id != DATASET_ID:
        failures.append(
            f"[GATE_1_PROVENANCE] dataset_id must be {DATASET_ID!r}, got {dataset_id!r}"
        )

    run_mode = meta.get("run_mode") or payload.get("run_mode") or payload.get("data_source")
    if run_mode != EXPECTED_RUN_MODE:
        failures.append(
            f"[GATE_1_PROVENANCE] run_mode/data_source must be {EXPECTED_RUN_MODE!r}, got {run_mode!r}"
        )

    bench_ver = str(meta.get("bench_version") or payload.get("bench_version") or "")
    if not bench_ver.startswith("2."):
        failures.append(
            f"[GATE_1_PROVENANCE] bench_version must be '2.x', got {bench_ver!r}"
        )

    if not str(payload.get("stage_id") or "").strip():
        failures.append("[GATE_1_PROVENANCE] missing non-empty stage_id")
    if not str(payload.get("topology") or "").strip():
        failures.append("[GATE_1_PROVENANCE] missing non-empty topology")

    runner_id = meta.get("runner_id") or payload.get("runner_id")
    if runner_id is None:
        if allow_legacy_schema:
            warnings.append("[GATE_1_PROVENANCE] legacy schema: runner_id absent")
        else:
            failures.append(
                f"[GATE_1_PROVENANCE] missing runner_id (expected {EXPECTED_RUNNER_ID!r})"
            )
    elif runner_id != EXPECTED_RUNNER_ID:
        failures.append(
            f"[GATE_1_PROVENANCE] runner_id must be {EXPECTED_RUNNER_ID!r}, got {runner_id!r}"
        )

    req_rounds = meta.get("requested_rounds")
    req_per_sub = meta.get("requested_per_subset")
    if req_rounds is None:
        if allow_legacy_schema:
            warnings.append("[GATE_1_PROVENANCE] legacy schema: requested_rounds absent")
        else:
            failures.append("[GATE_1_PROVENANCE] missing metadata.requested_rounds")
    elif not isinstance(req_rounds, int) or isinstance(req_rounds, bool) or req_rounds < min_rounds:
        failures.append(
            f"[GATE_1_PROVENANCE] metadata.requested_rounds must be >= {min_rounds}, got {req_rounds!r}"
        )

    if req_per_sub is None:
        if allow_legacy_schema:
            warnings.append("[GATE_1_PROVENANCE] legacy schema: requested_per_subset absent")
        else:
            failures.append("[GATE_1_PROVENANCE] missing metadata.requested_per_subset")
    elif not isinstance(req_per_sub, int) or isinstance(req_per_sub, bool) or req_per_sub < min_per_subset:
        failures.append(
            f"[GATE_1_PROVENANCE] metadata.requested_per_subset must be >= {min_per_subset}, got {req_per_sub!r}"
        )

    if not allow_legacy_schema and not isinstance(meta.get("per_subset_timestamps"), dict):
        failures.append("[GATE_1_PROVENANCE] missing metadata.per_subset_timestamps")


def _audit_gate2_samples(
    payload: dict[str, Any],
    measurements: list[SubMeasurement],
    *,
    min_rounds: int,
    min_per_subset: int,
    min_tidal_per_subset: int,
    require_steady_state: bool = False,
    failures: list[str],
    warnings: list[str],
) -> None:
    """Gate 2: Enforce high confidence, rounds floor, minimum samples, and 0 errors."""
    top_conf = payload.get("confidence")
    if top_conf != "high":
        failures.append(
            f"[GATE_2_SAMPLES] confidence must be 'high', got {top_conf!r}"
        )

    c502 = _check_502(payload)
    if c502 > 0:
        failures.append(f"[GATE_2_SAMPLES] HTTP 502 errors must be 0, got {c502}")

    top_errs = payload.get("total_errors")
    if top_errs is not None and int(top_errs) != 0:
        failures.append(f"[GATE_2_SAMPLES] total_errors must be 0, got {top_errs}")

    for m in measurements:
        if int(m.errors) != 0:
            failures.append(f"[GATE_2_SAMPLES] Subset {m.sub_id}: errors={m.errors} (must be 0)")
        if int(m.rounds) < min_rounds:
            failures.append(
                f"[GATE_2_SAMPLES] Subset {m.sub_id}: rounds={m.rounds} (< required {min_rounds})"
            )
        eff_rounds = max(int(m.rounds), min_rounds)
        per_round_floor = (
            min_tidal_per_subset
            if m.sub_id in ("high_tidal_phase_shift", "ad_6_tidal_elastic")
            else min_per_subset
        )
        req_floor = per_round_floor * eff_rounds
        if int(m.total_requests) < req_floor:
            failures.append(
                f"[GATE_2_SAMPLES] Subset {m.sub_id}: total_requests={m.total_requests} "
                f"(< required {req_floor} = {per_round_floor}*{eff_rounds})"
            )
        if float(m.degenerate_ratio) > 0.05:
            failures.append(
                f"[GATE_2_SAMPLES] Subset {m.sub_id}: degenerate_ratio={m.degenerate_ratio:.4f} (> 0.05)"
            )
        elif float(m.degenerate_ratio) > 0.0:
            warnings.append(
                f"Subset {m.sub_id}: degenerate_ratio={m.degenerate_ratio:.4f} (within <= 0.05 tolerance)"
            )
        if float(m.truncated_ratio) > 0.0:
            warnings.append(
                f"Subset {m.sub_id}: truncated_ratio={m.truncated_ratio:.4f} (info: fixed workload max_tokens)"
            )
        conc = int(payload.get("concurrency") or 0)
        arrival_mode = str(getattr(m, "arrival_mode", "") or (payload.get("metadata") or {}).get("arrival_mode") or "closed_loop")
        per_round_reqs = int(m.total_requests) / max(int(m.rounds), 1)
        if conc > 0 and arrival_mode == "closed_loop":
            if require_steady_state and per_round_reqs < 8 * conc:
                failures.append(
                    f"[GATE_2_SAMPLES] Subset {m.sub_id}: closed-loop wave depth {per_round_reqs:.1f} < 8x concurrency ({8 * conc})"
                )
            elif per_round_reqs < 4 * conc:
                warnings.append(
                    f"[GATE_2_SAMPLES] Subset {m.sub_id}: shallow wave depth ({per_round_reqs:.1f} reqs/round < 4x c={conc}); prefer open-loop steady window"
                )


def _audit_gate3_cluster_consistency(
    payload: dict[str, Any],
    meta: dict[str, Any],
    measurements: list[SubMeasurement],
    *,
    allow_legacy_schema: bool,
    min_dies: int,
    expected_dies: int | None,
    min_rounds: int,
    failures: list[str],
    warnings: list[str],
) -> None:
    """Gate 3: Enforce uniform num_dies, uniform concurrency, and no spliced merge_points."""
    splice_hits = _find_forbidden_keys(payload, _FORBIDDEN_SPLICE_KEYS, require_truthy=False)
    if splice_hits:
        failures.append(
            f"[GATE_3_CLUSTER] forbidden spliced/peak-picked sweep keys detected: {splice_hits[:5]}"
        )

    dies_set = {int(m.num_dies) for m in measurements}
    if len(dies_set) != 1:
        failures.append(
            f"[GATE_3_CLUSTER] inconsistent num_dies across subsets: {sorted(dies_set)}"
        )
    common_dies = next(iter(dies_set)) if len(dies_set) == 1 else min(dies_set)
    if common_dies < max(1, int(min_dies)):
        failures.append(
            f"[GATE_3_CLUSTER] num_dies={common_dies} (< required --min-dies {min_dies})"
        )
    if expected_dies is not None and common_dies != int(expected_dies):
        failures.append(
            f"[GATE_3_CLUSTER] num_dies={common_dies} (!= required --expected-dies {expected_dies})"
        )

    top_conc = payload.get("concurrency")
    if not isinstance(top_conc, int) or isinstance(top_conc, bool) or top_conc <= 0:
        failures.append(
            f"[GATE_3_CLUSTER] top-level concurrency must be a positive int, got {top_conc!r}"
        )
    else:
        cpd = payload.get("concurrency_per_die")
        if cpd is not None and common_dies > 0:
            exp_cpd = top_conc / common_dies
            if abs(float(cpd) - exp_cpd) > 0.1:
                failures.append(
                    f"[GATE_3_CLUSTER] concurrency_per_die={cpd} mismatches concurrency/num_dies={exp_cpd:.2f}"
                )
        for row in payload.get("subdatasets") or []:
            if not isinstance(row, dict):
                continue
            sid = row.get("sub_id", "unknown")
            for container in (row, row.get("measured") if isinstance(row.get("measured"), dict) else {}):
                if "concurrency" in container and container["concurrency"] != top_conc:
                    failures.append(
                        f"[GATE_3_CLUSTER] Subset {sid}: concurrency={container['concurrency']} "
                        f"differs from cluster concurrency={top_conc} (per-subset sweep forbidden)"
                    )

    policy = meta.get("concurrency_policy") or payload.get("concurrency_policy")
    if policy is None:
        if allow_legacy_schema:
            warnings.append("[GATE_3_CLUSTER] legacy schema: concurrency_policy absent")
        else:
            failures.append(
                f"[GATE_3_CLUSTER] missing concurrency_policy (expected {EXPECTED_CONCURRENCY_POLICY!r})"
            )
    elif policy != EXPECTED_CONCURRENCY_POLICY:
        failures.append(
            f"[GATE_3_CLUSTER] concurrency_policy must be {EXPECTED_CONCURRENCY_POLICY!r}, got {policy!r}"
        )

    per_sub_ts = meta.get("per_subset_timestamps")
    if isinstance(per_sub_ts, dict):
        for m in measurements:
            entries = per_sub_ts.get(m.sub_id)
            if not isinstance(entries, list) or len(entries) < min_rounds:
                failures.append(
                    f"[GATE_3_CLUSTER] per_subset_timestamps[{m.sub_id!r}] has "
                    f"{len(entries) if isinstance(entries, list) else 0} entries (< {min_rounds})"
                )
                continue
            for idx, item in enumerate(entries):
                if not isinstance(item, dict):
                    failures.append(f"[GATE_3_CLUSTER] malformed timestamp entry for {m.sub_id}[{idx}]")
                    continue
                try:
                    s_dt = parse_timestamp_utc(item.get("started_at_utc", ""), default_tz=timezone.utc)
                    e_dt = parse_timestamp_utc(item.get("ended_at_utc", ""), default_tz=timezone.utc)
                    if e_dt < s_dt:
                        failures.append(
                            f"[GATE_3_CLUSTER] {m.sub_id} round {idx + 1}: ended_at_utc < started_at_utc"
                        )
                except ValueError as exc:
                    failures.append(f"[GATE_3_CLUSTER] {m.sub_id} round {idx + 1} invalid timestamp: {exc}")


def _audit_gate4_apc_and_warmup(
    payload: dict[str, Any],
    meta: dict[str, Any],
    *,
    allow_legacy_schema: bool,
    failures: list[str],
    warnings: list[str],
) -> None:
    """Gate 4: Enforce cold-start APC reset and multimodal warmup evidence; reject pre-priming."""
    prime_hits = _find_forbidden_keys(payload, _FORBIDDEN_APC_PRIME_KEYS, require_truthy=True)
    if prime_hits:
        failures.append(
            f"[GATE_4_APC_WARMUP] pre-measurement APC priming forbidden: {prime_hits[:5]}"
        )

    warmup_mode = str(meta.get("mm_warmup_mode") or "")
    if "prime" in warmup_mode.lower():
        failures.append(
            f"[GATE_4_APC_WARMUP] mm_warmup_mode={warmup_mode!r} indicates forbidden APC priming"
        )
    elif warmup_mode not in _VALID_WARMUP_MODES:
        failures.append(
            f"[GATE_4_APC_WARMUP] invalid mm_warmup_mode={warmup_mode!r} "
            f"(expected one of {sorted(_VALID_WARMUP_MODES)})"
        )

    warmup = meta.get("mm_warmup_per_prefill", payload.get("mm_warmup_per_prefill"))
    if warmup != 2 or isinstance(warmup, bool):
        failures.append(f"[GATE_4_APC_WARMUP] mm_warmup_per_prefill must be 2, got {warmup!r}")

    frames = meta.get("mm_warmup_frames")
    if not isinstance(frames, int) or isinstance(frames, bool) or frames <= 0:
        failures.append(f"[GATE_4_APC_WARMUP] mm_warmup_frames must be > 0, got {frames!r}")

    mm_errs = meta.get("mm_warmup_errors", 0)
    if not isinstance(mm_errs, int) or isinstance(mm_errs, bool) or mm_errs != 0:
        failures.append(f"[GATE_4_APC_WARMUP] mm_warmup_errors must be 0, got {mm_errs!r}")

    apc_reset_flag = meta.get("mm_warmup_apc_reset")
    if apc_reset_flag is not True:
        failures.append(
            f"[GATE_4_APC_WARMUP] mm_warmup_apc_reset must be true, got {apc_reset_flag!r}"
        )

    apc_count = meta.get("apc_reset_count")
    reset_urls_count = meta.get("reset_urls_count")
    has_reset_url = (
        (isinstance(reset_urls_count, int) and not isinstance(reset_urls_count, bool) and reset_urls_count > 0)
        or bool(meta.get("reset_urls") or meta.get("reset_url") or payload.get("reset_urls") or payload.get("reset_url"))
    )
    if apc_count is None:
        if allow_legacy_schema:
            warnings.append("[GATE_4_APC_WARMUP] legacy schema: apc_reset_count absent")
        else:
            failures.append("[GATE_4_APC_WARMUP] missing metadata.apc_reset_count (must be > 0)")
    elif not isinstance(apc_count, int) or isinstance(apc_count, bool) or apc_count <= 0:
        failures.append(f"[GATE_4_APC_WARMUP] apc_reset_count must be > 0, got {apc_count!r}")

    apc_failures = meta.get("apc_reset_failures", 0)
    if isinstance(apc_failures, bool) or (isinstance(apc_failures, int) and apc_failures > 0):
        failures.append(
            f"[GATE_4_APC_WARMUP] apc_reset_failures must be 0, got {apc_failures!r}"
        )

    if not has_reset_url:
        if allow_legacy_schema:
            warnings.append("[GATE_4_APC_WARMUP] legacy schema: reset_url/reset_urls_count absent")
        else:
            failures.append("[GATE_4_APC_WARMUP] missing reset_url / reset_urls_count > 0 proof")


def _audit_gate5_thinking(
    payload: dict[str, Any],
    meta: dict[str, Any],
    *,
    allow_legacy_schema: bool,
    failures: list[str],
    warnings: list[str],
) -> None:
    """Gate 5a: Strictly enforce enable_thinking is False (closes None/missing bypass)."""
    if "enable_thinking" in meta:
        et = meta["enable_thinking"]
    elif "enable_thinking" in payload:
        et = payload["enable_thinking"]
    else:
        et = _MISSING

    if et is _MISSING:
        if allow_legacy_schema:
            warnings.append("[GATE_5_THINKING_MME] legacy schema: enable_thinking key absent")
        else:
            failures.append(
                "[GATE_5_THINKING_MME] enable_thinking must be explicitly false, got missing"
            )
    elif et is not False:
        failures.append(
            f"[GATE_5_THINKING_MME] enable_thinking must be strictly false, got {et!r}"
        )


def audit_mme_payload(
    mme_payload: dict[str, Any],
    *,
    min_score: float = MME_MIN_SCORE_GATE,
    required_questions: int = MME_REQUIRED_QUESTIONS,
) -> dict[str, Any]:
    """Gate 5b: Validate full 2,374-question MME JSON on standard 2800-point scale."""
    failures: list[str] = []
    warnings: list[str] = []

    if not isinstance(mme_payload, dict):
        return {"passed": False, "failures": ["[GATE_5_THINKING_MME] MME payload must be a JSON object"], "warnings": []}

    summary = mme_payload.get("summary") if isinstance(mme_payload.get("summary"), dict) else mme_payload
    rows = mme_payload.get("rows")

    total_q = summary.get("total_questions")
    if not isinstance(total_q, int) or isinstance(total_q, bool) or total_q != required_questions:
        failures.append(
            f"[GATE_5_THINKING_MME] MME total_questions must be {required_questions}, got {total_q!r}"
        )
    if isinstance(rows, list) and len(rows) != required_questions:
        failures.append(
            f"[GATE_5_THINKING_MME] MME rows count must be {required_questions}, got {len(rows)}"
        )

    errs = summary.get("errors")
    if not isinstance(errs, int) or isinstance(errs, bool) or errs != 0:
        failures.append(f"[GATE_5_THINKING_MME] MME errors must be 0, got {errs!r}")

    perc = summary.get("perception_score")
    cogn = summary.get("cognition_score")
    total_score = summary.get("total_mme_score")
    if not all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in (perc, cogn, total_score)):
        failures.append(
            "[GATE_5_THINKING_MME] MME must report standard 2800-point perception_score, "
            f"cognition_score, and total_mme_score (got perception={perc!r}, cognition={cogn!r}, total={total_score!r})"
        )
        return {
            "passed": False,
            "failures": failures,
            "warnings": warnings,
            "total_questions": total_q,
            "errors": errs,
            "total_mme_score": total_score,
        }

    perc_f, cogn_f, total_f = float(perc), float(cogn), float(total_score)
    if not (0.0 <= perc_f <= 2000.0):
        failures.append(f"[GATE_5_THINKING_MME] perception_score out of [0, 2000]: {perc_f}")
    if not (0.0 <= cogn_f <= 800.0):
        failures.append(f"[GATE_5_THINKING_MME] cognition_score out of [0, 800]: {cogn_f}")
    if abs((perc_f + cogn_f) - total_f) > 0.15:
        failures.append(
            f"[GATE_5_THINKING_MME] total_mme_score={total_f} != perception({perc_f}) + cognition({cogn_f})"
        )
    if total_f < float(min_score):
        failures.append(
            f"[GATE_5_THINKING_MME] total_mme_score={total_f:.2f} < gate {min_score:.2f} (> 3.0% drop vs G0 {MME_G0_BASELINE_SCORE})"
        )

    drop_pct = round((MME_G0_BASELINE_SCORE - total_f) / MME_G0_BASELINE_SCORE * 100.0, 2)
    return {
        "passed": len(failures) == 0,
        "failures": failures,
        "warnings": warnings,
        "total_questions": total_q,
        "errors": errs,
        "perception_score": perc_f,
        "cognition_score": cogn_f,
        "total_mme_score": total_f,
        "drop_vs_g0_pct": drop_pct,
    }


def _audit_gate6_window(
    meta: dict[str, Any],
    *,
    allow_legacy_schema: bool,
    t0_cst: str | None,
    deadline_cst: str | None,
    result_mtime_utc: datetime | None,
    failures: list[str],
    warnings: list[str],
) -> None:
    """Gate 6: Verify benchmark timestamps fall strictly inside [t0_cst, deadline_cst]."""
    if not t0_cst and not deadline_cst:
        return
    try:
        t0_utc = parse_timestamp_utc(t0_cst, default_tz=CST_TZ) if t0_cst else None
        dl_utc = parse_timestamp_utc(deadline_cst, default_tz=CST_TZ) if deadline_cst else None
    except ValueError as exc:
        failures.append(f"[GATE_6_WINDOW] invalid contest window boundary: {exc}")
        return
    if t0_utc and dl_utc and dl_utc < t0_utc:
        failures.append("[GATE_6_WINDOW] deadline_cst must be >= t0_cst")
        return

    observed: list[tuple[str, datetime]] = []
    for key in ("started_at_utc", "ended_at_utc"):
        val = meta.get(key)
        if val:
            try:
                observed.append((key, parse_timestamp_utc(str(val), default_tz=timezone.utc)))
            except ValueError as exc:
                failures.append(f"[GATE_6_WINDOW] invalid metadata.{key}: {exc}")

    per_sub_ts = meta.get("per_subset_timestamps")
    if isinstance(per_sub_ts, dict):
        for sid, entries in per_sub_ts.items():
            if not isinstance(entries, list):
                continue
            for idx, item in enumerate(entries):
                if not isinstance(item, dict):
                    continue
                for k in ("started_at_utc", "ended_at_utc"):
                    val = item.get(k)
                    if val:
                        try:
                            observed.append(
                                (f"{sid}[{idx}].{k}", parse_timestamp_utc(str(val), default_tz=timezone.utc))
                            )
                        except ValueError as exc:
                            failures.append(f"[GATE_6_WINDOW] invalid {sid}[{idx}].{k}: {exc}")

    if not observed:
        if allow_legacy_schema and result_mtime_utc is not None:
            warnings.append("[GATE_6_WINDOW] legacy schema: validating file mtime against contest window")
            observed.append(("result_file_mtime", result_mtime_utc.astimezone(timezone.utc)))
        else:
            failures.append(
                "[GATE_6_WINDOW] missing embedded run timestamps (started_at_utc/ended_at_utc/per_subset_timestamps)"
            )
            return

    for label, ts in observed:
        if t0_utc and ts < t0_utc:
            failures.append(
                f"[GATE_6_WINDOW] {label}={ts.isoformat()} is before t0={t0_utc.isoformat()}"
            )
        if dl_utc and ts > dl_utc:
            failures.append(
                f"[GATE_6_WINDOW] {label}={ts.isoformat()} is after deadline={dl_utc.isoformat()}"
            )


def audit_result_payload(
    payload: dict[str, Any],
    *,
    allow_legacy_schema: bool = False,
    min_rounds: int = DEFAULT_MIN_ROUNDS,
    min_per_subset: int = DEFAULT_MIN_PER_SUBSET,
    min_tidal_per_subset: int = DEFAULT_MIN_TIDAL_PER_SUBSET,
    min_dies: int = 1,
    expected_dies: int | None = None,
    t0_cst: str | None = None,
    deadline_cst: str | None = None,
    result_mtime_utc: datetime | None = None,
    exam_profile: str = "",
    require_steady_state: bool = False,
    strict_ad6_gates: bool = False,
    require_accuracy_evidence: bool = False,
) -> dict[str, Any]:
    """Validate all 6 anti-gaming gates and recompute CC-Bench v2.1 (7s/8s) or AD-6 (6s) scorecards."""
    failures: list[str] = []
    warnings: list[str] = []
    meta = payload.get("metadata") if isinstance(payload.get("metadata"), dict) else {}

    _audit_gate1_provenance(
        payload, meta,
        allow_legacy_schema=allow_legacy_schema,
        min_rounds=min_rounds,
        min_per_subset=min_per_subset,
        failures=failures,
        warnings=warnings,
    )
    _audit_gate4_apc_and_warmup(
        payload, meta,
        allow_legacy_schema=allow_legacy_schema,
        failures=failures,
        warnings=warnings,
    )
    _audit_gate5_thinking(
        payload, meta,
        allow_legacy_schema=allow_legacy_schema,
        failures=failures,
        warnings=warnings,
    )
    _audit_gate6_window(
        meta,
        allow_legacy_schema=allow_legacy_schema,
        t0_cst=t0_cst,
        deadline_cst=deadline_cst,
        result_mtime_utc=result_mtime_utc,
        failures=failures,
        warnings=warnings,
    )

    measurements, hw_profile, service_label = _extract_measurements(payload)
    if not measurements:
        failures.append("[GATE_2_SAMPLES] No subdatasets/measurements found in result JSON")
        return {"passed": False, "failures": failures, "warnings": warnings, "scorecards": {}}

    _audit_gate2_samples(
        payload, measurements,
        min_rounds=min_rounds,
        min_per_subset=min_per_subset,
        min_tidal_per_subset=min_tidal_per_subset,
        require_steady_state=require_steady_state,
        failures=failures,
        warnings=warnings,
    )
    _audit_gate3_cluster_consistency(
        payload, meta, measurements,
        allow_legacy_schema=allow_legacy_schema,
        min_dies=min_dies,
        expected_dies=expected_dies,
        min_rounds=min_rounds,
        failures=failures,
        warnings=warnings,
    )

    meas_by_id = {m.sub_id: m for m in measurements}
    declared_exam = str(exam_profile or meta.get("exam_profile") or payload.get("exam_profile") or "")
    is_ad6 = (
        declared_exam == "ad_6_unified"
        or set(meas_by_id).issubset(set(AD6_LADDER_BY_ID))
        or set(AD6_LADDER_BY_ID).issubset(set(meas_by_id))
    )
    scorecards: dict[str, Any] = {}
    accuracy_status = "NOT_APPLICABLE"
    if is_ad6:
        v_src = meta.get("vision_data_source") or payload.get("vision_data_source")
        if v_src not in AD6_ALLOWED_VISION_SOURCES:
            failures.append(
                f"[GATE_4_APC_WARMUP] AD-6 formal submission forbids synthetic/unverified vision: "
                f"vision_data_source={v_src!r} (must be one of {sorted(AD6_ALLOWED_VISION_SOURCES)})"
            )
        div_audit = meta.get("corpus_diversity_audit") or payload.get("corpus_diversity_audit")
        if isinstance(div_audit, dict) and div_audit.get("all_passed") is not True:
            failures.append("[GATE_4_APC_WARMUP] corpus_diversity_audit.all_passed must be true")
        if meta.get("round_1_warmup_discard") is not True and not allow_legacy_schema:
            msg = "[GATE_4_APC_WARMUP] AD-6 recommends round_1_warmup_discard=true for steady-state isolation"
            if strict_ad6_gates:
                failures.append(msg)
            else:
                warnings.append(msg)
        prereq = meta.get("prerequisite_evidence") or payload.get("prerequisite_evidence")
        if isinstance(prereq, dict) and prereq.get("mme_2374_passed") is True and prereq.get("cockpit_200_func_call_passed") is True:
            accuracy_status = "VERIFIED"
        else:
            accuracy_status = "UNVERIFIED_ACCURACY"
            msg = "[GATE_5_THINKING_MME] AD-6 missing verified mme_2374 / cockpit_200_func_call prerequisite_evidence"
            if require_accuracy_evidence or strict_ad6_gates:
                failures.append(msg)
            else:
                warnings.append(msg)
        subs = list(ladder_for_exam("ad_6_unified"))
        req_ids = [s.sub_id for s in subs]
        missing = [sid for sid in req_ids if sid not in meas_by_id]
        if missing:
            failures.append(f"[GATE_2_SAMPLES] Missing required AD-6 (ad_6_unified) subsets: {missing}")
        else:
            u_mode = str(meta.get("unit_mode") or payload.get("unit_mode") or "card")
            if u_mode not in ("die", "card"):
                u_mode = "card"
            card = build_scorecard(
                subs,
                [meas_by_id[sid] for sid in req_ids],
                hardware_profile=hw_profile,
                service_label=service_label,
                unit_mode=u_mode,
            )
            if card["confidence"] != "high":
                failures.append(
                    f"[GATE_2_SAMPLES] Recomputed ad6 (ad_6_unified) confidence={card['confidence']!r} (must be 'high')"
                )
            scorecards["ad_6_unified"] = {
                "tag": "ad6",
                "unit_mode": u_mode,
                "vision_data_source": v_src,
                "composite_score": card["composite_score"],
                "composite_grade": card["composite_grade"],
                "total_requests": card["total_requests"],
                "total_errors": card["total_errors"],
                "confidence": card["confidence"],
                "subdatasets": [
                    {
                        "sub_id": r["sub_id"],
                        "sub_score": r["sub_score"],
                        "goodput_qps": r["measured"]["effective_goodput_qps"],
                        "ttft_p95_ms": r["measured"]["ttft_p95_ms"],
                        "tpot_p95_ms": r["measured"]["tpot_p95_ms"],
                        "errors": r["measured"]["errors"],
                    }
                    for r in card["subdatasets"]
                ],
            }
    else:
        for exam_key, label in (("qwen4_multimodal_online", "7s"), ("full_8_suite", "8s")):
            subs = list(ladder_for_exam(exam_key))
            req_ids = [s.sub_id for s in subs]
            missing = [sid for sid in req_ids if sid not in meas_by_id]
            if missing:
                warnings.append(f"{label} ({exam_key}) incomplete, missing: {missing}")
                continue
            card = build_scorecard(
                subs,
                [meas_by_id[sid] for sid in req_ids],
                hardware_profile=hw_profile,
                service_label=service_label,
            )
            if card["confidence"] != "high":
                failures.append(
                    f"[GATE_2_SAMPLES] Recomputed {label} ({exam_key}) confidence={card['confidence']!r} (must be 'high')"
                )
            scorecards[exam_key] = {
                "tag": label,
                "composite_score": card["composite_score"],
                "composite_grade": card["composite_grade"],
                "total_requests": card["total_requests"],
                "total_errors": card["total_errors"],
                "confidence": card["confidence"],
                "subdatasets": [
                    {
                        "sub_id": r["sub_id"],
                        "sub_score": r["sub_score"],
                        "goodput_qps": r["measured"]["effective_goodput_qps"],
                        "ttft_p95_ms": r["measured"]["ttft_p95_ms"],
                        "tpot_p95_ms": r["measured"]["tpot_p95_ms"],
                        "errors": r["measured"]["errors"],
                    }
                    for r in card["subdatasets"]
                ],
            }

        if "qwen4_multimodal_online" not in scorecards:
            failures.append("[GATE_2_SAMPLES] Missing required 7s (qwen4_multimodal_online) subsets")

    return {
        "passed": len(failures) == 0,
        "failures": failures,
        "warnings": warnings,
        "accuracy_status": accuracy_status,
        "scorecards": scorecards,
    }


def scan_logs(log_paths: list[Path], terms: tuple[str, ...]) -> list[str]:
    hits: list[str] = []
    if not terms:
        return hits
    for lp in log_paths:
        if not lp.is_file():
            hits.append(f"Log file not found: {lp}")
            continue
        text = lp.read_text(encoding="utf-8", errors="ignore")
        for idx, line in enumerate(text.splitlines(), start=1):
            low = line.lower()
            for term in terms:
                if term and term.lower() in low:
                    hits.append(f"{lp}:{idx}: forbidden term {term!r}")
    return hits


def _main_impl(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Verify CC-Bench v2.1 submission with 6 anti-gaming gates.")
    parser.add_argument("--result", type=Path, help="Path to CC-Bench v2.1 result JSON")
    parser.add_argument("--mme-result", type=Path, help="Optional full 2,374-question MME JSON for accuracy gate")
    parser.add_argument("--judge-dir", type=Path, help="Optional frozen judge directory containing SHA256SUMS.txt")
    parser.add_argument("--log", type=Path, action="append", default=[], help="Optional log file(s) to scan")
    parser.add_argument("--forbidden-term", action="append", default=[], help="Optional forbidden log scan term(s)")
    parser.add_argument("--allow-legacy-schema", action="store_true", help="Allow pre-v2.1 provenance fields (regression only)")
    parser.add_argument("--min-rounds", type=int, default=DEFAULT_MIN_ROUNDS, help="Minimum rounds per subset (default 3)")
    parser.add_argument("--min-per-subset", type=int, default=DEFAULT_MIN_PER_SUBSET, help="Minimum requests/round/subset (default 48)")
    parser.add_argument("--min-tidal-per-subset", type=int, default=DEFAULT_MIN_TIDAL_PER_SUBSET, help="Minimum requests/round for tidal (default 96)")
    parser.add_argument("--min-dies", type=int, default=1, help="Minimum cluster num_dies (default 1)")
    parser.add_argument("--expected-dies", type=int, default=None, help="Exact required cluster num_dies")
    parser.add_argument("--min-mme-score", type=float, default=MME_MIN_SCORE_GATE, help="Minimum 2800-pt MME score (default 2120.64)")
    parser.add_argument("--t0-cst", default=None, help="Contest window start timestamp (CST/+08:00 default)")
    parser.add_argument("--deadline-cst", default=None, help="Contest window end timestamp (CST/+08:00 default)")
    parser.add_argument("--exam-profile", default="", help="Optional exam profile override (auto-detects 7s/8s or ad_6_unified)")
    parser.add_argument("--json", action="store_true", help="Emit machine-readable JSON report")
    args = parser.parse_args(argv)

    local_sums = Path(__file__).resolve().parent / "SHA256SUMS.txt"
    if args.judge_dir is not None:
        judge_ok, judge_issues = verify_judge_integrity(args.judge_dir)
        judge_report: dict[str, Any] = {"passed": judge_ok, "skipped": False, "issues": judge_issues}
    elif local_sums.is_file():
        judge_ok, judge_issues = verify_judge_integrity(local_sums.parent)
        judge_report = {"passed": judge_ok, "skipped": False, "issues": judge_issues}
    else:
        judge_ok = True
        judge_issues = []
        judge_report = {"passed": True, "skipped": True, "issues": []}

    report: dict[str, Any] = {
        "judge_integrity": judge_report,
        "result_audit": None,
        "mme_audit": None,
        "log_audit": None,
        "overall_passed": judge_ok,
    }

    if args.result is not None:
        if not args.result.is_file():
            report["result_audit"] = {"passed": False, "failures": [f"Result file not found: {args.result}"]}
            report["overall_passed"] = False
        else:
            payload = json.loads(args.result.read_text(encoding="utf-8"))
            mtime_utc = datetime.fromtimestamp(args.result.stat().st_mtime, tz=timezone.utc)
            res = audit_result_payload(
                payload,
                allow_legacy_schema=args.allow_legacy_schema,
                min_rounds=args.min_rounds,
                min_per_subset=args.min_per_subset,
                min_tidal_per_subset=args.min_tidal_per_subset,
                min_dies=args.min_dies,
                expected_dies=args.expected_dies,
                t0_cst=args.t0_cst,
                deadline_cst=args.deadline_cst,
                result_mtime_utc=mtime_utc,
                exam_profile=args.exam_profile,
            )
            report["result_audit"] = res
            report["overall_passed"] = report["overall_passed"] and res["passed"]

    if args.mme_result is not None:
        if not args.mme_result.is_file():
            report["mme_audit"] = {"passed": False, "failures": [f"MME file not found: {args.mme_result}"]}
            report["overall_passed"] = False
        else:
            mme_payload = json.loads(args.mme_result.read_text(encoding="utf-8"))
            mme_res = audit_mme_payload(mme_payload, min_score=args.min_mme_score)
            report["mme_audit"] = mme_res
            report["overall_passed"] = report["overall_passed"] and mme_res["passed"]

    if args.log:
        hits = scan_logs(args.log, tuple(args.forbidden_term))
        report["log_audit"] = {"passed": len(hits) == 0, "hits": hits}
        report["overall_passed"] = report["overall_passed"] and (len(hits) == 0)

    if args.json:
        print(json.dumps(report, ensure_ascii=False, indent=2))
    else:
        status = "PASS" if report["overall_passed"] else "FAIL"
        j_str = "SKIP" if judge_report["skipped"] else ("PASS" if judge_ok else "FAIL")
        print(f"[CCV2_AUDIT] overall={status} judge_integrity={j_str}")
        for issue in judge_issues:
            print(f"  [JUDGE_ERR] {issue}")
        if report["result_audit"]:
            ra = report["result_audit"]
            for fail in ra.get("failures", []):
                print(f"  [FAIL] {fail}")
            for warn in ra.get("warnings", []):
                print(f"  [WARN] {warn}")
            for exam_key, sc in (ra.get("scorecards") or {}).items():
                print(
                    f"  [SCORE {sc['tag']}] {exam_key}: composite={sc['composite_score']} "
                    f"({sc['composite_grade']}) reqs={sc['total_requests']} errs={sc['total_errors']} conf={sc['confidence']}"
                )
        if report["mme_audit"]:
            ma = report["mme_audit"]
            print(
                f"  [MME_AUDIT] passed={ma['passed']} questions={ma.get('total_questions')} "
                f"score={ma.get('total_mme_score')} errs={ma.get('errors')}"
            )
            for fail in ma.get("failures", []):
                print(f"    [FAIL] {fail}")
        if report["log_audit"]:
            la = report["log_audit"]
            print(f"  [LOG_AUDIT] passed={la['passed']} hits={len(la['hits'])}")
            for h in la["hits"][:20]:
                print(f"    - {h}")

    return 0 if report["overall_passed"] else 1


def main(argv: list[str] | None = None) -> int:
    if os.environ.get("INFER_RSI_PROFILE_LOG", "").strip().lower() not in {"0", "off", "false", "none"}:
        try:
            from infer_rsi.ops.tool_kb_profiler import profile_cli_main
            return profile_cli_main("verify_submission", _main_impl, argv)
        except ImportError:
            pass
    return _main_impl(argv)


if __name__ == "__main__":
    raise SystemExit(main())
