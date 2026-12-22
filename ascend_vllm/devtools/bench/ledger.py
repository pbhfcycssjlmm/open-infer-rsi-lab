# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Same-host-enforced benchmark comparator and persistent JSON ledger."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from ascend_vllm.devtools.bench.proofs import verify_proof_compatibility
from ascend_vllm.devtools.bench.schema import BenchArmMetrics
from ascend_vllm.devtools.core.types import CheckFinding, ReportEnvelope, Severity


def compare_bench_arms(
    baseline: BenchArmMetrics,
    candidate: BenchArmMetrics,
    *,
    min_gain_pct: float = 0.0,
) -> ReportEnvelope:
    """Compare candidate vs baseline enforcing strict same-host provenance."""
    findings: list[CheckFinding] = []
    b_hp = baseline.host_profile.strip().lower()
    c_hp = candidate.host_profile.strip().lower()

    if not b_hp or not c_hp or b_hp != c_hp:
        findings.append(
            CheckFinding(
                code="BENCH_HOST_PROFILE_MISMATCH",
                severity=Severity.ERROR,
                title="Cross-host delta forbidden",
                message=f"Refusing to compute delta across distinct hosts: baseline={baseline.host_profile!r} vs candidate={candidate.host_profile!r}.",
                evidence={"baseline_host": baseline.host_profile, "candidate_host": candidate.host_profile},
                remediation="Re-measure baseline and candidate on the exact same host_profile before computing deltas.",
            )
        )
        return ReportEnvelope.from_findings(
            domain="bench",
            action="compare",
            findings=findings,
            host_profile=candidate.host_profile,
            data={"baseline": baseline.to_dict(), "candidate": candidate.to_dict()},
        )

    if candidate.errors > 0:
        findings.append(
            CheckFinding(
                code="BENCH_NONZERO_ERRORS",
                severity=Severity.ERROR,
                title="Candidate run recorded serving errors",
                message=f"Candidate {candidate.arm!r} had {candidate.errors} errors (must be 0).",
                evidence={"errors": candidate.errors},
                remediation="Inspect server logs and re-run cleanly with errors=0.",
            )
        )

    if baseline.tok_s_per_die <= 0:
        raise ValueError("baseline.tok_s_per_die must be positive")
    delta_pct = round((candidate.tok_s_per_die / baseline.tok_s_per_die - 1.0) * 100.0, 2)
    tpot_delta = (
        round((candidate.tpot_ms / baseline.tpot_ms - 1.0) * 100.0, 2)
        if baseline.tpot_ms and candidate.tpot_ms
        else None
    )

    findings.append(
        CheckFinding(
            code="BENCH_SAME_HOST_OK",
            severity=Severity.OK,
            title="Same-host provenance verified",
            message=f"Both arms measured on host_profile={candidate.host_profile} (c={candidate.concurrency}).",
        )
    )
    findings.append(
        CheckFinding(
            code="BENCH_THROUGHPUT_DELTA",
            severity=Severity.OK if delta_pct >= min_gain_pct else Severity.WARN,
            title="Per-die throughput delta",
            message=f"{candidate.arm} vs {baseline.arm}: {baseline.tok_s_per_die} -> {candidate.tok_s_per_die} tok/s/die ({delta_pct:+.2f}%).",
            evidence={"delta_pct": delta_pct, "tpot_delta_pct": tpot_delta},
        )
    )
    return ReportEnvelope.from_findings(
        domain="bench",
        action="compare",
        findings=findings,
        host_profile=candidate.host_profile,
        data={
            "baseline": baseline.to_dict(),
            "candidate": candidate.to_dict(),
            "tok_s_per_die_delta_pct": delta_pct,
            "tpot_delta_pct": tpot_delta,
        },
    )


def _parse_arm_dict(obj: dict[str, Any]) -> BenchArmMetrics:
    return BenchArmMetrics(
        arm=str(obj["arm"]),
        host_profile=str(obj["host_profile"]),
        concurrency=int(obj["concurrency"]),
        tok_s=float(obj["tok_s"]),
        dies=int(obj.get("dies", 1)),
        ttft_p95_ms=float(obj["ttft_p95_ms"]) if obj.get("ttft_p95_ms") is not None else None,
        tpot_ms=float(obj["tpot_ms"]) if obj.get("tpot_ms") is not None else None,
        al=float(obj["al"]) if obj.get("al") is not None else None,
        errors=int(obj.get("errors", 0)),
        commit_sha=str(obj.get("commit_sha", "")),
        notes=str(obj.get("notes", "")),
    )


def load_bench_arms(path: str | Path) -> list[BenchArmMetrics]:
    """Load one or more ``BenchArmMetrics`` from either a flat arm JSON or ``mallm bench run`` envelope."""
    obj: Any = json.loads(Path(path).read_text(encoding="utf-8"))
    if isinstance(obj, list):
        return [_parse_arm_dict(item) for item in obj]
    if isinstance(obj, dict) and isinstance(obj.get("data"), dict) and isinstance(obj["data"].get("arms"), list):
        return [_parse_arm_dict(item) for item in obj["data"]["arms"]]
    return [_parse_arm_dict(obj)]


def load_bench_proof(path: str | Path) -> dict[str, Any] | None:
    """Return optional tri-digest ``proof`` dict from a ``mallm bench run`` JSON."""
    obj: Any = json.loads(Path(path).read_text(encoding="utf-8"))
    if isinstance(obj, dict) and isinstance(obj.get("data"), dict) and isinstance(obj["data"].get("proof"), dict):
        return dict(obj["data"]["proof"])
    if isinstance(obj, dict) and isinstance(obj.get("proof"), dict):
        return dict(obj["proof"])
    return None


def load_bench_arm(path: str | Path) -> BenchArmMetrics:
    """Load a single ``BenchArmMetrics`` JSON payload."""
    arms = load_bench_arms(path)
    if not arms:
        raise ValueError(f"No benchmark arm entries found in {path}")
    return arms[0]


def compare_bench_runs(
    baseline_arms: list[BenchArmMetrics],
    candidate_arms: list[BenchArmMetrics],
    *,
    min_gain_pct: float = 0.0,
    baseline_proof: dict[str, Any] | None = None,
    candidate_proof: dict[str, Any] | None = None,
    allow_harness_diff: bool = False,
) -> ReportEnvelope:
    """Compare single-arm or multi-concurrency ``mallm bench run`` outputs with strict host & proof isolation."""
    proof_findings = verify_proof_compatibility(
        baseline_proof, candidate_proof, allow_harness_diff=allow_harness_diff
    )
    if len(baseline_arms) == 1 and len(candidate_arms) == 1:
        sub = compare_bench_arms(baseline_arms[0], candidate_arms[0], min_gain_pct=min_gain_pct)
        if not proof_findings:
            return sub
        return ReportEnvelope.from_findings(
            domain="bench",
            action="compare",
            findings=[*proof_findings, *sub.findings],
            host_profile=sub.host_profile,
            data={**sub.data, "proof_checked": True},
        )
    base_by_c = {a.concurrency: a for a in baseline_arms}
    cand_by_c = {a.concurrency: a for a in candidate_arms}
    common_cs = sorted(set(base_by_c) & set(cand_by_c))
    if not common_cs:
        return ReportEnvelope.from_findings(
            domain="bench",
            action="compare",
            findings=[
                CheckFinding(
                    code="BENCH_NO_MATCHING_CONCURRENCY",
                    severity=Severity.ERROR,
                    title="No overlapping concurrency levels",
                    message=f"baseline={sorted(base_by_c)} vs candidate={sorted(cand_by_c)}.",
                    remediation="Run baseline and candidate across matching --concurrencies.",
                )
            ],
            host_profile=candidate_arms[0].host_profile if candidate_arms else None,
        )
    all_findings: list[CheckFinding] = list(proof_findings)
    rows: list[dict[str, Any]] = []
    host_prof = candidate_arms[0].host_profile
    for c in common_cs:
        sub = compare_bench_arms(base_by_c[c], cand_by_c[c], min_gain_pct=min_gain_pct)
        if any(f.code == "BENCH_HOST_PROFILE_MISMATCH" for f in sub.findings):
            return sub
        rows.append({"concurrency": c, **sub.data})
        for f in sub.findings:
            if f.code == "BENCH_SAME_HOST_OK" and any(x.code == "BENCH_SAME_HOST_OK" for x in all_findings):
                continue
            all_findings.append(
                CheckFinding(
                    code=f.code,
                    severity=f.severity,
                    title=f"c={c}: {f.title}",
                    message=f.message,
                    evidence={**f.evidence, "concurrency": c},
                    remediation=f.remediation,
                )
            )
    return ReportEnvelope.from_findings(
        domain="bench",
        action="compare",
        findings=all_findings,
        host_profile=host_prof,
        data={"rows": rows},
    )
