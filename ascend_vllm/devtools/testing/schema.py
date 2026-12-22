# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""Data models for the Red-Green Postmortem Replay Test Suite."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from ascend_vllm.devtools.core.types import CheckFinding, ExitCode, ReportEnvelope, Severity


@dataclass(frozen=True)
class CaseExecutionResult:
    """Normalized execution result returned by a single postmortem case probe."""

    exit_code: int
    codes: tuple[str, ...] = ()
    detail: str = ""


@dataclass(frozen=True)
class PostmortemCase:
    """Declarative Red (must-block) or Green (must-pass) postmortem replay test case."""

    case_id: str
    polarity: str  # "RED" (must-block) | "GREEN" (must-pass)
    domain: str  # advisor | spec | bench | verify | ops | trace
    title: str
    incident_ref: str
    expected_exit_codes: tuple[int, ...]
    expected_codes: tuple[str, ...]
    run_fn: Callable[[], CaseExecutionResult]


@dataclass(frozen=True)
class CaseOutcome:
    """Recorded pass/fail verdict for one replayed postmortem case."""

    case_id: str
    polarity: str
    domain: str
    title: str
    incident_ref: str
    passed: bool
    actual_exit_code: int
    matched_codes: tuple[str, ...]
    missing_codes: tuple[str, ...]
    detail: str
    duration_ms: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "case_id": self.case_id,
            "polarity": self.polarity,
            "domain": self.domain,
            "title": self.title,
            "incident_ref": self.incident_ref,
            "passed": self.passed,
            "actual_exit_code": self.actual_exit_code,
            "matched_codes": list(self.matched_codes),
            "missing_codes": list(self.missing_codes),
            "detail": self.detail,
            "duration_ms": self.duration_ms,
        }


@dataclass(frozen=True)
class RedGreenReport:
    """Aggregate Red-Green Postmortem Replay Suite report."""

    outcomes: tuple[CaseOutcome, ...] = field(default_factory=tuple)

    @property
    def red_total(self) -> int:
        return sum(1 for o in self.outcomes if o.polarity == "RED")

    @property
    def red_passed(self) -> int:
        return sum(1 for o in self.outcomes if o.polarity == "RED" and o.passed)

    @property
    def green_total(self) -> int:
        return sum(1 for o in self.outcomes if o.polarity == "GREEN")

    @property
    def green_passed(self) -> int:
        return sum(1 for o in self.outcomes if o.polarity == "GREEN" and o.passed)

    @property
    def all_passed(self) -> bool:
        return len(self.outcomes) > 0 and all(o.passed for o in self.outcomes)

    def to_envelope(self) -> ReportEnvelope:
        findings: list[CheckFinding] = []
        for o in self.outcomes:
            if not o.passed:
                findings.append(
                    CheckFinding(
                        code=f"SELFTEST_{o.polarity}_REGRESSION",
                        severity=Severity.ERROR,
                        title=f"{o.case_id} ({o.polarity}) regressed: {o.title}",
                        message=(
                            f"exit={o.actual_exit_code}, missing_codes={list(o.missing_codes)}, "
                            f"detail={o.detail}"
                        ),
                        remediation=f"Inspect {o.domain} guardrail for incident {o.incident_ref}.",
                    )
                )
        return ReportEnvelope(
            domain="testing",
            action="selftest",
            status="PASS" if self.all_passed else "FAIL",
            exit_code=ExitCode.OK if self.all_passed else ExitCode.FAIL,
            summary=(
                f"Red-Green postmortem replay: RED {self.red_passed}/{self.red_total}, "
                f"GREEN {self.green_passed}/{self.green_total}"
            ),
            findings=findings,
            data={
                "total": len(self.outcomes),
                "passed": sum(1 for o in self.outcomes if o.passed),
                "failed": sum(1 for o in self.outcomes if not o.passed),
                "red_passed": self.red_passed,
                "red_total": self.red_total,
                "green_passed": self.green_passed,
                "green_total": self.green_total,
                "outcomes": [o.to_dict() for o in self.outcomes],
            },
        )
