# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Zero-dependency typed SDK contracts shared across all devtools domains."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from enum import Enum, IntEnum
from typing import Any

SCHEMA_VERSION = "1.0.0"


class Severity(str, Enum):
    """Diagnostic severity level for SDK check findings."""

    OK = "ok"
    INFO = "info"
    WARN = "warn"
    ERROR = "error"


class ExitCode(IntEnum):
    """Deterministic CLI exit codes shared by every devtools subcommand."""

    OK = 0
    WARN = 1
    FAIL = 2


@dataclass(frozen=True)
class CheckFinding:
    """One atomic diagnostic or guardrail evaluation item."""

    code: str
    severity: Severity
    title: str
    message: str
    evidence: dict[str, Any] = field(default_factory=dict)
    remediation: str = ""

    def to_dict(self) -> dict[str, Any]:
        out = asdict(self)
        out["severity"] = self.severity.value
        return out


@dataclass
class ReportEnvelope:
    """Uniform machine-readable envelope returned by SDK operations."""

    domain: str
    action: str
    status: str
    exit_code: ExitCode
    profile: str | None = None
    host_profile: str | None = None
    summary: str = ""
    findings: list[CheckFinding] = field(default_factory=list)
    data: dict[str, Any] = field(default_factory=dict)
    schema_version: str = SCHEMA_VERSION

    @classmethod
    def from_findings(
        cls,
        *,
        domain: str,
        action: str,
        findings: list[CheckFinding],
        profile: str | None = None,
        host_profile: str | None = None,
        data: dict[str, Any] | None = None,
    ) -> ReportEnvelope:
        n_err = sum(1 for f in findings if f.severity is Severity.ERROR)
        n_warn = sum(1 for f in findings if f.severity is Severity.WARN)
        if n_err > 0:
            status, code = "FAIL", ExitCode.FAIL
        elif n_warn > 0:
            status, code = "WARN", ExitCode.WARN
        else:
            status, code = "PASS", ExitCode.OK
        summary = f"{status}: {n_err} error(s), {n_warn} warning(s), {len(findings)} total check(s)"
        return cls(
            domain=domain,
            action=action,
            status=status,
            exit_code=code,
            profile=profile,
            host_profile=host_profile,
            summary=summary,
            findings=list(findings),
            data=dict(data or {}),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "domain": self.domain,
            "action": self.action,
            "status": self.status,
            "exit_code": int(self.exit_code),
            "profile": self.profile,
            "host_profile": self.host_profile,
            "summary": self.summary,
            "findings": [f.to_dict() for f in self.findings],
            "data": self.data,
        }

    def to_json(self, *, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent, ensure_ascii=False)

    def format_text(self) -> str:
        lines = [f"[{self.status}] {self.domain}.{self.action}: {self.summary}"]
        for f in self.findings:
            lines.append(f"  - [{f.severity.value.upper()}] {f.code}: {f.message}")
            if f.remediation:
                lines.append(f"    remediation: {f.remediation}")
        return "\n".join(lines)
