# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""Extensible Red-Green Postmortem Replay runner and Markdown table formatter."""

from __future__ import annotations

import time
from collections.abc import Sequence

from ascend_vllm.devtools.testing.cases import BUILTIN_POSTMORTEM_CASES
from ascend_vllm.devtools.testing.schema import CaseOutcome, PostmortemCase, RedGreenReport

_CUSTOM_CASES: list[PostmortemCase] = []


def register_postmortem_case(case: PostmortemCase) -> None:
    """Register an additional Red or Green postmortem replay case at runtime."""
    for idx, existing in enumerate(_CUSTOM_CASES):
        if existing.case_id == case.case_id:
            _CUSTOM_CASES[idx] = case
            return
    _CUSTOM_CASES.append(case)


def list_postmortem_cases(
    *,
    polarity: str | None = None,
    domain: str | None = None,
) -> tuple[PostmortemCase, ...]:
    """Return built-in + custom postmortem cases filtered by optional polarity/domain."""
    pol = polarity.strip().upper() if polarity else None
    dom = domain.strip().lower() if domain else None
    all_cases = (*BUILTIN_POSTMORTEM_CASES, *_CUSTOM_CASES)
    return tuple(
        c for c in all_cases
        if (pol is None or c.polarity == pol) and (dom is None or c.domain == dom)
    )


def evaluate_postmortem_case(case: PostmortemCase) -> CaseOutcome:
    """Execute one postmortem case and check exit-code + expected error-code contract."""
    t0 = time.monotonic()
    try:
        res = case.run_fn()
        actual_ec = int(res.exit_code)
        actual_codes = set(res.codes)
        matched = tuple(c for c in case.expected_codes if c in actual_codes)
        missing = tuple(c for c in case.expected_codes if c not in actual_codes)
        passed = (actual_ec in case.expected_exit_codes) and (len(missing) == 0)
        detail = res.detail
    except Exception as exc:
        actual_ec = -1
        matched = ()
        missing = case.expected_codes
        passed = False
        detail = f"EXCEPTION: {exc!r}"
    dur_ms = round((time.monotonic() - t0) * 1000.0, 2)
    return CaseOutcome(
        case_id=case.case_id,
        polarity=case.polarity,
        domain=case.domain,
        title=case.title,
        incident_ref=case.incident_ref,
        passed=passed,
        actual_exit_code=actual_ec,
        matched_codes=matched,
        missing_codes=missing,
        detail=detail,
        duration_ms=dur_ms,
    )


def run_red_green_selftest(
    *,
    polarity: str | None = None,
    domain: str | None = None,
    cases: Sequence[PostmortemCase] | None = None,
) -> RedGreenReport:
    """Replay Red (must-block) and Green (must-pass) postmortem cases in zero-NPU mode."""
    selected = tuple(cases) if cases is not None else list_postmortem_cases(polarity=polarity, domain=domain)
    return RedGreenReport(outcomes=tuple(evaluate_postmortem_case(c) for c in selected))


def format_red_green_markdown(report: RedGreenReport) -> str:
    """Render a concise human-readable Red-Green verification matrix."""
    verdict = "ALL_PASS" if report.all_passed else "REGRESSION_DETECTED"
    lines = [
        f"### mallm SDK Red-Green Postmortem Replay ({verdict})",
        f"- **RED (Must-Block)**: `{report.red_passed}/{report.red_total}`",
        f"- **GREEN (Must-Pass)**: `{report.green_passed}/{report.green_total}`",
        "",
        "| Case | Polarity | Domain | Verdict | Exit | Incident | Title |",
        "|---|---|---|---|---:|---|---|",
    ]
    for o in report.outcomes:
        tag = f"{o.polarity}_PASS" if o.passed else f"{o.polarity}_FAIL"
        lines.append(
            f"| `{o.case_id}` | {o.polarity} | `{o.domain}` | **{tag}** | {o.actual_exit_code} | {o.incident_ref} | {o.title} |"
        )
    return "\n".join(lines) + "\n"
