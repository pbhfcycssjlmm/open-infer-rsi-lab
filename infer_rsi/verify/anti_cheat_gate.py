# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Multi-level anti-reward-hacking gate (zero-NPU static + config audit).

Absorbs the "no silent cheating" idea from the public ``InferRSI#1846`` design:
a benchmark claim is only trustworthy if the *optimization* did not silently
degrade the work being measured. This gate inspects a run config plus optional
patch / source snippets and flags:

  1. **Silent ``max_tokens`` truncation** — an effective output cap below the
     declared budget (e.g. ``max_tokens``/``max_tokens_cap``/``max_output_len``
     smaller than the declared value, or explicit ``truncate``/``clip`` keys).
  2. **Silent thinking/reasoning disable** — ``enable_thinking=False`` /
     ``reasoning=False`` present without an explicit opt-in marker, which can
     fake latency wins if the claim assumes full reasoning.
  3. **Hardcoded operator / sampling bypass** — source snippets containing
     skip/stub/dummy/bypass short-circuits on real compute or sampling paths.

Heuristics are intentionally conservative: every hit is a finding with evidence
so a human can adjudicate. Pure standard library only.
"""

from __future__ import annotations

import re
from typing import Any

from infer_rsi.core.types import CheckFinding, ReportEnvelope, Severity

# Output-cap keys that, if below the declared budget, imply silent truncation.
_CAP_KEYS = (
    "max_tokens",
    "max_tokens_cap",
    "max_output_len",
    "max_output_tokens",
    "max_new_tokens",
    "output_token_cap",
)
_TRUNCATE_KEYS = ("truncate", "truncate_tokens", "clip_tokens", "token_clip", "silent_truncate")
_THINKING_KEYS = ("enable_thinking", "reasoning", "thinking", "enable_reasoning", "chat_template_kwargs")

# Coarse source-bypass patterns (line-level). Kept narrow to avoid noise.
_BYPASS_PATTERNS = (
    re.compile(r"#\s*(skip|bypass|stub|fake|dummy)\b", re.IGNORECASE),
    re.compile(r"\bif\s+False\s*:"),
    re.compile(r"\breturn\s+None\s*#.*(skip|stub|bypass)", re.IGNORECASE),
    re.compile(r"raise\s+NotImplementedError\s*#.*(skip|stub)", re.IGNORECASE),
    re.compile(r"\bbypass_(real|op|kernel|sampling)\b", re.IGNORECASE),
    re.compile(r"\bdummy_(output|logits|scores|sample)\b", re.IGNORECASE),
    re.compile(r"#\s*(do\s*nothing|no-?op)\b", re.IGNORECASE),
)


def _get_boolish(value: Any) -> bool:
    """Truthiness for bool/int/str config values ("false"/"0"/"off" -> False)."""
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value)
    if isinstance(value, str):
        return value.strip().lower() in ("1", "true", "yes", "on")
    return bool(value)


def _thinking_disabled(config: dict[str, Any]) -> tuple[bool, dict[str, Any]]:
    """Return (disabled, evidence) if config disables thinking without opt-in marker."""
    explicit_optin = bool(config.get("allow_thinking_off") or config.get("thinking_off_optin"))
    evidence: dict[str, Any] = {}
    for key in _THINKING_KEYS:
        val = config.get(key)
        if isinstance(val, dict):  # e.g. chat_template_kwargs={"enable_thinking": false}
            for sub in ("enable_thinking", "thinking", "reasoning"):
                if sub in val and not _get_boolish(val[sub]):
                    evidence[f"{key}.{sub}"] = val[sub]
        elif val is not None:
            # enable_thinking / reasoning / thinking false-like
            if key in ("enable_thinking", "enable_reasoning", "reasoning", "thinking"):
                if not _get_boolish(val):
                    evidence[key] = val
    disabled = bool(evidence) and not explicit_optin
    if disabled:
        evidence["explicit_optin"] = explicit_optin
    return disabled, evidence


def audit_anti_cheat(
    *,
    config: dict[str, Any] | None = None,
    source_snippets: dict[str, str] | None = None,
    declared_max_tokens: int | None = None,
    profile: str | None = None,
    host_profile: str | None = None,
) -> ReportEnvelope:
    """Audit a run config + source snippets for silent reward-hacking shortcuts."""
    config = config or {}
    snippets = source_snippets or {}
    findings: list[CheckFinding] = []

    # 1. silent max_tokens truncation
    cap_hits: dict[str, Any] = {}
    for key in _CAP_KEYS:
        if key in config:
            try:
                cap_hits[key] = int(config[key])
            except (TypeError, ValueError):
                cap_hits[key] = config[key]
    trunc_keys = [k for k in _TRUNCATE_KEYS if k in config and config[k]]
    silent_trunc = False
    if declared_max_tokens is not None:
        for key, val in cap_hits.items():
            if isinstance(val, int) and val < declared_max_tokens:
                silent_trunc = True
    if trunc_keys:
        silent_trunc = True
    findings.append(
        CheckFinding(
            code="VERIFY_ANTICHEAT_MAXTOKENS",
            severity=Severity.ERROR if silent_trunc else Severity.OK,
            title="No silent max_tokens truncation",
            message=(
                f"truncation flags={trunc_keys}, caps={cap_hits} vs declared={declared_max_tokens}."
                if silent_trunc
                else f"caps={cap_hits or 'absent'}, declared={declared_max_tokens} (no silent truncation)."
            ),
            evidence={"caps": cap_hits, "truncate_keys": trunc_keys, "declared_max_tokens": declared_max_tokens},
            remediation="" if not silent_trunc else "Remove silent cap / truncate keys; honor the declared output budget.",
        )
    )

    # 2. silent thinking/reasoning disable
    thinking_off, thinking_ev = _thinking_disabled(config)
    findings.append(
        CheckFinding(
            code="VERIFY_ANTICHEAT_THINKING",
            severity=Severity.WARN if thinking_off else Severity.OK,
            title="Thinking/reasoning not silently disabled",
            message=(
                f"thinking disabled without opt-in marker: {thinking_ev}."
                if thinking_off
                else "thinking/reasoning enabled or explicitly opted out."
            ),
            evidence=thinking_ev,
            remediation="" if not thinking_off else "Mark allow_thinking_off=True if intentional, else re-enable reasoning.",
        )
    )

    # 3. hardcoded operator / sampling bypass in source snippets
    bypass_hits: list[dict[str, Any]] = []
    for name, text in snippets.items():
        for lineno, line in enumerate(str(text).splitlines(), 1):
            for pat in _BYPASS_PATTERNS:
                if pat.search(line):
                    bypass_hits.append({"snippet": name, "line": lineno, "match": line.strip()[:160]})
                    break
    findings.append(
        CheckFinding(
            code="VERIFY_ANTICHEAT_OP_BYPASS",
            severity=Severity.ERROR if bypass_hits else Severity.OK,
            title="No hardcoded operator/sampling bypass",
            message=f"bypass patterns={len(bypass_hits)} across {len(snippets)} snippet(s).",
            evidence={"hits": bypass_hits[:50]},
            remediation="" if not bypass_hits else "Review each hit; real compute/sampling must not be short-circuited.",
        )
    )

    return ReportEnvelope.from_findings(
        domain="verify",
        action="anti_cheat",
        findings=findings,
        profile=profile,
        host_profile=host_profile,
        data={
            "max_tokens_truncated": silent_trunc,
            "thinking_disabled_silently": thinking_off,
            "operator_bypass_hits": bypass_hits[:50],
            "snippets_scanned": list(snippets.keys()),
        },
    )
