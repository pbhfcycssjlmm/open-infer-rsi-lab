# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Numerical Ruler: fast per-layer / per-operator precision drift detector (zero-NPU).

Absorbs the small-sample "numerical ruler" idea from ``InferRSI#1732``: instead of
running the full 2,374-question MME gate, a single small forward pass is captured
as per-layer / per-operator activation vectors for a candidate run and a reference
run, then compared element-wise with:

  * ``cosine_similarity``  (direction agreement of the activation vector)
  * ``max_abs_err``        (worst absolute deviation)
  * ``p99_rel_err``        (99th percentile relative deviation vs reference)
  * ``NaN/Inf`` success    (finite outputs required unless explicitly allowed)

Any layer breaching a threshold is reported as a finding so a regression is
caught in seconds before committing to a full benchmark run.

Input format (both ``cand`` and ``ref``): a JSON file which is either
  * an object mapping ``layer``/``op`` name -> list[number], or
  * JSONL lines of ``{"name": <str>, "values": [<number>, ...]}``.

Pure standard library only (no numpy / no torch / no NPU required).
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

from infer_rsi.core.types import CheckFinding, ReportEnvelope, Severity

_EPS = 1e-12
_DEFAULT_COS_MIN = 0.999
_DEFAULT_MAX_ABS_ERR = 1e-2
_DEFAULT_P99_REL_ERR = 1e-2


def _is_finite(x: float) -> bool:
    return not (math.isnan(x) or math.isinf(x))


def _load_vectors(path: str | Path) -> dict[str, list[float]]:
    """Load per-layer / per-operator numeric vectors from a JSON or JSONL file."""
    p = Path(path)
    text = p.read_text(encoding="utf-8", errors="replace")
    out: dict[str, list[float]] = {}
    # Try a single whole-file JSON object first; fall back to JSONL if that fails
    # (JSONL lines also start with "{", so structural probing alone is ambiguous).
    whole: Any = None
    try:
        whole = json.loads(text)
    except (json.JSONDecodeError, ValueError):
        whole = None
    if isinstance(whole, dict):
        for name, values in whole.items():
            if not isinstance(values, list):
                raise ValueError(f"{path}: entry {name!r} is not a list of numbers")
            out[str(name)] = [float(v) for v in values]
        return out
    # JSONL fallback
    for lineno, line in enumerate(text.splitlines(), 1):
        line = line.strip()
        if not line:
            continue
        rec = json.loads(line)
        name = rec.get("name") or rec.get("layer") or rec.get("op") or rec.get("id")
        values = rec.get("values") if "values" in rec else rec.get("vec")
        if name is None or not isinstance(values, list):
            raise ValueError(f"{path}:{lineno}: expected {{'name': ..., 'values': [...]}}")
        out[str(name)] = [float(v) for v in values]
    return out


def _percentile(sorted_vals: list[float], p: float) -> float:
    if not sorted_vals:
        return 0.0
    if len(sorted_vals) == 1:
        return sorted_vals[0]
    idx = int(round(p * (len(sorted_vals) - 1)))
    idx = max(0, min(idx, len(sorted_vals) - 1))
    return sorted_vals[idx]


def _compare_layer(cand: list[float], ref: list[float]) -> dict[str, Any]:
    n = min(len(cand), len(ref))
    if n == 0:
        return {"ok": False, "reason": "empty_or_unmatched", "len_cand": len(cand), "len_ref": len(ref)}
    dot = 0.0
    na = 0.0
    nb = 0.0
    max_abs = 0.0
    rel_errs: list[float] = []
    nonfinite = 0
    for i in range(n):
        a = cand[i]
        b = ref[i]
        if not _is_finite(a):
            nonfinite += 1
        dot += a * b
        na += a * a
        nb += b * b
        abs_err = abs(a - b)
        if _is_finite(abs_err) and abs_err > max_abs:
            max_abs = abs_err
        if _is_finite(a) and _is_finite(b):
            rel_errs.append(abs_err / (abs(b) + _EPS))
    cos = dot / (math.sqrt(na) * math.sqrt(nb) + _EPS) if (na > 0 and nb > 0) else (1.0 if na == nb == 0 else 0.0)
    rel_errs.sort()
    return {
        "ok": True,
        "n": n,
        "cosine_similarity": round(cos, 8),
        "max_abs_err": round(max_abs, 8),
        "p99_rel_err": round(_percentile(rel_errs, 0.99), 8),
        "nan_inf": nonfinite,
        "len_cand": len(cand),
        "len_ref": len(ref),
        "len_mismatch": len(cand) != len(ref),
    }


def evaluate_numerical_ruler(
    *,
    cand_path: str | Path,
    ref_path: str | Path,
    cos_min: float = _DEFAULT_COS_MIN,
    max_abs_err_max: float = _DEFAULT_MAX_ABS_ERR,
    p99_rel_err_max: float = _DEFAULT_P99_REL_ERR,
    allow_nan_inf: bool = False,
    profile: str | None = None,
    host_profile: str | None = None,
) -> ReportEnvelope:
    """Compare candidate vs reference per-layer forward vectors, gate on numeric drift.

    The ruler is meant to run on a *small sample* forward before a full MME run.
    Returns a :class:`ReportEnvelope` (domain=``verify``, action=``numerical_ruler``);
    ``exit_code`` is FAIL if any common layer breaches a threshold, WARN if inputs
    do not overlap, OK otherwise.
    """
    cand = _load_vectors(cand_path)
    ref = _load_vectors(ref_path)
    common = sorted(set(cand) & set(ref))
    only_cand = sorted(set(cand) - set(ref))
    only_ref = sorted(set(ref) - set(cand))

    per_layer: dict[str, Any] = {}
    breached: list[str] = []
    worst_cos = (None, 1.1)
    worst_abs = (None, -1.0)
    worst_rel = (None, -1.0)
    total_nan_inf = 0

    for name in common:
        m = _compare_layer(cand[name], ref[name])
        per_layer[name] = m
        if not m.get("ok"):
            breached.append(name)
            continue
        total_nan_inf += int(m["nan_inf"])
        if m["cosine_similarity"] < worst_cos[1]:
            worst_cos = (name, m["cosine_similarity"])
        if m["max_abs_err"] > worst_abs[1]:
            worst_abs = (name, m["max_abs_err"])
        if m["p99_rel_err"] > worst_rel[1]:
            worst_rel = (name, m["p99_rel_err"])
        layer_ok = (
            m["cosine_similarity"] >= cos_min
            and m["max_abs_err"] <= max_abs_err_max
            and m["p99_rel_err"] <= p99_rel_err_max
            and not m["len_mismatch"]
            and (allow_nan_inf or m["nan_inf"] == 0)
        )
        if not layer_ok:
            breached.append(name)

    findings: list[CheckFinding] = []

    if not common:
        findings.append(
            CheckFinding(
                code="VERIFY_NUMRULER_NO_OVERLAP",
                severity=Severity.WARN,
                title="No overlapping layers between candidate and reference",
                message=f"common=0 (cand_only={len(only_cand)}, ref_only={len(only_ref)}).",
                evidence={"only_cand": only_cand[:20], "only_ref": only_ref[:20]},
                remediation="Ensure both runs capture the same layer/op names in a single small forward.",
            )
        )

    finite_ok = allow_nan_inf or total_nan_inf == 0
    findings.append(
        CheckFinding(
            code="VERIFY_NUMRULER_FINITE",
            severity=Severity.OK if finite_ok else Severity.ERROR,
            title="Finite outputs (NaN/Inf free)",
            message=f"nan_inf_total={total_nan_inf} across {len(common)} layers (allow={allow_nan_inf}).",
            evidence={"nan_inf_total": total_nan_inf, "allow_nan_inf": allow_nan_inf},
        )
    )

    if common:
        findings.append(
            CheckFinding(
                code="VERIFY_NUMRULER_COSINE",
                severity=Severity.OK if (worst_cos[1] >= cos_min) else Severity.ERROR,
                title=f"Cosine similarity floor (>= {cos_min})",
                message=f"worst layer={worst_cos[0]} cos={worst_cos[1]:.6f} (min {cos_min}).",
                evidence={"worst_layer": worst_cos[0], "cosine_similarity": worst_cos[1], "floor": cos_min},
            )
        )
        findings.append(
            CheckFinding(
                code="VERIFY_NUMRULER_MAX_ABS",
                severity=Severity.OK if (worst_abs[1] <= max_abs_err_max) else Severity.ERROR,
                title=f"Max absolute error ceiling (<= {max_abs_err_max})",
                message=f"worst layer={worst_abs[0]} max_abs_err={worst_abs[1]:.6g} (ceil {max_abs_err_max}).",
                evidence={"worst_layer": worst_abs[0], "max_abs_err": worst_abs[1], "ceiling": max_abs_err_max},
            )
        )
        findings.append(
            CheckFinding(
                code="VERIFY_NUMRULER_P99_REL",
                severity=Severity.OK if (worst_rel[1] <= p99_rel_err_max) else Severity.ERROR,
                title=f"p99 relative error ceiling (<= {p99_rel_err_max})",
                message=f"worst layer={worst_rel[0]} p99_rel_err={worst_rel[1]:.6g} (ceil {p99_rel_err_max}).",
                evidence={"worst_layer": worst_rel[0], "p99_rel_err": worst_rel[1], "ceiling": p99_rel_err_max},
            )
        )
        findings.append(
            CheckFinding(
                code="VERIFY_NUMRULER_LAYER_GATE",
                severity=Severity.OK if not breached else Severity.ERROR,
                title="Per-layer numeric drift gate",
                message=f"breached={len(breached)}/{len(common)} layers" + (f": {breached[:10]}" if breached else "."),
                evidence={"breached_layers": breached[:50], "common": len(common)},
                remediation="" if not breached else "Inspect breached layers; a real operator/kernel regression likely.",
            )
        )

    data: dict[str, Any] = {
        "common": len(common),
        "only_cand": only_cand[:50],
        "only_ref": only_ref[:50],
        "worst_cosine": {"layer": worst_cos[0], "value": worst_cos[1] if common else None},
        "worst_max_abs_err": {"layer": worst_abs[0], "value": worst_abs[1] if common else None},
        "worst_p99_rel_err": {"layer": worst_rel[0], "value": worst_rel[1] if common else None},
        "breached_layers": breached[:50],
        "thresholds": {
            "cos_min": cos_min,
            "max_abs_err_max": max_abs_err_max,
            "p99_rel_err_max": p99_rel_err_max,
            "allow_nan_inf": allow_nan_inf,
        },
        "per_layer": per_layer,
    }

    return ReportEnvelope.from_findings(
        domain="verify",
        action="numerical_ruler",
        findings=findings,
        profile=profile,
        host_profile=host_profile,
        data=data,
    )
