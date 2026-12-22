# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""MME precision gate and lossless-band (+/-2 sigma) verifier (zero-NPU)."""

from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path
from typing import Any

from ascend_vllm.devtools.core.profiles import ModelProfile, get_profile
from ascend_vllm.devtools.core.types import CheckFinding, ReportEnvelope, Severity
from ascend_vllm.devtools.verify.confidence_sequence import evaluate_sequential_agreement

_CJK_RE = re.compile(r"[\u4e00-\u9fff]")


def _extract_text(rec: dict[str, Any]) -> str:
    for key in ("raw_text", "raw_output", "response", "prediction", "output", "text", "answer"):
        val = rec.get(key)
        if isinstance(val, str):
            return val
    return ""


def _parse_yes_no(text: str, rec: dict[str, Any]) -> str:
    parsed = rec.get("parsed_answer") or rec.get("parsed")
    if isinstance(parsed, str) and parsed.strip().lower() in ("yes", "no"):
        return parsed.strip().lower()
    head = text.strip().lower()
    if head.startswith("yes"):
        return "yes"
    if head.startswith("no"):
        return "no"
    m = re.search(r"\b(yes|no)\b", head)
    return m.group(1) if m else "unparsed"


def _load_preds(path: Path) -> dict[str, tuple[str, str, str]]:
    out: dict[str, tuple[str, str, str]] = {}
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = line.strip()
        if not line:
            continue
        rec = json.loads(line)
        sid = str(rec.get("sample_id") or rec.get("id") or f"{rec.get('task', '')}_{rec.get('question_id', '')}")
        txt = _extract_text(rec)
        out[sid] = (_parse_yes_no(txt, rec), txt.strip()[:3].lower(), txt)
    return out


def evaluate_mme_gate(
    *,
    total_score: float,
    errors: int = 0,
    unparsed: int = 0,
    profile: str | ModelProfile = "qwen4-35b-a3b",
    cand_preds_path: str | Path | None = None,
    ref_preds_path: str | Path | None = None,
    claim_lossless: bool = False,
    sequential: bool = False,
    alpha: float = 0.01,
    host_profile: str | None = None,
) -> ReportEnvelope:
    """Evaluate an MME run against profile-defined hard drop-3% & +/-2 sigma lossless bands."""
    prof = get_profile(profile) if isinstance(profile, str) else profile
    meta = prof.metadata
    mean = float(meta.get("mme_baseline_mean", 2186.23))
    std = float(meta.get("mme_baseline_std", 11.85))
    hard_floor = float(meta.get("mme_hard_gate", mean * 0.97))
    lo_2s, hi_2s = meta.get("mme_lossless_band", [mean - 2.0 * std, mean + 2.0 * std])
    z = (total_score - mean) / std if std > 0 else 0.0
    delta_pct = (total_score / mean - 1.0) * 100.0 if mean > 0 else 0.0

    findings: list[CheckFinding] = [
        CheckFinding(
            code="VERIFY_MME_ERRORS",
            severity=Severity.OK if errors == 0 else Severity.ERROR,
            title="Zero-error MME completion",
            message=f"error_records={errors} (required 0).",
            evidence={"errors": errors},
        ),
        CheckFinding(
            code="VERIFY_MME_HARD_GATE",
            severity=Severity.OK if total_score >= hard_floor else Severity.ERROR,
            title="Hard precision gate (<=3.0% drop)",
            message=f"MME={total_score:.2f} vs floor {hard_floor:.2f} (delta={delta_pct:+.2f}%, z={z:+.2f}).",
            evidence={"total": total_score, "hard_floor": hard_floor, "delta_pct": round(delta_pct, 2), "z_score": round(z, 2)},
        ),
    ]
    above_band = total_score > float(hi_2s) and unparsed <= 3
    lossless_ok = total_score >= float(lo_2s) and unparsed <= 3
    band_label = "ABOVE_+2S" if above_band else ("IN" if lossless_ok else "OUT")
    findings.append(
        CheckFinding(
            code="VERIFY_MME_LOSSLESS_BAND",
            severity=Severity.OK if lossless_ok else (Severity.ERROR if claim_lossless else Severity.WARN),
            title="Statistical +/-2 sigma lossless band",
            message=f"Band [{lo_2s:.1f}, {hi_2s:.1f}], unparsed={unparsed} ({band_label}).",
            evidence={"band": [lo_2s, hi_2s], "unparsed": unparsed, "position": band_label},
            remediation="" if lossless_ok else "Run repeat MME + per-question diff before claiming lossless parity.",
        )
    )

    extra: dict[str, Any] = {"total": round(total_score, 4), "delta_pct": round(delta_pct, 2), "z_score": round(z, 2)}
    if cand_preds_path and Path(cand_preds_path).is_file():
        cand = _load_preds(Path(cand_preds_path))
        dist = Counter(v[0] for v in cand.values())
        cjk = sum(1 for v in cand.values() if _CJK_RE.search(v[2]))
        extra["distribution"] = {"yes": dist["yes"], "no": dist["no"], "unparsed": dist["unparsed"], "total": len(cand), "cjk_drift": cjk}
        if ref_preds_path and Path(ref_preds_path).is_file():
            ref = _load_preds(Path(ref_preds_path))
            common = sorted(set(cand) & set(ref))
            if common:
                p_pct = round(100.0 * sum(1 for k in common if cand[k][0] == ref[k][0]) / len(common), 2)
                p3_pct = round(100.0 * sum(1 for k in common if cand[k][1] == ref[k][1]) / len(common), 2)
                extra["parity_vs_ref"] = {"common": len(common), "parsed_match_pct": p_pct, "prefix3_match_pct": p3_pct}
                findings.append(
                    CheckFinding(
                        code="VERIFY_MME_ITEM_PARITY",
                        severity=Severity.OK if (p_pct >= 90.0 and p3_pct >= 80.0) else Severity.WARN,
                        title="Per-question parsed & prefix-3 parity",
                        message=f"parsed={p_pct:.2f}% (>=90%), prefix3={p3_pct:.2f}% (>=80%) across {len(common)} items.",
                        evidence=extra["parity_vs_ref"],
                    )
                )
                if sequential:
                    matches = [1 if cand[k][0] == ref[k][0] else 0 for k in common]
                    pop_n = max(int(meta.get("mme_population_size", 2374)), len(matches))
                    cs_res = evaluate_sequential_agreement(
                        matches, population_size=pop_n, alpha=alpha, floor_rate=0.90
                    )
                    extra["sequential_cs"] = cs_res
                    sev = (
                        Severity.OK
                        if cs_res["decision"] == "PASS"
                        else (Severity.ERROR if cs_res["decision"] == "FAIL" else Severity.WARN)
                    )
                    findings.append(
                        CheckFinding(
                            code="VERIFY_MME_SEQUENTIAL_CS",
                            severity=sev,
                            title="Anytime-valid finite-population betting CS (alpha=" + f"{alpha})",
                            message=(
                                f"decision={cs_res['decision']} CI=[{cs_res['lower_bound']:.4f}, "
                                f"{cs_res['upper_bound']:.4f}] vs floor 0.9000 ({cs_res['observed']}/{pop_n})."
                            ),
                            evidence=cs_res,
                        )
                    )

    return ReportEnvelope.from_findings(
        domain="verify",
        action="mme",
        findings=findings,
        profile=prof.name,
        host_profile=host_profile,
        data=extra,
    )
