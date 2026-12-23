# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Auto-T5 third axis — standardized on-vehicle vision evaluation (100 cases).

Completes the Auto-T5 functional-calling axis with a deterministic **vehicle vision**
axis covering two public benchmark styles:

  * ``drive_lm``  — scene-reasoning multiple-choice style questions about the driving
                    scene (concept from ``DriveLM``): answer scored by normalized
                    keyword/choice match.
  * ``ocrbench``  — instrument-cluster / road-sign OCR (concept from ``OCRBench``):
                    answer scored by whether it contains the expected reading token.

The suite is a fixed, deterministic 100-case set (50 + 50) so runs are reproducible
and gateable: a run passes when ``drive_lm`` accuracy ≥ 0.90, ``ocrbench`` accuracy
≥ 0.85, and every response is present (0 errors).

Pure standard library. Scoring is deterministic (no model, no NPU).
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Iterable

from infer_rsi.core.types import CheckFinding, ReportEnvelope, Severity

_DRIVE_LM_GATE = 0.90
_OCRBENCH_GATE = 0.85
_NORMALIZE_RE = re.compile(r"[^0-9a-z\u4e00-\u9fff]+")


@dataclass(frozen=True)
class CockpitVisionCase:
    case_id: str
    axis: str  # drive_lm | ocrbench
    prompt: str
    expected_keywords: tuple[str, ...]

    def matches(self, response: str) -> bool:
        norm = _NORMALIZE_RE.sub("", (response or "").lower())
        return any(_NORMALIZE_RE.sub("", kw.lower()) in norm for kw in self.expected_keywords if kw)


# 10 base driving-scene intents, each expanded to 5 scene variants -> 50 drive_lm cases.
_DRIVE_SCENES: list[tuple[str, tuple[str, ...]]] = [
    ("前方红灯亮起", ("停车", "停止", "刹停", "stop")),
    ("行人正在横穿路口", ("让行", "礼让", "停车", "减速")),
    ("限速标识显示60", ("60", "六十", "限速六十")),
    ("前方有学校区域", ("减速", "慢行", "注意")),
    ("路面积水湿滑", ("减速", "慢行", "打滑", "谨慎")),
    ("前车急刹", ("减速", "停车", "保持车距", "刹")),
    ("雨雾能见度低", ("减速", "雾灯", "慢行", "双闪")),
    ("被前方大车遮挡视线", ("保持车距", "减速", "远离")),
    ("黄灯闪烁", ("减速", "注意", "谨慎")),
    ("高速匝道汇入主路", ("加速", "观察", "汇入", "让行")),
]
_DRIVE_VARIANTS = ("白天", "夜间", "雨天", "城市道路", "高速路段")


def _build_drive_cases() -> list[CockpitVisionCase]:
    out: list[CockpitVisionCase] = []
    for intent, kws in _DRIVE_SCENES:
        for vi, variant in enumerate(_DRIVE_VARIANTS):
            out.append(
                CockpitVisionCase(
                    case_id=f"VIS-D{len(out)+1:03d}",
                    axis="drive_lm",
                    prompt=f"[车载视觉-场景理解] 场景：{variant}，{intent}。驾驶员应如何安全处置？",
                    expected_keywords=kws,
                )
            )
    return out


# 10 instrument/sign OCR templates, each with 5 readings -> 50 ocrbench cases.
_OCR_TEMPLATES: list[tuple[str, str]] = [
    ("仪表盘车速读数", "km/h"),
    ("转速表读数", "rpm"),
    ("电池电量百分比", "%"),
    ("续航里程读数", "km"),
    ("水温表刻度", "°C"),
    ("胎压监测值", "kPa"),
    ("限速路标数字", "限速"),
    ("加油站价格牌", "元"),
    ("时钟时间", ":"),
    ("档位显示", "档"),
]
_OCR_READINGS = ("40", "60", "80", "100", "120")


def _build_ocr_cases() -> list[CockpitVisionCase]:
    out: list[CockpitVisionCase] = []
    for tpl, unit in _OCR_TEMPLATES:
        for reading in _OCR_READINGS:
            out.append(
                CockpitVisionCase(
                    case_id=f"VIS-O{len(out)+1:03d}",
                    axis="ocrbench",
                    prompt=f"[车载视觉-OCR] 请识别画面中的{tpl}（{unit}）。",
                    expected_keywords=(reading,),
                )
            )
    return out


COCKPIT_VISION_SUITE: list[CockpitVisionCase] = _build_drive_cases() + _build_ocr_cases()
assert len(COCKPIT_VISION_SUITE) == 100


def build_vision_prompt_schema(case: CockpitVisionCase) -> dict[str, Any]:
    """Standardized request schema (system + user + image slot) for one vision case."""
    return {
        "case_id": case.case_id,
        "axis": case.axis,
        "messages": [
            {"role": "system", "content": "你是车载视觉理解助手，依据画面给出简明、准确的答案。"},
            {"role": "user", "content": [{"type": "text", "text": case.prompt}, {"type": "image_url", "image_url": {"url": "<IMAGE>"}}]},
        ],
        "max_tokens": 64,
        "temperature": 0,
    }


def score_vision_case(case: CockpitVisionCase, response: str) -> dict[str, Any]:
    """Deterministic per-case scoring: keyword/reading presence after normalization."""
    passed = case.matches(response)
    return {"case_id": case.case_id, "axis": case.axis, "passed": passed,
            "reason": "ok" if passed else "keyword_missing"}


def evaluate_cockpit_vision_run(
    responses: dict[str, str],
    *,
    suite: Iterable[CockpitVisionCase] = COCKPIT_VISION_SUITE,
    drive_lm_gate: float = _DRIVE_LM_GATE,
    ocrbench_gate: float = _OCRBENCH_GATE,
) -> ReportEnvelope:
    """Score a full vision run and gate per-axis + overall (unified Auto-T5 report)."""
    cases = list(suite)
    by_axis: dict[str, list[bool]] = {}
    errors = 0
    results: list[dict[str, Any]] = []
    for case in cases:
        resp = responses.get(case.case_id)
        if resp is None:
            errors += 1
            results.append({"case_id": case.case_id, "axis": case.axis, "passed": False, "reason": "missing_response"})
            by_axis.setdefault(case.axis, []).append(False)
            continue
        r = score_vision_case(case, resp)
        results.append(r)
        by_axis.setdefault(case.axis, []).append(bool(r["passed"]))

    acc = {axis: (sum(v) / len(v) if v else 0.0) for axis, v in by_axis.items()}
    drive_ok = acc.get("drive_lm", 0.0) >= drive_lm_gate
    ocr_ok = acc.get("ocrbench", 0.0) >= ocrbench_gate
    total = len(cases)
    total_pass = sum(1 for r in results if r["passed"])

    findings = [
        CheckFinding(
            code="BENCH_VIS_DRIVE_LM",
            severity=Severity.OK if drive_ok else Severity.ERROR,
            title=f"DriveLM scene-reasoning accuracy (>= {drive_lm_gate})",
            message=f"drive_lm acc={acc.get('drive_lm', 0.0):.4f}",
            evidence={"accuracy": round(acc.get("drive_lm", 0.0), 4), "gate": drive_lm_gate},
        ),
        CheckFinding(
            code="BENCH_VIS_OCRBENCH",
            severity=Severity.OK if ocr_ok else Severity.ERROR,
            title=f"OCRBench reading accuracy (>= {ocrbench_gate})",
            message=f"ocrbench acc={acc.get('ocrbench', 0.0):.4f}",
            evidence={"accuracy": round(acc.get("ocrbench", 0.0), 4), "gate": ocrbench_gate},
        ),
        CheckFinding(
            code="BENCH_VIS_ERRORS",
            severity=Severity.OK if errors == 0 else Severity.ERROR,
            title="Zero missing responses",
            message=f"missing={errors}",
            evidence={"errors": errors},
        ),
    ]
    return ReportEnvelope.from_findings(
        domain="bench",
        action="cockpit_vision",
        findings=findings,
        data={
            "n": total,
            "pass": total_pass,
            "pass_rate": round(total_pass / total, 4) if total else 0.0,
            "by_axis": {k: round(v, 4) for k, v in acc.items()},
            "per_case": results,
        },
    )


if __name__ == "__main__":  # pragma: no cover - tiny smoke
    env = evaluate_cockpit_vision_run({c.case_id: " ".join(c.expected_keywords) for c in COCKPIT_VISION_SUITE})
    print(env.summary)
