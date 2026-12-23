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

import base64
import hashlib
import json
import mimetypes
from pathlib import Path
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


@dataclass(frozen=True)
class VisionManifestEntry:
    """One external real-image evaluation item loaded from a JSONL manifest."""

    case_id: str
    axis: str
    prompt: str
    expected_keywords: tuple[str, ...]
    image_labels: tuple[str, ...]  # redacted basenames / cam_ids (never absolute paths)
    image_data_urls: tuple[str, ...]
    image_sha256_prefixes: tuple[str, ...]


def _resolve_manifest_image(raw_path: str, base_dir: Path, *, allow_outside_base: bool = False) -> Path:
    p = Path(raw_path)
    resolved = (p if p.is_absolute() else (base_dir / p)).resolve()
    if not allow_outside_base:
        base_res = base_dir.resolve()
        if base_res != resolved and base_res not in resolved.parents:
            raise ValueError(f"Manifest image path escapes manifest directory: {raw_path!r}")
    if not resolved.is_file():
        raise FileNotFoundError(f"Manifest image file not found: {resolved.name}")
    return resolved


def load_vision_image_manifest(
    manifest_path: str | Path,
    *,
    allow_outside_base: bool = False,
) -> list[VisionManifestEntry]:
    """Load real driving/cockpit images from a JSONL manifest without leaking host paths.

    Supported JSONL record schemas:
      * Single camera: ``{"case_id", "axis", "cam_id", "path", "prompt", "expected_keywords"}``
      * Multi camera:  ``{"case_id", "axis", "images": ["front.jpg", ...], "prompt", "expected_keywords"}``
    """
    mpath = Path(manifest_path).resolve()
    base_dir = mpath.parent
    entries: list[VisionManifestEntry] = []
    for line_no, raw in enumerate(mpath.read_text(encoding="utf-8").splitlines(), 1):
        s = raw.strip()
        if not s:
            continue
        rec = json.loads(s)
        case_id = str(rec.get("case_id") or f"MANIFEST-{line_no:04d}")
        axis = str(rec.get("axis") or "drive_lm")
        prompt = str(rec.get("prompt") or "").strip()
        if not prompt:
            raise ValueError(f"Line {line_no} ({case_id}): missing non-empty 'prompt'")
        raw_imgs = rec.get("images")
        if raw_imgs is None:
            single = rec.get("path")
            if not single:
                raise ValueError(f"Line {line_no} ({case_id}): requires 'path' or 'images'")
            raw_imgs = [single]
        if not isinstance(raw_imgs, list) or not raw_imgs:
            raise ValueError(f"Line {line_no} ({case_id}): 'images' must be a non-empty list")

        labels: list[str] = []
        urls: list[str] = []
        hashes: list[str] = []
        cam_prefix = str(rec.get("cam_id") or "").strip()
        for idx, item in enumerate(raw_imgs):
            img_path = _resolve_manifest_image(str(item), base_dir, allow_outside_base=allow_outside_base)
            raw_bytes = img_path.read_bytes()
            mime, _ = mimetypes.guess_type(img_path.name)
            mime = mime if (mime and mime.startswith("image/")) else "image/jpeg"
            b64 = base64.b64encode(raw_bytes).decode("ascii")
            label = f"{cam_prefix}:{img_path.name}" if (cam_prefix and len(raw_imgs) == 1) else f"cam{idx}:{img_path.name}"
            labels.append(label)
            urls.append(f"data:{mime};base64,{b64}")
            hashes.append(hashlib.sha256(raw_bytes).hexdigest()[:12])

        kws = tuple(str(k) for k in (rec.get("expected_keywords") or ()) if str(k).strip())
        entries.append(
            VisionManifestEntry(
                case_id=case_id,
                axis=axis,
                prompt=prompt,
                expected_keywords=kws,
                image_labels=tuple(labels),
                image_data_urls=tuple(urls),
                image_sha256_prefixes=tuple(hashes),
            )
        )
    return entries


def build_manifest_vision_request(entry: VisionManifestEntry, *, max_tokens: int = 64) -> dict[str, Any]:
    """Build an OpenAI-compatible multimodal chat payload with redacted metadata."""
    content: list[dict[str, Any]] = [{"type": "text", "text": entry.prompt}]
    for url in entry.image_data_urls:
        content.append({"type": "image_url", "image_url": {"url": url}})
    return {
        "case_id": entry.case_id,
        "axis": entry.axis,
        "image_labels": list(entry.image_labels),
        "image_sha256_prefixes": list(entry.image_sha256_prefixes),
        "messages": [
            {"role": "system", "content": "你是车载视觉理解助手，依据画面给出简明、准确的答案。"},
            {"role": "user", "content": content},
        ],
        "max_tokens": max_tokens,
        "temperature": 0,
    }


if __name__ == "__main__":  # pragma: no cover - tiny smoke
    env = evaluate_cockpit_vision_run({c.case_id: " ".join(c.expected_keywords) for c in COCKPIT_VISION_SUITE})
    print(env.summary)
