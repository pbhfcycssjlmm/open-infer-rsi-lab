# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tamper-evident benchmark provenance proofs & out-of-band output drift probe.

Prior Art & Attribution (Apache-2.0):
- Tri-digest benchmark provenance sealing (harness + dataset + candidate) is
  inspired by ``InferMatrixLab/InferRSI`` (``src/inferrsi/benchmark/proofs.py``).
- Out-of-band serving output sanity screening (empty / repetition / corruption
  drift checks) is inspired by the ``veriserve`` observation pattern in
  ``InferMatrixLab/InferRSI``.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Sequence

from infer_rsi.core.types import CheckFinding, Severity

_HARNESS_REL_FILES: tuple[str, ...] = (
    "runner.py",
    "ledger.py",
    "proofs.py",
)
_REPEAT_CHAR_RE = re.compile(r"([^\s\-=_─━═*#|│+~`])\1{23,}")
_CONTIGUOUS_PHRASE_LOOP_RE = re.compile(r"(.{6,40}?)\1{4,}")
_STRIP_DECOR_RE = re.compile(r"[\s\-=_─━═*#|│+~`]+")


@dataclass(frozen=True)
class BenchProofBundle:
    """Tri-digest tamper-evident seal attached to ``infer-rsi bench run`` ledgers."""

    harness_sha256: str
    dataset_sha256: str
    candidate_sha: str
    image_digest: str
    ledger_sha256: str
    schema_version: str = "1.0.0"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _canonical_json_bytes(obj: Any) -> bytes:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")


def compute_harness_sha256() -> str:
    """Compute a deterministic SHA-256 over the local benchmark harness modules."""
    base_dir = Path(__file__).resolve().parent
    h = hashlib.sha256()
    for rel in _HARNESS_REL_FILES:
        p = base_dir / rel
        h.update(rel.encode("utf-8") + b"\0")
        if p.is_file():
            h.update(p.read_bytes())
        h.update(b"\0")
    return h.hexdigest()


def compute_dataset_sha256(
    dataset_path: str | Path | None,
    prompts: Sequence[dict[str, Any]] | None = None,
) -> str:
    """Hash the benchmark dataset file bytes or canonical inline prompt list."""
    if dataset_path:
        p = Path(dataset_path)
        if p.is_file():
            return hashlib.sha256(p.read_bytes()).hexdigest()
    return hashlib.sha256(_canonical_json_bytes(list(prompts or []))).hexdigest()


def seal_bench_proof(
    config_dict: dict[str, Any],
    arms_list: list[dict[str, Any]],
    *,
    dataset_path: str | Path | None = None,
    prompts: Sequence[dict[str, Any]] | None = None,
    candidate_sha: str = "",
    image_digest: str = "",
) -> BenchProofBundle:
    """Build a canonical tri-digest proof envelope for a completed benchmark sweep."""
    harness_sha = compute_harness_sha256()
    dataset_sha = compute_dataset_sha256(dataset_path, prompts)
    payload = {
        "harness_sha256": harness_sha,
        "dataset_sha256": dataset_sha,
        "candidate_sha": candidate_sha,
        "image_digest": image_digest,
        "config": config_dict,
        "arms": arms_list,
    }
    ledger_sha = hashlib.sha256(_canonical_json_bytes(payload)).hexdigest()
    return BenchProofBundle(
        harness_sha256=harness_sha,
        dataset_sha256=dataset_sha,
        candidate_sha=candidate_sha,
        image_digest=image_digest,
        ledger_sha256=ledger_sha,
    )


def verify_proof_compatibility(
    base_proof: dict[str, Any] | None,
    cand_proof: dict[str, Any] | None,
    *,
    allow_harness_diff: bool = False,
) -> list[CheckFinding]:
    """Compare baseline vs candidate tri-digest provenance (backward-compatible)."""
    if not base_proof or not cand_proof:
        return []
    findings: list[CheckFinding] = []
    b_h, c_h = str(base_proof.get("harness_sha256", "")), str(cand_proof.get("harness_sha256", ""))
    b_d, c_d = str(base_proof.get("dataset_sha256", "")), str(cand_proof.get("dataset_sha256", ""))

    if b_h and c_h and b_h != c_h:
        findings.append(
            CheckFinding(
                code="BENCH_HARNESS_DRIFT",
                severity=Severity.WARN if allow_harness_diff else Severity.ERROR,
                title="Benchmark harness code drifted between baseline and candidate",
                message=f"harness_sha256 mismatch: baseline={b_h[:12]} vs candidate={c_h[:12]}.",
                evidence={"baseline_harness": b_h, "candidate_harness": c_h},
                remediation="Re-measure both arms with the same SDK harness, or pass --allow-harness-diff explicitly.",
            )
        )
    if b_d and c_d and b_d != c_d:
        findings.append(
            CheckFinding(
                code="BENCH_DATASET_DRIFT",
                severity=Severity.ERROR,
                title="Benchmark dataset digest drifted between baseline and candidate",
                message=f"dataset_sha256 mismatch: baseline={b_d[:12]} vs candidate={c_d[:12]}.",
                evidence={"baseline_dataset": b_d, "candidate_dataset": c_d},
                remediation="Use the exact same frozen prompt dataset for baseline and candidate.",
            )
        )
    if not findings:
        findings.append(
            CheckFinding(
                code="BENCH_PROOF_VERIFIED",
                severity=Severity.OK,
                title="Tri-digest benchmark provenance matched",
                message=f"harness={c_h[:12]} dataset={c_d[:12]} identical across baseline and candidate.",
            )
        )
    return findings


def _is_repetitive(text: str) -> bool:
    if _REPEAT_CHAR_RE.search(text):
        return True
    tokens = text.split()
    if len(tokens) >= 24:
        ngrams = Counter(
            tuple(tokens[i : i + 4])
            for i in range(len(tokens) - 3)
            if any(any(ch.isalnum() for ch in w) for w in tokens[i : i + 4])
        )
        if ngrams and ngrams.most_common(1)[0][1] >= 6:
            return True
    compact = _STRIP_DECOR_RE.sub("", text)
    if len(compact) >= 48 and _CONTIGUOUS_PHRASE_LOOP_RE.search(compact):
        return True
    if len(compact) >= 80:
        # Non-overlapping 8-char chunk count catches CJK/JSON loops with tiny variations.
        chunks = [compact[i : i + 8] for i in range(0, len(compact) - 7, 8)]
        if chunks and Counter(chunks).most_common(1)[0][1] >= 6:
            return True
    return False


def is_degenerate_output(text: str) -> bool:
    """Single shared degeneracy check: empty, corrupted unicode/null, or non-formatting loop."""
    if not (text or "").strip():
        return True
    if "\ufffd" in text or "\x00" in text:
        return True
    return _is_repetitive(text)


def audit_output_quality(texts: Sequence[str]) -> dict[str, Any]:
    """Out-of-band serving output drift probe catching empty, corrupted, or looping outputs."""
    total = len(texts)
    if total == 0:
        return {"total": 0, "empty": 0, "corrupted": 0, "repetitive": 0, "degenerate_ratio": 0.0}
    empty = sum(1 for t in texts if not (t or "").strip())
    corrupted = sum(1 for t in texts if ("\ufffd" in (t or "") or "\x00" in (t or "")))
    repetitive = sum(1 for t in texts if _is_repetitive(t or ""))
    bad_idx = {i for i, t in enumerate(texts) if is_degenerate_output(t or "")}
    return {
        "total": total,
        "empty": empty,
        "corrupted": corrupted,
        "repetitive": repetitive,
        "degenerate_count": len(bad_idx),
        "degenerate_ratio": round(len(bad_idx) / total, 4),
    }
