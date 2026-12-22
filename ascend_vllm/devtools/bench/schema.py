# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Typed benchmark manifest and same-host isolation ledger schemas."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass(frozen=True)
class BenchRunManifest:
    """Reproducible hardware & software provenance for every benchmark run."""

    arm_id: str
    host_profile: str
    driver_version: str
    image_tag: str
    commit_sha: str
    profile: str = "qwen4-35b-a3b"
    dies: int = 1
    max_model_len: int = 65536
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class BenchArmMetrics:
    """Normalized benchmark arm result anchored to an explicit ``host_profile``."""

    arm: str
    host_profile: str
    concurrency: int
    tok_s: float
    dies: int = 1
    ttft_p95_ms: float | None = None
    tpot_ms: float | None = None
    al: float | None = None
    errors: int = 0
    commit_sha: str = ""
    notes: str = ""

    @property
    def tok_s_per_die(self) -> float:
        return round(self.tok_s / max(1, self.dies), 2)

    def to_dict(self) -> dict[str, Any]:
        out = asdict(self)
        out["tok_s_per_die"] = self.tok_s_per_die
        return out
