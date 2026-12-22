# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Long-soak host RSS & HBM leak slope analyzer with TTE projection (zero-NPU)."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

from ascend_vllm.devtools.core.types import CheckFinding, ReportEnvelope, Severity


@dataclass(frozen=True)
class SoakSample:
    """Single periodic telemetry sample during an inference soak run."""

    elapsed_s: float
    requests: int
    rss_mb: float
    hbm_mb: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _ols_slope(xs: list[float], ys: list[float]) -> tuple[float, float]:
    n = len(xs)
    if n < 2:
        return 0.0, 0.0
    mx = sum(xs) / n
    my = sum(ys) / n
    sxx = sum((x - mx) ** 2 for x in xs)
    if sxx <= 1e-12:
        return 0.0, 0.0
    sxy = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    syy = sum((y - my) ** 2 for y in ys)
    slope = sxy / sxx
    r2 = ((sxy * sxy) / (sxx * syy)) if syy > 1e-12 else 0.0
    return slope, r2


def analyze_rss_soak(
    samples: list[SoakSample],
    *,
    headroom_gb: float = 128.0,
    sla_hours: float = 168.0,
    max_kb_per_req: float = 10.0,
    host_profile: str | None = None,
) -> ReportEnvelope:
    """Compute RSS leak slope (MB/h and KB/req) and Time-To-Exhaustion (TTE)."""
    if len(samples) < 2:
        raise ValueError("analyze_rss_soak requires at least 2 samples")
    ordered = sorted(samples, key=lambda s: s.elapsed_s)
    hours = [s.elapsed_s / 3600.0 for s in ordered]
    reqs = [float(s.requests) for s in ordered]
    rss = [float(s.rss_mb) for s in ordered]

    mb_per_h, r2_t = _ols_slope(hours, rss)
    mb_per_req, r2_r = _ols_slope(reqs, rss)
    kb_per_req = mb_per_req * 1024.0
    headroom_mb = max(1.0, headroom_gb * 1024.0 - rss[-1])
    tte_h = (headroom_mb / mb_per_h) if mb_per_h > 1e-6 else float("inf")

    findings: list[CheckFinding] = [
        CheckFinding(
            code="VERIFY_SOAK_TTE",
            severity=Severity.OK if tte_h >= sla_hours else Severity.ERROR,
            title=f"Projected Time-To-Exhaustion vs {sla_hours:.0f}h SLA",
            message=(
                f"RSS slope={mb_per_h:+.2f} MB/h (R2={r2_t:.3f}), "
                f"projected TTE={'INF' if tte_h == float('inf') else f'{tte_h:.1f}h'} (SLA >= {sla_hours:.0f}h)."
            ),
            evidence={"mb_per_h": round(mb_per_h, 3), "r2_time": round(r2_t, 4), "tte_hours": None if tte_h == float("inf") else round(tte_h, 2)},
            remediation="" if tte_h >= sla_hours else "Check ACLNN_CACHE_LIMIT=2048, MALLOC_ARENA_MAX=4, and connector heap growth.",
        ),
        CheckFinding(
            code="VERIFY_SOAK_PER_REQ_SLOPE",
            severity=Severity.OK if kb_per_req <= max_kb_per_req else Severity.WARN,
            title="Per-request RSS growth guard",
            message=f"Per-request RSS slope={kb_per_req:+.2f} KB/req (R2={r2_r:.3f}, guard <= {max_kb_per_req:.1f} KB/req).",
            evidence={"kb_per_req": round(kb_per_req, 3), "r2_req": round(r2_r, 4)},
        ),
    ]
    return ReportEnvelope.from_findings(
        domain="verify",
        action="soak",
        findings=findings,
        host_profile=host_profile,
        data={
            "samples": len(ordered),
            "start_rss_mb": round(rss[0], 2),
            "end_rss_mb": round(rss[-1], 2),
            "mb_per_h": round(mb_per_h, 3),
            "kb_per_req": round(kb_per_req, 3),
            "tte_hours": None if tte_h == float("inf") else round(tte_h, 2),
        },
    )
