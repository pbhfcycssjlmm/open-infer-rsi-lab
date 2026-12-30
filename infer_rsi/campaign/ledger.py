# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tamper-aware, same-host-stratified experiment campaign ledger and Pareto frontier engine."""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from infer_rsi.core.types import CheckFinding, ReportEnvelope, Severity

_FLOATING_TAG_RE = re.compile(r":(?:latest|nightly|main|dev|edge)(?:-[a-z0-9._-]+)?$", re.IGNORECASE)


def is_immutable_image_ref(image_ref: str) -> bool:
    """Return True if ``image_ref`` pins an immutable ``@sha256:`` digest or non-floating tag."""
    ref = image_ref.strip()
    if not ref:
        return False
    if "@sha256:" in ref:
        digest = ref.split("@sha256:", 1)[1]
        return len(digest) >= 16 and all(c in "0123456789abcdefABCDEF" for c in digest)
    return _FLOATING_TAG_RE.search(ref) is None


@dataclass(frozen=True)
class CampaignArm:
    """Single verified experiment arm stored in a campaign JSONL ledger."""

    arm_id: str
    model_profile: str
    host_profile: str
    image_ref: str
    git_sha: str
    topology: str
    workload: str
    tok_s_per_die: float
    ttft_p95_ms: float | None = None
    tpot_ms: float | None = None
    tok_per_mw: float | None = None
    mme_score: float | None = None
    errors: int = 0
    status: str = "verified"  # verified | diagnostic_only | rejected | failed
    notes: str = ""
    recorded_at_utc: str = ""
    bench_track: str = "commercial"  # commercial | technical
    predicted_gain_pct: float | None = None
    actual_gain_pct: float | None = None
    witness_verified: bool = True
    # Compute-cost accounting (W1.2 device-seconds ledger). ``device_seconds`` is
    # ``num_dies * wall_seconds`` when both are present; used to decouple *terminal
    # achieved performance* from *exploration cost efficiency*.
    num_dies: int | None = None
    wall_seconds: float | None = None

    @property
    def device_seconds(self) -> float | None:
        """Compute cost of this arm in device-seconds (num_dies * wall_seconds)."""
        if self.num_dies is None or self.wall_seconds is None:
            return None
        return float(self.num_dies) * float(self.wall_seconds)

    @property
    def tok_per_device_second(self) -> float | None:
        """Exploration cost efficiency: achieved tok/s/die normalized per device-second spent."""
        ds = self.device_seconds
        if ds is None or ds <= 0:
            return None
        return self.tok_s_per_die / ds

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "CampaignArm":
        return cls(
            arm_id=str(data["arm_id"]),
            model_profile=str(data["model_profile"]),
            host_profile=str(data["host_profile"]),
            image_ref=str(data["image_ref"]),
            git_sha=str(data.get("git_sha", "")),
            topology=str(data.get("topology", "")),
            workload=str(data.get("workload", "default")),
            tok_s_per_die=float(data["tok_s_per_die"]),
            ttft_p95_ms=float(data["ttft_p95_ms"]) if data.get("ttft_p95_ms") is not None else None,
            tpot_ms=float(data["tpot_ms"]) if data.get("tpot_ms") is not None else None,
            tok_per_mw=float(data["tok_per_mw"]) if data.get("tok_per_mw") is not None else None,
            mme_score=float(data["mme_score"]) if data.get("mme_score") is not None else None,
            errors=int(data.get("errors", 0)),
            status=str(data.get("status", "verified")),
            notes=str(data.get("notes", "")),
            recorded_at_utc=str(data.get("recorded_at_utc", "")),
            bench_track=str(data.get("bench_track", "commercial")),
            predicted_gain_pct=(
                float(data["predicted_gain_pct"]) if data.get("predicted_gain_pct") is not None else None
            ),
            actual_gain_pct=float(data["actual_gain_pct"]) if data.get("actual_gain_pct") is not None else None,
            witness_verified=bool(data.get("witness_verified", True)),
            num_dies=int(data["num_dies"]) if data.get("num_dies") is not None else None,
            wall_seconds=float(data["wall_seconds"]) if data.get("wall_seconds") is not None else None,
        )


def record_campaign_arm(ledger_path: str | Path, arm: CampaignArm, *, allow_floating: bool = False) -> ReportEnvelope:
    """Append an experiment arm to a JSONL ledger, enforcing image immutability and error gates."""
    findings: list[CheckFinding] = []
    if not arm.host_profile.strip():
        findings.append(
            CheckFinding(
                code="CAMPAIGN_MISSING_HOST_PROFILE",
                severity=Severity.ERROR,
                title="Missing host_profile",
                message="Every campaign arm must declare host_profile to forbid cross-host mixing.",
            )
        )
    if not allow_floating and not is_immutable_image_ref(arm.image_ref):
        findings.append(
            CheckFinding(
                code="CAMPAIGN_FLOATING_IMAGE_TAG",
                severity=Severity.ERROR,
                title="Mutable image tag rejected",
                message=f"Refusing to record arm {arm.arm_id!r} with mutable image_ref={arm.image_ref!r}.",
                remediation="Pin an immutable @sha256: digest or dated local pin tag.",
            )
        )
    if arm.errors > 0:
        findings.append(
            CheckFinding(
                code="CAMPAIGN_NONZERO_ERRORS",
                severity=Severity.WARN,
                title="Arm recorded with non-zero serving errors",
                message=f"Arm {arm.arm_id!r} recorded errors={arm.errors}; excluded from Pareto frontier.",
            )
        )
    if arm.status.strip().lower() == "diagnostic_only" or not arm.witness_verified:
        findings.append(
            CheckFinding(
                code="CAMPAIGN_DIAGNOSTIC_OR_UNWITNESSED",
                severity=Severity.WARN,
                title="Diagnostic/unwitnessed arm isolated from official frontier",
                message=(
                    f"Arm {arm.arm_id!r} (status={arm.status}, witness_verified={arm.witness_verified}) "
                    "stored for R&D diagnosis only and excluded from official Pareto frontier."
                ),
            )
        )
    if (
        arm.predicted_gain_pct is not None
        and arm.actual_gain_pct is not None
        and abs(arm.actual_gain_pct - arm.predicted_gain_pct) >= 20.0
    ):
        findings.append(
            CheckFinding(
                code="CAMPAIGN_PREDICTION_SURPRISE",
                severity=Severity.WARN,
                title="Large prediction-vs-actual delta detected",
                message=(
                    f"Arm {arm.arm_id!r} predicted {arm.predicted_gain_pct:+.1f}% vs actual "
                    f"{arm.actual_gain_pct:+.1f}% — inspect hidden bottleneck or modeling gap."
                ),
            )
        )
    if any(f.severity == Severity.ERROR for f in findings):
        return ReportEnvelope.from_findings(
            domain="campaign",
            action="record",
            findings=findings,
            host_profile=arm.host_profile,
            data={"recorded": False, "arm": arm.to_dict()},
        )

    stamped = CampaignArm(
        **{
            **arm.to_dict(),
            "recorded_at_utc": arm.recorded_at_utc or datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        }
    )
    path = Path(ledger_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(stamped.to_dict(), ensure_ascii=False) + "\n")

    findings.append(
        CheckFinding(
            code="CAMPAIGN_ARM_RECORDED",
            severity=Severity.OK,
            title="Campaign arm recorded",
            message=f"Recorded {stamped.arm_id} ({stamped.host_profile}, {stamped.tok_s_per_die} tok/s/die).",
        )
    )
    return ReportEnvelope.from_findings(
        domain="campaign",
        action="record",
        findings=findings,
        host_profile=stamped.host_profile,
        data={"recorded": True, "ledger": str(path), "arm": stamped.to_dict()},
    )


def load_campaign_arms(
    ledger_path: str | Path,
    *,
    host_profile: str | None = None,
    workload: str | None = None,
) -> list[CampaignArm]:
    """Load arms from a campaign JSONL ledger, optionally filtering by host_profile & workload."""
    path = Path(ledger_path)
    if not path.exists():
        return []
    arms: list[CampaignArm] = []
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line:
            continue
        arm = CampaignArm.from_dict(json.loads(line))
        if host_profile and arm.host_profile.strip().lower() != host_profile.strip().lower():
            continue
        if workload and arm.workload.strip().lower() != workload.strip().lower():
            continue
        arms.append(arm)
    return arms


def summarize_device_seconds(
    arms: list[CampaignArm],
    *,
    top_n: int = 10,
    host_profile: str | None = None,
) -> ReportEnvelope:
    """Decoupled device-seconds report: terminal performance vs exploration cost efficiency.

    Records each arm's compute cost ``num_dies * wall_seconds`` (device-seconds) and
    reports two *independent* rankings so a high-cost exploration arm that eventually
    wins is not conflated with a cheap arm that reached similar throughput quickly:

      * ``terminal_performance`` — ranked by achieved ``tok_s_per_die`` (final result)
      * ``cost_efficiency``      — ranked by ``tok_s_per_die / device_seconds`` (ROI)
    """
    scored = [a for a in arms if a.device_seconds is not None]
    missing = [a.arm_id for a in arms if a.device_seconds is None]
    total_ds = sum(a.device_seconds or 0.0 for a in scored)

    terminal = sorted(scored, key=lambda a: a.tok_s_per_die, reverse=True)[:top_n]
    efficiency = sorted(
        (a for a in scored if a.tok_per_device_second is not None),
        key=lambda a: a.tok_per_device_second,  # type: ignore[arg-type,return-value]
        reverse=True,
    )[:top_n]

    def _row(a: CampaignArm) -> dict[str, Any]:
        return {
            "arm_id": a.arm_id,
            "host_profile": a.host_profile,
            "num_dies": a.num_dies,
            "wall_seconds": a.wall_seconds,
            "device_seconds": round(a.device_seconds, 3) if a.device_seconds is not None else None,
            "tok_s_per_die": a.tok_s_per_die,
            "tok_per_device_second": (
                round(a.tok_per_device_second, 6) if a.tok_per_device_second is not None else None
            ),
        }

    findings: list[CheckFinding] = []
    if missing:
        findings.append(
            CheckFinding(
                code="CAMPAIGN_DEVICE_SECONDS_MISSING",
                severity=Severity.INFO,
                title="Arms without device-seconds accounting",
                message=f"{len(missing)} arm(s) lack num_dies/wall_seconds: {missing[:10]}.",
            )
        )
    if scored:
        findings.append(
            CheckFinding(
                code="CAMPAIGN_DEVICE_SECONDS_SUMMARY",
                severity=Severity.OK,
                title="Device-seconds decoupled report",
                message=(
                    f"{len(scored)} arm(s), total={total_ds:.1f} device-seconds; "
                    f"terminal-top={terminal[0].arm_id if terminal else None}, "
                    f"efficiency-top={efficiency[0].arm_id if efficiency else None}."
                ),
            )
        )

    return ReportEnvelope.from_findings(
        domain="campaign",
        action="device_seconds",
        findings=findings,
        host_profile=host_profile,
        data={
            "n_arms": len(arms),
            "n_scored": len(scored),
            "total_device_seconds": round(total_ds, 3),
            "terminal_performance": [_row(a) for a in terminal],
            "cost_efficiency": [_row(a) for a in efficiency],
            "missing_cost_accounting": missing[:50],
        },
    )
