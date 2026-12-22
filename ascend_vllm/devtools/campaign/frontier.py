# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Same-host-stratified Pareto frontier analysis and Markdown report rendering."""

from __future__ import annotations

from ascend_vllm.devtools.campaign.ledger import CampaignArm
from ascend_vllm.devtools.core.types import CheckFinding, ReportEnvelope, Severity


def _dominates(a: CampaignArm, b: CampaignArm) -> bool:
    """Return True if arm ``a`` dominates ``b`` (higher tok/s/die, lower/equal latency)."""
    if a.tok_s_per_die < b.tok_s_per_die:
        return False
    better = a.tok_s_per_die > b.tok_s_per_die
    if a.tpot_ms is not None and b.tpot_ms is not None:
        if a.tpot_ms > b.tpot_ms:
            return False
        better = better or (a.tpot_ms < b.tpot_ms)
    if a.ttft_p95_ms is not None and b.ttft_p95_ms is not None:
        if a.ttft_p95_ms > b.ttft_p95_ms:
            return False
        better = better or (a.ttft_p95_ms < b.ttft_p95_ms)
    return better


def compute_pareto_frontier(
    arms: list[CampaignArm],
    *,
    host_profile: str,
    workload: str | None = None,
    min_mme: float | None = None,
    include_technical: bool = False,
) -> ReportEnvelope:
    """Compute non-dominated Pareto arms strictly within a single ``host_profile``.

    Fail-closed governance gates:
    - Excludes non-zero error arms, ``diagnostic_only``/``rejected``/``failed`` arms,
      and arms lacking runtime witness verification (``witness_verified=False``).
    - Excludes ``bench_track="technical"`` diagnostic micro-benchmarks unless
      ``include_technical=True`` is explicitly requested.
    """
    hp_norm = host_profile.strip().lower()
    if not hp_norm:
        raise ValueError("host_profile must be non-empty to enforce same-host stratification")

    filtered = [
        a
        for a in arms
        if a.host_profile.strip().lower() == hp_norm
        and (workload is None or a.workload.strip().lower() == workload.strip().lower())
    ]
    eligible = [
        a
        for a in filtered
        if a.errors == 0
        and a.witness_verified
        and a.status.strip().lower() not in ("diagnostic_only", "rejected", "failed")
        and (include_technical or a.bench_track.strip().lower() != "technical")
        and (min_mme is None or a.mme_score is None or a.mme_score >= min_mme)
    ]

    frontier: list[CampaignArm] = []
    for cand in eligible:
        cand_wl = cand.workload.strip().lower()
        if not any(
            _dominates(other, cand)
            for other in eligible
            if other is not cand and other.workload.strip().lower() == cand_wl
        ):
            frontier.append(cand)
    frontier.sort(
        key=lambda x: (
            x.workload.strip().lower(),
            -x.tok_s_per_die,
            x.tpot_ms if x.tpot_ms is not None else 1e9,
        )
    )

    findings = [
        CheckFinding(
            code="CAMPAIGN_FRONTIER_OK" if frontier else "CAMPAIGN_FRONTIER_EMPTY",
            severity=Severity.OK if frontier else Severity.WARN,
            title="Pareto frontier computed",
            message=(
                f"host_profile={host_profile}: {len(frontier)} Pareto-optimal arm(s) "
                f"out of {len(eligible)} eligible ({len(filtered)} total)."
            ),
        )
    ]
    for arm in frontier:
        findings.append(
            CheckFinding(
                code="CAMPAIGN_FRONTIER_ARM",
                severity=Severity.OK,
                title=f"[{arm.workload}] {arm.arm_id}",
                message=(
                    f"[{arm.workload}] {arm.arm_id} ({arm.topology}) tok/s/die={arm.tok_s_per_die:.2f}"
                    + (f" ttft_p95={arm.ttft_p95_ms:.1f}ms" if arm.ttft_p95_ms is not None else "")
                    + (f" tpot={arm.tpot_ms:.2f}ms" if arm.tpot_ms is not None else "")
                    + (f" mme={arm.mme_score:.2f}" if arm.mme_score is not None else "")
                ),
            )
        )
    return ReportEnvelope.from_findings(
        domain="campaign",
        action="frontier",
        findings=findings,
        host_profile=host_profile,
        data={
            "host_profile": host_profile,
            "workload": workload or "all",
            "total_arms": len(filtered),
            "eligible_arms": len(eligible),
            "frontier": [a.to_dict() for a in frontier],
        },
    )


def render_campaign_markdown(arms: list[CampaignArm], *, title: str = "Campaign Ledger") -> str:
    """Render campaign arms as a clean Markdown table ready for human reports or papers."""
    lines = [
        f"## {title}",
        "",
        "| Arm | Host Profile | Topology | Workload | tok/s/die | TTFT P95 (ms) | TPOT (ms) | tok/MW | MME | Errors |",
        "|---|---|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for a in arms:
        ttft = f"{a.ttft_p95_ms:.1f}" if a.ttft_p95_ms is not None else "-"
        tpot = f"{a.tpot_ms:.2f}" if a.tpot_ms is not None else "-"
        eff = f"{a.tok_per_mw:,.0f}" if a.tok_per_mw is not None else "-"
        mme = f"{a.mme_score:.2f}" if a.mme_score is not None else "-"
        lines.append(
            f"| `{a.arm_id}` | `{a.host_profile}` | `{a.topology}` | `{a.workload}` "
            f"| **{a.tok_s_per_die:.2f}** | {ttft} | {tpot} | {eff} | {mme} | {a.errors} |"
        )
    return "\n".join(lines)
