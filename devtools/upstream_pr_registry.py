# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Upstream Open-Source PR & RFC 4-Tier Lifecycle State Registry.

Models upstream contributions with 4 strictly distinct, evidence-backed lifecycle states:
  1. MERGED           : Landed on upstream main branch.
  2. OFFICIAL_TRACKED : Formally adopted into an upstream official tracking RFC/roadmap and/or
                        explicitly pinged for merge follow-up by an upstream maintainer
                        (MUST cite external tracker_url + maintainer_evidence; never self-certified).
  3. OPEN_CI_GREEN    : Open PR with all automated CI checks green and mergeable=True.
  4. RFC_PROPOSAL     : Open upstream architecture RFC / design proposal.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Any


class UpstreamPRState(str, Enum):
    MERGED = "merged"
    OFFICIAL_TRACKED = "official_tracked"
    OPEN_CI_GREEN = "open_ci_green"
    RFC_PROPOSAL = "rfc_proposal"


@dataclass(frozen=True)
class UpstreamPREntry:
    repo: str
    number: int
    layer: str  # L1 | L2 | L3 | L4
    title: str
    state: UpstreamPRState
    url: str
    tracker_url: str = ""
    maintainer_evidence: str = ""

    def __post_init__(self) -> None:
        if self.state is UpstreamPRState.OFFICIAL_TRACKED:
            if not self.tracker_url.startswith("https://") or not self.maintainer_evidence.strip():
                raise ValueError(
                    f"{self.repo}#{self.number}: OFFICIAL_TRACKED requires verifiable "
                    "upstream tracker_url (https://...) and non-empty maintainer_evidence."
                )


def summarize_upstream_portfolio(entries: list[UpstreamPREntry] | tuple[UpstreamPREntry, ...]) -> dict[str, Any]:
    """Compute exact 4-tier counts and badge string distinguishing Official-Tracked from Merged/Open."""
    counts = {s.value: 0 for s in UpstreamPRState}
    official_tracked: list[dict[str, Any]] = []
    merged: list[str] = []
    for e in entries:
        counts[e.state.value] += 1
        ref = f"{e.repo}#{e.number}"
        if e.state is UpstreamPRState.OFFICIAL_TRACKED:
            official_tracked.append(
                {
                    "ref": ref,
                    "layer": e.layer,
                    "title": e.title,
                    "url": e.url,
                    "tracker_url": e.tracker_url,
                    "maintainer_evidence": e.maintainer_evidence,
                }
            )
        elif e.state is UpstreamPRState.MERGED:
            merged.append(ref)
    badge = (
        f"{counts['merged']} Merged · "
        f"{counts['official_tracked']} Official-Tracked · "
        f"{counts['open_ci_green']} Open CI-Green · "
        f"{counts['rfc_proposal']} RFCs"
    )
    return {
        "total": len(entries),
        "counts": counts,
        "badge": badge,
        "merged": merged,
        "official_tracked": official_tracked,
    }


# Canonical flagship & tracked portfolio entries (SSOT for docs, dashboards, and patrol audits).
FLAGSHIP_UPSTREAM_ENTRIES: tuple[UpstreamPREntry, ...] = (
    UpstreamPREntry(
        repo="InferMatrixLab/InferRSI",
        number=1507,
        layer="L4",
        title="Qwen4 Atlas A3 inference optimization foundation",
        state=UpstreamPRState.MERGED,
        url="https://github.com/InferMatrixLab/InferRSI/pull/1507",
    ),
    UpstreamPREntry(
        repo="InferMatrixLab/InferRSI",
        number=1513,
        layer="L4",
        title="Qwen4 Atlas A3 PD disaggregation & verified suite",
        state=UpstreamPRState.MERGED,
        url="https://github.com/InferMatrixLab/InferRSI/pull/1513",
    ),
    UpstreamPREntry(
        repo="vllm-project/vllm-ascend",
        number=25901,
        layer="L3",
        title="Fix W4A8 MoE EP=False multi-DP/PCP tp_size and grouped_matmul_swiglu_quant_v2 SiLU fallback",
        state=UpstreamPRState.MERGED,
        url="https://github.com/vllm-project/vllm-ascend/pull/25901",
    ),
    UpstreamPREntry(
        repo="vllm-project/vllm-ascend",
        number=26978,
        layer="L3",
        title="Unified Qwen DFlash2 grouped causal conv Triton kernel (Co-authored from #26961, A2/A3 main path)",
        state=UpstreamPRState.OFFICIAL_TRACKED,
        url="https://github.com/vllm-project/vllm-ascend/pull/26978",
        tracker_url="https://github.com/vllm-project/vllm-ascend/issues/27219#issuecomment-7898542523",
        maintainer_evidence=(
            "Unified co-authored commit 60b62ba535 combining #26961 (tracked in [RFC] #27219 "
            "#issuecomment-7898542523) into #26978 with official Co-authored-by sign-off."
        ),
    ),
    UpstreamPREntry(
        repo="vllm-project/vllm-ascend",
        number=26964,
        layer="L3",
        title="Support local argmax reduction (get_top_tokens) in AscendQwen4ExpMTP",
        state=UpstreamPRState.OFFICIAL_TRACKED,
        url="https://github.com/vllm-project/vllm-ascend/pull/26964",
        tracker_url="https://github.com/vllm-project/vllm-ascend/issues/27219#issuecomment-7898542523",
        maintainer_evidence=(
            "Tracked in [RFC] Upstream Speculative Decoding Tracker (#27219, Qwen4Exp local argmax) "
            "and pinged for merge follow-up by @zhenwenqi2024 (#issuecomment-7878118286, #issuecomment-7898542523)."
        ),
    ),
    UpstreamPREntry(
        repo="vllm-project/vllm-ascend",
        number=27199,
        layer="L3",
        title="Skip redundant device-to-host length copies & reuse cached lengths across eligible backends",
        state=UpstreamPRState.OFFICIAL_TRACKED,
        url="https://github.com/vllm-project/vllm-ascend/pull/27199",
        tracker_url="https://github.com/vllm-project/vllm-ascend/issues/27219#issuecomment-7898542523",
        maintainer_evidence=(
            "Tracked in [RFC] Upstream Speculative Decoding Tracker (#27219, eligible backends and "
            "length reuse after #23110/#23448) by @zhenwenqi2024 (#issuecomment-7898542523)."
        ),
    ),
    UpstreamPREntry(
        repo="vllm-project/vllm-ascend",
        number=27244,
        layer="L3",
        title="Use int64 token offsets and 65535 grid-stride cap in fused_eh_norm",
        state=UpstreamPRState.OFFICIAL_TRACKED,
        url="https://github.com/vllm-project/vllm-ascend/pull/27244",
        tracker_url="https://github.com/vllm-project/vllm-ascend/issues/27219#issuecomment-7898542523",
        maintainer_evidence=(
            "Tracked in [RFC] Upstream Speculative Decoding Tracker (#27219, 64-bit offsets and grid cap "
            "for vllm#75868) by @zhenwenqi2024 (#issuecomment-7878118286, #issuecomment-7898542523)."
        ),
    ),
    UpstreamPREntry(
        repo="vllm-project/vllm-ascend",
        number=27324,
        layer="L3",
        title="Prune unreachable dynamic-K draft decode ACL graphs & UpdatableGraph FIA replay (vllm#74881)",
        state=UpstreamPRState.OFFICIAL_TRACKED,
        url="https://github.com/vllm-project/vllm-ascend/pull/27324",
        tracker_url="https://github.com/vllm-project/vllm-ascend/issues/27219#issuecomment-7898542523",
        maintainer_evidence=(
            "Tracked in [RFC] Upstream Speculative Decoding Tracker (#27219, fallback and 310P graphs "
            "for vllm#74881) by @zhenwenqi2024 (#issuecomment-7898542523)."
        ),
    ),
    UpstreamPREntry(
        repo="vllm-project/vllm-ascend",
        number=27287,
        layer="L1",
        title="Decode-side balanced prefix affinity with asymmetric bounded slack",
        state=UpstreamPRState.OPEN_CI_GREEN,
        url="https://github.com/vllm-project/vllm-ascend/pull/27287",
    ),
    UpstreamPREntry(
        repo="vllm-project/vllm-ascend",
        number=27261,
        layer="L3",
        title="Zero-copy DLPack rebase for 2 MiB Mooncake KV cache static-kernel reuse",
        state=UpstreamPRState.OPEN_CI_GREEN,
        url="https://github.com/vllm-project/vllm-ascend/pull/27261",
    ),
    UpstreamPREntry(
        repo="vllm-project/vllm-ascend",
        number=27248,
        layer="L3",
        title="Freeze static kernel compilation after ACLGraph capture",
        state=UpstreamPRState.OPEN_CI_GREEN,
        url="https://github.com/vllm-project/vllm-ascend/pull/27248",
    ),
    UpstreamPREntry(
        repo="vllm-project/vllm-ascend",
        number=27423,
        layer="L3",
        title="Opt-in lossless MTP-only W8A8 FRACTAL_NZ lm_head (1.92-2.30x, E2E +8.82% c=1 / +6.30% c=64)",
        state=UpstreamPRState.OPEN_CI_GREEN,
        url="https://github.com/vllm-project/vllm-ascend/pull/27423",
    ),
    UpstreamPREntry(
        repo="vllm-project/vllm-ascend",
        number=28024,
        layer="L2",
        title="Mooncake SFA v2 spec transfer address propagation",
        state=UpstreamPRState.OPEN_CI_GREEN,
        url="https://github.com/vllm-project/vllm-ascend/pull/28024",
    ),
    UpstreamPREntry(
        repo="vllm-project/vllm-ascend",
        number=28075,
        layer="L3",
        title="GBSA indexer top-k & QSA Ascend alignment",
        state=UpstreamPRState.OPEN_CI_GREEN,
        url="https://github.com/vllm-project/vllm-ascend/pull/28075",
    ),
    UpstreamPREntry(
        repo="vllm-project/vllm-ascend",
        number=28161,
        layer="L3",
        title="Enable single-launch fused categorical sampling on Atlas A5 (950DT)",
        state=UpstreamPRState.OPEN_CI_GREEN,
        url="https://github.com/vllm-project/vllm-ascend/pull/28161",
    ),
    UpstreamPREntry(
        repo="vllm-project/vllm-ascend",
        number=28171,
        layer="L3",
        title="Persistent 2D-burst TextGR Triton kernels + HardwareProfile prefill crossover",
        state=UpstreamPRState.OPEN_CI_GREEN,
        url="https://github.com/vllm-project/vllm-ascend/pull/28171",
    ),
    UpstreamPREntry(
        repo="vllm-project/vllm-ascend",
        number=28175,
        layer="L3",
        title="Vectorized 2D split_qkv_rmsnorm_mrope Triton kernel (2.54x standalone)",
        state=UpstreamPRState.OPEN_CI_GREEN,
        url="https://github.com/vllm-project/vllm-ascend/pull/28175",
    ),
    UpstreamPREntry(
        repo="vllm-project/vllm-ascend",
        number=28176,
        layer="L3",
        title="Persistent 2D 4-tap burst qsa_compressed_cache Triton kernel (5.30x standalone)",
        state=UpstreamPRState.OPEN_CI_GREEN,
        url="https://github.com/vllm-project/vllm-ascend/pull/28176",
    ),
    UpstreamPREntry(
        repo="vllm-project/vllm-ascend",
        number=28183,
        layer="L3",
        title="Zero-copy contiguous mixed spec/non-spec GDN batch split",
        state=UpstreamPRState.OPEN_CI_GREEN,
        url="https://github.com/vllm-project/vllm-ascend/pull/28183",
    ),
    UpstreamPREntry(
        repo="vllm-project/vllm-ascend",
        number=28188,
        layer="L3",
        title="Persistent fused_gdn_prepare, vector moe_gate_add, and _store_qsa_rows Triton kernels",
        state=UpstreamPRState.OPEN_CI_GREEN,
        url="https://github.com/vllm-project/vllm-ascend/pull/28188",
    ),
    UpstreamPREntry(
        repo="vllm-project/vllm-ascend",
        number=28194,
        layer="L3",
        title="Persistent contiguous-token gated LayerNorm skipping inference Mean/Rstd stores",
        state=UpstreamPRState.OPEN_CI_GREEN,
        url="https://github.com/vllm-project/vllm-ascend/pull/28194",
    ),
    UpstreamPREntry(
        repo="vllm-project/vllm-ascend",
        number=28220,
        layer="L3",
        title="Persistent 3-tap shift-register Triton PLE prefill conv kernel (4.47x-6.77x)",
        state=UpstreamPRState.OPEN_CI_GREEN,
        url="https://github.com/vllm-project/vllm-ascend/pull/28220",
    ),
    UpstreamPREntry(
        repo="vllm-project/vllm-ascend",
        number=28296,
        layer="L3",
        title="Enable in-place QSA draft decode metadata update for multi-step speculator (Closes #28166)",
        state=UpstreamPRState.OPEN_CI_GREEN,
        url="https://github.com/vllm-project/vllm-ascend/pull/28296",
    ),
    UpstreamPREntry(
        repo="vllm-project/vllm-ascend",
        number=29137,
        layer="L3",
        title="Replace GDN spec token argsort with sort-free binary partition (zero aclnnSort AI_CPU fallback)",
        state=UpstreamPRState.OPEN_CI_GREEN,
        url="https://github.com/vllm-project/vllm-ascend/pull/29137",
    ),
    UpstreamPREntry(
        repo="vllm-project/vllm-ascend",
        number=28166,
        layer="L3",
        title="RFC: On-device draft decode QSA metadata refresh for fused MTP=2/3 ACLGraph",
        state=UpstreamPRState.RFC_PROPOSAL,
        url="https://github.com/vllm-project/vllm-ascend/issues/28166",
    ),
    UpstreamPREntry(
        repo="InferTurbo/RouteServer",
        number=31,
        layer="L1",
        title="[Historical Pre-Rust] Opt-in sr-bring v6 warm-shadow prefix scheduler (active routing now in open-infer-rsi-lab/router/; RouteServer gated on human release)",
        state=UpstreamPRState.RFC_PROPOSAL,
        url="https://gitcode.com/InferTurbo/RouteServer/pull/31",
    ),
    UpstreamPREntry(
        repo="InferTurbo/RouteServer",
        number=32,
        layer="L2",
        title="[Historical Pre-Rust] Two-phase quiesce-drain /cluster/rebind-role API (active routing now in open-infer-rsi-lab/router/; RouteServer gated on human release)",
        state=UpstreamPRState.RFC_PROPOSAL,
        url="https://gitcode.com/InferTurbo/RouteServer/pull/32",
    ),
    UpstreamPREntry(
        repo="vllm-project/vllm",
        number=75955,
        layer="L4",
        title="Warn at startup when tokenizer marks thinking tags special without reasoning parser",
        state=UpstreamPRState.OPEN_CI_GREEN,
        url="https://github.com/vllm-project/vllm/pull/75955",
    ),
    UpstreamPREntry(
        repo="Ascend/torchair",
        number=4342,
        layer="L3",
        title="Canonicalize static kernel cache hash and relocatable relative paths (#1148)",
        state=UpstreamPRState.OPEN_CI_GREEN,
        url="https://gitcode.com/Ascend/torchair/pull/4342",
    ),
    UpstreamPREntry(
        repo="Ascend/torchair",
        number=1148,
        layer="L3",
        title="Canonical static-kernel cache hash & relocatable artifact paths RFC",
        state=UpstreamPRState.RFC_PROPOSAL,
        url="https://gitcode.com/Ascend/torchair/issues/1148",
    ),
    UpstreamPREntry(
        repo="Ascend/pytorch",
        number=216,
        layer="L3",
        title="Cross-process static-kernel cache stability RFC",
        state=UpstreamPRState.RFC_PROPOSAL,
        url="https://github.com/Ascend/pytorch/issues/216",
    ),
)
