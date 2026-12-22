# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Cloud-service prefix-cache harness audit & Atlas A3 SuperKernel guardrails.

Prior-art attribution:
- Agent append-only prefix-cache discipline inspired by `agent-harness-cacheable-history`
  in `lxe/inference-optimization` (CC0-1.0).
- Atlas A3 SuperKernel boundary rule (`INFER-RSI-E014`) empirically verified on 910C.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from infer_rsi.core.types import CheckFinding, Severity


@dataclass(frozen=True)
class TurnPrefixAudit:
    """Prefix-reuse breakdown between consecutive turns of an agent session."""

    turn_index: int
    prev_tokens_est: int
    curr_tokens_est: int
    lcp_tokens_est: int
    last_snapshot_anchor: int
    wasted_tokens_token_kv: int
    wasted_tokens_hybrid_ssm: int
    first_diverged_msg_idx: int
    reason: str


def _estimate_msg_tokens(msg: Mapping[str, Any]) -> int:
    role = str(msg.get("role", ""))
    content = msg.get("content", "")
    if isinstance(content, list):
        txt = " ".join(str(p.get("text", p)) if isinstance(p, Mapping) else str(p) for p in content)
    else:
        txt = str(content)
    tool_calls = str(msg.get("tool_calls", ""))
    raw_chars = len(role) + len(txt) + len(tool_calls)
    return max(4, (raw_chars + 3) // 4)


def _canonical_msg(msg: Mapping[str, Any]) -> tuple[str, str, str]:
    return (str(msg.get("role", "")), str(msg.get("content", "")), str(msg.get("tool_calls", "")))


def audit_agent_harness_history(
    turns: Sequence[Sequence[Mapping[str, Any]]],
    *,
    block_size: int = 640,
    prefill_tok_per_s: float = 12000.0,
) -> dict[str, Any]:
    """Audit multi-turn agent message traces for non-append-only prefix breaks.

    Under hybrid linear-attention + full-attention models (e.g., Qwen4 GDN+QSA),
    prefix state is restored from periodic block anchors (`block_size=640`).
    Rewriting or deleting even one short earlier message shifts the longest
    common prefix below the last snapshot anchor and forces expensive re-prefill.
    """
    breaks: list[TurnPrefixAudit] = []
    total_wasted_ssm = 0
    total_wasted_kv = 0
    for idx in range(1, len(turns)):
        prev_msgs = turns[idx - 1]
        curr_msgs = turns[idx]
        prev_toks = [_estimate_msg_tokens(m) for m in prev_msgs]
        curr_toks = [_estimate_msg_tokens(m) for m in curr_msgs]
        prev_total = sum(prev_toks)
        curr_total = sum(curr_toks)
        lcp_tok = 0
        div_idx = -1
        for mi in range(min(len(prev_msgs), len(curr_msgs))):
            if _canonical_msg(prev_msgs[mi]) == _canonical_msg(curr_msgs[mi]):
                lcp_tok += prev_toks[mi]
            else:
                div_idx = mi
                break
        if div_idx == -1 and len(curr_msgs) < len(prev_msgs):
            div_idx = len(curr_msgs)
        if div_idx == -1:
            continue
        last_anchor = (prev_total // block_size) * block_size if block_size > 0 else prev_total
        usable_anchor = (lcp_tok // block_size) * block_size if block_size > 0 else lcp_tok
        wasted_kv = max(0, prev_total - lcp_tok)
        wasted_ssm = max(0, last_anchor - usable_anchor)
        reason = (
            "system_prompt_mutated"
            if div_idx == 0 and str(prev_msgs[0].get("role", "")) == "system"
            else ("history_truncated_or_note_dropped" if len(curr_msgs) <= len(prev_msgs) else "earlier_turn_rewritten")
        )
        total_wasted_kv += wasted_kv
        total_wasted_ssm += wasted_ssm
        breaks.append(
            TurnPrefixAudit(
                turn_index=idx,
                prev_tokens_est=prev_total,
                curr_tokens_est=curr_total,
                lcp_tokens_est=lcp_tok,
                last_snapshot_anchor=last_anchor,
                wasted_tokens_token_kv=wasted_kv,
                wasted_tokens_hybrid_ssm=wasted_ssm,
                first_diverged_msg_idx=div_idx,
                reason=reason,
            )
        )
    wasted_s = round(total_wasted_ssm / max(prefill_tok_per_s, 1.0), 3)
    finding: CheckFinding | None = None
    if breaks:
        finding = CheckFinding(
            code="INFER-RSI-E015",
            severity=Severity.WARN if total_wasted_ssm < 8192 else Severity.ERROR,
            title="Agent harness broke append-only prefix cache history",
            message=(
                f"Detected {len(breaks)} non-append-only turn mutation(s); estimated "
                f"{total_wasted_ssm} hybrid-SSM tokens re-prefilled (~{wasted_s}s wasted TTFT)."
            ),
            remediation=(
                "Keep sent chat/tool history strictly append-only: freeze system prompts "
                "and append superseding notes as new tail messages instead of editing/deleting past turns."
            ),
            evidence={
                "break_count": len(breaks),
                "total_wasted_tokens_hybrid_ssm": total_wasted_ssm,
                "total_wasted_tokens_kv": total_wasted_kv,
                "estimated_wasted_prefill_s": wasted_s,
                "first_break_turn": breaks[0].turn_index,
                "first_break_msg_idx": breaks[0].first_diverged_msg_idx,
                "first_break_reason": breaks[0].reason,
            },
        )
    return {
        "turns_audited": len(turns),
        "block_size": block_size,
        "break_count": len(breaks),
        "total_wasted_tokens_kv": total_wasted_kv,
        "total_wasted_tokens_hybrid_ssm": total_wasted_ssm,
        "estimated_wasted_prefill_s": wasted_s,
        "breaks": [b.__dict__ for b in breaks],
        "finding": finding,
    }


def check_superkernel_multistream_guard(
    additional_config: Mapping[str, Any] | None,
    *,
    tp_size: int = 1,
) -> CheckFinding | None:
    """Guard against enabling multistream_overlap_shared_expert on TP=1 Atlas A3 SuperKernel.

    Empirical 910C boundary (Arm1 + O32):
    - Legacy npugraph_ex + SuperKernel/static_kernel: O32 fragments 41-layer MoE
      SuperKernels (+14,214 kernels), regressing -10.3% c=1 / -4.6% c=64.
    - Next-gen non-npugraph_ex (`enable_npugraph_ex=False`): no SuperKernel exists,
      so O32 cleanly overlaps GroupedMatmul with shared experts (-0.68ms, 15.25->14.57ms).
    """
    cfg = additional_config or {}
    if not bool(cfg.get("multistream_overlap_shared_expert", False)):
        return None
    comp = cfg.get("ascend_compilation_config") or {}
    if not isinstance(comp, Mapping):
        comp = {}
    if comp.get("enable_npugraph_ex") is False:
        return None
    static_kern = bool(comp.get("enable_static_kernel", False))
    super_kern = bool(comp.get("enable_super_kernel", False))
    if tp_size != 1 or not (static_kern or super_kern):
        return None
    return CheckFinding(
        code="INFER-RSI-E014",
        severity=Severity.WARN,
        title="multistream_overlap_shared_expert fragments TP=1 Atlas A3 SuperKernel",
        message=(
            "Enabling multistream_overlap_shared_expert=True with TP=1 under legacy SuperKernel/static_kernel "
            "inserts cross-stream sync barriers inside MoE SuperKernel boundaries "
            "(measured -10.3% c=1 / -4.6% c=64 throughput regression, +14,214 unfused kernels on 910C)."
        ),
        remediation=(
            'Keep "multistream_overlap_shared_expert": false under legacy SuperKernel, '
            'or migrate to next-gen enable_npugraph_ex=false where O32 unlocks -0.68ms c=64.'
        ),
        evidence={
            "tp_size": tp_size,
            "enable_static_kernel": static_kern,
            "enable_super_kernel": super_kern,
            "enable_npugraph_ex": comp.get("enable_npugraph_ex", True),
            "measured_c1_delta_pct": -10.3,
            "measured_c64_delta_pct": -4.6,
        },
    )


def _extract_tool_parser_state(argv: Sequence[str] | str) -> tuple[bool, str]:
    """Parse ``--enable-auto-tool-choice`` and ``--tool-call-parser`` from CLI args."""
    tokens = argv.split() if isinstance(argv, str) else list(argv)
    enabled = False
    parser_name = ""
    i = 0
    while i < len(tokens):
        tok = str(tokens[i]).strip()
        if tok == "--enable-auto-tool-choice":
            enabled = True
        elif tok.startswith("--tool-call-parser="):
            parser_name = tok.split("=", 1)[1].strip()
        elif tok == "--tool-call-parser" and i + 1 < len(tokens):
            parser_name = str(tokens[i + 1]).strip()
            i += 1
        i += 1
    return enabled, parser_name


def check_pd_tool_parser_parity(
    prefill_args: Sequence[str] | str = (),
    decode_args: Sequence[str] | str = (),
    *,
    prefill_enable_auto_tool_choice: bool | None = None,
    decode_enable_auto_tool_choice: bool | None = None,
    prefill_tool_call_parser: str | None = None,
    decode_tool_call_parser: str | None = None,
) -> CheckFinding | None:
    """Enforce symmetric Function Calling tool-call parser flags on PD Prefill and Decode.

    In streaming PD disaggregation, requests with ``tool_choice=auto`` hit both Prefill
    (first-token generation/reuse) and Decode (continuation). Enabling
    ``--enable-auto-tool-choice --tool-call-parser`` on only one side fails with HTTP 400.
    """
    p_en, p_parser = _extract_tool_parser_state(prefill_args)
    d_en, d_parser = _extract_tool_parser_state(decode_args)
    if prefill_enable_auto_tool_choice is not None:
        p_en = bool(prefill_enable_auto_tool_choice)
    if decode_enable_auto_tool_choice is not None:
        d_en = bool(decode_enable_auto_tool_choice)
    if prefill_tool_call_parser is not None:
        p_parser = prefill_tool_call_parser.strip()
    if decode_tool_call_parser is not None:
        d_parser = decode_tool_call_parser.strip()

    if not p_en and not d_en and not p_parser and not d_parser:
        return None
    if p_en and d_en and p_parser and p_parser == d_parser:
        return None

    return CheckFinding(
        code="INFER-RSI-E016",
        severity=Severity.ERROR,
        title="Asymmetric Function Calling tool-call parser flags across PD Prefill and Decode",
        message=(
            f"PD streaming Function Calling requires symmetric flags on both Prefill "
            f"(enable={p_en}, parser={p_parser or 'unset'}) and Decode "
            f"(enable={d_en}, parser={d_parser or 'unset'}); single-side setup fails with HTTP 400."
        ),
        remediation=(
            "Pass identical --enable-auto-tool-choice --tool-call-parser <parser> "
            "(e.g. qwen3_coder / hermes) to BOTH Prefill and Decode ranks; never strip tool_choice on Decode."
        ),
        evidence={
            "prefill_enable_auto_tool_choice": p_en,
            "decode_enable_auto_tool_choice": d_en,
            "prefill_tool_call_parser": p_parser,
            "decode_tool_call_parser": d_parser,
        },
    )
