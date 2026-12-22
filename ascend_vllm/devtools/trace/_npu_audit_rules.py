# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""Built-in Gate-2 NPU trace silent-degradation rules & operator family classifiers."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class AuditThresholds:
    min_npu_busy_pct: float = 90.0
    max_aicpu_us_per_step: float = 0.0
    max_kernels_per_step: float = 2500.0
    max_rank_wait_skew_ratio: float = 1.5
    min_rank_wait_ms_for_straggler: float = 5.0


RulePlugin = Callable[[dict[str, Any], AuditThresholds], list[dict[str, Any]]]

BENIGN_HARDWARE_METADATA_AICPU_SUBSTRINGS: tuple[str, ...] = (
    "genericblocksparseattentionmetadata",
    "lightningindexerv2metadata",
    "computefametadata",
)


def _is_benign_metadata_aicpu(name: str, ktype: str) -> bool:
    hay = f"{name} {ktype}".lower()
    return any(tok in hay for tok in BENIGN_HARDWARE_METADATA_AICPU_SUBSTRINGS)


def _rule_host_sync_bubble(m: dict[str, Any], cfg: AuditThresholds) -> list[dict[str, Any]]:
    if m["npu_busy_pct"] < cfg.min_npu_busy_pct:
        bubble_ms = (m["_wall_us"] - m["_busy_us"]) / 1000.0 / m["decode_steps"]
        return [{
            "rule": "HOST_SYNC_BUBBLE",
            "severity": "FAIL",
            "detail": f"NPU busy {m['npu_busy_pct']:.1f}% < threshold {cfg.min_npu_busy_pct:.1f}% (bubble {bubble_ms:.2f} ms/step)",
        }]
    return []


def _rule_aicpu_fallback(m: dict[str, Any], cfg: AuditThresholds) -> list[dict[str, Any]]:
    actionable_us = float(m.get("aicpu_actionable_us_per_step", m["aicpu_us_per_step"]))
    actionable_calls = float(m.get("aicpu_actionable_calls_per_step", m["aicpu_calls_per_step"]))
    meta_us = float(m.get("aicpu_metadata_us_per_step", 0.0))
    if actionable_us > cfg.max_aicpu_us_per_step:
        return [{
            "rule": "AICPU_FALLBACK",
            "severity": "FAIL",
            "detail": (
                f"Actionable AI_CPU fallback kernels in pure decode: {actionable_calls:.2f} calls/step "
                f"({actionable_us:.1f} us/step > {cfg.max_aicpu_us_per_step:.1f} us; "
                f"benign hardware-metadata AI_CPU={meta_us:.1f} us/step)"
            ),
        }]
    return []


def _rule_kernel_launch_storm(m: dict[str, Any], cfg: AuditThresholds) -> list[dict[str, Any]]:
    if m["kernels_per_step"] > cfg.max_kernels_per_step:
        return [{
            "rule": "KERNEL_LAUNCH_STORM",
            "severity": "WARN",
            "detail": f"{m['kernels_per_step']:.0f} kernels/step exceeds budget {cfg.max_kernels_per_step:.0f}",
        }]
    return []


def _rule_skinny_bf16_matmul(m: dict[str, Any], _cfg: AuditThresholds) -> list[dict[str, Any]]:
    skinny_us = float(m.get("skinny_bf16_matmul_us_per_step", 0.0))
    if skinny_us >= 200.0:
        return [{
            "rule": "SKINNY_BF16_MATMUL_FRAGMENTATION",
            "severity": "WARN",
            "detail": (
                f"Unmerged skinny BF16 MatMuls (N<=16, e.g. expert_gate / in_proj_ba): "
                f"{skinny_us:.1f} us/step; consider F1/F1-3way or GDN in_proj fusion"
            ),
        }]
    return []


def _rule_multirank_straggler(m: dict[str, Any], cfg: AuditThresholds) -> list[dict[str, Any]]:
    strag = m.get("multirank_straggler")
    if not strag:
        return []
    ratio = float(strag.get("wait_skew_ratio", 1.0))
    max_wait = float(strag.get("max_wait_ms", 0.0))
    if max_wait >= cfg.min_rank_wait_ms_for_straggler and ratio > cfg.max_rank_wait_skew_ratio:
        return [{
            "rule": "MULTIRANK_STRAGGLER_SKEW",
            "severity": "WARN",
            "detail": (
                f"Cross-rank HCCL wait skew {ratio:.2f}x > {cfg.max_rank_wait_skew_ratio:.2f}x "
                f"(slowest/least-waiting candidate rank={strag.get('suspected_straggler_rank')}, "
                f"max_wait={max_wait:.2f} ms)"
            ),
        }]
    return []


def _classify_operator_family(name: str, ktype: str, shapes: str) -> str:
    n = f"{name} {ktype}".lower()
    if any(k in n for k in ("megamoe", "moegating", "moeinit", "moetoken", "groupedmatmul")):
        return "MegaMoe_Routing"
    if any(k in n for k in ("_hc_", "textgatedresidual", "qwen4_hc_")) or (
        "matmul" in n and ("8192;512,17,16,16" in shapes or "256;16,512,16,16" in shapes or ",8192;" in shapes)
    ):
        return "TextGR_HyperConnections"
    if any(k in n for k in ("gateddeltarule", "causalconv1d", "fused_gdn")) or (
        "matmul" in n and ("193,128,16,16" in shapes or ";3072,2048" in shapes)
    ):
        return "GDN_LinearAttn"
    if any(k in n for k in ("blocksparseattention", "lightningindexer", "_qsa_", "split_qkv_rmsnorm")):
        return "QSA_SparseAttn"
    if "_f1_" in n or ("matmul" in n and (";513,2048" in shapes or ";528,2048" in shapes or ";128,2048" in shapes)):
        return "SharedExpert_MoEEntry"
    if "hcom_" in n or name == "AivKernel":
        return "HCCL_Collectives"
    if "matmul" in n or "quantbatchmatmul" in n:
        return "Dense_MatMul"
    return "Elementwise_Misc"


def _parse_unaligned_nd_matmul_n(shapes: str) -> tuple[int, int] | None:
    clean = shapes.strip().strip('"')
    parts = clean.split(";")
    if len(parts) < 2:
        return None
    rhs = [p.strip() for p in parts[1].split(",") if p.strip().isdigit()]
    if len(rhs) != 2:
        return None
    n_dim, k_dim = int(rhs[0]), int(rhs[1])
    if n_dim > 16 and (n_dim % 16 != 0):
        return (n_dim, k_dim)
    return None


def _rule_unaligned_matmul(m: dict[str, Any], _cfg: AuditThresholds) -> list[dict[str, Any]]:
    items = m.get("unaligned_matmuls") or []
    out: list[dict[str, Any]] = []
    for it in items:
        if it["us_per_step"] >= 100.0:
            out.append({
                "rule": "UNALIGNED_MATMUL_N",
                "severity": "WARN",
                "detail": (
                    f"Non-16-aligned ND MatMul shape {it['shape']} (N={it['n_dim']} -> pad to {it['pad_to']}): "
                    f"{it['calls_per_step']:.1f} calls/step, {it['us_per_step']:.1f} us/step (avg {it['avg_us']:.2f} us)"
                ),
            })
    return out


def _rule_moe_dual_collective(m: dict[str, Any], _cfg: AuditThresholds) -> list[dict[str, Any]]:
    sig = m.get("moe_dual_collective") or {}
    if sig.get("detected"):
        return [{
            "rule": "MOE_REDUNDANT_SHARED_ALLREDUCE",
            "severity": "WARN",
            "detail": (
                f"MegaMoe ({sig['megamoe_calls_per_step']:.1f}/step) paired with TP-sharded shared_expert down_proj "
                f"({sig['shared_down_calls_per_step']:.1f}/step, {sig['comm_not_overlapped_ms']:.2f} ms unoverlapped comm): "
                f"candidate for enable_shared_expert_dp=true or VLLM_ASCEND_QWEN4_FUSE_MOE_LOCAL_SHARED=1 (-40 AllReduces/step)"
            ),
        }]
    return []


DEFAULT_RULES: tuple[RulePlugin, ...] = (
    _rule_host_sync_bubble,
    _rule_aicpu_fallback,
    _rule_kernel_launch_storm,
    _rule_skinny_bf16_matmul,
    _rule_unaligned_matmul,
    _rule_moe_dual_collective,
    _rule_multirank_straggler,
)
