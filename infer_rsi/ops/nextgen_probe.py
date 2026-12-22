# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Stage E Next-Gen Ascend Substrate & Multi-Model Readiness Probe (`infer-rsi ops nextgen-probe`).

Evaluates whether a local host/container exposes expanding next-generation Ascend
substrates (FA3 `flash_attn_npu_3`, CANN `FA_v1`, pure `VllmInductorPass` +
`triton-ascend`, native AOT/Mega-AOT, `CaMemAllocator`, `proxy_rs` V2.11) vs
retiring legacy paths (FIA host graph-task updates, `npugraph_ex` / `static_kernel`),
producing deterministic A/B readiness verdicts for cloud-service upgrades.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import importlib.util
from pathlib import Path
from typing import Any


@dataclass
class SubstrateSignal:
    pillar: str
    name: str
    status: str  # ready | partial | missing
    detail: str


@dataclass
class NextGenProbeReport:
    verdict: str  # NEXTGEN_READY_FOR_AB | NEXTGEN_PARTIAL_MIGRATION | LEGACY_SUBSTRATE_LOCAL_ONLY
    readiness_score: int
    max_score: int
    fa3_ready: bool
    fa_v1_ready: bool
    triton_ready: bool
    inductor_passes_ready: bool
    camem_sleep_ready: bool
    retiring_flags_detected: list[str] = field(default_factory=list)
    signals: list[SubstrateSignal] = field(default_factory=list)
    recommended_actions: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _has_module(mod_name: str, installed_pkgs: set[str] | None = None) -> bool:
    if installed_pkgs is not None:
        norm = mod_name.lower().replace("-", "_")
        return norm in installed_pkgs
    try:
        return importlib.util.find_spec(mod_name) is not None
    except Exception:
        return False


def probe_nextgen_substrate(
    *,
    vllm_ascend_root: str | Path | None = None,
    installed_packages: list[str] | None = None,
    active_env: dict[str, str] | None = None,
) -> NextGenProbeReport:
    """Audit next-gen attention, compiler/Triton, and graph-lifecycle readiness."""
    pkg_set = {p.strip().lower().replace("-", "_") for p in installed_packages} if installed_packages is not None else None
    va_root = Path(vllm_ascend_root) if vllm_ascend_root else None
    env = active_env or {}

    def _has_va_file(rel: str) -> bool:
        return bool(va_root and (va_root / rel).is_file())

    has_fa3_pkg = _has_module("flash_attn_npu_3", pkg_set) or _has_module("flash_attn_npu_v3", pkg_set)
    has_fa3_code = _has_va_file("vllm_ascend/attention/flash_attention_v3.py") or _has_va_file("vllm_ascend/attention/fa3_v1.py")
    fa3_ready = has_fa3_pkg and (has_fa3_code or va_root is None)

    fa_v1_ready = _has_va_file("vllm_ascend/attention/fa_v1.py")
    triton_ready = _has_module("triton", pkg_set) or _has_module("triton_ascend", pkg_set)
    inductor_passes_ready = _has_va_file("vllm_ascend/compilation/graph_fusion_pass_manager.py") and _has_va_file(
        "vllm_ascend/compilation/passes/norm_quant_fusion_pass.py"
    )
    camem_sleep_ready = _has_va_file("vllm_ascend/worker/worker.py") or _has_module("torch_npu", pkg_set)

    signals = [
        SubstrateSignal(
            pillar="Pillar1_Attention",
            name="FA3_flash_attn_npu_3",
            status="ready" if fa3_ready else ("partial" if (has_fa3_pkg or has_fa3_code) else "missing"),
            detail=f"pkg={has_fa3_pkg}, backend_code={has_fa3_code}",
        ),
        SubstrateSignal(
            pillar="Pillar1_Attention",
            name="CANN_FA_v1_device_length",
            status="ready" if fa_v1_ready else "missing",
            detail="vllm_ascend/attention/fa_v1.py present" if fa_v1_ready else "fa_v1.py absent in base",
        ),
        SubstrateSignal(
            pillar="Pillar2_Compiler_Ops",
            name="Triton_Ascend_and_VllmInductorPass",
            status="ready" if (triton_ready and inductor_passes_ready) else ("partial" if (triton_ready or inductor_passes_ready) else "missing"),
            detail=f"triton={triton_ready}, fx_passes={inductor_passes_ready}",
        ),
        SubstrateSignal(
            pillar="Pillar3_GraphLifecycle",
            name="CaMemAllocator_ACLGraph_ElasticPool",
            status="ready" if camem_sleep_ready else "missing",
            detail="native ACLGraph + CaMem sleep/wake path available" if camem_sleep_ready else "torch_npu/worker absent",
        ),
    ]

    retiring: list[str] = []
    if str(env.get("VLLM_ASCEND_ENABLE_NPUGRAPH_EX", "")).lower() in ("1", "true"):
        retiring.append("enable_npugraph_ex=true (retiring compiler path)")
    if str(env.get("VLLM_ASCEND_ENABLE_STATIC_KERNEL", "")).lower() in ("1", "true"):
        retiring.append("enable_static_kernel=true (retiring static-kernel path)")

    score = sum(2 if s.status == "ready" else (1 if s.status == "partial" else 0) for s in signals)
    max_score = len(signals) * 2
    if fa3_ready and triton_ready and inductor_passes_ready:
        verdict = "NEXTGEN_READY_FOR_AB"
    elif score >= 3:
        verdict = "NEXTGEN_PARTIAL_MIGRATION"
    else:
        verdict = "LEGACY_SUBSTRATE_LOCAL_ONLY"

    actions: list[str] = []
    if not fa3_ready:
        actions.append("Acquire flash_attn_npu_3 wheel/CANN package to benchmark device-tiling FA3 vs current FIA baseline.")
    else:
        actions.append("Run same-die A/B benchmark: FA3 device-tiling vs current Full 6-Pack on Qwen4 16K/24K workloads.")
    if triton_ready and inductor_passes_ready:
        actions.append("Run same-die A/B benchmark: enable_npugraph_ex=False (pure VllmInductorPass + Triton) vs static_kernel.")
    else:
        actions.append("Keep current 6-Pack for production serving; upgrade base image with triton-ascend + VllmInductorPass before pivoting.")

    return NextGenProbeReport(
        verdict=verdict,
        readiness_score=score,
        max_score=max_score,
        fa3_ready=fa3_ready,
        fa_v1_ready=fa_v1_ready,
        triton_ready=triton_ready,
        inductor_passes_ready=inductor_passes_ready,
        camem_sleep_ready=camem_sleep_ready,
        retiring_flags_detected=retiring,
        signals=signals,
        recommended_actions=actions,
    )
