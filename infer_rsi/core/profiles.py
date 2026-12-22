# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Model-agnostic profile registry decoupling SDK engines from model-specific anchors."""

from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class HostProfileSpec:
    """Verified hardware host class for strict same-host comparison."""

    name: str
    vcpus: int
    accelerator: str
    recommended_cell: str
    notes: str = ""


@dataclass(frozen=True)
class ModelProfile:
    """Declarative model specification consumed by devtools SDK engines."""

    name: str
    family: str
    default_block_size: int
    kernel_page_size: int
    target_shared_page_bytes: int
    target_shared_slots: int
    target_ple_bytes_per_block: int
    default_sota_method: str
    default_sota_k: int
    default_sota_al: float
    default_sota_step_ms_by_c: dict[int, float] = field(default_factory=dict)
    default_draft_num_heads: int = 16
    default_draft_num_kv_heads: int = 2
    default_draft_head_dim: int = 256
    default_draft_query_slots: int = 8
    default_draft_swa_window: int = 2048
    mrope_section: tuple[int, ...] = (11, 11, 10)
    host_profiles: tuple[HostProfileSpec, ...] = ()
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


_REGISTRY: dict[str, ModelProfile] = {}


def register_profile(profile: ModelProfile) -> ModelProfile:
    """Register or replace a named ``ModelProfile`` in the process registry."""
    key = profile.name.strip().lower()
    if not key:
        raise ValueError("ModelProfile.name must be non-empty")
    _REGISTRY[key] = profile
    return profile


def get_profile(name: str) -> ModelProfile:
    """Look up a registered ``ModelProfile`` by case-insensitive name."""
    key = name.strip().lower()
    if key not in _REGISTRY:
        known = ", ".join(sorted(_REGISTRY))
        raise KeyError(f"Unknown model profile {name!r}. Registered: [{known}]")
    return _REGISTRY[key]


def list_profiles() -> list[ModelProfile]:
    """Return all registered ``ModelProfile`` objects sorted by name."""
    return [_REGISTRY[k] for k in sorted(_REGISTRY)]


def load_profile_from_dict(data: dict[str, Any], *, register: bool = True) -> ModelProfile:
    """Build a ``ModelProfile`` from a declarative JSON/dict payload (<50 LOC onboarding)."""
    hosts = tuple(
        HostProfileSpec(
            name=str(h["name"]),
            vcpus=int(h["vcpus"]),
            accelerator=str(h["accelerator"]),
            recommended_cell=str(h.get("recommended_cell", "")),
            notes=str(h.get("notes", "")),
        )
        for h in data.get("host_profiles", ())
    )
    step_ms = {int(k): float(v) for k, v in (data.get("default_sota_step_ms_by_c") or {}).items()}
    prof = ModelProfile(
        name=str(data["name"]),
        family=str(data["family"]),
        default_block_size=int(data["default_block_size"]),
        kernel_page_size=int(data.get("kernel_page_size", 128)),
        target_shared_page_bytes=int(data["target_shared_page_bytes"]),
        target_shared_slots=int(data.get("target_shared_slots", 1)),
        target_ple_bytes_per_block=int(data.get("target_ple_bytes_per_block", 0)),
        default_sota_method=str(data.get("default_sota_method", "mtp")),
        default_sota_k=int(data.get("default_sota_k", 1)),
        default_sota_al=float(data.get("default_sota_al", 1.5)),
        default_sota_step_ms_by_c=step_ms,
        default_draft_num_heads=int(data.get("default_draft_num_heads", 16)),
        default_draft_num_kv_heads=int(data.get("default_draft_num_kv_heads", 2)),
        default_draft_head_dim=int(data.get("default_draft_head_dim", 128)),
        default_draft_query_slots=int(data.get("default_draft_query_slots", 8)),
        default_draft_swa_window=int(data.get("default_draft_swa_window", 2048)),
        mrope_section=tuple(int(x) for x in data.get("mrope_section", ())),
        host_profiles=hosts,
        metadata=dict(data.get("metadata") or {}),
    )
    if register:
        register_profile(prof)
    return prof


def load_profile_file(path: str | Path, *, register: bool = True) -> list[ModelProfile]:
    """Load one or a list of ``ModelProfile`` definitions from a JSON file."""
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    items = raw if isinstance(raw, list) else [raw]
    return [load_profile_from_dict(item, register=register) for item in items]


def register_profiles_from_env(env_var: str = "INFER_RSI_PROFILE_PATHS") -> list[ModelProfile]:
    """Load colon-separated JSON profile files from ``env_var`` if set."""
    val = os.getenv(env_var, "").strip()
    if not val:
        return []
    loaded: list[ModelProfile] = []
    for entry in val.split(os.pathsep):
        p = entry.strip()
        if p and Path(p).is_file():
            loaded.extend(load_profile_file(p, register=True))
    return loaded


def _register_builtins() -> None:
    register_profile(
        ModelProfile(
            name="qwen4-35b-a3b",
            family="qwen4_moe",
            default_block_size=1152,
            kernel_page_size=128,
            target_shared_page_bytes=2_359_296,
            target_shared_slots=11,
            target_ple_bytes_per_block=1_048_576,
            default_sota_method="mtp",
            default_sota_k=1,
            default_sota_al=1.76,
            default_sota_step_ms_by_c={1: 18.50, 4: 22.64, 8: 24.44, 12: 27.98},
            default_draft_num_heads=16,
            default_draft_num_kv_heads=2,
            default_draft_head_dim=256,
            default_draft_query_slots=8,
            default_draft_swa_window=2048,
            mrope_section=(11, 11, 10),
            host_profiles=(
                HostProfileSpec(
                    name="320vcpu_a3_910c",
                    vcpus=320,
                    accelerator="Atlas A3 (910C)",
                    recommended_cell="6P+2D (8-die) or 3P+1D (4-die)",
                    notes="High-vCPU host; sustains 8-die single-host PD cells cleanly.",
                ),
                HostProfileSpec(
                    name="192vcpu_a3_910c",
                    vcpus=192,
                    accelerator="Atlas A3 (910C)",
                    recommended_cell="2x independent 3P+1D (4-die) cells",
                    notes="Mid-vCPU host; 4-die 3P+1D cell avoids 8-die host-CPU dilution.",
                ),
                HostProfileSpec(
                    name="384vcpu_a5_950dt",
                    vcpus=384,
                    accelerator="Atlas A5 (950DT)",
                    recommended_cell="DP=8 Hybrid (Chat/Coding) or 4P+4D DEVICE_URMA PD (RAG/Jitter-SLA)",
                    notes="96 GiB HBM/die, 71.6K tok/s 8-card peak (13.18M tok/MW), Full MME 2,181.37 lossless.",
                ),
            ),
            metadata={
                "mme_baseline_mean": 2186.23,
                "mme_baseline_std": 11.85,
                "mme_hard_gate": 2120.64,
                "mme_lossless_band": [2162.5, 2209.9],
                "dmtp_driver_safe_pin": "25.5.1",
                "dmtp_driver_known_caveat": "26.1.3 (507035 on DMTP)",
                "nextgen_attention_target": "flash_attn_npu_3 (FA3) / CANN FA_v1",
                "workload_niche": "high_throughput_agent_rag_multimodal",
            },
        )
    )
    register_profile(
        ModelProfile(
            name="qwen4-27b-dense",
            family="qwen4_dense",
            default_block_size=128,
            kernel_page_size=128,
            target_shared_page_bytes=1_048_576,
            target_shared_slots=1,
            target_ple_bytes_per_block=0,
            default_sota_method="mtp",
            default_sota_k=2,
            default_sota_al=2.15,
            default_sota_step_ms_by_c={1: 24.0, 8: 31.0, 16: 38.0},
            default_draft_num_heads=16,
            default_draft_num_kv_heads=2,
            default_draft_head_dim=128,
            default_draft_query_slots=8,
            default_draft_swa_window=2048,
            mrope_section=(11, 11, 10),
            host_profiles=(
                HostProfileSpec(
                    name="320vcpu_a3_910c",
                    vcpus=320,
                    accelerator="Atlas A3 (910C)",
                    recommended_cell="TP2/TP4 Hybrid or 4P+4D (8-die)",
                    notes="Heavy coding & deep reasoning dense flagship tier complementing 35B-A3B.",
                ),
                HostProfileSpec(
                    name="a5_950dt_16die",
                    vcpus=320,
                    accelerator="Atlas A5 (950DT)",
                    recommended_cell="12P+4D or 8P+8D (16-die)",
                    notes="Next-gen A5 device-length FA_v1 + pure FX/Triton target.",
                ),
            ),
            metadata={
                "nextgen_attention_target": "flash_attn_npu_3 (FA3) / CANN FA_v1",
                "workload_niche": "heavy_coding_deep_reasoning",
            },
        )
    )
    register_profile(
        ModelProfile(
            name="qwen3-next-80b-a3b",
            family="qwen3_next",
            default_block_size=1024,
            kernel_page_size=128,
            target_shared_page_bytes=2_097_152,
            target_shared_slots=12,
            target_ple_bytes_per_block=0,
            default_sota_method="mtp",
            default_sota_k=1,
            default_sota_al=1.72,
            default_sota_step_ms_by_c={1: 16.0, 8: 22.0, 16: 26.5},
            default_draft_num_heads=16,
            default_draft_num_kv_heads=2,
            default_draft_head_dim=256,
            default_draft_query_slots=4,
            default_draft_swa_window=2048,
            mrope_section=(),
            host_profiles=(
                HostProfileSpec(
                    name="320vcpu_a3_910c",
                    vcpus=320,
                    accelerator="Atlas A3 (910C)",
                    recommended_cell="TP4 or 3P+1D (4-die)",
                    notes="Hybrid GDN/Full-Attention MoE reference profile proving multi-model SDK generality.",
                ),
            ),
            metadata={"hybrid_recurrent_layers": 36, "full_attention_layers": 12},
        )
    )
    register_profiles_from_env()


_register_builtins()
