# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Typed schemas for the ``ascend_vllm.devtools.spec`` speculative decoding SDK."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass
class SpecConfig:
    """Declarative speculative decoding deployment & backend configuration."""

    method: str = "dmtp"
    k: int = 3
    draft_layers: int = 5
    full_attention_layers: int = 1
    draft_num_heads: int = 16
    draft_num_kv_heads: int = 2
    draft_head_dim: int = 256
    draft_query_slots: int = 8
    draft_kv_dtype: str = "bfloat16"
    backend: str = "fia"  # fia | fa3 | c8_headfold
    real_page_kv: bool = False
    merge_swa_groups: bool = True
    decoupled_k: bool = True
    pd_mode: bool = False
    kv_connector: str = ""
    driver_version: str = "25.5.1"
    max_num_seqs: int = 16
    decode_cg_max_reqs: int | None = None
    host_profile: str = "320vcpu_a3_910c"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class BreakevenPoint:
    """Analytical break-even metrics at a single serving concurrency."""

    concurrency: int
    sota_step_ms: float
    sota_al: float
    cand_step_ms: float
    cand_k: int
    sota_tok_s: float
    breakeven_al: float
    breakeven_uniform_p: float | None
    reachable: bool
    projected_al: float | None = None
    projected_tok_s: float | None = None
    projected_speedup_pct: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class BreakevenReport:
    """Multi-concurrency break-even evaluation with optional strict-guard verdict."""

    profile: str
    sota_al: float
    cand_k: int
    points: list[BreakevenPoint]
    strict_guard_passed: bool = True
    min_speedup_pct: float = 0.0
    synthetic_spec_config: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "profile": self.profile,
            "sota_al": self.sota_al,
            "cand_k": self.cand_k,
            "strict_guard_passed": self.strict_guard_passed,
            "min_speedup_pct": self.min_speedup_pct,
            "points": [p.to_dict() for p in self.points],
            "synthetic_spec_config": self.synthetic_spec_config,
        }


@dataclass(frozen=True)
class DraftVariantSpec:
    """Declarative draft architecture variant for dummy/training co-design."""

    name: str
    num_layers: int = 3
    full_attention_layer_ids: tuple[int, ...] = ()
    head_dim: int = 256
    num_attention_heads: int = 16
    num_kv_heads: int = 2
    hc_count: int = 4
    swa_window_size: int = 2048
    intermediate_size: int | None = None
    partial_rotary_factor: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class DraftKVBudget:
    """Analytical KV-pool byte & capacity projection for a draft configuration."""

    label: str
    kv_dtype: str
    real_page_kv: bool
    num_draft_layers: int
    full_attention_layers: int
    draft_bytes_per_block: int
    pool_bytes_per_block: int
    est_pool_blocks: int
    kv_groups: int
    est_max_concurrency: float
    est_kv_tokens: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class DraftBillRow:
    """Measured step-latency and KV capacity record for one draft architecture."""

    name: str
    k: int
    step_ms_by_c: dict[int, float]
    kv_tokens: int | None = None
    pool_mb_per_block: float | None = None
    notes: str = ""
    extra: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
