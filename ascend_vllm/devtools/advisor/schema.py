# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Typed schemas for ``ascend_vllm.devtools.advisor`` (Scenario Advisory, Doctor & PD Pareto)."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass(frozen=True)
class ScenarioSpec:
    """5-axis customer deployment intake specification."""

    host_profile: str = "320vcpu_a3_910c"
    driver_version: str = "25.5.1"
    max_model_len: int = 131072
    workload: str = "prod_pd"  # prod_pd | mm_longin | general_6domain | ultra_long
    concurrency: int = 8

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class DeploymentPlan:
    """Actionable verified serving recipe produced by ``DeploymentAdvisor``."""

    profile: str
    inputs: ScenarioSpec
    tier: str
    topology: str
    spec_mode: str
    num_speculative_tokens: int
    expected_yield: str
    mandatory_flags: list[str] = field(default_factory=list)
    mandatory_env: dict[str, str] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)
    blocked_alternatives: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "profile": self.profile,
            "inputs": self.inputs.to_dict(),
            "recommendation": {
                "tier": self.tier,
                "topology": self.topology,
                "spec_mode": self.spec_mode,
                "num_speculative_tokens": self.num_speculative_tokens,
                "expected_yield": self.expected_yield,
                "mandatory_flags": list(self.mandatory_flags),
                "mandatory_env": dict(self.mandatory_env),
            },
            "warnings": list(self.warnings),
            "blocked_alternatives": list(self.blocked_alternatives),
        }


@dataclass(frozen=True)
class DoctorRequest:
    """Pre-flight environment and launch-configuration audit request."""

    spec_mode: str = "mtp"
    driver_version: str = "auto"
    cann_version: str = "auto"
    strict_env: bool = False
    max_num_seqs: int = 16
    max_model_len: int = 65536
    max_num_batched_tokens: int = 2048
    decode_cg_max: int | None = 16
    is_pd: bool = False
    enable_prefix_caching: bool = False
    mamba_block_size: int = 1152
    host_profile: str = "320vcpu_a3_910c"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class ParetoPoint:
    """Single operating-point prediction from the PD/Hybrid Pareto model."""

    topology: str
    mode: str
    dies_per_group: int
    context_tokens: int
    concurrency: int
    ttft_p95_ms: float
    tpot_ms: float
    itl_p99_ms: float
    kv_transfer_ms: float
    group_tok_s: float
    tok_s_per_die: float
    sla_pass: bool
    note: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
