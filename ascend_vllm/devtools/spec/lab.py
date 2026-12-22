# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Ergonomic high-level ``SpecLab`` facade for Python SDK consumers."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

from ascend_vllm.devtools.core.profiles import ModelProfile, get_profile
from ascend_vllm.devtools.core.types import ReportEnvelope
from ascend_vllm.devtools.spec.backend_doctor import audit_spec_config
from ascend_vllm.devtools.spec.breakeven import evaluate_breakeven, select_optimal_spec_recipe
from ascend_vllm.devtools.spec.draft_studio import (
    analyze_draft_bill,
    build_draft_variant_config,
    estimate_draft_kv_budget,
)
from ascend_vllm.devtools.spec.eval_suite import (
    compare_greedy_parity,
    compute_acceptance_from_counters,
    load_specbench_dataset,
    summarize_specbench_records,
)
from ascend_vllm.devtools.spec.schema import (
    BreakevenReport,
    DraftBillRow,
    DraftKVBudget,
    DraftVariantSpec,
    SpecConfig,
)


class SpecLab:
    """Unified SDK facade for speculative-decoding co-design, auditing, and evaluation."""

    def __init__(self, profile: str | ModelProfile = "qwen4-35b-a3b") -> None:
        self.profile = get_profile(profile) if isinstance(profile, str) else profile

    def breakeven(
        self,
        cand_step_ms_by_c: dict[int, float],
        *,
        cand_k: int,
        sota_step_ms_by_c: dict[int, float] | None = None,
        sota_al: float | None = None,
        pos_rates: list[float] | None = None,
        min_speedup_pct: float = 0.0,
    ) -> BreakevenReport:
        base_ms = sota_step_ms_by_c or self.profile.default_sota_step_ms_by_c
        base_al = self.profile.default_sota_al if sota_al is None else sota_al
        return evaluate_breakeven(
            base_ms,
            cand_step_ms_by_c,
            cand_k=cand_k,
            sota_al=base_al,
            pos_rates=pos_rates,
            min_speedup_pct=min_speedup_pct,
            profile_name=self.profile.name,
            method=self.profile.default_sota_method,
        )

    def doctor(self, cfg: SpecConfig, *, env: Mapping[str, str] | None = None) -> ReportEnvelope:
        return audit_spec_config(cfg, profile=self.profile, env=env)

    def synthesize_draft_config(self, base_config: dict[str, Any], variant: DraftVariantSpec) -> dict[str, Any]:
        return build_draft_variant_config(base_config, variant, mrope_section=self.profile.mrope_section)

    def kv_budget(
        self,
        *,
        label: str,
        num_draft_layers: int,
        full_attention_layers: int,
        kv_dtype: str = "bfloat16",
        real_page_kv: bool = True,
        available_kv_gib: float = 23.5,
        max_model_len: int = 65536,
    ) -> DraftKVBudget:
        return estimate_draft_kv_budget(
            self.profile,
            label=label,
            num_draft_layers=num_draft_layers,
            full_attention_layers=full_attention_layers,
            kv_dtype=kv_dtype,
            real_page_kv=real_page_kv,
            available_kv_gib=available_kv_gib,
            max_model_len=max_model_len,
        )

    def analyze_bill(
        self,
        rows: list[DraftBillRow],
        *,
        baseline_name: str = "mtp1_base",
        target_al: float = 2.65,
    ) -> dict[str, Any]:
        return analyze_draft_bill(
            rows,
            baseline_name=baseline_name,
            sota_al=self.profile.default_sota_al,
            target_al=target_al,
        )

    @staticmethod
    def select_recipe(concurrency: int, candidates: list[dict[str, Any]]) -> dict[str, Any]:
        return select_optimal_spec_recipe(concurrency, candidates)

    @staticmethod
    def load_specbench(path: str | Path, *, per_domain: int = 0) -> list[dict[str, Any]]:
        return load_specbench_dataset(path, per_domain=per_domain)

    @staticmethod
    def acceptance_delta(before: dict[str, float], after: dict[str, float], *, k: int | None = None) -> dict[str, float]:
        return compute_acceptance_from_counters(before, after, k=k)

    @staticmethod
    def check_parity(ref_texts: list[str], cand_texts: list[str], **kwargs: Any) -> ReportEnvelope:
        return compare_greedy_parity(ref_texts, cand_texts, **kwargs)

    @staticmethod
    def summarize_bench(records: list[dict[str, Any]], **kwargs: Any) -> ReportEnvelope:
        return summarize_specbench_records(records, **kwargs)
