# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Speculative Decoding SDK (``ascend_vllm.devtools.spec``)."""

from ascend_vllm.devtools.spec.backend_doctor import audit_spec_config
from ascend_vllm.devtools.spec.breakeven import (
    build_synthetic_spec_config,
    evaluate_breakeven,
    evaluate_point,
    expected_acceptance_length,
    format_breakeven_markdown,
    select_optimal_spec_recipe,
    solve_uniform_p_for_al,
)
from ascend_vllm.devtools.spec.draft_studio import (
    analyze_draft_bill,
    build_draft_variant_config,
    compute_safe_partial_rotary_factor,
    estimate_draft_kv_budget,
)
from ascend_vllm.devtools.spec.eval_suite import (
    compare_greedy_parity,
    compute_acceptance_from_counters,
    load_specbench_dataset,
    normalize_domain,
    summarize_specbench_records,
)
from ascend_vllm.devtools.spec.guards import (
    format_customer_sota_table,
    guard_k_truncation,
    guard_spec_concurrency,
    select_optimal_spec_recipe_detailed,
)
from ascend_vllm.devtools.spec.lab import SpecLab
from ascend_vllm.devtools.spec.specbench_runner import (
    default_specbench_dataset,
    load_specbench_prompts,
    run_concurrency_level,
    scrape_spec_metrics,
)
from ascend_vllm.devtools.spec.schema import (
    BreakevenPoint,
    BreakevenReport,
    DraftBillRow,
    DraftKVBudget,
    DraftVariantSpec,
    SpecConfig,
)

__all__ = [
    "BreakevenPoint",
    "BreakevenReport",
    "DraftBillRow",
    "DraftKVBudget",
    "DraftVariantSpec",
    "SpecConfig",
    "SpecLab",
    "analyze_draft_bill",
    "audit_spec_config",
    "build_draft_variant_config",
    "build_synthetic_spec_config",
    "compare_greedy_parity",
    "compute_acceptance_from_counters",
    "compute_safe_partial_rotary_factor",
    "estimate_draft_kv_budget",
    "evaluate_breakeven",
    "evaluate_point",
    "expected_acceptance_length",
    "format_breakeven_markdown",
    "format_customer_sota_table",
    "guard_k_truncation",
    "guard_spec_concurrency",
    "load_specbench_dataset",
    "normalize_domain",
    "select_optimal_spec_recipe",
    "select_optimal_spec_recipe_detailed",
    "solve_uniform_p_for_al",
    "summarize_specbench_records",
]
