# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Speculative Decoding SDK (``infer_rsi.spec``)."""

from infer_rsi.spec.backend_doctor import audit_spec_config
from infer_rsi.spec.breakeven import (
    build_synthetic_spec_config,
    evaluate_breakeven,
    evaluate_point,
    expected_acceptance_length,
    format_breakeven_markdown,
    select_optimal_spec_recipe,
    solve_uniform_p_for_al,
)
from infer_rsi.spec.draft_studio import (
    analyze_draft_bill,
    build_draft_variant_config,
    compute_safe_partial_rotary_factor,
    estimate_draft_kv_budget,
)
from infer_rsi.spec.eval_suite import (
    compare_greedy_parity,
    compute_acceptance_from_counters,
    load_specbench_dataset,
    normalize_domain,
    summarize_specbench_records,
)
from infer_rsi.spec.guards import (
    format_customer_sota_table,
    guard_k_truncation,
    guard_spec_concurrency,
    select_optimal_spec_recipe_detailed,
)
from infer_rsi.spec.lab import SpecLab
from infer_rsi.spec.specbench_runner import (
    default_specbench_dataset,
    load_specbench_prompts,
    run_concurrency_level,
    scrape_spec_metrics,
)
from infer_rsi.spec.schema import (
    BreakevenPoint,
    BreakevenReport,
    DraftBillRow,
    DraftKVBudget,
    DraftVariantSpec,
    SpecConfig,
)
from infer_rsi.spec.vocab_calibrator import (
    DRAFT_VOCAB_PRESETS,
    auto_select_draft_vocab,
    calibrate_draft_vocab_map,
    compute_adaptive_vocab_gate,
    load_token_counts_json,
)

__all__ = [
    "BreakevenPoint",
    "BreakevenReport",
    "DRAFT_VOCAB_PRESETS",
    "DraftBillRow",
    "DraftKVBudget",
    "DraftVariantSpec",
    "SpecConfig",
    "SpecLab",
    "analyze_draft_bill",
    "audit_spec_config",
    "auto_select_draft_vocab",
    "build_draft_variant_config",
    "build_synthetic_spec_config",
    "calibrate_draft_vocab_map",
    "compare_greedy_parity",
    "compute_acceptance_from_counters",
    "compute_adaptive_vocab_gate",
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
    "load_token_counts_json",
    "normalize_domain",
    "select_optimal_spec_recipe",
    "select_optimal_spec_recipe_detailed",
    "solve_uniform_p_for_al",
    "summarize_specbench_records",
]
