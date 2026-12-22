# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Release Bundle, Stack Fingerprint, Docs SSOT & Hygiene Governance SDK (``infer_rsi.ops``)."""

from infer_rsi.ops.bundle_manifest import (
    PINNED_DIGEST,
    PINNED_IMAGE,
    REQUIRED_SUBDIRS,
    build_bundle_manifest,
)
from infer_rsi.ops.console_audit import audit_console_anti_rot
from infer_rsi.ops.docs_sync import (
    apply_rendered_catalog,
    check_docs_pipeline,
    load_catalog,
    render_error_catalog_md,
    scan_code_error_codes,
)
from infer_rsi.ops.fingerprint import (
    DEFAULT_INFER_RSI_FILES,
    DEFAULT_UPSTREAM_MODULES,
    DRIFT_IMPACT_RULES,
    MANUAL_PATH,
    capture_env_fingerprint,
    diff_fingerprints,
    format_agent_alert_card,
)
from infer_rsi.ops.hygiene import (
    audit_decode_runtime_log,
    audit_launcher_script,
    audit_reasoning_parser_config,
    check_image_immutability,
    scan_sanitization,
    verify_release_bundle,
)
from infer_rsi.ops.nextgen_probe import (
    NextGenProbeReport,
    SubstrateSignal,
    probe_nextgen_substrate,
)
from infer_rsi.ops.o34_calibrator import (
    O34_DOMAIN_PRESETS,
    auto_select_o34_vocab,
    calibrate_draft_vocab_map,
    compute_adaptive_o34_gate,
    load_token_counts_json,
)
from infer_rsi.ops.pr_routing import (
    balanced_green_mcmf,
    build_committer_routing_plan,
    exact_min_set_cover,
    match_codeowners,
    min_max_load_dinic,
    parse_codeowners,
    render_committer_routing_markdown,
)
from infer_rsi.ops.pr_routing_html import (
    load_private_directory,
    render_committer_routing_assets,
    render_committer_routing_html,
    strip_markdown_for_im,
)
from infer_rsi.ops.quality_guard import (
    audit_layer_inversion_and_code_hygiene,
    audit_repo_anti_rot,
    audit_patch_lifecycle,
    audit_unit_tests_anti_tautology,
    audit_upstream_architecture_half_life,
    audit_upstream_pr_preflight,
)
from infer_rsi.ops.static_kernel_artifact import (
    pack_static_kernel_artifact,
    unpack_static_kernel_artifact,
    verify_static_kernel_artifact,
)
from infer_rsi.ops.warmup_gate import (
    BUILTIN_WARMUP_PROFILES,
    build_warmup_config_template,
    list_warmup_profiles,
    resolve_warmup_config,
    run_warmup_gate,
    wait_for_health,
)

__all__ = [
    "BUILTIN_WARMUP_PROFILES",
    "DEFAULT_INFER_RSI_FILES",
    "DEFAULT_UPSTREAM_MODULES",
    "DRIFT_IMPACT_RULES",
    "MANUAL_PATH",
    "NextGenProbeReport",
    "O34_DOMAIN_PRESETS",
    "PINNED_DIGEST",
    "PINNED_IMAGE",
    "REQUIRED_SUBDIRS",
    "SubstrateSignal",
    "apply_rendered_catalog",
    "audit_console_anti_rot",
    "audit_decode_runtime_log",
    "audit_launcher_script",
    "audit_layer_inversion_and_code_hygiene",
    "audit_repo_anti_rot",
    "audit_patch_lifecycle",
    "audit_reasoning_parser_config",
    "audit_unit_tests_anti_tautology",
    "audit_upstream_architecture_half_life",
    "audit_upstream_pr_preflight",
    "auto_select_o34_vocab",
    "balanced_green_mcmf",
    "build_bundle_manifest",
    "build_committer_routing_plan",
    "build_warmup_config_template",
    "calibrate_draft_vocab_map",
    "capture_env_fingerprint",
    "check_docs_pipeline",
    "check_image_immutability",
    "compute_adaptive_o34_gate",
    "diff_fingerprints",
    "exact_min_set_cover",
    "format_agent_alert_card",
    "list_warmup_profiles",
    "load_catalog",
    "load_private_directory",
    "load_token_counts_json",
    "match_codeowners",
    "min_max_load_dinic",
    "pack_static_kernel_artifact",
    "parse_codeowners",
    "probe_nextgen_substrate",
    "render_committer_routing_assets",
    "render_committer_routing_html",
    "render_committer_routing_markdown",
    "strip_markdown_for_im",
    "render_error_catalog_md",
    "resolve_warmup_config",
    "run_warmup_gate",
    "scan_code_error_codes",
    "scan_sanitization",
    "unpack_static_kernel_artifact",
    "verify_release_bundle",
    "verify_static_kernel_artifact",
    "wait_for_health",
]
