# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Release Bundle, Stack Fingerprint, Warmup Gate & Hygiene SDK (``infer_rsi.ops``)."""
from __future__ import annotations

import importlib
from typing import Any

_MODULE_EXPORTS: dict[str, tuple[str, ...]] = {
    "infer_rsi.ops.bundle_manifest": (
        "PINNED_DIGEST",
        "PINNED_IMAGE",
        "REQUIRED_SUBDIRS",
        "build_bundle_manifest",
    ),
    "infer_rsi.ops.device_boot_guard": (
        "check_host_ram_for_parallel_boot",
        "detect_accelerator_platform",
        "resolve_visible_device_env",
        "validate_boot_plan",
        "verify_single_engine_per_device",
    ),
    "infer_rsi.ops.fast_ablation_runner": (
        "append_ledger",
        "audit_single_variable_diff",
        "build_persistent_cache_env",
        "evaluate_interleaved_ab",
        "summarize_ledger",
    ),
    "infer_rsi.ops.fingerprint": (
        "DEFAULT_INFER_RSI_FILES",
        "DEFAULT_UPSTREAM_MODULES",
        "DRIFT_IMPACT_RULES",
        "MANUAL_PATH",
        "capture_env_fingerprint",
        "diff_fingerprints",
        "format_agent_alert_card",
    ),
    "infer_rsi.ops.hygiene": (
        "audit_decode_runtime_log",
        "audit_launcher_script",
        "audit_reasoning_parser_config",
        "check_image_immutability",
        "scan_sanitization",
        "verify_release_bundle",
    ),
    "infer_rsi.ops.image_lifecycle": (
        "ImageRecord",
        "build_prune_commands",
        "diff_new_images",
        "discover_quay_tags",
        "load_catalog",
        "plan_pruning",
        "save_catalog",
        "upsert_image_record",
    ),
    "infer_rsi.ops.launch_lint": (
        "LintFinding",
        "lint_all",
        "lint_launch_text",
        "lint_proxy_text",
    ),
    "infer_rsi.ops.nextgen_probe": (
        "NextGenProbeReport",
        "SubstrateSignal",
        "probe_nextgen_substrate",
    ),
    "infer_rsi.ops.online_npu_profile_diagnose": (
        "diagnose_profile_artifact",
        "trigger_online_profile",
    ),
    "infer_rsi.ops.overlay_source_tree": (
        "CACHE_ENV_SUBDIRS",
        "apply_source_patch",
        "backup_target_files",
        "build_persistent_cache_docker_args",
        "discover_prebuilt_assets",
        "rollback_overlay",
        "sync_prebuilt_assets",
        "verify_python_syntax",
    ),
    "infer_rsi.ops.parallel_min_unit_ablate": (
        "UnitSizingResult",
        "build_parallel_ablation_plan",
        "compute_min_unit_sizing",
        "estimate_params_b_from_config",
        "rank_ablation_probes",
    ),
    "infer_rsi.ops.pr_backport_guard": (
        "audit_backport_manifest",
        "check_target_markers",
        "fetch_upstream_pr_head_shas",
        "is_hot_path_files",
        "load_backport_manifest",
        "update_manifest_upstream_shas",
        "verify_backport_target",
    ),
    "infer_rsi.ops.rsi_diagnose_and_prescribe": (
        "diagnose_and_prescribe",
        "format_human_summary",
        "search_wiki_entries",
    ),
    "infer_rsi.ops.run_archive": (
        "archive_run_manifest",
        "audit_and_clean_scratch",
        "audit_ladder_manifests",
        "audit_run_id_provenance",
        "audit_unregistered_scripts",
        "build_run_manifests_index",
        "check_retired_flags",
        "diff_run_manifests",
        "load_script_registry",
        "verify_registered_script",
        "verify_run_spec",
    ),
    "infer_rsi.ops.prefill_capacity_model": (
        "DIE_KV_GIB_DEFAULT",
        "K_CONC",
        "MNBT",
        "PY_PROXY_REQ_S_CEIL",
        "R_MAX_TOK_S",
        "predict",
        "predict_throughput",
        "predict_ttft",
        "rate_per_die",
        "steady_state_gate",
        "validate",
    ),
    "infer_rsi.ops.source_hotspot_locator": (
        "expand_op_variants",
        "locate_hotspots",
    ),
    "infer_rsi.ops.starter_rr_proxy": (
        "DEFAULT_REQUEST_QUEUE_SIZE",
        "RRProxyHandler",
        "RRProxyServer",
        "parse_backends",
        "probe_backend",
    ),
    "infer_rsi.ops.static_kernel_artifact": (
        "pack_static_kernel_artifact",
        "unpack_static_kernel_artifact",
        "verify_static_kernel_artifact",
    ),
    "infer_rsi.ops.tool_adoption_audit": (
        "ALLOWED_TOOLS",
        "AuditFinding",
        "DEFAULT_AUDIT_LOG",
        "DEFAULT_FRICTION_LOG",
        "build_adoption_report",
        "evaluate_phase_gate",
        "log_event",
        "log_friction",
        "render_report_markdown",
        "render_self_audit_markdown",
        "run_self_audit",
    ),
    "infer_rsi.ops.tool_kb_profiler": (
        "ENV_ACTOR_MODEL",
        "ENV_ACTOR_ROLE",
        "ENV_PROFILE_LOG",
        "ENV_TRACK",
        "LEDGER_SCHEMA_VERSION",
        "SCHEMA_VERSION",
        "ToolProfileSpan",
        "analyze_profile_logs",
        "load_consumed_ledger",
        "load_profile_records",
        "mark_action_consumed",
        "profile_cli_main",
        "record_kb_access",
        "record_tool_trace",
        "render_profile_markdown",
    ),
    "infer_rsi.ops.warmup_gate": (
        "BUILTIN_WARMUP_PROFILES",
        "build_warmup_config_template",
        "list_warmup_profiles",
        "resolve_warmup_config",
        "run_warmup_gate",
        "wait_for_health",
    ),
}

_SYMBOL_TO_MODULE: dict[str, str] = {
    sym: mod_name
    for mod_name, syms in _MODULE_EXPORTS.items()
    for sym in syms
}

__all__ = sorted(_SYMBOL_TO_MODULE)


def __getattr__(name: str) -> Any:
    mod_name = _SYMBOL_TO_MODULE.get(name)
    if mod_name is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    val = getattr(importlib.import_module(mod_name), name)
    globals()[name] = val
    return val


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
