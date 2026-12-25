# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Release Bundle, Stack Fingerprint, Warmup Gate & Hygiene SDK (``infer_rsi.ops``)."""

from infer_rsi.ops.bundle_manifest import (
    PINNED_DIGEST,
    PINNED_IMAGE,
    REQUIRED_SUBDIRS,
    build_bundle_manifest,
)
from infer_rsi.ops.device_boot_guard import (
    check_host_ram_for_parallel_boot,
    detect_accelerator_platform,
    resolve_visible_device_env,
    validate_boot_plan,
    verify_single_engine_per_device,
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
from infer_rsi.ops.run_archive import (
    archive_run_manifest,
    audit_and_clean_scratch,
    audit_ladder_manifests,
    audit_run_id_provenance,
    audit_unregistered_scripts,
    build_run_manifests_index,
    check_retired_flags,
    diff_run_manifests,
    load_script_registry,
    verify_registered_script,
    verify_run_spec,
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
    "PINNED_DIGEST",
    "PINNED_IMAGE",
    "REQUIRED_SUBDIRS",
    "SubstrateSignal",
    "audit_decode_runtime_log",
    "audit_launcher_script",
    "audit_reasoning_parser_config",
    "archive_run_manifest",
    "audit_and_clean_scratch",
    "audit_ladder_manifests",
    "audit_run_id_provenance",
    "audit_unregistered_scripts",
    "build_bundle_manifest",
    "build_run_manifests_index",
    "build_warmup_config_template",
    "capture_env_fingerprint",
    "check_host_ram_for_parallel_boot",
    "check_image_immutability",
    "check_retired_flags",
    "detect_accelerator_platform",
    "diff_fingerprints",
    "diff_run_manifests",
    "format_agent_alert_card",
    "list_warmup_profiles",
    "load_script_registry",
    "pack_static_kernel_artifact",
    "probe_nextgen_substrate",
    "resolve_visible_device_env",
    "resolve_warmup_config",
    "run_warmup_gate",
    "scan_sanitization",
    "unpack_static_kernel_artifact",
    "validate_boot_plan",
    "verify_registered_script",
    "verify_release_bundle",
    "verify_run_spec",
    "verify_single_engine_per_device",
    "verify_static_kernel_artifact",
    "wait_for_health",
]
