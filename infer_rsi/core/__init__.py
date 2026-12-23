# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Core typed contracts and model-profile registry for ``infer_rsi``."""

from infer_rsi.core.paths import resolve_repo_root
from infer_rsi.core.profiles import (
    HostProfileSpec,
    ModelProfile,
    get_profile,
    list_profiles,
    load_profile_file,
    load_profile_from_dict,
    register_profile,
    register_profiles_from_env,
)
from infer_rsi.core.types import (
    SCHEMA_VERSION,
    CheckFinding,
    ExitCode,
    ReportEnvelope,
    Severity,
)

__all__ = [
    "SCHEMA_VERSION",
    "CheckFinding",
    "ExitCode",
    "HostProfileSpec",
    "ModelProfile",
    "ReportEnvelope",
    "Severity",
    "get_profile",
    "list_profiles",
    "load_profile_file",
    "load_profile_from_dict",
    "register_profile",
    "register_profiles_from_env",
    "resolve_repo_root",
]
