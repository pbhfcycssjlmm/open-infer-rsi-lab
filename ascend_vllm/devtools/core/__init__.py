# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Core typed contracts and model-profile registry for ``ascend_vllm.devtools``."""

from ascend_vllm.devtools.core.profiles import (
    HostProfileSpec,
    ModelProfile,
    get_profile,
    list_profiles,
    load_profile_file,
    load_profile_from_dict,
    register_profile,
    register_profiles_from_env,
)
from ascend_vllm.devtools.core.types import (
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
]
