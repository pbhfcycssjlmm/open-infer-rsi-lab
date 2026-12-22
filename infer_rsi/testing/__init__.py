# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""Red-Green Postmortem Replay Test Suite SDK (``infer_rsi.testing``)."""

from infer_rsi.testing.cases import BUILTIN_POSTMORTEM_CASES
from infer_rsi.testing.runner import (
    evaluate_postmortem_case,
    format_red_green_markdown,
    list_postmortem_cases,
    register_postmortem_case,
    run_red_green_selftest,
)
from infer_rsi.testing.schema import (
    CaseExecutionResult,
    CaseOutcome,
    PostmortemCase,
    RedGreenReport,
)

__all__ = [
    "BUILTIN_POSTMORTEM_CASES",
    "CaseExecutionResult",
    "CaseOutcome",
    "PostmortemCase",
    "RedGreenReport",
    "evaluate_postmortem_case",
    "format_red_green_markdown",
    "list_postmortem_cases",
    "register_postmortem_case",
    "run_red_green_selftest",
]
