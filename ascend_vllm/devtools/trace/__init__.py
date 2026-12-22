# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Trace Hotspot Auditor & Dashboard Summary SDK (``ascend_vllm.devtools.trace``)."""

from ascend_vllm.devtools.trace._npu_audit_rules import (
    DEFAULT_RULES,
    AuditThresholds,
    RulePlugin,
)
from ascend_vllm.devtools.trace.dashboard import build_dashboard_summary
from ascend_vllm.devtools.trace.inferencex_export import (
    build_dashboard_payload,
    default_192vcpu_series,
    write_dashboard_assets,
)
from ascend_vllm.devtools.trace.npu_audit import (
    audit_kernel_csv,
    audit_profiler_dir,
    detect_upstream_tools,
)
from ascend_vllm.devtools.trace.profiler import audit_npu_trace_file, summarize_trace_events
from ascend_vllm.devtools.trace.summarizer import format_markdown, summarize_trace_dir

__all__ = [
    "AuditThresholds",
    "DEFAULT_RULES",
    "RulePlugin",
    "audit_kernel_csv",
    "audit_npu_trace_file",
    "audit_profiler_dir",
    "build_dashboard_payload",
    "build_dashboard_summary",
    "default_192vcpu_series",
    "detect_upstream_tools",
    "format_markdown",
    "summarize_trace_dir",
    "summarize_trace_events",
    "write_dashboard_assets",
]
