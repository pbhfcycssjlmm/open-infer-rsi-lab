# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Precision Gate & Long-Soak Verifier SDK (``infer_rsi.verify``)."""

from infer_rsi.verify._soak_stats import (
    DEFAULT_LIMITS,
    IdleSnapshot,
    MetricLimit,
    SlopeForecast,
    SoakVerdict,
    build_scaled_limits,
    check_plateau,
    check_zero_return,
    evaluate_stopping_rule,
    forecast_metric_tte,
    min_requests_poisson,
    theil_sen_slope_ci95,
)
from infer_rsi.verify.confidence_sequence import (
    FiniteBettingCS,
    evaluate_sequential_agreement,
)
from infer_rsi.verify.anti_cheat_gate import audit_anti_cheat
from infer_rsi.verify.mme_gate import evaluate_mme_gate
from infer_rsi.verify.numerical_ruler import evaluate_numerical_ruler
from infer_rsi.verify.soak_engine import (
    detect_mindstudio_tools,
    parse_npu_smi_output,
    parse_prometheus_metrics,
    run_preflight_check,
)
from infer_rsi.verify.soak_guard import SoakSample, analyze_rss_soak

__all__ = [
    "DEFAULT_LIMITS",
    "FiniteBettingCS",
    "IdleSnapshot",
    "MetricLimit",
    "SlopeForecast",
    "SoakSample",
    "SoakVerdict",
    "analyze_rss_soak",
    "audit_anti_cheat",
    "build_scaled_limits",
    "check_plateau",
    "check_zero_return",
    "detect_mindstudio_tools",
    "evaluate_mme_gate",
    "evaluate_numerical_ruler",
    "evaluate_sequential_agreement",
    "evaluate_stopping_rule",
    "forecast_metric_tte",
    "min_requests_poisson",
    "parse_npu_smi_output",
    "parse_prometheus_metrics",
    "run_preflight_check",
    "theil_sen_slope_ci95",
]
