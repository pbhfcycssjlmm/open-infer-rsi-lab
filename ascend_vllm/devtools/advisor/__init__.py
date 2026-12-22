# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Scenario Advisor, Pre-flight Doctor, and PD Pareto SDK (``ascend_vllm.devtools.advisor``)."""

from ascend_vllm.devtools.advisor.auto_calibrator import (
    CalibrationStep,
    ObservedTrafficSample,
    PriorWorkloadSpec,
    compute_prior_plan,
    run_closed_loop_calibration,
)
from ascend_vllm.devtools.advisor.engine import (
    REQUIRED_ENV_HYGIENE,
    DeploymentAdvisor,
    advise_deployment,
    check_mamba_chunk_alignment,
    run_preflight_doctor,
)
from ascend_vllm.devtools.advisor.goal_profiles import (
    GOAL_PROFILES,
    UnifiedGoalProfile,
    list_unified_goal_profiles,
    resolve_unified_goal_profile,
)
from ascend_vllm.devtools.advisor.hardware_sizing import (
    DualWallParetoPoint,
    diagnose_hardware_requirements,
    evaluate_dual_wall_kv_pareto,
)
from ascend_vllm.devtools.advisor.pareto import (
    TOPOLOGIES,
    StateAsymmetricTopologyAdvice,
    TopologySpec,
    estimate_kv_transfer_ms,
    predict_pd_point,
    recommend_pd_topology,
    recommend_state_asymmetric_topology,
)
from ascend_vllm.devtools.advisor.pareto_model import (
    build_tco_sla_summary,
    compute_calibration_error,
    compute_pareto_frontier,
    format_markdown_report,
    predict_point,
)
from ascend_vllm.devtools.advisor.prefix_audit import (
    TurnPrefixAudit,
    audit_agent_harness_history,
    check_pd_tool_parser_parity,
    check_superkernel_multistream_guard,
)
from ascend_vllm.devtools.advisor.roofline_oracle import (
    audit_decode_roofline,
    classify_live_roofline_regime,
    evaluate_speculation_oracle,
)
from ascend_vllm.devtools.advisor.schema import (
    DeploymentPlan,
    DoctorRequest,
    ParetoPoint,
    ScenarioSpec,
)

__all__ = [
    "REQUIRED_ENV_HYGIENE",
    "TOPOLOGIES",
    "CalibrationStep",
    "DeploymentAdvisor",
    "DeploymentPlan",
    "DoctorRequest",
    "DualWallParetoPoint",
    "GOAL_PROFILES",
    "ObservedTrafficSample",
    "ParetoPoint",
    "PriorWorkloadSpec",
    "ScenarioSpec",
    "StateAsymmetricTopologyAdvice",
    "TopologySpec",
    "UnifiedGoalProfile",
    "list_unified_goal_profiles",
    "resolve_unified_goal_profile",
    "compute_prior_plan",
    "run_closed_loop_calibration",
    "TurnPrefixAudit",
    "advise_deployment",
    "audit_agent_harness_history",
    "audit_decode_roofline",
    "classify_live_roofline_regime",
    "check_mamba_chunk_alignment",
    "check_pd_tool_parser_parity",
    "check_superkernel_multistream_guard",
    "diagnose_hardware_requirements",
    "estimate_kv_transfer_ms",
    "evaluate_dual_wall_kv_pareto",
    "evaluate_speculation_oracle",
    "predict_pd_point",
    "recommend_pd_topology",
    "recommend_state_asymmetric_topology",
    "run_preflight_doctor",
]
