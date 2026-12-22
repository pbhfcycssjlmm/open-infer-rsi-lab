# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unified Ascend Graph & Memory-Pool Lifecycle SDK (Track G-LC Phases 1–2)."""

from ascend_vllm.devtools.graph_lifecycle.adapters import (
    TWO_MIB,
    PersistentPoolAuditReport,
    PoolSpan,
    VllmAscendRuntimeAdapter,
    audit_persistent_pool_invariants,
    audit_worker_log_for_recapture_invariants,
)
from ascend_vllm.devtools.graph_lifecycle.dcmi_telemetry import (
    DcmiHbmInfo,
    collect_dcmi_live,
    load_dcmi_library,
)
from ascend_vllm.devtools.graph_lifecycle.elastic_controller import (
    ElasticRoleRebindReport,
    ElasticSleepCycleReport,
    run_elastic_role_rebind,
    run_elastic_sleep_cycle,
)
from ascend_vllm.devtools.graph_lifecycle.elastic_daemon import (
    DaemonTickRecord,
    ElasticDaemonSummary,
    run_elastic_daemon,
)
from ascend_vllm.devtools.graph_lifecycle.elastic_policy import (
    ElasticPlan,
    StandbyWorker,
    plan_elastic_transition,
    recommend_pd_topology,
    schedule_topology_aware_wake_waves,
)
from ascend_vllm.devtools.graph_lifecycle.live_demo_dashboard import (
    create_live_dashboard_server,
    render_live_dashboard_html,
)
from ascend_vllm.devtools.graph_lifecycle.live_demo_telemetry import (
    ClusterLiveSnapshot,
    DieTelemetry,
    collect_cluster_snapshot,
    parse_npu_smi_output,
    parse_prometheus_worker_metrics,
)
from ascend_vllm.devtools.graph_lifecycle.protocol import (
    CAPTURE_ORDER,
    BatchDescriptorSpec,
    CaptureBlueprint,
    GraphKind,
    GraphParticipant,
    LifecycleState,
    PersistentAddressPin,
    ReleaseReason,
    SpecializedPlan,
    WorkspaceLease,
)
from ascend_vllm.devtools.graph_lifecycle.registry import (
    AscendGraphLifecycleRegistry,
    GraphLifecycleError,
    TransitionReceipt,
)
from ascend_vllm.devtools.graph_lifecycle.sleep_policy import (
    SleepDecision,
    evaluate_nz_sleep_preflight,
    evaluate_nz_wakeup_gate,
)
from ascend_vllm.devtools.graph_lifecycle.tidal_elastic_bench import (
    TidalElasticBenchConfig,
    TidalElasticBenchReport,
    TidalPhaseSummary,
    build_demo_tidal_report,
    save_tidal_report,
)

__all__ = [
    "AscendGraphLifecycleRegistry",
    "BatchDescriptorSpec",
    "CAPTURE_ORDER",
    "CaptureBlueprint",
    "ClusterLiveSnapshot",
    "DaemonTickRecord",
    "DcmiHbmInfo",
    "DieTelemetry",
    "ElasticDaemonSummary",
    "ElasticPlan",
    "ElasticRoleRebindReport",
    "ElasticSleepCycleReport",
    "GraphKind",
    "GraphLifecycleError",
    "GraphParticipant",
    "LifecycleState",
    "PersistentAddressPin",
    "PersistentPoolAuditReport",
    "PoolSpan",
    "ReleaseReason",
    "SleepDecision",
    "SpecializedPlan",
    "StandbyWorker",
    "TidalElasticBenchConfig",
    "TidalElasticBenchReport",
    "TidalPhaseSummary",
    "TWO_MIB",
    "TransitionReceipt",
    "VllmAscendRuntimeAdapter",
    "WorkspaceLease",
    "audit_persistent_pool_invariants",
    "audit_worker_log_for_recapture_invariants",
    "build_demo_tidal_report",
    "collect_cluster_snapshot",
    "collect_dcmi_live",
    "load_dcmi_library",
    "create_live_dashboard_server",
    "parse_npu_smi_output",
    "parse_prometheus_worker_metrics",
    "render_live_dashboard_html",
    "save_tidal_report",
    "evaluate_nz_sleep_preflight",
    "evaluate_nz_wakeup_gate",
    "plan_elastic_transition",
    "recommend_pd_topology",
    "run_elastic_daemon",
    "run_elastic_role_rebind",
    "run_elastic_sleep_cycle",
    "schedule_topology_aware_wake_waves",
]
