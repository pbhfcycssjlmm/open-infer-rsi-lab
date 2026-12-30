# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Hardware telemetry and probe abstractions (``infer_rsi.hardware``)."""

from infer_rsi.hardware.npu_telemetry import (
    DCMI_UTIL_TYPE_AICORE,
    DEFAULT_DCMI_PATHS,
    DEFAULT_DSMI_PATHS,
    DEFAULT_IDLE_HBM_THRESHOLD_MIB,
    DSMI_MAIN_CMD_MEMORY,
    DSMI_SUB_CMD_HBM_MEMORY,
    DSMI_UTIL_TYPE_AICORE,
    DcmiHbmInfo,
    classify_die_state,
    collect_dcmi_live,
    collect_dsmi_live,
    collect_npu_smi_live,
    format_npu_probe_text,
    load_dcmi_library,
    load_dsmi_library,
    parse_npu_smi_output,
    probe_dsmi_local_npus,
    probe_npus,
    read_host_metrics,
    sort_cluster_nodes,
)

__all__ = [
    "DCMI_UTIL_TYPE_AICORE",
    "DEFAULT_DCMI_PATHS",
    "DEFAULT_DSMI_PATHS",
    "DEFAULT_IDLE_HBM_THRESHOLD_MIB",
    "DSMI_MAIN_CMD_MEMORY",
    "DSMI_SUB_CMD_HBM_MEMORY",
    "DSMI_UTIL_TYPE_AICORE",
    "DcmiHbmInfo",
    "classify_die_state",
    "collect_dcmi_live",
    "collect_dsmi_live",
    "collect_npu_smi_live",
    "format_npu_probe_text",
    "load_dcmi_library",
    "load_dsmi_library",
    "parse_npu_smi_output",
    "probe_dsmi_local_npus",
    "probe_npus",
    "read_host_metrics",
    "sort_cluster_nodes",
]
