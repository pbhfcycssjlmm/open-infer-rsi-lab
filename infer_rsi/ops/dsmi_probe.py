#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Ultra-fast read-only Ascend NPU telemetry probe via native libdrvdsmi_host.so.

Replaces slow ``npu-smi info`` CLI forks (~1,180 ms/node) with direct driver
ioctl queries through ``libdrvdsmi_host.so`` (~0.43 ms warm / ~8 ms cold for
all 8 Ascend 950DT dies), reporting per-die HBM, AICore utilization, health,
and host RAM/loadavg as compact single-line JSON.

Strict coexistence hygiene:
  - Read-only driver telemetry + host ``/proc/{meminfo,loadavg}`` only.
  - NEVER inspects, stops, or touches any external user's containers or /proc/<pid>.
"""
from __future__ import annotations

import argparse
import ctypes
import json
import os
import time
from pathlib import Path
from typing import Any

# Ascend 950DT / 910C DSMI constants from dsmi_common_interface.h
DSMI_MAIN_CMD_MEMORY = 9
DSMI_SUB_CMD_HBM_MEMORY = 35
DSMI_UTIL_TYPE_AICORE = 2
DEFAULT_IDLE_HBM_THRESHOLD_MIB = 6144  # 950DT system baseline ~4,522 MiB; any real workload > 6 GiB


class _DsmiMemoryInfo(ctypes.Structure):
    _fields_ = [
        ("total_size", ctypes.c_uint),   # KB
        ("used_size", ctypes.c_uint),    # KB
        ("reserve", ctypes.c_char * 64),
    ]


class _DsmiHbmInfoLegacy(ctypes.Structure):
    _fields_ = [
        ("memory_size", ctypes.c_ulonglong),   # KB (910B/910C)
        ("freq", ctypes.c_uint),
        ("memory_usage", ctypes.c_ulonglong),  # KB
        ("temp", ctypes.c_int),
        ("bandwith_util_rate", ctypes.c_uint),
    ]


class _DsmiPowerInfo(ctypes.Structure):
    _fields_ = [("power", ctypes.c_ushort)]  # 0.1 W


def _read_host_metrics() -> dict[str, Any]:
    mem_total_gib = 0.0
    mem_avail_gib = 0.0
    load1 = 0.0
    try:
        meminfo = {}
        for line in Path("/proc/meminfo").read_text(encoding="utf-8").splitlines():
            parts = line.split()
            if len(parts) >= 2 and parts[0].endswith(":"):
                meminfo[parts[0][:-1]] = int(parts[1])
        mem_total_gib = round(meminfo.get("MemTotal", 0) / (1024 * 1024), 1)
        mem_avail_gib = round(meminfo.get("MemAvailable", 0) / (1024 * 1024), 1)
    except OSError:
        pass
    try:
        load1 = round(float(Path("/proc/loadavg").read_text(encoding="utf-8").split()[0]), 2)
    except (OSError, ValueError, IndexError):
        pass
    return {"ram_total_gib": mem_total_gib, "ram_avail_gib": mem_avail_gib, "load1": load1}


def classify_die_state(
    hbm_used_mib: int,
    aicore_pct: int,
    health: int,
    *,
    idle_hbm_threshold_mib: int = DEFAULT_IDLE_HBM_THRESHOLD_MIB,
) -> str:
    """Classify a single NPU die into ``idle``, ``resident``, ``active``, or ``unhealthy``."""
    if health != 0:
        return "unhealthy"
    if aicore_pct >= 5:
        return "active"
    if hbm_used_mib >= idle_hbm_threshold_mib:
        return "resident"
    return "idle"


def probe_local_npus(
    *,
    include_power: bool = False,
    idle_hbm_threshold_mib: int = DEFAULT_IDLE_HBM_THRESHOLD_MIB,
    lib_path: str = "/usr/local/Ascend/driver/lib64/driver/libdrvdsmi_host.so",
) -> dict[str, Any]:
    """Query all local Ascend NPU dies directly via libdrvdsmi_host.so."""
    t0 = time.perf_counter()
    lib = ctypes.CDLL(lib_path)

    cnt = ctypes.c_int(0)
    rc_cnt = lib.dsmi_get_device_count(ctypes.byref(cnt))
    if rc_cnt != 0 or cnt.value <= 0:
        raise RuntimeError(f"dsmi_get_device_count failed: rc={rc_cnt}, count={cnt.value}")

    devs = (ctypes.c_int * 64)()
    rc_list = lib.dsmi_list_device(devs, cnt.value)
    if rc_list != 0:
        raise RuntimeError(f"dsmi_list_device failed: rc={rc_list}")

    dies: list[dict[str, Any]] = []
    total_power_w = 0.0
    for i in range(cnt.value):
        did = int(devs[i])
        # Primary: 950DT unified DSMI_MAIN_CMD_MEMORY(9) / DSMI_SUB_CMD_HBM_MEMORY(35)
        mem = _DsmiMemoryInfo()
        sz = ctypes.c_uint(ctypes.sizeof(mem))
        rc_hbm = lib.dsmi_get_device_info(
            did, DSMI_MAIN_CMD_MEMORY, DSMI_SUB_CMD_HBM_MEMORY, ctypes.byref(mem), ctypes.byref(sz)
        )
        if rc_hbm == 0 and mem.total_size > 0:
            used_mib = int(mem.used_size // 1024)
            total_mib = int(mem.total_size // 1024)
        else:
            # Fallback for Atlas A2/A3 (910B/910C)
            legacy = _DsmiHbmInfoLegacy()
            rc_leg = lib.dsmi_get_hbm_info(did, ctypes.byref(legacy))
            used_mib = int(legacy.memory_usage // 1024) if rc_leg == 0 else -1
            total_mib = int(legacy.memory_size // 1024) if rc_leg == 0 else -1

        util = ctypes.c_uint(0)
        rc_u = lib.dsmi_get_device_utilization_rate(did, DSMI_UTIL_TYPE_AICORE, ctypes.byref(util))
        aic = int(util.value) if rc_u == 0 else -1

        health = ctypes.c_uint(0)
        rc_h = lib.dsmi_get_device_health(did, ctypes.byref(health))
        hl = int(health.value) if rc_h == 0 else -1

        state = classify_die_state(used_mib, max(aic, 0), hl, idle_hbm_threshold_mib=idle_hbm_threshold_mib)
        row: dict[str, Any] = {
            "id": did,
            "state": state,
            "hbm_used_mib": used_mib,
            "hbm_total_mib": total_mib,
            "aicore_pct": aic,
            "health": hl,
        }
        if include_power:
            pwr = _DsmiPowerInfo()
            if lib.dsmi_get_device_power_info(did, ctypes.byref(pwr)) == 0:
                pw = round(pwr.power / 10.0, 1)
                row["power_w"] = pw
                total_power_w += pw
        dies.append(row)

    free_dies = [d["id"] for d in dies if d["state"] == "idle"]
    result: dict[str, Any] = {
        "ok": True,
        "num_dies": len(dies),
        "free_count": len(free_dies),
        "free_dies": free_dies,
        "probe_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        "host": _read_host_metrics(),
        "dies": dies,
    }
    if include_power:
        result["total_power_w"] = round(total_power_w, 1)
    return result


def sort_cluster_nodes(nodes: list[dict[str, Any]], *, mode: str = "priority_then_idle") -> list[dict[str, Any]]:
    """Sort probed cluster nodes deterministically by availability and group priority.

    Modes:
      - ``priority_then_idle`` (default): online & claimable nodes first, ordered
        by ``(priority_tier ASC, fully_idle DESC, free_count DESC, node_id ASC)``,
        followed by zero-free online nodes, then offline/unreachable nodes.
      - ``idle_then_priority``: highest free die count first, breaking ties by priority tier.
    """
    def _key(n: dict[str, Any]) -> tuple[Any, ...]:
        online = bool(n.get("online", False))
        free_cnt = int(n.get("free_count", 0)) if online else -1
        num_dies = int(n.get("num_dies", 8)) or 8
        fully_idle = 1 if (online and free_cnt >= num_dies) else 0
        claimable = 1 if (online and free_cnt > 0) else 0
        prio = int(n.get("priority", 99))
        nid = int(n.get("id", 999))
        if mode == "idle_then_priority":
            return (0 if online else 1, -free_cnt, prio, nid)
        return (0 if claimable else (1 if online else 2), prio, -fully_idle, -free_cnt, nid)

    return sorted(nodes, key=_key)


def main() -> None:
    ap = argparse.ArgumentParser(description="Ultra-fast read-only Ascend libdrvdsmi_host.so probe")
    ap.add_argument("--power", action="store_true", help="Include per-die power sensor read (~90ms)")
    ap.add_argument("--idle-hbm-mib", type=int, default=DEFAULT_IDLE_HBM_THRESHOLD_MIB)
    args = ap.parse_args()
    # Ensure Ascend driver shared libraries resolve cleanly even in minimal SSH environments
    os.environ.setdefault(
        "LD_LIBRARY_PATH",
        "/usr/local/Ascend/driver/lib64/driver:/usr/local/Ascend/driver/lib64/common",
    )
    print(json.dumps(probe_local_npus(include_power=args.power, idle_hbm_threshold_mib=args.idle_hbm_mib), separators=(",", ":")))


if __name__ == "__main__":
    main()
