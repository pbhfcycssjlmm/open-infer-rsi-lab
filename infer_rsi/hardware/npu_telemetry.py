# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unified Ascend NPU Hardware Telemetry Collector (DSMI + DCMI + npu-smi).

Consolidates read-only Ascend NPU hardware telemetry across generations into one
zero-dependency module:
  1. DSMI (``libdrvdsmi_host.so``): ultra-fast (~0.43 ms warm) driver ioctl probe
     supporting Ascend 950DT (Atlas A5) unified memory queries and 910B/910C legacy HBM.
  2. DCMI (``libdcmi.so``): native C-API per-die HBM, power (0.1 W), temperature,
     and AICore utilization verified on Atlas A2/A3 (910B/910C) dual-die cards.
  3. ``npu-smi info`` fallback parser: handles single-row and A3 dual-die ASCII layouts.

Strict coexistence hygiene: read-only driver telemetry and host ``/proc/{meminfo,loadavg}``
only; never inspects, signals, or modifies any running processes or containers.
"""
from __future__ import annotations

import ctypes
import os
from pathlib import Path
import re
import subprocess
import time
from typing import Any

# DSMI constants (dsmi_common_interface.h)
DSMI_MAIN_CMD_MEMORY = 9
DSMI_SUB_CMD_HBM_MEMORY = 35
DSMI_UTIL_TYPE_AICORE = 2
DEFAULT_IDLE_HBM_THRESHOLD_MIB = 6144
DEFAULT_DSMI_PATHS: tuple[str, ...] = (
    "/usr/local/Ascend/driver/lib64/driver/libdrvdsmi_host.so",
    "libdrvdsmi_host.so",
)

# DCMI constants (dcmi_interface_api.h)
DEFAULT_DCMI_PATHS: tuple[str, ...] = (
    "/usr/local/Ascend/driver/lib64/driver/libdcmi.so",
    "/usr/local/dcmi/libdcmi.so",
    "libdcmi.so",
)
DCMI_UTIL_TYPE_AICORE = 2
_MAX_CARDS = 64

_NPU_CARD_STAT_RE = re.compile(
    r"^\|\s*(\d+)\s+\|?\s*[^|]+?\|\s*(\S+)\s+\|\s*([0-9]+(?:\.[0-9]+)?|NA|-)\s+([0-9]+(?:\.[0-9]+)?|NA|-)\s+.*\|"
)
_NPU_CHIP_MEM_RE = re.compile(
    r"^\|\s*(\d+)\s+\S+\s+\|\s*[0-9A-Fa-f]{4}:[0-9A-Fa-f]{2}:[0-9A-Fa-f]{2}\.[0-9A-Fa-f]\s+\|\s*"
    r"(\d+)\s+(?:\d+\s*/\s*\d+|\d+)\s+(\d+)\s*/\s*(\d+)"
)
_NPU_A5_MEM_RE = re.compile(
    r"^\|\s*\|\s*\|\s*(?:NA|[0-9A-Fa-f]{4}:[0-9A-Fa-f]{2}:[0-9A-Fa-f]{2}\.[0-9A-Fa-f])\s+\|\s*"
    r"(\d+)\s+(?:\d+\s*/\s*\d+|\d+)\s+(\d+)\s*/\s*(\d+)"
)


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


class DcmiHbmInfo(ctypes.Structure):
    """Exact LP64 C layout of ``struct dcmi_hbm_info`` in ``dcmi_interface_api.h``."""

    _fields_ = [
        ("memory_size", ctypes.c_ulonglong),
        ("freq", ctypes.c_uint),
        ("memory_usage", ctypes.c_ulonglong),
        ("temp", ctypes.c_int),
        ("bandwith_util_rate", ctypes.c_uint),
    ]


_CACHED_DCMI_LIB: Any = None
_CACHED_DCMI_OK: bool = False


def read_host_metrics() -> dict[str, Any]:
    """Read host RAM total/available (GiB) and 1-min loadavg safely."""
    mem_total_gib = 0.0
    mem_avail_gib = 0.0
    load1 = 0.0
    try:
        meminfo: dict[str, int] = {}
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


def sort_cluster_nodes(nodes: list[dict[str, Any]], *, mode: str = "priority_then_idle") -> list[dict[str, Any]]:
    """Sort probed cluster nodes deterministically by availability and group priority."""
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


def load_dsmi_library(lib_path: str | None = None) -> Any | None:
    """Dynamically load ``libdrvdsmi_host.so``; returns None when unavailable."""
    os.environ.setdefault(
        "LD_LIBRARY_PATH",
        "/usr/local/Ascend/driver/lib64/driver:/usr/local/Ascend/driver/lib64/common",
    )
    candidates: list[str] = []
    if lib_path:
        candidates.append(lib_path)
    env_p = os.environ.get("INFER_RSI_DSMI_LIBRARY_PATH", "").strip()
    if env_p:
        candidates.append(env_p)
    candidates.extend(DEFAULT_DSMI_PATHS)
    for path in candidates:
        try:
            return ctypes.CDLL(path)
        except OSError:
            continue
    return None


def probe_dsmi_local_npus(
    *,
    include_power: bool = False,
    dedup_dual_die: bool = True,
    idle_hbm_threshold_mib: int = DEFAULT_IDLE_HBM_THRESHOLD_MIB,
    lib_path: str | None = None,
    lib: Any | None = None,
) -> dict[str, Any]:
    """Query all local Ascend NPU dies directly via ``libdrvdsmi_host.so``."""
    t0 = time.perf_counter()
    dsmi = lib if lib is not None else load_dsmi_library(lib_path)
    if dsmi is None:
        raise RuntimeError("libdrvdsmi_host.so not available")

    cnt = ctypes.c_int(0)
    rc_cnt = dsmi.dsmi_get_device_count(ctypes.byref(cnt))
    if rc_cnt != 0 or cnt.value <= 0:
        raise RuntimeError(f"dsmi_get_device_count failed: rc={rc_cnt}, count={cnt.value}")

    devs = (ctypes.c_int * 64)()
    rc_list = dsmi.dsmi_list_device(devs, cnt.value)
    if rc_list != 0:
        raise RuntimeError(f"dsmi_list_device failed: rc={rc_list}")

    dies: list[dict[str, Any]] = []
    total_power_w = 0.0
    for i in range(cnt.value):
        did = int(devs[i])
        mem = _DsmiMemoryInfo()
        sz = ctypes.c_uint(ctypes.sizeof(mem))
        rc_hbm = dsmi.dsmi_get_device_info(
            did, DSMI_MAIN_CMD_MEMORY, DSMI_SUB_CMD_HBM_MEMORY, ctypes.byref(mem), ctypes.byref(sz)
        )
        if rc_hbm == 0 and mem.total_size > 0:
            used_mib = int(mem.used_size // 1024)
            total_mib = int(mem.total_size // 1024)
        else:
            legacy = _DsmiHbmInfoLegacy()
            rc_leg = dsmi.dsmi_get_hbm_info(did, ctypes.byref(legacy))
            used_mib = int(legacy.memory_usage // 1024) if rc_leg == 0 else -1
            total_mib = int(legacy.memory_size // 1024) if rc_leg == 0 else -1

        util = ctypes.c_uint(0)
        rc_u = dsmi.dsmi_get_device_utilization_rate(did, DSMI_UTIL_TYPE_AICORE, ctypes.byref(util))
        aic = int(util.value) if rc_u == 0 else -1

        health = ctypes.c_uint(0)
        rc_h = dsmi.dsmi_get_device_health(did, ctypes.byref(health))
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
            if dsmi.dsmi_get_device_power_info(did, ctypes.byref(pwr)) == 0:
                pw = round(pwr.power / 10.0, 1)
                row["power_w"] = pw
                total_power_w += pw
        dies.append(row)

    free_dies = [d["id"] for d in dies if d["state"] == "idle"]
    result: dict[str, Any] = {
        "ok": True,
        "backend": "dsmi",
        "num_dies": len(dies),
        "free_count": len(free_dies),
        "free_dies": free_dies,
        "probe_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        "host": read_host_metrics(),
        "dies": dies,
    }
    if include_power:
        if dedup_dual_die and len(dies) >= 2 and len(dies) % 2 == 0:
            by_id = {d["id"]: d for d in dies}
            ids = sorted(by_id)
            if ids == list(range(len(ids))):
                pairs = [(ids[i], ids[i + 1]) for i in range(0, len(ids), 2)]
                has_pos = any(
                    float(by_id[a].get("power_w", 0.0)) > 0 or float(by_id[b].get("power_w", 0.0)) > 0
                    for a, b in pairs
                )
                all_dup = all(
                    not (
                        float(by_id[a].get("power_w", 0.0)) > 0
                        and float(by_id[b].get("power_w", 0.0)) > 0
                        and abs(float(by_id[a]["power_w"]) - float(by_id[b]["power_w"])) > 0.15
                    )
                    for a, b in pairs
                )
                if has_pos and all_dup:
                    total_power_w = 0.0
                    for a, b in pairs:
                        pa = float(by_id[a].get("power_w", 0.0))
                        pb = float(by_id[b].get("power_w", 0.0))
                        shared = pa if pa > 0 else pb
                        half = round(shared / 2.0, 1)
                        by_id[a]["power_w"] = half
                        by_id[b]["power_w"] = half
                        total_power_w += shared
        result["total_power_w"] = round(total_power_w, 1)
    return result


def collect_dsmi_live(
    *,
    include_power: bool = True,
    dedup_dual_die: bool = True,
    lib: Any | None = None,
) -> dict[int, dict[str, float]]:
    """Return ``{die_id: {aicore_pct, hbm_used_mb, hbm_total_mb, power_w, temp_c}}`` via DSMI or ``{}``."""
    try:
        rep = probe_dsmi_local_npus(
            include_power=include_power,
            dedup_dual_die=dedup_dual_die,
            lib=lib,
        )
    except Exception:
        return {}
    out: dict[int, dict[str, float]] = {}
    for d in rep.get("dies", []):
        out[int(d["id"])] = {
            "aicore_pct": float(max(d.get("aicore_pct", 0), 0)),
            "hbm_used_mb": float(max(d.get("hbm_used_mib", 0), 0)),
            "hbm_total_mb": max(float(d.get("hbm_total_mib", 65536)), 1.0),
            "power_w": float(d.get("power_w", 0.0)),
            "temp_c": float(d.get("temp_c", 0.0)),
        }
    return out


def load_dcmi_library(lib_path: str | None = None) -> Any | None:
    """Dynamically load and initialize ``libdcmi.so`` once; returns None when unavailable."""
    global _CACHED_DCMI_LIB, _CACHED_DCMI_OK
    if lib_path is None and _CACHED_DCMI_LIB is not None:
        return _CACHED_DCMI_LIB if _CACHED_DCMI_OK else None

    candidates: list[str] = []
    if lib_path:
        candidates.append(lib_path)
    env_p = os.environ.get("INFER_RSI_DCMI_LIBRARY_PATH", "").strip()
    if env_p:
        candidates.append(env_p)
    candidates.extend(DEFAULT_DCMI_PATHS)

    for path in candidates:
        try:
            lib = ctypes.CDLL(path)
        except OSError:
            continue
        try:
            if hasattr(lib, "dcmi_init"):
                if int(lib.dcmi_init()) != 0:
                    continue
        except Exception:
            continue
        if lib_path is None:
            _CACHED_DCMI_LIB = lib
            _CACHED_DCMI_OK = True
        return lib
    return None


def collect_dcmi_live(
    *,
    lib: Any | None = None,
    lib_path: str | None = None,
    power_scale: float = 0.1,
) -> dict[int, dict[str, float]]:
    """Query all Ascend cards/dies via native ``libdcmi.so`` C-API."""
    dcmi = lib if lib is not None else load_dcmi_library(lib_path)
    if dcmi is None:
        return {}

    card_num = ctypes.c_int(0)
    card_list = (ctypes.c_int * _MAX_CARDS)()
    try:
        if int(dcmi.dcmi_get_card_list(ctypes.byref(card_num), card_list, _MAX_CARDS)) != 0:
            return {}
    except Exception:
        return {}

    n_cards = max(0, min(int(card_num.value), _MAX_CARDS))
    if n_cards == 0:
        return {}

    parsed: dict[int, dict[str, float]] = {}
    for ci in range(n_cards):
        card_id = int(card_list[ci])
        dev_max = ctypes.c_int(1)
        mcu_id = ctypes.c_int(0)
        cpu_id = ctypes.c_int(0)
        try:
            rc = int(
                dcmi.dcmi_get_device_id_in_card(
                    ctypes.c_int(card_id),
                    ctypes.byref(dev_max),
                    ctypes.byref(mcu_id),
                    ctypes.byref(cpu_id),
                )
            )
            n_devs = max(1, int(dev_max.value)) if rc == 0 else 1
        except Exception:
            n_devs = 1

        raw_powers: list[float] = []
        die_ids: list[int] = []
        for dev_id in range(n_devs):
            die_id = card_id * n_devs + dev_id if n_devs > 1 else card_id
            hbm_used = 0.0
            hbm_total = 65536.0
            temp_c = 0.0
            aicore = 0.0
            pwr_w = 0.0

            hbm = DcmiHbmInfo()
            try:
                if int(dcmi.dcmi_get_device_hbm_info(ctypes.c_int(card_id), ctypes.c_int(dev_id), ctypes.byref(hbm))) == 0:
                    hbm_used = float(hbm.memory_usage)
                    hbm_total = max(float(hbm.memory_size), 1.0)
                    if hbm.temp > 0:
                        temp_c = float(hbm.temp)
            except Exception:
                pass

            temp_val = ctypes.c_int(0)
            try:
                if int(dcmi.dcmi_get_device_temperature(ctypes.c_int(card_id), ctypes.c_int(dev_id), ctypes.byref(temp_val))) == 0:
                    if int(temp_val.value) > 0:
                        temp_c = float(temp_val.value)
            except Exception:
                pass

            util_val = ctypes.c_uint(0)
            try:
                if (
                    int(
                        dcmi.dcmi_get_device_utilization_rate(
                            ctypes.c_int(card_id),
                            ctypes.c_int(dev_id),
                            ctypes.c_int(DCMI_UTIL_TYPE_AICORE),
                            ctypes.byref(util_val),
                        )
                    )
                    == 0
                ):
                    aicore = float(util_val.value)
            except Exception:
                pass

            pwr_val = ctypes.c_int(0)
            try:
                if int(dcmi.dcmi_get_device_power_info(ctypes.c_int(card_id), ctypes.c_int(dev_id), ctypes.byref(pwr_val))) == 0:
                    if int(pwr_val.value) > 0:
                        pwr_w = round(float(pwr_val.value) * power_scale, 1)
            except Exception:
                pass

            parsed[die_id] = {
                "aicore_pct": aicore,
                "hbm_used_mb": hbm_used,
                "hbm_total_mb": hbm_total,
                "power_w": pwr_w,
                "temp_c": temp_c,
            }
            raw_powers.append(pwr_w)
            die_ids.append(die_id)

        if n_devs > 1 and raw_powers and raw_powers[0] > 0.0:
            others_zero_or_dup = all(p == 0.0 or abs(p - raw_powers[0]) < 1e-6 for p in raw_powers[1:])
            if others_zero_or_dup:
                per_die = round(raw_powers[0] / n_devs, 1)
                for did in die_ids:
                    parsed[did]["power_w"] = per_die
    return parsed


def parse_npu_smi_output(text: str) -> dict[int, dict[str, float]]:
    """Parse ``npu-smi info`` text into ``{die_id: {hbm_used_mb, hbm_total_mb, power_w, temp_c, aicore_pct}}``."""
    parsed: dict[int, dict[str, float]] = {}
    npu_power: dict[int, float] = {}
    npu_dies: dict[int, list[int]] = {}
    cur_npu: int | None = None
    cur_temp = 0.0

    for raw in text.splitlines():
        if "Process id" in raw:
            break
        m_chip = _NPU_CHIP_MEM_RE.match(raw)
        if m_chip and cur_npu is not None:
            chip_idx = int(m_chip.group(1))
            die_id = cur_npu * 2 + chip_idx if chip_idx in (0, 1) else len(parsed)
            parsed[die_id] = {
                "aicore_pct": float(m_chip.group(2)),
                "hbm_used_mb": float(m_chip.group(3)),
                "hbm_total_mb": max(float(m_chip.group(4)), 1.0),
                "power_w": 0.0,
                "temp_c": cur_temp,
            }
            dies_list = npu_dies.setdefault(cur_npu, [])
            if die_id not in dies_list:
                dies_list.append(die_id)
            continue
        m_a5 = _NPU_A5_MEM_RE.match(raw)
        if m_a5 and cur_npu is not None:
            die_id = cur_npu
            parsed[die_id] = {
                "aicore_pct": float(m_a5.group(1)),
                "hbm_used_mb": float(m_a5.group(2)),
                "hbm_total_mb": max(float(m_a5.group(3)), 1.0),
                "power_w": 0.0,
                "temp_c": cur_temp,
            }
            dies_list = npu_dies.setdefault(cur_npu, [])
            if die_id not in dies_list:
                dies_list.append(die_id)
            continue
        m_card = _NPU_CARD_STAT_RE.match(raw)
        if m_card:
            cur_npu = int(m_card.group(1))
            raw_p, raw_t = m_card.group(3), m_card.group(4)
            if raw_p not in ("NA", "-"):
                npu_power[cur_npu] = float(raw_p)
            cur_temp = float(raw_t) if raw_t not in ("NA", "-") else 0.0
            continue

    for npu_id, die_ids in npu_dies.items():
        pwr = npu_power.get(npu_id, 0.0)
        if pwr > 0.0 and die_ids:
            per_die = round(pwr / len(die_ids), 1)
            for did in die_ids:
                parsed[did]["power_w"] = per_die
    return parsed


def collect_npu_smi_live(cmd: str = "npu-smi info", timeout_s: float = 4.0) -> dict[int, dict[str, float]]:
    """Run local ``npu-smi info`` command safely; returns empty dict on host without NPU."""
    try:
        out = subprocess.check_output(cmd.split(), stderr=subprocess.DEVNULL, timeout=timeout_s).decode(
            "utf-8", errors="ignore"
        )
        return parse_npu_smi_output(out)
    except Exception:
        return {}


def _map_to_probe_report(
    backend: str,
    die_map: dict[int, dict[str, float]],
    *,
    t0: float,
    include_power: bool,
    idle_hbm_threshold_mib: int,
) -> dict[str, Any]:
    dies: list[dict[str, Any]] = []
    total_power_w = 0.0
    for did in sorted(die_map):
        hw = die_map[did]
        used_mib = int(round(float(hw.get("hbm_used_mb", 0.0))))
        total_mib = int(round(float(hw.get("hbm_total_mb", 65536.0))))
        aic = int(round(float(hw.get("aicore_pct", 0.0))))
        state = classify_die_state(used_mib, aic, 0, idle_hbm_threshold_mib=idle_hbm_threshold_mib)
        row: dict[str, Any] = {
            "id": did,
            "state": state,
            "hbm_used_mib": used_mib,
            "hbm_total_mib": total_mib,
            "aicore_pct": aic,
            "health": 0,
            "temp_c": round(float(hw.get("temp_c", 0.0)), 1),
        }
        if include_power:
            pw = round(float(hw.get("power_w", 0.0)), 1)
            row["power_w"] = pw
            total_power_w += pw
        dies.append(row)
    free_dies = [d["id"] for d in dies if d["state"] == "idle"]
    res: dict[str, Any] = {
        "ok": True,
        "backend": backend,
        "num_dies": len(dies),
        "free_count": len(free_dies),
        "free_dies": free_dies,
        "probe_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        "host": read_host_metrics(),
        "dies": dies,
    }
    if include_power:
        res["total_power_w"] = round(total_power_w, 1)
    return res


def probe_npus(
    *,
    backend: str = "auto",
    include_power: bool = False,
    idle_hbm_threshold_mib: int = DEFAULT_IDLE_HBM_THRESHOLD_MIB,
    npu_smi_cmd: str = "npu-smi info",
) -> dict[str, Any]:
    """Unified NPU probe supporting ``auto`` (DSMI -> DCMI -> npu-smi), ``dsmi``, or ``dcmi``."""
    t0 = time.perf_counter()
    mode = backend.strip().lower()
    if mode not in ("auto", "dsmi", "dcmi"):
        raise ValueError(f"Unsupported backend {backend!r}; choose 'auto', 'dsmi', or 'dcmi'.")

    if mode in ("auto", "dsmi"):
        try:
            return probe_dsmi_local_npus(
                include_power=include_power,
                idle_hbm_threshold_mib=idle_hbm_threshold_mib,
            )
        except Exception as exc:
            if mode == "dsmi":
                return {
                    "ok": False,
                    "backend": "dsmi",
                    "error": str(exc),
                    "num_dies": 0,
                    "free_count": 0,
                    "free_dies": [],
                    "probe_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                    "host": read_host_metrics(),
                    "dies": [],
                }

    if mode in ("auto", "dcmi"):
        dcmi_map = collect_dcmi_live()
        if dcmi_map:
            return _map_to_probe_report(
                "dcmi", dcmi_map, t0=t0, include_power=include_power, idle_hbm_threshold_mib=idle_hbm_threshold_mib
            )
        if mode == "dcmi":
            return {
                "ok": False,
                "backend": "dcmi",
                "error": "libdcmi.so unavailable or returned zero devices",
                "num_dies": 0,
                "free_count": 0,
                "free_dies": [],
                "probe_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                "host": read_host_metrics(),
                "dies": [],
            }

    smi_map = collect_npu_smi_live(npu_smi_cmd)
    if smi_map:
        return _map_to_probe_report(
            "npu-smi", smi_map, t0=t0, include_power=include_power, idle_hbm_threshold_mib=idle_hbm_threshold_mib
        )
    return {
        "ok": False,
        "backend": "none",
        "error": "No Ascend NPU telemetry backend available (tried dsmi, dcmi, npu-smi)",
        "num_dies": 0,
        "free_count": 0,
        "free_dies": [],
        "probe_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        "host": read_host_metrics(),
        "dies": [],
    }


def format_npu_probe_text(report: dict[str, Any]) -> str:
    """Render concise human-readable summary for ``infer-rsi ops npu-probe``."""
    if not report.get("ok"):
        return f"[NPU-PROBE UNAVAILABLE] backend={report.get('backend')} error={report.get('error', 'unknown')}"
    pwr = f" total_power={report['total_power_w']}W" if "total_power_w" in report else ""
    lines = [
        f"[NPU-PROBE OK] backend={report['backend']} dies={report['num_dies']} "
        f"free={report['free_count']} ({report['free_dies']}) probe_ms={report['probe_ms']}{pwr}"
    ]
    for d in report.get("dies", []):
        p_s = f" pwr={d['power_w']}W" if "power_w" in d else ""
        t_s = f" temp={d['temp_c']}C" if d.get("temp_c") else ""
        lines.append(
            f"  Die #{d['id']:2d}: state={d['state']:9s} HBM={d['hbm_used_mib']}/{d['hbm_total_mib']} MiB "
            f"AICore={d['aicore_pct']}%{p_s}{t_s}"
        )
    return "\n".join(lines)
