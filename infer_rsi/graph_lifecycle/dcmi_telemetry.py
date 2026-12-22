# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Native Ascend DCMI (`libdcmi.so`) ctypes C-API Hardware Telemetry Collector.

Provides structured, zero-subprocess, ASCII-table-free per-die telemetry on Atlas A2/A3
servers (Huawei Ascend equivalent of NVIDIA NVML/pynvml), verified against
`/usr/local/Ascend/driver/include/dcmi_interface_api.h` (Driver 26.1.3):
  - `struct dcmi_hbm_info` (memory_size MB, freq, memory_usage MB, temp, bandwith_util_rate)
  - `dcmi_get_device_hbm_info(card_id, device_id, *hbm_info)`
  - `dcmi_get_device_power_info(card_id, device_id, *power)` (official precision: 0.1 W)
  - `dcmi_get_device_temperature(card_id, device_id, *temperature)` (Celsius)
  - `dcmi_get_device_utilization_rate(card_id, device_id, input_type=2, *utilization_rate)` (AICore %)
"""
from __future__ import annotations

import ctypes
import os
from typing import Any

DEFAULT_DCMI_PATHS: tuple[str, ...] = (
    "/usr/local/Ascend/driver/lib64/driver/libdcmi.so",
    "/usr/local/dcmi/libdcmi.so",
    "libdcmi.so",
)
DCMI_UTIL_TYPE_AICORE = 2
_MAX_CARDS = 64


class DcmiHbmInfo(ctypes.Structure):
    """Exact LP64 C layout of `struct dcmi_hbm_info` in `dcmi_interface_api.h`."""

    _fields_ = [
        ("memory_size", ctypes.c_ulonglong),
        ("freq", ctypes.c_uint),
        ("memory_usage", ctypes.c_ulonglong),
        ("temp", ctypes.c_int),
        ("bandwith_util_rate", ctypes.c_uint),
    ]


_CACHED_LIB: Any = None
_CACHED_INIT_OK: bool = False


def load_dcmi_library(lib_path: str | None = None) -> Any | None:
    """Dynamically load and initialize `libdcmi.so` once; returns None when unavailable."""
    global _CACHED_LIB, _CACHED_INIT_OK
    if lib_path is None and _CACHED_LIB is not None:
        return _CACHED_LIB if _CACHED_INIT_OK else None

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
                ret = int(lib.dcmi_init())
                if ret != 0:
                    continue
        except Exception:
            continue
        if lib_path is None:
            _CACHED_LIB = lib
            _CACHED_INIT_OK = True
        return lib
    return None


def collect_dcmi_live(
    *,
    lib: Any | None = None,
    lib_path: str | None = None,
    power_scale: float = 0.1,
) -> dict[int, dict[str, float]]:
    """Query all Ascend cards/dies via native `libdcmi.so` C-API.

    Returns `{die_id: {hbm_used_mb, hbm_total_mb, power_w, temp_c, aicore_pct}}` or `{}`
    when `libdcmi.so` is unavailable (caller gracefully falls back to `npu-smi`).
    """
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

        # Atlas A3 dual-die cards report shared package power on chip 0 (chip 1 == 0 or duplicate package W).
        if n_devs > 1 and raw_powers and raw_powers[0] > 0.0:
            others_zero_or_dup = all(p == 0.0 or abs(p - raw_powers[0]) < 1e-6 for p in raw_powers[1:])
            if others_zero_or_dup:
                per_die = round(raw_powers[0] / n_devs, 1)
                for did in die_ids:
                    parsed[did]["power_w"] = per_die
    return parsed
