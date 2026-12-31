# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unified hardware power telemetry for Ascend NPU (.so first) and NVIDIA GPU.

NPU backend priority order:
  1. ``libdcmi.so`` (DCMI C-API, 0.1 W resolution, A3 dual-die card dedup)
  2. ``libdrvdsmi_host.so`` (DSMI driver ioctl, A5 950DT / 910C 0.1 W, dedup guard)
  3. ``npu-smi info`` fallback (layout-safe parser, no brittle chip_tag drop filter)

GPU backend:
  - ``nvidia-smi --query-gpu=index,power.draw --format=csv,noheader,nounits``

All samplers strictly honor ``dev_ids`` when given and return backend provenance.
"""
from __future__ import annotations

import subprocess
import threading
from typing import Any

from infer_rsi.hardware import npu_telemetry


def _dedup_dsmi_dual_die(die_map: dict[int, dict[str, float]]) -> dict[int, dict[str, float]]:
    """Avoid double-counting shared card package power reported identically on even/odd dies."""
    if len(die_map) < 2 or len(die_map) % 2 != 0:
        return die_map
    ids = sorted(die_map)
    if ids != list(range(len(ids))):
        return die_map
    pairs = [(ids[i], ids[i + 1]) for i in range(0, len(ids), 2)]
    all_dup = True
    has_pos = False
    for even_id, odd_id in pairs:
        pe = float(die_map[even_id].get("power_w", 0.0) or 0.0)
        po = float(die_map[odd_id].get("power_w", 0.0) or 0.0)
        if pe > 0.0 or po > 0.0:
            has_pos = True
        if pe > 0.0 and po > 0.0 and abs(pe - po) > 0.15:
            all_dup = False
            break
    if not (has_pos and all_dup):
        return die_map
    out: dict[int, dict[str, float]] = {}
    for even_id, odd_id in pairs:
        pe = float(die_map[even_id].get("power_w", 0.0) or 0.0)
        po = float(die_map[odd_id].get("power_w", 0.0) or 0.0)
        shared = pe if pe > 0.0 else po
        half = round(shared / 2.0, 2)
        e_row = dict(die_map[even_id])
        o_row = dict(die_map[odd_id])
        e_row["power_w"] = half
        o_row["power_w"] = half
        out[even_id] = e_row
        out[odd_id] = o_row
    return out


def _sum_die_power(die_map: dict[int, dict[str, float]], dev_ids: set[int] | None) -> float:
    tot = 0.0
    for did, hw in die_map.items():
        if dev_ids is not None and int(did) not in dev_ids:
            continue
        pw = float(hw.get("power_w", 0.0) or 0.0)
        if pw > 0.0:
            tot += pw
    return round(tot, 2)


def sample_npu_power_once(
    dev_ids: set[int] | None = None,
    chip_tag: str = "",
) -> tuple[float, str]:
    """Read aggregate Ascend NPU wattage once via DCMI -> DSMI -> npu-smi."""
    _ = chip_tag  # Kept for signature compatibility; parsing is layout-safe without chip_tag drops.
    try:
        dcmi_map = npu_telemetry.collect_dcmi_live()
        if dcmi_map:
            tot = _sum_die_power(dcmi_map, dev_ids)
            if tot > 0.0:
                return tot, "dcmi"
    except Exception:
        pass

    try:
        dsmi_map = npu_telemetry.collect_dsmi_live(include_power=True)
        if dsmi_map:
            dsmi_map = _dedup_dsmi_dual_die(dsmi_map)
            tot = _sum_die_power(dsmi_map, dev_ids)
            if tot > 0.0:
                return tot, "dsmi"
    except Exception:
        pass

    try:
        smi_map = npu_telemetry.collect_npu_smi_live()
        if smi_map:
            tot = _sum_die_power(smi_map, dev_ids)
            if tot > 0.0:
                return tot, "npu-smi"
    except Exception:
        pass
    return 0.0, "none"


def parse_nvidia_smi_power(out: str, dev_ids: set[int] | None = None) -> tuple[float, list[int]]:
    """Parse `nvidia-smi --query-gpu=index,power.draw` CSV output into `(total_w, seen_indices)`."""
    tot = 0.0
    seen: list[int] = []
    for line in out.splitlines():
        parts = [x.strip() for x in line.split(",")]
        if len(parts) < 2:
            continue
        try:
            gid = int(parts[0])
            pw = float(parts[1])
        except ValueError:
            continue
        if dev_ids is not None and gid not in dev_ids:
            continue
        if pw > 0.0:
            tot += pw
            seen.append(gid)
    return round(tot, 2), seen


def sample_gpu_power_once(dev_ids: set[int] | None = None) -> tuple[float, str]:
    """Read aggregate NVIDIA GPU wattage once via `nvidia-smi`."""
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=index,power.draw", "--format=csv,noheader,nounits"],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=4,
        )
        tot, _seen = parse_nvidia_smi_power(out, dev_ids=dev_ids)
        if tot > 0.0:
            return tot, "nvidia-smi"
    except Exception:
        pass
    return 0.0, "none"


def sample_power_once(
    source: str = "auto",
    dev_ids: set[int] | None = None,
    chip_tag: str = "",
) -> tuple[float, str]:
    """Sample one aggregate power reading for `auto`, `npu`, `gpu`, or `none`."""
    mode = (source or "none").strip().lower()
    if mode == "none":
        return 0.0, "none"
    if mode == "npu":
        return sample_npu_power_once(dev_ids=dev_ids, chip_tag=chip_tag)
    if mode == "gpu":
        return sample_gpu_power_once(dev_ids=dev_ids)
    if mode == "auto":
        tot, backend = sample_npu_power_once(dev_ids=dev_ids, chip_tag=chip_tag)
        if tot > 0.0:
            return tot, backend
        return sample_gpu_power_once(dev_ids=dev_ids)
    raise ValueError(f"Unsupported power source={source!r}; expected auto|npu|gpu|none")


class DevicePowerSampler:
    """Thread-based 1 Hz aggregate power sampler supporting DCMI -> DSMI -> npu-smi / nvidia-smi."""

    def __init__(
        self,
        source: str = "auto",
        samples: list[float] | None = None,
        chip_tag: str = "",
        dev_ids: set[int] | None = None,
        interval_s: float = 1.0,
    ) -> None:
        self.source = (source or "none").strip().lower()
        self.chip_tag = chip_tag
        self.dev_ids = set(dev_ids) if dev_ids is not None else None
        self.interval_s = max(0.1, float(interval_s))
        self.samples: list[float] = samples if samples is not None else []
        self.backend: str = "none"
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def _poll_once(self) -> None:
        if self.source == "none":
            return
        watts, backend = sample_power_once(self.source, dev_ids=self.dev_ids, chip_tag=self.chip_tag)
        if watts > 0.0:
            self.samples.append(watts)
            if self.backend == "none":
                self.backend = backend

    def _loop(self) -> None:
        while not self._stop.is_set():
            self._poll_once()
            self._stop.wait(self.interval_s)

    def start(self) -> None:
        if self.source == "none":
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def stop(self, timeout_s: float = 2.0) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=timeout_s)
            self._thread = None

    def summary(self) -> dict[str, Any]:
        if not self.samples:
            return {
                "samples": 0,
                "avg_w": 0.0,
                "peak_w": 0.0,
                "backend": self.backend,
                "power_sampled_die_ids": sorted(self.dev_ids) if self.dev_ids is not None else "ALL_VISIBLE_DIES",
            }
        return {
            "samples": len(self.samples),
            "avg_w": round(sum(self.samples) / len(self.samples), 2),
            "peak_w": round(max(self.samples), 2),
            "backend": self.backend,
            "power_sampled_die_ids": sorted(self.dev_ids) if self.dev_ids is not None else "ALL_VISIBLE_DIES",
        }

    def stop_summary(self) -> dict[str, Any]:
        self.stop()
        return self.summary()


__all__ = (
    "DevicePowerSampler",
    "sample_gpu_power_once",
    "sample_npu_power_once",
    "sample_power_once",
)
