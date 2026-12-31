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

import logging
import subprocess
import threading
from typing import Any

from infer_rsi.hardware import npu_telemetry

_LOGGER = logging.getLogger(__name__)
_TOPOLOGY_CACHE: dict[str, Any] = {}


def reset_power_calibration_cache() -> None:
    """Clear cached NPU topology and cross-calibration state (for tests or hardware swap)."""
    _TOPOLOGY_CACHE.clear()


def _detect_npu_dies_per_chip(npu_smi_text: str | None = None) -> tuple[int | None, float]:
    """Infer `(dies_per_chip, chip_power_total_w)` from `npu-smi info` output.

    Returns `(2, total_w)` on dual-die cards (Atlas A3 910C), `(1, total_w)` on single-die
    cards (Atlas A5 950DT), or `(None, 0.0)` when `npu-smi` is unavailable or unparseable.
    """
    text = npu_smi_text
    if text is None:
        try:
            text = subprocess.check_output(
                ["npu-smi", "info"], stderr=subprocess.DEVNULL, timeout=4.0
            ).decode("utf-8", errors="ignore")
        except Exception:
            return None, 0.0
    smi_map = npu_telemetry.parse_npu_smi_output(text)
    if not smi_map:
        return None, 0.0
    seen_card_ids: set[int] = set()
    for raw in text.splitlines():
        if "Process id" in raw:
            break
        m = npu_telemetry._NPU_CARD_STAT_RE.match(raw)
        if m and m.group(3) not in ("NA", "-"):
            seen_card_ids.add(int(m.group(1)))
    chip_rows = len(seen_card_ids)
    total_w = _sum_die_power(smi_map, None)
    if chip_rows <= 0:
        return None, total_w
    ratio = len(smi_map) / chip_rows
    if ratio >= 1.8:
        return 2, total_w
    if 0.8 <= ratio <= 1.2:
        return 1, total_w
    return None, total_w


def _dedup_dsmi_dual_die(
    die_map: dict[int, dict[str, float]],
    *,
    dies_per_chip: int | None = None,
    smi_total_w: float = 0.0,
) -> dict[int, dict[str, float]]:
    """Per-pair dedup for shared card package power ONLY on dual-die topologies.

    Never halves single-die cards (e.g., Atlas A5 950DT where `dies_per_chip == 1`).
    """
    if len(die_map) < 2 or len(die_map) % 2 != 0:
        return die_map
    ids = sorted(die_map)
    if ids != list(range(len(ids))):
        return die_map
    raw_total = _sum_die_power(die_map, None)
    if dies_per_chip == 1:
        return die_map
    allow_dedup = dies_per_chip == 2
    if not allow_dedup and smi_total_w > 0.0 and raw_total > 0.0:
        if abs((raw_total / 2.0) - smi_total_w) / smi_total_w <= 0.10 and abs(raw_total - smi_total_w) / smi_total_w > 0.25:
            allow_dedup = True
    if not allow_dedup:
        return die_map

    out: dict[int, dict[str, float]] = {}
    for i in range(0, len(ids), 2):
        even_id, odd_id = ids[i], ids[i + 1]
        e_row = dict(die_map[even_id])
        o_row = dict(die_map[odd_id])
        pe = float(e_row.get("power_w", 0.0) or 0.0)
        po = float(o_row.get("power_w", 0.0) or 0.0)
        tol = max(15.0, 0.15 * max(pe, po))
        if pe > 0.0 and po > 0.0 and abs(pe - po) <= tol:
            half = round((pe + po) / 4.0, 2)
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
    """Read aggregate Ascend NPU wattage once via topology-calibrated DSMI -> npu-smi -> DCMI."""
    _ = chip_tag  # Kept for signature compatibility; parsing is layout-safe without chip_tag drops.
    if "dies_per_chip" not in _TOPOLOGY_CACHE:
        dpc, ref_w = _detect_npu_dies_per_chip()
        _TOPOLOGY_CACHE["dies_per_chip"] = dpc
        _TOPOLOGY_CACHE["ref_smi_w"] = ref_w
        _TOPOLOGY_CACHE["cal_checked"] = False
        _TOPOLOGY_CACHE["force_smi"] = False
    dpc = _TOPOLOGY_CACHE["dies_per_chip"]
    ref_w = float(_TOPOLOGY_CACHE.get("ref_smi_w") or 0.0)

    def _smi_fallback(reason: str, backend_tag: str) -> tuple[float, str]:
        if reason:
            _LOGGER.warning("POWER_TELEMETRY_MISMATCH: %s", reason)
        smi_map = npu_telemetry.collect_npu_smi_live()
        if smi_map:
            tot_s = _sum_die_power(smi_map, dev_ids)
            if tot_s > 0.0:
                return tot_s, backend_tag
        return 0.0, "none"

    if not _TOPOLOGY_CACHE.get("force_smi"):
        try:
            dsmi_raw = npu_telemetry.collect_dsmi_live(include_power=True, dedup_dual_die=False)
            if dsmi_raw:
                dsmi_map = _dedup_dsmi_dual_die(dsmi_raw, dies_per_chip=dpc, smi_total_w=ref_w)
                full_tot = _sum_die_power(dsmi_map, None)
                if not _TOPOLOGY_CACHE.get("cal_checked") and ref_w > 0.0 and full_tot > 0.0:
                    _TOPOLOGY_CACHE["cal_checked"] = True
                    rel_diff = abs(full_tot - ref_w) / ref_w
                    if rel_diff > 0.12:
                        _TOPOLOGY_CACHE["force_smi"] = True
                        return _smi_fallback(
                            f"dsmi={full_tot}W vs npu-smi={ref_w}W (diff={rel_diff:.1%} > 12%)",
                            "npu-smi-fallback",
                        )
                tot = _sum_die_power(dsmi_map, dev_ids)
                if tot > 0.0:
                    return tot, "dsmi"
        except Exception:
            pass

    tot_smi, smi_be = _smi_fallback("", "npu-smi-fallback" if _TOPOLOGY_CACHE.get("force_smi") else "npu-smi")
    if tot_smi > 0.0:
        return tot_smi, smi_be

    # Last-resort DCMI fallback (A3 DCMI per-die power jitters across split/duplicate modes).
    try:
        dcmi_map = npu_telemetry.collect_dcmi_live()
        if dcmi_map:
            tot = _sum_die_power(dcmi_map, dev_ids)
            if tot > 0.0:
                return tot, "dcmi"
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
    "reset_power_calibration_cache",
    "sample_gpu_power_once",
    "sample_npu_power_once",
    "sample_power_once",
)
