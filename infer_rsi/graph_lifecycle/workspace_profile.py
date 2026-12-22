# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Workspace hardware/model profile loader & cross-vendor GPU/NPU telemetry helper.

Drives adaptive Live Console rendering so customers running Atlas A5, NVIDIA GPUs,
or non-Qwen4 models automatically see their actual hardware & model context while
keeping Atlas A3 x Qwen4-35B-A3B clearly labeled as an optional reference benchmark.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
from typing import Any

DEFAULT_WORKSPACE_PROFILE: dict[str, Any] = {
    "hardware_name": "Ascend Atlas A3 (910C)",
    "accelerator_vendor": "ascend",
    "num_cards": 16,
    "model_name": "Qwen4-35B-A3B",
    "scenario": "multi_turn_agent",
    "tpot_sla_ms": 30.0,
    "is_reference_qwen4_a3": True,
    "intel_sources_path": "knowledge/intel_sources.json",
}


def load_workspace_profile(profile_path: str | Path | None = None) -> dict[str, Any]:
    """Load `workspace_profile.json` if present, merging cleanly onto sensible defaults."""
    candidates: list[Path] = []
    if profile_path:
        candidates.append(Path(profile_path))
    env_p = os.getenv("OPEN_INFER_PROFILE", "").strip()
    if env_p:
        candidates.append(Path(env_p))
    candidates.extend([
        Path.cwd() / "workspace_profile.json",
        Path.cwd() / "configs" / "workspace_profile.json",
        Path(__file__).resolve().parents[2] / "workspace_profile.json",
        Path(__file__).resolve().parents[2] / "configs" / "workspace_profile.json",
    ])
    merged = dict(DEFAULT_WORKSPACE_PROFILE)
    explicit_ref = False
    for cand in candidates:
        if cand.is_file():
            try:
                raw = json.loads(cand.read_text(encoding="utf-8"))
                if isinstance(raw, dict):
                    explicit_ref = "is_reference_qwen4_a3" in raw
                    merged.update(raw)
                    break
            except Exception:
                pass
    hw = str(merged.get("hardware_name") or "").lower()
    mdl = str(merged.get("model_name") or "").lower()
    if not explicit_ref:
        merged["is_reference_qwen4_a3"] = ("a3" in hw or "910c" in hw) and ("qwen4" in mdl)
    return merged


def collect_nvidia_smi_live() -> dict[int, dict[str, float]]:
    """Collect live NVIDIA GPU telemetry via `nvidia-smi` for heterogeneous customer hosts."""
    cmd = [
        "nvidia-smi",
        "--query-gpu=index,memory.used,memory.total,power.draw,temperature.gpu,utilization.gpu",
        "--format=csv,noheader,nounits",
    ]
    try:
        cp = subprocess.run(cmd, capture_output=True, text=True, timeout=3.0)
        if cp.returncode != 0:
            return {}
    except Exception:
        return {}
    out: dict[int, dict[str, float]] = {}
    for ln in cp.stdout.splitlines():
        parts = [p.strip() for p in ln.split(",")]
        if len(parts) < 6:
            continue
        try:
            idx = int(parts[0])
            out[idx] = {
                "hbm_used_mb": float(parts[1]),
                "hbm_total_mb": float(parts[2]),
                "power_w": float(parts[3]) if parts[3] not in ("N/A", "[N/A]", "") else 0.0,
                "temp_c": float(parts[4]) if parts[4] not in ("N/A", "[N/A]", "") else 0.0,
                "aicore_pct": float(parts[5]) if parts[5] not in ("N/A", "[N/A]", "") else 0.0,
            }
        except ValueError:
            continue
    return out
