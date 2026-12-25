#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Multi-platform device visibility, host-RAM, and serial-boot preflight guard.

Prevents silent cross-vendor env-var mismatches (e.g. setting ASCEND_RT_VISIBLE_DEVICES
on an NVIDIA host so multiple engines pile onto GPU 0) and host page-cache OOM storms
when launching multiple large-weight LLM instances concurrently.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Any

PLATFORM_DEVICE_ENV: dict[str, str] = {
    "nvidia": "CUDA_VISIBLE_DEVICES",
    "ascend": "ASCEND_RT_VISIBLE_DEVICES",
}


def resolve_visible_device_env(
    platform: str,
    device_ids: str,
    *,
    env: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Validate and return the exact visible-device env binding for a platform."""
    plat = platform.strip().lower()
    if plat not in PLATFORM_DEVICE_ENV:
        return {
            "ok": False,
            "code": "UNKNOWN_PLATFORM",
            "message": f"Unsupported platform {platform!r}; expected one of {sorted(PLATFORM_DEVICE_ENV)}.",
        }
    devs = ",".join(tok.strip() for tok in str(device_ids).split(",") if tok.strip())
    if not devs:
        return {
            "ok": False,
            "code": "EMPTY_DEVICE_IDS",
            "message": "Target device_ids must be non-empty.",
        }
    expected_var = PLATFORM_DEVICE_ENV[plat]
    foreign_vars = [v for k, v in PLATFORM_DEVICE_ENV.items() if k != plat]
    cur_env = env if env is not None else os.environ
    foreign_hits = [v for v in foreign_vars if cur_env.get(v)]
    if foreign_hits:
        return {
            "ok": False,
            "code": "FOREIGN_DEVICE_ENV_SET",
            "expected_var": expected_var,
            "foreign_vars": foreign_hits,
            "message": f"Platform={plat} requires {expected_var}, but foreign variable(s) {foreign_hits} are set.",
        }
    return {
        "ok": True,
        "code": "DEVICE_ENV_OK",
        "platform": plat,
        "env_var": expected_var,
        "device_ids": devs,
        "export_line": f"export {expected_var}={devs}",
    }


def check_host_ram_for_parallel_boot(
    avail_ram_gib: float,
    model_weight_gib: float,
    requested_parallel_boots: int = 1,
    *,
    safety_margin_gib: float = 16.0,
) -> dict[str, Any]:
    """Verify host available RAM can absorb concurrent weight loading without page-cache thrashing."""
    avail = max(0.0, float(avail_ram_gib))
    weight = max(0.1, float(model_weight_gib))
    req = max(1, int(requested_parallel_boots))
    margin = max(0.0, float(safety_margin_gib))
    usable = max(0.0, avail - margin)
    safe_parallel = max(1, int(usable // weight)) if usable >= weight else 1
    required_gib = round(weight * req + margin, 1)
    sufficient_for_req = avail >= required_gib
    if avail < weight + 4.0:
        verdict = "ABORT_LOW_RAM"
        ok = False
    elif sufficient_for_req:
        verdict = "PARALLEL_BOOT_OK"
        ok = True
    else:
        verdict = "FORCE_SERIAL_BOOT"
        ok = False
    return {
        "ok": ok,
        "verdict": verdict,
        "avail_ram_gib": round(avail, 1),
        "model_weight_gib": round(weight, 1),
        "required_ram_gib": required_gib,
        "requested_parallel_boots": req,
        "recommended_max_parallel_boots": min(req, safe_parallel),
        "serial_boot_required": not sufficient_for_req,
    }


def verify_single_engine_per_device(
    device_pids: dict[str, list[int]],
    *,
    expected_devices: list[str] | None = None,
) -> dict[str, Any]:
    """Verify no target GPU/NPU has >1 EngineCore process piled onto the same device."""
    piled: dict[str, list[int]] = {}
    empty: list[str] = []
    targets = expected_devices if expected_devices is not None else sorted(device_pids.keys())
    for dev in targets:
        pids = list(device_pids.get(dev, []))
        if len(pids) > 1:
            piled[dev] = pids
        elif len(pids) == 0:
            empty.append(dev)
    ok = len(piled) == 0 and (expected_devices is None or len(empty) == 0)
    return {
        "ok": ok,
        "verdict": "DEVICE_ISOLATION_OK" if ok else "DEVICE_PILING_OR_MISSING",
        "piled_devices": piled,
        "missing_devices": empty,
    }


def validate_boot_plan(
    *,
    platform: str,
    device_ids: str,
    avail_ram_gib: float,
    model_weight_gib: float,
    requested_parallel_boots: int = 1,
    env: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Run combined preflight checks before launching any multi-instance LLM cluster."""
    dev_check = resolve_visible_device_env(platform, device_ids, env=env)
    ram_check = check_host_ram_for_parallel_boot(
        avail_ram_gib, model_weight_gib, requested_parallel_boots
    )
    ok = bool(dev_check["ok"]) and bool(ram_check["ok"])
    return {
        "ok": ok,
        "verdict": "BOOT_PLAN_OK" if ok else "BOOT_PLAN_BLOCKED",
        "device_env": dev_check,
        "host_ram": ram_check,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Multi-platform LLM boot preflight guard")
    ap.add_argument("--platform", required=True, choices=sorted(PLATFORM_DEVICE_ENV))
    ap.add_argument("--device-ids", required=True)
    ap.add_argument("--avail-ram-gib", type=float, required=True)
    ap.add_argument("--model-weight-gib", type=float, required=True)
    ap.add_argument("--parallel-boots", type=int, default=1)
    args = ap.parse_args(argv)
    res = validate_boot_plan(
        platform=args.platform,
        device_ids=args.device_ids,
        avail_ram_gib=args.avail_ram_gib,
        model_weight_gib=args.model_weight_gib,
        requested_parallel_boots=args.parallel_boots,
    )
    print(json.dumps(res, ensure_ascii=False, indent=2))
    return 0 if res["ok"] else 2


if __name__ == "__main__":
    sys.exit(main())
