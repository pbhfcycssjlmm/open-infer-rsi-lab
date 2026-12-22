# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Track G-LC Phase 3: Fail-Before-Release FRACTAL_NZ Sleep/Wake Policy.

Root-caused on live Atlas A3 (910C) Full 6-Pack W4A8 serving (2026-12-21):
  1. Upstream `NPUWorker.sleep()` omits `_check_nz_disabled()` while `wake_up()`
     raises unconditionally when `weight_nz_mode != 0` — violating Track G-LC's
     Fail-Before-Release invariant and bricking default W4A8 workers after sleep.
  2. `CaMemAllocator.sleep(level=1)` performs raw device-to-host byte backup via
     `acl.rt.memcpy` and restores exact FRACTAL_NZ bytes back to the same VA on
     `wake_up()`, never overwriting weights in ND format. Blocking pure-inference
     `level=1` sleep/wake is an over-broad RL guard (which only applies to RL
     weight mutation: `level=2`, `discard("weights")`, or `_start_weight_update`).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable


@dataclass(frozen=True)
class SleepDecision:
    allowed: bool
    reason: str
    preserve_nz_raw_bytes: bool = False


def evaluate_nz_sleep_preflight(
    *,
    level: int,
    weight_nz_mode: int,
    rl_enabled: bool,
    allow_inference_level1_nz: bool = True,
) -> SleepDecision:
    """Fail-Before-Release gate evaluated BEFORE `sleep()` unmaps any HBM."""
    if not weight_nz_mode:
        return SleepDecision(True, "NZ_DISABLED_ALL_LEVELS_ALLOWED", preserve_nz_raw_bytes=False)
    if level == 1 and not rl_enabled and allow_inference_level1_nz:
        return SleepDecision(True, "INFERENCE_LEVEL1_RAW_BYTE_NZ_SAFE", preserve_nz_raw_bytes=True)
    return SleepDecision(
        False,
        f"NZ_SLEEP_REJECTED_BEFORE_RELEASE: level={level}, rl_enabled={rl_enabled}, "
        f"weight_nz_mode={weight_nz_mode} cannot wake safely; aborting before HBM unmap.",
        preserve_nz_raw_bytes=False,
    )


def evaluate_nz_wakeup_gate(
    *,
    tags: Iterable[str] | None,
    last_sleep_level: int | None,
    weight_nz_mode: int,
    rl_enabled: bool,
    allow_inference_level1_nz: bool = True,
) -> SleepDecision:
    """Gate evaluated in `wake_up(tags)` matching `evaluate_nz_sleep_preflight`."""
    tag_set = set(tags) if tags is not None else None
    wake_weights = tag_set is None or "weights" in tag_set
    if not wake_weights or not weight_nz_mode:
        return SleepDecision(True, "NO_WEIGHT_WAKE_OR_NZ_OFF", preserve_nz_raw_bytes=False)
    if last_sleep_level == 1 and not rl_enabled and allow_inference_level1_nz:
        return SleepDecision(True, "INFERENCE_LEVEL1_RAW_BYTE_NZ_WAKE_ALLOWED", preserve_nz_raw_bytes=True)
    return SleepDecision(
        False,
        f"NZ_WAKE_REJECTED: weight_nz_mode={weight_nz_mode}, last_sleep_level={last_sleep_level}, "
        f"rl_enabled={rl_enabled} requires weight_nz_mode=0 or rl_config.enabled=true.",
        preserve_nz_raw_bytes=False,
    )
