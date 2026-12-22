# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Host-isolated Pareto dashboard summary builder for InferenceX+ reporting."""

from __future__ import annotations

from collections import defaultdict
from typing import Any

from ascend_vllm.devtools.bench.schema import BenchArmMetrics


def build_dashboard_summary(arms: list[BenchArmMetrics]) -> dict[str, Any]:
    """Group benchmark arms strictly by ``host_profile`` and rank winners per concurrency."""
    by_host: dict[str, dict[int, list[BenchArmMetrics]]] = defaultdict(lambda: defaultdict(list))
    for arm in arms:
        if arm.errors == 0:
            by_host[arm.host_profile][arm.concurrency].append(arm)

    hosts_out: dict[str, Any] = {}
    for hp in sorted(by_host):
        tiers: list[dict[str, Any]] = []
        for c in sorted(by_host[hp]):
            ranked = sorted(by_host[hp][c], key=lambda a: a.tok_s_per_die, reverse=True)
            tiers.append(
                {
                    "concurrency": c,
                    "winner": ranked[0].to_dict(),
                    "candidates": [a.to_dict() for a in ranked],
                }
            )
        hosts_out[hp] = {"host_profile": hp, "tiers": tiers}
    return {"host_isolation": "strict", "hosts": hosts_out}
