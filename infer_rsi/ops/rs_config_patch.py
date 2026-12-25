#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Shared RouteServer YAML configuration patcher for registered A5/A3 runners."""
from __future__ import annotations

import pathlib
import re
import sys

_SCHEDULER_PRESETS: dict[str, str] = {
    "apc_abc6": (
        "  schedulers:\n"
        "    - instance-role: encode\n"
        "      scheduler-name: least-total-load\n"
        "    - instance-role: prefill\n"
        "      scheduler-name: apc\n"
        "    - instance-role: decode\n"
        "      scheduler-name: abc6\n"
        "  remote-schedule:"
    ),
    "sr_bring_v6_tight": (
        "  schedulers:\n"
        "    - instance-role: encode\n"
        "      scheduler-name: least-total-load\n"
        "    - instance-role: prefill\n"
        "      scheduler-name: sr-bring\n"
        "      params:\n"
        "        max-slack: 2\n"
        "        backup-depth: 3\n"
        "        max-token-slack: 20000\n"
        "        short-prompt-max-load: 24000\n"
        "        express-lane-ratio: 0.35\n"
        "        express-overflow-load: 96000\n"
        "    - instance-role: decode\n"
        "      scheduler-name: sr-bring\n"
        "      params:\n"
        "        max-slack: 2\n"
        "        backup-depth: 2\n"
        "  remote-schedule:"
    ),
    "sr_bring_a3_tuned": (
        "  schedulers:\n"
        "    - instance-role: encode\n"
        "      scheduler-name: least-total-load\n"
        "    - instance-role: prefill\n"
        "      scheduler-name: sr-bring\n"
        "      params:\n"
        "        max-slack: 2\n"
        "        backup-depth: 2\n"
        "        max-token-slack: 8192\n"
        "        short-prompt-max-load: 8192\n"
        "        express-lane-ratio: 0.20\n"
        "        express-overflow-load: 24000\n"
        "    - instance-role: decode\n"
        "      scheduler-name: sr-bring\n"
        "      params:\n"
        "        max-slack: 2\n"
        "        backup-depth: 2\n"
        "  remote-schedule:"
    ),
    "sr_bring_v6_pfix": (
        "  schedulers:\n"
        "    - instance-role: encode\n"
        "      scheduler-name: least-total-load\n"
        "    - instance-role: prefill\n"
        "      scheduler-name: sr-bring\n"
        "      params:\n"
        "        max-slack: 4\n"
        "        backup-depth: 2\n"
        "        max-token-slack: 180000\n"
        "        auto-fanout-concentration: 0.40\n"
        "        auto-fanout-disarm: 0.25\n"
        "        short-prompt-max-load: 0\n"
        "        express-lane-ratio: 0.0\n"
        "        express-overflow-load: 0\n"
        "    - instance-role: decode\n"
        "      scheduler-name: abc6\n"
        "  remote-schedule:"
    ),
    "sr_bring_v6_no_express": (
        "  schedulers:\n"
        "    - instance-role: encode\n"
        "      scheduler-name: least-total-load\n"
        "    - instance-role: prefill\n"
        "      scheduler-name: sr-bring\n"
        "      params:\n"
        "        max-slack: 4\n"
        "        backup-depth: 2\n"
        "        max-token-slack: 30000\n"
        "        short-prompt-max-load: 0\n"
        "        express-lane-ratio: 0.0\n"
        "        express-overflow-load: 0\n"
        "    - instance-role: decode\n"
        "      scheduler-name: sr-bring\n"
        "      params:\n"
        "        max-slack: 4\n"
        "        backup-depth: 2\n"
        "  remote-schedule:"
    ),
    "sr_bring_v6_adaptive": (
        "  schedulers:\n"
        "    - instance-role: encode\n"
        "      scheduler-name: least-total-load\n"
        "    - instance-role: prefill\n"
        "      scheduler-name: sr-bring\n"
        "      params:\n"
        "        max-slack: 4\n"
        "        backup-depth: 2\n"
        "        max-token-slack: 30000\n"
        "        short-prompt-max-load: 32000\n"
        "        express-lane-ratio: 0.20\n"
        "        express-overflow-load: 32000\n"
        "    - instance-role: decode\n"
        "      scheduler-name: sr-bring\n"
        "      params:\n"
        "        max-slack: 4\n"
        "        backup-depth: 2\n"
        "  remote-schedule:"
    ),
    "sr_bring_v6": (
        "  schedulers:\n"
        "    - instance-role: encode\n"
        "      scheduler-name: least-total-load\n"
        "    - instance-role: prefill\n"
        "      scheduler-name: sr-bring\n"
        "      params:\n"
        "        max-slack: 4\n"
        "        backup-depth: 2\n"
        "        max-token-slack: 30000\n"
        "        short-prompt-max-load: 32000\n"
        "        express-lane-ratio: 0.40\n"
        "        express-overflow-load: 120000\n"
        "    - instance-role: decode\n"
        "      scheduler-name: sr-bring\n"
        "      params:\n"
        "        max-slack: 4\n"
        "        backup-depth: 2\n"
        "  remote-schedule:"
    ),
}


def patch_routeserver_config(rs_root: str | pathlib.Path, rs_mode: str) -> None:
    """Patch generated RouteServer YAML templates for vLLM-Ascend PD serving."""
    root = pathlib.Path(rs_root)
    p = root / "config/pipelines/pd_separate.yaml"
    p.write_text(
        p.read_text(encoding="utf-8")
        .replace("- prefill_prepare_request\n", "- prefill_prepare_request\n          - vllm_ascend_prepare_request\n", 1)
        .replace("type: default_fail", "type: vllm_ascend_fail"),
        encoding="utf-8",
    )
    m = root / "config/metrics_config_vllm_0.11.0.yaml"
    m.write_text(m.read_text(encoding="utf-8").replace("collect_from_uniq_ip: true", "collect_from_uniq_ip: false"), encoding="utf-8")

    c = root / "config/route-server.yaml"
    t = c.read_text(encoding="utf-8")
    for pat in (
        r"(remote-schedule:\n\s+enabled:\s*)true",
        r"(fake-request:\n\s+enable:\s*)true",
        r"(enable-trace-token-log:\s*)true",
    ):
        t = re.sub(pat, r"\1false", t)
    t = re.sub(r"(level:\s*)info", r"\1warn", t)
    sched = _SCHEDULER_PRESETS.get(rs_mode, _SCHEDULER_PRESETS["sr_bring_v6"])
    t, n = re.subn(r"  schedulers:\n.*?\n  remote-schedule:", sched, t, flags=re.S)
    if n != 1:
        raise ValueError(f"Expected 1 schedulers block in {c}, matched {n}")
    c.write_text(t, encoding="utf-8")


if __name__ == "__main__":
    if len(sys.argv) < 3:
        raise SystemExit("Usage: python3 -m infer_rsi.ops.rs_config_patch <rs_root> <rs_mode>")
    patch_routeserver_config(sys.argv[1], sys.argv[2])
