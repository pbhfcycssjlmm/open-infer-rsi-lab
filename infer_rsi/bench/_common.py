# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Shared bench primitives (single source of truth for percentile and NPU power sampling).

Before this module the repo carried four percentile helpers with three different
rounding rules (`floor`, `ceil-1`, unrounded), so the same latency sample could yield
different P95 values depending on which bench produced it. The canonical rule is the
one frozen in CC-Bench v1.1 (`commercial_composite`): nearest-rank with `floor`, i.e.
index `min(n-1, floor(q*n))`.

Known remaining divergence (intentionally NOT changed): `bench.runner._pctl` and
`bench.v2._pctl` use `ceil-1`. They are module-private (never imported elsewhere) and
feed the historical `infer-rsi bench run` / `bench v2` outputs; switching them would
silently move those numbers. Do not copy them into new code - import this module.
"""
from __future__ import annotations

import subprocess
import threading
from decimal import Decimal
from typing import Any


def percentile(vals: "list[float] | list[int]", q: float, *, ndigits: int = 2) -> float | None:
    """Nearest-rank percentile (`floor` rule). Returns None for an empty sample.

    Decimal(str(q)) preserves the intended boundary (e.g. 0.29 * 200 == 58),
    avoiding a binary-float product that can truncate one rank too low.
    """
    if not 0.0 <= q <= 1.0:
        raise ValueError(f"q must be within [0, 1], got {q!r}")
    if not vals:
        return None
    s = sorted(vals)
    rank = int(Decimal(len(s)) * Decimal(str(q)))
    v = s[min(len(s) - 1, rank)]
    return round(float(v), ndigits)


def percentile_or_zero(vals: "list[float] | list[int]", q: float, *, ndigits: int = 2) -> float:
    """Same rule as `percentile` but returns 0.0 for an empty sample (report-friendly)."""
    p = percentile(vals, q, ndigits=ndigits)
    return 0.0 if p is None else p


def sample_npu_power(
    stop: threading.Event,
    samples: list[float],
    chip_tag: str,
    npu_ids: "set[int] | None",
) -> None:
    """1 s `npu-smi` aggregate power sampler. Sums only the dies in `npu_ids` when given.

    The caller must record which dies were sampled: `npu_ids=None` means "every die
    visible to npu-smi", which is only comparable across runs when both sides run on
    the same number of dies.
    """
    while not stop.is_set():
        try:
            out = subprocess.check_output(["npu-smi", "info"], text=True, timeout=4)
            tot = 0.0
            for line in out.splitlines():
                if chip_tag not in line:
                    continue
                cols = [x.strip() for x in line.split("|") if x.strip()]
                if len(cols) < 3:
                    continue
                nid = int(cols[0].split()[0])
                if npu_ids is not None and nid not in npu_ids:
                    continue
                ok_idx = next((i for i, c in enumerate(cols) if c in ("OK", "Alarm", "Warning")), -1)
                if ok_idx >= 0 and ok_idx + 1 < len(cols):
                    w_tok = cols[ok_idx + 1].split()[0]
                    if w_tok != "-":
                        tot += float(w_tok)
            if tot > 0:
                samples.append(tot)
        except Exception:
            pass
        stop.wait(1.0)


__all__: tuple[str, ...] = ("percentile", "percentile_or_zero", "sample_npu_power")
_ = Any  # keep typing import meaningful for optional annotations
