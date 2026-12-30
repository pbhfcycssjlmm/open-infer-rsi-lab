# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Finite-population time-uniform betting confidence sequences (zero-NPU).

Prior Art & Attribution (Apache-2.0):
- Adapted from the pure-stdlib finite-population betting martingale design in
  ``InferMatrixLab/InferRSI`` (``src/inferrsi/benchmark/confidence_sequence.py``),
  grounded in Waudby-Smith & Ramdas (2020), "Confidence sequences for sampling
  without replacement" (https://arxiv.org/abs/2006.04347).

Use this module to evaluate partial or full MME / benchmark streams without
optional-stopping p-hacking or floating-point rounding over-rejection.
"""

from __future__ import annotations

from decimal import ROUND_FLOOR, Decimal, localcontext
from fractions import Fraction
from typing import Any, Sequence


def to_exact_rational(value: int | float | str | Fraction) -> Fraction:
    """Convert a finite numeric observation to an exact ``Fraction``."""
    if isinstance(value, bool):
        return Fraction(1 if value else 0)
    if isinstance(value, Fraction):
        return value
    return Fraction(str(value))


class FiniteBettingCS:
    """Time-uniform betting confidence sequence for sampling without replacement.

    Processes a fixed random-order prefix of ``N`` bounded values in ``[0, 1]``.
    Exact rational betting factors and downward-rounded 50-digit ``Decimal``
    capital products guarantee conservative outer bounds (finite precision may
    widen the interval, never falsely reject a valid null).
    """

    def __init__(self, population_size: int, alpha: float | str | Fraction = "0.01") -> None:
        self.alpha = to_exact_rational(alpha)
        if type(population_size) is not int or population_size < 1 or not (0 < self.alpha < 1):
            raise ValueError("population_size must be a positive int and alpha must lie in (0, 1)")
        self.size = population_size
        self.values: list[Fraction] = []
        self.total = Fraction(0)
        self.lower = Fraction(0)
        self.upper = Fraction(1)

    def append(self, value: int | float | str | bool | Fraction) -> None:
        val = to_exact_rational(value)
        if not (0 <= val <= 1) or len(self.values) >= self.size:
            raise ValueError("Observation outside [0, 1] or exceeds frozen population size")
        self.values.append(val)
        self.total += val

    def _crossed(self, mean: Fraction, positive: bool) -> bool:
        past = Fraction(0)
        with localcontext() as ctx:
            ctx.prec = 50
            ctx.rounding = ROUND_FLOOR
            capital = Decimal(1)
            for idx, val in enumerate(self.values):
                cond = (self.size * mean - past) / (self.size - idx)
                denom = cond if positive else (1 - cond)
                bet = min(Fraction(4), Fraction(1, 2) / denom) if denom else Fraction(4)
                inc = (val - cond) if positive else (cond - val)
                factor = 1 + bet * inc
                if factor < 0 or not (0 <= cond <= 1):
                    raise ValueError("Infeasible finite-population null mean")
                capital *= Decimal(factor.numerator) / Decimal(factor.denominator)
                past += val
            return Fraction(capital) > 2 / self.alpha

    def interval(self) -> tuple[Fraction, Fraction]:
        """Return exact conservative outer endpoints ``(lo, hi)`` for the population mean."""
        n = len(self.values)
        lo = max(self.lower, self.total / self.size)
        hi = min(self.upper, (self.total + self.size - n) / self.size)
        if lo > hi:
            raise ValueError("Empty confidence sequence; retain INCONCLUSIVE evidence")
        if 0 < n < self.size:
            if self._crossed(hi, True):
                raise ValueError("Empty confidence sequence; retain INCONCLUSIVE evidence")
            left, right = lo, hi
            for _ in range(36):
                mid = (left + right) / 2
                if self._crossed(mid, True):
                    left = mid
                else:
                    right = mid
            lo = left
            if self._crossed(lo, False):
                raise ValueError("Empty confidence sequence; retain INCONCLUSIVE evidence")
            left, right = lo, hi
            for _ in range(36):
                mid = (left + right) / 2
                if self._crossed(mid, False):
                    right = mid
                else:
                    left = mid
            hi = right
        self.lower, self.upper = lo, hi
        return lo, hi


def evaluate_sequential_agreement(
    observations: Sequence[bool | int | float],
    *,
    population_size: int,
    alpha: float = 0.01,
    floor_rate: float = 0.90,
) -> dict[str, Any]:
    """Compute anytime-valid bounds on finite-population agreement/accuracy rate."""
    cs = FiniteBettingCS(population_size=population_size, alpha=str(alpha))
    for obs in observations:
        cs.append(obs)
    lo, hi = cs.interval()
    n = len(observations)
    emp = float(cs.total / n) if n else 0.0
    lo_f, hi_f = float(lo), float(hi)
    if lo_f >= floor_rate:
        decision = "PASS"
    elif hi_f < floor_rate:
        decision = "FAIL"
    else:
        decision = "INCONCLUSIVE"
    return {
        "observed": n,
        "population_size": population_size,
        "alpha": alpha,
        "floor_rate": floor_rate,
        "empirical_rate": round(emp, 6),
        "lower_bound": round(lo_f, 6),
        "upper_bound": round(hi_f, 6),
        "decision": decision,
    }
