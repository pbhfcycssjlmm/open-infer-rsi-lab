# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unit tests for shared bench primitives (zero-NPU, stubbed npu-smi)."""
from __future__ import annotations

import random
import unittest
from pathlib import Path

from infer_rsi.bench._common import percentile, percentile_or_zero, sample_npu_power


class TestPercentile(unittest.TestCase):
    def test_empty_returns_none_or_zero(self) -> None:
        self.assertIsNone(percentile([], 0.95))
        self.assertEqual(percentile_or_zero([], 0.95), 0.0)

    def test_single_element(self) -> None:
        self.assertEqual(percentile([7.0], 0.95), 7.0)
        self.assertEqual(percentile([7.0], 0.0), 7.0)

    def test_unsorted_input_is_sorted(self) -> None:
        self.assertEqual(percentile([4.0, 1.0, 3.0, 2.0], 0.5), 3.0)

    def test_uses_floor_nearest_rank(self) -> None:
        # n=200, q=0.95 -> index floor(190) = 190 (the ceil-1 rule would give 189)
        vals = list(range(200))
        self.assertEqual(percentile(vals, 0.95), 190.0)

    def test_q_one_clamps_to_max(self) -> None:
        self.assertEqual(percentile([1.0, 2.0, 3.0], 1.0), 3.0)

    def test_matches_frozen_cc_bench_rule_on_random_samples(self) -> None:
        import math

        def legacy(v, q):
            if not v:
                return 0.0
            s = sorted(v)
            return s[min(len(s) - 1, int(math.floor(len(s) * q)))]

        rng = random.Random(7)
        for n in (0, 1, 2, 7, 20, 160, 240, 1000):
            for _ in range(40):
                v = [rng.uniform(1, 5000) for _ in range(n)]
                self.assertEqual(round(percentile(v, 0.95) or 0.0, 2), round(legacy(v, 0.95), 2))

    def test_integer_samples_return_float(self) -> None:
        self.assertIsInstance(percentile([1, 2, 3], 0.5), float)

    def test_decimal_boundary_does_not_lose_rank(self) -> None:
        self.assertEqual(percentile(list(range(200)), 0.29, ndigits=0), 58.0)

    def test_quantile_outside_unit_interval_is_rejected(self) -> None:
        for q in (-0.01, 1.01):
            with self.assertRaises(ValueError):
                percentile([1.0, 2.0], q)


class TestSampleNpuPower(unittest.TestCase):
    def test_filters_to_requested_die_ids(self) -> None:
        import threading
        import time

        import infer_rsi.bench._common as c

        orig = c.subprocess.check_output
        c.subprocess.check_output = lambda *a, **k: (
            "| 0 | Ascend950DT | OK | 500 |\n| 1 | Ascend950DT | OK | 510 |\n"
            "| 2 | Ascend950DT | OK | 520 |\n"
        )
        try:
            stop = threading.Event()
            out: list[float] = []
            t = threading.Thread(target=sample_npu_power, args=(stop, out, "Ascend950DT", {0, 1}), daemon=True)
            t.start()
            time.sleep(1.3)
            stop.set()
            t.join(timeout=2)
        finally:
            c.subprocess.check_output = orig
        self.assertTrue(out)
        self.assertTrue(all(abs(x - 1010.0) < 1e-6 for x in out), out)

    def test_unrelated_chip_lines_are_skipped(self) -> None:
        import threading
        import time

        import infer_rsi.bench._common as c

        orig = c.subprocess.check_output
        c.subprocess.check_output = lambda *a, **k: "| 0 | SomeOtherChip | OK | 500 |\n"
        try:
            stop = threading.Event()
            out: list[float] = []
            t = threading.Thread(target=sample_npu_power, args=(stop, out, "Ascend950DT", None), daemon=True)
            t.start()
            time.sleep(1.3)
            stop.set()
            t.join(timeout=2)
        finally:
            c.subprocess.check_output = orig
        self.assertEqual(out, [])


if __name__ == "__main__":
    unittest.main()
