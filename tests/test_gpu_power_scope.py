# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unit tests for GPU power-sampling scope reporting (zero-GPU, stubbed nvidia-smi).

Guards the invariant behind the A3/A5 efficiency caveat: the tok/MW denominator must be
traceable to the exact GPUs sampled, otherwise cross-hardware efficiency is not comparable.
"""
from __future__ import annotations

import importlib.util
import sys
import time
import types
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]

# `gpu_fair_sweep` imports aiohttp lazily inside main(); stub it so importing the module
# never requires the real dependency in a zero-GPU unit-test environment.
sys.modules.setdefault("aiohttp", types.ModuleType("aiohttp"))


def _load_module():
    spec = importlib.util.spec_from_file_location(
        "gpu_fair_sweep_under_test", REPO_ROOT / "infer_rsi" / "bench" / "gpu_fair_sweep.py"
    )
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class TestPowerSamplerScope(unittest.TestCase):
    def setUp(self) -> None:
        self.mod = _load_module()
        self._orig = self.mod.subprocess.check_output
        self.mod.subprocess.check_output = lambda *a, **k: "0, 100.0\n1, 150.0\n2, 200.0\n3, 250.0\n"

    def tearDown(self) -> None:
        self.mod.subprocess.check_output = self._orig

    def _sample(self, indices):
        p = self.mod.PowerSampler(indices)
        p.start()
        time.sleep(1.3)
        return p.stop_summary()

    def test_restricted_indices_only_sum_selected_gpus(self) -> None:
        s = self._sample({0, 1})
        self.assertEqual(s["sampled_gpu_count"], 2)
        self.assertEqual(s["gpu_indices"], [0, 1])
        self.assertAlmostEqual(s["avg_w"], 250.0, places=6)

    def test_unrestricted_sums_all_visible_gpus(self) -> None:
        s = self._sample(None)
        self.assertEqual(s["sampled_gpu_count"], 4)
        self.assertAlmostEqual(s["avg_w"], 700.0, places=6)

    def test_scope_fields_always_present(self) -> None:
        for indices in ({0}, {0, 1, 2, 3}, None):
            s = self._sample(indices)
            self.assertIn("sampled_gpu_count", s)
            self.assertIn("gpu_indices", s)

    def test_empty_summary_still_reports_scope(self) -> None:
        self.mod.subprocess.check_output = lambda *a, **k: ""
        s = self._sample({0})
        self.assertEqual(s["sampled_gpu_count"], 0)
        self.assertEqual(s["gpu_indices"], [])

    def test_malformed_output_is_ignored(self) -> None:
        self.mod.subprocess.check_output = lambda *a, **k: "N/A\n,\n0, 120.0\n"
        s = self._sample(None)
        self.assertEqual(s["gpu_indices"], [0])
        self.assertAlmostEqual(s["avg_w"], 120.0, places=6)


if __name__ == "__main__":
    unittest.main()
