# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unit tests for GPU power-sampling scope reporting (zero-GPU, stubbed nvidia-smi).

Guards the invariant behind the A3/A5 efficiency caveat: the tok/MW denominator must be
traceable to the exact GPUs sampled, otherwise cross-hardware efficiency is not comparable.
"""
from __future__ import annotations

import importlib.util
import time
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]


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

    def test_legacy_cli_delegates_to_cc_fair_sweep_gpu_power_source(self) -> None:
        captured: list[list[str]] = []
        orig_main = self.mod.cc_fair_sweep.main
        self.mod.cc_fair_sweep.main = lambda argv: (captured.append(list(argv)) or 0)
        try:
            rc = self.mod._cli_impl([
                "--rs-url", "http://127.0.0.1:8000",
                "--arm", "h800_arm",
                "--gpu-indices", "0,1",
                "--mm-warmup-per-prefill", "2",
                "--hw-profile", "nvidia_h800_141g_8die",
                "--image-tag", "vllm-test",
                "--topology", "8x1_dp",
                "--out", "/tmp/gpu_sweep_test.json",
            ])
        finally:
            self.mod.cc_fair_sweep.main = orig_main
        self.assertEqual(rc, 0)
        self.assertEqual(len(captured), 1)
        fwd = captured[0]
        self.assertIn("--power-source", fwd)
        self.assertEqual(fwd[fwd.index("--power-source") + 1], "gpu")
        self.assertEqual(fwd[fwd.index("--script-id") + 1], "gpu_fair_sweep")
        self.assertEqual(fwd[fwd.index("--url") + 1], "http://127.0.0.1:8000")
        self.assertEqual(fwd[fwd.index("--dev-ids") + 1], "0,1")
        self.assertNotIn("--mm-warmup-per-prefill", fwd)


if __name__ == "__main__":
    unittest.main()
