# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Zero-card unit tests for multi-platform device_boot_guard."""
from __future__ import annotations

import unittest

from infer_rsi.ops.device_boot_guard import (
    check_host_ram_for_parallel_boot,
    resolve_visible_device_env,
    validate_boot_plan,
    verify_single_engine_per_device,
)


class TestDeviceBootGuard(unittest.TestCase):
    def test_nvidia_rejects_ascend_env_var(self) -> None:
        res = resolve_visible_device_env(
            "nvidia", "0,1,2,3", env={"ASCEND_RT_VISIBLE_DEVICES": "0"}
        )
        self.assertFalse(res["ok"])
        self.assertEqual(res["code"], "FOREIGN_DEVICE_ENV_SET")

    def test_ascend_rejects_cuda_env_var(self) -> None:
        res = resolve_visible_device_env(
            "ascend", "0,1", env={"CUDA_VISIBLE_DEVICES": "0"}
        )
        self.assertFalse(res["ok"])
        self.assertEqual(res["code"], "FOREIGN_DEVICE_ENV_SET")

    def test_clean_nvidia_and_ascend_bindings(self) -> None:
        nv = resolve_visible_device_env("nvidia", "0, 1", env={})
        self.assertTrue(nv["ok"])
        self.assertEqual(nv["export_line"], "export CUDA_VISIBLE_DEVICES=0,1")
        asc = resolve_visible_device_env("ascend", "4,5,6,7", env={})
        self.assertTrue(asc["ok"])
        self.assertEqual(asc["export_line"], "export ASCEND_RT_VISIBLE_DEVICES=4,5,6,7")

    def test_host_ram_forces_serial_on_page_cache_thrash(self) -> None:
        # Mirrors real incident: 4 x 56 GiB weights on 80 GiB available RAM.
        res = check_host_ram_for_parallel_boot(80.0, 56.0, requested_parallel_boots=4)
        self.assertFalse(res["ok"])
        self.assertEqual(res["verdict"], "FORCE_SERIAL_BOOT")
        self.assertEqual(res["recommended_max_parallel_boots"], 1)
        self.assertTrue(res["serial_boot_required"])

    def test_host_ram_aborts_when_below_single_model(self) -> None:
        res = check_host_ram_for_parallel_boot(8.5, 56.0, requested_parallel_boots=1)
        self.assertFalse(res["ok"])
        self.assertEqual(res["verdict"], "ABORT_LOW_RAM")

    def test_host_ram_passes_when_sufficient(self) -> None:
        res = check_host_ram_for_parallel_boot(260.0, 56.0, requested_parallel_boots=4)
        self.assertTrue(res["ok"])
        self.assertEqual(res["verdict"], "PARALLEL_BOOT_OK")

    def test_single_engine_per_device_catches_gpu0_piling(self) -> None:
        res = verify_single_engine_per_device(
            {"0": [101, 102, 103, 104], "1": [], "2": [], "3": []},
            expected_devices=["0", "1", "2", "3"],
        )
        self.assertFalse(res["ok"])
        self.assertIn("0", res["piled_devices"])
        self.assertEqual(res["missing_devices"], ["1", "2", "3"])

    def test_validate_boot_plan_combined_pass(self) -> None:
        res = validate_boot_plan(
            platform="nvidia",
            device_ids="0",
            avail_ram_gib=120.0,
            model_weight_gib=56.0,
            requested_parallel_boots=1,
            env={},
        )
        self.assertTrue(res["ok"])
        self.assertEqual(res["verdict"], "BOOT_PLAN_OK")


if __name__ == "__main__":
    unittest.main()
