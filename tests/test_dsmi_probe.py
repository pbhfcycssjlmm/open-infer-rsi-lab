# SPDX-License-Identifier: Apache-2.0
"""Unit tests for unified Ascend NPU telemetry probe (DSMI + DCMI + npu-smi) and CLI."""
from __future__ import annotations

from contextlib import redirect_stdout
import io
import json
import unittest
from unittest.mock import patch

from infer_rsi.cli import main as cli_main
from infer_rsi.hardware.npu_telemetry import (
    classify_die_state,
    probe_npus,
    sort_cluster_nodes,
)


class TestNpuTelemetryProbe(unittest.TestCase):
    def test_classify_die_state_950dt_thresholds(self) -> None:
        self.assertEqual(classify_die_state(4522, 0, 0), "idle")
        self.assertEqual(classify_die_state(88092, 0, 0), "resident")
        self.assertEqual(classify_die_state(88092, 95, 0), "active")
        self.assertEqual(classify_die_state(0, 0, 2), "unhealthy")

    def test_sort_priority_then_idle_respects_group_tiers(self) -> None:
        nodes = [
            {"id": 17, "priority": 2, "online": True, "num_dies": 8, "free_count": 8},
            {"id": 27, "priority": 1, "online": True, "num_dies": 8, "free_count": 8},
            {"id": 25, "priority": 0, "online": True, "num_dies": 8, "free_count": 4},
            {"id": 26, "priority": 0, "online": True, "num_dies": 8, "free_count": 0},
            {"id": 1, "priority": 3, "online": False, "num_dies": 8, "free_count": 0},
        ]
        ordered = sort_cluster_nodes(nodes, mode="priority_then_idle")
        self.assertEqual([n["id"] for n in ordered], [25, 27, 17, 26, 1])

    def test_sort_idle_then_priority_picks_most_free_first(self) -> None:
        nodes = [
            {"id": 25, "priority": 0, "online": True, "num_dies": 8, "free_count": 4},
            {"id": 17, "priority": 2, "online": True, "num_dies": 8, "free_count": 8},
            {"id": 27, "priority": 1, "online": True, "num_dies": 8, "free_count": 8},
        ]
        ordered = sort_cluster_nodes(nodes, mode="idle_then_priority")
        self.assertEqual([n["id"] for n in ordered], [27, 17, 25])

    def test_unified_probe_fallback_and_cli_npu_probe(self) -> None:
        fake_dcmi = {
            0: {"aicore_pct": 0.0, "hbm_used_mb": 4200.0, "hbm_total_mb": 65536.0, "power_w": 85.0, "temp_c": 42.0},
            1: {"aicore_pct": 64.0, "hbm_used_mb": 58000.0, "hbm_total_mb": 65536.0, "power_w": 195.0, "temp_c": 51.0},
        }
        with patch(
            "infer_rsi.hardware.npu_telemetry.probe_dsmi_local_npus",
            side_effect=RuntimeError("no dsmi"),
        ), patch(
            "infer_rsi.hardware.npu_telemetry.collect_dcmi_live",
            return_value=fake_dcmi,
        ):
            rep = probe_npus(backend="auto", include_power=True)
            self.assertTrue(rep["ok"])
            self.assertEqual(rep["backend"], "dcmi")
            self.assertEqual(rep["num_dies"], 2)
            self.assertEqual(rep["free_dies"], [0])
            self.assertAlmostEqual(rep["total_power_w"], 280.0, places=1)

            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = cli_main(["ops", "npu-probe", "--backend", "auto", "--power", "--json"])
            self.assertEqual(rc, 0)
            cli_data = json.loads(buf.getvalue())
            self.assertEqual(cli_data["backend"], "dcmi")
            self.assertEqual(cli_data["free_count"], 1)

            buf_text = io.StringIO()
            with redirect_stdout(buf_text):
                rc_t = cli_main(["ops", "npu-probe", "--backend", "dcmi", "--power"])
            self.assertEqual(rc_t, 0)
            self.assertIn("[NPU-PROBE OK]", buf_text.getvalue())

            buf_dsmi_err = io.StringIO()
            with redirect_stdout(buf_dsmi_err):
                rc_err = cli_main(["ops", "npu-probe", "--backend", "dsmi", "--json"])
            self.assertEqual(rc_err, 2)
            self.assertFalse(json.loads(buf_dsmi_err.getvalue())["ok"])


if __name__ == "__main__":
    unittest.main()
