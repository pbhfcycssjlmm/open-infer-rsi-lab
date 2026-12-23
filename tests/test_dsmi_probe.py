# SPDX-License-Identifier: Apache-2.0
"""Unit tests for fast read-only Ascend DSMI probe classification and cluster priority sorting."""
from __future__ import annotations

import unittest

from infer_rsi.ops.dsmi_probe import classify_die_state, sort_cluster_nodes


class TestDsmiProbe(unittest.TestCase):
    def test_classify_die_state_950dt_thresholds(self) -> None:
        # 950DT idle baseline (~4,522 MiB, 0% aicore, health=0) -> idle
        self.assertEqual(classify_die_state(4522, 0, 0), "idle")
        # Resident service holding HBM (>6 GiB) with 0% compute -> resident (NOT idle!)
        self.assertEqual(classify_die_state(88092, 0, 0), "resident")
        # Active compute -> active
        self.assertEqual(classify_die_state(88092, 95, 0), "active")
        # Unhealthy die -> unhealthy regardless of low HBM
        self.assertEqual(classify_die_state(0, 0, 2), "unhealthy")

    def test_sort_priority_then_idle_respects_group_tiers(self) -> None:
        nodes = [
            {"id": 17, "priority": 2, "online": True, "num_dies": 8, "free_count": 8},   # P2 full idle
            {"id": 27, "priority": 1, "online": True, "num_dies": 8, "free_count": 8},   # P1 full idle
            {"id": 25, "priority": 0, "online": True, "num_dies": 8, "free_count": 4},   # P0 partial idle
            {"id": 26, "priority": 0, "online": True, "num_dies": 8, "free_count": 0},   # P0 busy
            {"id": 1, "priority": 3, "online": False, "num_dies": 8, "free_count": 0},   # P3 offline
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


if __name__ == "__main__":
    unittest.main()
