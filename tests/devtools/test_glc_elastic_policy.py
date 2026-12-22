# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Red-Green unit tests for Track G-LC Phase 4A elastic sleep/wake & role-shift policy."""

from __future__ import annotations

import unittest

from ascend_vllm.devtools.graph_lifecycle.elastic_policy import (
    StandbyWorker,
    plan_elastic_transition,
    recommend_pd_topology,
    schedule_topology_aware_wake_waves,
)


def _sample_stats(n_p: int = 4, n_d: int = 4, d_active: list[int] | None = None, state: str = "live") -> dict:
    d_active = d_active if d_active is not None else [10] * n_d
    return {
        "prefillers": [
            {"slot_id": i, "slot_epoch": 1, "state": state, "host": "127.0.0.1", "port": 21000 + i, "active_reqs": 2}
            for i in range(n_p)
        ],
        "decoders": [
            {"slot_id": i, "slot_epoch": 1, "state": state, "host": "127.0.0.1", "port": 21700 + i, "active_reqs": d_active[i]}
            for i in range(n_d)
        ],
    }


class TestElasticPolicy(unittest.TestCase):
    def test_recommend_pd_topology_matches_2d_phase_law(self) -> None:
        self.assertEqual(recommend_pd_topology(8, apc_hit_rate=0.0, avg_l_out=256)[:2], (6, 2))
        self.assertEqual(recommend_pd_topology(8, apc_hit_rate=0.80, avg_l_out=256)[:2], (5, 3))
        self.assertEqual(recommend_pd_topology(8, apc_hit_rate=0.97, avg_l_out=256)[:2], (4, 4))
        # Left-shift: long output flips even 0% cold to balanced 1:1
        self.assertEqual(recommend_pd_topology(8, apc_hit_rate=0.0, avg_l_out=1024)[:2], (4, 4))
        self.assertEqual(recommend_pd_topology(16, apc_hit_rate=0.95, avg_l_out=256)[:2], (8, 8))

    def test_short_burst_wakes_sleeping_standby_instead_of_holding(self) -> None:
        # Cold boot (300s) would skip a 15s burst, but ~3s level=1 wake rescues it!
        plan = plan_elastic_transition(
            stats=_sample_stats(4, 3),
            forecast={"scale_decision": "HOLD_BURST_DRAINS_BEFORE_BOOT", "est_drain_ms": 15_000.0, "boot_time_ms": 300_000.0, "queue_pressure": 0.90, "recommended_d_pods": 3},
            standby_workers=[StandbyWorker(role="decode", host="127.0.0.1", port=21703, level=1)],
        )
        self.assertEqual(plan.action, "WAKE_STANDBY")
        self.assertEqual(plan.target_port, 21703)
        self.assertLessEqual(plan.estimated_transition_ms, 5_000.0)

    def test_scale_out_without_standby_falls_back_to_cold_pod(self) -> None:
        plan = plan_elastic_transition(
            stats=_sample_stats(4, 4),
            forecast={"scale_decision": "SCALE_OUT", "est_drain_ms": 400_000.0, "boot_time_ms": 300_000.0, "queue_pressure": 0.92, "recommended_d_pods": 6},
            standby_workers=[],
        )
        self.assertEqual(plan.action, "SCALE_OUT_COLD")
        self.assertEqual(plan.recommended_d_pods, 6)

    def test_scale_in_safe_picks_least_loaded_victim_and_checks_nz_preflight(self) -> None:
        plan = plan_elastic_transition(
            stats=_sample_stats(4, 4, d_active=[5, 0, 3, 0]),
            forecast={"scale_decision": "SCALE_IN_SAFE", "queue_pressure": 0.12, "recommended_d_pods": 3},
            weight_nz_mode=1,
            rl_enabled=False,
            allow_inference_level1_nz=True,
        )
        self.assertEqual(plan.action, "SLEEP_EXCESS")
        # Both slot 1 and slot 3 have active_reqs=0; tie-break picks highest slot_id (3 -> port 21703)
        self.assertEqual(plan.target_port, 21703)
        self.assertTrue(plan.preflight_ok)

    def test_scale_in_blocked_when_rl_nz_preflight_rejects(self) -> None:
        plan = plan_elastic_transition(
            stats=_sample_stats(4, 4, d_active=[0, 0, 0, 0]),
            forecast={"scale_decision": "SCALE_IN_SAFE", "queue_pressure": 0.05, "recommended_d_pods": 3},
            weight_nz_mode=1,
            rl_enabled=True,
            allow_inference_level1_nz=False,
        )
        self.assertEqual(plan.action, "HOLD")
        self.assertFalse(plan.preflight_ok)

    def test_role_shift_triggers_zero_restart_pd_rebalance(self) -> None:
        plan = plan_elastic_transition(
            stats=_sample_stats(6, 2),
            forecast={"scale_decision": "STEADY", "queue_pressure": 0.45, "recommended_d_pods": 2},
            apc_hit_rate=0.96,
            avg_l_out=256.0,
            allow_role_shift=True,
        )
        self.assertEqual(plan.action, "SHIFT_PD_RATIO")
        self.assertEqual(plan.role, "decode")
        self.assertEqual((plan.recommended_p_pods, plan.recommended_d_pods), (4, 4))
        self.assertEqual(plan.target_port, 21005)

    def test_accepts_both_proxy_rs_live_and_legacy_ready_states(self) -> None:
        stats = _sample_stats(4, 4, d_active=[0, 0, 0, 0], state="live")
        stats["decoders"][0]["state"] = "ready"
        stats["decoders"][1]["state"] = "draining"
        stats["decoders"][2]["state"] = "empty"
        plan = plan_elastic_transition(
            stats=stats,
            forecast={"scale_decision": "SCALE_IN_SAFE", "queue_pressure": 0.0, "recommended_d_pods": 1},
        )
        # Only slot 0 (ready) and slot 3 (live) count as active decode peers -> active_d_pods == 2
        self.assertEqual(plan.active_p_pods, 4)
        self.assertEqual(plan.active_d_pods, 2)
        self.assertEqual(plan.action, "SLEEP_EXCESS")
        self.assertEqual(plan.target_port, 21703)

    def test_topology_aware_wake_waves_staggers_same_chip_and_parallelizes_cross_chip(self) -> None:
        # Die 14 & 15 share physical Chip 7 -> must serialize into 2 waves so first die lands at ~2.7s!
        d6 = StandbyWorker(role="decode", host="127.0.0.1", port=21760, die_id=14)
        d7 = StandbyWorker(role="decode", host="127.0.0.1", port=21770, die_id=15)
        d4 = StandbyWorker(role="decode", host="127.0.0.1", port=21740, die_id=12)  # Chip 6
        waves = schedule_topology_aware_wake_waves([d6, d7, d4])
        self.assertEqual([[w.port for w in wv] for wv in waves], [[21760, 21740], [21770]])

        # Wired into plan_elastic_transition when 2 co-packaged standby dies are needed
        plan = plan_elastic_transition(
            stats=_sample_stats(8, 6),
            forecast={"scale_decision": "PREWARM_ANNOUNCED", "est_drain_ms": 20_000.0, "boot_time_ms": 300_000.0, "queue_pressure": 0.9, "recommended_d_pods": 8},
            standby_workers=[d6, d7],
        )
        self.assertEqual(plan.action, "WAKE_STANDBY")
        self.assertEqual(plan.wake_waves, [["127.0.0.1:21760"], ["127.0.0.1:21770"]])


if __name__ == "__main__":
    unittest.main()
