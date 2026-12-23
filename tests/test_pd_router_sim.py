# SPDX-License-Identifier: Apache-2.0
"""Unit tests for the zero-dependency deterministic PD router simulator."""
from __future__ import annotations

import json
import unittest

from infer_rsi.bench.pd_router_sim import (
    SimConfig,
    compare_strategies,
    run_sim,
    sweep,
    _STRATEGIES,
)

_METRIC_KEYS = {"p_hit", "d_hit", "d_skew", "rdma_ratio", "queue_p95_ms"}


class TestPDRouterSim(unittest.TestCase):
    def test_determinism_same_seed(self) -> None:
        cfg = SimConfig(n_nodes=16, zipf_s=1.0, n_requests=800, seed=7)
        self.assertEqual(run_sim("apc-kv-aware", cfg), run_sim("apc-kv-aware", cfg))

    def test_all_strategies_emit_metrics(self) -> None:
        cfg = SimConfig(n_nodes=16, n_requests=500)
        res = compare_strategies(cfg)
        self.assertEqual(set(res.keys()), set(_STRATEGIES))
        for m in res.values():
            self.assertEqual(set(m.keys()), _METRIC_KEYS)
            for v in m.values():
                self.assertIsInstance(v, float)

    def test_apc_beats_naive_on_hit_and_rdma(self) -> None:
        cfg = SimConfig(n_nodes=16, zipf_s=1.0, n_requests=800)
        naive = run_sim("least-total-load", cfg)
        apc = run_sim("apc-kv-aware", cfg)
        self.assertGreater(apc["p_hit"], naive["p_hit"])
        self.assertGreater(apc["d_hit"], naive["d_hit"])
        self.assertLess(apc["rdma_ratio"], naive["rdma_ratio"])

    def test_sr_bring_hot_fanout_beats_apc_p_hit(self) -> None:
        cfg = SimConfig(n_nodes=16, zipf_s=1.0, n_requests=800, hot_prefix_threshold=8)
        apc = run_sim("apc-kv-aware", cfg)
        sr = run_sim("sr-bring", cfg)
        # hot-prefix fan-out to all P -> >= apc prefill hit
        self.assertGreaterEqual(sr["p_hit"], apc["p_hit"])

    def test_sticky_dual_worst_skew_under_zipf(self) -> None:
        cfg = SimConfig(n_nodes=16, zipf_s=1.0, n_requests=800)
        apc = run_sim("apc-kv-aware", cfg)
        sticky = run_sim("sticky-dual", cfg)
        # hash collision concentrates hot tenants -> higher D skew than load-aware
        self.assertGreater(sticky["d_skew"], apc["d_skew"])

    def test_higher_zipf_increases_apc_hit(self) -> None:
        low = run_sim("apc-kv-aware", SimConfig(n_nodes=32, zipf_s=0.0, n_requests=800))
        high = run_sim("apc-kv-aware", SimConfig(n_nodes=32, zipf_s=1.35, n_requests=800))
        self.assertGreaterEqual(high["p_hit"], low["p_hit"])

    def test_sweep_node_sizes_and_json(self) -> None:
        res = sweep(nodes=(8, 16), zipf=(0.0, 1.0), n_requests=300)
        self.assertEqual(res["nodes"], [8, 16])
        self.assertIn("N8", res["results"])
        self.assertIn("N16", res["results"])
        self.assertIn("zipf1.00", res["results"]["N16"])
        self.assertEqual(set(res["results"]["N16"]["zipf1.00"].keys()), set(_STRATEGIES))
        json.dumps(res)  # must be JSON-serialisable

    def test_metrics_in_valid_ranges(self) -> None:
        res = compare_strategies(SimConfig(n_nodes=16, n_requests=500))
        for m in res.values():
            self.assertGreaterEqual(m["p_hit"], 0.0)
            self.assertLessEqual(m["p_hit"], 1.0)
            self.assertGreaterEqual(m["d_hit"], 0.0)
            self.assertLessEqual(m["d_hit"], 1.0)
            self.assertGreaterEqual(m["rdma_ratio"], 0.0)
            self.assertGreaterEqual(m["d_skew"], 0.0)
            self.assertGreaterEqual(m["queue_p95_ms"], 0.0)


if __name__ == "__main__":
    unittest.main()
