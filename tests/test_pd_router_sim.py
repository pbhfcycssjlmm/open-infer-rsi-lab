# SPDX-License-Identifier: Apache-2.0
"""Unit tests for the zero-dependency deterministic PD router simulator."""
from __future__ import annotations

import json
import unittest

from infer_rsi.bench.pd_router_sim import (
    SimConfig,
    compare_strategies,
    load_fast25_trace,
    run_sim,
    run_trace_sim,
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

    def test_entropy_auto_fanout_adapts_cockpit_and_zipf(self) -> None:
        # Shared cockpit schema (1 dominant prefix): auto-fanout balances across all D dies
        cockpit_cfg = SimConfig(n_nodes=16, n_tenants=1, zipf_s=0.0, n_requests=400)
        auto_c = run_sim("entropy-auto-fanout", cockpit_cfg)
        sticky_c = run_sim("sticky-dual", cockpit_cfg)
        self.assertLess(auto_c["d_skew"], sticky_c["d_skew"])
        self.assertGreater(auto_c["p_hit"], 0.90)
        # Multi-tenant Zipf: auto-fanout stays disciplined without thrashing P-Hit
        zipf_cfg = SimConfig(n_nodes=16, n_tenants=64, zipf_s=1.30, n_requests=600)
        auto_z = run_sim("entropy-auto-fanout", zipf_cfg)
        sr_z = run_sim("sr-bring", zipf_cfg)
        self.assertAlmostEqual(auto_z["p_hit"], sr_z["p_hit"], delta=0.05)

    def test_fast25_block_trace_replay(self) -> None:
        import random
        rng = random.Random(42)
        lines = [
            json.dumps({"timestamp": i * 25, "input_length": 4096, "output_length": 128,
                        "hash_ids": [0, 100 + t, 200 + t, 300 + t, 1000 + i]})
            for i in range(400) for t in (rng.randrange(32),)
        ]
        recs = load_fast25_trace(lines)
        self.assertEqual(len(recs), 400)
        cfg = SimConfig(n_nodes=8, die_block_slots=40)
        sr = run_trace_sim("entropy-auto-fanout", recs, cfg)
        naive = run_trace_sim("least-total-load", recs, cfg)
        self.assertGreater(sr["p_hit"], naive["p_hit"])
        self.assertLess(sr["rdma_ratio"], naive["rdma_ratio"])


if __name__ == "__main__":
    unittest.main()
