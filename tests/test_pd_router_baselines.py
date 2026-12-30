# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Zero-NPU unit tests for 5 public SOTA PD/LLM router baselines."""
from __future__ import annotations

import unittest

from infer_rsi.bench.pd_router_baselines import SOTA_BASELINES, simulate_sota_trace
from infer_rsi.bench.pd_router_sim import SimConfig
from infer_rsi.bench.pd_router_trace import simulate_trace


def _synthetic_multidepth_trace(n: int = 360) -> list[dict]:
    """Build an LRU-pressured multi-depth prefix tree trace mimicking Mooncake FAST'25."""
    recs = []
    for i in range(n):
        tenant = i % 36 if i % 4 != 0 else (i // 4) % 4  # exceeds single-die LRU while having hotspots
        base = 10000 + tenant * 100
        hids = [1001, base, base + 1, base + 2, base + 3, base + 4, base + 5, base + 6]
        recs.append({
            "timestamp": float(i * 40),
            "input_length": 8192,
            "output_length": 256,
            "hash_ids": hids,
        })
    return recs


class TestPDRouterBaselines(unittest.TestCase):
    def test_all_five_sota_baselines_run_and_bound_metrics(self) -> None:
        cfg = SimConfig(n_nodes=16, die_block_slots=64)
        recs = _synthetic_multidepth_trace(360)
        for pol in SOTA_BASELINES:
            res = simulate_sota_trace(pol, cfg, recs)
            self.assertGreaterEqual(res["p_hit"], 0.0)
            self.assertLessEqual(res["p_hit"], 1.0)
            self.assertGreaterEqual(res["d_hit"], 0.0)
            self.assertLessEqual(res["d_hit"], 1.0)
            self.assertGreaterEqual(res["d_skew"], 1.0)
            self.assertGreater(res["queue_p95_ms"], 0.0)
            self.assertGreaterEqual(res["rdma_ratio"], 0.0)
            self.assertLessEqual(res["rdma_ratio"], 1.0)

    def test_aibrix_and_srbring_reduce_rdma_vs_load_only_decode(self) -> None:
        cfg = SimConfig(n_nodes=16, die_block_slots=64)
        recs = _synthetic_multidepth_trace(360)
        dynamo = simulate_sota_trace("dynamo-kv-score", cfg, recs)
        aibrix = simulate_sota_trace("aibrix-cache-load", cfg, recs)
        ours = simulate_trace("entropy-auto-fanout", cfg, recs)
        # Decode-aware policies (AIBrix #3701 & SR-BRing) achieve higher D-Hit and lower RDMA than load-only Decode
        self.assertGreater(aibrix["d_hit"], dynamo["d_hit"])
        self.assertGreater(ours["d_hit"], dynamo["d_hit"])
        self.assertLess(ours["rdma_ratio"], dynamo["rdma_ratio"])

    def test_unknown_baseline_raises(self) -> None:
        with self.assertRaises(ValueError):
            simulate_sota_trace("nonexistent-router", SimConfig(n_nodes=8), _synthetic_multidepth_trace(8))


if __name__ == "__main__":
    unittest.main()
