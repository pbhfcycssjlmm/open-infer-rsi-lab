# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Zero-NPU tests for State-Asymmetric PD Topology Advisor (SDK V2.4)."""

from __future__ import annotations

import contextlib
import io
import json
import unittest

from ascend_vllm.devtools.advisor import (
    TOPOLOGIES,
    recommend_state_asymmetric_topology,
)
from ascend_vllm.devtools.cli import main as cli_main


class TestStateAsymmetricTopologyAdvisor(unittest.TestCase):
    def test_three_regime_phase_boundaries_8die(self) -> None:
        r1 = recommend_state_asymmetric_topology(total_dies=8, apc_hit_rate=0.30)
        r2 = recommend_state_asymmetric_topology(total_dies=8, apc_hit_rate=0.70)
        r3 = recommend_state_asymmetric_topology(total_dies=8, apc_hit_rate=0.80)
        self.assertEqual(r1.topology_label, "6P+2D")
        self.assertEqual(r1.regime, "regime_1_cold_prefill_bound")
        self.assertEqual(r2.topology_label, "5P+3D")
        self.assertEqual(r2.regime, "regime_2_warm_multiturn")
        self.assertEqual(r3.topology_label, "4P+4D")
        self.assertEqual(r3.regime, "regime_3_high_reuse_agentic")
        self.assertGreater(r3.expected_tok_s_per_die, r2.expected_tok_s_per_die)
        self.assertGreater(r2.expected_tok_s_per_die, r1.expected_tok_s_per_die)

    def test_16die_and_4die_generalization(self) -> None:
        self.assertEqual(recommend_state_asymmetric_topology(total_dies=16, apc_hit_rate=0.20).topology_label, "12P+4D")
        self.assertEqual(recommend_state_asymmetric_topology(total_dies=16, apc_hit_rate=0.70).topology_label, "10P+6D")
        self.assertEqual(recommend_state_asymmetric_topology(total_dies=16, apc_hit_rate=0.85).topology_label, "8P+8D")
        self.assertEqual(recommend_state_asymmetric_topology(total_dies=4, apc_hit_rate=0.25).topology_label, "3P+1D")
        self.assertEqual(recommend_state_asymmetric_topology(total_dies=4, apc_hit_rate=0.85).topology_label, "2P+2D")

    def test_no_dual_apc_stays_prefill_bound(self) -> None:
        adv = recommend_state_asymmetric_topology(total_dies=8, apc_hit_rate=0.95, dual_side_apc=False)
        self.assertEqual(adv.topology_label, "6P+2D")
        self.assertEqual(adv.regime, "regime_1_cold_prefill_bound")
        self.assertAlmostEqual(adv.estimated_rdma_mb, 493.3, places=1)

    def test_bf16_vs_fp32_ssm_block_alignment_and_rdma(self) -> None:
        bf16 = recommend_state_asymmetric_topology(total_dies=8, apc_hit_rate=1.0, bf16_ssm=True)
        fp32 = recommend_state_asymmetric_topology(total_dies=8, apc_hit_rate=1.0, bf16_ssm=False)
        self.assertEqual(bf16.mamba_block_size, 640)
        self.assertEqual(bf16.recommended_mbt, 8960)
        self.assertEqual(bf16.recommended_mbt % bf16.mamba_block_size, 0)
        self.assertAlmostEqual(bf16.estimated_rdma_mb, 48.99, places=2)
        self.assertGreaterEqual(bf16.rdma_reduction_pct, 90.0)
        self.assertEqual(fp32.mamba_block_size, 1152)
        self.assertEqual(fp32.recommended_mbt, 9216)
        self.assertEqual(fp32.recommended_mbt % fp32.mamba_block_size, 0)
        self.assertAlmostEqual(fp32.estimated_rdma_mb, 91.80, places=2)
        self.assertIn("pd_5p3d_8die_035_bf16", TOPOLOGIES)
        self.assertIn("pd_4p4d_8die_035_bf16", TOPOLOGIES)

    def test_validation_and_cli_json(self) -> None:
        with self.assertRaises(ValueError):
            recommend_state_asymmetric_topology(total_dies=1, apc_hit_rate=0.5)
        with self.assertRaises(ValueError):
            recommend_state_asymmetric_topology(total_dies=8, apc_hit_rate=1.2)
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = cli_main(["topology", "--dies", "8", "--apc-hit", "0.78", "--json"])
        self.assertEqual(rc, 0)
        data = json.loads(buf.getvalue())
        self.assertEqual(data["topology_label"], "4P+4D")
        self.assertEqual(data["recommended_mbt"], 8960)


if __name__ == "__main__":
    unittest.main()
