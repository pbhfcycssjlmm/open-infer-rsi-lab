# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Zero-NPU tests for Dual-Wall Hardware Sizing, Adaptive Vocab Calibration, and Black-Box Peer Compare."""
from __future__ import annotations

import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from infer_rsi.advisor import (
    diagnose_hardware_requirements,
    evaluate_dual_wall_kv_pareto,
)
from infer_rsi.bench import (
    PeerEndpointMetrics,
    build_peer_comparison_report,
    render_peer_comparison_markdown,
)
from infer_rsi.cli import main as cli_main
from infer_rsi.spec import (
    auto_select_draft_vocab,
    compute_adaptive_vocab_gate,
)


class TestStep3SdkUpgrades(unittest.TestCase):
    def test_dual_wall_kv_pareto_long_vs_short_context(self) -> None:
        # At 48K context, KV wall dominates -> +2.074 GB HBM savings must increase C_eff & tok/s!
        long_res = evaluate_dual_wall_kv_pareto(context_tokens=49152, tpot_slo_ms=30.0)
        pts = long_res["points"]
        self.assertEqual(pts[0]["bottleneck_wall"], "kv_memory_wall")
        self.assertGreater(pts[2]["c_effective"], pts[0]["c_effective"])
        self.assertGreater(pts[2]["delta_tok_s_pct"], 0.0)

        # At 2K short context, TPOT SLA wall dominates -> extra HBM does not expand C_eff
        short_res = evaluate_dual_wall_kv_pareto(context_tokens=2048, tpot_slo_ms=20.0)
        self.assertEqual(short_res["points"][0]["bottleneck_wall"], "tpot_sla_wall")
        self.assertLessEqual(short_res["points"][2]["delta_c_vs_base"], 0)

    def test_hardware_sizing_accounts_for_sleep_dram_and_hybrid_gdn(self) -> None:
        rep = diagnose_hardware_requirements(
            target_qps=20.0,
            context_tokens=24576,
            num_tenants=200,
            avg_think_time_s=15.0,
            enable_sleep_elasticity=True,
            is_hybrid_gdn=True,
        )
        hw = rep["recommended_hardware"]
        self.assertGreaterEqual(hw["npu_total_dies"], 4)
        self.assertGreater(hw["sleep_pin_dram_gib"], 0.0)
        self.assertGreaterEqual(hw["host_dram_gib_min"], hw["sleep_pin_dram_gib"])
        self.assertTrue(any("GDN" in w for w in rep["warnings"]))

        buf = io.StringIO()
        with patch("sys.stdout", buf):
            rc = cli_main(["advise", "hardware-sizing", "--qps", "16", "--context-tokens", "32768"])
        self.assertEqual(rc, 0)
        cli_data = json.loads(buf.getvalue())
        self.assertIn("recommended_hardware", cli_data)

    def test_adaptive_vocab_cross_model_selection_and_cli(self) -> None:
        g_c1 = compute_adaptive_vocab_gate(full_vocab_size=128000, draft_vocab_size=16384, concurrency=1)
        g_c64 = compute_adaptive_vocab_gate(full_vocab_size=128000, draft_vocab_size=16384, concurrency=64)
        self.assertGreater(g_c64, g_c1)

        counts = {i: (2000 if i < 8000 else 1) for i in range(12000)}
        sel = auto_select_draft_vocab(counts, full_vocab_size=128000, concurrency=64, min_vocab_size=8192)
        self.assertTrue(sel["selected"])
        self.assertEqual(sel["recommended_draft_vocab_size"] % 256, 0)
        self.assertLessEqual(sel["recommended_draft_vocab_size"], 16384)

        with tempfile.TemporaryDirectory() as td:
            cnt_p = Path(td) / "counts.json"
            out_p = Path(td) / "vocab_map.json"
            cnt_p.write_text(json.dumps(counts), encoding="utf-8")
            buf = io.StringIO()
            with patch("sys.stdout", buf):
                rc = cli_main([
                    "spec", "calibrate-vocab",
                    "--input-counts", str(cnt_p),
                    "--out", str(out_p),
                    "--full-vocab-size", "128000",
                    "--auto",
                ])
            self.assertEqual(rc, 0)
            self.assertTrue(out_p.exists())
            self.assertTrue(json.loads(buf.getvalue())["selected"])

    def test_blackbox_peer_compare_and_cli(self) -> None:
        ours = PeerEndpointMetrics("open-infer", "http://a", 50, 0, 820.0, 1380.0, 12.1, 14.6, 393.8)
        peer = PeerEndpointMetrics("Peer-X", "http://b", 48, 2, 1150.0, 2240.0, 16.4, 21.8, 268.0)
        rep = build_peer_comparison_report(ours, peer, dataset_name="multitenant_24k")
        self.assertGreater(rep["deltas_ours_vs_peer"]["throughput_pct"], 40.0)
        self.assertLess(rep["deltas_ours_vs_peer"]["tpot_p95_pct"], -30.0)
        md = render_peer_comparison_markdown(rep)
        self.assertIn("open-infer", md)
        self.assertIn("Peer-X", md)

        with tempfile.TemporaryDirectory() as td:
            pa, pb = Path(td) / "a.json", Path(td) / "b.json"
            pa.write_text(json.dumps(ours.to_dict()), encoding="utf-8")
            pb.write_text(json.dumps(peer.to_dict()), encoding="utf-8")
            buf = io.StringIO()
            with patch("sys.stdout", buf):
                rc = cli_main(["bench", "peer-compare", "--ours-json", str(pa), "--peer-json", str(pb), "--markdown"])
            self.assertEqual(rc, 0)
            self.assertIn("同口径黑盒对比报告", buf.getvalue())


if __name__ == "__main__":
    unittest.main()
