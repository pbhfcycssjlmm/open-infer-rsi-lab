"""Zero-NPU unit tests for closed-loop auto-calibrator & live Roofline dashboard panel."""
from __future__ import annotations

import io
import json
import re
import subprocess
import tempfile
from pathlib import Path
import unittest
from unittest.mock import patch

from ascend_vllm.devtools.advisor import (
    ObservedTrafficSample,
    PriorWorkloadSpec,
    classify_live_roofline_regime,
    compute_prior_plan,
    run_closed_loop_calibration,
)
from ascend_vllm.devtools.cli import main as cli_main
from ascend_vllm.devtools.graph_lifecycle import build_demo_tidal_report, render_live_dashboard_html


class TestAutoCalibratorAndRooflinePanel(unittest.TestCase):
    def test_prior_plan_and_closed_loop_longctx_rebind(self) -> None:
        prior = PriorWorkloadSpec(total_dies=16, target_qps=18.0, context_tokens=2048, tpot_slo_ms=30.0, prefix_hit_pct=55.0)
        plan = compute_prior_plan(prior)
        self.assertEqual(plan["p_dies"] + plan["d_dies"], 16)
        self.assertIn("O36_HC_DECOMPOSED_ACLGRAPH=1", plan["flags"])

        obs = ObservedTrafficSample(
            obs_qps=24.8,
            obs_context_tokens=24576,
            obs_prefix_hit_pct=93.2,
            obs_kv_usage_pct=95.0,
            obs_tpot_p95_ms=29.0,
            obs_p_queue=1,
            obs_d_queue=14,
            obs_active_p=8,
            obs_active_d=8,
        )
        res = run_closed_loop_calibration(prior, obs, dry_run=True)
        self.assertTrue(res["ok"])
        self.assertEqual(res["calibrated_plan"]["topology"], "7P+9D")
        act_names = {a["action"] for a in res["actions"]}
        self.assertIn("enable_o30b_v3", act_names)
        self.assertIn("enable_o34_v2_32k", act_names)
        self.assertIn("rebind_kv_both_p_to_d", act_names)
        self.assertEqual(len(res["calibration_trail"]), 4)
        self.assertEqual(res["calibration_trail"][0]["stage"], "PRIOR_INIT")
        self.assertEqual(res["calibration_trail"][3]["stage"], "POST_VERIFIED")

    def test_trough_triggers_level1_sleep_and_cold_burst_rebinds_d_to_p(self) -> None:
        prior = PriorWorkloadSpec(total_dies=16, target_qps=20.0, context_tokens=8192, tpot_slo_ms=30.0, prefix_hit_pct=55.0)
        trough = ObservedTrafficSample(
            obs_qps=5.0, obs_context_tokens=8192, obs_prefix_hit_pct=60.0, obs_kv_usage_pct=25.0, obs_tpot_p95_ms=13.0
        )
        r_trough = run_closed_loop_calibration(prior, trough, dry_run=True)
        self.assertTrue(any(a["action"] == "level1_sleep_share" for a in r_trough["actions"]))

        cold_burst = ObservedTrafficSample(
            obs_qps=22.0, obs_context_tokens=8192, obs_prefix_hit_pct=20.0, obs_kv_usage_pct=50.0,
            obs_tpot_p95_ms=16.0, obs_p_queue=12, obs_d_queue=2, obs_active_p=7, obs_active_d=9,
        )
        r_cold = run_closed_loop_calibration(prior, cold_burst, dry_run=True)
        self.assertEqual(r_cold["calibrated_plan"]["topology"], "8P+8D")
        self.assertTrue(any(a["action"] == "rebind_kv_both_d_to_p" for a in r_cold["actions"]))

    def test_roofline_regime_classification_all_three_states(self) -> None:
        slope = classify_live_roofline_regime(active_d_reqs_per_die=4.0, avg_ctx_tokens=8192.0, tpot_ms=12.0, kv_usage_pct=45.0)
        self.assertEqual(slope["regime"], "MEMORY_BANDWIDTH_SLOPE")
        self.assertLess(slope["decode_oi"], slope["ridge_oi"])

        kv_wall = classify_live_roofline_regime(active_d_reqs_per_die=38.0, avg_ctx_tokens=24576.0, tpot_ms=56.0, kv_usage_pct=96.5)
        self.assertEqual(kv_wall["regime"], "KV_MEMORY_WALL")

        flat = classify_live_roofline_regime(active_d_reqs_per_die=128.0, avg_ctx_tokens=1024.0, tpot_ms=18.0, kv_usage_pct=40.0)
        self.assertEqual(flat["regime"], "COMPUTE_ROOF_FLAT")
        self.assertGreaterEqual(flat["decode_oi"], flat["ridge_oi"] * 0.85)

    def test_dashboard_embeds_roofline_and_calibration_panels_valid_js(self) -> None:
        rep = build_demo_tidal_report()
        self.assertTrue(all("roofline" in f and "calibration_trail" in f for f in rep.timeline))
        self.assertEqual(len(rep.timeline[-1]["calibration_trail"]), 4)
        html = render_live_dashboard_html(live=False, timeline=rep.timeline)
        self.assertIn("实时屋顶线诊断仪", html)
        self.assertIn("自动优化引擎：先验推算", html)
        m = re.search(r"<script>(.*)</script>", html, re.S)
        self.assertIsNotNone(m)
        with tempfile.TemporaryDirectory() as td:
            js_p = Path(td) / "dash.js"
            js_p.write_text(m.group(1), encoding="utf-8")
            cp = subprocess.run(["node", "--check", str(js_p)], capture_output=True, text=True)
            self.assertEqual(cp.returncode, 0, cp.stderr)

    def test_cli_auto_calibrate(self) -> None:
        buf = io.StringIO()
        with patch("sys.stdout", buf):
            rc = cli_main(["ops", "auto-calibrate", "--dry-run"])
        self.assertEqual(rc, 0)
        data = json.loads(buf.getvalue())
        self.assertTrue(data["ok"])
        self.assertEqual(data["calibrated_plan"]["topology"], "7P+9D")

    def test_cli_unified_goal_profile(self) -> None:
        buf = io.StringIO()
        with patch("sys.stdout", buf):
            rc = cli_main(["ops", "goal-profile", "--goal", "cloud_sla_agent"])
        self.assertEqual(rc, 0)
        prof = json.loads(buf.getvalue())
        self.assertEqual(prof["goal_id"], "cloud_sla_agent")
        self.assertTrue(prof["auto_calibrate_enabled"])
        self.assertTrue(prof["live_dashboard_enabled"])
        self.assertIn("libdcmi.so", prof["telemetry_tiers"])
        self.assertGreaterEqual(len(prof["commercial_benches"]), 1)

        buf2 = io.StringIO()
        with patch("sys.stdout", buf2):
            rc2 = cli_main(["ops", "goal-profile", "--goal", "list"])
        self.assertEqual(rc2, 0)
        listed = json.loads(buf2.getvalue())
        self.assertGreaterEqual(len(listed["goals"]), 4)


if __name__ == "__main__":
    unittest.main()
