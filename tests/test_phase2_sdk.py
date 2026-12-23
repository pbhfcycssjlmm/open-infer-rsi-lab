# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Zero-NPU unit tests for Phase-2 devtools SDK domains (advisor, bench, verify, CLI)."""

from __future__ import annotations

import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

from infer_rsi import (
    BenchArmMetrics,
    DeploymentAdvisor,
    DoctorRequest,
    ExitCode,
    ScenarioSpec,
    SoakSample,
    analyze_rss_soak,
    compare_bench_arms,
    evaluate_mme_gate,
    recommend_pd_topology,
)
from infer_rsi.cli import main as cli_main


class TestDevtoolsPhase2SDK(unittest.TestCase):
    def test_advisor_192vcpu_vs_320vcpu_and_driver_guard(self) -> None:
        adv = DeploymentAdvisor("qwen4-35b-a3b")
        p192 = adv.advise(ScenarioSpec(host_profile="192vcpu_a3_910c", max_model_len=131072, workload="prod_pd"))
        self.assertIn("Multi-Cell 3P+1D", p192.topology)
        self.assertEqual(p192.spec_mode, "mtp")

        p261 = adv.advise(ScenarioSpec(host_profile="320vcpu_a3_910c", driver_version="26.1.3", max_model_len=65536, workload="mm_longin"))
        self.assertEqual(p261.spec_mode, "mtp")
        self.assertTrue(any("INFER-RSI-E007" in w for w in p261.warnings))

    def test_system_doctor_catches_plugins_and_cg_cliff(self) -> None:
        adv = DeploymentAdvisor("qwen4-35b-a3b")
        bad = adv.doctor(
            DoctorRequest(spec_mode="dmtp", driver_version="26.1.3", max_num_seqs=16, decode_cg_max=8, is_pd=True),
            env={"VLLM_PLUGINS": "ascend"},
        )
        codes = {f.code for f in bad.findings}
        self.assertEqual(bad.exit_code, ExitCode.FAIL)
        self.assertTrue({"VLLM-PLUGINS-PARTIAL", "INFER-RSI-E005", "INFER-RSI-E006", "INFER-RSI-E007", "INFER-RSI-E003"} <= codes)

        ok = adv.doctor(
            DoctorRequest(spec_mode="mtp", driver_version="25.5.1", max_num_seqs=16, decode_cg_max=16),
            env={"ACLNN_CACHE_LIMIT": "2048", "MALLOC_ARENA_MAX": "4"},
        )
        self.assertEqual(ok.exit_code, ExitCode.OK)

    def test_pd_pareto_ranking(self) -> None:
        pts = recommend_pd_topology(context_tokens=4096, concurrency=16)
        self.assertGreaterEqual(len(pts), 4)
        self.assertTrue(pts[0].sla_pass)

    def test_bench_compare_blocks_cross_host_mixing(self) -> None:
        a320 = BenchArmMetrics(arm="stock", host_profile="320vcpu_a3_910c", concurrency=8, tok_s=240.0, dies=1)
        b192 = BenchArmMetrics(arm="cand", host_profile="192vcpu_a3_910c", concurrency=8, tok_s=210.0, dies=1)
        bad = compare_bench_arms(a320, b192)
        self.assertEqual(bad.exit_code, ExitCode.FAIL)
        self.assertEqual(bad.findings[0].code, "BENCH_HOST_PROFILE_MISMATCH")

        b320 = BenchArmMetrics(arm="cand", host_profile="320vcpu_a3_910c", concurrency=8, tok_s=276.0, dies=1)
        ok = compare_bench_arms(a320, b320, min_gain_pct=10.0)
        self.assertEqual(ok.exit_code, ExitCode.OK)
        self.assertAlmostEqual(ok.data["tok_s_per_die_delta_pct"], 15.0, places=2)

    def test_verify_mme_and_soak_gates(self) -> None:
        mme_ok = evaluate_mme_gate(total_score=2188.5, errors=0, unparsed=1, claim_lossless=True)
        self.assertEqual(mme_ok.exit_code, ExitCode.OK)

        mme_fail = evaluate_mme_gate(total_score=2110.0, errors=0, claim_lossless=True)
        self.assertEqual(mme_fail.exit_code, ExitCode.FAIL)

        # Simulated tiny Decode RSS growth (+1.35 KB/req, ~300 req/h -> ~0.4 MB/h -> TTE >> 168h)
        soak_ok = analyze_rss_soak(
            [
                SoakSample(elapsed_s=0.0, requests=0, rss_mb=12000.0),
                SoakSample(elapsed_s=3600.0, requests=300, rss_mb=12000.4),
                SoakSample(elapsed_s=7200.0, requests=600, rss_mb=12000.8),
            ],
            headroom_gb=128.0,
            sla_hours=168.0,
        )
        self.assertEqual(soak_ok.exit_code, ExitCode.OK)

        # Severe leak (+1000 MB/h -> TTE ~ 118h < 168h -> FAIL)
        soak_bad = analyze_rss_soak(
            [
                SoakSample(elapsed_s=0.0, requests=0, rss_mb=12000.0),
                SoakSample(elapsed_s=3600.0, requests=300, rss_mb=13000.0),
                SoakSample(elapsed_s=7200.0, requests=600, rss_mb=14000.0),
            ],
            headroom_gb=128.0,
            sla_hours=168.0,
        )
        self.assertEqual(soak_bad.exit_code, ExitCode.FAIL)

    def test_cli_phase2_end_to_end(self) -> None:
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = cli_main(["advise", "scenario", "--host-profile", "192vcpu_a3_910c", "--workload", "prod_pd", "--json"])
        self.assertEqual(rc, 0)
        self.assertIn("Multi-Cell 3P+1D", json.loads(buf.getvalue())["recommendation"]["topology"])

        buf2 = io.StringIO()
        with redirect_stdout(buf2):
            rc2 = cli_main(["verify", "mme", "--score", "2186.5", "--claim-lossless", "--json"])
        self.assertEqual(rc2, 0)
        self.assertEqual(json.loads(buf2.getvalue())["status"], "PASS")

        with tempfile.TemporaryDirectory() as td:
            b_p, c_p = Path(td) / "b.json", Path(td) / "c.json"
            b_p.write_text(json.dumps({"arm": "base", "host_profile": "320vcpu_a3_910c", "concurrency": 8, "tok_s": 200.0}), encoding="utf-8")
            c_p.write_text(json.dumps({"arm": "cand", "host_profile": "320vcpu_a3_910c", "concurrency": 8, "tok_s": 220.0}), encoding="utf-8")
            buf3 = io.StringIO()
            with redirect_stdout(buf3):
                rc3 = cli_main(["bench", "compare", "--baseline", str(b_p), "--candidate", str(c_p), "--json"])
            self.assertEqual(rc3, 0)
            self.assertEqual(json.loads(buf3.getvalue())["data"]["tok_s_per_die_delta_pct"], 10.0)


if __name__ == "__main__":
    unittest.main()
