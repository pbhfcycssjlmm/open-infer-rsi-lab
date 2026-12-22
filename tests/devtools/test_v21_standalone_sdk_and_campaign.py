# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for SDK V2.1 standalone package, ModelProfile v2, and campaign ledger."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from ascend_vllm.devtools import (
    CampaignArm,
    __version__,
    compute_pareto_frontier,
    get_profile,
    is_immutable_image_ref,
    list_profiles,
    load_campaign_arms,
    load_profile_file,
    record_campaign_arm,
    render_campaign_markdown,
)
from ascend_vllm.devtools.cli import main as cli_main
from ascend_vllm.devtools.core.types import ExitCode
from ascend_vllm.devtools.spec import estimate_draft_kv_budget

REPO_ROOT = Path(__file__).resolve().parents[2]


class TestSDKV21StandaloneAndCampaign(unittest.TestCase):
    def test_builtin_multimodel_profiles_and_declarative_json_onboarding(self) -> None:
        names = [p.name for p in list_profiles()]
        self.assertIn("qwen4-35b-a3b", names)
        self.assertIn("qwen4-27b-dense", names)
        self.assertIn("qwen3-next-80b-a3b", names)
        q27 = get_profile("qwen4-27b-dense")
        self.assertEqual([h.name for h in q27.host_profiles], ["320vcpu_a3_910c", "a5_950dt_16die"])
        self.assertIn("FA3", q27.metadata["nextgen_attention_target"])
        # Verify 2nd built-in profile runs cleanly through spec KV budget engine
        budget = estimate_draft_kv_budget(
            get_profile("qwen3-next-80b-a3b"),
            label="q3n_c8",
            num_draft_layers=3,
            full_attention_layers=0,
            kv_dtype="int8",
            real_page_kv=True,
        )
        self.assertGreater(budget.est_kv_tokens, 100_000)

        sample = REPO_ROOT / "sdk" / "mallm_devtools" / "profiles" / "example_hybrid_model.json"
        loaded = load_profile_file(sample, register=True)
        self.assertEqual(len(loaded), 1)
        self.assertEqual(get_profile("example-hybrid-gdn-moe-70b").default_block_size, 1024)

    def test_campaign_ledger_rejects_mutable_tags_and_computes_same_host_pareto(self) -> None:
        self.assertFalse(is_immutable_image_ref("quay.io/ascend/vllm-ascend:nightly-main-a3"))
        self.assertFalse(is_immutable_image_ref("quay.io/ascend/vllm-ascend:latest"))
        self.assertTrue(
            is_immutable_image_ref("quay.io/ascend/vllm-ascend@sha256:e0f475377da43058a2661a60cc9e1af9")
        )
        self.assertTrue(is_immutable_image_ref("quay.io/ascend/vllm-ascend:v2-pinned-20261217-d773baee"))

        with tempfile.TemporaryDirectory() as td:
            ledger = Path(td) / "campaign.jsonl"
            bad = CampaignArm(
                arm_id="bad_nightly",
                model_profile="qwen4-35b-a3b",
                host_profile="320vcpu_a3_910c",
                image_ref="quay.io/ascend/vllm-ascend:nightly-main-a3",
                git_sha="abc1234",
                topology="3P+1D",
                workload="16k_shared",
                tok_s_per_die=300.0,
            )
            env_bad = record_campaign_arm(ledger, bad)
            self.assertEqual(env_bad.exit_code, ExitCode.FAIL)
            self.assertEqual(load_campaign_arms(ledger), [])

            arms = [
                CampaignArm(
                    arm_id="crown_v23",
                    model_profile="qwen4-35b-a3b",
                    host_profile="320vcpu_a3_910c",
                    image_ref="quay.io/ascend/vllm-ascend:v0.34.0-frozen",
                    git_sha="38bb",
                    topology="3P+1D",
                    workload="16k_shared",
                    tok_s_per_die=261.44,
                    tpot_ms=30.0,
                    mme_score=2184.01,
                ),
                CampaignArm(
                    arm_id="o5_dual_apc",
                    model_profile="qwen4-35b-a3b",
                    host_profile="320vcpu_a3_910c",
                    image_ref="quay.io/ascend/vllm-ascend@sha256:e0f475377da43058a2661a60cc9e1af9",
                    git_sha="3cc26d8c",
                    topology="3P+1D",
                    workload="16k_shared",
                    tok_s_per_die=287.50,
                    tpot_ms=27.83,
                    tok_per_mw=1_675_000.0,
                    mme_score=2198.46,
                ),
                CampaignArm(
                    arm_id="o8b_prefill",
                    model_profile="qwen4-35b-a3b",
                    host_profile="320vcpu_a3_910c",
                    image_ref="quay.io/ascend/vllm-ascend@sha256:e0f475377da43058a2661a60cc9e1af9",
                    git_sha="92a1451",
                    topology="TP1",
                    workload="cold32k_prefill_c1",
                    tok_s_per_die=10973.1,
                    ttft_p95_ms=3217.14,
                    mme_score=2190.41,
                ),
                CampaignArm(
                    arm_id="other_host_arm",
                    model_profile="qwen4-35b-a3b",
                    host_profile="192vcpu_a3_910c",
                    image_ref="quay.io/ascend/vllm-ascend:v0.34.0-frozen",
                    git_sha="38bb",
                    topology="3P+1D",
                    workload="16k_shared",
                    tok_s_per_die=999.0,
                    tpot_ms=5.0,
                ),
            ]
            for a in arms:
                self.assertEqual(record_campaign_arm(ledger, a).exit_code, ExitCode.OK)

            loaded = load_campaign_arms(ledger, host_profile="320vcpu_a3_910c")
            self.assertEqual(len(loaded), 3)
            fr = compute_pareto_frontier(loaded, host_profile="320vcpu_a3_910c", min_mme=2162.5)
            self.assertEqual(fr.exit_code, ExitCode.OK)
            frontier_ids = [x["arm_id"] for x in fr.data["frontier"]]
            # Arms on distinct workloads never dominate each other.
            self.assertEqual(frontier_ids, ["o5_dual_apc", "o8b_prefill"])
            md = render_campaign_markdown(loaded, title="Atlas A3 320vCPU")
            self.assertIn("o5_dual_apc", md)
            self.assertIn("287.50", md)

    def test_diagnostic_unwitnessed_technical_isolated_and_prediction_surprise(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            ledger = Path(td) / "diag_camp.jsonl"
            official = CampaignArm(
                arm_id="prod_arm",
                model_profile="qwen4-35b-a3b",
                host_profile="320vcpu_a3_910c",
                image_ref="quay.io/ascend/vllm-ascend@sha256:abcdef0123456789",
                git_sha="aaaa",
                topology="8P+8D",
                workload="multitenant_24k",
                tok_s_per_die=393.8,
                bench_track="commercial",
                predicted_gain_pct=50.0,
                actual_gain_pct=54.0,
                witness_verified=True,
            )
            diag_only = CampaignArm(
                arm_id="diag_fast_arm",
                model_profile="qwen4-35b-a3b",
                host_profile="320vcpu_a3_910c",
                image_ref="quay.io/ascend/vllm-ascend@sha256:abcdef0123456789",
                git_sha="bbbb",
                topology="8P+8D",
                workload="multitenant_24k",
                tok_s_per_die=999.0,
                status="diagnostic_only",
            )
            tech_only = CampaignArm(
                arm_id="tech_micro_arm",
                model_profile="qwen4-35b-a3b",
                host_profile="320vcpu_a3_910c",
                image_ref="quay.io/ascend/vllm-ascend@sha256:abcdef0123456789",
                git_sha="cccc",
                topology="TP1",
                workload="multitenant_24k",
                tok_s_per_die=888.0,
                bench_track="technical",
                predicted_gain_pct=10.0,
                actual_gain_pct=38.0,
            )
            unwitnessed = CampaignArm(
                arm_id="unwitnessed_arm",
                model_profile="qwen4-35b-a3b",
                host_profile="320vcpu_a3_910c",
                image_ref="quay.io/ascend/vllm-ascend@sha256:abcdef0123456789",
                git_sha="dddd",
                topology="8P+8D",
                workload="multitenant_24k",
                tok_s_per_die=777.0,
                witness_verified=False,
            )
            self.assertEqual(record_campaign_arm(ledger, official).exit_code, ExitCode.OK)
            r_diag = record_campaign_arm(ledger, diag_only)
            self.assertTrue(any(f.code == "CAMPAIGN_DIAGNOSTIC_OR_UNWITNESSED" for f in r_diag.findings))
            r_tech = record_campaign_arm(ledger, tech_only)
            self.assertTrue(any(f.code == "CAMPAIGN_PREDICTION_SURPRISE" for f in r_tech.findings))
            r_unw = record_campaign_arm(ledger, unwitnessed)
            self.assertTrue(any(f.code == "CAMPAIGN_DIAGNOSTIC_OR_UNWITNESSED" for f in r_unw.findings))

            loaded = load_campaign_arms(ledger, host_profile="320vcpu_a3_910c")
            self.assertEqual(len(loaded), 4)
            fr = compute_pareto_frontier(loaded, host_profile="320vcpu_a3_910c")
            self.assertEqual([x["arm_id"] for x in fr.data["frontier"]], ["prod_arm"])
            fr_with_tech = compute_pareto_frontier(loaded, host_profile="320vcpu_a3_910c", include_technical=True)
            self.assertEqual([x["arm_id"] for x in fr_with_tech.data["frontier"]], ["tech_micro_arm"])

    def test_cli_campaign_and_zero_torch_import_isolation(self) -> None:
        self.assertEqual(__version__, "2.1.0")
        with tempfile.TemporaryDirectory() as td:
            ledger = str(Path(td) / "cli_camp.jsonl")
            rc = cli_main(
                [
                    "campaign",
                    "record",
                    "--ledger",
                    ledger,
                    "--arm-id",
                    "o5",
                    "--host-profile",
                    "320vcpu_a3_910c",
                    "--image-ref",
                    "quay.io/ascend/vllm-ascend@sha256:e0f475377da43058",
                    "--tok-s-per-die",
                    "287.5",
                    "--json",
                ]
            )
            self.assertEqual(rc, 0)
            rc2 = cli_main(["campaign", "frontier", "--ledger", ledger, "--host-profile", "320vcpu_a3_910c", "--json"])
            self.assertEqual(rc2, 0)
            rc3 = cli_main(["campaign", "frontier", "--ledger", ledger, "--host-profile", "320vcpu_a3_910c"])
            self.assertEqual(rc3, 0)

        # Verify zero-dependency import without torch/vllm
        env = dict(os.environ)
        env["PYTHONPATH"] = str(REPO_ROOT / "sdk" / "mallm_devtools")
        code = (
            "import sys; sys.modules['torch'] = None; sys.modules['vllm'] = None; "
            "import mallm_devtools; assert mallm_devtools.main(['profiles', 'list', '--json']) == 0"
        )
        proc = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True)
        self.assertEqual(proc.returncode, 0, msg=proc.stderr)


if __name__ == "__main__":
    unittest.main()
