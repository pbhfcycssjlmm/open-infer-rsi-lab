# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Contract tests for Benchmark v3 scorecard fairness, MFU/MBU physics, and verify_submission hard gates."""
from __future__ import annotations

import unittest
from unittest.mock import patch

from infer_rsi.bench import verify_submission as vs
from infer_rsi.bench.cc_scorecard import (
    AD6_LADDER,
    AD6_LADDER_BY_ID,
    SubMeasurement,
    build_scorecard,
    compute_mfu_mbu,
    score_subdataset,
    score_throughput,
)
from infer_rsi.bench.saturation_probe import (
    HARDWARE_PRESETS,
    MODEL_PRESETS,
    WORKLOAD_PRESETS,
    precompute_capacity_envelope,
    sample_hardware_telemetry,
)


def _ad6_meas(sub_id: str, hw: str = "atlas_a3_910c_16die", *, dies: int = 16, qps: float = 16.0, tok_per_mw: float = 0.0) -> SubMeasurement:
    return SubMeasurement(
        sub_id=sub_id,
        hardware_profile=hw,
        offered_qps=qps,
        effective_goodput_qps=qps,
        sla_pass_rate=0.90,
        ttft_p95_ms=500.0,
        tpot_p95_ms=15.0,
        tok_per_mw=tok_per_mw,
        errors=0,
        total_requests=288,
        rounds=3,
        spread_pct=3.0,
        num_dies=dies,
    )


class TestBenchV3ScorecardAndGates(unittest.TestCase):
    def test_efficiency_never_renormalizes_service_composite(self) -> None:
        sub = AD6_LADDER_BY_ID["ad_1_short_cmd"]
        r_no_pwr = score_subdataset(sub, _ad6_meas(sub.sub_id, tok_per_mw=0.0))
        r_with_pwr = score_subdataset(sub, _ad6_meas(sub.sub_id, tok_per_mw=5_000_000.0))
        self.assertIsNone(r_no_pwr["dimensions"]["efficiency"])
        self.assertIsNotNone(r_with_pwr["dimensions"]["efficiency"])
        # Identical SLA + throughput MUST yield identical main service score regardless of power telemetry.
        self.assertEqual(r_no_pwr["sub_score"], r_with_pwr["sub_score"])
        self.assertEqual(r_no_pwr["service_score"], r_with_pwr["service_score"])
        self.assertIsNotNone(r_with_pwr["sub_score_with_efficiency"])
        self.assertIsNone(r_no_pwr["sub_score_with_efficiency"])

        sc_a = build_scorecard(list(AD6_LADDER), [_ad6_meas(s.sub_id, tok_per_mw=0.0) for s in AD6_LADDER],
                               hardware_profile="atlas_a3_910c_16die", service_label="no-pwr", unit_mode="card")
        sc_b = build_scorecard(list(AD6_LADDER), [_ad6_meas(s.sub_id, tok_per_mw=5_000_000.0) for s in AD6_LADDER],
                               hardware_profile="atlas_a3_910c_16die", service_label="with-pwr", unit_mode="card")
        self.assertTrue(sc_a["efficiency_decoupled"])
        self.assertEqual(sc_a["composite_score"], sc_b["composite_score"])
        self.assertIsNone(sc_a["composite_with_efficiency_score"])
        self.assertIsNotNone(sc_b["composite_with_efficiency_score"])

    def test_unit_mode_card_uses_ref_goodput_per_card(self) -> None:
        sub = AD6_LADDER_BY_ID["ad_1_short_cmd"]
        # 16 dies A3 = 8 cards; 24 QPS / 8 cards == 3.0 == ref_goodput_per_card -> 50.0 exactly.
        m = _ad6_meas(sub.sub_id, hw="atlas_a3_910c_16die", dies=16, qps=24.0)
        self.assertEqual(score_throughput(m, sub, unit_mode="card"), 50.0)
        # Same total QPS in die mode: 24 / 16 == 1.5 == ref_goodput_per_die -> 50.0 exactly.
        self.assertEqual(score_throughput(m, sub, unit_mode="die"), 50.0)

    def test_ad3_vision_metadata_and_sla_are_physically_grounded(self) -> None:
        ad3 = AD6_LADDER_BY_ID["ad_3_vision_cockpit"]
        self.assertGreaterEqual(ad3.input_tokens[1], 8192)
        self.assertGreaterEqual(ad3.ttft_sla_ms, 2000.0)
        self.assertGreater(ad3.itl_sla_ms, 0.0)

    def test_compute_mfu_mbu_scales_with_sequence_length(self) -> None:
        short = compute_mfu_mbu(
            "atlas_a3_910c_16die", num_dies=16, prompt_tok_s=1000.0, output_tok_s=2000.0,
            tpot_p95_ms=25.0, model_profile="qwen4-35b-a3b", avg_seq_len=256.0,
        )
        long_ctx = compute_mfu_mbu(
            "atlas_a3_910c_16die", num_dies=16, prompt_tok_s=1000.0, output_tok_s=2000.0,
            tpot_p95_ms=25.0, model_profile="qwen4-35b-a3b", avg_seq_len=16384.0,
        )
        self.assertGreater(long_ctx["decode_mbu_pct"], short["decode_mbu_pct"])

    def test_verify_submission_rejects_apc_reset_failures_and_diversity_fail(self) -> None:
        from tests.test_verify_submission import _make_b_style_scorecard

        card = _make_b_style_scorecard(include_v21_provenance=True)
        card["metadata"]["apc_reset_failures"] = 2
        res = vs.audit_result_payload(card)
        self.assertFalse(res["passed"])
        self.assertIn("apc_reset_failures must be 0", "\n".join(res["failures"]))

        card2 = _make_b_style_scorecard(include_v21_provenance=True)
        card2["concurrency"] = 64
        card2["metadata"]["arrival_mode"] = "closed_loop"
        res2 = vs.audit_result_payload(card2, require_steady_state=True)
        self.assertFalse(res2["passed"])
        self.assertIn("closed-loop wave depth", "\n".join(res2["failures"]))

    def test_saturation_probe_has_no_arbitrary_coloc_penalty_and_uses_so_power(self) -> None:
        wl = WORKLOAD_PRESETS["cc_bench_v2_composite"]
        a5_pd = precompute_capacity_envelope(HARDWARE_PRESETS["atlas_a5_950dt_8die_5p3d"], MODEL_PRESETS["qwen4_35b_a3b"], wl)
        a5_dp = precompute_capacity_envelope(HARDWARE_PRESETS["atlas_a5_950dt_8die_dp8"], MODEL_PRESETS["qwen4_35b_a3b"], wl)
        # Without arbitrary 0.28 factor, colocated theoretical envelope stays within physical order of magnitude.
        self.assertGreater(a5_dp["c_theoretical_max"], a5_pd["c_theoretical_max"] * 0.5)
        with patch("infer_rsi.bench.power_telemetry.sample_npu_power_once", return_value=(1234.5, "dcmi")):
            tel = sample_hardware_telemetry("ascend")
            self.assertEqual(tel["avg_power_w"], 1234.5)


if __name__ == "__main__":
    unittest.main()
