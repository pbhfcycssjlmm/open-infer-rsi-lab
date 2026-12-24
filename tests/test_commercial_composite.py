# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Zero-NPU unit tests for unified Commercial Composite Benchmark (CC-Bench v1)."""
from __future__ import annotations

import unittest

from infer_rsi.bench.catalog import audit_feature_bench_coverage, list_benches
from infer_rsi.bench.commercial_composite import (
    CANONICAL_SLICES,
    DATASET_ID,
    EvolutionPoint,
    RequestObservation,
    build_composite_dataset,
    evaluate_goodput,
    validate_apples_to_apples,
)


class TestCommercialCompositeV1(unittest.TestCase):
    def test_slice_weights_sum_to_one_and_deterministic_generation(self) -> None:
        self.assertAlmostEqual(sum(s.weight for s in CANONICAL_SLICES), 1.0, places=6)
        ds1 = build_composite_dataset(total_requests=100, scale_tokens=0.05)
        ds2 = build_composite_dataset(total_requests=100, scale_tokens=0.05)
        self.assertEqual(len(ds1), 100)
        self.assertEqual(ds1, ds2)
        counts = {}
        for r in ds1:
            counts[r.slice_id] = counts.get(r.slice_id, 0) + 1
        self.assertEqual(counts["slice_a_code_agent"], 30)
        self.assertEqual(counts["slice_b_online_chat"], 30)
        self.assertEqual(counts["slice_c_smart_cockpit"], 25)
        self.assertEqual(counts["slice_d_tidal_fault"], 15)
        self.assertTrue(any(r.has_vision_frame for r in ds1 if r.slice_id == "slice_c_smart_cockpit"))

    def test_evaluate_goodput_enforces_per_slice_sla(self) -> None:
        obs = [
            RequestObservation(0, "slice_a_code_agent", True, 1200.0, 40.0, 2000.0, 256),  # pass
            RequestObservation(1, "slice_b_online_chat", True, 900.0, 20.0, 1500.0, 256),  # fail TTFT > 800
            RequestObservation(2, "slice_c_smart_cockpit", True, 600.0, 22.0, 1100.0, 160),  # pass strict TPOT<=25
            RequestObservation(3, "slice_c_smart_cockpit", True, 600.0, 30.0, 1200.0, 160),  # fail strict TPOT>25
            RequestObservation(4, "slice_d_tidal_fault", False, 0.0, 0.0, 500.0, 0, "503"),  # error
        ]
        res = evaluate_goodput(obs, duration_s=2.0, avg_power_w=3200.0)
        self.assertEqual(res["dataset_id"], DATASET_ID)
        self.assertEqual(res["errors"], 1)
        self.assertAlmostEqual(res["offered_qps"], 2.5, places=3)
        self.assertAlmostEqual(res["effective_goodput_qps"], 1.0, places=3)
        self.assertAlmostEqual(res["sla_pass_rate"], 0.4, places=4)
        self.assertEqual(res["per_slice"]["slice_c_smart_cockpit"]["sla_pass_rate"], 0.5)
        self.assertGreater(res["tok_per_mw"], 0.0)

    def test_apples_to_apples_validator_catches_cross_hardware_or_image_mixing(self) -> None:
        base = EvolutionPoint(
            stage_id="B0_stock", label_zh="社区基线", hardware_profile="atlas_a5",
            image_tag="img-20261224", model_id="Qwen4-35B-A3B-w4a8-mxfp", topology="8die-4p4d",
            dataset_id=DATASET_ID, offered_qps=80.0, effective_goodput_qps=32.0,
            sla_pass_rate=0.40, tok_per_mw=180000.0, ttft_p95_ms=4200.0, tpot_p95_ms=42.0,
        )
        s3 = EvolutionPoint(
            stage_id="S3_full", label_zh="三阶段全栈", hardware_profile="atlas_a5",
            image_tag="img-20261224", model_id="Qwen4-35B-A3B-w4a8-mxfp", topology="8die-4p4d",
            dataset_id=DATASET_ID, offered_qps=80.0, effective_goodput_qps=79.2,
            sla_pass_rate=0.99, tok_per_mw=460000.0, ttft_p95_ms=680.0, tpot_p95_ms=16.5,
        )
        bad_a3 = EvolutionPoint(
            stage_id="S2_mixed_a3", label_zh="误混A3", hardware_profile="atlas_a3",
            image_tag="img-20261224", model_id="Qwen4-35B-A3B-w4a8-mxfp", topology="8die-4p4d",
            dataset_id=DATASET_ID, offered_qps=80.0, effective_goodput_qps=60.0,
            sla_pass_rate=0.75, tok_per_mw=260000.0, ttft_p95_ms=1100.0, tpot_p95_ms=24.0,
        )
        self.assertTrue(validate_apples_to_apples([base, s3])["ok"])
        check_bad = validate_apples_to_apples([base, bad_a3])
        self.assertFalse(check_bad["ok"])
        self.assertIn("hardware_profile", check_bad["errors"][0])

    def test_catalog_registration_and_dual_track_coverage(self) -> None:
        ids = {b["bench_id"] for b in list_benches(track="commercial")}
        self.assertIn("comm_commercial_composite_v1", ids)
        self.assertTrue(audit_feature_bench_coverage()["ok"])


if __name__ == "__main__":
    unittest.main()
