# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unit tests for the CC-Bench v2 composite scorecard (zero-NPU, pure functions)."""
from __future__ import annotations

import unittest

from infer_rsi.bench.cc_scorecard import (
    COMPOSITE_LADDER,
    LADDER_BY_ID,
    Anchor,
    SubMeasurement,
    build_scorecard,
    build_stacked_bar,
    compare_scorecards,
    confidence_for,
    grade_for,
    score_latency,
    score_quality,
    score_reliability,
    score_subdataset,
)

PROFILE = "atlas_a5_950dt_8die"


def _meas(sub_id: str, **kw) -> SubMeasurement:
    base = dict(
        sub_id=sub_id,
        hardware_profile=PROFILE,
        offered_qps=30.0,
        effective_goodput_qps=18.0,
        sla_pass_rate=0.95,
        ttft_p95_ms=500.0,
        tpot_p95_ms=20.0,
        tok_per_mw=900_000.0,
        errors=0,
        total_requests=200,
        rounds=3,
        spread_pct=5.0,
    )
    base.update(kw)
    return SubMeasurement(**base)


def _anchor(sub_id: str, calibrated: bool = True) -> Anchor:
    return Anchor(
        sub_id=sub_id,
        hardware_profile=PROFILE,
        ref_goodput_qps=20.0,
        ref_tok_per_mw=1_000_000.0,
        rounds=3,
        calibrated=calibrated,
    )


class TestScoringPrimitives(unittest.TestCase):
    def test_latency_headroom_scales_with_worst_axis(self) -> None:
        sub = LADDER_BY_ID["basic_short_chat"]
        self.assertEqual(score_latency(_meas(sub.sub_id, ttft_p95_ms=sub.ttft_sla_ms * 0.5,
                                             tpot_p95_ms=sub.tpot_sla_ms * 0.5), sub), 100.0)
        self.assertEqual(score_latency(_meas(sub.sub_id, ttft_p95_ms=sub.ttft_sla_ms * 1.01), sub), 0.0)

    def test_zero_error_subdataset_scores_zero_on_first_error(self) -> None:
        sub = LADDER_BY_ID["basic_short_chat"]
        self.assertEqual(score_reliability(_meas(sub.sub_id, errors=1), sub), 0.0)

    def test_fault_injection_lost_packets_scores_zero(self) -> None:
        sub = LADDER_BY_ID["high_tidal_burst"]
        self.assertEqual(score_reliability(_meas(sub.sub_id, lost_packets=1), sub), 0.0)

    def test_quality_penalises_degenerate_and_truncated(self) -> None:
        self.assertEqual(score_quality(_meas("x")), 100.0)
        self.assertLess(score_quality(_meas("x", degenerate_ratio=0.5)), 100.0)
        self.assertLess(score_quality(_meas("x", truncated_ratio=0.2)), 100.0)

    def test_single_round_is_low_confidence(self) -> None:
        self.assertEqual(confidence_for(_meas("x", rounds=1)), "low")
        self.assertEqual(confidence_for(_meas("x", rounds=2, spread_pct=20.0)), "medium")
        self.assertEqual(confidence_for(_meas("x", rounds=3, spread_pct=5.0)), "high")

    def test_uncalibrated_anchor_excludes_dimension(self) -> None:
        sub = LADDER_BY_ID["basic_short_chat"]
        row = score_subdataset(sub, _meas(sub.sub_id), _anchor(sub.sub_id, calibrated=False))
        self.assertIsNone(row["dimensions"]["throughput"])
        self.assertIsNone(row["dimensions"]["efficiency"])
        self.assertIn("throughput", row["uncalibrated_dimensions"])

    def test_low_confidence_cannot_reach_grade_a(self) -> None:
        sub = LADDER_BY_ID["basic_short_chat"]
        row = score_subdataset(sub, _meas(sub.sub_id, rounds=1, spread_pct=0.0), _anchor(sub.sub_id))
        self.assertEqual(row["confidence"], "low")
        self.assertLessEqual(row["sub_score"], 79.9)
        self.assertNotIn(row["grade"], ("A", "S"))

    def test_sub_id_mismatch_is_rejected(self) -> None:
        sub = LADDER_BY_ID["basic_short_chat"]
        with self.assertRaises(ValueError):
            score_subdataset(sub, _meas("other"), None)

    def test_grade_bands(self) -> None:
        self.assertEqual(grade_for(95.0), "S")
        self.assertEqual(grade_for(85.0), "A")
        self.assertEqual(grade_for(75.0), "B")
        self.assertEqual(grade_for(60.0), "C")
        self.assertEqual(grade_for(10.0), "D")


class TestScorecard(unittest.TestCase):
    def _card(self, **kw):
        subs = list(COMPOSITE_LADDER)
        meas = [_meas(s.sub_id, **kw) for s in subs]
        anchors = [_anchor(s.sub_id) for s in subs]
        return build_scorecard(subs, meas, anchors, hardware_profile=PROFILE, service_label="svc")

    def test_ladder_is_ordered_simple_to_complex(self) -> None:
        tiers = [s.tier for s in COMPOSITE_LADDER]
        self.assertEqual(tiers, sorted(tiers))
        self.assertGreater(COMPOSITE_LADDER[-1].difficulty, COMPOSITE_LADDER[0].difficulty)

    def test_scorecard_reports_composite_and_dimensions(self) -> None:
        sc = self._card()
        self.assertGreaterEqual(sc["composite_score"], 0.0)
        self.assertLessEqual(sc["composite_score"], 100.0)
        self.assertEqual(set(sc["dimensions"]), {"sla", "latency", "throughput", "efficiency", "reliability", "quality"})
        for dim, d in sc["dimensions"].items():
            self.assertTrue(d["verdict_zh"], f"{dim} missing text verdict")

    def test_stacked_bar_segments_sum_to_composite(self) -> None:
        sc = self._card()
        bar = build_stacked_bar(sc)
        total = sum(g["contribution"] for g in bar["segments"])
        self.assertAlmostEqual(total, sc["composite_score"], places=1)
        self.assertEqual(bar["segments"][0]["start"], 0.0)
        for prev, nxt in zip(bar["segments"], bar["segments"][1:]):
            self.assertAlmostEqual(prev["end"], nxt["start"], places=1)

    def test_stacked_bar_segments_have_distinct_colors(self) -> None:
        colors = [g["color"] for g in build_stacked_bar(self._card())["segments"]]
        self.assertEqual(len(colors), len(set(colors)))

    def test_harder_subdataset_moves_composite_more(self) -> None:
        subs = list(COMPOSITE_LADDER)
        meas = [_meas(s.sub_id) for s in subs]
        anchors = [_anchor(s.sub_id) for s in subs]
        base = build_scorecard(subs, meas, anchors, hardware_profile=PROFILE, service_label="base")
        easy, hard = "basic_short_chat", "high_soak_elasticity"
        m2 = [m if m.sub_id != easy else _meas(easy, sla_pass_rate=0.5) for m in meas]
        easy_drop = base["composite_score"] - build_scorecard(subs, m2, anchors, hardware_profile=PROFILE, service_label="e")["composite_score"]
        m3 = [m if m.sub_id != hard else _meas(hard, sla_pass_rate=0.5) for m in meas]
        hard_drop = base["composite_score"] - build_scorecard(subs, m3, anchors, hardware_profile=PROFILE, service_label="h")["composite_score"]
        self.assertGreater(hard_drop, easy_drop)

    def test_missing_measurement_is_rejected(self) -> None:
        subs = list(COMPOSITE_LADDER)
        meas = [_meas(s.sub_id) for s in subs][:-1]
        with self.assertRaises(ValueError):
            build_scorecard(subs, meas, [], hardware_profile=PROFILE, service_label="svc")

    def test_cross_profile_measurement_is_refused(self) -> None:
        subs = list(COMPOSITE_LADDER)
        meas = [_meas(s.sub_id) for s in subs]
        meas[0] = _meas(subs[0].sub_id, hardware_profile="nvidia_h800_141gb_hbm3e_2p2d")
        with self.assertRaises(ValueError):
            build_scorecard(subs, meas, [], hardware_profile=PROFILE, service_label="svc")

    def test_foreign_hardware_anchor_is_refused_not_uncalibrated(self) -> None:
        subs = list(COMPOSITE_LADDER)
        meas = [_meas(s.sub_id) for s in subs]
        anchors = [
            Anchor(
                sub_id=subs[0].sub_id,
                hardware_profile="nvidia_h800_141gb_hbm3e_2p2d",
                ref_goodput_qps=1.0,
                ref_tok_per_mw=1.0,
                calibrated=True,
            )
        ]
        with self.assertRaisesRegex(ValueError, "anchor hardware mismatch"):
            build_scorecard(subs, meas, anchors, hardware_profile=PROFILE, service_label="svc")

    def test_absent_anchor_remains_uncalibrated(self) -> None:
        subs = list(COMPOSITE_LADDER)
        meas = [_meas(s.sub_id) for s in subs]
        card = build_scorecard(subs, meas, [], hardware_profile=PROFILE, service_label="svc")
        self.assertIn("throughput", card["uncalibrated_dimensions"])

    def test_compare_refuses_cross_hardware(self) -> None:
        base = self._card()
        other = dict(base, hardware_profile="nvidia_h800_141gb_hbm3e_2p2d")
        with self.assertRaises(ValueError):
            compare_scorecards(base, other)

    def test_compare_reports_per_dimension_and_subdataset(self) -> None:
        base = self._card()
        subs = list(COMPOSITE_LADDER)
        meas = [_meas(s.sub_id, sla_pass_rate=0.99, effective_goodput_qps=19.5) for s in subs]
        anchors = [_anchor(s.sub_id) for s in subs]
        cand = build_scorecard(subs, meas, anchors, hardware_profile=PROFILE, service_label="cand")
        cmp = compare_scorecards(base, cand)
        self.assertEqual(cmp["hardware_profile"], PROFILE)
        self.assertIn("sla", cmp["per_dimension"])
        self.assertEqual(len(cmp["per_subdataset"]), len(subs))

    def test_compare_refuses_loosened_anchor(self) -> None:
        base = self._card()
        cand = self._card()
        row = dict(cand["subdatasets"][0])
        row["anchor"] = dict(row["anchor"], ref_goodput_qps=1.0)
        cand["subdatasets"] = [row] + cand["subdatasets"][1:]
        with self.assertRaisesRegex(ValueError, "anchor mismatch"):
            compare_scorecards(base, cand)

    def test_compare_refuses_subset_scorecards(self) -> None:
        base = self._card()
        cand = dict(self._card())
        cand["subdatasets"] = cand["subdatasets"][:-1]
        with self.assertRaisesRegex(ValueError, "sub-dataset set mismatch"):
            compare_scorecards(base, cand)

    def test_low_confidence_stacked_bar_sums_to_capped_total(self) -> None:
        subs = list(COMPOSITE_LADDER)
        meas = [_meas(s.sub_id, rounds=1, spread_pct=0.0) for s in subs]
        anchors = [_anchor(s.sub_id) for s in subs]
        card = build_scorecard(subs, meas, anchors, hardware_profile=PROFILE, service_label="low")
        self.assertEqual(card["confidence"], "low")
        self.assertLessEqual(card["composite_score"], 79.9)
        bar = build_stacked_bar(card)
        self.assertAlmostEqual(sum(g["contribution"] for g in bar["segments"]), bar["total"], places=1)
        self.assertAlmostEqual(bar["segments"][-1]["end"], bar["total"], places=1)


if __name__ == "__main__":
    unittest.main()
