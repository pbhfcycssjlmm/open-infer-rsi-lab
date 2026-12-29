# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unit tests for CC-Bench v2 composite scorecard (3-dim SLA-first, zero rigid cliffs)."""
from __future__ import annotations

import unittest

from infer_rsi.bench.cc_scorecard import (
    COMPOSITE_LADDER,
    DIMENSIONS,
    LADDER_BY_ID,
    Anchor,
    SubMeasurement,
    build_leaderboard,
    build_scorecard,
    build_stacked_bar,
    compare_scorecards,
    confidence_for,
    grade_for,
    score_efficiency,
    score_sla,
    score_subdataset,
    score_throughput,
)

PROFILE = "atlas_a5_950dt_8die"


def _meas(sub_id: str, **kw) -> SubMeasurement:
    base = dict(
        sub_id=sub_id,
        hardware_profile=PROFILE,
        offered_qps=24.0,
        effective_goodput_qps=20.0,
        sla_pass_rate=0.95,
        ttft_p95_ms=400.0,
        tpot_p95_ms=15.0,
        tok_per_mw=1_800_000.0,
        errors=0,
        total_requests=200,
        rounds=3,
        spread_pct=5.0,
        num_dies=8,
    )
    base.update(kw)
    return SubMeasurement(**base)


class TestScoringPrimitives(unittest.TestCase):
    def test_errors_affect_sla_smoothly_without_cliff_zero(self) -> None:
        sub = LADDER_BY_ID["basic_short_chat"]
        # 1 error out of 200 -> 99.5% SLA pass rate -> high score, not cliff-zero
        row = score_subdataset(sub, _meas(sub.sub_id, errors=1, sla_pass_rate=0.995))
        self.assertGreater(row["sub_score"], 80.0)
        self.assertEqual(row["measured"]["errors"], 1)

    def test_throughput_is_per_die_normalized_and_uncapped(self) -> None:
        sub = LADDER_BY_ID["basic_short_chat"]
        # At ref_goodput_per_die, half-saturation scores exactly 50.0 regardless of die count
        s4 = score_throughput(_meas(sub.sub_id, effective_goodput_qps=sub.ref_goodput_per_die * 4, num_dies=4), sub)
        s8 = score_throughput(_meas(sub.sub_id, effective_goodput_qps=sub.ref_goodput_per_die * 8, num_dies=8), sub)
        self.assertEqual(s4, 50.0)
        self.assertEqual(s8, 50.0)
        # Strictly monotonic without hard ceiling
        s_hi = score_throughput(_meas(sub.sub_id, effective_goodput_qps=sub.ref_goodput_per_die * 32, num_dies=8), sub)
        s_higher = score_throughput(_meas(sub.sub_id, effective_goodput_qps=sub.ref_goodput_per_die * 64, num_dies=8), sub)
        self.assertGreater(s_higher, s_hi)
        self.assertLess(s_higher, 100.0)
        custom = Anchor(sub_id=sub.sub_id, hardware_profile=PROFILE, ref_goodput_qps=2.0, ref_tok_per_mw=1_000_000.0)
        self.assertEqual(score_throughput(_meas(sub.sub_id, effective_goodput_qps=16.0, num_dies=8), sub, custom), 50.0)

    def test_efficiency_omits_cleanly_when_power_unsampled(self) -> None:
        sub = LADDER_BY_ID["basic_short_chat"]
        m = _meas(sub.sub_id, tok_per_mw=0.0)
        self.assertIsNone(score_efficiency(m, sub))
        row = score_subdataset(sub, m)
        self.assertIsNone(row["dimensions"]["efficiency"])
        self.assertGreater(row["sub_score"], 50.0)

    def test_confidence_is_decoupled_from_score(self) -> None:
        sub = LADDER_BY_ID["basic_short_chat"]
        r1 = score_subdataset(sub, _meas(sub.sub_id, rounds=1, effective_goodput_qps=40.0, num_dies=8, sla_pass_rate=1.0, tok_per_mw=2_400_000.0))
        r3 = score_subdataset(sub, _meas(sub.sub_id, rounds=3, effective_goodput_qps=40.0, num_dies=8, sla_pass_rate=1.0, tok_per_mw=2_400_000.0))
        self.assertEqual(r1["confidence"], "low")
        self.assertEqual(r3["confidence"], "high")
        self.assertEqual(r1["sub_score"], r3["sub_score"])
        self.assertGreater(r1["sub_score"], 85.0)

    def test_grade_bands_and_confidence_levels(self) -> None:
        self.assertEqual(grade_for(95.0), "S")
        self.assertEqual(grade_for(85.0), "A")
        self.assertEqual(grade_for(72.0), "B")
        self.assertEqual(grade_for(60.0), "C")
        self.assertEqual(grade_for(20.0), "D")
        self.assertEqual(confidence_for(_meas("x", rounds=1)), "low")
        self.assertEqual(confidence_for(_meas("x", rounds=2, spread_pct=20.0)), "medium")
        self.assertEqual(confidence_for(_meas("x", rounds=3, spread_pct=8.0)), "high")


class TestScorecard(unittest.TestCase):
    def _card(self, hw: str = PROFILE, **kw):
        subs = list(COMPOSITE_LADDER)
        meas = [_meas(s.sub_id, hardware_profile=hw, **kw) for s in subs]
        return build_scorecard(subs, meas, hardware_profile=hw, service_label=f"svc-{hw}")

    def test_ladder_is_commercial_and_ordered_simple_to_complex(self) -> None:
        tiers = [s.tier for s in COMPOSITE_LADDER]
        self.assertEqual(tiers, sorted(tiers))
        self.assertGreater(COMPOSITE_LADDER[-1].difficulty, COMPOSITE_LADDER[0].difficulty)
        for s in COMPOSITE_LADDER:
            self.assertTrue(s.drilldown_tech_bench, f"{s.sub_id} missing technical drilldown link")

    def test_scorecard_reports_3_core_dimensions_and_verdicts(self) -> None:
        sc = self._card()
        self.assertEqual(set(sc["dimensions"]), set(DIMENSIONS))
        self.assertEqual(set(DIMENSIONS), {"sla", "throughput", "efficiency"})
        for dim, d in sc["dimensions"].items():
            self.assertTrue(d["verdict_zh"], f"{dim} missing text verdict")

    def test_leaderboard_normalizes_best_to_100_per_subdataset(self) -> None:
        subs = list(COMPOSITE_LADDER)
        entries = [
            {"entry_id": "s1", "service_label": "S1 Stock", "hardware_profile": PROFILE,
             "measurements": [_meas(s.sub_id, effective_goodput_qps=4.0, tok_per_mw=500_000.0, num_dies=8) for s in subs]},
            {"entry_id": "s3", "service_label": "S3 Opt", "hardware_profile": PROFILE,
             "measurements": [_meas(s.sub_id, effective_goodput_qps=32.0, tok_per_mw=2_000_000.0, num_dies=8) for s in subs]},
            {"entry_id": "h800", "service_label": "H800 4-GPU", "hardware_profile": "nvidia_h800_141gb_hbm3e_2p2d",
             "measurements": [_meas(s.sub_id, effective_goodput_qps=16.0, tok_per_mw=1_000_000.0, num_dies=4, hardware_profile="nvidia_h800_141gb_hbm3e_2p2d") for s in subs]},
        ]
        lb = build_leaderboard(subs, entries)
        by_id = {e["entry_id"]: e for e in lb["entries"]}
        # s3 (32/8 = 4 QPS/die) and h800 (16/4 = 4 QPS/die) tie at 100.0 throughput!
        self.assertEqual(by_id["s3"]["dimensions"]["throughput"]["score"], 100.0)
        self.assertEqual(by_id["h800"]["dimensions"]["throughput"]["score"], 100.0)
        self.assertEqual(by_id["s1"]["dimensions"]["throughput"]["score"], 12.5)
        self.assertEqual(by_id["s3"]["dimensions"]["efficiency"]["score"], 100.0)
        self.assertEqual(by_id["h800"]["dimensions"]["efficiency"]["score"], 50.0)
        self.assertEqual(by_id["s3"]["rank"], 1)

    def test_stacked_bar_segments_sum_exactly_without_distortion(self) -> None:
        sc = self._card(rounds=1, effective_goodput_qps=35.0, sla_pass_rate=1.0, tok_per_mw=2_500_000.0)
        bar = build_stacked_bar(sc)
        self.assertAlmostEqual(sum(g["contribution"] for g in bar["segments"]), sc["composite_score"], places=1)
        self.assertEqual(len({g["color"] for g in bar["segments"]}), len(bar["segments"]))
        for prev, nxt in zip(bar["segments"], bar["segments"][1:]):
            self.assertAlmostEqual(prev["end"], nxt["start"], places=1)

    def test_harder_subdataset_moves_composite_more(self) -> None:
        subs = list(COMPOSITE_LADDER)
        meas = [_meas(s.sub_id) for s in subs]
        base = build_scorecard(subs, meas, hardware_profile=PROFILE, service_label="base")
        m_easy = [m if m.sub_id != "basic_short_chat" else _meas("basic_short_chat", sla_pass_rate=0.4) for m in meas]
        m_hard = [m if m.sub_id != "high_tidal_phase_shift" else _meas("high_tidal_phase_shift", sla_pass_rate=0.4) for m in meas]
        d_easy = base["composite_score"] - build_scorecard(subs, m_easy, hardware_profile=PROFILE, service_label="e")["composite_score"]
        d_hard = base["composite_score"] - build_scorecard(subs, m_hard, hardware_profile=PROFILE, service_label="h")["composite_score"]
        self.assertGreater(d_hard, d_easy)

    def test_compare_supports_both_same_and_cross_hardware(self) -> None:
        a5 = self._card(hw="atlas_a5_950dt_8die", effective_goodput_qps=32.0, num_dies=8)
        h800 = self._card(hw="nvidia_h800_141gb_hbm3e_2p2d", effective_goodput_qps=12.0, num_dies=4)
        cmp_cross = compare_scorecards(h800, a5)
        self.assertTrue(cmp_cross["cross_hardware"])
        self.assertGreater(cmp_cross["composite_delta"], 0.0)
        self.assertIn("跨硬件", cmp_cross["verdict_zh"])
        a5_base = self._card(hw="atlas_a5_950dt_8die", effective_goodput_qps=10.0, num_dies=8)
        cmp_same = compare_scorecards(a5_base, a5)
        self.assertFalse(cmp_same["cross_hardware"])
        self.assertIn("同硬件", cmp_same["verdict_zh"])

    def test_compare_scorecards_handles_unsampled_none_efficiency(self) -> None:
        base = self._card(tok_per_mw=0.0, effective_goodput_qps=8.0)
        cand = self._card(tok_per_mw=0.0, effective_goodput_qps=16.0)
        cmp_res = compare_scorecards(base, cand)
        self.assertIsNone(cmp_res["per_dimension"]["efficiency"]["base"])
        self.assertIsNone(cmp_res["per_dimension"]["efficiency"]["cand"])
        self.assertIsNone(cmp_res["per_dimension"]["efficiency"]["delta"])
        self.assertGreater(cmp_res["composite_delta"], 0.0)

    def test_half_up_rounding_matches_js_tofixed1(self) -> None:
        from infer_rsi.bench.cc_scorecard import _fmt1

        self.assertEqual(_fmt1(81.25), "81.3")
        self.assertEqual(_fmt1(95.05), "95.1")

    def test_tco_cost_map_and_ultra_low_latency_profile_re_rank_fairly(self) -> None:
        from infer_rsi.bench.cc_scorecard import DEFAULT_HW_RELATIVE_COST, build_leaderboard

        def mk_ms(hw: str, qps: float, tpot: float, mw: float) -> list[SubMeasurement]:
            return [
                SubMeasurement(
                    sub_id=s.sub_id,
                    hardware_profile=hw,
                    offered_qps=qps,
                    effective_goodput_qps=qps,
                    sla_pass_rate=0.95,
                    ttft_p95_ms=700.0,
                    tpot_p95_ms=tpot,
                    tok_per_mw=mw,
                    errors=0,
                    total_requests=100,
                    num_dies=8,
                )
                for s in COMPOSITE_LADDER
            ]

        entries = [
            {"entry_id": "h800", "service_label": "H800", "hardware_profile": "nvidia_h800_141g_8die", "measurements": mk_ms("nvidia_h800_141g_8die", 48.0, 22.0, 2_000_000.0)},
            {"entry_id": "a5", "service_label": "A5", "hardware_profile": "atlas_a5_950dt_8die", "measurements": mk_ms("atlas_a5_950dt_8die", 40.0, 11.5, 1_500_000.0)},
        ]
        # Pure performance standard: H800 leads slightly on raw QPS & MW
        perf = build_leaderboard(COMPOSITE_LADDER, entries)
        self.assertEqual(perf["entries"][0]["entry_id"], "h800")
        # TCO cost-performance (A5 = 0.55x H800): A5 leads on Goodput/TCO!
        tco = build_leaderboard(COMPOSITE_LADDER, entries, hw_cost_map=DEFAULT_HW_RELATIVE_COST)
        self.assertEqual(tco["entries"][0]["entry_id"], "a5")
        self.assertGreater(tco["entries"][0]["subdatasets"][0]["goodput_per_tco"], tco["entries"][1]["subdatasets"][0]["goodput_per_tco"])
        # Ultra-low-latency (TPOT <= 15ms) pure performance: A5 (11.5ms) beats H800 (22ms) with zero price discount!
        ull = build_leaderboard(COMPOSITE_LADDER, entries, sla_profile="ultra_low_latency")
        self.assertEqual(ull["entries"][0]["entry_id"], "a5")
        self.assertGreater(ull["entries"][0]["dimensions"]["sla"]["score"], ull["entries"][1]["dimensions"]["sla"]["score"])

    def test_qwen4_exam_profile_excludes_coding_agent_and_keeps_full8_archive(self) -> None:
        from infer_rsi.bench.cc_scorecard import EXAM_PROFILES, ladder_for_exam

        qwen4_subs = ladder_for_exam("qwen4_multimodal_online")
        full8_subs = ladder_for_exam("full_8_suite")
        self.assertEqual(len(qwen4_subs), 7)
        self.assertEqual(len(full8_subs), 8)
        self.assertNotIn("adv_code_agent", {s.sub_id for s in qwen4_subs})
        self.assertIn("adv_code_agent", EXAM_PROFILES["qwen4_multimodal_online"]["excluded_sub_ids"])
        meas = [_meas(s.sub_id) for s in full8_subs]
        sc7 = build_scorecard(list(qwen4_subs), meas, hardware_profile=PROFILE, service_label="qwen4-7sub")
        self.assertEqual(sc7["subdataset_count"], 7)
        with self.assertRaises(ValueError):
            ladder_for_exam("nonexistent_exam")

    def test_build_leaderboard_flags_mixed_warmup_cohort_warning(self) -> None:
        subs = list(COMPOSITE_LADDER)
        warm_ent = {
            "entry_id": "s62_warm",
            "service_label": "Warmed",
            "hardware_profile": PROFILE,
            "metadata": {"mm_warmup_frames": 8, "mm_warmup_per_prefill": 2},
            "measurements": [_meas(s.sub_id) for s in subs],
        }
        cold_ent = {
            "entry_id": "s61_cold",
            "service_label": "Cold",
            "hardware_profile": PROFILE,
            "measurements": [_meas(s.sub_id) for s in subs],
        }
        lb_mixed = build_leaderboard(subs, [warm_ent, cold_ent])
        self.assertEqual([w["code"] for w in lb_mixed["warnings"]], ["MIXED_WARMUP_COHORT"])
        self.assertEqual(lb_mixed["warnings"][0]["severity"], "should_fix")

        lb_same = build_leaderboard(subs, [warm_ent, {**warm_ent, "entry_id": "s63_warm"}])
        self.assertEqual(lb_same["warnings"], [])


if __name__ == "__main__":
    unittest.main()
