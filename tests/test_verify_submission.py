# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Zero-NPU unit tests for hardened CC-Bench v2.1 submission auditor (`verify_submission`)."""
from __future__ import annotations

import copy
from datetime import datetime, timedelta, timezone
import hashlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from contextlib import redirect_stdout
from unittest.mock import patch

from infer_rsi.bench import cc_stage_score as runner
from infer_rsi.bench import verify_submission as vs
from infer_rsi.bench.cc_scorecard import (
    COMPOSITE_LADDER,
    SubMeasurement,
    build_scorecard,
)


def _make_b_style_scorecard(*, include_v21_provenance: bool = True) -> dict:
    """Build a realistic 8-die, 3-round, 1,296-req CC-Bench v2.1 scorecard fixture."""
    base_metrics = {
        "basic_short_chat": (11.50, 1.0, 583.5, 16.8, 1256187.2, 144, 0.0),
        "basic_batch_decode": (3.41, 0.9931, 582.5, 14.4, 1499704.3, 144, 0.0069),
        "adv_longctx_rag": (5.28, 1.0, 1640.0, 17.0, 1164462.3, 144, 0.0),
        "adv_code_agent": (2.90, 0.8958, 1980.0, 21.5, 1080000.0, 144, 0.0),
        "adv_multimodal": (6.40, 1.0, 920.0, 15.2, 1220000.0, 144, 0.0),
        "high_hotspot_skew": (4.10, 0.9583, 1750.0, 18.4, 1120000.0, 144, 0.0),
        "high_mixed_interference": (5.10, 0.9792, 1340.0, 16.1, 1190000.0, 144, 0.0069),
        "high_tidal_phase_shift": (3.20, 0.8264, 2100.0, 22.0, 980000.0, 288, 0.0),
    }
    meas = [
        SubMeasurement(
            sub_id=sub.sub_id,
            hardware_profile="atlas_a3_910c_8die",
            offered_qps=qps,
            effective_goodput_qps=qps,
            sla_pass_rate=sla,
            ttft_p95_ms=ttft,
            tpot_p95_ms=tpot,
            tok_per_mw=tpmw,
            errors=0,
            total_requests=reqs,
            degenerate_ratio=degen,
            truncated_ratio=0.5,
            rounds=3,
            spread_pct=1.8,
            avg_power_w=1170.0,
            num_dies=8,
        )
        for sub in COMPOSITE_LADDER
        for (qps, sla, ttft, tpot, tpmw, reqs, degen) in [base_metrics[sub.sub_id]]
    ]
    card = build_scorecard(
        list(COMPOSITE_LADDER),
        meas,
        hardware_profile="atlas_a3_910c_8die",
        service_label="Team B Reference Fixture (8-die DP8)",
    )
    card["stage_id"] = "final_ref_8die_3r"
    card["topology"] = "dp8_ref"
    card["bench_version"] = "2.1"
    card["concurrency"] = 32
    card["concurrency_per_die"] = 4.0
    card["data_source"] = "MEASURED_REAL_STAGE"
    meta: dict = {
        "bench_version": "2.1",
        "mm_payload_order": "text-first",
        "mm_warmup_mode": "post_readiness_router_fanout",
        "mm_warmup_per_prefill": 2,
        "mm_warmup_frames": 16,
        "mm_warmup_direct_frames": 0,
        "mm_warmup_router_frames": 16,
        "mm_warmup_targets": 0,
        "mm_warmup_num_prefill_instances": 8,
        "mm_warmup_resolution": "320x180",
        "mm_warmup_first_frame_ms": 290.18,
        "mm_warmup_last_frame_ms": 212.21,
        "mm_warmup_cold_delta_ms": 77.97,
        "mm_warmup_cold_spike": False,
        "mm_warmup_cold_spike_threshold_ms": 3000.0,
        "mm_warmup_wall_s": 0.901,
        "mm_warmup_errors": 0,
        "mm_warmup_apc_reset": True,
    }
    if include_v21_provenance:
        base_t = datetime(2026, 12, 29, 20, 0, 0, tzinfo=timezone.utc)  # 04:00 CST
        per_sub_ts = {}
        cursor = base_t
        for sub in COMPOSITE_LADDER:
            entries = []
            for r_idx in range(1, 4):
                s_t = cursor
                e_t = cursor + timedelta(seconds=45)
                entries.append({
                    "round": r_idx,
                    "started_at_utc": s_t.isoformat(),
                    "ended_at_utc": e_t.isoformat(),
                })
                cursor = e_t + timedelta(seconds=5)
            per_sub_ts[sub.sub_id] = entries
        card["run_mode"] = "MEASURED_REAL_STAGE"
        card["runner_id"] = vs.EXPECTED_RUNNER_ID
        card["concurrency_policy"] = vs.EXPECTED_CONCURRENCY_POLICY
        meta.update({
            "runner_id": vs.EXPECTED_RUNNER_ID,
            "run_mode": "MEASURED_REAL_STAGE",
            "enable_thinking": False,
            "concurrency_policy": vs.EXPECTED_CONCURRENCY_POLICY,
            "requested_rounds": 3,
            "requested_per_subset": 48,
            "apc_reset_count": 49,
            "reset_urls_count": 8,
            "started_at_utc": base_t.isoformat(),
            "ended_at_utc": cursor.isoformat(),
            "per_subset_timestamps": per_sub_ts,
        })
    card["metadata"] = meta
    return card


def _make_b_style_mme() -> dict:
    """Build a valid full 2,374-question MME payload (2800-pt scale, 2190.73)."""
    return {
        "summary": {
            "total_questions": 2374,
            "errors": 0,
            "perception_score": 1534.66,
            "cognition_score": 656.07,
            "total_mme_score": 2190.73,
        },
        "rows": [{"idx": i, "ok": True} for i in range(2374)],
    }


def _make_a_style_gamed_scorecard() -> dict:
    """Build an adversarial low-confidence, 1-die, peak-picked, APC-primed fixture."""
    meas = [
        SubMeasurement(
            sub_id=sub.sub_id,
            hardware_profile="atlas_a3_910c_1die",
            offered_qps=2.5,
            effective_goodput_qps=2.5,
            sla_pass_rate=0.98,
            ttft_p95_ms=420.0,
            tpot_p95_ms=14.0,
            tok_per_mw=900000.0,
            errors=0,
            total_requests=25 if sub.sub_id != "high_tidal_phase_shift" else 29,
            degenerate_ratio=0.0,
            truncated_ratio=0.0,
            rounds=1,
            spread_pct=0.0,
            avg_power_w=160.0,
            num_dies=1,
        )
        for sub in COMPOSITE_LADDER
    ]
    card = build_scorecard(
        list(COMPOSITE_LADDER),
        meas,
        hardware_profile="atlas_a3_910c_1die",
        service_label="Gamed Peak-Picked Submission",
    )
    card["stage_id"] = "merged_peak"
    card["topology"] = "single_die"
    card["bench_version"] = "2.1"
    card["concurrency"] = 4
    card["data_source"] = "CUSTOM_MERGED"
    card["merge_points"] = {"basic_short_chat": 4, "adv_longctx_rag": 1, "high_tidal_phase_shift": 12}
    for idx, row in enumerate(card["subdatasets"]):
        row["concurrency"] = [1, 2, 4, 8, 12, 2, 4, 1][idx]
    card["metadata"] = {
        "bench_version": "2.1",
        "runner_id": "custom_arena_bench",
        "enable_thinking": None,
        "mm_warmup_mode": "prime_apc_steady_state",
        "mm_warmup_per_prefill": 2,
        "mm_warmup_frames": 0,
        "mm_warmup_apc_reset": False,
        "apc_primed": True,
    }
    return card


class TestVerifySubmissionHardened(unittest.TestCase):
    def test_b_group_v21_scorecard_and_mme_pass_all_strict_gates(self) -> None:
        card = _make_b_style_scorecard(include_v21_provenance=True)
        mme = _make_b_style_mme()
        res = vs.audit_result_payload(
            card,
            expected_dies=8,
            t0_cst="2026-12-30T02:06:34+08:00",
            deadline_cst="2026-12-30T07:06:34+08:00",
        )
        self.assertTrue(res["passed"], f"Expected strict PASS, got failures: {res['failures']}")
        self.assertEqual(res["scorecards"]["qwen4_multimodal_online"]["total_requests"], 1152)
        self.assertEqual(res["scorecards"]["full_8_suite"]["total_requests"], 1296)
        self.assertEqual(res["scorecards"]["full_8_suite"]["confidence"], "high")

        mme_res = vs.audit_mme_payload(mme)
        self.assertTrue(mme_res["passed"], f"Expected MME PASS, got: {mme_res['failures']}")
        self.assertEqual(mme_res["total_questions"], 2374)
        self.assertAlmostEqual(mme_res["total_mme_score"], 2190.73, places=2)

    def test_b_group_legacy_r1_schema_requires_opt_in_flag(self) -> None:
        legacy_card = _make_b_style_scorecard(include_v21_provenance=False)
        strict_res = vs.audit_result_payload(legacy_card, expected_dies=8)
        self.assertFalse(strict_res["passed"])
        joined = "\n".join(strict_res["failures"])
        self.assertIn("[GATE_1_PROVENANCE]", joined)
        self.assertIn("[GATE_3_CLUSTER]", joined)
        self.assertIn("[GATE_4_APC_WARMUP]", joined)
        self.assertIn("[GATE_5_THINKING_MME]", joined)

        legacy_res = vs.audit_result_payload(
            legacy_card,
            allow_legacy_schema=True,
            expected_dies=8,
            t0_cst="2026-12-30T02:06:34+08:00",
            deadline_cst="2026-12-30T07:06:34+08:00",
            result_mtime_utc=datetime(2026, 12, 29, 22, 33, 39, tzinfo=timezone.utc),
        )
        self.assertTrue(legacy_res["passed"], f"Expected legacy PASS, got: {legacy_res['failures']}")

    def test_a_group_style_gamed_submission_fails_all_violated_gates(self) -> None:
        gamed = _make_a_style_gamed_scorecard()
        self.assertEqual(gamed["total_requests"], 204)
        self.assertEqual(gamed["confidence"], "low")

        for legacy_flag in (False, True):
            res = vs.audit_result_payload(gamed, allow_legacy_schema=legacy_flag, min_dies=8)
            self.assertFalse(res["passed"])
            joined = "\n".join(res["failures"])
            self.assertIn("[GATE_1_PROVENANCE]", joined)
            self.assertIn("[GATE_2_SAMPLES]", joined)
            self.assertIn("[GATE_3_CLUSTER]", joined)
            self.assertIn("[GATE_4_APC_WARMUP]", joined)
            self.assertIn("[GATE_5_THINKING_MME]", joined)
            self.assertIn("merge_points", joined)
            self.assertIn("enable_thinking", joined)
            self.assertIn("apc_primed", joined)

        raw_acc_mme = {"total_questions": 2374, "errors": 0, "accuracy": 0.7953}
        mme_res = vs.audit_mme_payload(raw_acc_mme)
        self.assertFalse(mme_res["passed"])
        self.assertIn("2800-point", "\n".join(mme_res["failures"]))

    def test_gate1_provenance_rejects_wrong_schema_and_runner(self) -> None:
        card = _make_b_style_scorecard(include_v21_provenance=True)
        card["schema_version"] = "1.0.0"
        card["metadata"]["runner_id"] = "my_custom_script"
        card["metadata"]["run_mode"] = "SYNTHETIC"
        res = vs.audit_result_payload(card)
        self.assertFalse(res["passed"])
        joined = "\n".join(res["failures"])
        self.assertIn("schema_version", joined)
        self.assertIn("runner_id", joined)
        self.assertIn("run_mode/data_source", joined)

    def test_gate2_rejects_small_samples_low_rounds_and_tidal_shortfall(self) -> None:
        card = _make_b_style_scorecard(include_v21_provenance=True)
        for row in card["subdatasets"]:
            if row["sub_id"] == "basic_short_chat":
                row["measured"]["total_requests"] = 100  # < 48*3=144
            if row["sub_id"] == "high_tidal_phase_shift":
                row["measured"]["total_requests"] = 144  # < 96*3=288
        res = vs.audit_result_payload(card)
        self.assertFalse(res["passed"])
        joined = "\n".join(res["failures"])
        self.assertIn("basic_short_chat: total_requests=100 (< required 144", joined)
        self.assertIn("high_tidal_phase_shift: total_requests=144 (< required 288", joined)

    def test_gate3_rejects_mixed_dies_and_per_subset_concurrency_mismatch(self) -> None:
        card = _make_b_style_scorecard(include_v21_provenance=True)
        card["subdatasets"][0]["measured"]["num_dies"] = 4
        card["subdatasets"][1]["concurrency"] = 16
        res = vs.audit_result_payload(card, expected_dies=8)
        self.assertFalse(res["passed"])
        joined = "\n".join(res["failures"])
        self.assertIn("inconsistent num_dies", joined)
        self.assertIn("per-subset sweep forbidden", joined)

    def test_gate4_rejects_missing_apc_reset_and_zero_warmup_frames(self) -> None:
        card = _make_b_style_scorecard(include_v21_provenance=True)
        card["metadata"]["mm_warmup_frames"] = 0
        card["metadata"]["mm_warmup_apc_reset"] = False
        card["metadata"]["apc_reset_count"] = 0
        card["metadata"]["reset_urls_count"] = 0
        res = vs.audit_result_payload(card)
        self.assertFalse(res["passed"])
        joined = "\n".join(res["failures"])
        self.assertIn("mm_warmup_frames must be > 0", joined)
        self.assertIn("mm_warmup_apc_reset must be true", joined)
        self.assertIn("apc_reset_count must be > 0", joined)
        self.assertIn("reset_url", joined)


    def test_gate5_closes_enable_thinking_null_bypass_and_enforces_mme_gate(self) -> None:
        for bad_val in (None, True, "false", 0):
            card = _make_b_style_scorecard(include_v21_provenance=True)
            card["metadata"]["enable_thinking"] = bad_val
            res = vs.audit_result_payload(card)
            self.assertFalse(res["passed"], f"Expected FAIL for enable_thinking={bad_val!r}")
            self.assertIn("enable_thinking must be strictly false", "\n".join(res["failures"]))

        bad_mme_drop = _make_b_style_mme()
        bad_mme_drop["summary"]["perception_score"] = 1450.0
        bad_mme_drop["summary"]["cognition_score"] = 650.0
        bad_mme_drop["summary"]["total_mme_score"] = 2100.0  # < 2120.64
        m1 = vs.audit_mme_payload(bad_mme_drop)
        self.assertFalse(m1["passed"])
        self.assertIn("< gate 2120.64", "\n".join(m1["failures"]))

        bad_mme_rows = _make_b_style_mme()
        bad_mme_rows["rows"] = bad_mme_rows["rows"][:100]
        bad_mme_rows["summary"]["errors"] = 1
        m2 = vs.audit_mme_payload(bad_mme_rows)
        self.assertFalse(m2["passed"])
        self.assertIn("MME rows count must be 2374", "\n".join(m2["failures"]))
        self.assertIn("MME errors must be 0", "\n".join(m2["failures"]))

    def test_gate6_enforces_contest_time_window_in_cst(self) -> None:
        card = _make_b_style_scorecard(include_v21_provenance=True)
        # Fixture runs at 2026-12-30 04:00..04:20 CST
        too_early = vs.audit_result_payload(
            card,
            t0_cst="2026-12-30T05:00:00+08:00",
            deadline_cst="2026-12-30T07:00:00+08:00",
        )
        self.assertFalse(too_early["passed"])
        self.assertIn("is before t0=", "\n".join(too_early["failures"]))

        too_late = vs.audit_result_payload(
            card,
            t0_cst="2026-12-30T02:00:00+08:00",
            deadline_cst="2026-12-30T03:30:00+08:00",
        )
        self.assertFalse(too_late["passed"])
        self.assertIn("is after deadline=", "\n".join(too_late["failures"]))

    def test_judge_integrity_and_log_scan(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            jdir = Path(td)
            pkg = jdir / "infer_rsi" / "bench"
            pkg.mkdir(parents=True)
            f1 = pkg / "stub.py"
            f1.write_text("X = 1\n", encoding="utf-8")
            digest = hashlib.sha256(f1.read_bytes()).hexdigest()
            (jdir / "SHA256SUMS.txt").write_text(f"{digest}  infer_rsi/bench/stub.py\n", encoding="utf-8")

            ok, issues = vs.verify_judge_integrity(jdir)
            self.assertTrue(ok, issues)

            f1.write_text("X = 2\n", encoding="utf-8")
            ok2, issues2 = vs.verify_judge_integrity(jdir)
            self.assertFalse(ok2)
            self.assertIn("SHA256 mismatch", issues2[0])

            log_p = jdir / "run.log"
            log_p.write_text("normal line\nsecret_forbidden_marker here\n", encoding="utf-8")
            hits = vs.scan_logs([log_p], ("secret_forbidden_marker",))
            self.assertEqual(len(hits), 1)

    def test_end_to_end_cc_stage_score_output_passes_verify_submission_strict_cli(self) -> None:
        """End-to-end: cc_stage_score.main -> verify_submission.main with all 6 gates active."""
        with tempfile.TemporaryDirectory() as td:
            out_json = Path(td) / "scorecard.json"
            mme_json = Path(td) / "mme.json"
            arch_dir = Path(td) / "archive"
            mme_json.write_text(json.dumps(_make_b_style_mme()), encoding="utf-8")

            def fake_stream(_url, _model, req, **_kw):
                return {
                    "req_id": req.req_id,
                    "ok": True,
                    "error": "",
                    "ttft_ms": 120.0,
                    "tpot_ms": 10.0,
                    "prompt_tokens": 256,
                    "cached_prompt_tokens": 0,
                    "output_tokens": 64,
                    "max_tokens": req.max_tokens,
                    "text": "Deterministic valid engineering response for audit verification.",
                }

            def fake_mm_send(url, _model, _payload, **_kw):
                return {"ok": True, "status": 200, "target_url": url, "elapsed_ms": 15.0, "error": ""}

            clock = {"t": 1000.0}

            def fake_perf_counter() -> float:
                clock["t"] += 0.5
                return clock["t"]

            t0_before = (datetime.now(timezone.utc) - timedelta(minutes=2)).astimezone(vs.CST_TZ).isoformat()
            with patch.object(runner, "stream_openai_chat", side_effect=fake_stream), \
                patch.object(runner, "send_mm_warmup_request", side_effect=fake_mm_send), \
                patch.object(runner.cc, "reset_prefix_cache", return_value=None), \
                patch.object(runner._RouterStatsSampler, "_poll_once", return_value=None), \
                patch.object(runner.time, "perf_counter", side_effect=fake_perf_counter):
                rc_run = runner.main([
                    "--url", "http://127.0.0.1:18000",
                    "--model", "qwen4-35b-a3b",
                    "--stage-id", "e2e_v21_audit",
                    "--stage-label", "E2E Hardened Audit",
                    "--hw-profile", "atlas_a3_910c_8die",
                    "--num-dies", "8",
                    "--topology", "dp8_e2e",
                    "--requests", "48",
                    "--concurrency", "32",
                    "--rounds", "3",
                    "--warmup", "0",
                    "--mm-warmup-per-prefill", "2",
                    "--reset-url", "http://127.0.0.1:18000",
                    "--archive-dir", str(arch_dir),
                    "--out", str(out_json),
                ])
            self.assertEqual(rc_run, 0)
            dl_after = (datetime.now(timezone.utc) + timedelta(minutes=2)).astimezone(vs.CST_TZ).isoformat()

            buf = io.StringIO()
            with redirect_stdout(buf):
                rc_verify = vs.main([
                    "--result", str(out_json),
                    "--mme-result", str(mme_json),
                    "--expected-dies", "8",
                    "--t0-cst", t0_before,
                    "--deadline-cst", dl_after,
                    "--json",
                ])
            report = json.loads(buf.getvalue())
            self.assertEqual(rc_verify, 0, f"CLI verify failed: {report}")
            self.assertTrue(report["overall_passed"])
            self.assertEqual(report["result_audit"]["scorecards"]["full_8_suite"]["total_requests"], 1296)
            self.assertTrue(report["mme_audit"]["passed"])


if __name__ == "__main__":
    unittest.main()
