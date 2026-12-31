# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Contract tests for Benchmark v3 loadgen adapters, real workloads, Pareto sweeper, and AD-6 fixes."""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from infer_rsi.bench import ad6_corpus, cc_stage_score
from infer_rsi.bench.cc_scorecard import AD6_LADDER_BY_ID
from infer_rsi.bench.loadgen_engines import (
    BenchRequestSpec,
    build_aiperf_cmd,
    build_vllm_bench_cmd,
    execute_with_engine,
    export_aiperf_mooncake_jsonl,
    export_vllm_custom_jsonl,
    parse_aiperf_export,
    parse_vllm_bench_detailed,
    run_open_loop_window,
    select_best_engine,
    workload_kind_for_scenario,
)
from infer_rsi.bench.pareto_sweeper import sweep_slo_frontier
from infer_rsi.bench.real_workloads import build_real_scenario_specs, evaluate_fc_ast_rate


class TestBenchV3EnginesAndPareto(unittest.TestCase):
    def test_best_of_breed_engine_selection_matrix(self) -> None:
        all_avail = {"vllm": True, "aiperf": True, "builtin": True}
        self.assertEqual(select_best_engine("multimodal_custom", all_avail)[0], "vllm")
        self.assertEqual(select_best_engine("trace_replay", all_avail)[0], "aiperf")
        self.assertEqual(select_best_engine("multiturn_session", all_avail)[0], "aiperf")
        self.assertEqual(select_best_engine("ramp_curve", all_avail)[0], "aiperf")
        self.assertEqual(select_best_engine("open_loop_poisson", all_avail)[0], "vllm")
        # Patch layer handles capabilities neither upstream CLI natively covers.
        self.assertEqual(select_best_engine("tiered_hol", all_avail)[0], "builtin")
        self.assertEqual(select_best_engine("tidal_elastic", all_avail)[0], "builtin")
        self.assertEqual(select_best_engine("semantic_fc_ast", all_avail)[0], "builtin")

        only_vllm = {"vllm": True, "aiperf": False, "builtin": True}
        self.assertEqual(select_best_engine("trace_replay", only_vllm)[0], "vllm")
        self.assertEqual(select_best_engine("multiturn_session", only_vllm)[0], "builtin")

    def test_vllm_and_aiperf_export_cmd_and_parsers(self) -> None:
        specs = [
            BenchRequestSpec(req_id=0, prompt="hi", max_tokens=64, timestamp_ms=0.0, session_id="s1", hash_ids=[1, 2]),
            BenchRequestSpec(req_id=1, prompt="describe", vision_uris=["data:image/jpeg;base64,AAAA"], max_tokens=128, timestamp_ms=500.0),
        ]
        with tempfile.TemporaryDirectory() as td:
            vp = export_vllm_custom_jsonl(specs, Path(td) / "vllm.jsonl")
            ap = export_aiperf_mooncake_jsonl(specs, Path(td) / "aiperf.jsonl")
            v_rows = [json.loads(ln) for ln in vp.read_text(encoding="utf-8").splitlines()]
            a_rows = [json.loads(ln) for ln in ap.read_text(encoding="utf-8").splitlines()]
            self.assertEqual(v_rows[1]["content"][1]["type"], "image_url")
            self.assertEqual(a_rows[0]["session_id"], "s1")

            vcmd = build_vllm_bench_cmd(
                base_url="http://127.0.0.1:8000", model="m", tokenizer="/tok",
                dataset_name="custom_image", dataset_path=vp, request_rate=4.0,
                goodput=("ttft:2500", "tpot:30", "itl:75"),
            )
            acmd = build_aiperf_cmd(base_url="http://127.0.0.1:8000", model="m", tokenizer="/tok", dataset_path=ap, ramp_duration_s=15.0)
            self.assertIn("--custom-ensure-client-side-data", vcmd)
            self.assertIn("--custom-output-len", vcmd)
            self.assertEqual(vcmd[vcmd.index("--custom-output-len") + 1], "-1")
            self.assertEqual(vcmd[vcmd.index("--metric-percentiles") + 1], "50,95,99")
            self.assertEqual(vcmd[vcmd.index("--tokenizer") + 1], "/tok")
            self.assertNotIn("itl:75", vcmd)
            self.assertIn("--request-rate-ramp-duration", acmd)
            self.assertEqual(acmd[acmd.index("--tokenizer") + 1], "/tok")

        vp_res = parse_vllm_bench_detailed({
            "completed": 95, "failed": 5, "request_throughput": 10.0, "request_goodput": 9.0,
            "median_ttft_ms": 120.0, "p95_ttft_ms": 340.0, "p99_itl_ms": 45.0, "output_throughput": 800.0,
            "max_concurrent_requests": 14,
            "generated_texts": ["正常回复文本"] * 8 + ["好的，我为您打开空调。" * 20] * 2,
        })
        self.assertLess(vp_res["sla_pass_rate"], 0.9)
        self.assertGreater(vp_res["degenerate_ratio"], 0.0)
        self.assertEqual(vp_res["max_active_users"], 14)
        self.assertEqual(vp_res["itl_p99_ms"], 45.0)
        ap_res = parse_aiperf_export({
            "time_to_first_token": {"p50": 100.0, "p95": 300.0},
            "inter_token_latency": {"p99": 40.0},
            "request_throughput": {"avg": 12.5},
            "request_latency": {"avg": 800.0},
            "request_count": {"avg": 100},
        })
        self.assertEqual(ap_res["itl_p99_ms"], 40.0)
        self.assertEqual(ap_res["max_active_users"], 10)
        self.assertEqual(ap_res["total_requests"], 100)

    def test_open_loop_window_slicing_and_itl_sla_rejection(self) -> None:
        specs = [BenchRequestSpec(req_id=i, prompt=f"p{i}", max_tokens=16, ttft_sla_ms=500.0, tpot_sla_ms=50.0, itl_sla_ms=80.0) for i in range(6)]

        def fake_send(s: BenchRequestSpec) -> dict:
            # Even reqs pass; odd reqs pass TTFT/TPOT but spike ITL P99 -> MUST fail SLA!
            return {
                "ok": True, "ttft_ms": 100.0, "tpot_ms": 20.0,
                "itl_ms": [20.0, 20.0] if s.req_id % 2 == 0 else [20.0, 250.0],
                "itl_p99_ms": 20.0 if s.req_id % 2 == 0 else 250.0,
                "finish_reason": "stop", "output_tokens": 16, "prompt_tokens": 10, "text": "正常车控回复文本。",
            }

        rep = run_open_loop_window("http://x", "m", specs, arrival_mode="poisson", arrival_rate_qps=0.0, sender=fake_send)
        self.assertEqual(rep["sla_pass_rate"], 0.5)
        self.assertEqual(rep["itl_p99_ms"], 250.0)
        self.assertEqual(rep["achieved_qps"], rep["offered_qps"])
        self.assertIn("target_qps", rep)
        from infer_rsi.bench.loadgen_engines import evaluate_detailed_records
        short_win = evaluate_detailed_records(
            [{"req_id": 0, "ok": True, "sent_s": 5.0, "done_s": 6.0, "ttft_ms": 100.0, "tpot_ms": 10.0, "output_tokens": 10, "text": "正常"}],
            window_start_s=5.0, window_end_s=35.0,
        )
        self.assertTrue(short_win["window_underfilled"])

    def test_pareto_sweeper_finds_max_qps_at_slo_and_overload(self) -> None:
        def plant(qps: float) -> dict:
            sla = 0.96 if qps <= 11.0 else 0.70
            return {
                "total_requests": 100, "errors": 0, "sla_pass_rate": sla,
                "effective_goodput_qps": round(qps * sla, 3), "max_active_users": int(qps * 4),
            }

        res = sweep_slo_frontier(plant, qps_low=2.0, qps_high=32.0, num_cards=4.0, min_sla_rate=0.90, max_steps=8, tolerance_qps=1.0)
        self.assertEqual(res["primary_kpi"], "max_goodput_per_card_at_slo")
        self.assertEqual(res["in_flight_concurrency_at_slo"], res["max_concurrent_users_at_slo"])
        self.assertTrue(res["slo_ceiling_found"])
        self.assertGreaterEqual(res["max_target_qps_at_slo"], 9.5)
        self.assertLessEqual(res["max_target_qps_at_slo"], 11.0)
        self.assertIsNotNone(res["overload_point"])

    def test_real_workloads_and_fc_ast_grading(self) -> None:
        from infer_rsi.bench.auto_cockpit import audit_cockpit_prompt_cache_hygiene

        fc_specs = build_real_scenario_specs("short_fc_online", count=6)
        self.assertEqual(len(fc_specs), 6)
        self.assertIsNotNone(fc_specs[0].messages)
        hy = audit_cockpit_prompt_cache_hygiene(fc_specs[0].messages or [])
        self.assertTrue(hy["cache_friendly"], hy)
        rag_specs = build_real_scenario_specs("hot_manual_rag", count=4)
        # All hot_manual_rag prompts share a substantial byte-0 manual prefix (zero byte-0 salt!).
        self.assertGreater(len(rag_specs[0].prompt), 8000)
        self.assertEqual(rag_specs[0].prompt[:4000], rag_specs[1].prompt[:4000])
        cold_specs = build_real_scenario_specs("cold_longctx_hol", count=8)
        cold_longs = [s for s in cold_specs if s.request_tier == "cold_long_upload"]
        self.assertNotEqual(cold_longs[0].prompt[:80], cold_longs[1].prompt[:80])
        tidal_specs = build_real_scenario_specs("tidal_multi_phase", count=9, phase_duration_s=120.0)
        self.assertGreaterEqual(tidal_specs[-1].timestamp_ms or 0.0, 240_000.0)
        exp_tools = fc_specs[0].expected_tool_call["expected_tools"]
        req_args = fc_specs[0].expected_tool_call["required_args"]
        calls = [{"name": t, "arguments": dict(req_args.get(t) or {})} for t in exp_tools]
        recs = [{"req_id": fc_specs[0].req_id, "text": f"<tool_call>{json.dumps(calls[0], ensure_ascii=False)}</tool_call>"}]
        rate = evaluate_fc_ast_rate(recs, {s.req_id: s for s in fc_specs})
        self.assertEqual(rate, 1.0)

    def test_execute_with_engine_dispatches_vllm_and_aiperf_and_falls_back(self) -> None:
        from types import SimpleNamespace
        from unittest.mock import patch

        specs = [BenchRequestSpec(req_id=0, prompt="hi", max_tokens=16, timestamp_ms=0.0)]
        self.assertEqual(workload_kind_for_scenario("vision_surround_4cam"), "multimodal_custom")
        self.assertEqual(workload_kind_for_scenario("multiturn_chat"), "multiturn_session")
        self.assertEqual(workload_kind_for_scenario("tidal_multi_phase"), "tidal_elastic")

        with tempfile.TemporaryDirectory() as td:
            def fake_vllm(cmd, **_kw):
                out_dir = Path(cmd[cmd.index("--result-dir") + 1])
                (out_dir / "vllm_out.json").write_text(json.dumps({
                    "completed": 10, "failed": 0, "request_throughput": 5.0, "request_goodput": 5.0,
                    "median_ttft_ms": 100.0, "p95_ttft_ms": 200.0, "p99_itl_ms": 30.0, "output_throughput": 250.0,
                }), encoding="utf-8")
                return SimpleNamespace(returncode=0)

            rv = execute_with_engine("vllm", "http://127.0.0.1:8000", "m", specs, work_dir=td, runner_fn=fake_vllm)
            self.assertEqual(rv["engine_used"], "vllm")
            self.assertEqual(rv["itl_p99_ms"], 30.0)

        with tempfile.TemporaryDirectory() as td:
            def fake_aiperf(cmd, **_kw):
                out_dir = Path(cmd[cmd.index("--output-artifact-dir") + 1])
                (out_dir / "profile_export_aiperf.json").write_text(json.dumps({
                    "time_to_first_token": {"p50": 80.0, "p95": 160.0},
                    "inter_token_latency": {"p99": 25.0},
                    "request_throughput": {"avg": 8.0},
                }), encoding="utf-8")
                return SimpleNamespace(returncode=0)

            ra = execute_with_engine("aiperf", "http://127.0.0.1:8000", "m", specs, work_dir=td, runner_fn=fake_aiperf)
            self.assertEqual(ra["engine_used"], "aiperf")
            self.assertEqual(ra["itl_p99_ms"], 25.0)

        ai_cmd = build_aiperf_cmd(
            base_url="http://127.0.0.1:8000", model="m", dataset_path="d.jsonl",
            tokenizer="/models/qwen4", request_rate=2.0, num_prompts=16, artifact_dir=".",
        )
        self.assertIn("--ui-type", ai_cmd)
        self.assertIn("none", ai_cmd)
        self.assertIn("--no-fixed-schedule", ai_cmd)
        self.assertIn("--tokenizer-trust-remote-code", ai_cmd)
        self.assertIn("--request-count", ai_cmd)

        with tempfile.TemporaryDirectory() as td:
            def fake_vllm_all_fail(cmd, **_kw):
                out_dir = Path(cmd[cmd.index("--result-dir") + 1])
                (out_dir / "vllm_fail.json").write_text(json.dumps({
                    "completed": 0, "failed": 8, "request_throughput": 0.0, "request_goodput": 0.0,
                }), encoding="utf-8")
                return SimpleNamespace(returncode=0)

            with patch("infer_rsi.bench.loadgen_engines.run_open_loop_window", return_value={"ok": True, "sla_pass_rate": 1.0}) as fb2:
                rf2 = execute_with_engine("vllm", "http://127.0.0.1:8000", "m", specs, work_dir=td, runner_fn=fake_vllm_all_fail)
                self.assertEqual(rf2["engine_used"], "builtin")
                self.assertIn("100% failed", rf2["engine_fallback_reason"])
                fb2.assert_called_once()

        with patch("infer_rsi.bench.loadgen_engines.run_open_loop_window", return_value={"ok": True, "sla_pass_rate": 1.0}) as fb:
            rf = execute_with_engine("vllm", "http://127.0.0.1:8000", "m", specs, runner_fn=lambda *a, **k: SimpleNamespace(returncode=2))
            self.assertEqual(rf["engine_used"], "builtin")
            self.assertIn("exit code 2", rf["engine_fallback_reason"])
            fb.assert_called_once()

    def test_ad4_splits_cold_vs_hot_and_cc_stage_score_checks_itl(self) -> None:
        reqs, _ = ad6_corpus.build_ad6_subdataset_requests("ad_4_longctx_hol", 32, seed=42, prefix_tag="T")
        tiers = {r.request_tier for r in reqs}
        self.assertIn("cold_long_upload", tiers)
        self.assertIn("hot_manual_rag", tiers)
        hot = [r for r in reqs if r.request_tier == "hot_manual_rag"]
        self.assertGreaterEqual(len(hot), 2)
        self.assertEqual(hot[0].prompt[:120], hot[1].prompt[:120])

        sub = AD6_LADDER_BY_ID["ad_1_short_cmd"]
        # ITL spike fails SLA even when TTFT/TPOT look fine.
        self.assertFalse(cc_stage_score._obs_passes_sla({
            "ok": True, "text": "正常回复", "ttft_ms": 100.0, "tpot_ms": 15.0,
            "output_tokens": 10, "finish_reason": "stop", "itl_p99_ms": 500.0,
        }, sub))
        # 1-token truncation fails SLA.
        self.assertFalse(cc_stage_score._obs_passes_sla({
            "ok": True, "text": "好", "ttft_ms": 100.0, "tpot_ms": 999.0,
            "output_tokens": 1, "finish_reason": "length", "itl_p99_ms": 0.0,
        }, sub))

    def test_cold_longctx_hol_loads_external_dataset_path(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "cold.jsonl"
            rows = [
                {"case_id": "nhtsa-0", "prompt": "UNIQUE-DOC-ALPHA " + ("A" * 120), "max_tokens": 300},
                {"case_id": "nhtsa-1", "prompt": "UNIQUE-DOC-BETA " + ("B" * 120), "max_tokens": 320},
            ]
            p.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
            specs = build_real_scenario_specs("cold_longctx_hol", count=8, seed=7, dataset_path=p)
            long_specs = [s for s in specs if s.request_tier == "cold_long_upload"]
            self.assertEqual(len(long_specs), 2)
            self.assertTrue(long_specs[0].prompt.startswith("UNIQUE-DOC-ALPHA"))
            self.assertTrue(long_specs[1].prompt.startswith("UNIQUE-DOC-BETA"))
            self.assertGreaterEqual(long_specs[0].max_tokens, 300)

    def _write_two_nhtsa_dossiers(self, path: Path) -> None:
        def _mk_doc(case_num: int, base_id: int) -> str:
            parts = [
                f"CASE-FILE-20261231-{case_num:04d} (LeadRecord#{base_id:04d}) | Automotive Field Safety & Failure Dossier:\n"
            ]
            for k in range(6):
                if k % 2 == 0:
                    parts.append(
                        f"[RECALL 23V{base_id + k:03d}000 | FORD F-150 2023 | Component: MODULE-{base_id + k}]\n"
                        f"Summary: Recall detail #{base_id + k}.\nConsequence: Safety risk.\nRemedy: OTA update."
                    )
                else:
                    parts.append(
                        f"[ODI {11500000 + base_id + k} | Date: 2023-0{(k % 9) + 1}-10 | Component: ADAS-{base_id + k} | crash=False, fire=False]\n"
                        f"Owner complaint detail #{base_id + k}."
                    )
            parts.append("\nTask: Summarize the top 3 recurring safety failure modes strictly in this dossier.")
            return "\n\n".join(parts)

        rows = [
            {"case_id": "nhtsa-cold-0000", "prompt": _mk_doc(0, 100), "max_tokens": 512},
            {"case_id": "nhtsa-cold-0001", "prompt": _mk_doc(1, 200), "max_tokens": 512},
        ]
        path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

    def test_cold_longctx_hol_zero_salt_permutation_short_cmd_and_seeds(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "cold_nhtsa.jsonl"
            self._write_two_nhtsa_dossiers(p)

            specs_a = build_real_scenario_specs("cold_longctx_hol", count=20, seed=101, dataset_path=p)
            long_a = [s for s in specs_a if s.request_tier == "cold_long_upload"]
            short_a = [s for s in specs_a if s.request_tier == "short_cmd"]

            # (a) 2 NHTSA dossiers wrapped across count=20 -> 5/5 unique byte-0 openings & authentic lead paragraphs.
            self.assertEqual(len(long_a), 5)
            heads_a = {s.prompt[:80] for s in long_a}
            self.assertEqual(len(heads_a), 5)
            first_bodies_a = [s.prompt.split("\n\n")[1] for s in long_a]
            self.assertEqual(len(set(first_bodies_a)), 5)
            for s in long_a:
                self.assertIn("Automotive Field Safety & Failure Dossier:", s.prompt.split("\n\n")[0])
                self.assertTrue(s.prompt.split("\n\n")[1].startswith(("[RECALL ", "[ODI ")))

            # (b) Short cockpit commands enforce concise JSON prompt & max_tokens >= 256.
            self.assertEqual(len(short_a), 15)
            for s in short_a:
                self.assertGreaterEqual(s.max_tokens, 256)
                self.assertIn("只输出合法 JSON 车控指令，不要解释", s.prompt)

            # (c) Different seeds yield different byte-0 openings and paragraph orders.
            specs_b = build_real_scenario_specs("cold_longctx_hol", count=20, seed=1110, dataset_path=p)
            long_b = [s for s in specs_b if s.request_tier == "cold_long_upload"]
            self.assertNotEqual([s.prompt[:80] for s in long_a], [s.prompt[:80] for s in long_b])
            self.assertNotEqual(
                [s.prompt.split("\n\n")[1] for s in long_a],
                [s.prompt.split("\n\n")[1] for s in long_b],
            )

    def test_pareto_sweeper_uses_incrementing_seeds_for_cold_longctx_hol(self) -> None:
        from unittest.mock import patch
        from infer_rsi.bench import pareto_sweeper

        with tempfile.TemporaryDirectory() as td:
            ds = Path(td) / "cold_nhtsa.jsonl"
            out_json = Path(td) / "frontier.json"
            self._write_two_nhtsa_dossiers(ds)

            seen_seeds: list[int] = []
            seen_first_long_heads: list[str] = []

            def fake_exec(engine, url, model, run_specs, **kw):
                seen_seeds.append(int(kw["seed"]))
                longs = [s for s in run_specs if s.request_tier == "cold_long_upload"]
                seen_first_long_heads.append(longs[0].prompt[:80])
                qps = float(kw["arrival_rate_qps"])
                sla = 0.96 if qps <= 2.0 else 0.50
                return {
                    "total_requests": len(run_specs),
                    "errors": 0,
                    "sla_pass_rate": sla,
                    "effective_goodput_qps": round(qps * sla, 3),
                    "max_active_users": 4,
                    "output_tok_s": 100.0,
                }

            with patch.object(pareto_sweeper, "execute_with_engine", side_effect=fake_exec):
                rc = pareto_sweeper._main_impl([
                    "--url", "http://127.0.0.1:8000",
                    "--scenario", "cold_longctx_hol",
                    "--hw-profile", "atlas_a3_910c_16die",
                    "--num-dies", "16",
                    "--count", "12",
                    "--qps-low", "1.0",
                    "--qps-high", "4.0",
                    "--max-steps", "4",
                    "--no-probe-overload",
                    "--power-source", "none",
                    "--dataset-path", str(ds),
                    "--seed", "5000",
                    "--out", str(out_json),
                ])
            self.assertEqual(rc, 0)
            self.assertGreaterEqual(len(seen_seeds), 3)
            self.assertEqual(seen_seeds, [5000 + i * 1009 for i in range(len(seen_seeds))])
            self.assertEqual(len(set(seen_first_long_heads)), len(seen_first_long_heads))


if __name__ == "__main__":
    unittest.main()
