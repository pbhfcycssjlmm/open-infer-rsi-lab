# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Zero-NPU unit tests for T-104 strong-model intuition tools."""
from __future__ import annotations

from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import sqlite3
import tempfile
import unittest

from infer_rsi.bench import confidence_precheck as cp
from infer_rsi.ops import online_npu_profile_diagnose as prof_diag
from infer_rsi.ops import parallel_min_unit_ablate as ablate


class TestParallelMinUnitAblate(unittest.TestCase):
    def test_auto_unit_sizing_across_35b_72b_671b_never_hardcodes_single_die(self) -> None:
        # 35B W4A8 on 64GiB A3 -> U=1, N_idle=8 -> K=8 parallel arms
        s35 = ablate.compute_min_unit_sizing(idle_dies=8, die_hbm_gib=64.0, kv_min_gib=12.0, model_params_b=35.0, quantization="w4a8")
        self.assertEqual(s35.min_unit_dies, 1)
        self.assertEqual(s35.parallel_arms, 8)
        self.assertEqual(s35.execution_mode, "parallel_multi_arm")

        # 72B BF16 on 64GiB A3 -> U=4, N_idle=8 -> K=2 parallel arms
        s72 = ablate.compute_min_unit_sizing(idle_dies=8, die_hbm_gib=64.0, kv_min_gib=12.0, model_params_b=72.0, quantization="bf16")
        self.assertEqual(s72.min_unit_dies, 4)
        self.assertEqual(s72.parallel_arms, 2)
        self.assertEqual(s72.execution_mode, "parallel_multi_arm")

        # 671B W4A8 on 64GiB A3 -> U=8, N_idle=8 -> K=1 serial 60s fail-fast (no OOM split!)
        s671 = ablate.compute_min_unit_sizing(idle_dies=8, die_hbm_gib=64.0, kv_min_gib=12.0, model_params_b=671.0, quantization="w4a8")
        self.assertEqual(s671.min_unit_dies, 8)
        self.assertEqual(s671.parallel_arms, 1)
        self.assertEqual(s671.execution_mode, "serial_fail_fast_60s")

        # Insufficient dies fails closed
        s_oom = ablate.compute_min_unit_sizing(idle_dies=2, die_hbm_gib=64.0, kv_min_gib=12.0, model_params_b=72.0, quantization="bf16")
        self.assertEqual(s_oom.parallel_arms, 0)
        self.assertEqual(s_oom.execution_mode, "insufficient_dies")

    def test_config_json_plan_disjoint_devices_cpusets_ports_and_ranking(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            cfg_p = Path(td) / "config.json"
            cfg_p.write_text(json.dumps({
                "num_hidden_layers": 40,
                "hidden_size": 2048,
                "num_attention_heads": 16,
                "num_key_value_heads": 4,
                "vocab_size": 151936,
                "num_experts": 128,
                "moe_intermediate_size": 768,
                "quantization_config": {"quant_method": "w4a8", "bits": 4},
            }), encoding="utf-8")
            sizing = ablate.compute_min_unit_sizing(
                idle_dies=8, die_hbm_gib=64.0, kv_min_gib=12.0, model_config=cfg_p, quantization="auto"
            )
            self.assertEqual(sizing.min_unit_dies, 1)
            plan = ablate.build_parallel_ablation_plan(
                [{"arm_id": "base"}, {"arm_id": "opt_a"}, {"arm_id": "opt_b"}, {"arm_id": "opt_c"}],
                idle_die_ids=[0, 1, 2, 3, 4, 5, 6, 7],
                sizing=sizing,
                total_cpus=192,
                base_port=19100,
            )
            self.assertTrue(plan["ok"])
            self.assertEqual(plan["concurrent_slots"], 4)
            # Disjoint devices, cpusets, and ports across all 4 slots in wave 1
            wave1 = plan["waves"][0]
            all_devs = [d for s in wave1 for d in s["device_ids"]]
            self.assertEqual(len(all_devs), len(set(all_devs)))
            self.assertEqual(len({s["cpuset"] for s in wave1}), 4)
            self.assertEqual(len({s["port"] for s in wave1}), 4)

            ranked = ablate.rank_ablation_probes([
                {"arm_id": "base", "ok": True, "errors": 0, "sla_pass_rate": 0.96, "effective_goodput_qps": 10.0, "ttft_p95_ms": 400.0, "tpot_p95_ms": 20.0},
                {"arm_id": "opt_a", "ok": True, "errors": 0, "sla_pass_rate": 1.0, "effective_goodput_qps": 14.5, "ttft_p95_ms": 280.0, "tpot_p95_ms": 14.0},
                {"arm_id": "opt_bad", "ok": False, "errors": 3, "sla_pass_rate": 0.5, "effective_goodput_qps": 20.0, "ttft_p95_ms": 100.0, "tpot_p95_ms": 10.0},
            ], baseline_arm_id="base")
            self.assertEqual(ranked["winner"]["arm_id"], "opt_a")
            self.assertAlmostEqual(ranked["winner"]["speedup_vs_base"], 1.45, places=2)


class TestOnlineNPUProfileDiagnose(unittest.TestCase):
    def test_trigger_online_profile_calls_start_probes_and_stop(self) -> None:
        calls: list[str] = []

        def fake_post(url: str, _payload: dict, _timeout: float) -> dict:
            calls.append(url)
            return {"ok": True, "status": 200, "elapsed_ms": 4.0, "body": "{}"}

        res = prof_diag.trigger_online_profile(
            "http://127.0.0.1:18100", "qwen4-35b-a3b", prefill_steps=1, decode_steps=3, poster=fake_post
        )
        self.assertTrue(res["ok"])
        self.assertEqual(res["probes_ok"], 4)
        self.assertEqual(calls[0], "http://127.0.0.1:18100/start_profile")
        self.assertEqual(calls[-1], "http://127.0.0.1:18100/stop_profile")
        self.assertEqual(len(calls), 6)

    def test_trigger_online_profile_aborts_immediately_on_non_200_start_profile(self) -> None:
        calls: list[str] = []

        def fake_post(url: str, _payload: dict, _timeout: float) -> dict:
            calls.append(url)
            return {"ok": False, "status": 404, "elapsed_ms": 2.0, "error": "HTTP 404: Not Found"}

        res = prof_diag.trigger_online_profile(
            "http://127.0.0.1:18100", "qwen4-35b-a3b", prefill_steps=1, decode_steps=3, poster=fake_post
        )
        self.assertFalse(res["ok"])
        self.assertTrue(res["aborted"])
        self.assertEqual(res["probes_total"], 0)
        self.assertIsNone(res["stop_profile"])
        self.assertEqual(calls, ["http://127.0.0.1:18100/start_profile"])
        self.assertIn("--profiler-config", res["error"])

    def test_diagnose_synthetic_kernel_csv_and_sqlite_db(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            csv_p = Path(td) / "kernel_details.csv"
            csv_p.write_text(
                "Name,Type,Accelerator Core,Duration(us),Wait Time(us)\n"
                "aclnnMoeGatingTopK_AiCpu,MoeGatingTopK,AI_CPU,12500.0,100.0\n"
                "aclnnNonZero_AiCpu,NonZero,AI_CPU,4200.0,50.0\n"
                "aclnnInitMetadata,InitMeta,AI_CPU,300.0,0.0\n"
                "MemcpyDtoH_StepSync,MemcpyDtoH,HOST,6800.0,2200.0\n"
                "aclnnGroupedMatmulV4,GroupedMatmul,AI_CORE,25000.0,50.0\n"
                "aclnnRotaryPositionEmbedding,RotaryPosEmb,AI_VECTOR_CORE,3500.0,10.0\n",
                encoding="utf-8",
            )
            diag = prof_diag.diagnose_profile_artifact(csv_p, top_k=5)
            self.assertTrue(diag["ok"])
            self.assertEqual(diag["backend"], "kernel_details_csv")
            self.assertGreaterEqual(len(diag["top_aicpu_fallbacks"]), 2)
            self.assertEqual(diag["top_aicpu_fallbacks"][0]["op_type"], "MoeGatingTopK")
            self.assertIn("fused_moe", diag["top_aicpu_fallbacks"][0]["source_pointer"])
            self.assertGreater(diag["host_d2h_sync_wall"]["sync_and_wait_ms"], 8.0)

            # Also verify SQLite ascend_pytorch_profiler_*.db support
            db_p = Path(td) / "ascend_pytorch_profiler_0.db"
            con = sqlite3.connect(db_p)
            con.execute("CREATE TABLE STRING_IDS (id INTEGER PRIMARY KEY, value TEXT)")
            con.execute("CREATE TABLE TASK (globalTaskId INTEGER, startNs INTEGER, endNs INTEGER)")
            con.execute("CREATE TABLE COMPUTE_TASK_INFO (globalTaskId INTEGER, name INTEGER, opType INTEGER, taskType INTEGER)")
            con.executemany("INSERT INTO STRING_IDS VALUES (?, ?)", [
                (1, "aclnnGdnRecurrent_AiCpu"), (2, "GdnRecurrent"), (3, "AI_CPU"),
                (4, "aclnnMatmul"), (5, "MatMul"), (6, "AI_CORE"),
            ])
            con.executemany("INSERT INTO TASK VALUES (?, ?, ?)", [(1, 0, 9_000_000), (2, 10_000_000, 30_000_000)])
            con.executemany("INSERT INTO COMPUTE_TASK_INFO VALUES (?, ?, ?, ?)", [(1, 1, 2, 3), (2, 4, 5, 6)])
            con.commit()
            con.close()

            db_diag = prof_diag.diagnose_profile_artifact(db_p, top_k=5)
            self.assertTrue(db_diag["ok"])
            self.assertEqual(db_diag["backend"], "profiler_db")
            self.assertEqual(db_diag["top_aicpu_fallbacks"][0]["op_type"], "GdnRecurrent")
            self.assertIn("linear_attn", db_diag["top_aicpu_fallbacks"][0]["source_pointer"])
            self.assertFalse(db_diag["host_d2h_sync_wall"]["api_statistic_found"])
            self.assertEqual(db_diag["host_d2h_sync_wall"]["attribution_verdict"], "WAIT_TIME_ONLY_NO_API_STAT")

    def test_diagnose_separates_api_statistic_sync_host_dispatch_and_npu_free_bubble(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            prof_dir = Path(td) / "ASCEND_PROFILER_OUTPUT"
            prof_dir.mkdir(parents=True)
            (prof_dir / "kernel_details.csv").write_text(
                "Name,Type,Accelerator Core,Duration(us),Wait Time(us)\n"
                "aclnnInplaceMaskedFillScalar_MaskedFillAiCpu_MaskedFill,MaskedFill,AI_CPU,5650.0,100000.0\n"
                "aclnnSearchSorted_SearchSorted_SearchSorted,SearchSorted,AI_CPU,4660.0,100000.0\n"
                "aclnnMatmul_MatMulCommon_MatMulV2,MatMulV2,AI_CORE,1200000.0,14353135.0\n",
                encoding="utf-8",
            )
            (prof_dir / "step_trace_time.csv").write_text(
                "Device_id,Step,Computing,Communication(Not Overlapped),Overlapped,Communication,Free,Stage\n"
                "0,,1216880.44,0,0,0,14553135.42,15770015.75\n",
                encoding="utf-8",
            )
            (prof_dir / "api_statistic.csv").write_text(
                "Device_id,Level,API Name,Time(us),Count,Avg(us),Min(us),Max(us),Variance\n"
                "host,node,launch,121620.0,17048,7.13,2.56,49.4,7.1\n"
                "host,acl,aclrtLaunchKernelWithHostArgs,98035.0,17134,5.72,1.0,43.9,5.0\n"
                "host,acl,aclnnMatmulGetWorkspaceSize,40844.0,547,74.67,1.0,195.2,20.0\n"
                "host,acl,MatMulV2_Tiling,18063.0,1092,16.54,1.0,120.2,10.0\n"
                "host,acl,aclrtSynchronizeEvent,32572.0,50,651.44,3.0,9144.4,100.0\n"
                "host,acl,aclrtMemcpyAsync,9938.0,1572,6.32,1.0,24.4,2.0\n"
                "host,acl,aclnnInplaceCopy,34244.0,2727,12.56,1.0,78.6,4.0\n",
                encoding="utf-8",
            )
            (Path(td) / "profiler_info_0.json").write_text(
                json.dumps({"config": {"common_config": {"with_stack": True}}}),
                encoding="utf-8",
            )
            diag = prof_diag.diagnose_profile_artifact(prof_dir, top_k=5)
            self.assertTrue(diag["ok"])
            self.assertIn("source_hotspot_locator.py", diag["top_aicpu_fallbacks"][0]["source_pointer"])
            wall = diag["host_d2h_sync_wall"]
            self.assertTrue(wall["api_statistic_found"])
            self.assertTrue(wall["step_trace_time_found"])
            self.assertEqual(wall["attribution_verdict"], "HOST_DISPATCH_AND_METADATA_IDLE_BUBBLE")
            self.assertAlmostEqual(wall["true_sync_barrier_ms"], 32.572, places=2)
            self.assertAlmostEqual(wall["async_memcpy_ms"], 9.938, places=2)
            self.assertAlmostEqual(wall["npu_free_bubble_ms"], 14553.135, places=1)
            self.assertTrue(wall["with_stack_enabled"])
            self.assertTrue(wall["with_stack_inflation_warning"])
            # node/launch must NOT be double-counted into total_acl_host_ms
            dispatch = wall["cann_host_dispatch"]
            self.assertAlmostEqual(dispatch["acl_kernel_launch_ms"], 98.035, places=2)
            self.assertAlmostEqual(dispatch["node_launch_ms"], 121.620, places=2)
            self.assertAlmostEqual(dispatch["tiling_and_workspace_ms"], 58.907, places=2)
            self.assertAlmostEqual(dispatch["total_acl_host_ms"], 233.696, places=2)

    def test_diagnose_flags_true_sync_or_d2h_barrier_when_dominant(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            prof_dir = Path(td)
            (prof_dir / "kernel_details.csv").write_text(
                "Name,Type,Accelerator Core,Duration(us),Wait Time(us)\n"
                "aclnnMatmul,MatMulV2,AI_CORE,500000.0,600000.0\n",
                encoding="utf-8",
            )
            (prof_dir / "api_statistic.csv").write_text(
                "Device_id,Level,API Name,Time(us),Count,Avg(us),Min(us),Max(us),Variance\n"
                "host,acl,aclrtSynchronizeStream,350000.0,20,17500.0,1000.0,40000.0,10.0\n"
                "host,acl,aclrtMemcpy,120000.0,40,3000.0,100.0,9000.0,5.0\n"
                "host,acl,aclrtLaunchKernelWithHostArgs,20000.0,2000,10.0,2.0,30.0,1.0\n",
                encoding="utf-8",
            )
            diag = prof_diag.diagnose_profile_artifact(prof_dir, top_k=5)
            wall = diag["host_d2h_sync_wall"]
            self.assertEqual(wall["attribution_verdict"], "TRUE_SYNC_OR_D2H_BARRIER")
            self.assertAlmostEqual(wall["true_sync_barrier_ms"], 470.0, places=2)
            self.assertFalse(wall["with_stack_inflation_warning"])


class TestConfidencePrecheckAndReprofileTrigger(unittest.TestCase):
    def test_diagnose_spread_attributes_cold_start_cache_growth_and_zipf(self) -> None:
        scorecard = {
            "stage_id": "s_test",
            "confidence": "low",
            "metadata": {"apc_reset_failures": 0},
            "sub_datasets": [
                {"sub_id": "adv_multimodal", "spread_pct": 28.4, "rounds": 3},
                {"sub_id": "adv_code_agent", "spread_pct": 22.0, "rounds": 3},
                {"sub_id": "basic_short_chat", "spread_pct": 19.5, "rounds": 3},
                {"sub_id": "basic_batch_decode", "spread_pct": 4.1, "rounds": 3},
            ],
        }
        round_qps = {
            "adv_multimodal": [6.0, 9.2, 9.4],       # Round-1 cold dip
            "basic_short_chat": [10.0, 12.0, 14.5],  # Monotonic cache growth
        }
        rep = cp.diagnose_confidence_spread(scorecard, per_subset_round_qps=round_qps)
        self.assertFalse(rep["ok"])
        self.assertEqual(rep["offender_count"], 3)
        by_id = {o["sub_id"]: o for o in rep["offenders"]}
        self.assertEqual(by_id["adv_multimodal"]["symptom"], "COLD_START_ROUND1_DIP")
        self.assertEqual(by_id["basic_short_chat"]["symptom"], "CROSS_ROUND_CACHE_GROWTH")
        self.assertEqual(by_id["adv_code_agent"]["symptom"], "ZIPF_PREFIX_AFFINITY_MISSING")

    def test_diagnose_spread_supports_schema_v240_subdatasets_key(self) -> None:
        scorecard = {
            "schema_version": "2.4.0",
            "confidence": "high",
            "subdatasets": [
                {"sub_id": "basic_short_chat", "spread_pct": 2.94, "rounds": 3},
                {"sub_id": "high_tidal_phase_shift", "spread_pct": 4.15, "rounds": 3},
            ],
        }
        rep = cp.diagnose_confidence_spread(scorecard)
        self.assertTrue(rep["ok"])
        self.assertEqual(rep["max_spread_pct"], 4.15)
        self.assertEqual(rep["offender_count"], 0)

        # Also catch high-spread offender under schema 2.4.0 `subdatasets`
        scorecard_bad = {
            "schema_version": "2.4.0",
            "confidence": "medium",
            "subdatasets": [
                {"sub_id": "high_hotspot_skew", "spread_pct": 18.6, "rounds": 3},
            ],
        }
        rep_bad = cp.diagnose_confidence_spread(scorecard_bad)
        self.assertFalse(rep_bad["ok"])
        self.assertEqual(rep_bad["max_spread_pct"], 18.6)
        self.assertEqual(rep_bad["offenders"][0]["symptom"], "ZIPF_PREFIX_AFFINITY_MISSING")

    def test_online_profile_diagnose_runs_standalone_without_pythonpath(self) -> None:
        import subprocess
        import sys
        script_path = Path(__file__).resolve().parents[1] / "infer_rsi" / "ops" / "online_npu_profile_diagnose.py"
        with tempfile.TemporaryDirectory() as td:
            copied = Path(td) / "standalone_prof.py"
            copied.write_text(script_path.read_text(encoding="utf-8"), encoding="utf-8")
            proc = subprocess.run(
                [sys.executable, str(copied), "--help"],
                cwd=td,
                env={"PATH": ""},
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)

    def test_reprofile_trigger_fires_on_plateau_with_budget_gt_25m(self) -> None:
        trig = cp.check_reprofile_trigger([55.0, 72.0, 72.4], remaining_budget_min=45.0)
        self.assertTrue(trig["trigger"])
        self.assertEqual(trig["verdict"], "REPROFILE_REQUIRED")

        # Within final 25 min -> finalize instead of reprofiling
        fin = cp.check_reprofile_trigger([55.0, 72.0, 72.4], remaining_budget_min=20.0)
        self.assertFalse(fin["trigger"])
        self.assertEqual(fin["verdict"], "FINALIZE_AND_SUBMIT")

        # Still improving rapidly -> continue current track
        cont = cp.check_reprofile_trigger([55.0, 68.0, 75.0], remaining_budget_min=50.0)
        self.assertFalse(cont["trigger"])
        self.assertEqual(cont["verdict"], "CONTINUE_CURRENT_TRACK")

        # CLI smoke check
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = cp.main(["--score-history", "55,72,72.3", "--remaining-min", "40", "--json"])
        self.assertEqual(rc, 0)
        self.assertIn("REPROFILE_REQUIRED", buf.getvalue())


if __name__ == "__main__":
    unittest.main()
