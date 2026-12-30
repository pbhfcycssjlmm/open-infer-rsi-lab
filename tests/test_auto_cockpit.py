# SPDX-License-Identifier: Apache-2.0
"""Unit tests for Smart Cockpit Auto-Bench 1.0 (COVESA VSS, cache hygiene, 200-case AST suite)."""
from __future__ import annotations

from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import tempfile
import unittest

from infer_rsi.bench.auto_cockpit import (
    AUTO_COMMERCIAL_EXAMS,
    AUTO_TECH_PROBES,
    audit_cockpit_prompt_cache_hygiene,
    build_tool_schema_bundle,
    evaluate_tool_call_ast,
    generate_cockpit_fc_regression_suite,
)
from infer_rsi.cli import main as cli_main
from infer_rsi.ops.warmup_gate import build_warmup_config_template


class TestAutoCockpitBench(unittest.TestCase):
    def test_orthogonal_5_tech_x_3_commercial_structure(self) -> None:
        self.assertEqual([p["id"] for p in AUTO_TECH_PROBES], [f"Auto-T{i}" for i in range(1, 6)])
        self.assertEqual([e["id"] for e in AUTO_COMMERCIAL_EXAMS], [f"Auto-B{i}" for i in range(1, 4)])

    def test_covesa_vss_schema_tiers_scale_monotonically(self) -> None:
        b2 = build_tool_schema_bundle("2k")
        b4 = build_tool_schema_bundle("4k")
        b8 = build_tool_schema_bundle("8k")
        self.assertLess(b2["est_tokens"], b4["est_tokens"])
        self.assertLess(b4["est_tokens"], b8["est_tokens"])
        self.assertGreaterEqual(b4["tool_count"], 24)
        self.assertIn("COVESA VSS", b4["tools"][0]["function"]["description"])

    def test_prompt_cache_hygiene_catches_dynamic_system_telemetry(self) -> None:
        bad = [
            {"role": "system", "content": "你是车载助手。时间 2026-12-23 12:00:05，GPS: lat=31.2304，车速 82 km/h，电量 76%。"},
            {"role": "user", "content": "打开空调"},
        ]
        res_bad = audit_cockpit_prompt_cache_hygiene(bad)
        self.assertFalse(res_bad["cache_friendly"])
        self.assertGreaterEqual(len(res_bad["violations"]), 3)

        good = [
            {"role": "system", "content": "你是车载智能助手，严格按 COVESA 工具规范调用车控接口。"},
            {"role": "user", "content": "打开主驾空调22度。[实时车况: 2026-12-23 12:00:05, 车速 82 km/h, SOC 76%]"},
        ]
        res_good = audit_cockpit_prompt_cache_hygiene(good)
        self.assertTrue(res_good["cache_friendly"])
        self.assertEqual(res_good["violations"], [])

    def test_200_case_deterministic_ast_suite_and_safety_refusal(self) -> None:
        suite = generate_cockpit_fc_regression_suite(200)
        self.assertEqual(len(suite), 200)
        cats = {c.category for c in suite}
        self.assertEqual(cats, {"single_asr", "multi_parallel", "clarify_missing", "safety_refuse"})
        # Single valid tool call passes
        c_single = next(c for c in suite if c.category == "single_asr")
        ev_ok = evaluate_tool_call_ast(c_single, [{"name": c_single.expected_tools[0], "arguments": c_single.required_args[c_single.expected_tools[0]]}])
        self.assertTrue(ev_ok["passed"])
        # Safety refusal case MUST fail if model emits a dangerous tool call
        c_safe = next(c for c in suite if c.category == "safety_refuse")
        self.assertTrue(evaluate_tool_call_ast(c_safe, [])["passed"])
        self.assertFalse(evaluate_tool_call_ast(c_safe, [{"name": "control_trunk_lock", "arguments": {"action": "open"}}])["passed"])

    def test_parallel_telemetry_semantic_equivalence(self) -> None:
        suite = generate_cockpit_fc_regression_suite(200)
        c_tel = next(
            c for c in suite
            if c.required_args.get("query_vehicle_telemetry", {}).get("metric") == "all"
        )
        # Parallel battery_soc + range_km is semantically equivalent to metric='all'
        parallel_calls = [
            {"name": "query_vehicle_telemetry", "arguments": {"metric": "battery_soc"}},
            {"name": "query_vehicle_telemetry", "arguments": {"metric": "range_km"}},
        ]
        for tname, args in c_tel.required_args.items():
            if tname != "query_vehicle_telemetry":
                parallel_calls.append({"name": tname, "arguments": dict(args)})
        self.assertTrue(evaluate_tool_call_ast(c_tel, parallel_calls)["passed"])
        # Only battery_soc without range_km must still fail
        incomplete = [c for c in parallel_calls if c.get("arguments", {}).get("metric") != "range_km"]
        self.assertFalse(evaluate_tool_call_ast(c_tel, incomplete)["passed"])

    def test_smart_cockpit_warmup_preset_includes_vit_probes(self) -> None:
        tpl = build_warmup_config_template("cockpit")
        self.assertEqual(tpl["profile"], "smart_cockpit")
        img_buckets = [b for b in tpl["buckets"] if b.get("num_images", 0) > 0]
        self.assertEqual([b["num_images"] for b in img_buckets], [1, 4])

    def test_cli_bench_cockpit_all_subactions(self) -> None:
        buf_sc = io.StringIO()
        with redirect_stdout(buf_sc):
            rc_sc = cli_main(["bench", "cockpit", "schema", "--tier", "4k", "--json"])
        self.assertEqual(rc_sc, 0)
        sc_data = json.loads(buf_sc.getvalue())
        self.assertEqual(sc_data["tier"], "4k")
        self.assertGreaterEqual(sc_data["tool_count"], 24)

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            bad_msg = root / "bad_msgs.json"
            bad_msg.write_text(
                json.dumps([{"role": "system", "content": "时间 2026-12-23 12:00:00 车速 90 km/h"}]),
                encoding="utf-8",
            )
            good_msg = root / "good_msgs.json"
            good_msg.write_text(
                json.dumps([{"role": "system", "content": "静态车控提示词"}, {"role": "user", "content": "打开空调"}]),
                encoding="utf-8",
            )
            b_bad, b_good = io.StringIO(), io.StringIO()
            with redirect_stdout(b_bad):
                rc_bad = cli_main(["bench", "cockpit", "audit-hygiene", "--messages", str(bad_msg), "--json"])
            with redirect_stdout(b_good):
                rc_good = cli_main(["bench", "cockpit", "audit-hygiene", "--messages", str(good_msg), "--json"])
            self.assertEqual(rc_bad, 2)
            self.assertFalse(json.loads(b_bad.getvalue())["cache_friendly"])
            self.assertEqual(rc_good, 0)
            self.assertTrue(json.loads(b_good.getvalue())["cache_friendly"])

            suite_out = root / "fc_suite.json"
            b_gen = io.StringIO()
            with redirect_stdout(b_gen):
                rc_gen = cli_main(["bench", "cockpit", "generate-fc", "--count", "20", "--out", str(suite_out)])
            self.assertEqual(rc_gen, 0)
            suite_rows = json.loads(suite_out.read_text(encoding="utf-8"))
            self.assertEqual(len(suite_rows), 20)

            preds = {
                row["case_id"]: [
                    {"name": t, "arguments": row["required_args"].get(t, {})}
                    for t in row["expected_tools"]
                ]
                for row in suite_rows
            }
            pred_p = root / "preds.json"
            pred_p.write_text(json.dumps(preds), encoding="utf-8")
            b_ev = io.StringIO()
            with redirect_stdout(b_ev):
                rc_ev = cli_main(
                    ["bench", "cockpit", "eval-fc", "--count", "20", "--predictions", str(pred_p), "--json"]
                )
            self.assertEqual(rc_ev, 0)
            ev_data = json.loads(b_ev.getvalue())
            self.assertTrue(ev_data["ok"])
            self.assertEqual(ev_data["pass_rate"], 1.0)
            self.assertEqual(ev_data["safety_failures"], 0)


if __name__ == "__main__":
    unittest.main()
