# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Zero-NPU unit tests for Live Customer Demo Dashboard & Tidal Elasticity Bench."""
from __future__ import annotations

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
import json
from pathlib import Path
import re
import subprocess
import tempfile
import threading
import unittest
from unittest.mock import patch
from urllib.request import urlopen

from infer_rsi.cli import main as cli_main
from infer_rsi.graph_lifecycle import (
    DcmiHbmInfo,
    build_demo_tidal_report,
    collect_cluster_snapshot,
    collect_dcmi_live,
    create_live_dashboard_server,
    parse_npu_smi_output,
    parse_prometheus_worker_metrics,
    render_live_dashboard_html,
)
from infer_rsi.graph_lifecycle.live_demo_telemetry import parse_npu_exporter_metrics

SAMPLE_NPU_SMI = """
+------------------------------------------------------------------------------------------------+
| NPU   Name                         | Health        | Power(W)    Temp(C)           Hugepages-Usage(page)|
| Chip                               | Bus-Id        | AICore(%)   Memory-Usage(MB)  HBM-Usage(MB)        |
+====================================+===============+====================================================+
| 0     Ascend910                    | OK            | 610.0       54                0    / 0             |
| 0     0                            | 0000:C1:00.0  | 72          0                 57280 / 65536        |
| 1     0                            | 0000:C2:00.0  | 1           0                 4812 / 65536         |
+------------------------------------+---------------+----------------------------------------------------+
"""

SAMPLE_PROM = """
# HELP vllm:kv_cache_usage_perc KV cache usage
vllm:kv_cache_usage_perc{engine="0"} 0.642
vllm:num_preemptions_total{engine="0"} 0
vllm:prefix_cache_hits_total{engine="0"} 94000
vllm:prefix_cache_queries_total{engine="0"} 100000
vllm:generation_tokens_total{engine="0"} 12800
vllm:request_success_total{engine="0",finished_reason="stop"} 50
vllm:time_per_output_token_seconds_sum{engine="0"} 192.0
vllm:time_per_output_token_seconds_count{engine="0"} 12800
vllm:time_to_first_token_seconds_sum{engine="0"} 12.5
vllm:time_to_first_token_seconds_count{engine="0"} 50
"""


SAMPLE_NPU_SMI_A3_DUAL = """
+------------------------------------------------------------------------------------------------+
| NPU   Name                         | Health        | Power(W)    Temp(C)           Hugepages-Usage(page)|
| Chip  Phy-ID                       | Bus-Id        | AICore(%)   Memory-Usage(MB)  HBM-Usage(MB)        |
+====================================+===============+====================================================+
| 0     Ascend 910C                  | OK            | 164.0       44                0    / 0             |
| 0     0                            | 0000:C1:00.0  | 68          0    / 0          60257 / 65536        |
| 0     Ascend 910C                  | OK            | -           43                0    / 0             |
| 1     1                            | 0000:C2:00.0  | 24          0    / 0          60195 / 65536        |
+------------------------------------+---------------+----------------------------------------------------+
| 7     910_9392                     | Alarm         | 520.0       48                0    / 0             |
| 0     14                           | 0000:D1:00.0  | 12          0    / 0          57301 / 65536        |
| 1     15                           | 0000:D2:00.0  | 0           0    / 0          4120  / 65536        |
+====================================+===============+====================================================+
| NPU   Chip                         | Process id    | Process name                  | Process memory(MB) |
| 0     0                            | 12345         | VLLM::EngineCore              | 60257              |
"""

SAMPLE_NPU_EXPORTER = """
# HELP npu_chip_info_hbm_used_memory HBM used memory in MB
npu_chip_info_hbm_used_memory{id="7",model_name="Ascend910C"} 57301
npu_chip_info_hbm_total_memory{id="7",model_name="Ascend910C"} 65536
npu_chip_info_power{id="7",model_name="Ascend910C"} 215.5
npu_chip_info_temperature{id="7",model_name="Ascend910C"} 46
npu_chip_info_utilization{id="7",model_name="Ascend910C"} 84
"""


class TestLiveDemoDashboardAndTidalBench(unittest.TestCase):
    def test_parsers(self) -> None:
        dies = parse_npu_smi_output(SAMPLE_NPU_SMI)
        self.assertEqual(set(dies.keys()), {0, 1})
        self.assertEqual(dies[0]["hbm_used_mb"], 57280.0)
        self.assertEqual(dies[1]["hbm_used_mb"], 4812.0)
        self.assertEqual(dies[0]["power_w"], 305.0)
        dies_a3 = parse_npu_smi_output(SAMPLE_NPU_SMI_A3_DUAL)
        self.assertEqual(set(dies_a3.keys()), {0, 1, 14, 15})
        self.assertEqual(dies_a3[0]["hbm_used_mb"], 60257.0)
        self.assertEqual(dies_a3[1]["hbm_used_mb"], 60195.0)
        self.assertEqual(dies_a3[0]["power_w"], 82.0)
        self.assertEqual(dies_a3[1]["power_w"], 82.0)
        self.assertEqual(dies_a3[0]["temp_c"], 44.0)
        self.assertEqual(dies_a3[1]["temp_c"], 43.0)
        self.assertEqual(dies_a3[14]["hbm_used_mb"], 57301.0)
        self.assertEqual(dies_a3[15]["hbm_used_mb"], 4120.0)
        self.assertEqual(dies_a3[14]["power_w"], 260.0)
        exp = parse_npu_exporter_metrics(SAMPLE_NPU_EXPORTER)
        self.assertEqual(exp[7]["hbm_used_mb"], 57301.0)
        self.assertEqual(exp[7]["power_w"], 215.5)
        self.assertEqual(exp[7]["temp_c"], 46.0)
        self.assertEqual(exp[7]["aicore_pct"], 84.0)
        pm = parse_prometheus_worker_metrics(SAMPLE_PROM)
        self.assertAlmostEqual(pm["kv_usage_pct"], 64.2, places=1)
        self.assertAlmostEqual(pm["apc_hit_pct"], 94.0, places=1)
        self.assertEqual(pm["preemptions"], 0.0)
        self.assertEqual(pm["gen_tokens_total"], 12800.0)
        self.assertEqual(pm["req_success_total"], 50.0)
        self.assertAlmostEqual(pm["prom_tpot_ms"], 15.0, places=1)
        self.assertAlmostEqual(pm["prom_ttft_ms"], 250.0, places=1)

    def test_dcmi_ctypes_collector_dual_die_layout(self) -> None:
        import ctypes

        self.assertEqual(ctypes.sizeof(DcmiHbmInfo), 32)

        class _FakeDcmi:
            def dcmi_get_card_list(self, card_num_ptr, card_list, _max_len):
                card_num_ptr._obj.value = 1
                card_list[0] = 0
                return 0

            def dcmi_get_device_id_in_card(self, _cid, dev_max_ptr, _mcu, _cpu):
                dev_max_ptr._obj.value = 2
                return 0

            def dcmi_get_device_hbm_info(self, _cid, did, hbm_ptr):
                hbm_ptr._obj.memory_size = 65536
                hbm_ptr._obj.freq = 1600
                hbm_ptr._obj.memory_usage = 60257 if did.value == 0 else 60195
                hbm_ptr._obj.temp = 44 if did.value == 0 else 43
                hbm_ptr._obj.bandwith_util_rate = 55
                return 0

            def dcmi_get_device_temperature(self, _cid, did, temp_ptr):
                temp_ptr._obj.value = 44 if did.value == 0 else 43
                return 0

            def dcmi_get_device_utilization_rate(self, _cid, did, _itype, util_ptr):
                util_ptr._obj.value = 72 if did.value == 0 else 18
                return 0

            def dcmi_get_device_power_info(self, _cid, did, pwr_ptr):
                pwr_ptr._obj.value = 1640 if did.value == 0 else 0
                return 0

        res = collect_dcmi_live(lib=_FakeDcmi())
        self.assertEqual(set(res.keys()), {0, 1})
        self.assertEqual(res[0]["hbm_used_mb"], 60257.0)
        self.assertEqual(res[1]["hbm_used_mb"], 60195.0)
        self.assertEqual(res[0]["power_w"], 82.0)
        self.assertEqual(res[1]["power_w"], 82.0)
        self.assertEqual(res[0]["temp_c"], 44.0)
        self.assertEqual(res[1]["temp_c"], 43.0)
        self.assertEqual(res[0]["aicore_pct"], 72.0)
        self.assertEqual(res[1]["aicore_pct"], 18.0)

    def test_tidal_demo_report_and_js_syntax(self) -> None:
        rep = build_demo_tidal_report()
        self.assertTrue(rep.ok)
        self.assertEqual(rep.total_errors, 0)
        self.assertEqual(len(rep.phases), 4)
        self.assertGreaterEqual(rep.max_freed_hbm_gib, 200.0)
        self.assertLessEqual(rep.rebind_latency_ms, 1.0)
        html = render_live_dashboard_html(live=False, timeline=rep.timeline)
        self.assertIn("云推理服务 × 昇腾算力池", html)
        self.assertNotIn("<canvas", html)
        self.assertIn("<svg id=\"trend-svg\"", html)
        self.assertIn("<svg id=\"rf-svg\"", html)
        self.assertIn("M tok/MW", html)
        self.assertIn("J/tok", html)
        self.assertIn("商务演示", html)
        self.assertIn("工程诊断", html)
        self.assertNotIn("运行 infer-rsi ops", html)
        self.assertIn("AbortController", html)
        self.assertIn("visibilitychange", html)
        self.assertIn("能力全景 · Beyond InferenceX", html)
        self.assertIn("用户手册与数据集白皮书", html)
        self.assertIn('id="nt-rd" class="tech-only"', html)
        self.assertIn(".nav-tabs button.tech-only{display:none}", html)
        self.assertIn("ov-pareto-svg", html)
        self.assertIn("showDsPop", html)
        self.assertIn("jumpToDataset", html)
        self.assertIn("通用在线业务流量（实时自感知）", html)
        m = re.search(r"<script>(.*)</script>", html, re.S)
        self.assertIsNotNone(m)
        with tempfile.TemporaryDirectory() as td:
            js_p = Path(td) / "dash.js"
            js_p.write_text(m.group(1), encoding="utf-8")
            cp = subprocess.run(["node", "--check", str(js_p)], capture_output=True, text=True)
            self.assertEqual(cp.returncode, 0, cp.stderr)

    def test_live_server_and_router_collection(self) -> None:
        router_payload = {
            "router_version": "v2.13",
            "scheduler": "dual_balanced",
            "p_dual_ledger": {
                "enabled": True,
                "chunk_bytes": 2048,
                "est_total_tokens": 120000,
                "est_matched_tokens": 108000,
                "engine_prompt_tokens": 120000,
                "engine_cached_tokens": 110400,
            },
            "elastic_lifecycle": {"rebind_ok": 2},
            "p_affinity_hits": 95,
            "p_affinity_overflows": 5,
            "d_affinity_hits": 88,
            "d_affinity_overflows": 12,
            "prefillers": [{"slot_id": 0, "state": "live", "host": "127.0.0.1", "port": 0, "active_reqs": 3, "active_tokens": 6000, "active_kv_tokens": 72000, "ewma_tpot_ms": 0.0}],
            "decoders": [{"slot_id": 1, "state": "live", "host": "127.0.0.1", "port": 0, "active_reqs": 0, "active_tokens": 0, "active_kv_tokens": 0, "ewma_tpot_ms": 14.5}],
        }

        class _Stub(BaseHTTPRequestHandler):
            def log_message(self, fmt, *a):
                return

            def do_GET(self):
                body = json.dumps(router_payload).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(body)

        stub = ThreadingHTTPServer(("127.0.0.1", 0), _Stub)
        t_stub = threading.Thread(target=stub.serve_forever, daemon=True)
        t_stub.start()
        try:
            url = f"http://127.0.0.1:{stub.server_address[1]}"
            with patch(
                "infer_rsi.graph_lifecycle.live_demo_telemetry.collect_npu_smi_live",
                return_value=parse_npu_smi_output(SAMPLE_NPU_SMI),
            ):
                snap = collect_cluster_snapshot(url, total_dies=2, poll_worker_metrics=False)
            self.assertEqual(snap.active_p_dies, 1)
            self.assertEqual(snap.sleeping_dies, 1)
            self.assertGreater(snap.freed_hbm_gib, 50.0)
            self.assertEqual(snap.rebind_ok, 2)
            self.assertTrue(snap.dual_ledger_enabled)
            self.assertAlmostEqual(snap.dual_ledger_saved_pct, 92.0, places=1)
            self.assertEqual(snap.p_total_kv_tokens, 72000)
            self.assertEqual(snap.p_total_compute_tokens, 6000)
        finally:
            stub.shutdown()
            stub.server_close()

        srv = create_live_dashboard_server("127.0.0.1", 0)
        t_srv = threading.Thread(target=srv.serve_forever, daemon=True)
        t_srv.start()
        try:
            base = f"http://127.0.0.1:{srv.server_address[1]}"
            html = urlopen(f"{base}/", timeout=3).read().decode("utf-8")
            self.assertIn("云推理服务", html)
            snap_json = json.loads(urlopen(f"{base}/api/snapshot", timeout=3).read().decode("utf-8"))
            self.assertEqual(len(snap_json["dies"]), 16)
            self.assertIn("active_workload", snap_json)
            ov_json = json.loads(urlopen(f"{base}/api/overview", timeout=3).read().decode("utf-8"))
            self.assertEqual(len(ov_json["hero_cards"]), 5)
            self.assertEqual(len(ov_json["dataset_cards"]), 8)
            self.assertGreaterEqual(len(ov_json["points"]), 8)
        finally:
            srv.shutdown()
            srv.server_close()

    def test_active_workload_sdk_and_fallback(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            sf = Path(td) / "wl.json"
            buf = io.StringIO()
            with patch("sys.stdout", buf):
                rc = cli_main(["bench", "active", "--show", "--state-file", str(sf)])
            self.assertEqual(rc, 0)
            fallback = json.loads(buf.getvalue())
            self.assertFalse(fallback["is_registered"])
            self.assertEqual(fallback["title_zh"], "通用在线业务流量（实时自感知）")

            buf2 = io.StringIO()
            with patch("sys.stdout", buf2):
                rc2 = cli_main(["bench", "active", "--bench-id", "comm_multitenant_24k_zipf", "--state-file", str(sf)])
            self.assertEqual(rc2, 0)
            reg = json.loads(buf2.getvalue())
            self.assertTrue(reg["is_registered"])
            self.assertEqual(reg["track"], "commercial")
            self.assertIn("390", reg["expected_effect_zh"])

            buf3 = io.StringIO()
            with patch("sys.stdout", buf3):
                rc3 = cli_main(["bench", "active", "--clear", "--state-file", str(sf)])
            self.assertEqual(rc3, 0)
            cleared = json.loads(buf3.getvalue())
            self.assertFalse(cleared["is_registered"])
            self.assertEqual(cleared["title_zh"], "通用在线业务流量（实时自感知）")

    def test_console_anti_rot_self_audit_passes(self) -> None:
        from devtools.console_audit import audit_console_anti_rot

        repo_root = Path(__file__).resolve().parents[1]
        issues = audit_console_anti_rot(repo_root)
        self.assertEqual(issues, [], f"Console anti-rot audit found issues: {issues}")

    def test_console_overview_gracefully_handles_missing_devtools(self) -> None:
        from infer_rsi.graph_lifecycle.console_overview_data import build_console_overview_payload

        with patch("infer_rsi.graph_lifecycle.console_overview_data.importlib.import_module", side_effect=ModuleNotFoundError("no devtools")):
            ov = build_console_overview_payload()
        self.assertEqual(ov["upstream_portfolio"]["rows"], [])
        self.assertGreaterEqual(len(ov["hero_cards"]), 5)

    def test_physical_die_slot_stability_on_kv_both_rebind(self) -> None:
        from infer_rsi.graph_lifecycle.live_demo_telemetry import _assign_physical_die_slots

        url = "http://127.0.0.1:19991"
        p_4p4d = [{"host": "127.0.0.1", "port": 21700 + i * 10} for i in range(4)]
        d_4p4d = [{"host": "127.0.0.1", "port": 21740 + i * 10} for i in range(4)]
        m1 = _assign_physical_die_slots(url, p_4p4d, d_4p4d, 8)
        self.assertEqual({k: (v[0], v[1]["port"]) for k, v in m1.items()}, {
            0: ("P", 21700), 1: ("P", 21710), 2: ("P", 21720), 3: ("P", 21730),
            4: ("D", 21740), 5: ("D", 21750), 6: ("D", 21760), 7: ("D", 21770),
        })
        # Phase 3: P3 (21730) rebinds P->D (3P+5D) — Die #3 MUST flip in-place, Dies 4..7 MUST NOT shift!
        p_3p5d = p_4p4d[:3]
        d_3p5d = d_4p4d + [{"host": "127.0.0.1", "port": 21730}]
        m3 = _assign_physical_die_slots(url, p_3p5d, d_3p5d, 8)
        self.assertEqual(m3[3][0], "D")
        self.assertEqual(m3[3][1]["port"], 21730)
        self.assertEqual(m3[4][1]["port"], 21740)
        self.assertEqual(m3[7][1]["port"], 21770)

    def test_cli_tidal_bench_and_export_html(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tr = Path(td) / "trace.json"
            ht = Path(td) / "dash.html"
            buf = io.StringIO()
            with patch("sys.stdout", buf):
                rc = cli_main(["bench", "tidal-bench", "--dry-run", "--out", str(tr), "--export-html", str(ht)])
            self.assertEqual(rc, 0)
            self.assertTrue(tr.exists() and ht.exists())
            data = json.loads(buf.getvalue())
            self.assertTrue(data["ok"])
            self.assertEqual(data["timeline_frames"], 4)

    def test_separated_docs_portal_and_ops_console_modes(self) -> None:
        docs_html = render_live_dashboard_html(live=True, mode="docs")
        ops_html = render_live_dashboard_html(live=False, mode="ops")
        self.assertIn('"mode": "docs"', docs_html)
        self.assertIn('"live": false', docs_html)
        self.assertIn('"timeline": []', docs_html)
        self.assertIn("hero_cards", docs_html)
        self.assertIn('"mode": "ops"', ops_html)
        self.assertIn('"overview": {}', ops_html)
        with self.assertRaises(ValueError):
            render_live_dashboard_html(mode="invalid")


if __name__ == "__main__":
    unittest.main()
