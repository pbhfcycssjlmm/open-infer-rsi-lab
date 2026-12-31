# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Zero-NPU unit tests for CC-Bench v2 per-stage runner (`cc_stage_score`)."""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from infer_rsi.bench import cc_stage_score as runner
from infer_rsi.bench.cc_scorecard import COMPOSITE_LADDER, LADDER_BY_ID


class TestCCStageScore(unittest.TestCase):
    def test_warmup_and_measured_prefix_keys_are_strictly_disjoint(self) -> None:
        for sub in COMPOSITE_LADDER:
            w = runner.build_subdataset_requests(sub, 4, seed=101, prefix_tag="WARMUP")
            m = runner.build_subdataset_requests(sub, 8, seed=202, prefix_tag="MEAS")
            w_keys = {r.shared_prefix_key for r in w}
            m_keys = {r.shared_prefix_key for r in m}
            self.assertTrue(w_keys.isdisjoint(m_keys), f"warmup/measured overlap in {sub.sub_id}")

    def test_apc_reset_called_before_and_after_each_subset(self) -> None:
        sub = LADDER_BY_ID["basic_short_chat"]
        calls: list[list[str]] = []

        def fake_send(_url, _model, req):
            return {
                "req_id": req.req_id, "ok": True, "error": "",
                "ttft_ms": 120.0, "tpot_ms": 12.0, "output_tokens": 32,
                "max_tokens": req.max_tokens, "text": "Concise valid engineering explanation.",
            }

        with patch.object(runner.cc, "reset_prefix_cache", side_effect=lambda urls: calls.append(list(urls))):
            res = runner.run_one_subdataset(
                "http://127.0.0.1:9999", "qwen4", sub,
                count=6, concurrency=2, seed=42, warmup=2,
                reset_urls=["http://127.0.0.1:9999"], sender=fake_send,
            )
        self.assertEqual(len(calls), 2)
        self.assertTrue(res["apc_reset_pre"])
        self.assertTrue(res["apc_reset_post"])
        self.assertEqual(res["warmup_reqs_excluded"], 2)
        self.assertEqual(res["total_requests"], 6)
        self.assertEqual(res["sla_pass_rate"], 1.0)

    def test_empty_or_error_responses_fail_sla_automatically(self) -> None:
        sub = LADDER_BY_ID["basic_short_chat"]

        def fake_send(_url, _model, req):
            if req.req_id == 0:
                return {"req_id": 0, "ok": False, "error": "HTTP 500", "ttft_ms": 0.0, "tpot_ms": 0.0, "output_tokens": 0, "max_tokens": 128, "text": ""}
            if req.req_id == 1:
                return {"req_id": 1, "ok": True, "error": "", "ttft_ms": 50.0, "tpot_ms": 10.0, "output_tokens": 10, "max_tokens": 128, "text": "   "}
            return {"req_id": req.req_id, "ok": True, "error": "", "ttft_ms": 100.0, "tpot_ms": 10.0, "output_tokens": 32, "max_tokens": 128, "text": "Valid detailed answer on Raft consensus."}

        res = runner.run_one_subdataset(
            "http://127.0.0.1:9999", "qwen4", sub,
            count=4, concurrency=2, seed=7, warmup=0, sender=fake_send,
        )
        self.assertEqual(res["errors"], 1)
        self.assertAlmostEqual(res["sla_pass_rate"], 0.5, places=3)
        m = runner.aggregate_rounds([res], sub, "atlas_a5_950dt_8die")
        self.assertAlmostEqual(m.degenerate_ratio, 1 / 3, places=2)

    def test_gpu_power_sampler_parses_nvidia_smi_csv(self) -> None:
        import threading
        samples: list[float] = []
        stop = threading.Event()
        fake_csv = "0, 310.5\n1, 320.5\n2, 999.0\n4, 300.0\n5, 305.0\n"

        def fake_check_output(*_a, **_kw):
            stop.set()
            return fake_csv

        with patch.object(runner.subprocess, "check_output", side_effect=fake_check_output):
            runner.sample_gpu_power(stop, samples, {0, 1, 4, 5})
        self.assertEqual(len(samples), 1)
        self.assertAlmostEqual(samples[0], 1236.0, places=1)

    def test_tidal_phase_shift_is_ordered_blackbox_p_d_p(self) -> None:
        sub = LADDER_BY_ID["high_tidal_phase_shift"]
        self.assertFalse(sub.fault_injection)
        reqs = runner.build_subdataset_requests(sub, 9, seed=11, prefix_tag="MEAS")
        # Phase A (0..2): Prefill-dominant (long prompt, short 48-tok output)
        # Phase B (3..5): Decode-dominant (short prompt, long 512-tok output)
        # Phase C (6..8): Back to Prefill-dominant
        self.assertTrue(all(r.max_tokens == 48 and len(r.prompt) > 5000 for r in reqs[:3]))
        self.assertTrue(all(r.max_tokens == 512 and len(r.prompt) < 1000 for r in reqs[3:6]))
        self.assertTrue(all(r.max_tokens == 48 and len(r.prompt) > 5000 for r in reqs[6:]))

    def test_stream_openai_chat_multimodal_builds_valid_png_data_uri(self) -> None:
        import json

        sub = LADDER_BY_ID["adv_multimodal"]
        req = next(r for r in runner.build_subdataset_requests(sub, 4, seed=7) if r.has_vision_frame)
        captured: list[dict] = []

        class _FakeResp:
            status = 200

            def read(self):
                return b""

            def __iter__(self):
                yield b'data: {"choices":[{"delta":{"content":"Lane clear."}}]}\n'
                yield b'data: {"choices":[],"usage":{"completion_tokens":3}}\n'
                yield b"data: [DONE]\n"

        class _FakeConn:
            def request(self, method, path, body=b"", headers=None):
                captured.append(json.loads(body.decode("utf-8")))

            def getresponse(self):
                return _FakeResp()

            def close(self):
                return None

        with patch("infer_rsi.bench.http_client._acquire_conn", return_value=(("http", "127.0.0.1", 9999, 180), _FakeConn())):
            out = runner.stream_openai_chat("http://127.0.0.1:9999", "qwen4", req)
        self.assertTrue(out["ok"], out)
        self.assertEqual(out["output_tokens"], 3)
        parts = captured[0]["messages"][0]["content"]
        self.assertIsInstance(parts, list)
        # Prefix hygiene: shared text precedes dynamic vision image frame
        self.assertEqual(parts[0]["type"], "text")
        self.assertTrue(parts[1]["image_url"]["url"].startswith("data:image/png;base64,"))

    def test_calibrated_longctx_prompts_stay_within_32k_context_budget(self) -> None:
        sub = LADDER_BY_ID["adv_longctx_rag"]
        reqs = runner.build_subdataset_requests(sub, 4, seed=42, prefix_tag="MEAS")
        for r in reqs:
            words = len(r.prompt.split())
            # 16K target tokens (~12-16K words), strictly well below 32768-token context ceiling
            self.assertGreater(words, 10000)
            self.assertLess(words, 20000)
            self.assertLess(len(r.prompt), 120000)

    def test_mixed_interference_rotates_four_distinct_long_prefixes(self) -> None:
        sub = LADDER_BY_ID["high_mixed_interference"]
        reqs = runner.build_subdataset_requests(sub, 16, seed=7, prefix_tag="MEAS")
        long_keys = {r.shared_prefix_key for r in reqs if ":mix_long:" in r.shared_prefix_key}
        self.assertEqual(len(long_keys), 4)

    def test_markdown_rules_and_tables_not_flagged_degenerate(self) -> None:
        from infer_rsi.bench.proofs import audit_output_quality, is_degenerate_output

        md = (
            "## Raft Leader Election\n"
            "----------------------------------------\n"
            "| Field | Value |\n"
            "| ----- | ----- |\n"
            "| Term  | 1     |\n"
            "──────────────────────────────\n"
            "│ a │ b │ c │ d │ e │ f │ g │ h │ i │ j │ k │ l │\n"
            "Nodes transition cleanly when heartbeat timeouts expire."
        )
        self.assertFalse(is_degenerate_output(md))
        self.assertEqual(audit_output_quality([md])["degenerate_ratio"], 0.0)
        self.assertTrue(is_degenerate_output("aaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"))

    def test_infer_num_dies_handles_6p2d_and_fails_closed(self) -> None:
        self.assertEqual(runner.infer_num_dies("atlas_a5_950dt_8die", "6P2D_urma"), 8)
        self.assertEqual(runner.infer_num_dies("custom_hw", "6p2d_urma"), 8)
        self.assertEqual(runner.infer_num_dies("nvidia_h800", "2P+2D_nixl"), 4)
        with self.assertRaises(ValueError):
            runner.infer_num_dies("unknown_hw", "unknown_topo")

    def test_v21_round_isolation_preserves_length_multiset_and_salts_prefixes(self) -> None:
        sub = LADDER_BY_ID["high_hotspot_skew"]
        r1 = runner.build_subdataset_requests(sub, 64, seed=20261225, prefix_tag="MEAS-R1", shuffle_seed=101)
        r2 = runner.build_subdataset_requests(sub, 64, seed=20261225, prefix_tag="MEAS-R2", shuffle_seed=202)
        self.assertEqual(sorted(len(x.prompt) for x in r1), sorted(len(x.prompt) for x in r2))
        self.assertEqual({x.shared_prefix_key for x in r1}.intersection({x.shared_prefix_key for x in r2}), set())

    def test_v21_tidal_phase_shift_guarantees_full_width_phases(self) -> None:
        sub = LADDER_BY_ID["high_tidal_phase_shift"]
        reqs = runner.build_subdataset_requests(sub, 48, seed=7, prefix_tag="MEAS-R1", concurrency=48)
        self.assertEqual(len(reqs), 144)
        self.assertTrue(all(":tidal_p:" in r.shared_prefix_key for r in reqs[:48]))
        self.assertTrue(all(":tidal_d:" in r.shared_prefix_key for r in reqs[48:96]))
        self.assertTrue(all(":tidal_p:" in r.shared_prefix_key for r in reqs[96:]))

    def test_infer_num_prefill_instances_across_a3_a5_h800_topologies(self) -> None:
        self.assertEqual(
            runner.infer_num_prefill_instances(
                "atlas_a3_910c_16die", "10PureP+2kv_both+4PureD", num_dies=16
            ),
            12,
        )
        self.assertEqual(
            runner.infer_num_prefill_instances("atlas_a3_910c_16die", "pd_10p6d_16die", num_dies=16),
            10,
        )
        self.assertEqual(
            runner.infer_num_prefill_instances("atlas_a3_910c_8die", "pd_2tp2p_4d", num_dies=8),
            2,
        )
        self.assertEqual(
            runner.infer_num_prefill_instances("atlas_a5_950dt_8die", "pd_4p4d", num_dies=8),
            4,
        )
        self.assertEqual(
            runner.infer_num_prefill_instances("nvidia_h800_141g_8die_5p3d", "pd_5p3d", num_dies=8),
            5,
        )
        self.assertEqual(
            runner.infer_num_prefill_instances("atlas_a5_950dt_8die", "dp8", num_dies=8),
            8,
        )
        self.assertEqual(
            runner.infer_num_prefill_instances("atlas_a3_910c_8die", "standalone_1die", num_dies=1),
            1,
        )
        self.assertEqual(
            runner.infer_num_prefill_instances("atlas_a5_950dt_8die", "dp8", num_dies=8, explicit=6),
            6,
        )

    def test_post_readiness_mm_warmup_direct_targets_and_router_unique_prefixes(self) -> None:
        sent: list[tuple[str, dict]] = []
        reset_calls: list[list[str]] = []

        def fake_send(url: str, _model: str, payload: dict) -> dict:
            sent.append((url, payload))
            return {"ok": True, "status": 200, "target_url": url, "elapsed_ms": 5.0, "error": ""}

        targets = [f"http://127.0.0.1:{21000 + i}" for i in range(6)]
        with patch.object(runner.cc, "reset_prefix_cache", side_effect=lambda u: reset_calls.append(list(u))):
            info = runner.run_post_readiness_mm_warmup(
                "http://127.0.0.1:20000",
                "qwen4-35b-a3b",
                mm_warmup_per_prefill=2,
                num_prefill_instances=6,
                target_urls=targets,
                reset_urls=targets,
                sender=fake_send,
            )
        self.assertEqual(info["mm_warmup_mode"], "post_readiness_per_prefill_and_router")
        self.assertEqual(info["mm_warmup_targets"], 6)
        self.assertEqual(info["mm_warmup_direct_frames"], 12)
        self.assertEqual(info["mm_warmup_router_frames"], 6)
        self.assertEqual(info["mm_warmup_frames"], 18)
        self.assertEqual(info["mm_warmup_errors"], 0)
        self.assertEqual(info["mm_warmup_resolution"], "320x180")
        self.assertTrue(info["mm_warmup_apc_reset"])
        self.assertEqual(len(reset_calls), 1)
        # Verify EVERY Prefill/Both target received exactly 2 direct frames
        for t in targets:
            self.assertEqual(sum(1 for u, _ in sent if u == t), 2, f"target {t} missed direct MM warmup")
        self.assertEqual(sum(1 for u, _ in sent if u == "http://127.0.0.1:20000"), 6)
        # Verify strictly unique leading prefixes + valid PNG data URI + trailing text on every frame
        leads = set()
        for _, payload in sent:
            parts = payload["messages"][0]["content"]
            self.assertEqual(len(parts), 3)
            self.assertEqual(parts[0]["type"], "text")
            self.assertEqual(parts[1]["type"], "image_url")
            self.assertTrue(parts[1]["image_url"]["url"].startswith("data:image/png;base64,"))
            self.assertEqual(parts[2]["type"], "text")
            leads.add(parts[0]["text"])
        self.assertEqual(len(leads), 18)

    def test_post_readiness_mm_warmup_router_fanout_and_opt_out_and_text_only_skip(self) -> None:
        sent: list[tuple[str, dict]] = []

        def fake_send(url: str, _model: str, payload: dict) -> dict:
            sent.append((url, payload))
            return {"ok": True, "status": 200, "target_url": url, "elapsed_ms": 3.0, "error": ""}

        # Router-only mode (e.g. H800 5P3D or DP8 without direct target URLs)
        info = runner.run_post_readiness_mm_warmup(
            "http://127.0.0.1:20000",
            "qwen4-35b-a3b",
            mm_warmup_per_prefill=2,
            num_prefill_instances=5,
            sender=fake_send,
        )
        self.assertEqual(info["mm_warmup_mode"], "post_readiness_router_fanout")
        self.assertEqual(info["mm_warmup_frames"], 10)
        self.assertEqual(info["mm_warmup_direct_frames"], 0)
        self.assertEqual(info["mm_warmup_router_frames"], 10)
        self.assertEqual(len(sent), 10)

        # Legacy opt-out (mm_warmup_per_prefill=0) sends zero frames
        sent.clear()
        off = runner.run_post_readiness_mm_warmup(
            "http://127.0.0.1:20000", "qwen4-35b-a3b", mm_warmup_per_prefill=0, num_prefill_instances=5, sender=fake_send
        )
        self.assertEqual(off["mm_warmup_mode"], "disabled")
        self.assertEqual(off["mm_warmup_frames"], 0)
        self.assertEqual(len(sent), 0)

        # Text-only subset list skips MM warmup automatically (e.g. DeepSeek-V4.1)
        skip = runner.run_post_readiness_mm_warmup(
            "http://127.0.0.1:20000", "dsv41", mm_warmup_per_prefill=2, num_prefill_instances=8,
            sender=fake_send, has_multimodal_subset=False,
        )
        self.assertEqual(skip["mm_warmup_mode"], "skipped_no_multimodal_subset")
        self.assertEqual(skip["mm_warmup_frames"], 0)
        self.assertEqual(len(sent), 0)

    def test_main_runs_mm_warmup_before_round1_and_records_manifest_isolation(self) -> None:
        import json
        from infer_rsi.ops.run_archive import diff_run_manifests

        events: list[str] = []

        def fake_mm_send(url: str, _model: str, _payload: dict, **_kw) -> dict:
            events.append(f"mm:{url}")
            return {"ok": True, "status": 200, "target_url": url, "elapsed_ms": 2.0, "error": ""}

        def fake_chat(_url: str, _model: str, req, **_kw) -> dict:
            events.append(f"chat:{req.slice_id}")
            return {
                "req_id": req.req_id, "ok": True, "error": "",
                "ttft_ms": 150.0, "tpot_ms": 12.0, "prompt_tokens": 512,
                "cached_prompt_tokens": 0, "output_tokens": 32,
                "max_tokens": req.max_tokens, "text": "Detailed multimodal engineering answer.",
            }

        with tempfile.TemporaryDirectory() as td:
            arch = Path(td) / "archive"
            out_new = Path(td) / "new.json"
            out_old = Path(td) / "old.json"
            with (
                patch.object(runner, "send_mm_warmup_request", side_effect=fake_mm_send),
                patch.object(runner, "stream_openai_chat", side_effect=fake_chat),
                patch.object(runner.cc, "reset_prefix_cache", return_value={}),
            ):
                rc1 = runner.main([
                    "--url", "http://127.0.0.1:20000",
                    "--model", "qwen4-35b-a3b",
                    "--stage-id", "run_mm_new",
                    "--stage-label", "MM New",
                    "--hw-profile", "atlas_a5_950dt_8die",
                    "--num-dies", "8",
                    "--topology", "pd_4p4d",
                    "--subsets", "adv_multimodal",
                    "--requests", "4",
                    "--concurrency", "2",
                    "--rounds", "1",
                    "--warmup", "0",
                    "--mm-warmup-per-prefill", "2",
                    "--mm-warmup-target-url", "http://127.0.0.1:21000",
                    "--mm-warmup-target-url", "http://127.0.0.1:21001",
                    "--archive-dir", str(arch),
                    "--out", str(out_new),
                ])
                self.assertEqual(rc1, 0)
                # Chronological invariant: EVERY mm warmup request completes strictly BEFORE first chat request
                first_chat_idx = next(i for i, e in enumerate(events) if e.startswith("chat:"))
                self.assertGreater(first_chat_idx, 0)
                self.assertTrue(all(e.startswith("mm:") for e in events[:first_chat_idx]))
                self.assertTrue(all(e.startswith("chat:") for e in events[first_chat_idx:]))

                rc2 = runner.main([
                    "--url", "http://127.0.0.1:20000",
                    "--model", "qwen4-35b-a3b",
                    "--stage-id", "run_mm_legacy",
                    "--stage-label", "MM Legacy",
                    "--hw-profile", "atlas_a5_950dt_8die",
                    "--num-dies", "8",
                    "--topology", "pd_4p4d",
                    "--subsets", "adv_multimodal",
                    "--requests", "4",
                    "--concurrency", "2",
                    "--rounds", "1",
                    "--warmup", "0",
                    "--mm-warmup-per-prefill", "0",
                    "--archive-dir", str(arch),
                    "--out", str(out_old),
                ])
                self.assertEqual(rc2, 0)

            card_new = json.loads(out_new.read_text(encoding="utf-8"))
            card_old = json.loads(out_old.read_text(encoding="utf-8"))
            self.assertEqual(card_new["metadata"]["mm_warmup_mode"], "post_readiness_per_prefill_and_router")
            self.assertEqual(card_new["metadata"]["mm_warmup_frames"], 6)
            self.assertGreaterEqual(card_new["metadata"]["mm_warmup_wall_s"], 0.0)
            self.assertEqual(card_old["metadata"]["mm_warmup_mode"], "disabled")
            self.assertEqual(card_old["metadata"]["mm_warmup_frames"], 0)

            manifests = {
                json.loads(p.read_text(encoding="utf-8"))["run_id"]: json.loads(p.read_text(encoding="utf-8"))
                for p in arch.rglob("*.json")
                if p.parent != arch
            }
            self.assertIn("run_mm_new", manifests)
            self.assertIn("run_mm_legacy", manifests)
            m_new = manifests["run_mm_new"]
            m_old = manifests["run_mm_legacy"]
            self.assertEqual(m_new["params_snapshot"]["mm_warmup_mode"], "post_readiness_per_prefill_and_router")
            self.assertEqual(m_new["params_snapshot"]["mm_warmup_frames"], 6)
            self.assertIn("mm_warmup_wall_s", m_new["result_summary"])
            self.assertIn("mm_warmup_first_frame_ms", m_new["result_summary"])
            self.assertIn("mm_warmup_last_frame_ms", m_new["result_summary"])
            self.assertIn("mm_warmup_cold_delta_ms", m_new["result_summary"])
            self.assertIn("mm_warmup_cold_spike", m_new["result_summary"])
            self.assertIn("mm_warmup_first_frame_ms", card_new["metadata"])
            self.assertIn("mm_warmup_last_frame_ms", card_new["metadata"])
            # Legacy vs New MUST be flagged as FAIRNESS_VIOLATION to block silent mixing
            diff = diff_run_manifests(m_new, m_old)
            self.assertEqual(diff["verdict"], "FAIRNESS_VIOLATION")
            self.assertIn("params.mm_warmup_mode", diff["diffs"])
            self.assertIn("params.mm_warmup_frames", diff["diffs"])

    def test_mm_warmup_detects_cold_start_spike_and_emits_diagnostic_log(self) -> None:
        import io
        from contextlib import redirect_stdout

        def fake_send_spike(url: str, _model: str, payload: dict) -> dict:
            lead = payload["messages"][0]["content"][0]["text"]
            # Cold first frame on target 1 spikes to 4200ms; warm tail frames settle at 120ms
            if "direct-t1-f0" in lead:
                ms = 4200.0
            elif "-f0-" in lead:
                ms = 800.0
            else:
                ms = 120.0
            return {"ok": True, "status": 200, "target_url": url, "elapsed_ms": ms, "error": ""}

        buf = io.StringIO()
        with redirect_stdout(buf):
            info = runner.run_post_readiness_mm_warmup(
                "http://127.0.0.1:20000",
                "qwen4-35b-a3b",
                mm_warmup_per_prefill=2,
                target_urls=["http://127.0.0.1:21000", "http://127.0.0.1:21001"],
                stage_id="a3_spike_probe",
                sender=fake_send_spike,
            )
        self.assertEqual(info["mm_warmup_first_frame_ms"], 4200.0)
        self.assertEqual(info["mm_warmup_last_frame_ms"], 120.0)
        self.assertEqual(info["mm_warmup_cold_delta_ms"], 4080.0)
        self.assertTrue(info["mm_warmup_cold_spike"])
        self.assertIn("MM_COLD_START_SPIKE:", buf.getvalue())
        self.assertIn("a3_spike_probe", buf.getvalue())

        # Router-only two-wave mode with small delta (<3000ms) stays quiet
        buf_quiet = io.StringIO()
        def fake_send_warm(url: str, _model: str, payload: dict) -> dict:
            lead = payload["messages"][0]["content"][0]["text"]
            ms = 450.0 if "router-cold" in lead else 110.0
            return {"ok": True, "status": 200, "target_url": url, "elapsed_ms": ms, "error": ""}

        with redirect_stdout(buf_quiet):
            quiet = runner.run_post_readiness_mm_warmup(
                "http://127.0.0.1:20000",
                "qwen4-35b-a3b",
                mm_warmup_per_prefill=2,
                num_prefill_instances=4,
                stage_id="h800_warm_probe",
                sender=fake_send_warm,
            )
        self.assertEqual(quiet["mm_warmup_first_frame_ms"], 450.0)
        self.assertEqual(quiet["mm_warmup_last_frame_ms"], 110.0)
        self.assertEqual(quiet["mm_warmup_cold_delta_ms"], 340.0)
        self.assertFalse(quiet["mm_warmup_cold_spike"])
        self.assertNotIn("MM_COLD_START_SPIKE", buf_quiet.getvalue())

    def test_a3_and_a5_runners_wire_mm_warmup_default_and_syntax_clean(self) -> None:
        import subprocess

        repo_root = Path(__file__).resolve().parents[1]
        for fname in ("a3_cc_ladder.sh", "a5_cc_ladder.sh", "h800_cc_ladder.sh"):
            fpath = repo_root / "infer_rsi" / "bench" / "runners" / fname
            src = fpath.read_text(encoding="utf-8")
            self.assertIn("MM_WARMUP_PER_PREFILL", src)
            self.assertIn("--mm-warmup-per-prefill", src)
            self.assertIn("--mm-warmup-target-url", src)
            res = subprocess.run(["bash", "-n", str(fpath)], capture_output=True, text=True, check=False)
            self.assertEqual(res.returncode, 0, f"bash -n failed for {fname}: {res.stderr}")


if __name__ == "__main__":
    unittest.main()
