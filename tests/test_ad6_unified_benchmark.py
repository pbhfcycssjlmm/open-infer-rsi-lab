# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Zero-NPU unit & local-HTTP E2E tests for AD-6 Unified Automotive Cloud Benchmark."""
from __future__ import annotations

import base64
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import hashlib
import io
import json
from pathlib import Path
import struct
import tarfile
import tempfile
import threading
import unittest
from unittest.mock import patch
import zlib

from infer_rsi.bench import ad6_corpus
from infer_rsi.bench import cc_stage_score as runner
from infer_rsi.bench import verify_submission as vs
from infer_rsi.bench.cc_scorecard import (
    AD6_LADDER,
    AD6_LADDER_BY_ID,
    AD6_OFFLINE_CERTIFICATIONS,
    AD6_PREREQUISITE_GATES,
    COMPOSITE_LADDER,
    EXAM_PROFILES,
    SubMeasurement,
    build_leaderboard,
    build_scorecard,
    build_stacked_bar,
    ladder_for_exam,
)


def _make_distinct_jpeg_bytes(tag: str) -> bytes:
    """Create distinct JPEG-magic byte payloads simulating real multi-camera photos."""
    digest = hashlib.sha256(tag.encode("utf-8")).digest()
    body = digest * (16 + (digest[0] % 17)) + tag.encode("utf-8")
    return b"\xff\xd8\xff\xe0\x00\x10JFIF\x00\x01\x01\x00\x00\x01\x00\x01\x00\x00" + body + b"\xff\xd9"


def _create_mock_nuscenes_dir(root: Path, *, num_frames: int = 8) -> Path:
    """Create a realistic nuScenes v1.0-mini directory with 4 synchronized camera folders."""
    base_ts = 1532402927612460
    for cam in ad6_corpus.NUSCENES_DEFAULT_CAMS:
        cdir = root / "samples" / cam
        cdir.mkdir(parents=True, exist_ok=True)
        for idx in range(num_frames):
            ts = base_ts + idx * 500000
            fname = f"n015-2018-07-24-11-22-45+0800__{cam}__{ts}.jpg"
            (cdir / fname).write_bytes(_make_distinct_jpeg_bytes(f"nus:{cam}:{idx}:{ts}"))
    meta_dir = root / "v1.0-mini"
    meta_dir.mkdir(parents=True, exist_ok=True)
    scenes = [
        {"token": "s1", "name": "scene-0061", "description": "Parked truck, construction, intersection, turn left, following a van"},
        {"token": "s2", "name": "scene-0103", "description": "Many peds right, wait for turning car, long bike rack"},
    ]
    (meta_dir / "scene.json").write_text(json.dumps(scenes), encoding="utf-8")
    return root


def _create_mock_nuscenes_tgz(tgz_path: Path, *, num_frames: int = 6) -> Path:
    """Create a mock v1.0-mini.tgz containing 4 cameras, scene.json, and a LiDAR sweep file."""
    base_ts = 1532402927612460
    with tarfile.open(tgz_path, "w:gz") as tf:
        for cam in ad6_corpus.NUSCENES_DEFAULT_CAMS:
            for idx in range(num_frames):
                ts = base_ts + idx * 500000
                data = _make_distinct_jpeg_bytes(f"tgz:{cam}:{idx}:{ts}")
                info = tarfile.TarInfo(name=f"samples/{cam}/n015__{cam}__{ts}.jpg")
                info.size = len(data)
                tf.addfile(info, io.BytesIO(data))
        scene_bytes = json.dumps([
            {"token": "s1", "name": "scene-0061", "description": "Urban rainy intersection with cyclists"}
        ]).encode("utf-8")
        s_info = tarfile.TarInfo(name="v1.0-mini/scene.json")
        s_info.size = len(scene_bytes)
        tf.addfile(s_info, io.BytesIO(scene_bytes))
        lidar_bytes = b"\x00\x01\x02\x03" * 2048
        l_info = tarfile.TarInfo(name="sweeps/LIDAR_TOP/n015__LIDAR_TOP__1532402927612460.pcd.bin")
        l_info.size = len(lidar_bytes)
        tf.addfile(l_info, io.BytesIO(lidar_bytes))
    return tgz_path


class _MockOpenAIServer:
    """Lightweight local SSE OpenAI chat + /reset_prefix_cache mock server."""

    def __init__(self) -> None:
        self.chat_payloads: list[dict] = []
        self.reset_hits = 0
        self._lock = threading.Lock()
        parent = self

        class _Handler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args) -> None:  # noqa: A002
                return

            def do_POST(self) -> None:
                length = int(self.headers.get("Content-Length", "0"))
                raw = self.rfile.read(length) if length > 0 else b"{}"
                if self.path.endswith("/reset_prefix_cache"):
                    with parent._lock:
                        parent.reset_hits += 1
                    body = json.dumps({"ok": True}).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                    return
                payload = json.loads(raw.decode("utf-8"))
                with parent._lock:
                    parent.chat_payloads.append(payload)
                if not payload.get("stream", False):
                    resp = json.dumps({
                        "id": "cmpl-warm",
                        "choices": [{"message": {"role": "assistant", "content": "OK"}}],
                        "usage": {"prompt_tokens": 128, "completion_tokens": 2},
                    }).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(resp)))
                    self.end_headers()
                    self.wfile.write(resp)
                    return
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                import time as _t
                _t.sleep(0.008)
                chunks = [
                    {"choices": [{"delta": {"content": "已确认车控指令并评估四路环视路况："}}]},
                    {"choices": [{"delta": {"content": "前方车道通畅，保持当前 NOA 居中巡航与安全车距。"}}]},
                    {"choices": [], "usage": {"prompt_tokens": 640, "completion_tokens": 24}},
                ]
                for ch in chunks:
                    self.wfile.write(f"data: {json.dumps(ch, ensure_ascii=False)}\n\n".encode("utf-8"))
                self.wfile.write(b"data: [DONE]\n\n")
                self.wfile.flush()

        class _HighBacklogServer(ThreadingHTTPServer):
            request_queue_size = 128

        self._httpd = _HighBacklogServer(("127.0.0.1", 0), _Handler)
        self.url = f"http://127.0.0.1:{self._httpd.server_address[1]}"
        self._thread = threading.Thread(target=self._httpd.serve_forever, daemon=True)

    def __enter__(self) -> "_MockOpenAIServer":
        self._thread.start()
        return self

    def __exit__(self, *_args) -> None:
        self._httpd.shutdown()
        self._httpd.server_close()
        self._thread.join(timeout=3)


class TestAD6ScorecardAndCorpus(unittest.TestCase):
    def test_ad6_ladder_weights_sum_to_one_and_preserves_legacy_cc_bench(self) -> None:
        self.assertEqual(len(COMPOSITE_LADDER), 8)
        self.assertEqual(len(ladder_for_exam("qwen4_multimodal_online")), 7)
        self.assertEqual(len(ladder_for_exam("full_8_suite")), 8)

        ad6 = ladder_for_exam("ad_6_unified")
        self.assertEqual(len(ad6), 6)
        self.assertEqual(ad6, AD6_LADDER)
        self.assertEqual(
            [s.sub_id for s in ad6],
            [
                "ad_1_short_cmd",
                "ad_2_long_gen",
                "ad_3_vision_cockpit",
                "ad_4_longctx_hol",
                "ad_5_fleet_hotspot",
                "ad_6_tidal_elastic",
            ],
        )
        self.assertAlmostEqual(sum(s.difficulty for s in ad6), 1.00, places=6)
        self.assertEqual(
            [s.difficulty for s in ad6],
            [0.15, 0.10, 0.25, 0.20, 0.15, 0.15],
        )
        self.assertTrue(AD6_LADDER_BY_ID["ad_3_vision_cockpit"].multimodal)
        self.assertEqual(AD6_LADDER_BY_ID["ad_5_fleet_hotspot"].prefix_reuse, 0.9)
        self.assertIn("mme_2374", AD6_PREREQUISITE_GATES)
        self.assertIn("cockpit_200_func_call", AD6_PREREQUISITE_GATES)
        self.assertIn("anti_cheat_and_warmup", AD6_PREREQUISITE_GATES)
        self.assertEqual(AD6_OFFLINE_CERTIFICATIONS, ("512k_to_1m_driving_log_replay",))
        self.assertEqual(EXAM_PROFILES["ad_6_unified"]["default_unit_mode"], "card")

    def test_automotive_corpus_banks_and_diversity_audit_all_six_subsets(self) -> None:
        self.assertGreaterEqual(len(ad6_corpus.AD_CITIES_AND_ROADS), 24)
        self.assertGreaterEqual(len(ad6_corpus.AD_WEATHER_LIGHTING), 16)
        self.assertGreaterEqual(len(ad6_corpus.AD_TOOL_SCHEMAS), 20)
        self.assertGreaterEqual(len(ad6_corpus.AD_TROUBLESHOOTING_CASES), 18)
        self.assertGreaterEqual(len(ad6_corpus.AD_MANUAL_AND_LAW_SECTIONS), 16)
        self.assertGreaterEqual(len(ad6_corpus.AD_FLEET_TENANTS), 20)

        with tempfile.TemporaryDirectory() as td:
            nus_dir = _create_mock_nuscenes_dir(Path(td) / "nus", num_frames=16)
            for sub in AD6_LADDER:
                reqs, vsrc = ad6_corpus.build_ad6_subdataset_requests(
                    sub.sub_id,
                    16,
                    seed=20261230,
                    prefix_tag="MEAS-R1",
                    concurrency=4,
                    vision_dataset_dir=nus_dir if sub.multimodal else None,
                )
                self.assertGreaterEqual(len(reqs), 16)
                if sub.multimodal:
                    self.assertEqual(vsrc, ad6_corpus.VISION_SOURCE_REAL_NUSCENES)
                audit = ad6_corpus.audit_corpus_diversity(
                    reqs, cold_cache_expected=(sub.prefix_reuse == 0.0)
                )
                self.assertTrue(audit["passed"], f"{sub.sub_id} failed diversity audit: {audit}")
                self.assertEqual(audit["unique_prompt_ratio"], 1.0)
                self.assertEqual(audit["mechanical_repeat_rate"], 0.0)
                if sub.prefix_reuse == 0.0:
                    self.assertEqual(audit["unique_prefix_ratio"], 1.0)

    def test_synthetic_720p_4cam_png_headers_and_unique_pixel_hashes(self) -> None:
        uris_r0 = ad6_corpus.make_multicam_720p_png_uris(req_idx=0, num_cams=4, width=1280, height=720, salt="ut")
        uris_r1 = ad6_corpus.make_multicam_720p_png_uris(req_idx=1, num_cams=4, width=1280, height=720, salt="ut")
        all_uris = uris_r0 + uris_r1
        self.assertEqual(len(all_uris), 8)
        hashes: set[str] = set()
        for uri in all_uris:
            self.assertTrue(uri.startswith("data:image/png;base64,"))
            raw = base64.b64decode(uri.split(",", 1)[1])
            self.assertTrue(raw.startswith(b"\x89PNG\r\n\x1a\n"))
            # Verify IHDR chunk reports exact 1280x720 RGB8
            ihdr_len = struct.unpack(">I", raw[8:12])[0]
            self.assertEqual(ihdr_len, 13)
            self.assertEqual(raw[12:16], b"IHDR")
            w, h, bit_depth, color_type = struct.unpack(">IIBB", raw[16:26])
            self.assertEqual((w, h, bit_depth, color_type), (1280, 720, 8, 2))
            # Verify IDAT decompresses cleanly to height * (1 + width * 3) bytes
            idat_off = 8 + 12 + ihdr_len
            idat_len = struct.unpack(">I", raw[idat_off : idat_off + 4])[0]
            self.assertEqual(raw[idat_off + 4 : idat_off + 8], b"IDAT")
            pixels = zlib.decompress(raw[idat_off + 8 : idat_off + 8 + idat_len])
            self.assertEqual(len(pixels), 720 * (1 + 1280 * 3))
            hashes.add(hashlib.sha256(raw).hexdigest())
        self.assertEqual(len(hashes), 8)

    def test_vision_anti_fake_gate_blocks_missing_real_dataset(self) -> None:
        with self.assertRaises(ValueError) as ctx:
            ad6_corpus.resolve_ad6_vision_source(vision_dataset_dir=None, allow_synthetic_vision=False)
        self.assertIn("--vision-dataset-dir", str(ctx.exception))
        self.assertIn("nuscenes.org", str(ctx.exception))

        # CLI cc_stage_score must also fail-fast before running when neither flag is supplied
        with tempfile.TemporaryDirectory() as td:
            with self.assertRaises(SystemExit) as sys_ctx:
                runner.main([
                    "--url", "http://127.0.0.1:9",
                    "--stage-id", "blocked_run",
                    "--stage-label", "Blocked",
                    "--hw-profile", "atlas_a3_910c_8die",
                    "--topology", "dp8",
                    "--exam-profile", "ad_6_unified",
                    "--requests", "4",
                    "--rounds", "1",
                    "--warmup", "0",
                    "--archive-dir", td,
                    "--out", str(Path(td) / "out.json"),
                ])
            self.assertIn("AD6_VISION_GATE_BLOCKED", str(sys_ctx.exception))

    def test_prepare_nuscenes_cameras_only_from_mock_tgz_and_real_dir_loader(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            tgz = _create_mock_nuscenes_tgz(root / "v1.0-mini.tgz", num_frames=6)
            out_dir = root / "nuscenes_prepared"
            rc = ad6_corpus.main([
                "prepare-nuscenes",
                "--raw-tgz", str(tgz),
                "--out-dir", str(out_dir),
                "--cameras-only",
                "--cams", "4",
            ])
            self.assertEqual(rc, 0)
            # LiDAR sweeps MUST be skipped by --cameras-only
            self.assertFalse((out_dir / "sweeps").exists())
            manifest_path = out_dir / "ad6_vision_manifest.json"
            self.assertTrue(manifest_path.is_file())
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            self.assertEqual(manifest["vision_data_source"], "real_nuscenes")
            self.assertEqual(manifest["bundle_count"], 6)
            self.assertEqual(manifest["frame_count"], 24)
            self.assertEqual(manifest["unique_sha256_ratio"], 1.0)
            self.assertTrue(manifest["raw_tgz_sha256"])
            self.assertEqual(manifest["scene_descriptions"], ["Urban rainy intersection with cyclists"])

            # Both directory path and ad6_vision_manifest.json load identically as real_nuscenes
            src_dir, b_dir = ad6_corpus.load_real_vision_dataset(out_dir, num_cams=4)
            src_json, b_json = ad6_corpus.load_real_vision_dataset(manifest_path, num_cams=4)
            self.assertEqual(src_dir, "real_nuscenes")
            self.assertEqual(src_json, "real_nuscenes")
            self.assertEqual(len(b_dir), 6)
            self.assertEqual(len(b_json), 6)
            self.assertTrue(b_dir[0].image_uris[0].startswith("data:image/jpeg;base64,"))

            # Generic real image dir -> real_dir
            generic = root / "generic_imgs"
            generic.mkdir()
            for idx in range(8):
                (generic / f"frame_{idx:03d}.jpg").write_bytes(_make_distinct_jpeg_bytes(f"gen:{idx}"))
            src_gen, b_gen = ad6_corpus.load_real_vision_dataset(generic, num_cams=4)
            self.assertEqual(src_gen, "real_dir")
            self.assertEqual(len(b_gen), 2)

            # DriveLM-style nested real text JSON loader
            txt_p = root / "drivelm_qa.json"
            txt_p.write_text(json.dumps({
                "scene_01": {"frame_01": {"QA": [{"Q": "前方右侧施工锥桶是否侵占当前行车道？请给出避让动作。"}]}}
            }, ensure_ascii=False), encoding="utf-8")
            loaded_texts = ad6_corpus.load_real_text_dataset(txt_p)
            self.assertEqual(len(loaded_texts), 1)
            self.assertIn("施工锥桶", loaded_texts[0])


class TestAD6ExecutionAndAudit(unittest.TestCase):
    def test_ad4_longctx_hol_enforces_tiered_short_800ms_vs_long_3000ms_sla(self) -> None:
        sub = AD6_LADDER_BY_ID["ad_4_longctx_hol"]

        def fake_send(_url, _model, req):
            # 1200ms TTFT fails short_cmd (<= 800ms) but passes long_ctx (<= 3000ms)!
            return {
                "req_id": req.req_id,
                "ok": True,
                "error": "",
                "ttft_ms": 1200.0,
                "tpot_ms": 20.0,
                "prompt_tokens": 2048,
                "cached_prompt_tokens": 0,
                "output_tokens": 48,
                "max_tokens": req.max_tokens,
                "text": "已按整车手册与实时路况完成安全核对并输出规范车控建议。",
            }

        res = runner.run_one_subdataset(
            "http://127.0.0.1:9999",
            "qwen4-35b-a3b",
            sub,
            count=16,
            concurrency=4,
            seed=42,
            warmup=0,
            sender=fake_send,
        )
        # 16 requests -> 4 long_ctx (25%) pass, 12 short_cmd (75%) fail -> overall SLA pass rate = 0.25
        self.assertEqual(res["total_requests"], 16)
        self.assertEqual(res["passed_requests"], 4)
        self.assertAlmostEqual(res["sla_pass_rate"], 0.25, places=4)
        tiers = res["per_tier_sla"]
        self.assertEqual(tiers["short_cmd"]["total"], 12)
        self.assertEqual(tiers["short_cmd"]["passed"], 0)
        self.assertEqual(tiers["short_cmd"]["ttft_sla_ms"], 800.0)
        self.assertEqual(tiers["cold_long_upload"]["total"], 2)
        self.assertEqual(tiers["cold_long_upload"]["passed"], 2)
        self.assertEqual(tiers["cold_long_upload"]["ttft_sla_ms"], 3000.0)
        self.assertEqual(tiers["hot_manual_rag"]["total"], 2)
        self.assertEqual(tiers["hot_manual_rag"]["passed"], 2)
        self.assertEqual(tiers["hot_manual_rag"]["ttft_sla_ms"], 3000.0)

    def test_e2e_mock_openai_server_ad6_real_nuscenes_passes_verify_submission(self) -> None:
        with tempfile.TemporaryDirectory() as td, _MockOpenAIServer() as srv:
            root = Path(td)
            nus_dir = _create_mock_nuscenes_dir(root / "nuscenes_mini", num_frames=12)
            arch_dir = root / "archive"
            out_json = root / "ad6_scorecard.json"

            clock_lock = threading.Lock()
            clock = {"t": 1000.0}

            def _deterministic_perf_counter() -> float:
                with clock_lock:
                    clock["t"] += 0.005
                    return clock["t"]

            with patch.object(runner.time, "perf_counter", side_effect=_deterministic_perf_counter):
                rc = runner.main([
                    "--url", srv.url,
                    "--model", "qwen4-35b-a3b",
                    "--stage-id", "ad6_e2e_real_nus",
                    "--stage-label", "AD-6 Real nuScenes 8-die (4-card A3)",
                    "--hw-profile", "atlas_a3_910c_8die",
                    "--num-dies", "8",
                    "--topology", "dp8",
                    "--exam-profile", "ad_6_unified",
                    "--vision-dataset-dir", str(nus_dir),
                    "--ad6-vision-cams", "4",
                    "--mm-payload-order", "image-first",
                    "--requests", "4",
                    "--concurrency", "4",
                    "--rounds", "3",
                    "--warmup", "0",
                    "--discard-first-round",
                    "--mm-warmup-per-prefill", "2",
                    "--reset-url", srv.url,
                    "--archive-dir", str(arch_dir),
                    "--out", str(out_json),
                ])
            self.assertEqual(rc, 0)
            card = json.loads(out_json.read_text(encoding="utf-8"))
            self.assertEqual(card["exam_profile"], "ad_6_unified")
            self.assertEqual(card["unit_mode"], "card")
            self.assertEqual(card["vision_data_source"], "real_nuscenes")
            self.assertEqual(card["subdataset_count"], 6)
            self.assertEqual(card["total_errors"], 0)
            self.assertEqual(card["confidence"], "high")
            self.assertTrue(card["corpus_diversity_audit"]["all_passed"])
            self.assertTrue(card["metadata"]["round_1_warmup_discard"])
            self.assertIn("ad_1_short_cmd", card["metadata"]["first_round_discard"])
            self.assertTrue((arch_dir / "ad6_e2e_real_nus_ad_3_vision_cockpit_r0_discarded.json").is_file())
            self.assertEqual(card["offline_certifications"], ["512k_to_1m_driving_log_replay"])
            self.assertIn("mme_2374", card["prerequisite_gates"])
            self.assertEqual(card["metadata"]["vision_dataset_audit"]["cams_per_request"], 4)

            # Verify HTTP server actually received 4-image image-first multimodal payloads
            mm_reqs = [
                p for p in srv.chat_payloads
                if p.get("stream") and isinstance(p["messages"][0]["content"], list)
            ]
            self.assertGreater(len(mm_reqs), 0)
            parts = mm_reqs[0]["messages"][0]["content"]
            self.assertEqual(len(parts), 5)  # 4 real JPEG images + 1 trailing text part
            self.assertTrue(all(p["type"] == "image_url" for p in parts[:4]))
            self.assertTrue(all(p["image_url"]["url"].startswith("data:image/jpeg;base64,") for p in parts[:4]))
            self.assertEqual(parts[4]["type"], "text")

            # Verify stacked bar has 6 distinct colors and exact segment sums
            bar = build_stacked_bar(card)
            self.assertEqual(bar["segment_count"], 6)
            self.assertEqual(len({g["color"] for g in bar["segments"]}), 6)
            self.assertAlmostEqual(sum(g["contribution"] for g in bar["segments"]), card["composite_score"], places=1)

            # Strict verify_submission audit MUST PASS for real_nuscenes
            audit = vs.audit_result_payload(
                card, min_rounds=3, min_per_subset=4, min_tidal_per_subset=12, expected_dies=8
            )
            self.assertTrue(audit["passed"], f"Expected AD-6 audit PASS, got: {audit['failures']}")
            self.assertIn("ad_6_unified", audit["scorecards"])
            self.assertEqual(audit["scorecards"]["ad_6_unified"]["vision_data_source"], "real_nuscenes")

    def test_synthetic_ut_vision_run_is_rejected_by_verify_submission(self) -> None:
        with tempfile.TemporaryDirectory() as td, _MockOpenAIServer() as srv:
            root = Path(td)
            out_json = root / "ad6_synth.json"
            rc = runner.main([
                "--url", srv.url,
                "--model", "qwen4-35b-a3b",
                "--stage-id", "ad6_synth_ut",
                "--stage-label", "AD-6 Synthetic UT Only",
                "--hw-profile", "atlas_a3_910c_8die",
                "--num-dies", "8",
                "--topology", "dp8",
                "--exam-profile", "ad_6_unified",
                "--allow-synthetic-vision",
                "--ad6-vision-res", "64x36",
                "--ad6-vision-cams", "4",
                "--requests", "4",
                "--concurrency", "4",
                "--rounds", "3",
                "--warmup", "0",
                "--mm-warmup-per-prefill", "2",
                "--reset-url", srv.url,
                "--archive-dir", str(root / "arch"),
                "--out", str(out_json),
            ])
            self.assertEqual(rc, 0)
            card = json.loads(out_json.read_text(encoding="utf-8"))
            self.assertEqual(card["vision_data_source"], "synthetic_ut_only")
            audit = vs.audit_result_payload(
                card, min_rounds=3, min_per_subset=4, min_tidal_per_subset=12, expected_dies=8
            )
            self.assertFalse(audit["passed"])
            joined = "\n".join(audit["failures"])
            self.assertIn("forbids synthetic/unverified vision", joined)
            self.assertIn("synthetic_ut_only", joined)

    def test_ad6_cross_hardware_physical_card_alignment_leaderboard(self) -> None:
        def _mk(hw: str, qps: float, dies: int, mw: float) -> list[SubMeasurement]:
            return [
                SubMeasurement(
                    sub_id=s.sub_id,
                    hardware_profile=hw,
                    offered_qps=qps,
                    effective_goodput_qps=qps,
                    sla_pass_rate=0.98,
                    ttft_p95_ms=500.0,
                    tpot_p95_ms=16.0,
                    tok_per_mw=mw,
                    errors=0,
                    total_requests=144,
                    rounds=3,
                    spread_pct=2.0,
                    num_dies=dies,
                )
                for s in AD6_LADDER
            ]

        entries = [
            {"entry_id": "a3_4card", "service_label": "Atlas A3 (8 die = 4 cards)", "hardware_profile": "atlas_a3_910c_8die",
             "metadata": {"mm_warmup_frames": 16}, "measurements": _mk("atlas_a3_910c_8die", 32.0, 8, 1_500_000.0)},
            {"entry_id": "h800_8card", "service_label": "H800 (8 die = 8 cards)", "hardware_profile": "nvidia_h800_141g_8die",
             "metadata": {"mm_warmup_frames": 16}, "measurements": _mk("nvidia_h800_141g_8die", 32.0, 8, 1_500_000.0)},
        ]
        lb_card = build_leaderboard(list(AD6_LADDER), entries, unit_mode="card")
        self.assertEqual(lb_card["unit_mode"], "card")
        self.assertEqual(lb_card["entries"][0]["entry_id"], "a3_4card")
        self.assertEqual(lb_card["entries"][0]["dimensions"]["throughput"]["score"], 100.0)
        self.assertEqual(lb_card["entries"][1]["dimensions"]["throughput"]["score"], 50.0)
        self.assertEqual(lb_card["entries"][0]["subdatasets"][0]["goodput_per_card"], 8.0)
        self.assertEqual(lb_card["entries"][1]["subdatasets"][0]["goodput_per_card"], 4.0)

    def test_prepare_pandaset_cc_by_4_http_range_and_verify_submission_pass(self) -> None:
        import zipfile
        from infer_rsi.bench.pandaset_loader import PANDASET_DEFAULT_CAMS, prepare_pandaset_dataset

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            zpath = root / "mock_pandaset.zip"
            with zipfile.ZipFile(zpath, "w", compression=zipfile.ZIP_DEFLATED) as zf:
                for sc in ("001", "019", "042"):
                    for fid in ("00", "01", "02"):
                        for cam in PANDASET_DEFAULT_CAMS:
                            zf.writestr(
                                f"pandaset/{sc}/camera/{cam}/{fid}.jpg",
                                _make_distinct_jpeg_bytes(f"panda:{sc}:{cam}:{fid}"),
                            )
                    # LiDAR payload that MUST be skipped completely
                    zf.writestr(f"pandaset/{sc}/lidar/00.pkl.gz", b"\x00" * 4096)

            zip_bytes = zpath.read_bytes()

            class _RangeHandler(BaseHTTPRequestHandler):
                def log_message(self, format: str, *args) -> None:  # noqa: A002
                    return

                def do_HEAD(self) -> None:
                    self.send_response(200)
                    self.send_header("Accept-Ranges", "bytes")
                    self.send_header("Content-Length", str(len(zip_bytes)))
                    self.end_headers()

                def do_GET(self) -> None:
                    rng = self.headers.get("Range", "")
                    assert rng.startswith("bytes=")
                    s_str, e_str = rng[6:].split("-", 1)
                    s, e = int(s_str), int(e_str)
                    chunk = zip_bytes[s:e + 1]
                    self.send_response(206)
                    self.send_header("Content-Length", str(len(chunk)))
                    self.send_header("Content-Range", f"bytes {s}-{e}/{len(zip_bytes)}")
                    self.end_headers()
                    self.wfile.write(chunk)

            srv = ThreadingHTTPServer(("127.0.0.1", 0), _RangeHandler)
            th = threading.Thread(target=srv.serve_forever, daemon=True)
            th.start()
            try:
                out_dir = root / "ad6_pandaset"
                rep = prepare_pandaset_dataset(
                    out_dir=out_dir,
                    zip_url=f"http://127.0.0.1:{srv.server_address[1]}/pandaset.zip",
                    num_cams=4,
                    max_bundles=6,
                    workers=2,
                )
                self.assertTrue(rep["ok"])
                self.assertEqual(rep["vision_data_source"], "real_pandaset")
                self.assertEqual(rep["license"], "CC-BY-4.0")
                self.assertTrue(rep["commercial_use_allowed"])
                self.assertEqual(rep["scene_count"], 3)
                self.assertEqual(rep["bundle_count"], 6)
                self.assertEqual(rep["frame_count"], 24)
                self.assertEqual(rep["unique_sha256_ratio"], 1.0)
                self.assertTrue((out_dir / "NOTICE_PANDASET_CC_BY_4.0.txt").is_file())
                self.assertTrue((out_dir / "SHA256SUMS.txt").is_file())
                self.assertFalse(any(out_dir.rglob("*.pkl.gz")))

                src, bundles = ad6_corpus.load_real_vision_dataset(out_dir, num_cams=4)
                self.assertEqual(src, "real_pandaset")
                self.assertEqual(len(bundles), 6)
                self.assertIn("real_pandaset", vs.AD6_ALLOWED_VISION_SOURCES)
            finally:
                srv.shutdown()
                srv.server_close()

    def test_aggregate_rounds_spread_avoids_low_sla_binomial_explosion(self) -> None:
        from infer_rsi.bench.cc_scorecard import confidence_for

        sub = AD6_LADDER_BY_ID["ad_3_vision_cockpit"]

        def _mk_round(offered: float, sla: float, total: int = 48) -> dict:
            passed = round(total * sla)
            dur = total / offered
            obs = [
                {"ok": True, "ttft_ms": 2000.0, "tpot_ms": 15.0, "output_tokens": 16, "prompt_tokens": 100, "max_tokens": 64, "text": "ok"}
                for _ in range(total)
            ]
            return {
                "raw_observations": obs,
                "duration_s": dur,
                "total_requests": total,
                "passed_requests": passed,
                "sla_pass_rate": passed / total,
                "offered_qps": offered,
                "effective_goodput_qps": passed / dur,
                "avg_power_w": 0.0,
                "lost_packets": 0,
                "fault_event": {"triggered": False},
            }

        # Case 1: Stable overloaded hardware (offered=2.0, SLA 2.1%..6.2%) -> spread ~4.2% (high), NOT 100%
        m_low_sla = runner.aggregate_rounds(
            [_mk_round(2.0, 1 / 48), _mk_round(2.0, 2 / 48), _mk_round(2.0, 3 / 48)],
            sub,
            "nvidia_h800_141g_8die",
            num_dies=8,
        )
        self.assertLess(m_low_sla.spread_pct, 10.0)
        self.assertEqual(confidence_for(m_low_sla), "high")

        # Case 2: Genuine throughput jitter (offered 2.0 -> 3.0) -> still caught as low!
        m_jitter = runner.aggregate_rounds(
            [_mk_round(2.0, 0.9), _mk_round(3.0, 0.9), _mk_round(2.5, 0.9)],
            sub,
            "nvidia_h800_141g_8die",
            num_dies=8,
        )
        self.assertGreater(m_jitter.spread_pct, 30.0)
        self.assertEqual(confidence_for(m_jitter), "low")

        # Case 3: Genuine large SLA cliff swing (20% -> 80%) -> still caught as low!
        m_swing = runner.aggregate_rounds(
            [_mk_round(2.0, 0.20), _mk_round(2.0, 0.50), _mk_round(2.0, 0.80)],
            sub,
            "nvidia_h800_141g_8die",
            num_dies=8,
        )
        self.assertGreater(m_swing.spread_pct, 30.0)
        self.assertEqual(confidence_for(m_swing), "low")


if __name__ == "__main__":
    unittest.main()
