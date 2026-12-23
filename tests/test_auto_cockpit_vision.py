# SPDX-License-Identifier: Apache-2.0
"""Unit tests for Auto-T5 third axis — vehicle vision evaluator (100 cases, zero-NPU)."""
from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

from infer_rsi.bench.auto_cockpit_vision import (
    COCKPIT_VISION_SUITE,
    build_manifest_vision_request,
    build_vision_prompt_schema,
    evaluate_cockpit_vision_run,
    load_vision_image_manifest,
    score_vision_case,
)


class TestAutoCockpitVision(unittest.TestCase):
    def test_suite_is_100_and_balanced(self) -> None:
        self.assertEqual(len(COCKPIT_VISION_SUITE), 100)
        drive = [c for c in COCKPIT_VISION_SUITE if c.axis == "drive_lm"]
        ocr = [c for c in COCKPIT_VISION_SUITE if c.axis == "ocrbench"]
        self.assertEqual(len(drive), 50)
        self.assertEqual(len(ocr), 50)
        ids = [c.case_id for c in COCKPIT_VISION_SUITE]
        self.assertEqual(len(ids), len(set(ids)), "case ids must be unique")

    def test_score_case_normalized_match(self) -> None:
        case = COCKPIT_VISION_SUITE[0]  # drive_lm
        kw = case.expected_keywords[0]
        self.assertTrue(score_vision_case(case, f"应该{kw}，注意安全")["passed"])
        self.assertFalse(score_vision_case(case, "完全无关的回答 zzz")["passed"])

    def test_ocr_reading_contains(self) -> None:
        ocr = [c for c in COCKPIT_VISION_SUITE if c.axis == "ocrbench"]
        case = ocr[0]
        reading = case.expected_keywords[0]
        self.assertTrue(score_vision_case(case, f"读数为 {reading}")["passed"])
        self.assertFalse(score_vision_case(case, "看不清")["passed"])

    def test_full_pass_gate(self) -> None:
        responses = {c.case_id: " ".join(c.expected_keywords) for c in COCKPIT_VISION_SUITE}
        env = evaluate_cockpit_vision_run(responses)
        self.assertEqual(env.status, "PASS")
        self.assertEqual(env.data["pass_rate"], 1.0)
        self.assertEqual(env.data["by_axis"]["drive_lm"], 1.0)
        self.assertEqual(env.data["by_axis"]["ocrbench"], 1.0)

    def test_full_fail_gate(self) -> None:
        responses = {c.case_id: "无关" for c in COCKPIT_VISION_SUITE}
        env = evaluate_cockpit_vision_run(responses)
        self.assertEqual(env.status, "FAIL")
        codes = {f.code for f in env.findings if f.severity.value == "error"}
        self.assertIn("BENCH_VIS_DRIVE_LM", codes)
        self.assertIn("BENCH_VIS_OCRBENCH", codes)

    def test_missing_responses_counted_as_errors(self) -> None:
        env = evaluate_cockpit_vision_run({})  # nothing answered
        self.assertEqual(env.status, "FAIL")
        err = [f for f in env.findings if f.code == "BENCH_VIS_ERRORS"][0]
        self.assertEqual(err.severity.value, "error")
        self.assertEqual(err.evidence["errors"], 100)

    def test_axis_gate_boundary(self) -> None:
        # drive_lm exactly at 0.90 passes, below fails; ocrbench 0.85 gate analogous
        suite = COCKPIT_VISION_SUITE
        responses = {}
        for c in suite:
            responses[c.case_id] = " ".join(c.expected_keywords)
        # knock out 6 drive_lm (>10% of 50) -> below 0.90 gate
        drive_ids = [c.case_id for c in suite if c.axis == "drive_lm"]
        for cid in drive_ids[:6]:
            responses[cid] = "无关"
        env = evaluate_cockpit_vision_run(responses)
        self.assertEqual(env.status, "FAIL")  # drive_lm 44/50 = 0.88 < 0.90

    def test_schema_shape(self) -> None:
        case = COCKPIT_VISION_SUITE[0]
        schema = build_vision_prompt_schema(case)
        self.assertEqual(schema["case_id"], case.case_id)
        self.assertEqual(schema["max_tokens"], 64)
        self.assertEqual(len(schema["messages"]), 2)
        self.assertEqual(schema["messages"][1]["content"][1]["type"], "image_url")

    def test_manifest_loader_single_and_multicam_redacts_host_paths(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "front.jpg").write_bytes(b"\xff\xd8\xff\xe0FAKEJPEG1")
            (root / "rear.png").write_bytes(b"\x89PNG\r\n\x1a\nFAKEPNG2")
            mf = root / "manifest.jsonl"
            mf.write_text(
                "\n".join([
                    json.dumps({"case_id": "R1", "axis": "drive_lm", "cam_id": "front", "path": "front.jpg", "prompt": "红灯?", "expected_keywords": ["停车"]}),
                    json.dumps({"case_id": "R2", "axis": "ocrbench", "images": ["front.jpg", "rear.png"], "prompt": "读数?", "expected_keywords": ["60"]}),
                ]) + "\n",
                encoding="utf-8",
            )
            entries = load_vision_image_manifest(mf)
            self.assertEqual(len(entries), 2)
            self.assertEqual(entries[0].image_labels, ("front:front.jpg",))
            self.assertTrue(entries[0].image_data_urls[0].startswith("data:image/jpeg;base64,"))
            self.assertEqual(len(entries[1].image_data_urls), 2)
            self.assertTrue(entries[1].image_data_urls[1].startswith("data:image/png;base64,"))
            payload = build_manifest_vision_request(entries[1])
            dumped = json.dumps(payload)
            self.assertNotIn(str(root), dumped, "Host temp path must never leak into payload")
            self.assertEqual(len(payload["messages"][1]["content"]), 3)  # text + 2 images

    def test_manifest_loader_rejects_path_traversal_and_missing_files(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            mf_escape = root / "escape.jsonl"
            mf_escape.write_text(json.dumps({"case_id": "E1", "path": "../etc/passwd", "prompt": "x"}) + "\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                load_vision_image_manifest(mf_escape)

            mf_missing = root / "missing.jsonl"
            mf_missing.write_text(json.dumps({"case_id": "M1", "path": "does_not_exist.jpg", "prompt": "x"}) + "\n", encoding="utf-8")
            with self.assertRaises(FileNotFoundError):
                load_vision_image_manifest(mf_missing)


if __name__ == "__main__":
    unittest.main()
