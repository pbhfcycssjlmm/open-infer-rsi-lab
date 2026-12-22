# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Zero-NPU unit tests for Dual-Track Bench Catalog (Technical vs Commercial) & aibrix#3914 Tech Bench."""
from __future__ import annotations

import io
import json
import unittest
from unittest.mock import patch

from ascend_vllm.devtools.bench import (
    BENCH_CATALOG,
    audit_feature_bench_coverage,
    list_benches,
    run_media_url_prefix_tech_bench,
)
from ascend_vllm.devtools.cli import main as cli_main


class TestDualTrackBenchCatalog(unittest.TestCase):
    def test_every_feature_has_both_technical_and_commercial_benches(self) -> None:
        audit = audit_feature_bench_coverage()
        self.assertTrue(audit["ok"], f"Bench coverage gaps: {audit['gaps']}")
        self.assertEqual(audit["verdict"], "DUAL_TRACK_BENCH_COVERAGE_OK")
        self.assertGreaterEqual(audit["total_technical_benches"], 6)
        self.assertGreaterEqual(audit["total_commercial_benches"], 5)
        self.assertEqual(len(BENCH_CATALOG), audit["total_technical_benches"] + audit["total_commercial_benches"])

    def test_track_filtering(self) -> None:
        tech = list_benches(track="technical")
        comm = list_benches(track="commercial")
        self.assertTrue(all(b["track"] == "technical" for b in tech))
        self.assertTrue(all(b["track"] == "commercial" for b in comm))
        aibrix = list_benches(feature="aibrix_3914_media_url_weight")
        tracks = {b["track"] for b in aibrix}
        self.assertEqual(tracks, {"technical", "commercial"})

    def test_media_url_prefix_tech_bench_proves_gain(self) -> None:
        res = run_media_url_prefix_tech_bench(num_images=6)
        self.assertTrue(res["passed"])
        self.assertLess(res["raw_byte_match_ratio"], 0.30)
        self.assertGreaterEqual(res["weighted_media_match_ratio"], 0.90)
        self.assertGreaterEqual(res["affinity_gain_pp"], 60.0)

    def test_cli_bench_catalog_audit_and_media_bench(self) -> None:
        buf = io.StringIO()
        with patch("sys.stdout", buf):
            rc = cli_main(["bench", "catalog", "--audit", "--run-media-url-bench", "--json"])
        self.assertEqual(rc, 0)
        data = json.loads(buf.getvalue())
        self.assertTrue(data["audit"]["ok"])
        self.assertTrue(data["media_url_tech_bench"]["passed"])


if __name__ == "__main__":
    unittest.main()
