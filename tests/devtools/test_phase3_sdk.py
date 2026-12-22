# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Zero-NPU unit tests for Phase-3 devtools SDK domains (trace, ops, CLI)."""

from __future__ import annotations

import hashlib
import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

from ascend_vllm.devtools import (
    BenchArmMetrics,
    ExitCode,
    build_dashboard_summary,
    scan_sanitization,
    summarize_trace_events,
    verify_release_bundle,
)
from ascend_vllm.devtools.cli import main as cli_main


class TestDevtoolsPhase3SDK(unittest.TestCase):
    def test_trace_hotspot_and_sync_stall_detection(self) -> None:
        clean = summarize_trace_events(
            [
                {"ph": "X", "name": "MatMulV3", "dur": 8000},
                {"ph": "X", "name": "HcclAllReduce", "dur": 1800},
                {"ph": "X", "name": "aclrtSynchronizeStream", "dur": 200},
            ]
        )
        self.assertEqual(clean.exit_code, ExitCode.OK)
        self.assertEqual(clean.data["top_ops"][0]["name"], "MatMulV3")

        stalled = summarize_trace_events(
            [
                {"ph": "X", "name": "MatMulV3", "dur": 7000},
                {"ph": "X", "name": "aclrtSynchronizeStream", "dur": 3000},
            ],
            max_sync_pct=5.0,
        )
        self.assertEqual(stalled.exit_code, ExitCode.WARN)
        self.assertGreater(stalled.data["category_share_pct"]["host_sync"], 25.0)

    def test_dashboard_summary_keeps_hosts_isolated(self) -> None:
        arms = [
            BenchArmMetrics(arm="v1", host_profile="320vcpu_a3_910c", concurrency=8, tok_s=260.0),
            BenchArmMetrics(arm="v0", host_profile="320vcpu_a3_910c", concurrency=8, tok_s=220.0),
            BenchArmMetrics(arm="c1", host_profile="192vcpu_a3_910c", concurrency=8, tok_s=202.8),
        ]
        summary = build_dashboard_summary(arms)
        self.assertEqual(set(summary["hosts"]), {"320vcpu_a3_910c", "192vcpu_a3_910c"})
        self.assertEqual(summary["hosts"]["320vcpu_a3_910c"]["tiers"][0]["winner"]["arm"], "v1")

    def test_ops_sanitize_and_verify_bundle(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            ok_f = root / "clean.txt"
            ok_f.write_text("host_profile=320vcpu_a3_910c\n", encoding="utf-8")
            self.assertEqual(scan_sanitization([ok_f]).exit_code, ExitCode.OK)

            bad_f = root / "leak.txt"
            bad_f.write_text("endpoint=" + "10." + "20.30.40\n", encoding="utf-8")
            rep = scan_sanitization([bad_f])
            self.assertEqual(rep.exit_code, ExitCode.FAIL)
            self.assertEqual(rep.findings[0].code, "OPS_PRIVATE_IPV4")

            # Certified bundle checksum verification
            bdir = root / "bundle"
            bdir.mkdir()
            art = bdir / "README.md"
            art.write_text("certified\n", encoding="utf-8")
            digest = hashlib.sha256(art.read_bytes()).hexdigest()
            (bdir / "SHA256SUMS.txt").write_text(f"{digest}  README.md\n", encoding="utf-8")
            self.assertEqual(verify_release_bundle(bdir).exit_code, ExitCode.OK)

            art.write_text("tampered\n", encoding="utf-8")
            self.assertEqual(verify_release_bundle(bdir).exit_code, ExitCode.FAIL)

    def test_cli_phase3_end_to_end(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tr = Path(td) / "t.json"
            tr.write_text(json.dumps({"traceEvents": [{"ph": "X", "name": "FIA", "dur": 5000}]}), encoding="utf-8")
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = cli_main(["trace", "audit", "--trace", str(tr), "--json"])
            self.assertEqual(rc, 0)
            self.assertEqual(json.loads(buf.getvalue())["data"]["top_ops"][0]["name"], "FIA")

            buf2 = io.StringIO()
            with redirect_stdout(buf2):
                rc2 = cli_main(["ops", "sanitize", str(tr), "--json"])
            self.assertEqual(rc2, 0)
            self.assertEqual(json.loads(buf2.getvalue())["status"], "PASS")

            # Combat ergonomics & defensive CLI guards (from old 8-domain live-fire)
            buf3 = io.StringIO()
            with redirect_stdout(buf3):
                rc3 = cli_main(["profiles", "--json"])
            self.assertEqual(rc3, 0)
            self.assertGreaterEqual(len(json.loads(buf3.getvalue())), 1)

            buf4 = io.StringIO()
            with redirect_stdout(buf4):
                rc4 = cli_main(["spec", "doctor", "--backend", "c8", "--kv-dtype", "int8", "--real-page-kv", "--pd-mode", "--json"])
            self.assertEqual(rc4, 0)

            buf5 = io.StringIO()
            with redirect_stdout(buf5):
                rc5 = cli_main(["trace", "audit-dir", "--prof-dir", td, "--json"])
            self.assertEqual(rc5, 2)
            self.assertIn("remediation", json.loads(buf5.getvalue()))

            buf6 = io.StringIO()
            with redirect_stdout(buf6):
                rc6 = cli_main(["ops", "docs-sync", "--json"])
            self.assertEqual(rc6, 0)
            self.assertTrue(json.loads(buf6.getvalue())["ok"])


if __name__ == "__main__":
    unittest.main()
