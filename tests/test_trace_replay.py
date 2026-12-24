# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unit tests for the real-public-trace replay runner (zero-network, zero-NPU)."""
from __future__ import annotations

import json
import sys
import tempfile
import types
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

sys.modules.setdefault("aiohttp", types.ModuleType("aiohttp"))

import infer_rsi.bench.trace_replay as tr  # noqa: E402
from infer_rsi.ops.run_archive import verify_registered_script  # noqa: E402


def _prompts(n: int) -> list[dict]:
    return [
        {"req_idx": i, "timestamp_ms": 0, "target_input_tokens": 9000, "max_tokens": 100, "prompt": "x"}
        for i in range(n)
    ]


class TestTraceReplay(unittest.TestCase):
    def setUp(self) -> None:
        self._orig = tr._send

    def tearDown(self) -> None:
        tr._send = self._orig

    def _stub(self, **kw):
        base = {"ok": True, "ttft_ms": 500.0, "tpot_ms": 20.0, "out_tokens": 100, "error": ""}
        base.update(kw)
        tr._send = lambda *a, **k: dict(base)

    def test_registered_and_active(self) -> None:
        meta = verify_registered_script("trace_replay", repo_root=REPO_ROOT)
        self.assertEqual(meta["status"], "active")
        self.assertTrue(meta["script_sha256"])

    def test_all_within_sla_reports_full_goodput(self) -> None:
        self._stub()
        r = tr.run_replay("http://x", "m", _prompts(20), concurrency=4, ttft_sla_ms=3000.0, tpot_sla_ms=50.0)
        self.assertEqual(r["errors"], 0)
        self.assertEqual(r["sla_pass_rate"], 1.0)
        self.assertGreater(r["effective_goodput_qps"], 0.0)

    def test_ttft_breach_zeroes_goodput(self) -> None:
        self._stub(ttft_ms=9000.0)
        r = tr.run_replay("http://x", "m", _prompts(20), concurrency=4, ttft_sla_ms=3000.0, tpot_sla_ms=50.0)
        self.assertEqual(r["sla_pass_rate"], 0.0)
        self.assertEqual(r["effective_goodput_qps"], 0.0)

    def test_tpot_breach_zeroes_goodput(self) -> None:
        self._stub(tpot_ms=500.0)
        r = tr.run_replay("http://x", "m", _prompts(20), concurrency=4, ttft_sla_ms=3000.0, tpot_sla_ms=50.0)
        self.assertEqual(r["sla_pass_rate"], 0.0)

    def test_errors_are_counted_and_excluded(self) -> None:
        self._stub(ok=False, out_tokens=0, ttft_ms=0.0, tpot_ms=0.0, error="boom")
        r = tr.run_replay("http://x", "m", _prompts(10), concurrency=4, ttft_sla_ms=3000.0, tpot_sla_ms=50.0)
        self.assertEqual(r["errors"], 10)
        self.assertEqual(r["sla_pass_rate"], 0.0)

    def test_single_token_output_exempt_from_tpot(self) -> None:
        self._stub(out_tokens=1, tpot_ms=9999.0)
        r = tr.run_replay("http://x", "m", _prompts(5), concurrency=2, ttft_sla_ms=3000.0, tpot_sla_ms=50.0)
        self.assertEqual(r["sla_pass_rate"], 1.0)

    def test_reports_authentic_input_length(self) -> None:
        self._stub()
        r = tr.run_replay("http://x", "m", _prompts(8), concurrency=2, ttft_sla_ms=3000.0, tpot_sla_ms=50.0)
        self.assertEqual(r["avg_target_input_tokens"], 9000.0)

    def test_percentile_helper_handles_empty_and_single(self) -> None:
        self.assertEqual(tr._pctl([], 0.95), 0.0)
        self.assertEqual(tr._pctl([7.0], 0.95), 7.0)
        self.assertEqual(tr._pctl([1.0, 2.0, 3.0, 4.0], 0.5), 3.0)

    def test_cli_rejects_empty_trace(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "empty.jsonl"
            p.write_text("", encoding="utf-8")
            with self.assertRaises(SystemExit):
                tr.main(["--url", "http://x", "--trace", str(p), "--out", str(Path(td) / "o.json")])

    def test_cli_archives_run_manifest(self) -> None:
        self._stub()
        with tempfile.TemporaryDirectory() as td:
            trace = Path(td) / "t.jsonl"
            rec = {"timestamp": 0, "input_length": 4096, "output_length": 128, "hash_ids": [1, 2, 3]}
            trace.write_text(json.dumps(rec) + "\n", encoding="utf-8")
            out = Path(td) / "o.json"
            arch = Path(td) / "arch"
            rc = tr.main([
                "--url", "http://x", "--trace", str(trace), "--limit", "1",
                "--sweeps", "2:1", "--warmup-reqs", "0", "--power-source", "none",
                "--out", str(out), "--archive-dir", str(arch), "--run-id", "unit_trace_replay",
                "--hw-profile", "unit_test_profile",
            ])
            self.assertEqual(rc, 0)
            manifests = list(arch.rglob("unit_trace_replay.json"))
            self.assertEqual(len(manifests), 1)
            m = json.loads(manifests[0].read_text(encoding="utf-8"))
            self.assertEqual(m["script_id"], "trace_replay")
            self.assertIn("Mooncake", m["params_snapshot"]["dataset_provenance"])


if __name__ == "__main__":
    unittest.main()
