# SPDX-License-Identifier: Apache-2.0
"""Unit tests for 4-Regime Re-Profile profiler & full-length warmup guarantee."""
from __future__ import annotations

import json
from pathlib import Path
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from infer_rsi.bench.reprofile_4regime import (
    ReprofileRegime,
    analyze_prof_dir,
    compute_reprofile_deltas,
    run_reprofile_4regime,
)

_SAMPLE_CSV = """Type,Name,Accelerator Core,Duration(us),Wait Time(us),aicore_time(us),aic_mac_time(us),aiv_time(us),aiv_vec_time(us),aiv_mte2_time(us),aic_mte2_time(us)
MatMulV3,aclnnMatmulWeightNz,AI_CORE,100.0,1.0,100.0,85.0,0.0,0.0,0.0,70.0
TextGatedResidual,hc_combine_final_norm,AI_VECTOR_CORE,50.0,0.5,0.0,0.0,50.0,40.0,42.0,0.0
EVENT_WAIT,skip_me,AI_CORE,999.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0
"""


class _MockProfileServer(BaseHTTPRequestHandler):
    events: list[tuple[str, int]] = []
    prof_root: Path | None = None
    prof_idx: int = 0

    def log_message(self, format: str, *args) -> None:  # noqa: A002
        return

    def do_POST(self) -> None:  # noqa: N802
        length = int(self.headers.get("Content-Length", "0"))
        body = self.rfile.read(length) if length > 0 else b"{}"
        if self.path == "/start_profile":
            type(self).events.append(("start_profile", 0))
            self.send_response(200)
            self.end_headers()
            self.wfile.write(b"{}")
            return
        if self.path == "/stop_profile":
            type(self).events.append(("stop_profile", 0))
            if type(self).prof_root is not None:
                type(self).prof_idx += 1
                out_dir = type(self).prof_root / f"run_{type(self).prof_idx}" / "ASCEND_PROFILER_OUTPUT"
                out_dir.mkdir(parents=True, exist_ok=True)
                (out_dir / "kernel_details.csv").write_text(_SAMPLE_CSV, encoding="utf-8")
            self.send_response(200)
            self.end_headers()
            self.wfile.write(b"{}")
            return
        if self.path == "/v1/chat/completions":
            payload = json.loads(body.decode("utf-8"))
            prompt = payload["messages"][0]["content"]
            tag = "warm" if "[SESSION:warm_" in prompt else ("prof" if "[SESSION:prof_" in prompt else "timed")
            type(self).events.append((tag, len(prompt.split())))
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            for tok in ("ok", " steady"):
                self.wfile.write(f"data: {json.dumps({'choices': [{'delta': {'content': tok}}]})}\n\n".encode("utf-8"))
            self.wfile.write(b"data: [DONE]\n\n")
            return
        self.send_response(404)
        self.end_headers()


class TestReprofile4Regime(unittest.TestCase):
    def test_full_length_warmup_precedes_timed_and_profile(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            prof_dir = Path(td)
            _MockProfileServer.events = []
            _MockProfileServer.prof_root = prof_dir
            _MockProfileServer.prof_idx = 0
            srv = ThreadingHTTPServer(("127.0.0.1", 0), _MockProfileServer)
            port = srv.server_address[1]
            th = threading.Thread(target=srv.serve_forever, daemon=True)
            th.start()
            try:
                url = f"http://127.0.0.1:{port}"
                reg = (ReprofileRegime("r4_c4_prefill_16k", 2000, 8, 2, 4),)
                res = run_reprofile_4regime(
                    url,
                    cand_url=url,
                    ctrl_prof_dir=prof_dir,
                    cand_prof_dir=prof_dir,
                    regimes=reg,
                    warmup_max_reqs=2,
                    prof_settle_s=0.0,
                )
            finally:
                srv.shutdown()
                srv.server_close()

            self.assertEqual(res["parity"]["exact_matches"], 4)
            ctrl = res["control"][0]
            self.assertEqual(ctrl["warmup_prompt_toks"], 2000)
            self.assertEqual(ctrl["warmup_reqs"], 2)
            self.assertEqual(ctrl["errs"], 0)
            self.assertEqual(ctrl["profile"]["total_kernels"], 2)
            self.assertAlmostEqual(ctrl["profile"]["total_compute_ms"], 0.15, places=3)
            self.assertEqual(len(res["deltas"]), 1)
            self.assertAlmostEqual(res["deltas"][0]["npu_compute_delta_pct"], 0.0)

            # Verify warmup used full target prompt length (~1440 words for 2000 tok, NOT 512-clamped ~368 words)
            warm_events = [w for tag, w in _MockProfileServer.events if tag == "warm"]
            self.assertGreaterEqual(len(warm_events), 2)
            self.assertTrue(all(w > 1200 for w in warm_events), f"warmup truncated: {warm_events}")

            # Verify strict phase order for control regime: warm -> timed -> start_profile -> prof -> stop_profile
            tags = [t for t, _ in _MockProfileServer.events]
            first_warm = tags.index("warm")
            first_start = tags.index("start_profile")
            first_stop = tags.index("stop_profile")
            self.assertLess(first_warm, first_start)
            self.assertLess(first_start, first_stop)
            self.assertIn("prof", tags[first_start:first_stop])

    def test_analyze_prof_dir_and_deltas(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "ASCEND_PROFILER_OUTPUT"
            p.mkdir(parents=True)
            (p / "kernel_details.csv").write_text(_SAMPLE_CSV, encoding="utf-8")
            rep = analyze_prof_dir(Path(td))
            self.assertEqual(rep["total_kernels"], 2)
            self.assertEqual(rep["top20"][0]["op_type"], "MatMulV3")
            self.assertEqual(rep["top20"][0]["mac_pct"], 85.0)
            c = [{"regime": "r1", "qps": 10.0, "ttft_p50_ms": 100.0, "tpot_p50_ms": 10.0, "itl_p50_ms": 10.0, "profile": {"total_compute_ms": 100.0, "total_kernels": 100}}]
            n = [{"regime": "r1", "qps": 11.0, "ttft_p50_ms": 90.0, "tpot_p50_ms": 9.0, "itl_p50_ms": 9.0, "profile": {"total_compute_ms": 85.0, "total_kernels": 90}}]
            d = compute_reprofile_deltas(c, n)[0]
            self.assertEqual(d["npu_compute_delta_pct"], -15.0)
            self.assertEqual(d["kernel_count_delta"], -10)


if __name__ == "__main__":
    unittest.main()
