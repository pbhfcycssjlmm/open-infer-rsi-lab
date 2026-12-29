# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Regression tests for GPU sweep request execution and fault settlement."""
from __future__ import annotations

import asyncio
import json
import unittest

import infer_rsi.bench.gpu_fair_sweep as gfs

if gfs.aiohttp is None:  # local CPU test image has no HTTP client dependency
    class _Timeout:
        def __init__(self, total):
            self.total = total

    class _AiohttpStub:
        ClientTimeout = _Timeout

    gfs.aiohttp = _AiohttpStub()


class _Content:
    def __init__(self, lines):
        self._lines = list(lines)

    def __aiter__(self):
        self._it = iter(self._lines)
        return self

    async def __anext__(self):
        try:
            return next(self._it)
        except StopIteration as exc:
            raise StopAsyncIteration from exc


class _Response:
    status = 200

    def __init__(self, on_read=None):
        self._on_read = on_read
        self.content = _Content([
            b'data: {"choices":[{"delta":{"content":"hello"}}]}\n',
            b'data: {"choices":[{"delta":{"content":" world"}}]}\n',
            b"data: [DONE]\n",
        ])

    async def read(self):
        if self._on_read is not None:
            self._on_read()
        return b'{"choices":[{"message":{"content":"OK"}}]}'

    async def __aenter__(self):
        return self

    async def __aexit__(self, *args):
        return False


class _Session:
    def post(self, *args, **kwargs):
        # Reaching this assertion proves the module-level aiohttp name is available.
        assert gfs.aiohttp.ClientTimeout(total=180).total == 180
        return _Response()


class TestGpuSweepExecution(unittest.TestCase):
    def test_one_req_reaches_session_and_parses_stream(self) -> None:
        result = asyncio.run(gfs.one_req(_Session(), "http://unit", "sys", "user", 16))
        self.assertTrue(result["ok"], result)
        self.assertEqual(result["chunks"], 2)
        self.assertGreaterEqual(result["ttft_ms"], 0.0)

    def test_fault_callback_is_awaited_before_phase_returns(self) -> None:
        settled = []

        async def fault():
            await asyncio.sleep(0.02)
            settled.append(True)

        async def no_power(*args, **kwargs):
            return None

        original = gfs.PowerSampler.stop_summary
        gfs.PowerSampler.stop_summary = lambda self: {"samples": 1, "avg_w": 100.0, "peak_w": 100.0}
        try:
            result = asyncio.run(gfs.run_phase(
                _Session(), "http://unit", "P3", [("s", "u", 4)] * 3, 2, fault_cb=fault
            ))
        finally:
            gfs.PowerSampler.stop_summary = original
        self.assertEqual(settled, [True])
        self.assertEqual(result["errs"], 0)

    def test_run_mm_warmup_covers_all_gpu_prefillers_with_unique_png_frames(self) -> None:
        seen_payloads: list[dict] = []
        drained_bodies: list[int] = []

        class _CaptureSession:
            def post(self, _url, **kwargs):
                seen_payloads.append(kwargs["json"])
                return _Response(on_read=lambda: drained_bodies.append(1))

        info = asyncio.run(
            gfs.run_mm_warmup(_CaptureSession(), "http://unit", mm_warmup_per_prefill=2, num_prefillers=4)
        )
        self.assertEqual(info["mm_warmup_mode"], "post_readiness_router_fanout")
        self.assertEqual(info["mm_warmup_frames"], 8)
        self.assertEqual(info["mm_warmup_errors"], 0)
        self.assertEqual(len(seen_payloads), 8)
        self.assertEqual(len(drained_bodies), 8)
        leads = {p["messages"][0]["content"][0]["text"] for p in seen_payloads}
        self.assertEqual(len(leads), 8)
        for p in seen_payloads:
            self.assertTrue(p["messages"][0]["content"][1]["image_url"]["url"].startswith("data:image/png;base64,"))

        off = asyncio.run(
            gfs.run_mm_warmup(_CaptureSession(), "http://unit", mm_warmup_per_prefill=0, num_prefillers=4)
        )
        self.assertEqual(off["mm_warmup_mode"], "disabled")
        self.assertEqual(off["mm_warmup_frames"], 0)


if __name__ == "__main__":
    unittest.main()
