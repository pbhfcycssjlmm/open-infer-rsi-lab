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

    def __init__(self):
        self.content = _Content([
            b'data: {"choices":[{"delta":{"content":"hello"}}]}\n',
            b'data: {"choices":[{"delta":{"content":" world"}}]}\n',
            b"data: [DONE]\n",
        ])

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


if __name__ == "__main__":
    unittest.main()
