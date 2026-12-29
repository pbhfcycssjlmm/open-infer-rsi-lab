# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""Regression tests for InferSoak-Guard APC baseline and warmup-trimmed HBM TTE."""

from __future__ import annotations

import unittest

from infer_rsi.verify._soak_stats import (
    DEFAULT_LIMITS,
    IdleSnapshot,
    MetricLimit,
    evaluate_stopping_rule,
)


def _snap(
    idx: int,
    t_s: float,
    *,
    hbm: float = 90755.0,
    kv_pct: float = 2.517,
    rss: float = 52000.0,
    fds: int = 3140,
    free_blk: float | None = None,
) -> IdleSnapshot:
    return IdleSnapshot(
        timestamp_s=t_s,
        pulse_idx=idx,
        npu_hbm_max_mb=hbm,
        npu_temp_max_c=55.0,
        host_rss_mb=rss,
        open_fds=fds,
        kv_cache_usage_pct=kv_pct,
        free_kv_blocks=free_blk,
        recompute_events=0.0,
        tmp_shm_files=0,
        golden_text="391",
        golden_ok=True,
    )


def _a5_limits() -> dict[str, MetricLimit]:
    lim = dict(DEFAULT_LIMITS)
    lim["npu_hbm_max_mb"] = MetricLimit("npu_hbm_max_mb", 91750.0, "MB", 256.0)
    lim["host_rss_mb"] = MetricLimit("host_rss_mb", 524288.0, "MB", 2048.0)
    lim["open_fds"] = MetricLimit("open_fds", 65536.0, "fds", 128.0)
    return lim


class TestSoakEngineApcAndWarmup(unittest.TestCase):
    def _build_s54_like_snaps(self) -> list[IdleSnapshot]:
        """Reproduce A5 S54: early +268 MB allocator fill + 2.5% APC floor, then flat."""
        hbm_seq = [90486.0, 90679.0, 90749.0, 90753.0, 90753.0] + [90755.0] * 12 + [90760.0] * 24 + [90762.0] * 14
        kv_seq = [0.825] + [2.517 if i % 3 else 4.0 for i in range(1, len(hbm_seq) - 1)] + [2.517]
        return [
            _snap(i, 6.0 + i * 33.5, hbm=hbm_seq[i], kv_pct=kv_seq[i], rss=51800.0 + i * 5.0)
            for i in range(len(hbm_seq))
        ]

    def test_apc_steady_and_allocator_warmup_passes(self) -> None:
        snaps = self._build_s54_like_snaps()
        verdict = evaluate_stopping_rule(
            snaps, 28512, 0, snaps[-1].timestamp_s,
            target_err_rate=1e-3, limits=_a5_limits(), apc_enabled=True,
        )
        self.assertEqual(verdict.status, "EARLY_STOP_PASS", msg=verdict.reasons)
        self.assertTrue(verdict.zero_return_pass)
        hbm_fc = next(f for f in verdict.forecasts if f.metric == "npu_hbm_max_mb")
        self.assertFalse(hbm_fc.leak_detected)
        self.assertGreater(hbm_fc.warmup_trim_samples, 0)
        self.assertIsNotNone(hbm_fc.raw_slope_per_hour)
        self.assertGreater(hbm_fc.raw_slope_per_hour or 0.0, 10.0)
        self.assertLessEqual(hbm_fc.steady_net_rise or 999.0, 8.0)

    def test_apc_disabled_keeps_strict_kv_zero_return(self) -> None:
        snaps = self._build_s54_like_snaps()
        verdict = evaluate_stopping_rule(
            snaps, 28512, 0, snaps[-1].timestamp_s,
            target_err_rate=1e-3, limits=_a5_limits(), apc_enabled=False,
        )
        self.assertEqual(verdict.status, "FAIL_FAST")
        self.assertTrue(any("ZERO_RETURN_FAIL(kv_cache_usage_pct)" in r for r in verdict.reasons))

    def test_true_monotonic_hbm_leak_after_warmup_fails_fast(self) -> None:
        snaps = [
            _snap(i, 6.0 + i * 33.5, hbm=(90486.0 if i == 0 else 90700.0 + i * 8.0), kv_pct=2.5)
            for i in range(30)
        ]
        verdict = evaluate_stopping_rule(
            snaps, 15000, 0, snaps[-1].timestamp_s,
            target_err_rate=1e-3, limits=_a5_limits(), apc_enabled=True,
        )
        self.assertEqual(verdict.status, "FAIL_FAST")
        self.assertTrue(any("TTE_BREACH(npu_hbm_max_mb)" in r for r in verdict.reasons))
        hbm_fc = next(f for f in verdict.forecasts if f.metric == "npu_hbm_max_mb")
        self.assertTrue(hbm_fc.leak_detected)

    def test_true_kv_leak_under_apc_fails_fast(self) -> None:
        snaps = [
            _snap(i, 6.0 + i * 33.5, hbm=90755.0, kv_pct=(0.8 if i == 0 else 2.5 + i * 0.8))
            for i in range(20)
        ]
        verdict = evaluate_stopping_rule(
            snaps, 10000, 0, snaps[-1].timestamp_s,
            target_err_rate=1e-3, limits=_a5_limits(), apc_enabled=True,
        )
        self.assertEqual(verdict.status, "FAIL_FAST")
        self.assertTrue(any("ZERO_RETURN_FAIL(kv_cache_usage_pct)" in r for r in verdict.reasons))
        self.assertTrue(any("TTE_BREACH(kv_cache_usage_pct)" in r for r in verdict.reasons))

    def test_short_soak_hbm_jump_not_masked(self) -> None:
        snaps = [
            _snap(i, 6.0 + i * 33.5, hbm=(90486.0 if i == 0 else 90900.0), kv_pct=0.8)
            for i in range(5)
        ]
        verdict = evaluate_stopping_rule(
            snaps, 4000, 0, snaps[-1].timestamp_s,
            target_err_rate=1e-3, limits=_a5_limits(), apc_enabled=False,
        )
        self.assertEqual(verdict.status, "FAIL_FAST")
        self.assertTrue(any("ZERO_RETURN_FAIL(npu_hbm_max_mb)" in r for r in verdict.reasons))


if __name__ == "__main__":
    unittest.main()
