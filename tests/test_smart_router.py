# SPDX-License-Identifier: Apache-2.0
"""Unit tests for isolated T-106 SmartRouter v7g policy."""
from __future__ import annotations

import asyncio
import json
import unittest

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "router" / "python_smart_router"))

from policy import (
    DEFAULT_16DIE_7P_27T_CAPS,
    SmartRouterConfig,
    SmartRouterPolicy,
    extract_request_features,
)


class TestSmartRouterPolicy(unittest.TestCase):
    def _make_policy(self, n: int = 16, **kwargs) -> SmartRouterPolicy:
        backends = [f"http://127.0.0.1:{18100 + i}" for i in range(n)]
        cfg = SmartRouterConfig(
            tidal_tier_caps=DEFAULT_16DIE_7P_27T_CAPS if n == 16 else None,
            **kwargs,
        )
        return SmartRouterPolicy(backends, cfg)

    def test_extract_features_text_and_multimodal(self) -> None:
        long_txt = "A" * 5000
        body = json.dumps({"stream": True, "messages": [{"role": "user", "content": long_txt}]}).encode()
        pkey, toks, has_img, is_stream = extract_request_features(body)
        self.assertIsNotNone(pkey)
        self.assertEqual(toks, 1250)
        self.assertFalse(has_img)
        self.assertTrue(is_stream)

        mm_body = json.dumps({
            "stream": False,
            "messages": [{"role": "user", "content": [{"type": "text", "text": "B" * 2500}, {"type": "image_url", "image_url": {"url": "data:image/png;base64,xx"}}]}],
        }).encode()
        pkey2, toks2, has_img2, is_stream2 = extract_request_features(mm_body)
        self.assertIsNotNone(pkey2)
        self.assertTrue(has_img2)
        self.assertFalse(is_stream2)
        self.assertGreater(toks2, 700)

    def test_zipf_prefix_pinning_and_micro_stagger(self) -> None:
        pol = self._make_policy(16, mm_stagger_s=0.15, text_stagger_s=0.04)
        # Register 4 distinct prefixes so multi-tenant Zipf mode (k_prefixes > 2) activates.
        homes = []
        for i in range(4):
            b, hit, stagger = pol.select_backend(f"pref_{i}", 3000, False)
            self.assertIsNotNone(b)
            self.assertFalse(hit)
            self.assertEqual(stagger, 0.0)
            homes.append(b.idx)
        self.assertEqual(len(set(homes)), 4)

        # Immediate follower on pref_0 hits its pinned home with >0 text micro-stagger.
        b_hit, hit, stagger = pol.select_backend("pref_0", 3000, False)
        self.assertEqual(b_hit.idx, homes[0])
        self.assertTrue(hit)
        self.assertGreater(stagger, 0.0)
        self.assertLessEqual(stagger, 0.04)

        # Multimodal follower gets MM stagger up to 150ms.
        b_mm, hit_mm, stagger_mm = pol.select_backend("pref_mm", 3000, True)
        self.assertFalse(hit_mm)
        b_mm2, hit_mm2, stagger_mm2 = pol.select_backend("pref_mm", 3000, True)
        self.assertEqual(b_mm2.idx, b_mm.idx)
        self.assertTrue(hit_mm2)
        self.assertGreater(stagger_mm2, 0.0)
        self.assertLessEqual(stagger_mm2, 0.15)

    def test_short_long_hol_isolation_and_tidal_7p27t_packing(self) -> None:
        pol = self._make_policy(16)
        # Mark die 0..14 busy with heavy prefill; short request must pick clean die 15.
        for i in range(15):
            pol.backends[i].prefill_tokens = 12000
            pol.backends[i].long_active = 2
        b_short, _, _ = pol.select_backend(None, 256, False)
        self.assertEqual(b_short.idx, 15)

        # Engage tidal storm and verify 7P-27T packs all 96 short requests strictly onto dies 7..15.
        pol._in_tidal_storm = True
        counts = [0] * 16
        for _ in range(96):
            b, _, _ = pol.select_backend(None, 256, False)
            counts[b.idx] += 1
        self.assertEqual(tuple(counts), DEFAULT_16DIE_7P_27T_CAPS)
        self.assertEqual(sum(counts[:7]), 0)
        self.assertEqual(sum(counts[7:]), 96)

    def test_late_bound_heavy_cold_queue_and_storm_trigger(self) -> None:
        async def _run() -> None:
            pol = self._make_policy(2, cold_gate=1, storm_waiter_thresh=1)
            pol.bind_event_loop()
            b_opt, _, _ = pol.select_backend("cold_big", 14000, False)
            self.assertIsNone(b_opt)  # Deferred to late-bound queue

            b0, _ = await pol.acquire_heavy_slot(0, "c0", 14000)
            b1, _ = await pol.acquire_heavy_slot(1, "c1", 14000)
            self.assertNotEqual(b0.idx, b1.idx)

            # Third heavy request blocks until a slot releases, triggering tidal storm.
            waiter = asyncio.create_task(pol.acquire_heavy_slot(0, "c2", 14000))
            await asyncio.sleep(0.01)
            self.assertTrue(pol._in_tidal_storm)
            self.assertFalse(waiter.done())

            b0.heavy_prefill_active = 0
            b0.heavy_cold_active = 0
            pol.notify_heavy_slot()
            b2, wait_s = await waiter
            self.assertEqual(b2.idx, b0.idx)
            self.assertGreater(wait_s, 0.0)

            pol.clear_prefix_cache_state()
            self.assertFalse(pol._in_tidal_storm)
            self.assertEqual(pol.prefix_homes, {})

        asyncio.run(_run())


if __name__ == "__main__":
    unittest.main()
