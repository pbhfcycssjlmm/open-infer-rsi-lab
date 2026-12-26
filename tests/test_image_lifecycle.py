# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Zero-GPU unit tests for daily image discovery & 4-guardrail stale-image pruning."""

from __future__ import annotations

import datetime as dt
import tempfile
import unittest
from pathlib import Path

from infer_rsi.ops.image_lifecycle import (
    ImageRecord,
    build_prune_commands,
    diff_new_images,
    load_catalog,
    plan_pruning,
    save_catalog,
    upsert_image_record,
)


class TestImageLifecycle(unittest.TestCase):
    def test_diff_new_images_skips_known_digests(self) -> None:
        cat = {
            "images": [
                {"series_key": "a5-v0.35rc", "digest": "sha256:aaa111"},
                {"series_key": "a5-main", "digest": "sha256:bbb222"},
            ]
        }
        discovered = [
            {"tag": "nightly-releases-v0.35.0rc-a5", "digest": "sha256:aaa111", "source_ref": "quay.io/x:1"},
            {"tag": "nightly-releases-v0.35.0rc-a5", "digest": "sha256:ccc333", "source_ref": "quay.io/x:2"},
        ]
        pending = diff_new_images(discovered, cat, {"nightly-releases-v0.35.0rc-a5": "a5-v0.35rc"})
        self.assertEqual(len(pending), 1)
        self.assertEqual(pending[0]["digest"], "sha256:ccc333")
        self.assertEqual(pending[0]["series_key"], "a5-v0.35rc")

    def test_plan_pruning_enforces_all_four_guardrails(self) -> None:
        now = dt.datetime(2026, 12, 26, 8, 0, tzinfo=dt.timezone.utc)
        cat = {"images": []}
        # 1. Pinned stable (ancient, must NEVER be pruned)
        upsert_image_record(cat, ImageRecord("a5-v0.35rc", "reg/img:pinned", "sha256:pin", "pinned_stable", pulled_at="2026-10-01T00:00:00Z", size_gib=12.8))
        # 2. Three verified baselines -> keep newest 2, prune oldest 1 (unless in-use!)
        upsert_image_record(cat, ImageRecord("a5-v0.35rc", "reg/img:v3", "sha256:v3", "verified_baseline", pulled_at="2026-12-26T06:00:00Z", size_gib=12.5))
        upsert_image_record(cat, ImageRecord("a5-v0.35rc", "reg/img:v2", "sha256:v2", "verified_baseline", pulled_at="2026-12-25T06:00:00Z", size_gib=12.5))
        upsert_image_record(cat, ImageRecord("a5-v0.35rc", "reg/img:v1", "sha256:v1", "verified_baseline", pulled_at="2026-12-24T06:00:00Z", size_gib=12.5))
        # 3. Fourth old verified baseline currently mounted by a running container -> MUST KEEP!
        upsert_image_record(cat, ImageRecord("a5-v0.35rc", "reg/img:v0-active", "sha256:v0", "verified_baseline", pulled_at="2026-12-20T06:00:00Z", size_gib=12.5))
        # 4. Two smoke-failed images -> keep latest 1 for triage, prune older 1
        upsert_image_record(cat, ImageRecord("a5-main", "reg/img:fail-new", "sha256:f2", "smoke_failed", pulled_at="2026-12-25T23:30:00Z", size_gib=12.0))
        upsert_image_record(cat, ImageRecord("a5-main", "reg/img:fail-old", "sha256:f1", "smoke_failed", pulled_at="2026-12-24T23:30:00Z", size_gib=12.0))
        # 5. Stale unverified candidate older than 7 days -> prune
        upsert_image_record(cat, ImageRecord("a5-main", "reg/img:cand-stale", "sha256:c1", "candidate_pulled", pulled_at="2026-12-10T00:00:00Z", size_gib=11.0))

        plan = plan_pruning(
            cat,
            keep_verified=2,
            keep_failed=1,
            max_age_days=7,
            active_container_images={"reg/img:v0-active"},
            now_utc=now,
        )
        kept = {x["digest"] for x in plan["keep"]}
        pruned = {x["digest"] for x in plan["prune"]}
        self.assertEqual(kept, {"sha256:pin", "sha256:v3", "sha256:v2", "sha256:v0", "sha256:f2"})
        self.assertEqual(pruned, {"sha256:v1", "sha256:f1", "sha256:c1"})
        self.assertAlmostEqual(plan["estimated_reclaim_gib"], 35.5, places=1)
        cmds = build_prune_commands(plan, runtime="nerdctl")
        self.assertEqual(len(cmds), 3)
        self.assertTrue(all(c.startswith("nerdctl rmi ") for c in cmds))

    def test_catalog_roundtrip(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "catalog.json"
            cat = load_catalog(p)
            upsert_image_record(cat, ImageRecord("a5-v0.35rc", "quay.io/a:b", "sha256:123", "verified_baseline"))
            save_catalog(p, cat)
            reloaded = load_catalog(p)
            self.assertEqual(len(reloaded["images"]), 1)
            self.assertEqual(reloaded["images"][0]["status"], "verified_baseline")


if __name__ == "__main__":
    unittest.main()
