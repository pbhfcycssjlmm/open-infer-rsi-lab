# SPDX-License-Identifier: Apache-2.0
"""Unit tests for the 4-tier upstream PR lifecycle state model (including Official-Tracked)."""

from __future__ import annotations

import unittest

from devtools.upstream_pr_registry import (
    FLAGSHIP_UPSTREAM_ENTRIES,
    UpstreamPREntry,
    UpstreamPRState,
    summarize_upstream_portfolio,
)


class TestUpstreamPRRegistry(unittest.TestCase):
    def test_official_tracked_requires_external_evidence(self) -> None:
        with self.assertRaises(ValueError):
            UpstreamPREntry(
                repo="vllm-project/vllm-ascend",
                number=99999,
                layer="L3",
                title="Self-claimed tracked PR without tracker URL",
                state=UpstreamPRState.OFFICIAL_TRACKED,
                url="https://github.com/vllm-project/vllm-ascend/pull/99999",
            )
        with self.assertRaises(ValueError):
            UpstreamPREntry(
                repo="vllm-project/vllm-ascend",
                number=99999,
                layer="L3",
                title="Missing maintainer evidence",
                state=UpstreamPRState.OFFICIAL_TRACKED,
                url="https://github.com/vllm-project/vllm-ascend/pull/99999",
                tracker_url="https://github.com/vllm-project/vllm-ascend/issues/27219",
                maintainer_evidence="   ",
            )

    def test_flagship_portfolio_separates_four_states(self) -> None:
        summary = summarize_upstream_portfolio(FLAGSHIP_UPSTREAM_ENTRIES)
        counts = summary["counts"]
        self.assertEqual(counts["merged"], 4)
        self.assertEqual(counts["official_tracked"], 2)
        self.assertGreaterEqual(counts["open_ci_green"], 15)
        self.assertGreaterEqual(counts["rfc_proposal"], 5)
        self.assertIn("vllm-project/vllm-ascend#26978", summary["merged"])
        tracked_refs = {item["ref"] for item in summary["official_tracked"]}
        self.assertEqual(
            tracked_refs,
            {
                "vllm-project/vllm-ascend#26964",
                "vllm-project/vllm-ascend#27244",
            },
        )
        self.assertIn("Official-Tracked", summary["badge"])
        all_refs = {f"{e.repo}#{e.number}" for e in FLAGSHIP_UPSTREAM_ENTRIES}
        for active_ref in (
            "vllm-project/vllm#77194",
            "vllm-project/vllm-ascend#25863",
            "vllm-project/vllm-ascend#26755",
            "vllm-project/vllm-ascend#27719",
            "vllm-project/vllm-ascend#29137",
            "lightnateriver/open-op-wiki#7",
        ):
            self.assertIn(active_ref, all_refs)
        for closed_ref in (
            "vllm-project/vllm-ascend#27324",
            "vllm-project/vllm-ascend#27287",
            "vllm-project/vllm-ascend#27199",
            "vllm-project/vllm-ascend#27261",
            "vllm-project/vllm-ascend#27248",
            "vllm-project/vllm-ascend#27423",
            "vllm-project/vllm#75955",
        ):
            self.assertNotIn(closed_ref, all_refs)
        rs_states = {e.state for e in FLAGSHIP_UPSTREAM_ENTRIES if e.repo == "InferTurbo/RouteServer"}
        self.assertNotIn(UpstreamPRState.OPEN_CI_GREEN, rs_states)


if __name__ == "__main__":
    unittest.main()
