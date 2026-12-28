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
        self.assertEqual(counts["merged"], 3)
        self.assertEqual(counts["official_tracked"], 5)
        self.assertGreaterEqual(counts["open_ci_green"], 7)
        self.assertGreaterEqual(counts["rfc_proposal"], 2)
        tracked_refs = {item["ref"] for item in summary["official_tracked"]}
        self.assertEqual(
            tracked_refs,
            {
                "vllm-project/vllm-ascend#26978",
                "vllm-project/vllm-ascend#26964",
                "vllm-project/vllm-ascend#27199",
                "vllm-project/vllm-ascend#27244",
                "vllm-project/vllm-ascend#27324",
            },
        )
        self.assertIn("Official-Tracked", summary["badge"])
        all_refs = {f"{e.repo}#{e.number}" for e in FLAGSHIP_UPSTREAM_ENTRIES}
        self.assertIn("vllm-project/vllm-ascend#29137", all_refs)
        rs_states = {e.state for e in FLAGSHIP_UPSTREAM_ENTRIES if e.repo == "InferTurbo/RouteServer"}
        self.assertNotIn(UpstreamPRState.OPEN_CI_GREEN, rs_states)


if __name__ == "__main__":
    unittest.main()
