# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unit tests for intel-source lifecycle protection (zero-network, zero-NPU).

Guards the invariant that a source still referenced by a knowledge base, a skill, or a
workspace redline must never be auto-retired on empty polls alone.
"""
from __future__ import annotations

import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
_SYNC_PATH = REPO_ROOT / "knowledge" / "sync_intel.py"


def _load_sync_module():
    spec = importlib.util.spec_from_file_location("sync_intel_under_test", _SYNC_PATH)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _registry(protected: dict[str, str], sources: list[dict]) -> dict:
    return {
        "schema_version": "1.0",
        "policy": {
            "probation_empty_polls": 6,
            "retire_empty_polls": 12,
            "protected_sources": protected,
        },
        "sources": sources,
    }


def _src(sid: str, status: str, empty: int) -> dict:
    return {
        "id": sid,
        "name": f"source-{sid}",
        "status": status,
        "consecutive_empty_polls": empty,
        "poll_count": 20,
        "hit_count": 8,
        "useful_hit_count": 0,
        "ttl_days": 30,
        "last_useful_hit_utc": "2026-12-01T00:00:00Z",
        "superseded_by": None,
    }


class TestIntelSourceProtection(unittest.TestCase):
    def setUp(self) -> None:
        self.mod = _load_sync_module()

    def _run_prune(self, reg: dict) -> dict:
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "reg.json"
            p.write_text(json.dumps(reg, indent=2, ensure_ascii=False), encoding="utf-8")
            self.mod.REG_PATH = p
            self.mod.RETIRE_LOG = Path(td) / "log.md"
            self.mod.cmd_prune()
            return json.loads(p.read_text(encoding="utf-8"))

    def test_protected_source_never_auto_retires(self) -> None:
        reg = _registry({"S07": "backs K04"}, [_src("S07", "probation", 99)])
        out = self._run_prune(reg)
        s07 = next(s for s in out["sources"] if s["id"] == "S07")
        self.assertEqual(s07["status"], "probation")

    def test_unprotected_source_still_retires(self) -> None:
        reg = _registry({"S07": "backs K04"}, [_src("S99", "probation", 99)])
        out = self._run_prune(reg)
        s99 = next(s for s in out["sources"] if s["id"] == "S99")
        self.assertEqual(s99["status"], "retired")

    def test_protected_source_may_still_enter_probation(self) -> None:
        reg = _registry({"S07": "backs K04"}, [_src("S07", "active", 9)])
        out = self._run_prune(reg)
        s07 = next(s for s in out["sources"] if s["id"] == "S07")
        self.assertEqual(s07["status"], "probation")

    def test_live_registry_protects_every_referenced_source(self) -> None:
        reg = json.loads((REPO_ROOT / "knowledge" / "intel_sources.json").read_text(encoding="utf-8"))
        protected = set(reg["policy"].get("protected_sources", {}))
        self.assertTrue(protected, "policy.protected_sources must not be empty")
        for sid in ("S07", "S04", "S14", "S15", "S16"):
            self.assertIn(sid, protected, f"{sid} is referenced and must be protected")
        retired = {s["id"] for s in reg["sources"] if s.get("status") == "retired"}
        self.assertFalse(retired & protected, f"protected sources must not be retired: {retired & protected}")

    def test_pr_watch_filters_ignored_repos_and_prunes_cache(self) -> None:
        from unittest.mock import patch

        reg = {"policy": {"pr_watch_ignore_repos": ["Acme/Retired-Repo"]}}
        ignored = self.mod._resolve_pr_watch_ignore_repos(reg)
        self.assertEqual(ignored, {"acme/retired-repo"})
        state = {
            "my_prs": {
                "acme/retired-repo#12": {"html_url": "https://example.com/12", "updated_at": "2026-12-01T00:00:00Z"},
                "acme/active-repo#9": {
                    "html_url": "https://example.com/9",
                    "updated_at": "2026-12-28T00:00:00Z",
                    "draft": False,
                    "mergeable_state": "clean",
                },
            }
        }
        user_resp = json.dumps({"login": "tester"})
        search_resp = json.dumps({
            "items": [
                {"number": 12, "repository_url": "https://api.github.com/repos/acme/retired-repo", "updated_at": "2026-12-01T00:00:00Z"},
                {"number": 9, "repository_url": "https://api.github.com/repos/acme/active-repo", "updated_at": "2026-12-28T00:00:00Z"},
            ]
        })
        with patch.object(self.mod, "_http_get", side_effect=[user_resp, search_resp]):
            lines, n_prs, n_new = self.mod._sync_my_prs(state, None, "dummy-tok", ignore_repos=ignored)
        self.assertEqual(n_prs, 1)
        self.assertEqual(n_new, 0)
        self.assertNotIn("acme/retired-repo#12", state["my_prs"])
        self.assertIn("acme/active-repo#9", state["my_prs"])
        self.assertTrue(all("retired-repo" not in ln for ln in lines))
        self.assertTrue(any("acme/active-repo#9" in ln for ln in lines))

    def test_pr_watch_paginates_all_open_prs_with_per_page_100(self) -> None:
        from unittest.mock import patch

        urls_called: list[str] = []
        state = {"my_prs": {}}
        for i in range(1, 126):
            state["my_prs"][f"org/repo#{i}"] = {
                "html_url": f"https://example.com/{i}",
                "updated_at": "2026-12-28T00:00:00Z",
                "draft": False,
                "mergeable_state": "clean",
            }
        page1_items = [
            {"number": i, "repository_url": "https://api.github.com/repos/org/repo", "updated_at": "2026-12-28T00:00:00Z"}
            for i in range(1, 101)
        ]
        # Include 1 overlapping item (#100) to verify deduplication across pages
        page2_items = [
            {"number": i, "repository_url": "https://api.github.com/repos/org/repo", "updated_at": "2026-12-28T00:00:00Z"}
            for i in range(100, 126)
        ]

        def _fake_get(url: str, proxy, tok=None) -> str:
            urls_called.append(url)
            if url.endswith("/user"):
                return json.dumps({"login": "tester"})
            if "&page=1" in url:
                return json.dumps({"total_count": 125, "items": page1_items})
            if "&page=2" in url:
                return json.dumps({"total_count": 125, "items": page2_items})
            raise AssertionError(f"Unexpected URL: {url}")

        with patch.object(self.mod, "_http_get", side_effect=_fake_get):
            lines, n_prs, n_new = self.mod._sync_my_prs(state, None, "dummy-tok")
        self.assertEqual(n_prs, 125)
        self.assertEqual(n_new, 0)
        self.assertEqual(len(lines), 125)
        search_urls = [u for u in urls_called if "/search/issues" in u]
        self.assertEqual(len(search_urls), 2)
        self.assertTrue(all("per_page=100" in u for u in search_urls))
        self.assertIn("page=1", search_urls[0])
        self.assertIn("page=2", search_urls[1])
        self.assertTrue(any("org/repo#125" in ln for ln in lines))

    def test_pr_watch_exact_100_stops_on_first_page(self) -> None:
        from unittest.mock import patch

        urls_called: list[str] = []
        state = {
            "my_prs": {
                f"org/repo#{i}": {
                    "html_url": f"https://example.com/{i}",
                    "updated_at": "2026-12-28T00:00:00Z",
                    "draft": False,
                    "mergeable_state": "clean",
                }
                for i in range(1, 101)
            }
        }
        items = [
            {"number": i, "repository_url": "https://api.github.com/repos/org/repo", "updated_at": "2026-12-28T00:00:00Z"}
            for i in range(1, 101)
        ]

        def _fake_get(url: str, proxy, tok=None) -> str:
            urls_called.append(url)
            if url.endswith("/user"):
                return json.dumps({"login": "tester"})
            return json.dumps({"total_count": 100, "items": items})

        with patch.object(self.mod, "_http_get", side_effect=_fake_get):
            _, n_prs, _ = self.mod._sync_my_prs(state, None, "dummy-tok")
        self.assertEqual(n_prs, 100)
        self.assertEqual(len([u for u in urls_called if "/search/issues" in u]), 1)


if __name__ == "__main__":
    unittest.main()
