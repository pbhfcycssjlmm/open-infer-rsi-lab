# SPDX-License-Identifier: Apache-2.0
"""Unit tests for infer_rsi.ops.self_audit and knowledge/sync_intel RFC comment deltas."""
from __future__ import annotations

import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import unittest
from unittest.mock import patch

from infer_rsi.ops.self_audit import (
    audit_intel_digest,
    audit_repo_hygiene,
    audit_scorecard_payload,
    audit_tasktree_health,
    audit_tasktree_repo_hygiene,
    evaluate_auto_trigger,
    run_mechanical_audit,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


class TestSelfAudit(unittest.TestCase):
    def test_accuracy_veto_and_instance_continuity(self) -> None:
        payload = {
            "entries": [
                {
                    "entry_id": "arm_bad",
                    "total_errors": 0,
                    "confidence": "high",
                    "mme_score": 2099.5,
                    "instance_continuity": False,
                    "subdatasets": [],
                }
            ]
        }
        findings = audit_scorecard_payload(payload, label="unit")
        codes = {f["code"] for f in findings}
        self.assertIn("ACCURACY_GATE_VETO", codes)
        self.assertIn("INSTANCE_CONTINUITY_BROKEN", codes)

    def test_protected_subset_regression_detected(self) -> None:
        payload = {
            "entries": [
                {
                    "entry_id": "leader",
                    "total_errors": 0,
                    "confidence": "high",
                    "subdatasets": [{"sub_id": "adv_multimodal", "dimensions": {"sla": 82.0}}],
                },
                {
                    "entry_id": "runner",
                    "total_errors": 0,
                    "confidence": "high",
                    "subdatasets": [{"sub_id": "adv_multimodal", "dimensions": {"sla": 95.0}}],
                },
            ]
        }
        findings = audit_scorecard_payload(payload, label="unit")
        self.assertTrue(any(f["code"] == "PROTECTED_SUBSET_REGRESSION" for f in findings))

    def test_intel_digest_and_repo_hygiene_and_auto_trigger(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "infer_rsi" / "ops").mkdir(parents=True)
            (root / "infer_rsi" / "ops" / "SCRIPT_REGISTRY.json").write_text("{}", encoding="utf-8")
            (root / "launch_temp.sh").write_text("#!/bin/sh\n", encoding="utf-8")
            hyg = audit_repo_hygiene(root)
            self.assertTrue(any(f["code"] == "AD_HOC_SCRIPTS_FOUND" for f in hyg))

            dg = root / "intel_digest_latest.md"
            dg.write_text("- [#1805](https://example.com) (rfc, c=66) [+5 new comments] — RFC\n", encoding="utf-8")
            _, deltas = audit_intel_digest(dg)
            self.assertEqual(deltas, 1)

            trig = evaluate_auto_trigger(hyg, stalled_rounds=3, hours_since_last_audit=50.0, rfc_delta_count=deltas)
            self.assertTrue(trig["trigger_outer_audit"])
            self.assertGreaterEqual(len(trig["reasons"]), 3)

    def test_run_mechanical_audit_on_real_repo(self) -> None:
        rep = run_mechanical_audit(REPO_ROOT)
        self.assertEqual(rep["schema_version"], "1.1.0")
        self.assertEqual(rep["summary"]["must_fix"], 0)

    def test_cooldown_prevents_oscillation_unless_new_must_fix(self) -> None:
        old_findings = [{"severity": "must_fix", "code": "X", "title": "old", "detail": "d"}]
        prev_keys = {"must_fix:X:old"}
        t1 = evaluate_auto_trigger(old_findings, stalled_rounds=5, hours_since_last_audit=1.0, rfc_delta_count=2, cooldown_hours=4.0, prev_finding_keys=prev_keys)
        self.assertFalse(t1["trigger_outer_audit"])
        self.assertTrue(t1["in_cooldown"])
        new_findings = old_findings + [{"severity": "must_fix", "code": "Y", "title": "brand_new", "detail": "d"}]
        t2 = evaluate_auto_trigger(new_findings, hours_since_last_audit=1.0, cooldown_hours=4.0, prev_finding_keys=prev_keys)
        self.assertTrue(t2["trigger_outer_audit"])
        self.assertIn("1 NEW must_fix", t2["reasons"][0])

    def test_sync_intel_rfc_comment_delta_fetch(self) -> None:
        spec = importlib.util.spec_from_file_location("sync_intel_mod", REPO_ROOT / "knowledge" / "sync_intel.py")
        assert spec and spec.loader
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        src = {"id": "S28", "kind": "github_issue_watch", "repo": "org/repo", "keywords": ["rfc"], "issue_query": "label:rfc"}
        prev = {"seen_keys": ["issue#10@2026-12-24@c2"], "issue_cursors": {"10": {"comments": 2, "updated_at": "2026-12-24T10:00:00Z"}}}
        issues_resp = json.dumps({
            "items": [{"number": 10, "title": "[RFC] Demo", "html_url": "https://example.com/10", "comments": 5, "updated_at": "2026-12-25T12:00:00Z", "labels": [{"name": "rfc"}]}]
        })
        cmts_resp = json.dumps([{"user": {"login": "alice"}, "body": "Add instance continuity check."}])
        with patch.object(mod, "_http_get", side_effect=[issues_resp, cmts_resp]):
            hits, st = mod._sync_github(src, prev, None, None)
        self.assertEqual(len(hits), 1)
        self.assertIn("[+3 new comments]", hits[0])
        self.assertIn("@alice: Add instance continuity check.", hits[0])
        self.assertEqual(st["issue_cursors"]["10"]["comments"], 5)

    def test_audit_tasktree_health_and_repo_hygiene(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            tree_file = root / "tree.json"
            tree_file.write_text(
                json.dumps({
                    "active_node_id": "T-1",
                    "focus_stack": [{"node_id": "T-1"}, {"node_id": "T-2"}],
                    "nodes": {
                        "T-1": {
                            "status": "done",
                            "async_handles": [{"handle_id": "h1", "kind": "cron", "status": "running", "updated_at": "2026-12-28T01:00:00Z"}],
                        },
                        "T-2": {
                            "status": "in_progress",
                            "async_handles": [{"handle_id": "h2", "kind": "experiment", "status": "running", "updated_at": "2020-01-01T00:00:00Z"}],
                        },
                    },
                    "human_inbox": [{"note_id": "N-1", "text": "", "acked": True}],
                }),
                encoding="utf-8",
            )
            findings = audit_tasktree_health(tree_file, max_handle_age_hours=6.0)
            codes = {f["code"] for f in findings}
            self.assertIn("TASKTREE_ACTIVE_NODE_TERMINAL", codes)
            self.assertIn("TASKTREE_TERMINAL_IN_FOCUS_STACK", codes)
            self.assertIn("TASKTREE_RUNNING_HANDLE_ON_TERMINAL", codes)
            self.assertIn("STALE_HANDLE", codes)
            self.assertIn("TASKTREE_EMPTY_INBOX_NOTE", codes)
            self.assertIn("TASKTREE_STACK_SUSPENDED_ACTIVE", codes)

            tt_repo = root / "Task-Tree-For-Agent-And-Human"
            (tt_repo / "task_tree").mkdir(parents=True)
            (tt_repo / "pyproject.toml").write_text('[project]\nversion = "0.1.0"\n', encoding="utf-8")
            (tt_repo / "task_tree" / "__init__.py").write_text('__version__ = "0.2.0"\n', encoding="utf-8")
            repo_findings = audit_tasktree_repo_hygiene(tt_repo)
            rcodes = {f["code"] for f in repo_findings}
            self.assertIn("TASKTREE_VERSION_MISMATCH", rcodes)
            self.assertIn("TASKTREE_TESTS_MISSING", rcodes)

    def test_audit_tasktree_health_orphan_active_task(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tree_file = Path(td) / "tree.json"
            tree_file.write_text(
                json.dumps({
                    "active_node_id": "T-10",
                    "focus_stack": [{"node_id": "T-10"}],
                    "nodes": {
                        "T-1": {"status": "in_progress", "parent_id": None, "async_handles": []},
                        "T-10": {
                            "status": "in_progress",
                            "parent_id": "T-1",
                            "updated_at": "2020-01-01T00:00:00Z",
                            "async_handles": [{"handle_id": "h-live", "kind": "pr", "status": "running"}],
                        },
                        "T-11": {
                            "status": "in_progress",
                            "parent_id": "T-1",
                            "updated_at": "2020-01-01T00:00:00Z",
                            "async_handles": [{"handle_id": "h-done", "kind": "experiment", "status": "done"}],
                        },
                        "T-12": {
                            "status": "in_progress",
                            "parent_id": "T-1",
                            "updated_at": "2099-01-01T00:00:00Z",
                            "async_handles": [],
                        },
                    },
                    "human_inbox": [],
                }),
                encoding="utf-8",
            )
            findings = audit_tasktree_health(tree_file, orphan_minutes=30.0)
            orphans = [f for f in findings if f["code"] == "ORPHAN_ACTIVE_TASK"]
            titles = " | ".join(f["title"] for f in orphans)
            self.assertEqual(len(orphans), 2)
            self.assertIn("T-11", titles)
            self.assertIn("stale", titles)
            self.assertIn("T-12", titles)
            self.assertNotIn("'T-1'", titles)
            self.assertNotIn("T-10", titles)

    def test_audit_tasktree_health_dead_pid_lease_heartbeat_and_cascade(self) -> None:
        short = subprocess.Popen([sys.executable, "-c", "pass"])
        short.wait(timeout=5)
        dead_pid = short.pid
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            hb_done = root / "hb_done.json"
            hb_done.write_text(json.dumps({"status": "done"}), encoding="utf-8")
            hb_fresh = root / "hb_fresh.json"
            hb_fresh.write_text(json.dumps({"status": "running"}), encoding="utf-8")
            hb_old = root / "hb_old.json"
            hb_old.write_text(json.dumps({"status": "running"}), encoding="utf-8")
            old_ts = time.time() - 7200
            os.utime(hb_old, (old_ts, old_ts))

            tree_file = root / "tree.json"
            tree_file.write_text(
                json.dumps({
                    "active_node_id": "T-2",
                    "focus_stack": [{"node_id": "T-2"}],
                    "nodes": {
                        "T-1": {
                            "status": "in_progress",
                            "parent_id": None,
                            "updated_at": "2020-01-01T00:00:00Z",
                            "async_handles": [{"handle_id": "h-dead", "kind": "experiment", "status": "running", "pid": dead_pid, "updated_at": "2099-01-01T00:00:00Z"}],
                        },
                        "T-2": {
                            "status": "in_progress",
                            "parent_id": None,
                            "updated_at": "2020-01-01T00:00:00Z",
                            "async_handles": [{"handle_id": "h-live", "kind": "experiment", "status": "running", "pid": os.getpid(), "updated_at": "2020-01-01T00:00:00Z"}],
                        },
                        "T-3": {
                            "status": "in_progress",
                            "parent_id": None,
                            "updated_at": "2020-01-01T00:00:00Z",
                            "async_handles": [{"handle_id": "h-hb-done", "kind": "experiment", "status": "running", "heartbeat_file": str(hb_done), "updated_at": "2099-01-01T00:00:00Z"}],
                        },
                        "T-4": {
                            "status": "in_progress",
                            "parent_id": None,
                            "updated_at": "2020-01-01T00:00:00Z",
                            "async_handles": [{"handle_id": "h-hb-old", "kind": "experiment", "status": "running", "lease_minutes": 10, "heartbeat_file": str(hb_old), "updated_at": "2099-01-01T00:00:00Z"}],
                        },
                        "T-5": {
                            "status": "in_progress",
                            "parent_id": None,
                            "updated_at": "2020-01-01T00:00:00Z",
                            "async_handles": [{"handle_id": "h-hb-ok", "kind": "experiment", "status": "running", "heartbeat_file": str(hb_fresh), "updated_at": "2020-01-01T00:00:00Z"}],
                        },
                        "T-6": {
                            "status": "in_progress",
                            "parent_id": None,
                            "updated_at": "2020-01-01T00:00:00Z",
                            "async_handles": [{"handle_id": "h-lease", "kind": "subagent", "status": "running", "lease_minutes": 15, "updated_at": "2020-01-01T00:00:00Z"}],
                        },
                        "T-7": {
                            "status": "in_progress",
                            "parent_id": None,
                            "updated_at": "2020-01-01T00:00:00Z",
                            "async_handles": [{"handle_id": "h-cron", "kind": "cron", "status": "running", "updated_at": "2020-01-01T00:00:00Z"}],
                        },
                    },
                    "human_inbox": [],
                }),
                encoding="utf-8",
            )
            findings = audit_tasktree_health(tree_file, default_lease_minutes=45.0)
            dead = [f for f in findings if f["code"] == "DEAD_PID_HANDLE"]
            stale = [f for f in findings if f["code"] == "STALE_HANDLE"]
            orphans = [f for f in findings if f["code"] == "ORPHAN_ACTIVE_TASK"]
            self.assertEqual(len(dead), 1)
            self.assertIn("T-1", dead[0]["title"])
            stale_titles = " | ".join(f["title"] for f in stale)
            for nid in ("T-3", "T-4", "T-6"):
                self.assertIn(nid, stale_titles)
            orphan_titles = " | ".join(f["title"] for f in orphans)
            for nid in ("T-1", "T-3", "T-4", "T-6"):
                self.assertIn(nid, orphan_titles)
            for healthy in ("T-2", "T-5", "T-7"):
                self.assertNotIn(healthy, stale_titles)
                self.assertNotIn(healthy, orphan_titles)

    def test_cross_hw_efficiency_covers_atlas_a3_16die(self) -> None:
        payload = {
            "loads": {
                "all_hw": {
                    "entries": [
                        {
                            "entry_id": "a5_leader",
                            "hardware_profile": "atlas_a5_950dt_8die",
                            "total_errors": 0,
                            "subdatasets": [{"sub_id": "basic_short_chat", "measured": {"effective_goodput_qps": 40.0, "num_dies": 8}}],
                        },
                        {
                            "entry_id": "a3_16die_slow",
                            "hardware_profile": "atlas_a3_910c_16die",
                            "total_errors": 0,
                            "subdatasets": [{"sub_id": "basic_short_chat", "measured": {"effective_goodput_qps": 10.0, "num_dies": 16}}],
                        },
                    ]
                }
            }
        }
        findings = audit_scorecard_payload(payload, label="unit")
        anoms = [f for f in findings if f["code"] == "HW_EFFICIENCY_ANOMALY"]
        self.assertEqual(len(anoms), 1)
        self.assertIn("atlas_a3_910c_16die", anoms[0]["title"])


if __name__ == "__main__":
    unittest.main()
