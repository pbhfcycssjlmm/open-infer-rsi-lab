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
    _is_pid_alive,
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

    def test_is_pid_alive_windows_ctypes_no_ctrl_c_event(self) -> None:
        import ctypes as _ctypes
        import infer_rsi.ops.self_audit as sa_mod

        closed: list[int] = []
        win64_handle = 0x00007FFF12345678
        state = {"handle": win64_handle, "exit_code": 259, "ok": 1, "last_err": 0}

        class _Fn:
            def __init__(self, impl):
                self._impl = impl
                self.argtypes = None
                self.restype = None

            def __call__(self, *args):
                return self._impl(*args)

        class _FakeKernel32:
            def __init__(self) -> None:
                self.OpenProcess = _Fn(self._open)
                self.GetExitCodeProcess = _Fn(self._get_exit)
                self.CloseHandle = _Fn(self._close)

            def _open(self, access: int, inherit: int, pid: int) -> int:
                assert access == 0x1000 and inherit == 0 and pid > 0
                return state["handle"]

            def _get_exit(self, handle: int, code_ptr) -> int:
                assert handle == state["handle"]
                code_ptr._obj.value = state["exit_code"]
                return state["ok"]

            def _close(self, handle: int) -> int:
                closed.append(handle)
                return 1

        fake_k32 = _FakeKernel32()
        with (
            patch.object(sa_mod.sys, "platform", "win32"),
            patch.object(sa_mod.os, "kill", side_effect=AssertionError("os.kill must not be called on win32")),
            patch.object(_ctypes, "WinDLL", return_value=fake_k32, create=True),
            patch.object(_ctypes, "get_last_error", side_effect=lambda: state["last_err"], create=True),
        ):
            self.assertTrue(_is_pid_alive(1234))
            self.assertEqual(closed, [win64_handle])
            self.assertEqual(fake_k32.OpenProcess.restype, _ctypes.c_void_p)
            self.assertEqual(fake_k32.OpenProcess.argtypes, [_ctypes.c_uint32, _ctypes.c_int, _ctypes.c_uint32])
            self.assertEqual(fake_k32.GetExitCodeProcess.argtypes[0], _ctypes.c_void_p)
            self.assertEqual(fake_k32.GetExitCodeProcess.restype, _ctypes.c_int)
            self.assertEqual(fake_k32.CloseHandle.argtypes, [_ctypes.c_void_p])
            self.assertEqual(fake_k32.CloseHandle.restype, _ctypes.c_int)
            state["exit_code"] = 0
            self.assertFalse(_is_pid_alive(1234))
            state["handle"] = 0
            state["last_err"] = 5  # ERROR_ACCESS_DENIED -> alive
            self.assertTrue(_is_pid_alive(1234))
            state["last_err"] = 87  # ERROR_INVALID_PARAMETER -> dead
            self.assertFalse(_is_pid_alive(1234))

    def test_exact_boundary_mme_gate_and_spread_confidence(self) -> None:
        from infer_rsi.bench.cc_scorecard import SubMeasurement, confidence_for

        # 1. Exact MME hard-gate boundary: 2120.64 passes, 2120.63 triggers ACCURACY_GATE_VETO
        pass_payload = {
            "entries": [{"entry_id": "mme_ok", "total_errors": 0, "confidence": "high", "mme_score": 2120.64, "subdatasets": []}]
        }
        veto_payload = {
            "entries": [{"entry_id": "mme_veto", "total_errors": 0, "confidence": "high", "mme_score": 2120.63, "subdatasets": []}]
        }
        self.assertFalse(any(f["code"] == "ACCURACY_GATE_VETO" for f in audit_scorecard_payload(pass_payload, label="b")))
        self.assertTrue(any(f["code"] == "ACCURACY_GATE_VETO" for f in audit_scorecard_payload(veto_payload, label="b")))

        # 2. Exact spread_pct confidence boundary: 30.0 -> medium, 30.01 -> low (with rounds=2)
        base_kw = dict(
            sub_id="basic_short_chat",
            hardware_profile="atlas_a3_910c_16die",
            offered_qps=10.0,
            effective_goodput_qps=10.0,
            sla_pass_rate=99.0,
            ttft_p95_ms=500.0,
            tpot_p95_ms=20.0,
            tok_per_mw=1000.0,
            errors=0,
            total_requests=64,
            rounds=2,
        )
        self.assertEqual(confidence_for(SubMeasurement(**base_kw, spread_pct=30.0)), "medium")
        self.assertEqual(confidence_for(SubMeasurement(**base_kw, spread_pct=30.01)), "low")

    def test_low_confidence_board_only_checks_top2_and_dual_envelope_hbm_bw(self) -> None:
        # 1. Board whose Top-2 are medium/high ignores archived low-confidence arms (#3..#4)
        #    while still enforcing hard must_fix gates (NONZERO_ERRORS) on every entry.
        payload_clean_top2 = {
            "loads": {
                "a3_c64": {
                    "entries": [
                        {"entry_id": "top1", "total_errors": 0, "confidence": "high", "subdatasets": []},
                        {"entry_id": "top2", "total_errors": 0, "confidence": "medium", "subdatasets": []},
                        {"entry_id": "old_baseline_3", "total_errors": 0, "confidence": "low", "subdatasets": []},
                        {"entry_id": "old_baseline_4", "total_errors": 1, "confidence": "low", "subdatasets": []},
                    ]
                },
                "a3_16die": {
                    "entries": [
                        {"entry_id": "leader_med", "total_errors": 0, "confidence": "medium", "subdatasets": []},
                        {"entry_id": "runner_low", "total_errors": 0, "confidence": "low", "subdatasets": []},
                        {"entry_id": "archived_low", "total_errors": 0, "confidence": "low", "subdatasets": []},
                    ]
                },
            }
        }
        findings = audit_scorecard_payload(payload_clean_top2, label="unit")
        low_boards = [f for f in findings if f["code"] == "LOW_CONFIDENCE_BOARD"]
        self.assertEqual(len(low_boards), 1)
        self.assertIn("a3_16die", low_boards[0]["title"])
        self.assertIn("runner_low", low_boards[0]["detail"])
        self.assertNotIn("archived_low", low_boards[0]["detail"])
        self.assertTrue(any(f["code"] == "NONZERO_ERRORS" and "old_baseline_4" in f["title"] for f in findings))

        # 2. Dual-envelope (TFLOPS + HBM BW): under corrected HBM BW denominators (A5=3.12, H800=4.80, A3=1.60),
        #    a bandwidth-bound arm with TFLOPS gap > 2.0x but HBM-BW gap <= 2.0x (A3 adv_multimodal: TFLOPS 2.16x,
        #    HBM-BW 1.88x) must NOT false-positive, while genuine >2.0x anomalies on BOTH envelopes (H800 adv_multimodal
        #    2.16x/2.15x and A3 basic_short_chat 2.53x/2.21x) ARE flagged.
        payload_hw = {
            "loads": {
                "all_hw": {
                    "entries": [
                        {
                            "entry_id": "a5_champ",
                            "hardware_profile": "atlas_a5_950dt_8die",
                            "total_errors": 0,
                            "confidence": "medium",
                            "subdatasets": [
                                {"sub_id": "adv_multimodal", "measured": {"effective_goodput_qps": 45.46, "num_dies": 8}},
                                {"sub_id": "basic_short_chat", "measured": {"effective_goodput_qps": 53.95, "num_dies": 8}},
                            ],
                        },
                        {
                            "entry_id": "h800_champ",
                            "hardware_profile": "nvidia_h800_141g_8die",
                            "total_errors": 0,
                            "confidence": "medium",
                            "subdatasets": [
                                {"sub_id": "adv_multimodal", "measured": {"effective_goodput_qps": 32.56, "num_dies": 8}},
                                {"sub_id": "basic_short_chat", "measured": {"effective_goodput_qps": 57.54, "num_dies": 8}},
                            ],
                        },
                        {
                            "entry_id": "a3_16die_champ",
                            "hardware_profile": "atlas_a3_910c_16die",
                            "total_errors": 0,
                            "confidence": "medium",
                            "subdatasets": [
                                {"sub_id": "adv_multimodal", "measured": {"effective_goodput_qps": 24.8, "num_dies": 16}},
                                {"sub_id": "basic_short_chat", "measured": {"effective_goodput_qps": 24.99, "num_dies": 16}},
                            ],
                        },
                    ]
                }
            }
        }
        hw_findings = [f for f in audit_scorecard_payload(payload_hw, label="hw") if f["code"] == "HW_EFFICIENCY_ANOMALY"]
        self.assertEqual(len(hw_findings), 2)
        titles = " | ".join(f["title"] for f in hw_findings)
        self.assertIn("nvidia_h800_141g_8die 'adv_multimodal'", titles)
        self.assertIn("atlas_a3_910c_16die 'basic_short_chat'", titles)
        self.assertNotIn("atlas_a3_910c_16die 'adv_multimodal'", titles)
        self.assertTrue(all("HBM-BW" in f["detail"] for f in hw_findings))

    def test_audit_tasktree_health_rearm_grace_window(self) -> None:
        import datetime as _dt

        now_iso = _dt.datetime.now(_dt.timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")
        with tempfile.TemporaryDirectory() as td:
            tree_file = Path(td) / "tree.json"
            tree_file.write_text(
                json.dumps({
                    "active_node_id": "T-1",
                    "focus_stack": [{"node_id": "T-1"}],
                    "nodes": {
                        "T-1": {
                            "status": "in_progress",
                            "parent_id": None,
                            "updated_at": now_iso,
                            "async_handles": [{"handle_id": "w-rearm", "kind": "watcher", "status": "done", "updated_at": now_iso}],
                        },
                    },
                    "human_inbox": [],
                }),
                encoding="utf-8",
            )
            self.assertEqual(audit_tasktree_health(tree_file, rearm_grace_minutes=2.0), [])
            no_grace = audit_tasktree_health(tree_file, rearm_grace_minutes=0.0)
            self.assertTrue(any(f["code"] == "ORPHAN_ACTIVE_TASK" for f in no_grace))

    def test_audit_cli_auto_persists_state_file_and_respects_no_write_state(self) -> None:
        import io
        from contextlib import redirect_stdout
        from infer_rsi.cli import main as cli_main

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "infer_rsi" / "ops").mkdir(parents=True)
            (root / "infer_rsi" / "ops" / "SCRIPT_REGISTRY.json").write_text("{}", encoding="utf-8")
            state_path = root / ".local_private" / "audits" / "audit_state.json"
            state_path.parent.mkdir(parents=True)
            initial = {
                "last_mechanical_scan_utc": "2026-01-01T00:00:00Z",
                "last_outer_audit_utc": "2026-12-28T17:56:00Z",
                "last_finding_keys": ["stale:KEY:old"],
            }
            state_path.write_text(json.dumps(initial), encoding="utf-8")

            # 1. --no-write-state keeps audit_state.json completely untouched.
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = cli_main(["audit", "run", "--repo-root", str(root), "--no-write-state", "--json"])
            self.assertEqual(rc, 0)
            after_nowrite = json.loads(state_path.read_text(encoding="utf-8"))
            self.assertEqual(after_nowrite["last_mechanical_scan_utc"], "2026-01-01T00:00:00Z")
            self.assertEqual(after_nowrite["last_finding_keys"], ["stale:KEY:old"])

            # 2. Default invocation auto-reads and updates audit_state.json.
            buf2 = io.StringIO()
            with redirect_stdout(buf2):
                rc2 = cli_main(["audit", "run", "--repo-root", str(root), "--json"])
            self.assertEqual(rc2, 0)
            after_default = json.loads(state_path.read_text(encoding="utf-8"))
            self.assertNotEqual(after_default["last_mechanical_scan_utc"], "2026-01-01T00:00:00Z")
            self.assertEqual(after_default["last_outer_audit_utc"], "2026-12-28T17:56:00Z")
            self.assertNotEqual(after_default["last_finding_keys"], ["stale:KEY:old"])

        # 3. Clean checkout without .local_private/audits does not create .local_private/.
        with tempfile.TemporaryDirectory() as td2:
            root2 = Path(td2)
            (root2 / "infer_rsi" / "ops").mkdir(parents=True)
            (root2 / "infer_rsi" / "ops" / "SCRIPT_REGISTRY.json").write_text("{}", encoding="utf-8")
            buf3 = io.StringIO()
            with redirect_stdout(buf3):
                rc3 = cli_main(["audit", "run", "--repo-root", str(root2), "--json"])
            self.assertEqual(rc3, 0)
            self.assertFalse((root2 / ".local_private").exists())

    def test_mixed_warmup_cohort_guard_flags_mixed_and_allows_homogeneous(self) -> None:
        mixed = {
            "loads": {
                "a3_16die": {
                    "entries": [
                        {"entry_id": "arm_warmed", "total_errors": 0, "confidence": "high", "metadata": {"mm_warmup_frames": 8}, "subdatasets": []},
                        {"entry_id": "arm_cold", "total_errors": 0, "confidence": "high", "metadata": {"mm_warmup_frames": 0}, "subdatasets": []},
                        {"entry_id": "arm_legacy", "total_errors": 0, "confidence": "high", "subdatasets": []},
                    ]
                }
            }
        }
        findings = [f for f in audit_scorecard_payload(mixed, label="mixed") if f["code"] == "MIXED_WARMUP_COHORT"]
        self.assertEqual(len(findings), 1)
        self.assertEqual(findings[0]["severity"], "should_fix")
        self.assertIn("arm_warmed", findings[0]["detail"])
        self.assertIn("arm_cold", findings[0]["detail"])
        self.assertIn("arm_legacy", findings[0]["detail"])

        # Homogeneous warmed cohort -> 0 warnings
        all_warmed = {
            "entries": [
                {"entry_id": "w1", "total_errors": 0, "confidence": "high", "metadata": {"mm_warmup_per_prefill": 2}, "subdatasets": []},
                {"entry_id": "w2", "total_errors": 0, "confidence": "high", "mm_warmup_frames": 12, "subdatasets": []},
            ]
        }
        self.assertFalse(any(f["code"] == "MIXED_WARMUP_COHORT" for f in audit_scorecard_payload(all_warmed)))

        # Homogeneous cold/legacy cohort -> 0 warnings
        all_cold = {
            "entries": [
                {"entry_id": "c1", "total_errors": 0, "confidence": "high", "subdatasets": []},
                {"entry_id": "c2", "total_errors": 0, "confidence": "high", "metadata": {"mm_warmup_frames": 0}, "subdatasets": []},
            ]
        }
        self.assertFalse(any(f["code"] == "MIXED_WARMUP_COHORT" for f in audit_scorecard_payload(all_cold)))

    def test_done_parent_with_active_child_and_rfc_delta_dedup(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tree_file = Path(td) / "tree.json"
            tree_file.write_text(
                json.dumps({
                    "active_node_id": "T-2",
                    "focus_stack": [{"node_id": "T-2"}],
                    "nodes": {
                        "T-1": {"status": "done", "parent_id": None, "async_handles": []},
                        "T-2": {
                            "status": "in_progress",
                            "parent_id": "T-1",
                            "async_handles": [{"handle_id": "h1", "kind": "experiment", "status": "running", "pid": os.getpid()}],
                        },
                    },
                    "human_inbox": [],
                }),
                encoding="utf-8",
            )
            findings = audit_tasktree_health(tree_file)
            self.assertTrue(any(f["code"] == "TASKTREE_DONE_PARENT_ACTIVE_CHILD" and "T-2" in f["title"] for f in findings))

        rfc_finding = [{"severity": "nice_to_have", "code": "RFC_COMMENT_DELTAS", "title": "18 RFC update(s) with new comments", "detail": "d"}]
        seen = {"nice_to_have:RFC_COMMENT_DELTAS:18 RFC update(s) with new comments"}
        # Unchanged previously seen RFC delta count should NOT re-trigger outer audit
        t_seen = evaluate_auto_trigger(rfc_finding, rfc_delta_count=18, hours_since_last_audit=5.0, cooldown_hours=4.0, prev_finding_keys=seen)
        self.assertFalse(t_seen["trigger_outer_audit"])
        # New RFC delta count DOES trigger outer audit
        rfc_new = [{"severity": "nice_to_have", "code": "RFC_COMMENT_DELTAS", "title": "19 RFC update(s) with new comments", "detail": "d"}]
        t_new = evaluate_auto_trigger(rfc_new, rfc_delta_count=19, hours_since_last_audit=5.0, cooldown_hours=4.0, prev_finding_keys=seen)
        self.assertTrue(t_new["trigger_outer_audit"])

    def test_cross_hw_efficiency_dedups_per_hardware_profile(self) -> None:
        payload = {
            "loads": {
                "all_hw": {
                    "entries": [
                        {
                            "entry_id": "a5_champ",
                            "hardware_profile": "atlas_a5_950dt_8die",
                            "total_errors": 0,
                            "subdatasets": [{"sub_id": "high_hotspot_skew", "measured": {"effective_goodput_qps": 20.0, "num_dies": 8}}],
                        },
                        {
                            "entry_id": "a5_stock_baseline",
                            "hardware_profile": "atlas_a5_950dt_8die",
                            "total_errors": 0,
                            "subdatasets": [{"sub_id": "high_hotspot_skew", "measured": {"effective_goodput_qps": 0.3, "num_dies": 8}}],
                        },
                        {
                            "entry_id": "a3_best",
                            "hardware_profile": "atlas_a3_910c_16die",
                            "total_errors": 0,
                            "subdatasets": [{"sub_id": "high_hotspot_skew", "measured": {"effective_goodput_qps": 5.0, "num_dies": 16}}],
                        },
                        {
                            "entry_id": "a3_older",
                            "hardware_profile": "atlas_a3_910c_16die",
                            "total_errors": 0,
                            "subdatasets": [{"sub_id": "high_hotspot_skew", "measured": {"effective_goodput_qps": 4.0, "num_dies": 16}}],
                        },
                    ]
                }
            }
        }
        findings = audit_scorecard_payload(payload, label="unit")
        anoms = [f for f in findings if f["code"] == "HW_EFFICIENCY_ANOMALY"]
        self.assertEqual(len(anoms), 1)
        self.assertIn("atlas_a3_910c_16die", anoms[0]["title"])
        self.assertIn("a3_best", anoms[0]["detail"])
        self.assertNotIn("a5_stock_baseline", anoms[0]["detail"])


if __name__ == "__main__":
    unittest.main()
