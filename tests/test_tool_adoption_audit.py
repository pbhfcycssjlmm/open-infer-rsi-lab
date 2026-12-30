# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unit tests for Tool Adoption Monitor, 6-Trap Self-Audit Gate, and Friction Logger."""
from __future__ import annotations

import io
import json
from contextlib import redirect_stdout
from pathlib import Path
import tempfile
import unittest

import infer_rsi.ops as ops_pkg
from infer_rsi.ops.run_archive import verify_registered_script
from infer_rsi.ops.tool_adoption_audit import (
    ALLOWED_TOOLS,
    AUXILIARY_TOOLS,
    CORE_TRACKED_TOOLS,
    build_adoption_report,
    log_event,
    log_friction,
    main,
    render_report_markdown,
    render_self_audit_markdown,
    run_self_audit,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


class TestToolAdoptionAudit(unittest.TestCase):
    def test_registry_and_exports(self) -> None:
        meta = verify_registered_script("tool_adoption_audit", repo_root=REPO_ROOT)
        self.assertEqual(meta["status"], "active")
        self.assertEqual(meta["path"], "infer_rsi/ops/tool_adoption_audit.py")
        self.assertIs(ops_pkg.run_self_audit, run_self_audit)
        self.assertEqual(len(CORE_TRACKED_TOOLS), 6)
        self.assertEqual(len(ALLOWED_TOOLS), len(CORE_TRACKED_TOOLS) + len(AUXILIARY_TOOLS))
        self.assertIn("starter_rr_proxy", ALLOWED_TOOLS)
        self.assertIn("warmup_gate", ALLOWED_TOOLS)

    def test_clean_run_passes_all_six_gates(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            audit_log = root / ".tool_adoption_audit.jsonl"
            art_tree = root / "tree_decision.md"
            art_tree.write_text("decision recorded\n", encoding="utf-8")

            log_event(
                audit_log=audit_log, round_id="R1", tool="launch_lint", exit_code=0,
                artifact_path="artifacts/r1_lint.json", action_taken="verified dev_mode and backlog=1024",
                timestamp_utc="2026-12-30T08:00:00Z",
            )
            log_event(
                audit_log=audit_log, round_id="R1", tool="parallel_min_unit_ablate", exit_code=0,
                artifact_path="artifacts/r1_ablate.json", action_taken="ran 4x4-die parallel arms",
                timestamp_utc="2026-12-30T08:02:00Z",
            )
            log_event(
                audit_log=audit_log, round_id="R2", tool="launch_lint", exit_code=0,
                artifact_path="artifacts/r2_lint.json", action_taken="re-linted updated launch flags",
                timestamp_utc="2026-12-30T08:10:00Z",
            )
            log_event(
                audit_log=audit_log, round_id="R2", tool="online_npu_profile_diagnose", exit_code=0,
                artifact_path="artifacts/r2_prof.json", action_taken="identified top AiCPU hotspot",
                timestamp_utc="2026-12-30T08:15:00Z",
            )
            log_event(
                audit_log=audit_log, round_id="R2", tool="symptom_decision_tree", exit_code=0,
                artifact_path=str(art_tree), action_taken="routed decode bottleneck to fused kernel patch",
                timestamp_utc="2026-12-30T08:18:00Z",
            )
            rounds = [
                {"round": "R1", "launched_or_benched": True, "engine_loc_changed": 0, "config_signature": "cfg_a", "idle_dies": 16, "min_unit_dies": 4},
                {"round": "R2", "launched_or_benched": True, "engine_loc_changed": 42, "config_signature": "cfg_b", "cited_kb_tools": ["symptom_decision_tree"]},
            ]
            rounds_path = root / "rounds.json"
            rounds_path.write_text(json.dumps(rounds), encoding="utf-8")

            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = main([
                    "self-audit", "--audit-log", str(audit_log), "--rounds-json", str(rounds_path),
                    "--idle-dies", "16", "--min-unit-dies", "4", "--verify-artifact-exists", "--json",
                ])
            self.assertEqual(rc, 0)
            payload = json.loads(buf.getvalue())
            self.assertTrue(payload["ok"])
            self.assertEqual(payload["verdict"], "SELF_AUDIT_PASS")
            self.assertEqual(payload["traps_triggered"], [])
            md = render_self_audit_markdown(payload)
            self.assertIn("SELF_AUDIT_PASS", md)

    def test_trap1_batch_backfill_suspect(self) -> None:
        events = [
            {"round": "R1", "tool": "launch_lint", "exit_code": 0, "timestamp_utc": "2026-12-30T08:00:00Z"},
            {"round": "R2", "tool": "launch_lint", "exit_code": 0, "timestamp_utc": "2026-12-30T08:00:02Z"},
        ]
        res = run_self_audit(events=events)
        self.assertFalse(res["ok"])
        self.assertIn("BATCH_BACKFILL_SUSPECT", res["traps_triggered"])

        # Spaced > 3s apart -> no backfill trap
        events[1]["timestamp_utc"] = "2026-12-30T08:00:10Z"
        res_ok = run_self_audit(events=events)
        self.assertNotIn("BATCH_BACKFILL_SUSPECT", res_ok["traps_triggered"])

    def test_trap2_launch_lint_skipped(self) -> None:
        # Missing launch_lint altogether
        events = [
            {"round": "R1", "tool": "online_npu_profile_diagnose", "exit_code": 0, "timestamp_utc": "2026-12-30T08:00:00Z"},
        ]
        res = run_self_audit(events=events, rounds=[{"round": "R1", "launched_or_benched": True}])
        self.assertIn("LAUNCH_LINT_SKIPPED", res["traps_triggered"])

        # Failed launch_lint (exit_code=2) still fails the gate
        events.append({"round": "R1", "tool": "launch_lint", "exit_code": 2, "timestamp_utc": "2026-12-30T08:00:10Z"})
        res_fail = run_self_audit(events=events, rounds=[{"round": "R1", "launched_or_benched": True}])
        self.assertIn("LAUNCH_LINT_SKIPPED", res_fail["traps_triggered"])

    def test_trap2_launch_lint_inherits_same_launch_batch_and_reused_server(self) -> None:
        events = [
            {
                "round": "R1",
                "tool": "launch_lint",
                "exit_code": 0,
                "launch_batch": "boot_s3_a",
                "timestamp_utc": "2026-12-30T08:00:00Z",
            },
        ]
        rounds = [
            {"round": "R1", "launched_or_benched": True, "launch_batch": "boot_s3_a"},
            {"round": "R2", "launched_or_benched": True, "launch_batch": "boot_s3_a"},
            {"round": "R3", "launched_or_benched": True, "reused_server": True},
        ]
        res = run_self_audit(events=events, rounds=rounds)
        self.assertNotIn("LAUNCH_LINT_SKIPPED", res["traps_triggered"])

        # A brand-new boot batch without launch_lint MUST still trigger
        rounds.append({"round": "R4", "launched_or_benched": True, "launch_batch": "boot_s3_b"})
        res_new = run_self_audit(events=events, rounds=rounds)
        self.assertIn("LAUNCH_LINT_SKIPPED", res_new["traps_triggered"])
        self.assertEqual(res_new["findings"][0]["evidence"]["missing_rounds"], ["R4"])

    def test_trap3_proxy_only_stuck(self) -> None:
        events = [
            {"round": "R1", "tool": "launch_lint", "exit_code": 0, "timestamp_utc": "2026-12-30T08:00:00Z"},
            {"round": "R2", "tool": "launch_lint", "exit_code": 0, "timestamp_utc": "2026-12-30T08:05:00Z"},
        ]
        rounds = [
            {"round": "R1", "engine_loc_changed": 0, "proxy_or_param_only": True},
            {"round": "R2", "engine_loc_changed": 0, "proxy_or_param_only": True},
        ]
        res = run_self_audit(events=events, rounds=rounds)
        self.assertIn("PROXY_ONLY_STUCK", res["traps_triggered"])
        self.assertIn("ACTION_REQUIRED: run online_npu_profile_diagnose.py", res["action_directives"])
        self.assertIn("ACTION_REQUIRED: run online_npu_profile_diagnose.py", render_self_audit_markdown(res))

        # Running online_npu_profile_diagnose clears the trap
        events.append({"round": "R2", "tool": "online_npu_profile_diagnose", "exit_code": 0, "timestamp_utc": "2026-12-30T08:06:00Z"})
        res_clear = run_self_audit(events=events, rounds=rounds)
        self.assertNotIn("PROXY_ONLY_STUCK", res_clear["traps_triggered"])

    def test_trap4_serial_dice_roll(self) -> None:
        events = [
            {"round": "R1", "tool": "launch_lint", "exit_code": 0, "timestamp_utc": "2026-12-30T08:00:00Z"},
            {"round": "R2", "tool": "launch_lint", "exit_code": 0, "timestamp_utc": "2026-12-30T08:05:00Z"},
            {"round": "R3", "tool": "launch_lint", "exit_code": 0, "timestamp_utc": "2026-12-30T08:10:00Z"},
        ]
        rounds = [
            {"round": "R1", "config_signature": "same_cfg"},
            {"round": "R2", "config_signature": "same_cfg"},
            {"round": "R3", "config_signature": "same_cfg"},
        ]
        res = run_self_audit(events=events, rounds=rounds)
        self.assertIn("SERIAL_DICE_ROLL", res["traps_triggered"])
        self.assertIn("STOP_DICE_ROLL", res["action_directives"])

        # Adding confidence_precheck in R2 clears the trap
        events.append({"round": "R2", "tool": "confidence_precheck", "exit_code": 0, "timestamp_utc": "2026-12-30T08:06:00Z"})
        res_clear = run_self_audit(events=events, rounds=rounds)
        self.assertNotIn("SERIAL_DICE_ROLL", res_clear["traps_triggered"])

    def test_trap5_unused_parallel_dies(self) -> None:
        events = [
            {"round": "R1", "tool": "launch_lint", "exit_code": 0, "timestamp_utc": "2026-12-30T08:00:00Z"},
        ]
        # floor(8 / 4) == 2 -> trap fires
        res = run_self_audit(events=events, idle_dies=8, min_unit_dies=4)
        self.assertIn("UNUSED_PARALLEL_DIES", res["traps_triggered"])

        # floor(6 / 4) == 1 -> trap does NOT fire
        res_small = run_self_audit(events=events, idle_dies=6, min_unit_dies=4)
        self.assertNotIn("UNUSED_PARALLEL_DIES", res_small["traps_triggered"])

        # Round-level idle_dies=16, min_unit_dies=4 triggers trap until parallel_min_unit_ablate is logged
        res_round = run_self_audit(events=events, rounds=[{"round": "R1", "idle_dies": 16, "min_unit_dies": 4}])
        self.assertIn("UNUSED_PARALLEL_DIES", res_round["traps_triggered"])
        events.append({"round": "R1", "tool": "parallel_min_unit_ablate", "exit_code": 0, "timestamp_utc": "2026-12-30T08:01:00Z"})
        res_ok = run_self_audit(events=events, idle_dies=16, min_unit_dies=4)
        self.assertNotIn("UNUSED_PARALLEL_DIES", res_ok["traps_triggered"])

    def test_trap6_paper_only_citation(self) -> None:
        events = [
            {"round": "R1", "tool": "launch_lint", "exit_code": 0, "timestamp_utc": "2026-12-30T08:00:00Z"},
            {"round": "R1", "tool": "negative_registry", "exit_code": 0, "artifact_path": "", "action_taken": "read", "timestamp_utc": "2026-12-30T08:01:00Z"},
        ]
        res = run_self_audit(events=events)
        self.assertIn("PAPER_ONLY_CITATION", res["traps_triggered"])
        reasons = res["findings"][0]["evidence"]["violations"][0]["reasons"]
        self.assertIn("non_verifiable_action_taken", reasons)
        self.assertIn("missing_artifact_path", reasons)

        # Round cites KB tool without any audit event
        res_cited = run_self_audit(
            events=[events[0]],
            rounds=[{"round": "R1", "cited_kb_tools": ["symptom_decision_tree"]}],
        )
        self.assertIn("PAPER_ONLY_CITATION", res_cited["traps_triggered"])

    def test_cli_log_event_friction_and_report_end_to_end(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            audit_log = root / ".tool_adoption_audit.jsonl"
            friction_log = root / ".tool_friction_log.jsonl"
            out_json = root / "report.json"
            out_md = root / "report.md"

            with self.assertRaises(ValueError):
                log_event(audit_log=audit_log, round_id="R1", tool="unknown_tool", exit_code=0)

            buf = io.StringIO()
            with redirect_stdout(buf):
                self.assertEqual(main([
                    "log-event", "--audit-log", str(audit_log), "--round", "R1",
                    "--tool", "launch_lint", "--exit-code", "0",
                    "--artifact-path", "r1_lint.json", "--action-taken", "passed pre-boot lint",
                    "--timestamp-utc", "2026-12-30T08:00:00Z",
                ]), 0)
                self.assertEqual(main([
                    "log-friction", "--friction-log", str(friction_log), "--round", "R1",
                    "--tool", "online_npu_profile_diagnose",
                    "--symptom", "empty trace dir",
                    "--blocker", "missing VLLM_TORCH_PROFILER_DIR env var",
                    "--suggested-fix", "warn when server returns 200 without profiler dir",
                    "--timestamp-utc", "2026-12-30T08:03:00Z",
                ]), 0)
                self.assertEqual(main([
                    "report", "--audit-log", str(audit_log), "--friction-log", str(friction_log),
                    "--idle-dies", "16", "--min-unit-dies", "4",
                    "--out-json", str(out_json), "--out-md", str(out_md),
                ]), 0)

            rep = json.loads(out_json.read_text(encoding="utf-8"))
            self.assertEqual(rep["adoption"]["adopted_tool_count"], 1)
            self.assertAlmostEqual(rep["adoption"]["adoption_rate"], round(1 / 6, 4))
            self.assertIn("UNUSED_PARALLEL_DIES", rep["self_audit"]["traps_triggered"])
            self.assertEqual(rep["friction"]["total_entries"], 1)
            self.assertEqual(rep["friction"]["by_tool"]["online_npu_profile_diagnose"], 1)

            md_text = out_md.read_text(encoding="utf-8")
            self.assertIn("Tool Adoption × Self-Audit Traps × Tool Friction Report", md_text)
            self.assertIn("UNUSED_PARALLEL_DIES", md_text)
            self.assertIn("missing VLLM_TORCH_PROFILER_DIR env var", md_text)

            # Programmatic report helper matches
            rep2 = build_adoption_report(audit_log=audit_log, friction_log=friction_log)
            self.assertIn("1/6", render_report_markdown(rep2))
            log_friction(
                friction_log=friction_log, tool="launch_lint",
                symptom="false alarm on comment", blocker="none", suggested_fix="strip inline comments",
            )
            rep3 = build_adoption_report(audit_log=audit_log, friction_log=friction_log)
            self.assertEqual(rep3["friction"]["total_entries"], 2)

    def test_w0005_ergonomics_auxiliary_tools_severity_and_workaround(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            audit_log = root / ".tool_adoption_audit.jsonl"
            friction_log = root / ".tool_friction_log.jsonl"
            buf = io.StringIO()
            with redirect_stdout(buf):
                self.assertEqual(main([
                    "log-event", "--audit-log", str(audit_log), "--round", "R1",
                    "--tool", "launch_lint", "--exit-code", "0", "--launch-batch", "boot_1",
                    "--timestamp-utc", "2026-12-30T08:00:00Z",
                ]), 0)
                self.assertEqual(main([
                    "log-event", "--audit-log", str(audit_log), "--round", "R1",
                    "--tool", "starter_rr_proxy", "--exit-code", "0",
                    "--timestamp-utc", "2026-12-30T08:01:00Z",
                ]), 0)
                self.assertEqual(main([
                    "log-friction", "--friction-log", str(friction_log), "--round", "R1",
                    "--tool", "track2_kit", "--symptom", "extra nested dir",
                    "--workaround", "tar -xzf bundle.tar.gz -C /root/track2_codev",
                    "--severity", "P0",
                    "--timestamp-utc", "2026-12-30T08:02:00Z",
                ]), 0)
            rep = build_adoption_report(audit_log=audit_log, friction_log=friction_log)
            # Core adoption stays 1/6; auxiliary logged separately
            self.assertEqual(rep["adoption"]["adopted_tool_count"], 1)
            self.assertEqual(rep["adoption"]["total_tracked_tools"], 6)
            self.assertEqual(rep["adoption"]["auxiliary_per_tool"]["starter_rr_proxy"]["passed"], 1)
            self.assertEqual(rep["friction"]["by_severity"]["high"], 1)
            self.assertEqual(rep["friction"]["entries"][0]["workaround"], "tar -xzf bundle.tar.gz -C /root/track2_codev")
            md = render_report_markdown(rep)
            self.assertIn("starter_rr_proxy", md)
            self.assertIn("[high]", md)

    def test_w0006_overlay_tool_and_synthesized_rounds_without_rounds_json(self) -> None:
        self.assertIn("overlay_source_tree", AUXILIARY_TOOLS)
        self.assertIn("overlay_source_tree", ALLOWED_TOOLS)

        # Verify log-friction --help lists ALLOWED_TOOLS including overlay_source_tree
        help_buf = io.StringIO()
        with redirect_stdout(help_buf):
            with self.assertRaises(SystemExit) as cm:
                main(["log-friction", "--help"])
        self.assertEqual(cm.exception.code, 0)
        help_text = help_buf.getvalue()
        self.assertIn("overlay_source_tree", help_text)
        self.assertIn("launch_lint", help_text)

        # When rounds is omitted, synthesize rounds from events without triggering Trap 3/4/5
        events = [
            {"round": "R1", "tool": "launch_lint", "exit_code": 0, "timestamp_utc": "2026-12-30T08:00:00Z"},
            {"round": "R1", "tool": "overlay_source_tree", "exit_code": 0, "timestamp_utc": "2026-12-30T08:01:00Z"},
            {"round": "R2", "tool": "launch_lint", "exit_code": 0, "timestamp_utc": "2026-12-30T08:05:00Z"},
            {"round": "R3", "tool": "launch_lint", "exit_code": 0, "timestamp_utc": "2026-12-30T08:10:00Z"},
        ]
        res = run_self_audit(events=events)
        self.assertTrue(res["ok"], f"Unexpected traps: {res['findings']}")
        self.assertEqual(res["summary"]["rounds_source"], "synthesized_from_events")
        self.assertEqual(res["summary"]["total_rounds_analyzed"], 3)
        self.assertEqual(res["summary"]["distinct_rounds_logged"], 3)
        self.assertIn("synthesized_from_events", render_self_audit_markdown(res))

        # Trap 2 still fires on synthesized rounds when a round lacks launch_lint
        events_missing = list(events) + [
            {"round": "R4", "tool": "overlay_source_tree", "exit_code": 0, "timestamp_utc": "2026-12-30T08:15:00Z"},
        ]
        res_t2 = run_self_audit(events=events_missing)
        self.assertIn("LAUNCH_LINT_SKIPPED", res_t2["traps_triggered"])
        self.assertEqual(res_t2["summary"]["total_rounds_analyzed"], 4)
        self.assertEqual(res_t2["summary"]["rounds_source"], "synthesized_from_events")

        # Explicit rounds_json sets rounds_source = "rounds_json"
        res_explicit = run_self_audit(
            events=events[:1],
            rounds=[{"round": "R1", "launched_or_benched": True}],
        )
        self.assertEqual(res_explicit["summary"]["rounds_source"], "rounds_json")


if __name__ == "__main__":
    unittest.main()
