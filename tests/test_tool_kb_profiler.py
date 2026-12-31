# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unit tests for infer_rsi.ops.tool_kb_profiler and self_audit P0 consumption gate."""
from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from infer_rsi.ops import (
    ENV_ACTOR_MODEL,
    ENV_ACTOR_ROLE,
    ENV_PROFILE_LOG,
    ENV_TRACK,
    SCHEMA_VERSION,
    ToolProfileSpan,
    analyze_profile_logs,
    load_profile_records,
    mark_action_consumed,
    profile_cli_main,
    record_kb_access,
    record_tool_trace,
    render_profile_markdown,
)
from infer_rsi.ops.self_audit import audit_tool_kb_profile, run_mechanical_audit
from infer_rsi.ops.tool_kb_profiler import main as profiler_main

REPO_ROOT = Path(__file__).resolve().parents[1]


class TestToolKbProfiler(unittest.TestCase):
    def test_disabled_env_is_noop(self) -> None:
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop(ENV_PROFILE_LOG, None)
            self.assertIsNone(record_tool_trace("launch_lint"))
            self.assertIsNone(record_kb_access(["patterns/foo.md"]))
            with ToolProfileSpan("launch_lint") as sp:
                pass
            self.assertIsNone(sp.record)

    def test_flock_concurrent_multiprocess_append(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            log_path = Path(td) / "concurrent.jsonl"
            worker_code = (
                "import os; from infer_rsi.ops.tool_kb_profiler import record_tool_trace; "
                "idx = int(os.environ['WORKER_IDX']); "
                "[record_tool_trace('launch_lint', subcommand=f's{idx}_{i}', duration_ms=1.5) for i in range(15)]"
            )
            procs = []
            for w in range(4):
                env = dict(os.environ)
                env[ENV_PROFILE_LOG] = str(log_path)
                env[ENV_ACTOR_MODEL] = f"model-{w}"
                env["WORKER_IDX"] = str(w)
                env["PYTHONPATH"] = str(REPO_ROOT)
                procs.append(subprocess.Popen([sys.executable, "-c", worker_code], env=env))
            for p in procs:
                self.assertEqual(p.wait(timeout=15), 0)
            lines = log_path.read_text(encoding="utf-8").splitlines()
            self.assertEqual(len(lines), 60)
            recs = load_profile_records(log_path)
            self.assertEqual(len(recs), 60)
            self.assertTrue(all(r["schema"] == SCHEMA_VERSION for r in recs))

    def test_profile_cli_main_and_instrumented_tool(self) -> None:
        from infer_rsi.ops import prefill_capacity_model

        with tempfile.TemporaryDirectory() as td:
            log_path = Path(td) / "cli.jsonl"
            env_patch = {
                ENV_PROFILE_LOG: str(log_path),
                ENV_ACTOR_MODEL: "model-strong",
                ENV_ACTOR_ROLE: "optimizer",
                ENV_TRACK: "track:unit",
            }
            with patch.dict(os.environ, env_patch, clear=False):
                rc = prefill_capacity_model.main(["--dies", "8", "--c-per-die", "4", "--prompt-len", "4096"])
                self.assertEqual(rc, 0)
                rc_err = profile_cli_main("dummy_tool", lambda _a: 2, ["check", "--out", "out.json"])
                self.assertEqual(rc_err, 2)
            recs = load_profile_records(log_path)
            self.assertEqual(len(recs), 2)
            self.assertEqual(recs[0]["tool_name"], "prefill_capacity_model")
            self.assertEqual(recs[0]["exit_code"], 0)
            self.assertEqual(recs[0]["actor_model"], "model-strong")
            self.assertEqual(recs[0]["track"], "track:unit")
            self.assertEqual(recs[1]["tool_name"], "dummy_tool")
            self.assertEqual(recs[1]["exit_code"], 2)
            self.assertEqual(recs[1]["error_class"], "exit_2")
            self.assertEqual(recs[1]["artifact_out"], "out.json")

    def test_cli_run_wrapper_and_record_kb(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            log_path = Path(td) / "run.jsonl"
            rc_ok = profiler_main([
                "run", "--tool", "ext_ok", "--log", str(log_path), "--kb-doc", "guide/a.md",
                "--", sys.executable, "-c", "print('hello')",
            ])
            self.assertEqual(rc_ok, 0)
            rc_fail = profiler_main([
                "run", "--tool", "ext_fail", "--log", str(log_path),
                "--", sys.executable, "-c", "import sys; sys.stderr.write('ValueError: bad arg\\n'); sys.exit(3)",
            ])
            self.assertEqual(rc_fail, 3)
            rc_kb = profiler_main([
                "record-kb", "--doc", "guide/a.md", "--doc", "guide/b.md",
                "--action", "cite", "--log", str(log_path), "--json",
            ])
            self.assertEqual(rc_kb, 0)
            recs = load_profile_records(log_path)
            self.assertEqual(len(recs), 3)
            self.assertEqual(recs[0]["exit_code"], 0)
            self.assertEqual(recs[1]["exit_code"], 3)
            self.assertEqual(recs[1]["error_class"], "ValueError")
            self.assertEqual(recs[2]["event_type"], "kb")
            self.assertEqual(recs[2]["kb_docs"], ["guide/a.md", "guide/b.md"])


    def test_four_quadrants_kb_decay_and_consumption_ledger(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            log_path = root / "trace.jsonl"
            reg_path = root / "SCRIPT_REGISTRY.json"
            wiki_dir = root / "wiki"
            ledger_path = root / "evolution_consumed.json"
            (wiki_dir / "patterns").mkdir(parents=True)
            (wiki_dir / "patterns" / "used_doc.md").write_text("# Used\n", encoding="utf-8")
            (wiki_dir / "patterns" / "stale_doc.md").write_text("# Stale\n", encoding="utf-8")
            reg_path.write_text(json.dumps({
                "scripts": {
                    "broken_tool": {"status": "active"},
                    "power_tool": {"status": "active"},
                    "crutch_tool": {"status": "active"},
                    "dead_rot_tool": {"status": "active"},
                }
            }), encoding="utf-8")

            # Q1 TOOL_CEILING_FIX_NOW: broken_tool fails across both models (>=20%)
            for m in ("model-strong", "model-control"):
                record_tool_trace("broken_tool", actor_model=m, exit_code=1, error_class="RuntimeError", duration_ms=12, log_path=log_path)
                record_tool_trace("broken_tool", actor_model=m, exit_code=0, outcome_tag="ok", duration_ms=10, log_path=log_path)

            # Q2 MODEL_OR_GATE_GAP: model-strong uses power_tool with 100% conversion; model-control never calls it
            for _ in range(3):
                record_tool_trace(
                    "power_tool", actor_model="model-strong", exit_code=0, outcome_tag="promoted",
                    kb_docs=["patterns/used_doc.md"], duration_ms=20, log_path=log_path,
                )

            # Q4 MODEL_OUTGREW_TOOL: model-control calls crutch_tool (low overall conv); model-strong bypasses it (high conv)
            for _ in range(3):
                record_tool_trace("crutch_tool", actor_model="model-control", exit_code=0, outcome_tag="no_gain", duration_ms=8, log_path=log_path)

            rep1 = analyze_profile_logs([log_path], registry_path=reg_path, wiki_dir=wiki_dir, ledger_path=ledger_path, min_rot_sample_calls=5)
            quads = {a["quadrant"] for a in rep1["evolution_actions"]}
            self.assertIn("TOOL_CEILING_FIX_NOW", quads)
            self.assertIn("MODEL_OR_GATE_GAP", quads)
            self.assertIn("TOOL_ROT_CANDIDATE", quads)
            self.assertIn("MODEL_OUTGREW_TOOL", quads)
            self.assertEqual(rep1["rot_candidates"], ["dead_rot_tool"])
            self.assertEqual(rep1["kb"]["zero_hit_docs"], ["patterns/stale_doc.md"])
            self.assertEqual(rep1["kb"]["docs"]["patterns/used_doc.md"]["citations"], 3)
            self.assertEqual(rep1["summary"]["unconsumed_p0_count"], 1)

            # Mark P0 action consumed via CLI and verify unconsumed count drops
            rc_c = profiler_main([
                "consume", "--ledger", str(ledger_path),
                "--action-id", "TOOL_CEILING_FIX_NOW:broken_tool",
                "--resolution", "Added input validation and fixed RuntimeError",
                "--ref", "commit:abc1234",
            ])
            self.assertEqual(rc_c, 0)
            rep2 = analyze_profile_logs([log_path], registry_path=reg_path, wiki_dir=wiki_dir, ledger_path=ledger_path, min_rot_sample_calls=5)
            self.assertEqual(rep2["summary"]["unconsumed_p0_count"], 0)
            self.assertEqual(rep2["summary"]["consumed_total_count"], 1)
            self.assertEqual(rep2["summary"]["unconsumed_total_count"], rep1["summary"]["unconsumed_total_count"] - 1)
            md = render_profile_markdown(rep2)
            self.assertIn("Consumed Evolution Actions", md)
            self.assertIn("TOOL_CEILING_FIX_NOW:broken_tool", md)

    def test_self_audit_triggers_and_clears_unconsumed_p0(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "infer_rsi" / "ops").mkdir(parents=True)
            (root / "infer_rsi" / "ops" / "SCRIPT_REGISTRY.json").write_text(json.dumps({"scripts": {}}), encoding="utf-8")
            log_path = root / "profile.jsonl"
            ledger_path = root / "ledger.json"
            out_md = root / "profile_latest.md"
            record_tool_trace("bad_tool", exit_code=1, error_class="CrashError", log_path=log_path)
            record_tool_trace("bad_tool", exit_code=1, error_class="CrashError", log_path=log_path)

            findings = audit_tool_kb_profile(log_path, ledger_path=ledger_path, out_md_path=out_md)
            self.assertTrue(any(f["code"] == "UNCONSUMED_TOOL_PROFILE_P0" for f in findings))
            self.assertTrue(out_md.is_file())
            self.assertIn("bad_tool", out_md.read_text(encoding="utf-8"))

            rep = run_mechanical_audit(
                root,
                profile_log_path=log_path,
                profile_ledger_path=ledger_path,
                profile_report_md_path=out_md,
            )
            self.assertTrue(any(f["code"] == "UNCONSUMED_TOOL_PROFILE_P0" for f in rep["findings"]))

            mark_action_consumed(ledger_path, "TOOL_CEILING_FIX_NOW:bad_tool", "Fixed crash")
            findings_after = audit_tool_kb_profile(log_path, ledger_path=ledger_path, out_md_path=out_md)
            self.assertEqual(findings_after, [])

    def test_weak_model_misuse_isolated_from_tool_ceiling_and_analyze_cli_outputs(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            log_path = root / "misuse.jsonl"
            out_json = root / "rep.json"
            out_md = root / "rep.md"
            # Strong model succeeds 3/3; weak model fails 2/2 -> MODEL_OR_GATE_GAP (NOT TOOL_CEILING_FIX_NOW)
            for _ in range(3):
                record_tool_trace("strict_cli", actor_model="model-strong", exit_code=0, outcome_tag="ok", duration_ms=5, log_path=log_path)
            for _ in range(2):
                record_tool_trace("strict_cli", actor_model="model-weak", exit_code=2, error_class="ArgParseError", duration_ms=2, log_path=log_path)

            rc = profiler_main([
                "analyze", "--log", str(log_path), "--out-json", str(out_json), "--out-md", str(out_md), "--json",
            ])
            self.assertEqual(rc, 0)
            rep = json.loads(out_json.read_text(encoding="utf-8"))
            quads = {a["quadrant"] for a in rep["evolution_actions"]}
            self.assertIn("MODEL_OR_GATE_GAP", quads)
            self.assertNotIn("TOOL_CEILING_FIX_NOW", quads)
            self.assertTrue(out_md.is_file())
            self.assertIn("strict_cli", out_md.read_text(encoding="utf-8"))

    def test_standalone_empty_pythonpath_help_all_instrumented_tools(self) -> None:
        tools = [
            "infer_rsi/ops/tool_kb_profiler.py",
            "infer_rsi/ops/launch_lint.py",
            "infer_rsi/ops/online_npu_profile_diagnose.py",
            "infer_rsi/bench/confidence_precheck.py",
            "infer_rsi/ops/rsi_diagnose_and_prescribe.py",
            "infer_rsi/ops/source_hotspot_locator.py",
            "infer_rsi/ops/overlay_source_tree.py",
            "infer_rsi/ops/fast_ablation_runner.py",
            "infer_rsi/ops/tool_adoption_audit.py",
            "infer_rsi/ops/prefill_capacity_model.py",
            "infer_rsi/ops/starter_rr_proxy.py",
        ]
        clean_env = {
            "PATH": os.environ.get("PATH", ""),
            "PYTHONPATH": "",
            "INFER_RSI_PROFILE_LOG": "0",
        }
        for rel in tools:
            proc = subprocess.run(
                [sys.executable, str(REPO_ROOT / rel), "--help"],
                cwd=tempfile.gettempdir(),
                env=clean_env,
                capture_output=True,
                text=True,
                timeout=15,
            )
            self.assertEqual(proc.returncode, 0, msg=f"{rel} failed standalone --help: {proc.stderr}")

    def test_all_registered_python_tools_are_profiled(self) -> None:
        reg_path = REPO_ROOT / "infer_rsi" / "ops" / "SCRIPT_REGISTRY.json"
        reg = json.loads(reg_path.read_text(encoding="utf-8"))
        stages = reg.get("lifecycle_stages") or {}
        self.assertGreaterEqual(len(stages), 6)
        active = [
            (name, meta)
            for name, meta in reg.get("scripts", {}).items()
            if meta.get("status") == "active"
        ]
        active_py = [(n, m["path"]) for n, m in active if str(m.get("path", "")).endswith(".py")]
        active_sh = [(n, m["path"]) for n, m in active if str(m.get("path", "")).endswith(".sh")]
        self.assertGreaterEqual(len(active_py), 24)
        self.assertGreaterEqual(len(active_sh), 1)
        missing: list[str] = []
        legacy_env_only: list[str] = []
        bad_meta: list[str] = []
        old_guard = 'if os.environ.get("INFER_RSI_PROFILE_LOG"):'
        for name, meta in active:
            if meta.get("stage") not in stages:
                bad_meta.append(f"{name}:invalid_stage={meta.get('stage')!r}")
            if meta.get("execution_scope") not in {"hw_runner", "control_plane", "any"}:
                bad_meta.append(f"{name}:invalid_execution_scope={meta.get('execution_scope')!r}")
            if meta.get("cadence") not in {"core_loop", "on_demand"}:
                bad_meta.append(f"{name}:invalid_cadence={meta.get('cadence')!r}")
            if len(str(meta.get("why_it_exists") or "").strip()) < 20:
                bad_meta.append(f"{name}:missing_why_it_exists")
            if not (isinstance(meta.get("downstream_consumers"), list) and len(meta["downstream_consumers"]) >= 1):
                bad_meta.append(f"{name}:missing_downstream_consumers")
        for name, rel_path in active_py:
            src = (REPO_ROOT / rel_path).read_text(encoding="utf-8")
            if "INFER_RSI_PROFILE_LOG" not in src or (
                "profile_cli_main" not in src and name != "tool_kb_profiler"
            ):
                missing.append(f"{name} ({rel_path})")
            if old_guard in src:
                legacy_env_only.append(f"{name} ({rel_path})")
        for name, rel_path in active_sh:
            src = (REPO_ROOT / rel_path).read_text(encoding="utf-8")
            if "tool_kb_profiler record" not in src:
                missing.append(f"{name} ({rel_path})")
        self.assertEqual(missing, [], msg=f"Registered active tools missing profiling hook: {missing}")
        self.assertEqual(legacy_env_only, [], msg=f"Active Python tools still using env-only guard: {legacy_env_only}")
        self.assertEqual(bad_meta, [], msg=f"Active tools missing lifecycle chain metadata: {bad_meta}")

        cli_src = (REPO_ROOT / "infer_rsi" / "cli" / "__init__.py").read_text(encoding="utf-8")
        self.assertIn("INFER_RSI_PROFILE_LOG", cli_src)
        self.assertIn("profile_cli_main", cli_src)

    def test_gate_linter_expected_reject_not_misclassified_as_tool_defect(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            log_path = root / "gate.jsonl"
            ledger_path = root / "ledger.json"
            out_md = root / "profile.md"
            env_patch = {
                ENV_PROFILE_LOG: str(log_path),
                ENV_ACTOR_MODEL: "model-strong",
                ENV_ACTOR_ROLE: "optimizer",
            }
            with patch.dict(os.environ, env_patch, clear=False):
                rc = profile_cli_main("launch_lint", lambda _a: 2, ["draft_launch.sh"])
                self.assertEqual(rc, 2)
            # Legacy record format before gate_reject tag should also not trip TOOL_CEILING_FIX_NOW
            record_tool_trace(
                "launch_lint",
                actor_model="model-strong",
                exit_code=2,
                error_class="exit_2",
                duration_ms=4.0,
                log_path=log_path,
            )
            recs = load_profile_records(log_path)
            self.assertEqual(recs[0]["outcome_tag"], "gate_reject")
            self.assertEqual(recs[0]["error_class"], "gate_reject_2")
            rep = analyze_profile_logs([log_path], ledger_path=ledger_path)
            self.assertEqual(rep["tools"]["launch_lint"]["error_rate_pct"], 0.0)
            self.assertEqual(rep["summary"]["unconsumed_p0_count"], 0)
            self.assertEqual(audit_tool_kb_profile(log_path, ledger_path=ledger_path, out_md_path=out_md), [])

            # Real CLI argparse crash (SystemExit_2) on a gate tool MUST still trigger TOOL_CEILING_FIX_NOW
            for _ in range(2):
                record_tool_trace(
                    "launch_lint",
                    actor_model="model-strong",
                    exit_code=2,
                    error_class="SystemExit_2",
                    duration_ms=3.0,
                    log_path=log_path,
                )
            rep2 = analyze_profile_logs([log_path], ledger_path=ledger_path)
            quads = {(a["quadrant"], a["target"]) for a in rep2["evolution_actions"]}
            self.assertIn(("TOOL_CEILING_FIX_NOW", "launch_lint"), quads)

    def test_dedup_discover_record_and_closed_loop_p1_stale_p2(self) -> None:
        from infer_rsi.ops.tool_kb_profiler import discover_profile_logs, main as profiler_main

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            st_dir = root / ".local_private" / "state"
            res_dir = root / ".local_private" / "results" / "run1"
            scr_dir = root / ".local_private" / "scratch"
            for d in (st_dir, res_dir, scr_dir):
                d.mkdir(parents=True)
            log_a = st_dir / "tool_kb_profile.jsonl"
            log_b = res_dir / "tool_kb_profile_peer.jsonl"
            log_s = scr_dir / "tool_kb_profile_tmp.jsonl"
            record_tool_trace("dup_tool", actor_model="m1", trace_id="tid-1", log_path=log_a)
            record_tool_trace("dup_tool", actor_model="m1", trace_id="tid-1", log_path=log_b)
            record_tool_trace("scr_tool", actor_model="m1", trace_id="tid-s", log_path=log_s)
            found = discover_profile_logs(root)
            self.assertEqual({p.resolve() for p in found}, {log_a.resolve(), log_b.resolve()})
            self.assertEqual(len(load_profile_records(found)), 1)

            rc = profiler_main([
                "record", "--tool", "a3_cc_ladder", "--exit-code", "0",
                "--duration-ms", "1234", "--log", str(log_a),
            ])
            self.assertEqual(rc, 0)
            self.assertTrue(any(r["tool_name"] == "a3_cc_ladder" for r in load_profile_records(log_a)))

            # P1 + stale P2 (>=100 calls) escalate to should_fix in audit_tool_kb_profile
            reg_path = root / "SCRIPT_REGISTRY.json"
            reg_path.write_text(json.dumps({"scripts": {"unused_tool": {"status": "active"}}}), encoding="utf-8")
            log_c = root / "bulk.jsonl"
            for i in range(100):
                record_tool_trace("power_tool", actor_model="strong-m", trace_id=f"s-{i}", log_path=log_c)
            record_tool_trace("other_tool", actor_model="weak-m", trace_id="w-1", log_path=log_c)
            findings = audit_tool_kb_profile(
                [log_c],
                registry_path=reg_path,
                ledger_path=root / "ledger.json",
                out_md_path=root / "prof.md",
                stale_rot_min_calls=100,
            )
            codes = {f["code"] for f in findings}
            self.assertIn("UNCONSUMED_TOOL_PROFILE_P1", codes)
            self.assertIn("STALE_TOOL_ROT_UNCONSUMED", codes)

            # Unattributed actor_model="unknown" must never hijack reference strong-model ranking
            for j in range(5):
                record_tool_trace("unknown_cli", actor_model="unknown", trace_id=f"u-{j}", log_path=log_c)
            rep_u = analyze_profile_logs([log_c], registry_path=reg_path, ledger_path=root / "ledger.json")
            self.assertFalse(any(":unknown" in a["action_id"] or "unknown_cli" in a["action_id"] for a in rep_u["evolution_actions"]))

    def test_cc_stage_score_defaults_and_online_profile_wait_retry(self) -> None:
        import threading
        import time as _time
        from infer_rsi.bench import cc_stage_score
        from infer_rsi.ops import online_npu_profile_diagnose as opd

        with tempfile.TemporaryDirectory() as td:
            out_file = Path(td) / "sub" / "score.json"
            with patch.object(cc_stage_score, "infer_num_dies", return_value=8):
                with self.assertRaises(SystemExit) as ctx:
                    cc_stage_score._main_impl(["--url", "http://127.0.0.1:9", "--output", str(out_file), "--subsets", "nope"])
                self.assertIn("unknown sub-datasets", str(ctx.exception))

            csv_dir = Path(td) / "prof"
            csv_dir.mkdir()
            csv_path = csv_dir / "kernel_details.csv"

            def _delayed_write() -> None:
                _time.sleep(0.25)
                csv_path.write_text(
                    "Name,Type,Task Duration(us)\nMatmulWeightNz,AI_CORE,120.5\n",
                    encoding="utf-8",
                )

            t = threading.Thread(target=_delayed_write, daemon=True)
            t.start()
            rc = opd._main_impl(["--dir", str(csv_dir), "--wait-artifact-s", "2.0", "--json"])
            t.join(timeout=2.0)
            self.assertEqual(rc, 0)

    def test_execution_scope_suppresses_cross_domain_skip_but_catches_same_domain_and_misuse(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            reg_path = root / "SCRIPT_REGISTRY.json"
            reg_path.write_text(json.dumps({
                "scripts": {
                    "cc_stage_score": {"status": "active", "execution_scope": "hw_runner", "cadence": "core_loop"},
                    "verify_submission": {"status": "active", "execution_scope": "hw_runner", "cadence": "core_loop"},
                    "pareto_sweeper": {"status": "active", "execution_scope": "hw_runner", "cadence": "core_loop"},
                    "ad6_corpus": {"status": "active", "execution_scope": "hw_runner", "cadence": "core_loop"},
                    "tool_adoption_audit": {"status": "active", "execution_scope": "control_plane", "cadence": "core_loop"},
                    "launch_lint": {"status": "active", "execution_scope": "any", "cadence": "core_loop"},
                    "shared_helper": {"status": "active", "execution_scope": "any", "cadence": "core_loop"},
                }
            }), encoding="utf-8")

            # Case 1: Cross-domain separation (ref=hw_runner+any, cmp=control_plane+any) -> no false-positive hw_runner skip
            log1 = root / "cross_domain.jsonl"
            for _ in range(3):
                record_tool_trace("cc_stage_score", actor_model="hw-model", outcome_tag="ok", log_path=log1)
                record_tool_trace("verify_submission", actor_model="hw-model", outcome_tag="ok", log_path=log1)
                record_tool_trace("launch_lint", actor_model="hw-model", outcome_tag="ok", log_path=log1)
            for _ in range(3):
                record_tool_trace("tool_adoption_audit", actor_model="ctrl-model", outcome_tag="ok", log_path=log1)
                record_tool_trace("launch_lint", actor_model="ctrl-model", outcome_tag="ok", log_path=log1)
            # Make ctrl-model slightly lower conversion so hw-model is ref_m
            record_tool_trace("tool_adoption_audit", actor_model="ctrl-model", exit_code=1, error_class="Err", log_path=log1)

            rep1 = analyze_profile_logs([log1], registry_path=reg_path, strong_models=["hw-model"])
            p1_ids_1 = {a["action_id"] for a in rep1["evolution_actions"] if a["quadrant"] == "MODEL_OR_GATE_GAP"}
            self.assertNotIn("MODEL_OR_GATE_GAP:cc_stage_score:ctrl-model", p1_ids_1)
            self.assertNotIn("MODEL_OR_GATE_GAP:verify_submission:ctrl-model", p1_ids_1)

            # Case 2: Same-domain true skip + real misuse + shared 'any' skip MUST all alert
            log2 = root / "same_domain.jsonl"
            for _ in range(3):
                record_tool_trace("verify_submission", actor_model="hw-model", outcome_tag="ok", log_path=log2)
                record_tool_trace("ad6_corpus", actor_model="hw-model", outcome_tag="ok", log_path=log2)
                record_tool_trace("shared_helper", actor_model="hw-model", outcome_tag="ok", log_path=log2)
                record_tool_trace("launch_lint", actor_model="hw-model", outcome_tag="ok", log_path=log2)
            # cmp-model operates in hw_runner (calls pareto_sweeper) and 'any' (calls launch_lint),
            # skips verify_submission (same hw_runner scope) and shared_helper (same 'any' scope),
            # and misuses ad6_corpus (2/2 errors).
            record_tool_trace("pareto_sweeper", actor_model="cmp-model", outcome_tag="ok", log_path=log2)
            record_tool_trace("launch_lint", actor_model="cmp-model", outcome_tag="ok", log_path=log2)
            for _ in range(2):
                record_tool_trace("ad6_corpus", actor_model="cmp-model", exit_code=2, error_class="ArgParseError", log_path=log2)

            rep2 = analyze_profile_logs([log2], registry_path=reg_path, strong_models=["hw-model"])
            p1_ids_2 = {a["action_id"] for a in rep2["evolution_actions"] if a["quadrant"] == "MODEL_OR_GATE_GAP"}
            self.assertIn("MODEL_OR_GATE_GAP:verify_submission:cmp-model", p1_ids_2)
            self.assertIn("MODEL_OR_GATE_GAP:shared_helper:cmp-model", p1_ids_2)
            self.assertIn("MODEL_OR_GATE_GAP:ad6_corpus:cmp-model", p1_ids_2)

    def test_cadence_separates_core_loop_and_on_demand_rot_thresholds(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            reg_path = root / "SCRIPT_REGISTRY.json"
            reg_path.write_text(json.dumps({
                "scripts": {
                    "active_runner": {"status": "active", "execution_scope": "hw_runner", "cadence": "core_loop"},
                    "unused_core": {"status": "active", "execution_scope": "hw_runner", "cadence": "core_loop"},
                    "unused_on_demand": {"status": "active", "execution_scope": "hw_runner", "cadence": "on_demand"},
                    "legacy_deprecated": {"status": "deprecated", "execution_scope": "hw_runner", "cadence": "core_loop"},
                }
            }), encoding="utf-8")
            log_path = root / "cadence.jsonl"
            for i in range(110):
                record_tool_trace("active_runner", actor_model="m1", trace_id=f"c-{i}", log_path=log_path)

            rep_110 = analyze_profile_logs([log_path], registry_path=reg_path, min_rot_sample_calls=5, on_demand_rot_sample_calls=300)
            self.assertEqual(rep_110["rot_candidates"], ["unused_core"])
            self.assertEqual(rep_110["on_demand_deferred"], ["unused_on_demand"])
            self.assertNotIn("legacy_deprecated", rep_110["rot_candidates"])

            # Once total calls reach 300+, on_demand tool enters rot_candidates
            for i in range(110, 300):
                record_tool_trace("active_runner", actor_model="m1", trace_id=f"c-{i}", log_path=log_path)
            rep_300 = analyze_profile_logs([log_path], registry_path=reg_path, min_rot_sample_calls=5, on_demand_rot_sample_calls=300)
            self.assertEqual(rep_300["rot_candidates"], ["unused_core", "unused_on_demand"])
            self.assertEqual(rep_300["on_demand_deferred"], [])


if __name__ == "__main__":
    unittest.main()
