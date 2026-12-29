# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for single-source `《For》` Markdown -> `for_docs_data.js` & Live Console sync."""
from __future__ import annotations

from pathlib import Path
import shutil
import subprocess
import tempfile

from infer_rsi.graph_lifecycle.console_overview_data import (
    build_console_overview_payload,
)
from infer_rsi.graph_lifecycle.for_docs_parser import (
    export_for_docs_js,
    parse_for_docs,
)


def test_parse_for_docs_reads_general_and_cockpit() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    data = parse_for_docs(repo_root)
    assert data["schema_version"] == "2.0"
    assert "docs/series/index.html" in data["sources"]
    assert "docs/series/scorecard_data.js" in data["sources"]
    assert "docs/run_manifests_index.json" in data["sources"]
    lb = data["cc_v2_leaderboard"]
    for active_key in ("all_hw", "a5_main036", "a3_16die", "h800_dp8"):
        assert active_key in lb["load_keys"], f"Missing active cohort {active_key}"
    all_hw_rows = [r for r in data["general"]["sla_capacity"] if r.get("load_key") == "all_hw"]
    assert len(all_hw_rows) == len(lb["all_hw_entry_ids"]) >= 3
    # Verify per-entry concurrency resolution (not hardcoded c=96 for all_hw)
    assert any("c=112" in r["users"] for r in all_hw_rows)
    assert any("c=64" in r["users"] for r in all_hw_rows)
    assert len(data["general"]["sla_capacity"]) >= 6
    assert len(data["general"]["slo_zero_timeout"]) >= 3
    assert len(data["general"]["generations"]) >= 5
    assert len(data["general"]["sizing_guide"]) >= 5
    assert all(r["ds"].startswith("D") for r in data["general"]["sizing_guide"])
    assert len(data["cockpit"]["pitfalls"]) == 4
    assert len(data["cockpit"]["tech_probes"]) == 5
    assert len(data["cockpit"]["commercial_exams"]) == 3
    assert len(data["cockpit"]["dual_gen_proofs"]) >= 6


def test_export_for_docs_js_is_valid_javascript() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    with tempfile.TemporaryDirectory() as td:
        out_p = export_for_docs_js(repo_root, Path(td) / "for_docs_data.js")
        txt = out_p.read_text(encoding="utf-8")
        assert "window.FOR_DOCS_DATA =" in txt
        assert "Auto-T1" in txt and "Auto-B1" in txt
        if shutil.which("node"):
            cp = subprocess.run(["node", "--check", str(out_p)], capture_output=True, text=True)
            assert cp.returncode == 0, cp.stderr


def test_console_overview_hydrates_for_docs() -> None:
    ov = build_console_overview_payload()
    assert "for_docs" in ov
    assert len(ov["for_docs"]["cockpit"]["dual_gen_proofs"]) >= 6
    assert len(ov["sla_capacity"]) >= 6


def test_browser_js_zip_exporter_produces_valid_minute_zip() -> None:
    import zipfile
    from infer_rsi.graph_lifecycle.for_docs_exporter import export_for_docs_exporter_js

    repo_root = Path(__file__).resolve().parents[1]
    if not shutil.which("node"):
        return
    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        data_js = export_for_docs_js(repo_root, td_p / "for_docs_data.js")
        exp_js = export_for_docs_exporter_js(td_p / "for_docs_exporter.js")
        runner = td_p / "run.js"
        runner.write_text(
            "const fs=require('fs'); global.window=global;\n"
            f"require({str(data_js)!r}); require({str(exp_js)!r});\n"
            "const r=global.ForDocsExporter.exportForDocsZip(global.FOR_DOCS_DATA,[{id:'D1',name:'T',in_len:'24K',out_len:'256',oracle:'97.6%',source:'S',highlight:'H'}], new Date(2026,11,24,0,42,19));\n"
            f"fs.writeFileSync({str(td_p)!r}+'/'+r.filename, Buffer.from(r.bytes));\n"
            "console.log(r.filename);\n",
            encoding="utf-8",
        )
        cp = subprocess.run(["node", str(runner)], capture_output=True, text=True, check=True)
        fname = cp.stdout.strip()
        assert fname == "for_docs_export_20261224_0042.zip"
        with zipfile.ZipFile(td_p / fname, "r") as zf:
            names = set(zf.namelist())
            assert {"inference_cloud_for_customers.md", "smart_cockpit_for_customers.md", "benchmark_datasets_and_oracle_spec.md", "MANIFEST.json"} <= names
            assert zf.testzip() is None
            assert "20261224_0042" in zf.read("smart_cockpit_for_customers.md").decode("utf-8")


def test_console_audit_c7_catches_stale_for_docs_data() -> None:
    import json
    from devtools.console_audit import audit_for_docs_sync

    repo_root = Path(__file__).resolve().parents[1]
    assert audit_for_docs_sync(repo_root) == []

    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        (td_p / "docs" / "series").mkdir(parents=True)
        sc_payload = {
            "default_load": "all_hw",
            "entry_count": 2,
            "loads": {
                "all_hw": {
                    "entries": [
                        {"entry_id": "arm_a", "hardware_profile": "atlas_a5_950dt_8die", "concurrency": 112},
                        {"entry_id": "arm_b", "hardware_profile": "atlas_a3_910c_16die", "concurrency": 96},
                    ]
                }
            },
        }
        (td_p / "docs" / "series" / "scorecard_data.js").write_text(
            "window.SCORECARD_DATA = " + json.dumps(sc_payload) + ";\n",
            encoding="utf-8",
        )
        stale_fd = {
            "cc_v2_leaderboard": {"load_keys": ["c96"]},
            "general": {"sla_capacity": [{"load_key": "c96", "entry_id": "legacy_arm"}]},
        }
        (td_p / "docs" / "for_docs_data.js").write_text(
            "window.FOR_DOCS_DATA = " + json.dumps(stale_fd) + ";\n",
            encoding="utf-8",
        )
        issues = audit_for_docs_sync(td_p)
        codes = {i["code"] for i in issues}
        assert "FOR_DOCS_COHORT_MISSING" in codes
        assert "FOR_DOCS_STALE_DRIFT" in codes


def test_sizing_guide_has_no_a5_eccpu_and_console_audit_c8_catches_stale_live_console() -> None:
    import json
    from devtools.console_audit import audit_live_console_export_sync

    repo_root = Path(__file__).resolve().parents[1]
    fd = parse_for_docs(repo_root)
    for row in fd["general"]["sizing_guide"]:
        if "Atlas A5" in row["topo"]:
            assert "ECCPU" not in row["topo"], f"Atlas A5 sizing row must not recommend ECCPU: {row}"

    assert audit_live_console_export_sync(repo_root) == []

    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        (td_p / "docs" / "series").mkdir(parents=True)
        sc_payload = {
            "default_load": "all_hw",
            "entry_count": 1,
            "loads": {
                "all_hw": {
                    "entries": [
                        {
                            "entry_id": "arm_a",
                            "hardware_profile": "atlas_a5_950dt_8die",
                            "concurrency": 112,
                            "subdatasets": [{"measured": {"num_dies": 8, "tpot_p95_ms": 12.0}, "goodput_per_die": 2.5}],
                        }
                    ]
                }
            },
        }
        (td_p / "docs" / "series" / "scorecard_data.js").write_text(
            "window.SCORECARD_DATA = " + json.dumps(sc_payload) + ";\n",
            encoding="utf-8",
        )
        stale_boot = {
            "overview": {
                "for_docs": {
                    "cc_v2_leaderboard": {"load_keys": ["c96"]},
                    "general": {"sla_capacity": [{"load_key": "c96", "entry_id": "old"}], "sizing_guide": []},
                }
            }
        }
        (td_p / "docs" / "live_console.html").write_text(
            "<script>const BOOT = " + json.dumps(stale_boot) + ";\n</script>\n",
            encoding="utf-8",
        )
        issues = audit_live_console_export_sync(td_p)
        codes = {i["code"] for i in issues}
        assert "CONSOLE_EXPORT_COHORT_DRIFT" in codes
        assert "CONSOLE_EXPORT_ENTRIES_DRIFT" in codes
        assert "CONSOLE_EXPORT_SIZING_DRIFT" in codes


def test_t84_mfu_mbu_columns_and_zero_mixed_warmup_cohort() -> None:
    import json
    from infer_rsi.bench.cc_scorecard import COMPOSITE_LADDER, SubMeasurement, build_scorecard
    from infer_rsi.ops.self_audit import audit_scorecard_payload

    repo_root = Path(__file__).resolve().parents[1]
    fd = parse_for_docs(repo_root)
    all_hw_rows = [r for r in fd["general"]["sla_capacity"] if r.get("load_key") == "all_hw"]
    assert len(all_hw_rows) >= 3
    for row in all_hw_rows:
        assert row.get("pool_mfu", "").endswith("%"), f"Missing pool_mfu in {row['entry_id']}"
        assert row.get("decode_mbu", "").endswith("%"), f"Missing decode_mbu in {row['entry_id']}"

    sc_txt = (repo_root / "docs" / "series" / "scorecard_data.js").read_text(encoding="utf-8")
    sc_data = json.loads(sc_txt[sc_txt.index("window.SCORECARD_DATA = ") + len("window.SCORECARD_DATA = ") :].strip().rstrip(";"))
    findings = audit_scorecard_payload(sc_data, label="scorecard_data")
    assert not any(f["code"] == "MIXED_WARMUP_COHORT" for f in findings), f"MIXED_WARMUP_COHORT found: {findings}"
    assert not any(f["code"] == "NONZERO_ERRORS" for f in findings), f"NONZERO_ERRORS found: {findings}"

    for rel in ("docs/series/index.html", "docs/live_console.html"):
        html = (repo_root / rel).read_text(encoding="utf-8")
        assert "P池MFU" in html and "D池MBU" in html and "empirical_roofline" in html, f"Missing MFU/MBU UI in {rel}"
        for token in ("302.3", "397.7", "704.9", "4.80", "3.12"):
            assert token in html, f"Missing empirical roofline token {token!r} in {rel}"

    # Verify build_scorecard auto-fills and exports entry-level pool_prefill_mfu_pct & decode_mbu_pct
    sub = COMPOSITE_LADDER[0]
    card = build_scorecard(
        [sub],
        [
            SubMeasurement(
                sub_id=sub.sub_id,
                hardware_profile="atlas_a5_950dt_8die",
                offered_qps=20.0,
                effective_goodput_qps=20.0,
                sla_pass_rate=1.0,
                ttft_p95_ms=500.0,
                tpot_p95_ms=10.0,
                tok_per_mw=1_500_000.0,
                errors=0,
                total_requests=100,
                num_dies=8,
                prompt_tok_s=300_000.0,
                output_tok_s=6_000.0,
                avg_p_dies=5.0,
                avg_d_dies=3.0,
            )
        ],
        hardware_profile="atlas_a5_950dt_8die",
        service_label="mfu-auto-fill-test",
    )
    assert card["pool_prefill_mfu_pct"] > 0.0
    assert card["decode_mbu_pct"] > 0.0
