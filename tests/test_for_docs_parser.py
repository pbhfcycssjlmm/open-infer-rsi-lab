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
    assert "docs/inference_cloud_for_customers.md" in data["sources"]
    assert "docs/smart_cockpit_for_customers.md" in data["sources"]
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
