# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Single-Source Markdown Parser syncing `docs/*_for_customers.md` -> JS & Console.

Eliminates duplicate hand-editing between customer-facing `《For》` Markdown docs
(General Cloud Inference + Smart Cockpit vertical) and `docs/live_console.html`
by parsing structured Markdown tables/lists into `docs/for_docs_data.js` and
hydrating `console_overview_data.py` directly at export/serve time.
"""
from __future__ import annotations

import json
from pathlib import Path
import re
from typing import Any

_LINK_RE = re.compile(r"\[([^\]]+)\]\(([^)]+)\)")
_HTML_BR_RE = re.compile(r"<br\s*/?>", re.I)
_ANCHOR_TO_DS: dict[str, str] = {
    "ds-multitenant-24k": "D1",
    "ds-multitenant-16k": "D2",
    "ds-agent-harness-16k": "D3",
    "ds-suite2-mixed-prod": "D4",
    "ds-short-fim": "D5",
    "ds-long-context-1m": "D6",
    "ds-suite3-mm-10k": "D7",
    "ds-mme-2374-thinking": "D8",
}


def _clean_cell(raw: str) -> str:
    txt = _HTML_BR_RE.sub(" · ", raw.strip())
    txt = _LINK_RE.sub(r"\1", txt)
    txt = txt.replace("**", "").replace("`", "")
    txt = re.sub(r"\s+", " ", txt).strip()
    return txt


def _extract_ds_id(raw: str, default: str = "D4") -> str:
    for anchor, dsid in _ANCHOR_TO_DS.items():
        if anchor in raw:
            return dsid
    return default


def parse_markdown_tables_by_heading(md_text: str) -> dict[str, list[dict[str, str]]]:
    """Parse Markdown pipe tables keyed by their nearest preceding heading."""
    result: dict[str, list[dict[str, str]]] = {}
    lines = md_text.splitlines()
    heading = ""
    i = 0
    while i < len(lines):
        line = lines[i].strip()
        if line.startswith("#"):
            heading = line.lstrip("#").strip()
            i += 1
            continue
        if line.startswith("|") and i + 1 < len(lines) and re.match(r"^\|[\s:\-|]+\|$", lines[i + 1].strip()):
            headers = [_clean_cell(c) for c in line.strip("|").split("|")]
            i += 2
            rows: list[dict[str, str]] = []
            while i < len(lines) and lines[i].strip().startswith("|"):
                raw_cells = [c.strip() for c in lines[i].strip().strip("|").split("|")]
                if len(raw_cells) == len(headers):
                    row = {headers[k]: _clean_cell(raw_cells[k]) for k in range(len(headers))}
                    row["_raw_line"] = lines[i]
                    rows.append(row)
                i += 1
            if heading and rows:
                result.setdefault(heading, []).extend(rows)
            continue
        i += 1
    return result


def parse_numbered_items_under(md_text: str, heading_substr: str) -> list[dict[str, str]]:
    """Parse top-level numbered bullet items (`1. **Title**：Body`) under a heading."""
    items: list[dict[str, str]] = []
    active = False
    for raw in md_text.splitlines():
        s = raw.strip()
        if s.startswith("#"):
            active = heading_substr in s
            continue
        if not active:
            continue
        m = re.match(r"^(\d+)\.\s+\*\*(.+?)\*\*[：:]\s*(.+)$", s)
        if m:
            items.append({"idx": m.group(1), "title": _clean_cell(m.group(2)), "detail": _clean_cell(m.group(3))})
    return items


def _find_table(tables: dict[str, list[dict[str, str]]], key_substr: str) -> list[dict[str, str]]:
    for h, rows in tables.items():
        if key_substr in h:
            return rows
    return []


def parse_for_docs(repo_root: Path) -> dict[str, Any]:
    """Build structured JSON-serializable payload directly from `docs/*_for_customers.md`."""
    docs_dir = repo_root / "docs"
    gen_p = docs_dir / "inference_cloud_for_customers.md"
    cockpit_p = docs_dir / "smart_cockpit_for_customers.md"
    payload: dict[str, Any] = {
        "schema_version": "1.0",
        "sources": [],
        "general": {"sla_capacity": [], "slo_zero_timeout": [], "generations": [], "sizing_guide": []},
        "cockpit": {"pitfalls": [], "tech_probes": [], "commercial_exams": [], "dual_gen_proofs": []},
    }
    if gen_p.exists():
        payload["sources"].append("docs/inference_cloud_for_customers.md")
        gt = parse_markdown_tables_by_heading(gen_p.read_text(encoding="utf-8"))
        for r in _find_table(gt, "商业 SLA 并发容量速查表"):
            vals = [v for k, v in r.items() if k != "_raw_line"]
            if len(vals) >= 7:
                payload["general"]["sla_capacity"].append({
                    "hw": vals[0], "scene": vals[1], "ctx": vals[2], "sla": vals[3],
                    "users": vals[4], "utps": vals[5], "goodput": vals[6],
                })
        for r in _find_table(gt, "在线 SLO 达标率红线"):
            vals = [v for k, v in r.items() if k != "_raw_line"]
            if len(vals) >= 4:
                payload["general"]["slo_zero_timeout"].append({
                    "scene": vals[0], "baseline": vals[1], "ours": vals[2], "badge": vals[3],
                })
        for r in _find_table(gt, "架构代际升级对比"):
            vals = [v for k, v in r.items() if k != "_raw_line"]
            if len(vals) >= 5:
                payload["general"]["generations"].append({
                    "dim": vals[0], "v34": vals[1], "v35_tr": vals[2], "nextgen": vals[3], "gain": vals[4],
                })
        for r in _find_table(gt, "按业务特征精准选型"):
            vals = [v for k, v in r.items() if k != "_raw_line"]
            if len(vals) >= 3:
                payload["general"]["sizing_guide"].append({
                    "profile": vals[0], "topo": vals[1],
                    "ds": _extract_ds_id(r.get("_raw_line", "")), "ref": vals[2],
                })

    if cockpit_p.exists():
        payload["sources"].append("docs/smart_cockpit_for_customers.md")
        ct_txt = cockpit_p.read_text(encoding="utf-8")
        ct = parse_markdown_tables_by_heading(ct_txt)
        payload["cockpit"]["pitfalls"] = parse_numbered_items_under(ct_txt, "最容易踩的")
        for r in _find_table(ct, "技术 Bench"):
            vals = [v for k, v in r.items() if k != "_raw_line"]
            if len(vals) >= 4:
                payload["cockpit"]["tech_probes"].append({
                    "id": vals[0], "subsystem": vals[1], "method": vals[2], "guides": vals[3],
                })
        for r in _find_table(ct, "商业 Bench"):
            vals = [v for k, v in r.items() if k != "_raw_line"]
            if len(vals) >= 4:
                payload["cockpit"]["commercial_exams"].append({
                    "id": vals[0], "scenario": vals[1], "mix": vals[2], "sla": vals[3],
                })
        for r in _find_table(ct, "双代昇腾真机实证"):
            vals = [v for k, v in r.items() if k != "_raw_line"]
            if len(vals) >= 4:
                payload["cockpit"]["dual_gen_proofs"].append({
                    "dim": vals[0], "a3": vals[1], "a5": vals[2], "insight": vals[3],
                })
    return payload


def export_for_docs_js(repo_root: Path, out_path: Path | None = None) -> Path:
    """Compile `docs/*_for_customers.md` into `docs/for_docs_data.js` for the Live Console."""
    data = parse_for_docs(repo_root)
    target = out_path or (repo_root / "docs" / "for_docs_data.js")
    target.parent.mkdir(parents=True, exist_ok=True)
    js_body = (
        "// Auto-generated from docs/*_for_customers.md by infer_rsi.graph_lifecycle.for_docs_parser.\n"
        "// Single Source of Truth: edit the Markdown `《For》` docs and re-export; never hand-edit this file.\n"
        "window.FOR_DOCS_DATA = "
        + json.dumps(data, ensure_ascii=False, indent=2)
        + ";\n"
    )
    target.write_text(js_body, encoding="utf-8")
    return target
