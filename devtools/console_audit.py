# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Mechanical Self-Audit Gate preventing rot in the All-in-One Live Console.

Enforces 5 deterministic invariants wired straight into `python3 -m devtools anti-rot`:
  C1. Catalog <-> Expected-Outcome 100% parity (zero orphan or missing bench targets).
  C2. Dataset anchor integrity (`points` & `sizing_guide` -> `dataset_cards` D1..D8).
  C3. Executive UI hygiene (zero `<canvas>`, zero raw CLI hints, inline SVG, self-healing
      `AbortController`, `M tok/MW`, hover popover, `通用在线业务流量（实时自感知）`,
      R&D Tab 4 isolated behind `tech-only`, and valid JS via `node --check`).
  C4. Sanitization & confidentiality boundary (zero private-KB identifiers, IPs, or local paths).
  C5. Modular anti-bloat cap (each console module stays bounded; checked-in export stays fresh).
  C6. Static HTML integrity for every checked-in `docs/**/*.html`: balanced `<script>` tags and
      `node --check` on each inline script block (catches the classic "fragment with its own
      `<script>` opener injected into an existing block" rot that silently kills all page JS).
"""
from __future__ import annotations

from pathlib import Path
import re
import shutil
import subprocess
import tempfile
from typing import Any

from infer_rsi.bench.active_workload import BENCH_EXPECTED_EFFECTS
from infer_rsi.bench.catalog import BENCH_CATALOG
from infer_rsi.graph_lifecycle.console_overview_data import (
    build_console_overview_payload,
)
from infer_rsi.graph_lifecycle.live_demo_dashboard import (
    render_live_dashboard_html,
)

_CONSOLE_MODULES: tuple[tuple[str, int], ...] = (
    ("infer_rsi/bench/active_workload.py", 350),
    ("infer_rsi/graph_lifecycle/console_overview_data.py", 350),
    ("infer_rsi/graph_lifecycle/live_demo_dashboard_tabs.py", 450),
    ("infer_rsi/graph_lifecycle/live_demo_dashboard.py", 750),
)
_PRIVATE_KB_TOKEN = "op" + "-" + "wiki"
_PRIV_IP_RE = re.compile(r"\b(?:10\.\d{1,3}|192\.168|172\.(?:1[6-9]|2\d|3[01]))\.\d{1,3}\.\d{1,3}\b")
_LOCAL_HOME_RE = re.compile(r"/(?:Users|home)/[A-Za-z0-9_.-]+/")


def _err(code: str, target: str, msg: str) -> dict[str, Any]:
    return {"severity": "error", "code": code, "file": target, "message": msg}


def audit_console_anti_rot(repo_root: Path) -> list[dict[str, Any]]:
    """Run all 5 mechanical self-audit checks on the All-in-One Console & exported HTML."""
    issues: list[dict[str, Any]] = []

    # C1: 100% Catalog <-> Expected-Outcome parity
    cat_ids = {b.bench_id for b in BENCH_CATALOG}
    exp_ids = set(BENCH_EXPECTED_EFFECTS.keys())
    for mid in sorted(cat_ids - exp_ids):
        issues.append(_err("CONSOLE_BENCH_EXPECTED_GAP", "active_workload.py", f"Missing expected outcome for bench_id={mid!r}"))
    for oid in sorted(exp_ids - cat_ids):
        issues.append(_err("CONSOLE_BENCH_EXPECTED_ORPHAN", "active_workload.py", f"Orphan expected outcome for unknown bench_id={oid!r}"))

    # C2: Dataset anchor integrity
    ov = build_console_overview_payload()
    card_ids = {c["id"] for c in ov.get("dataset_cards", [])}
    for pt in ov.get("points", []):
        if pt.get("ds") not in card_ids:
            issues.append(_err("CONSOLE_DATASET_ANCHOR_BROKEN", "console_overview_data.py", f"Point references unknown dataset {pt.get('ds')!r}"))
    for sg in ov.get("sizing_guide", []):
        if sg.get("ds") not in card_ids:
            issues.append(_err("CONSOLE_DATASET_ANCHOR_BROKEN", "console_overview_data.py", f"Sizing row references unknown dataset {sg.get('ds')!r}"))

    # C3: Executive UI hygiene & JS syntax check
    html = render_live_dashboard_html(live=False)
    for forbidden, code in (("<canvas", "CONSOLE_LEGACY_CANVAS"), ("运行 infer-rsi ops", "CONSOLE_RAW_CLI_HINT")):
        if forbidden in html:
            issues.append(_err(code, "live_demo_dashboard.py", f"Forbidden pattern {forbidden!r} found in rendered console HTML"))
    required = (
        "M tok/MW",
        "AbortController",
        "visibilitychange",
        "showDsPop",
        "jumpToDataset",
        "通用在线业务流量（实时自感知）",
        'id="nt-rd" class="tech-only"',
        "tab-rd",
    )
    for marker in required:
        if marker not in html:
            issues.append(_err("CONSOLE_REQUIRED_MARKER_MISSING", "live_demo_dashboard.py", f"Missing required marker {marker!r}"))

    m = re.search(r"<script>(.*)</script>", html, re.S)
    if not m:
        issues.append(_err("CONSOLE_MISSING_SCRIPT", "live_demo_dashboard.py", "No <script> block in rendered HTML"))
    elif shutil.which("node"):
        with tempfile.TemporaryDirectory() as td:
            js_p = Path(td) / "console.js"
            js_p.write_text(m.group(1), encoding="utf-8")
            cp = subprocess.run(["node", "--check", str(js_p)], capture_output=True, text=True)
            if cp.returncode != 0:
                issues.append(_err("CONSOLE_JS_SYNTAX_ERROR", "live_demo_dashboard.py", cp.stderr.strip()[:240]))

    # C4: Confidentiality & sanitization on rendered HTML + exported artifact
    export_rel = "docs/live_console.html"
    export_p = repo_root / export_rel
    scan_targets = [("rendered_html", html)]
    if export_p.exists():
        exp_txt = export_p.read_text(encoding="utf-8", errors="ignore")
        scan_targets.append((export_rel, exp_txt))
        for marker in ('id="nt-rd" class="tech-only"', "showDsPop", "通用在线业务流量（实时自感知）"):
            if marker not in exp_txt:
                issues.append(_err("CONSOLE_EXPORT_STALE", export_rel, f"Exported HTML missing {marker!r}; re-run `infer-rsi elastic dashboard --export-html docs/live_console.html`"))
    for name, txt in scan_targets:
        if _PRIVATE_KB_TOKEN in txt.lower():
            issues.append(_err("CONSOLE_PRIVATE_KB_LEAK", name, "Private internal KB identifier leaked into public console"))
        if _PRIV_IP_RE.search(txt):
            issues.append(_err("CONSOLE_PRIVATE_IP_LEAK", name, "Private IP literal leaked into console HTML"))
        if _LOCAL_HOME_RE.search(txt):
            issues.append(_err("CONSOLE_LOCAL_PATH_LEAK", name, "Local host home path leaked into console HTML"))

    # C5: Modular anti-bloat line caps
    for rel, max_lines in _CONSOLE_MODULES:
        p = repo_root / rel
        if p.exists():
            n_lines = len(p.read_text(encoding="utf-8").splitlines())
            if n_lines > max_lines:
                issues.append(_err("CONSOLE_MODULE_BLOAT", rel, f"{n_lines} lines exceeds modular cap {max_lines}; split data/view cleanly"))

    # C6: Static HTML integrity for checked-in docs (script balance + inline JS syntax)
    issues.extend(audit_static_html_integrity(repo_root))
    return issues


_INLINE_SCRIPT_RE = re.compile(r"<script(?![^>]*\bsrc=)[^>]*>(.*?)</script>", re.S)
_SCRIPT_OPEN_RE = re.compile(r"<script\b", re.I)
_SCRIPT_CLOSE_RE = re.compile(r"</script\s*>", re.I)
_HTML_SKIP_DIRS = frozenset({"node_modules", ".git", "__pycache__", ".local_private"})


def audit_static_html_integrity(repo_root: Path) -> list[dict[str, Any]]:
    """C6: every checked-in HTML must have balanced <script> tags and syntactically valid inline JS."""
    docs_dir = repo_root / "docs"
    if not docs_dir.is_dir():
        return []
    issues: list[dict[str, Any]] = []
    have_node = bool(shutil.which("node"))
    for html_p in sorted(docs_dir.rglob("*.html")):
        if any(part in _HTML_SKIP_DIRS for part in html_p.parts):
            continue
        rel = str(html_p.relative_to(repo_root))
        text = html_p.read_text(encoding="utf-8", errors="ignore")
        n_open = len(_SCRIPT_OPEN_RE.findall(text))
        n_close = len(_SCRIPT_CLOSE_RE.findall(text))
        if n_open != n_close:
            issues.append(
                _err(
                    "HTML_SCRIPT_TAG_UNBALANCED",
                    rel,
                    f"{n_open} <script> opener(s) vs {n_close} </script> closer(s); "
                    "an unclosed block swallows following markup and breaks all page JS",
                )
            )
            continue
        blocks = _INLINE_SCRIPT_RE.findall(text)
        if not blocks or not have_node:
            continue
        with tempfile.TemporaryDirectory() as td:
            for idx, body in enumerate(blocks):
                js_p = Path(td) / f"block_{idx}.js"
                js_p.write_text(body, encoding="utf-8")
                cp = subprocess.run(["node", "--check", str(js_p)], capture_output=True, text=True)
                if cp.returncode != 0:
                    issues.append(
                        _err(
                            "HTML_INLINE_JS_SYNTAX_ERROR",
                            rel,
                            f"inline script block #{idx}: {cp.stderr.strip()[:240]}",
                        )
                    )
    return issues
