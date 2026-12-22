# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""Deterministic documentation sync & anti-drift pipeline (zero-IQ-required)."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any

BEGIN_MARKER = "<!-- BEGIN_AUTO_GENERATED_ERROR_CATALOG -->"
END_MARKER = "<!-- END_AUTO_GENERATED_ERROR_CATALOG -->"
CODE_RE = re.compile(r"MALLM-(?:CODE:)?(E\d{3})")

DEFAULT_CODE_GLOBS: tuple[str, ...] = (
    "tools/mm_bench/*.py",
    "ascend_vllm/devtools/**/*.py",
    "ascend_vllm/patch/platform/patch_mm_opt/*.py",
    "docs/source/scripts/models/qwen4-35b-a3b/a3/w4a8/run_pd.sh",
)

_SKIP_FILES = frozenset({"sync_ops_docs.py", "docs_sync.py"})


def resolve_repo_root(start: Path | None = None) -> Path:
    here = (start or Path(__file__)).resolve()
    for anc in (here, *here.parents):
        if (anc / "tools" / "mm_bench").is_dir() and (anc / "ascend_vllm").is_dir():
            return anc
    return here.parents[3] if len(here.parents) > 3 else here.parent


def load_catalog(repo_root: Path) -> dict[str, Any]:
    cat_path = repo_root / "tools" / "mm_bench" / "data" / "error_code_catalog.json"
    return json.loads(cat_path.read_text(encoding="utf-8"))


def render_error_catalog_md(catalog: dict[str, Any]) -> str:
    """Deterministically render the 1-to-1 MALLM-E001..E00N manual sections."""
    lines: list[str] = [
        BEGIN_MARKER,
        "> 以下索引表由 [`tools/mm_bench/data/error_code_catalog.json`](../../../tools/mm_bench/data/error_code_catalog.json) 通过 `python3 tools/mm_bench/sync_ops_docs.py --generate` 自动生成，严禁手工改写本区块。",
        "",
    ]
    for item in catalog.get("entries") or []:
        code = str(item["code"])
        anchor = str(item["anchor"])
        lines.extend([
            f'<a id="{anchor}"></a>',
            f"### `{code}`：{item['title']}",
            f"- **日志特征**：{item['log_patterns']}。",
            f"- **物理根因**：{item['root_cause']}",
            f"- **修复与放行**：{item['fix']}",
            f"- **一键复验**：`{item['verify_cmd']}`",
            "",
        ])
    lines.append(END_MARKER)
    return "\n".join(lines)


def apply_rendered_catalog(manual_text: str, rendered_block: str) -> str:
    if BEGIN_MARKER in manual_text and END_MARKER in manual_text:
        pattern = re.compile(
            re.escape(BEGIN_MARKER) + r".*?" + re.escape(END_MARKER),
            flags=re.DOTALL,
        )
        return pattern.sub(lambda _m: rendered_block, manual_text, count=1)
    hdr = "## 三、错误码与日志埋点 1-to-1 索引表"
    idx = manual_text.find(hdr)
    if idx != -1:
        end_hdr = manual_text.find("\n", idx)
        prefix = manual_text[: end_hdr + 1] if end_hdr != -1 else manual_text + "\n"
        return prefix + "\n" + rendered_block + "\n"
    return manual_text.rstrip() + "\n\n" + rendered_block + "\n"


def scan_code_error_codes(repo_root: Path, globs: tuple[str, ...] = DEFAULT_CODE_GLOBS) -> dict[str, list[str]]:
    """Return {MALLM-E00X: [relative_paths...]} for all codes emitted in code/scripts."""
    found: dict[str, set[str]] = {}
    for pattern in globs:
        for p in sorted(repo_root.glob(pattern)):
            if not p.is_file() or p.name in _SKIP_FILES:
                continue
            txt = p.read_text(encoding="utf-8", errors="ignore")
            rel = str(p.relative_to(repo_root))
            for m in CODE_RE.finditer(txt):
                code = f"MALLM-{m.group(1)}"
                found.setdefault(code, set()).add(rel)
    return {k: sorted(v) for k, v in sorted(found.items())}


_CUSTOMER_FORBIDDEN_META: tuple[str, ...] = (
    "销售基因",
    "面子",
    "里子",
    "明牌",
    "内部预研",
    "intel_digest",
)
_CUSTOMER_FORBIDDEN_HEADING_RE = re.compile(r"^#{1,4}\s+.*dmtp-cf", re.IGNORECASE | re.MULTILINE)
_REF_LINK_RE = re.compile(r"references/([A-Za-z0-9_.\-]+\.md)")


def check_philosophy_and_references(dev_guide: Path) -> list[dict[str, str]]:
    """Mechanically enforce PHILOSOPHY.md §8: audience isolation, matrix, and references/ integrity."""
    issues: list[dict[str, str]] = []
    cust_p = dev_guide / "inference_cloud_for_customers.md"
    dev_p = dev_guide / "inference_delivery_for_developers.md"
    hub_p = dev_guide / "inference_delivery_overview_for_human.md"
    refs_dir = dev_guide / "references"

    if cust_p.is_file():
        ctxt = cust_p.read_text(encoding="utf-8")
        leaked = [w for w in _CUSTOMER_FORBIDDEN_META if w in ctxt]
        if leaked or _CUSTOMER_FORBIDDEN_HEADING_RE.search(ctxt):
            detail_bits = list(leaked)
            if _CUSTOMER_FORBIDDEN_HEADING_RE.search(ctxt):
                detail_bits.append("heading:dmtp-cf")
            issues.append({
                "check": "CUSTOMER_INTERNAL_META_LEAK",
                "detail": f"{cust_p.name} leaks internal construction meta-talk or non-customer track: {detail_bits}",
                "fix": "Move internal methodology to infer-rsi-lab/PHILOSOPHY.md and exploratory tracks to references/",
            })
        if (
            ("四层" not in ctxt and "L1" not in ctxt)
            or (
                "qwen4_inferencex_standalone.html" not in ctxt
                and "live_elastic_demo_dashboard.html" not in ctxt
            )
        ):
            issues.append({
                "check": "CUSTOMER_MISSING_MATRIX_OR_DASHBOARD",
                "detail": f"{cust_p.name} must include the 4-layer interlocking PR matrix and Beyond InferenceX link",
                "fix": "Restore §4 interlocking matrix and qwen4_inferencex_standalone.html link in For Customers doc",
            })

    cited_refs: set[str] = set()
    for p in (cust_p, dev_p, hub_p):
        if not p.is_file():
            continue
        txt = p.read_text(encoding="utf-8")
        for ref_name in _REF_LINK_RE.findall(txt):
            cited_refs.add(ref_name)
            if not (refs_dir / ref_name).is_file():
                issues.append({
                    "check": "BROKEN_REFERENCE_LINK",
                    "detail": f"{p.name} cites missing technical pillar references/{ref_name}",
                    "fix": f"Create docs/source/developer_guide/references/{ref_name} or fix the link in {p.name}",
                })

    if refs_dir.is_dir():
        for ref_file in sorted(refs_dir.glob("*.md")):
            if ref_file.name not in cited_refs:
                issues.append({
                    "check": "ORPHAN_REFERENCE_DOC",
                    "detail": f"references/{ref_file.name} is not cited by For Customers, For Developers, or Hub",
                    "fix": f"Cite references/{ref_file.name} from the appropriate front-door doc or archive it",
                })
    return issues


def check_docs_pipeline(repo_root: Path) -> dict[str, Any]:
    """Run all deterministic SSOT & anti-drift checks; zero model IQ required."""
    catalog = load_catalog(repo_root)
    cat_codes = {str(e["code"]) for e in (catalog.get("entries") or [])}
    issues: list[dict[str, str]] = []

    code_hits = scan_code_error_codes(repo_root)
    for code, files in code_hits.items():
        if code not in cat_codes:
            issues.append({
                "check": "UNDOCUMENTED_ERROR_CODE",
                "detail": f"{code} emitted in {files} is missing from tools/mm_bench/data/error_code_catalog.json",
                "fix": f"Add {code} to tools/mm_bench/data/error_code_catalog.json and run: python3 tools/mm_bench/sync_ops_docs.py --generate",
            })

    manual_rel = str(catalog.get("manual_path", "docs/source/developer_guide/qwen4/qwen4_ops_troubleshoot_manual.md"))
    manual_p = repo_root / manual_rel
    if not manual_p.is_file():
        issues.append({
            "check": "MANUAL_MISSING",
            "detail": f"{manual_rel} not found",
            "fix": "Run: python3 tools/mm_bench/sync_ops_docs.py --generate",
        })
    else:
        cur_txt = manual_p.read_text(encoding="utf-8")
        expected_txt = apply_rendered_catalog(cur_txt, render_error_catalog_md(catalog))
        if cur_txt != expected_txt:
            issues.append({
                "check": "STALE_OPS_MANUAL",
                "detail": f"{manual_rel} is out of sync with tools/mm_bench/data/error_code_catalog.json",
                "fix": "Run: python3 tools/mm_bench/sync_ops_docs.py --generate",
            })

    bundle_sh = repo_root / "tools" / "mm_bench" / "build_release_bundle.sh"
    if bundle_sh.is_file():
        btxt = bundle_sh.read_text(encoding="utf-8")
        for req in ("qwen4_ops_troubleshoot_manual.md", "env_fingerprint.py", "RELEASE_FINGERPRINT_SEAL.json"):
            if req not in btxt:
                issues.append({
                    "check": "BUNDLE_MISSING_ARTIFACT",
                    "detail": f"build_release_bundle.sh does not bundle {req}",
                    "fix": f"Add {req} to tools/mm_bench/build_release_bundle.sh",
                })

    dev_guide = repo_root / "docs" / "source" / "developer_guide"
    if not dev_guide.is_dir():
        dev_guide = repo_root / "docs"
    qwen4_docs = dev_guide / "qwen4"
    ledger_p = qwen4_docs / "qwen4_benchmark_ledger.json"
    human_p = dev_guide / "inference_delivery_overview_for_human.md"
    agent_p = dev_guide / "inference_delivery_runbook_for_agent.md"
    if ledger_p.is_file() and human_p.is_file() and agent_p.is_file():
        ledger = json.loads(ledger_p.read_text(encoding="utf-8"))
        soak_entry = next(
            (e for e in ledger.get("entries", []) if e.get("entry_id") == "20261219_G0_320vcpu_crown_v23p1_soak_9999_certified"),
            None,
        )
        if soak_entry:
            tte = str(soak_entry["metrics"]["host_rss_tte_upper95_hours"])
            check_docs = [("For Human Hub", human_p), ("For Agent", agent_p)]
            for lbl, fname in (
                ("For Customers", "inference_cloud_for_customers.md"),
                ("For Developers", "inference_delivery_for_developers.md"),
            ):
                p = dev_guide / fname
                if p.is_file():
                    check_docs.append((lbl, p))
            for label, doc_p in check_docs:
                dtxt = doc_p.read_text(encoding="utf-8")
                if tte not in dtxt or "261.44" not in dtxt or "2169.01" not in dtxt:
                    issues.append({
                        "check": "DUAL_TRACK_SUMMARY_DRIFT",
                        "detail": f"{label} ({doc_p.name}) is missing certified ledger anchors (261.44 / 2169.01 / TTE {tte})",
                        "fix": f"Sync {doc_p.name} with docs/source/developer_guide/qwen4/qwen4_benchmark_ledger.json",
                    })

    issues.extend(check_philosophy_and_references(dev_guide))

    return {
        "verdict": "DOCS_SYNC_OK" if not issues else "DOCS_DRIFT_BLOCKED",
        "ok": len(issues) == 0,
        "catalog_codes": sorted(cat_codes),
        "emitted_code_count": len(code_hits),
        "issues": issues,
    }


def run_docs_sync_cli(argv: list[str] | None = None, *, default_repo_root: Path | None = None) -> int:
    ap = argparse.ArgumentParser(description="Deterministic SSOT docs generator & anti-drift CI checker.")
    ap.add_argument("--repo-root", default=None)
    grp = ap.add_mutually_exclusive_group(required=True)
    grp.add_argument("--generate", action="store_true")
    grp.add_argument("--check", action="store_true")
    args = ap.parse_args(argv)

    root = Path(args.repo_root).resolve() if args.repo_root else (default_repo_root or resolve_repo_root())
    if args.generate:
        catalog = load_catalog(root)
        manual_p = root / str(catalog["manual_path"])
        cur_txt = manual_p.read_text(encoding="utf-8") if manual_p.is_file() else ""
        updated = apply_rendered_catalog(cur_txt, render_error_catalog_md(catalog))
        manual_p.write_text(updated, encoding="utf-8")
        print(f"[MALLM-BEACON:DOCS-GENERATED] synced {len(catalog['entries'])} error codes -> {manual_p}")
        return 0
    rep = check_docs_pipeline(root)
    print(json.dumps(rep, indent=2, ensure_ascii=False))
    return 0 if rep["ok"] else 2
