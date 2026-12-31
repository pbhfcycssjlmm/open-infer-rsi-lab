#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Official Ops Tool (`source_hotspot_locator`): Python AST source hotspot locator.

Given one or more Python source trees and operator names (e.g. `ArgSort`,
`MoeTokenUnpermute`, `aclrtMemcpyAsync`) and/or a serving subsystem tag,
locates Top-K exact `file:line` definitions/callsites, enclosing class/function
names, and associated environment/config feature switches using Python stdlib
`ast` + regex only (zero third-party dependencies, zero model hardcoding).
"""
from __future__ import annotations

import argparse
import ast
import json
import os
from pathlib import Path
import re
from typing import Any, Iterable

SUBSYSTEM_HINTS: dict[str, tuple[str, ...]] = {
    "runner": ("runner", "worker", "model_runner", "input_batch", "scheduler", "async_sched"),
    "spec_decode": ("spec_decode", "speculative", "eagle", "mtp", "draft", "rejection", "proposer"),
    "multimodal": ("multimodal", "vision", "vit", "image", "video", "mrope", "mm_"),
    "attention": ("attention", "attn", "flash", "paged", "kv_cache", "linear_attn", "mla", "gqa"),
    "moe": ("moe", "fused_moe", "expert", "router", "gating", "topk", "permute", "unpermute"),
    "graph": ("graph", "aclgraph", "cudagraph", "capture", "piecewise", "full_decode"),
    "compilation": ("compil", "inductor", "dynamo", "fx", "pass", "fusion", "triton", "torchair"),
    "loader": ("loader", "weight", "checkpoint", "quant", "sharded", "safetensor"),
}

VALID_SUBSYSTEMS: tuple[str, ...] = tuple(SUBSYSTEM_HINTS.keys())

_SKIP_DIRS: frozenset[str] = frozenset({
    "__pycache__", ".git", ".hg", ".svn", ".venv", "venv", "build", "dist", ".mypy_cache", ".pytest_cache",
})

_VENDOR_PREFIXES: tuple[str, ...] = (
    "torch_npu_", "npu_", "aclnn_", "aclnn", "aclrt_", "aclrt", "acl_", "aten_", "c10_", "vllm_",
)

_ENV_REGEX = re.compile(
    r"""(?:os\.environ(?:\.get)?\s*[\[\(]\s*['"]([A-Z][A-Z0-9_]{2,})['"]|"""
    r"""os\.getenv\s*\(\s*['"]([A-Z][A-Z0-9_]{2,})['"]|"""
    r"""\benvs\.([A-Z][A-Z0-9_]{2,})\b)"""
)
_CFG_DICT_REGEX = re.compile(
    r"""\b(?:additional_config|compilation_config|speculative_config|model_config|cache_config|"""
    r"""scheduler_config|parallel_config|vllm_config)\s*(?:\.\s*get\s*\(\s*['"]([a-zA-Z0-9_]+)['"]|\[\s*['"]([a-zA-Z0-9_]+)['"]\s*\])"""
)
_CFG_ATTR_REGEX = re.compile(
    r"""\b(?:additional_config|compilation_config|speculative_config|model_config|cache_config|"""
    r"""scheduler_config|parallel_config|vllm_config)\.\s*([a-zA-Z0-9_]+)"""
)
_CFG_CONTAINER_NAMES: frozenset[str] = frozenset({
    "get", "keys", "items", "values",
    "additional_config", "compilation_config", "speculative_config",
    "model_config", "cache_config", "scheduler_config", "parallel_config",
})


def camel_to_snake(name: str) -> str:
    """Convert CamelCase / MixedCase identifier to snake_case."""
    s1 = re.sub(r"([A-Z]+)([A-Z][a-z])", r"\1_\2", name)
    s2 = re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", s1)
    s3 = re.sub(r"[^a-zA-Z0-9]+", "_", s2)
    return re.sub(r"_+", "_", s3).strip("_").lower()


def snake_to_camel(name: str) -> str:
    """Convert snake_case identifier to CamelCase."""
    parts = [p for p in re.split(r"[^a-zA-Z0-9]+", name) if p]
    return "".join(p[:1].upper() + p[1:] for p in parts)


def expand_op_variants(op_name: str) -> list[str]:
    """Expand an operator name into deduplicated CamelCase / snake_case / stem variants.

    Returns ordered variants from most specific to broader stems.
    """
    raw = op_name.strip()
    if not raw:
        return []
    seen: list[str] = []

    def _add(tok: str) -> None:
        t = tok.strip()
        if len(t) >= 3 and t not in seen:
            seen.append(t)

    _add(raw)
    snake = camel_to_snake(raw)
    _add(snake)
    camel = snake_to_camel(snake)
    _add(camel)
    compact = snake.replace("_", "")
    _add(compact)

    # Strip common runtime/vendor prefixes to catch Python wrappers (e.g. aclrtMemcpyAsync -> memcpy_async)
    low_raw = raw.lower()
    for pfx in _VENDOR_PREFIXES:
        if low_raw.startswith(pfx) and len(raw) - len(pfx) >= 4:
            stem = raw[len(pfx):].lstrip("_")
            _add(stem)
            stem_snake = camel_to_snake(stem)
            _add(stem_snake)
            _add(snake_to_camel(stem_snake))
            _add(stem_snake.replace("_", ""))

    # Trailing 2-token suffix for compound ops (e.g. moe_token_unpermute -> token_unpermute)
    parts = [p for p in snake.split("_") if p]
    if len(parts) >= 3:
        tail2 = "_".join(parts[-2:])
        if len(tail2) >= 6:
            _add(tail2)
            _add(snake_to_camel(tail2))
    return seen


def _iter_python_files(roots: Iterable[str | Path]) -> list[tuple[Path, Path]]:
    """Yield sorted (root, file_path) tuples for all `.py` files under `roots`."""
    results: list[tuple[Path, Path]] = []
    seen_real: set[Path] = set()
    for r in roots:
        root = Path(r)
        if root.is_file() and root.suffix == ".py":
            real = root.resolve()
            if real not in seen_real:
                seen_real.add(real)
                results.append((root.parent, root))
            continue
        if not root.is_dir():
            continue
        for item in sorted(root.rglob("*.py")):
            if any(part in _SKIP_DIRS for part in item.relative_to(root).parts):
                continue
            if item.is_file():
                real = item.resolve()
                if real not in seen_real:
                    seen_real.add(real)
                    results.append((root, item))
    return results


def _subsystem_match_score(rel_posix: str, subsystem: str) -> int:
    if not subsystem:
        return 0
    hints = SUBSYSTEM_HINTS.get(subsystem.lower(), ())
    low = rel_posix.lower()
    return sum(1 for h in hints if h in low)

def _extract_switches_from_lines(lines: list[str], start_line: int, end_line: int) -> tuple[list[str], list[str]]:
    """Extract env vars and config switch keys within a 1-indexed inclusive line range."""
    chunk = "\n".join(lines[max(0, start_line - 1): min(len(lines), end_line)])
    envs: set[str] = set()
    cfgs: set[str] = set()
    for m in _ENV_REGEX.finditer(chunk):
        val = m.group(1) or m.group(2) or m.group(3)
        if val:
            envs.add(val)
    for m in _CFG_DICT_REGEX.finditer(chunk):
        val = m.group(1) or m.group(2)
        if val and val not in _CFG_CONTAINER_NAMES:
            cfgs.add(val)
    for m in _CFG_ATTR_REGEX.finditer(chunk):
        val = m.group(1)
        if val and val not in _CFG_CONTAINER_NAMES:
            cfgs.add(val)
    return sorted(envs), sorted(cfgs)


def _node_callee_name(node: ast.AST) -> str:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        base = _node_callee_name(node.value)
        return f"{base}.{node.attr}" if base else node.attr
    return ""


def _match_variants(text: str, op_variant_map: list[tuple[str, list[str]]]) -> tuple[str, str, int] | None:
    """Return `(op_name, matched_variant, match_weight)` if `text` matches any variant."""
    low = text.lower()
    best: tuple[str, str, int] | None = None
    for op_name, variants in op_variant_map:
        for idx, v in enumerate(variants):
            vl = v.lower()
            if vl in low:
                # Exact word/symbol match beats substring; earlier variants beat stems
                exact = bool(re.search(rf"(?<![a-zA-Z0-9_]){re.escape(vl)}(?![a-zA-Z0-9_])", low))
                weight = (40 if idx < 3 else 20) + (25 if exact else 5)
                if best is None or weight > best[2]:
                    best = (op_name, v, weight)
    return best


class _HotspotVisitor(ast.NodeVisitor):
    """AST visitor tracking enclosing class/function scopes and matching op definitions/calls."""

    def __init__(
        self,
        *,
        lines: list[str],
        op_variant_map: list[tuple[str, list[str]]],
    ) -> None:
        self.lines = lines
        self.op_variant_map = op_variant_map
        self.scope_stack: list[tuple[str, int, int]] = []
        self.hits: list[dict[str, Any]] = []

    def _current_scope(self) -> tuple[str, int, int]:
        if not self.scope_stack:
            return ("<module>", 1, len(self.lines))
        symbol = ".".join(s[0] for s in self.scope_stack)
        _, s_line, e_line = self.scope_stack[-1]
        return (symbol, s_line, e_line)

    def _record(
        self,
        *,
        line: int,
        kind: str,
        kind_bonus: int,
        match: tuple[str, str, int],
        symbol_override: str | None = None,
    ) -> None:
        sym, s_line, e_line = self._current_scope()
        if symbol_override:
            sym = symbol_override
        envs, cfgs = _extract_switches_from_lines(self.lines, s_line, e_line)
        snippet = self.lines[line - 1].strip()[:140] if 1 <= line <= len(self.lines) else ""
        self.hits.append({
            "line": line,
            "symbol": sym,
            "kind": kind,
            "matched_op": match[0],
            "matched_variant": match[1],
            "score": match[2] + kind_bonus,
            "snippet": snippet,
            "local_env_switches": envs,
            "local_config_switches": cfgs,
        })

    def _visit_scoped(self, node: ast.ClassDef | ast.FunctionDef | ast.AsyncFunctionDef, kind: str) -> None:
        s_line = int(getattr(node, "lineno", 1))
        e_line = int(getattr(node, "end_lineno", s_line))
        self.scope_stack.append((node.name, s_line, e_line))
        if self.op_variant_map:
            m = _match_variants(node.name, self.op_variant_map)
            if m:
                self._record(line=s_line, kind=kind, kind_bonus=45, match=m)
        self.generic_visit(node)
        self.scope_stack.pop()

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        self._visit_scoped(node, "class_def")

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        self._visit_scoped(node, "function_def")

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
        self._visit_scoped(node, "function_def")

    def visit_Call(self, node: ast.Call) -> None:
        if self.op_variant_map:
            callee = _node_callee_name(node.func)
            if callee:
                m = _match_variants(callee, self.op_variant_map)
                if m:
                    self._record(line=int(getattr(node, "lineno", 1)), kind="call", kind_bonus=35, match=m)
            for arg in list(node.args) + [kw.value for kw in node.keywords]:
                if isinstance(arg, ast.Constant) and isinstance(arg.value, str) and len(arg.value) <= 120:
                    m = _match_variants(arg.value, self.op_variant_map)
                    if m:
                        self._record(line=int(getattr(arg, "lineno", getattr(node, "lineno", 1))), kind="call_arg_str", kind_bonus=25, match=m)
        self.generic_visit(node)

    def visit_Attribute(self, node: ast.Attribute) -> None:
        if self.op_variant_map:
            m = _match_variants(node.attr, self.op_variant_map)
            if m:
                self._record(line=int(getattr(node, "lineno", 1)), kind="attribute", kind_bonus=20, match=m)
        self.generic_visit(node)


def _scan_file_hotspots(
    root: Path,
    py_file: Path,
    op_variant_map: list[tuple[str, list[str]]],
    subsystem: str,
) -> list[dict[str, Any]]:
    rel_posix = py_file.relative_to(root).as_posix()
    sub_score = _subsystem_match_score(rel_posix, subsystem)
    if subsystem and not op_variant_map and sub_score == 0:
        return []

    try:
        src = py_file.read_text(encoding="utf-8", errors="ignore")
    except OSError:
        return []
    lines = src.splitlines()
    file_envs, file_cfgs = _extract_switches_from_lines(lines, 1, len(lines))

    # Fast reject when op_variant_map is provided and none of the variants appear anywhere in file
    if op_variant_map:
        low_src = src.lower()
        if not any(v.lower() in low_src for _, vs in op_variant_map for v in vs):
            return []

    raw_hits: list[dict[str, Any]] = []
    try:
        tree = ast.parse(src, filename=str(py_file))
    except SyntaxError:
        tree = None

    if tree is not None and op_variant_map:
        visitor = _HotspotVisitor(lines=lines, op_variant_map=op_variant_map)
        visitor.visit(tree)
        raw_hits.extend(visitor.hits)

    # Subsystem-only discovery mode: surface key classes/functions & switches in matching files
    if not op_variant_map and sub_score > 0 and tree is not None:
        for node in ast.iter_child_nodes(tree):
            if isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
                s_line = int(getattr(node, "lineno", 1))
                e_line = int(getattr(node, "end_lineno", s_line))
                l_envs, l_cfgs = _extract_switches_from_lines(lines, s_line, e_line)
                raw_hits.append({
                    "line": s_line,
                    "symbol": node.name,
                    "kind": "class_def" if isinstance(node, ast.ClassDef) else "function_def",
                    "matched_op": f"subsystem:{subsystem}",
                    "matched_variant": subsystem,
                    "score": 20 + sub_score * 15 + len(l_envs) * 5 + len(l_cfgs) * 3,
                    "snippet": lines[s_line - 1].strip()[:140] if 1 <= s_line <= len(lines) else "",
                    "local_env_switches": l_envs,
                    "local_config_switches": l_cfgs,
                })

    # Regex fallback for comments/strings/syntax-unparsed lines if AST missed a matching line
    seen_lines = {h["line"] for h in raw_hits}
    if op_variant_map:
        for idx, text in enumerate(lines, start=1):
            if idx in seen_lines:
                continue
            m = _match_variants(text, op_variant_map)
            if m:
                raw_hits.append({
                    "line": idx,
                    "symbol": "<module>",
                    "kind": "text_match",
                    "matched_op": m[0],
                    "matched_variant": m[1],
                    "score": m[2],
                    "snippet": text.strip()[:140],
                    "local_env_switches": [],
                    "local_config_switches": [],
                })

    out: list[dict[str, Any]] = []
    for h in raw_hits:
        score = int(h["score"]) + sub_score * 12
        if subsystem and op_variant_map and sub_score == 0:
            score = max(1, score - 20)
        merged_envs = sorted(set(h["local_env_switches"]) | set(file_envs))
        merged_cfgs = sorted(set(h["local_config_switches"]) | set(file_cfgs))
        out.append({
            "file": str(py_file),
            "rel_path": rel_posix,
            "location": f"{rel_posix}:{h['line']}",
            "line": int(h["line"]),
            "symbol": h["symbol"],
            "kind": h["kind"],
            "matched_op": h["matched_op"],
            "matched_variant": h["matched_variant"],
            "score": score,
            "snippet": h["snippet"],
            "env_switches": merged_envs,
            "config_switches": merged_cfgs,
            "local_env_switches": h["local_env_switches"],
            "local_config_switches": h["local_config_switches"],
        })
    return out


def locate_hotspots(
    source_roots: Iterable[str | Path],
    *,
    ops: Iterable[str] = (),
    subsystem: str = "",
    top_k: int = 10,
) -> dict[str, Any]:
    """Locate Top-K Python source hotspots matching `ops` and/or `subsystem`."""
    sub = subsystem.strip().lower()
    if sub and sub not in SUBSYSTEM_HINTS:
        raise ValueError(f"Unsupported subsystem '{subsystem}'; expected one of {VALID_SUBSYSTEMS}")

    op_list: list[str] = []
    for raw in ops:
        for tok in str(raw).split(","):
            t = tok.strip()
            if t and t not in op_list:
                op_list.append(t)

    op_variant_map: list[tuple[str, list[str]]] = [
        (op, expand_op_variants(op)) for op in op_list
    ]
    roots = [str(Path(r)) for r in source_roots if str(r).strip()]
    py_files = _iter_python_files(roots)

    all_hits: list[dict[str, Any]] = []
    for root, py_file in py_files:
        all_hits.extend(_scan_file_hotspots(root, py_file, op_variant_map, sub))

    # Deduplicate same file+line keeping highest score
    dedup: dict[tuple[str, int], dict[str, Any]] = {}
    for hit in all_hits:
        key = (hit["file"], hit["line"])
        if key not in dedup or hit["score"] > dedup[key]["score"]:
            dedup[key] = hit

    ranked = sorted(
        dedup.values(),
        key=lambda x: (-x["score"], x["rel_path"], x["line"]),
    )[: max(1, int(top_k))]

    all_env_switches = sorted({e for h in ranked for e in h["env_switches"]})
    all_cfg_switches = sorted({c for h in ranked for c in h["config_switches"]})
    return {
        "ok": True,
        "source_roots": roots,
        "scanned_files": len(py_files),
        "ops": op_list,
        "expanded_variants": {op: vs for op, vs in op_variant_map},
        "subsystem": sub or None,
        "total_matches": len(dedup),
        "top_k": int(top_k),
        "hotspots": ranked,
        "env_switches": all_env_switches,
        "config_switches": all_cfg_switches,
    }


def _format_human_summary(report: dict[str, Any]) -> str:
    lines = [
        f"[SOURCE_HOTSPOT_LOCATOR] scanned={report['scanned_files']} matches={report['total_matches']} "
        f"ops={report['ops']} subsystem={report['subsystem'] or 'any'}",
    ]
    for i, h in enumerate(report["hotspots"], start=1):
        sw = f" envs={h['env_switches']}" if h["env_switches"] else ""
        lines.append(
            f"  {i}. {h['location']} [{h['kind']}] sym={h['symbol']} op={h['matched_op']}({h['matched_variant']}) "
            f"score={h['score']}{sw}\n     {h['snippet']}"
        )
    if report["env_switches"]:
        lines.append(f"  Discovered env switches: {', '.join(report['env_switches'])}")
    if report["config_switches"]:
        lines.append(f"  Discovered config switches: {', '.join(report['config_switches'])}")
    return "\n".join(lines)


def _main_impl(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Python AST source hotspot locator for NPU/GPU operators and subsystems.")
    ap.add_argument("positional_roots", nargs="*", help="Optional positional source directories (alias for --source-root)")
    ap.add_argument(
        "--source-root",
        "--root",
        dest="source_root",
        action="append",
        default=[],
        help="Source directory (repeatable or comma-separated; alias: --root)",
    )
    ap.add_argument("--op", action="append", default=[], help="Operator name to locate (repeatable, e.g. ArgSort, MoeTokenUnpermute)")
    ap.add_argument("--subsystem", default="", choices=("",) + VALID_SUBSYSTEMS, help="Optional serving subsystem filter/boost")
    ap.add_argument("--top-k", type=int, default=10, help="Maximum hotspots to return (default 10)")
    ap.add_argument("--json", action="store_true", dest="as_json", help="Emit structured JSON output")
    args = ap.parse_args(argv)

    roots: list[str] = []
    for item in list(args.source_root or []) + list(args.positional_roots or []):
        for part in item.split(","):
            p = part.strip()
            if p:
                roots.append(p)
    if not roots:
        ap.error("Specify at least one source directory via --source-root/--root or positional path")
    if not args.op and not args.subsystem:
        ap.error("Specify at least one of --op or --subsystem")

    report = locate_hotspots(roots, ops=args.op, subsystem=args.subsystem, top_k=args.top_k)
    if args.as_json:
        print(json.dumps(report, ensure_ascii=False, indent=2))
    else:
        print(_format_human_summary(report))
    return 0


def main(argv: list[str] | None = None) -> int:
    if os.environ.get("INFER_RSI_PROFILE_LOG", "").strip().lower() not in {"0", "off", "false", "none"}:
        try:
            from infer_rsi.ops.tool_kb_profiler import profile_cli_main
            return profile_cli_main("source_hotspot_locator", _main_impl, argv)
        except ImportError:
            pass
    return _main_impl(argv)


if __name__ == "__main__":
    raise SystemExit(main())
