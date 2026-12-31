# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Mechanical guard for syncing upstream PR review fixes back to downstream repos.

Enforces two layers of defense so upstream PR review fixes never silently drift
from local/downstream branches:
  1. Machine-readable backport manifest auditing (`audit_backport_manifest`):
     - `UPSTREAM_PR_BACKPORT_DRIFT`: upstream PR head SHA moved ahead of local sync.
     - `BACKPORT_MARKER_MISSING`: declared files or AST/regex/substring markers missing.
     - `CROSS_REPO_SYNC_DRIFT`: sibling downstream repos diverged on synced upstream SHA.
     - `BACKPORT_HW_SMOKE_PENDING`: hot-path backport still needs 0-error HW smoke.
  2. Tiered post-backport verification (`verify_backport_target`):
     - L1: marker presence, `py_compile`, `git diff --check`, zero-card UT, sanitization.
     - L2: cross-repo parity check across sibling `sync` targets.
     - L3: automatic hot-path classification & hardware smoke requirement flagging.
"""

from __future__ import annotations

import argparse
import ast
import functools
import json
import os
import py_compile
import re
import shutil
import subprocess
import sys
import urllib.request
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from infer_rsi.ops.hygiene import scan_sanitization

SCHEMA_VERSION = "1.0.0"

HOT_PATH_SEGMENTS: tuple[str, ...] = (
    "worker/",
    "attention/",
    "spec_decode/",
    "device/hardware_profile.py",
    "device/device_op.py",
    "ops/triton/",
    "models/",
    "kv_offload/",
    "qwen4_opt/",
    "patch/platform/patch_mm_opt/",
    "patch/worker/",
)
COLD_PATH_PREFIXES: tuple[str, ...] = (
    "tests/",
    "docs/",
    "release_notes/",
)
VALID_MODES = frozenset({"sync", "na_not_present"})


def _finding(severity: str, code: str, title: str, detail: str) -> dict[str, str]:
    return {"severity": severity, "code": code, "title": title, "detail": detail}


def pr_entry_key(entry: Mapping[str, Any]) -> str:
    return f"{entry.get('repo', '')}#{entry.get('pr_number', '')}"


def _sha_matches(expected: str, actual: str) -> bool:
    exp = (expected or "").strip().lower()
    act = (actual or "").strip().lower()
    if not exp or not act:
        return False
    if exp == act:
        return True
    shorter, longer = (exp, act) if len(exp) <= len(act) else (act, exp)
    return len(shorter) >= 7 and longer.startswith(shorter)


def is_hot_path_files(files: Sequence[str]) -> bool:
    """Return True if any non-test/non-doc file touches a runtime hot path."""
    for raw in files:
        norm = str(raw).replace("\\", "/").lstrip("./")
        if not norm or norm.startswith(COLD_PATH_PREFIXES):
            continue
        if any(seg in norm for seg in HOT_PATH_SEGMENTS):
            return True
    return False


_PY310_SYNTAX_LINE_RE = re.compile(
    r"^\s*(?:match\s+.+:|case\s+.+:|except\*\s+|type\s+[A-Za-z_]\w*\s*=|with\s*\()"
)


@functools.lru_cache(maxsize=4)
def _detect_py310_executable() -> str | None:
    """Locate a local Python 3.10+ interpreter when running under Python < 3.10."""
    for name in ("python3.13", "python3.12", "python3.11", "python3.10"):
        cand = shutil.which(name)
        if not cand:
            continue
        try:
            res = subprocess.run(
                [cand, "-c", "import sys; raise SystemExit(0 if sys.version_info >= (3, 10) else 1)"],
                capture_output=True,
                text=True,
                timeout=5,
                check=False,
            )
            if res.returncode == 0:
                return cand
        except (OSError, subprocess.SubprocessError):
            continue
    return None


def _looks_like_py310_syntax(
    source: str,
    lineno: int | None = None,
    error_msg: str = "",
    *,
    py_version: tuple[int, int] | None = None,
) -> bool:
    """Return True if a SyntaxError on Python < 3.10 is caused by Python 3.10+ syntax."""
    ver = sys.version_info[:2] if py_version is None else py_version
    if ver >= (3, 10):
        return False
    lines = source.splitlines()
    if lineno is None and error_msg:
        m = re.search(r"\bline\s+(\d+)\b", error_msg)
        if m:
            lineno = int(m.group(1))
    check_lines: list[str] = []
    if lineno is not None and 1 <= lineno <= len(lines):
        start = max(0, lineno - 2)
        end = min(len(lines), lineno + 1)
        check_lines.extend(lines[start:end])
    if error_msg:
        check_lines.extend(error_msg.splitlines())
    return any(_PY310_SYNTAX_LINE_RE.search(ln) for ln in check_lines)


def _collect_regex_symbols(source: str) -> set[str]:
    """Fallback regex symbol extractor when Python < 3.10 encounters 3.10+ syntax."""
    symbols: set[str] = set()
    for m in re.finditer(r"^\s*(?:async\s+)?def\s+([A-Za-z_]\w*)\s*\(", source, re.M):
        symbols.add(m.group(1))
    for m in re.finditer(r"^\s*class\s+([A-Za-z_]\w*)\b", source, re.M):
        symbols.add(m.group(1))
    for m in re.finditer(r"^\s*(?:self\.)?([A-Za-z_]\w*)\s*(?::[^=\n]+)?=\s*", source, re.M):
        symbols.add(m.group(1))
    return symbols


def _collect_ast_symbols(source: str, *, py_version: tuple[int, int] | None = None) -> set[str]:
    """Extract top-level and class-level symbol names defined in Python source."""
    symbols: set[str] = set()
    try:
        tree = ast.parse(source)
    except SyntaxError as exc:
        if _looks_like_py310_syntax(source, exc.lineno, str(exc), py_version=py_version):
            return _collect_regex_symbols(source)
        return symbols
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            symbols.add(node.name)
        elif isinstance(node, ast.Assign):
            for tgt in node.targets:
                if isinstance(tgt, ast.Name):
                    symbols.add(tgt.id)
                elif isinstance(tgt, ast.Attribute):
                    symbols.add(tgt.attr)
        elif isinstance(node, ast.AnnAssign):
            if isinstance(node.target, ast.Name):
                symbols.add(node.target.id)
            elif isinstance(node.target, ast.Attribute):
                symbols.add(node.target.attr)
    return symbols


def _compile_python_file(
    fp: Path,
    rel: str,
    *,
    python_executable: str | None = None,
    py_version: tuple[int, int] | None = None,
) -> tuple[str | None, str | None]:
    """Compile a Python file and return ``(compile_error, py310_skip_note)``."""
    ver = sys.version_info[:2] if py_version is None else py_version
    compiler = (python_executable or "").strip() or None
    if compiler is None and ver < (3, 10):
        compiler = _detect_py310_executable()
    if compiler:
        try:
            res = subprocess.run(
                [compiler, "-m", "py_compile", str(fp)],
                capture_output=True,
                text=True,
                timeout=30,
                check=False,
            )
            if res.returncode == 0:
                return None, None
            detail = (res.stderr or res.stdout or f"exit={res.returncode}").strip()
            return f"{rel}: {detail}", None
        except (OSError, subprocess.SubprocessError) as exc:
            return f"{rel}: compiler {compiler!r} failed: {exc}", None
    try:
        py_compile.compile(str(fp), doraise=True)
        return None, None
    except py_compile.PyCompileError as exc:
        lineno = getattr(getattr(exc, "exc_value", None), "lineno", None)
        src = fp.read_text(encoding="utf-8", errors="ignore")
        if _looks_like_py310_syntax(src, lineno, str(exc.msg), py_version=ver):
            return None, f"{rel}: py_compile_skipped_py310 (host Python {ver[0]}.{ver[1]} < 3.10)"
        return f"{rel}: {exc.msg}", None


def _marker_present_in_text(marker: str, text: str, ast_symbols: set[str] | None = None) -> bool:
    if marker.startswith("ast:"):
        sym = marker[4:].strip()
        if not sym:
            return False
        syms = _collect_ast_symbols(text) if ast_symbols is None else ast_symbols
        return sym in syms
    if marker.startswith("re:"):
        pat = marker[3:]
        return bool(re.search(pat, text, re.MULTILINE))
    return marker in text


def check_target_markers(
    repo_root: Path,
    files: Sequence[str],
    required_markers: Sequence[str] | Mapping[str, Sequence[str]],
) -> tuple[list[str], list[str]]:
    """Verify declared files exist and contain all required substring/regex/AST markers.

    Returns ``(missing_files, missing_markers)``.
    """
    missing_files: list[str] = []
    missing_markers: list[str] = []
    loaded: dict[str, str] = {}
    ast_cache: dict[str, set[str]] = {}

    for rel in files:
        norm = str(rel).replace("\\", "/")
        fp = repo_root / norm
        if not fp.is_file():
            missing_files.append(norm)
            continue
        loaded[norm] = fp.read_text(encoding="utf-8", errors="ignore")

    if isinstance(required_markers, Mapping):
        for rel, markers in required_markers.items():
            norm = str(rel).replace("\\", "/")
            if norm not in loaded:
                fp = repo_root / norm
                if not fp.is_file():
                    if norm not in missing_files:
                        missing_files.append(norm)
                    continue
                loaded[norm] = fp.read_text(encoding="utf-8", errors="ignore")
            text = loaded[norm]
            for mk in markers:
                syms = None
                if mk.startswith("ast:"):
                    if norm not in ast_cache:
                        ast_cache[norm] = _collect_ast_symbols(text)
                    syms = ast_cache[norm]
                if not _marker_present_in_text(mk, text, syms):
                    missing_markers.append(f"{norm}:{mk}")
        return missing_files, missing_markers

    combined_texts = list(loaded.items())
    for mk in required_markers:
        found = False
        for norm, text in combined_texts:
            syms = None
            if mk.startswith("ast:"):
                if norm not in ast_cache:
                    ast_cache[norm] = _collect_ast_symbols(text)
                syms = ast_cache[norm]
            if _marker_present_in_text(mk, text, syms):
                found = True
                break
        if not found:
            missing_markers.append(str(mk))
    return missing_files, missing_markers


def load_backport_manifest(manifest_path: str | Path) -> dict[str, Any]:
    """Load and lightly validate a PR backport ledger JSON file."""
    path = Path(manifest_path)
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or not isinstance(data.get("entries"), list):
        raise ValueError(f"Invalid backport manifest schema in {path}: missing 'entries' list")
    return data


def _resolve_repo_root(
    repo_key: str,
    repo_roots: Mapping[str, Path | str] | None,
    manifest_repos: Mapping[str, Any] | None,
    base_dir: Path | None,
) -> Path | None:
    if repo_roots and repo_key in repo_roots:
        return Path(repo_roots[repo_key]).expanduser().resolve()
    if manifest_repos and repo_key in manifest_repos:
        raw = str(manifest_repos[repo_key]).strip()
        if raw:
            p = Path(raw).expanduser()
            if not p.is_absolute() and base_dir is not None:
                p = base_dir / p
            return p.resolve()
    return None


def audit_backport_manifest(
    manifest: str | Path | Mapping[str, Any],
    *,
    repo_roots: Mapping[str, Path | str] | None = None,
    live_head_shas: Mapping[str, str] | None = None,
) -> list[dict[str, str]]:
    """Audit all tracked upstream PRs for backport drift, missing markers, and HW smoke debt."""
    base_dir: Path | None = None
    if isinstance(manifest, (str, Path)):
        mp = Path(manifest)
        if not mp.is_file():
            return []
        base_dir = mp.parent
        try:
            doc = load_backport_manifest(mp)
        except Exception as exc:
            return [_finding("must_fix", "BACKPORT_MANIFEST_INVALID", "Backport manifest parse failed", str(exc))]
    else:
        doc = dict(manifest)

    manifest_repos = doc.get("repos") if isinstance(doc.get("repos"), Mapping) else None
    findings: list[dict[str, str]] = []

    for entry in doc.get("entries") or []:
        if not isinstance(entry, Mapping):
            continue
        pr_key = pr_entry_key(entry)
        upstream_sha = str(
            (live_head_shas or {}).get(pr_key) or entry.get("upstream_head_sha") or ""
        ).strip()
        targets = entry.get("targets") or []
        sync_targets: list[tuple[str, str]] = []

        for tgt in targets:
            if not isinstance(tgt, Mapping):
                continue
            rkey = str(tgt.get("repo_key") or "unknown")
            branch = str(tgt.get("branch") or "")
            mode = str(tgt.get("mode") or "").strip()
            if mode not in VALID_MODES:
                findings.append(_finding(
                    "should_fix",
                    "BACKPORT_INVALID_TARGET",
                    f"{pr_key} -> {rkey}: invalid mode {mode!r}",
                    f"Expected mode in {sorted(VALID_MODES)}.",
                ))
                continue

            if mode == "na_not_present":
                if not str(tgt.get("reason") or "").strip():
                    findings.append(_finding(
                        "should_fix",
                        "BACKPORT_INVALID_TARGET",
                        f"{pr_key} -> {rkey}: na_not_present missing reason",
                        "Targets marked na_not_present must record an objective reason.",
                    ))
                continue

            synced_up = str(tgt.get("synced_upstream_sha") or "").strip()
            synced_loc = str(tgt.get("synced_local_sha") or "").strip()
            sync_targets.append((rkey, synced_up))

            # 1. Upstream HEAD vs synced upstream SHA drift
            if not upstream_sha or not _sha_matches(upstream_sha, synced_up):
                findings.append(_finding(
                    "must_fix",
                    "UPSTREAM_PR_BACKPORT_DRIFT",
                    f"{pr_key} drifted from {rkey}@{branch or '?'}",
                    f"upstream_head_sha={upstream_sha[:12] or 'unset'} != synced_upstream_sha={synced_up[:12] or 'unset'}. "
                    "Backport review fixes and re-run pr_backport_guard verify.",
                ))

            # 2. Physical marker + file guard
            rroot = _resolve_repo_root(rkey, repo_roots, manifest_repos, base_dir)
            files = tgt.get("files") or []
            markers = tgt.get("required_markers") or []
            if rroot is not None and rroot.is_dir():
                miss_f, miss_m = check_target_markers(rroot, files, markers)
                if miss_f or miss_m:
                    parts: list[str] = []
                    if miss_f:
                        parts.append(f"missing files={miss_f}")
                    if miss_m:
                        parts.append(f"missing markers={miss_m}")
                    findings.append(_finding(
                        "must_fix",
                        "BACKPORT_MARKER_MISSING",
                        f"{pr_key} missing required backport markers in {rkey}",
                        "; ".join(parts) + ". Possible false registration or accidental rebase overwrite.",
                    ))

            # 3. Hot-path hardware smoke reminder
            entry_hot = bool(entry.get("hot_path")) or is_hot_path_files(files)
            hw_verified_sha = str(tgt.get("hw_smoke_verified_sha") or "").strip()
            needs_smoke = bool(tgt.get("needs_hw_smoke"))
            if entry_hot and needs_smoke and (not synced_loc or not _sha_matches(synced_loc, hw_verified_sha)):
                findings.append(_finding(
                    "should_fix",
                    "BACKPORT_HW_SMOKE_PENDING",
                    f"{pr_key} hot-path backport in {rkey} awaits 0-err HW smoke",
                    f"synced_local_sha={synced_loc[:12] or 'unset'} (verified={hw_verified_sha[:12] or 'none'}). "
                    "Schedule 1 round of 0-err hardware smoke verification.",
                ))

        # 4. Cross-repo consistency across sibling sync targets
        if len(sync_targets) >= 2:
            anchor_repo, anchor_sha = sync_targets[0]
            diverged = [
                f"{rk}={sh[:12] or 'unset'}"
                for rk, sh in sync_targets[1:]
                if not _sha_matches(anchor_sha, sh)
            ]
            if diverged:
                findings.append(_finding(
                    "should_fix",
                    "CROSS_REPO_SYNC_DRIFT",
                    f"{pr_key} cross-repo sync divergence ({anchor_repo} vs siblings)",
                    f"{anchor_repo}={anchor_sha[:12] or 'unset'} differs from {', '.join(diverged)}.",
                ))
    return findings


def verify_backport_target(
    entry: Mapping[str, Any],
    target: Mapping[str, Any],
    repo_root: str | Path,
    *,
    run_tests: bool = True,
    sibling_targets: Sequence[Mapping[str, Any]] | None = None,
    test_timeout_s: float = 120.0,
    python_executable: str | None = None,
) -> dict[str, Any]:
    """Run tiered L1/L2/L3 verification for a single backport target.

    - L1: file + marker guard, `py_compile`, `git diff --check`, zero-card UT, sanitization.
    - L2: cross-repo `synced_upstream_sha` parity across sibling `sync` targets.
    - L3: automatic hot-path detection & 0-err HW smoke requirement status.
    """
    rroot = Path(repo_root).expanduser().resolve()
    pr_key = pr_entry_key(entry)
    rkey = str(target.get("repo_key") or "unknown")
    mode = str(target.get("mode") or "sync")

    if mode == "na_not_present":
        reason = str(target.get("reason") or "").strip()
        return {
            "ok": bool(reason),
            "pr_key": pr_key,
            "repo_key": rkey,
            "mode": mode,
            "l1": {"skipped": True, "ok": bool(reason), "reason": reason or "missing reason"},
            "l2": {"ok": True, "in_sync": True, "drifted_siblings": []},
            "l3": {"hot_path": False, "needs_hw_smoke": False, "policy": "not_applicable"},
        }

    files = [str(f).replace("\\", "/") for f in (target.get("files") or [])]
    markers = target.get("required_markers") or []
    miss_files, miss_markers = check_target_markers(rroot, files, markers)

    # L1.2 py_compile on all existing .py files (auto-detects python3.10+ or skips 3.10+ syntax gracefully)
    compile_errors: list[str] = []
    compile_skipped_py310: list[str] = []
    existing_paths: list[Path] = []
    for rel in files:
        fp = rroot / rel
        if fp.is_file():
            existing_paths.append(fp)
            if fp.suffix == ".py":
                err, skip_note = _compile_python_file(fp, rel, python_executable=python_executable)
                if err:
                    compile_errors.append(err)
                elif skip_note:
                    compile_skipped_py310.append(skip_note)

    # L1.3 git diff --check
    git_diff_ok = True
    git_diff_detail = "skipped (not a git repo)"
    if (rroot / ".git").exists():
        res_diff = subprocess.run(
            ["git", "-C", str(rroot), "diff", "--check"],
            capture_output=True,
            text=True,
            timeout=20,
            check=False,
        )
        git_diff_ok = res_diff.returncode == 0
        git_diff_detail = "clean" if git_diff_ok else (res_diff.stdout or res_diff.stderr).strip()[:400]

    # L1.4 sanitization scan
    san_report = scan_sanitization(existing_paths) if existing_paths else None
    san_ok = True if san_report is None else (san_report.exit_code == 0)
    san_violations = (
        [f"{f.code}:{f.evidence.get('file')}:{f.evidence.get('line')}" for f in san_report.findings if f.severity.value == "error"]
        if san_report is not None
        else []
    )

    # L1.5 zero-card unit test command
    ut_cmd = str(target.get("unit_test_cmd") or "").strip()
    ut_ok = True
    ut_ran = False
    ut_output = ""
    if run_tests and ut_cmd:
        ut_ran = True
        try:
            res_ut = subprocess.run(
                ut_cmd,
                shell=True,
                cwd=str(rroot),
                capture_output=True,
                text=True,
                timeout=test_timeout_s,
                check=False,
            )
            ut_ok = res_ut.returncode == 0
            combined = ((res_ut.stdout or "") + "\n" + (res_ut.stderr or "")).strip()
            ut_output = "\n".join(combined.splitlines()[-15:])
        except subprocess.TimeoutExpired:
            ut_ok = False
            ut_output = f"TIMEOUT after {test_timeout_s:.0f}s"

    l1_ok = (not miss_files) and (not miss_markers) and (not compile_errors) and git_diff_ok and san_ok and ut_ok

    # L2 cross-repo consistency
    all_siblings = list(sibling_targets) if sibling_targets is not None else list(entry.get("targets") or [])
    my_sha = str(target.get("synced_upstream_sha") or "").strip()
    drifted_siblings: list[str] = []
    for sib in all_siblings:
        if not isinstance(sib, Mapping) or str(sib.get("mode") or "") != "sync":
            continue
        skey = str(sib.get("repo_key") or "")
        if skey == rkey:
            continue
        ssha = str(sib.get("synced_upstream_sha") or "").strip()
        if not _sha_matches(my_sha, ssha):
            drifted_siblings.append(f"{skey}@{ssha[:12] or 'unset'}")
    l2_ok = len(drifted_siblings) == 0

    # L3 hot-path hardware smoke policy
    hot_path = bool(entry.get("hot_path")) or is_hot_path_files(files)
    synced_loc = str(target.get("synced_local_sha") or "").strip()
    hw_verified_sha = str(target.get("hw_smoke_verified_sha") or "").strip()
    smoke_verified = bool(synced_loc and _sha_matches(synced_loc, hw_verified_sha))
    needs_hw_smoke = bool(hot_path and (bool(target.get("needs_hw_smoke")) or not smoke_verified) and not smoke_verified)
    if not hot_path:
        l3_policy = "not_required_cold_path"
    elif needs_hw_smoke:
        l3_policy = "hw_smoke_required_0err"
    else:
        l3_policy = "hw_smoke_verified"

    return {
        "ok": l1_ok and l2_ok,
        "pr_key": pr_key,
        "repo_key": rkey,
        "mode": mode,
        "l1": {
            "ok": l1_ok,
            "missing_files": miss_files,
            "missing_markers": miss_markers,
            "compile_errors": compile_errors,
            "py_compile_skipped_py310": compile_skipped_py310,
            "git_diff_ok": git_diff_ok,
            "git_diff_detail": git_diff_detail,
            "sanitization_ok": san_ok,
            "sanitization_violations": san_violations,
            "unit_test_ran": ut_ran,
            "unit_test_ok": ut_ok,
            "unit_test_tail": ut_output,
        },
        "l2": {
            "ok": l2_ok,
            "in_sync": l2_ok,
            "drifted_siblings": drifted_siblings,
        },
        "l3": {
            "hot_path": hot_path,
            "needs_hw_smoke": needs_hw_smoke,
            "hw_smoke_verified_sha": hw_verified_sha,
            "policy": l3_policy,
        },
    }


def _resolve_github_token(explicit_token: str | None = None) -> str:
    if explicit_token and explicit_token.strip():
        return explicit_token.strip()
    env_tok = os.environ.get("GITHUB_TOKEN", "").strip()
    if env_tok:
        return env_tok
    for cfg in (
        Path.home() / ".config" / "open-infer-rsi-lab" / "gh_token",
        Path.home() / ".config" / "infer-rsi-lab" / "gh_token",
    ):
        if cfg.is_file():
            tok = cfg.read_text(encoding="utf-8").strip()
            if tok:
                return tok
    return ""


def fetch_upstream_pr_head_shas(
    entries: Sequence[Mapping[str, Any]],
    *,
    token: str | None = None,
    timeout: float = 20.0,
) -> dict[str, str]:
    """Fetch live upstream PR head SHAs via GitHub REST API (honors system proxy)."""
    tok = _resolve_github_token(token)
    sys_p = urllib.request.getproxies()
    proxy = sys_p.get("https") or sys_p.get("http")
    opener = (
        urllib.request.build_opener(urllib.request.ProxyHandler({"http": proxy, "https": proxy}))
        if proxy
        else urllib.request.build_opener()
    )
    headers = {"Accept": "application/vnd.github+json", "User-Agent": "infer-rsi-backport-guard/1.0"}
    if tok:
        headers["Authorization"] = f"Bearer {tok}"

    out: dict[str, str] = {}
    for entry in entries:
        repo = str(entry.get("repo") or "").strip()
        pr_num = entry.get("pr_number")
        if not repo or pr_num is None:
            continue
        url = f"https://api.github.com/repos/{repo}/pulls/{int(pr_num)}"
        req = urllib.request.Request(url, headers=headers)
        with opener.open(req, timeout=timeout) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
        sha = str((payload.get("head") or {}).get("sha") or "").strip()
        if sha:
            out[f"{repo}#{int(pr_num)}"] = sha
    return out


def update_manifest_upstream_shas(
    manifest_path: str | Path,
    live_head_shas: Mapping[str, str],
) -> list[str]:
    """Update ``upstream_head_sha`` in manifest file for matching PR keys; return changed keys."""
    mp = Path(manifest_path)
    doc = load_backport_manifest(mp)
    changed: list[str] = []
    for entry in doc.get("entries") or []:
        if not isinstance(entry, dict):
            continue
        key = pr_entry_key(entry)
        new_sha = (live_head_shas.get(key) or "").strip()
        if new_sha and not _sha_matches(str(entry.get("upstream_head_sha") or ""), new_sha):
            entry["upstream_head_sha"] = new_sha
            changed.append(key)
    if changed:
        mp.write_text(json.dumps(doc, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return changed


def _parse_repo_roots(items: Sequence[str] | None) -> dict[str, Path]:
    roots: dict[str, Path] = {}
    for raw in items or ():
        if "=" not in raw:
            raise ValueError(f"Expected --repo-root in 'key=path' format, got {raw!r}")
        k, v = raw.split("=", 1)
        roots[k.strip()] = Path(v.strip()).expanduser().resolve()
    return roots


def _default_manifest_path() -> Path:
    """Resolve default pr_backport_manifest.json from CWD or repo root."""
    candidates = (
        Path.cwd() / ".local_private" / "state" / "pr_backport_manifest.json",
        Path(__file__).resolve().parents[2] / ".local_private" / "state" / "pr_backport_manifest.json",
    )
    for cand in candidates:
        if cand.is_file():
            return cand
    return candidates[0]


def _main_impl(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Upstream PR review-fix backport drift guard & L1/L2/L3 verifier.")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_aud = sub.add_parser("audit", help="Audit a backport manifest for SHA drift, missing markers, and HW smoke.")
    p_aud.add_argument("--manifest", default=None, help="Path to pr_backport_manifest.json (defaults to .local_private/state/pr_backport_manifest.json)")
    p_aud.add_argument("--repo-root", action="append", default=[], help="Map repo_key=path (repeatable)")
    p_aud.add_argument("--refresh-github", action="store_true", help="Query live GitHub PR head SHAs")
    p_aud.add_argument("--update-head-shas", action="store_true", help="Write fetched live SHAs back to manifest")
    p_aud.add_argument("--json", action="store_true")
    p_aud.add_argument("--strict", action="store_true", help="Exit 1 if any must_fix finding exists")

    p_ver = sub.add_parser("verify", help="Run L1/L2/L3 verification on manifest targets.")
    p_ver.add_argument("--manifest", default=None, help="Path to pr_backport_manifest.json (defaults to .local_private/state/pr_backport_manifest.json)")
    p_ver.add_argument("--repo-root", action="append", default=[], help="Map repo_key=path (repeatable)")
    p_ver.add_argument("--pr", type=int, default=None, help="Filter to a single PR number")
    p_ver.add_argument("--repo-key", default=None, help="Filter to a single target repo_key")
    p_ver.add_argument("--skip-tests", action="store_true", help="Skip unit_test_cmd execution")
    p_ver.add_argument("--python", default=None, help="Python executable for py_compile (auto-detects python3.10+ when host < 3.10)")
    p_ver.add_argument("--json", action="store_true")

    args = ap.parse_args(argv)
    repo_roots = _parse_repo_roots(args.repo_root)
    mp = Path(args.manifest).expanduser().resolve() if args.manifest else _default_manifest_path().resolve()
    doc = load_backport_manifest(mp)

    if args.cmd == "audit":
        live_shas: dict[str, str] | None = None
        if args.refresh_github:
            live_shas = fetch_upstream_pr_head_shas(doc.get("entries") or [])
            if args.update_head_shas and live_shas:
                update_manifest_upstream_shas(mp, live_shas)
        findings = audit_backport_manifest(mp, repo_roots=repo_roots, live_head_shas=live_shas)
        must_fix = sum(1 for f in findings if f["severity"] == "must_fix")
        if args.json:
            print(json.dumps({"ok": must_fix == 0, "must_fix": must_fix, "findings": findings}, indent=2, ensure_ascii=False))
        else:
            print(f"[PR_BACKPORT_AUDIT] must_fix={must_fix} total={len(findings)}")
            for f in findings:
                print(f"  [{f['severity'].upper()}] {f['code']}: {f['title']} — {f['detail']}")
        return 1 if (args.strict and must_fix > 0) else 0

    results: list[dict[str, Any]] = []
    manifest_repos = doc.get("repos") if isinstance(doc.get("repos"), Mapping) else None
    for entry in doc.get("entries") or []:
        if args.pr is not None and int(entry.get("pr_number") or -1) != args.pr:
            continue
        targets = entry.get("targets") or []
        for tgt in targets:
            rkey = str(tgt.get("repo_key") or "")
            if args.repo_key and rkey != args.repo_key:
                continue
            rroot = _resolve_repo_root(rkey, repo_roots, manifest_repos, mp.parent)
            if tgt.get("mode") == "sync" and rroot is None:
                results.append({"ok": False, "pr_key": pr_entry_key(entry), "repo_key": rkey, "error": "repo_root not provided"})
                continue
            results.append(
                verify_backport_target(
                    entry,
                    tgt,
                    rroot or mp.parent,
                    run_tests=not args.skip_tests,
                    sibling_targets=targets,
                    python_executable=args.python,
                )
            )
    all_ok = all(r.get("ok") for r in results)
    if args.json:
        print(json.dumps({"ok": all_ok, "results": results}, indent=2, ensure_ascii=False))
    else:
        for r in results:
            status = "PASS" if r.get("ok") else "FAIL"
            l3 = (r.get("l3") or {}).get("policy", "")
            print(f"[{status}] {r['pr_key']} -> {r['repo_key']} (mode={r.get('mode', '?')}, l3={l3})")
    return 0 if all_ok else 1


def main(argv: list[str] | None = None) -> int:
    if os.environ.get("INFER_RSI_PROFILE_LOG", "").strip().lower() not in {"0", "off", "false", "none"}:
        try:
            from infer_rsi.ops.tool_kb_profiler import profile_cli_main
            return profile_cli_main("pr_backport_guard", _main_impl, argv)
        except ImportError:
            pass
    return _main_impl(argv)


if __name__ == "__main__":
    raise SystemExit(main())
