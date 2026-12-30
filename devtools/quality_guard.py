# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Anti-rot code quality & upstream PR preflight foolproof gates.

Distills lessons from upstream vLLM-Ascend reviews and cloud serving maintenance
into executable, zero-NPU mechanical checks:
  1. `audit_repo_anti_rot`: prevents experimental hot-patches from rotting into
     permanent debt, blocks layer inversions, and catches tautological CPU UTs.
  2. `audit_upstream_pr_preflight`: 7-gate pre-push check covering prior-art
     overlap, abstraction-layer lift, release notes, markdownlint 4-space rules,
     Triton op checklist, DCO/sanitization, and dual-pin/idempotency hazards.
"""

from __future__ import annotations

import ast
import json
import os
import re
import subprocess
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

_GENERIC_LAYER_PREFIXES = (
    "vllm_ascend/ops/",
    "vllm_ascend/worker/",
    "vllm_ascend/quantization/",
    "vllm_ascend/compilation/",
    "vllm_ascend/device/",
    "infer_rsi/",
)
_MODEL_IMPORT_RE = re.compile(
    r"^\s*(?:from|import)\s+(?:vllm_ascend\.models\.|\.\.?models\.)([a-zA-Z0-9_]+)",
    re.MULTILINE,
)
_SENSITIVE_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("PRIVATE_IPV4", re.compile(r"\b(?:172\.(?:1[6-9]|2\d|3[01])\.|10\.\d+\.\d+\.)\d+\b")),
    ("LOCAL_USER_PATH", re.compile(r"/(?:Users|home)/[a-zA-Z0-9._-]+/")),
    ("PRIVATE_KB_MENTION", re.compile(r"\b(?:private[-_]wiki|internal[-_]kb|corp[-_]wiki)\b", re.IGNORECASE)),
)
_REQUIRED_LIFECYCLE_FIELDS = (
    "env_flag",
    "upstream_replacement",
    "abstraction_target",
    "sunset_condition",
)


def _issue(severity: str, check: str, path: str, message: str, line: int | None = None) -> dict[str, Any]:
    out: dict[str, Any] = {"severity": severity, "check": check, "path": path, "message": message}
    if line is not None:
        out["line"] = line
    return out


def audit_patch_lifecycle(pack_dir: Path) -> tuple[list[dict[str, Any]], int]:
    """Ensure every opt-in apply_*.py patch has an explicit sunset plan and env gate."""
    issues: list[dict[str, Any]] = []
    if not pack_dir.is_dir():
        return issues, 0
    ledger_path = pack_dir / "PATCH_LIFECYCLE.json"
    patch_files = sorted(p for p in pack_dir.glob("apply_*.py") if p.name != "apply_all.py")
    if not patch_files:
        return issues, 0
    if not ledger_path.is_file():
        issues.append(_issue("error", "PATCH_LIFECYCLE_MISSING", str(ledger_path), "Missing PATCH_LIFECYCLE.json"))
        return issues, len(patch_files)
    try:
        ledger = json.loads(ledger_path.read_text(encoding="utf-8"))
    except Exception as exc:
        issues.append(_issue("error", "PATCH_LIFECYCLE_INVALID_JSON", str(ledger_path), str(exc)))
        return issues, len(patch_files)

    registered = ledger.get("patches", {})
    if not isinstance(registered, dict):
        issues.append(_issue("error", "PATCH_LIFECYCLE_SCHEMA", str(ledger_path), "`patches` must be a JSON object"))
        return issues, len(patch_files)

    seen_names = {p.name for p in patch_files}
    for stale in sorted(set(registered) - seen_names):
        issues.append(_issue("error", "PATCH_STALE_REGISTRY_ENTRY", str(ledger_path), f"Stale entry for deleted {stale}"))

    for pfile in patch_files:
        entry = registered.get(pfile.name)
        if not isinstance(entry, dict):
            issues.append(
                _issue("error", "PATCH_UNREGISTERED", pfile.name, "Experimental patch missing from PATCH_LIFECYCLE.json")
            )
            continue
        missing = [k for k in _REQUIRED_LIFECYCLE_FIELDS if not str(entry.get(k, "")).strip()]
        if missing:
            issues.append(
                _issue("error", "PATCH_INCOMPLETE_SUNSET", pfile.name, f"Missing lifecycle fields: {', '.join(missing)}")
            )
        env_flag = str(entry.get("env_flag", "")).strip()
        src = pfile.read_text(encoding="utf-8")
        if env_flag and env_flag not in src:
            issues.append(
                _issue("error", "PATCH_MISSING_OPT_IN_GATE", pfile.name, f"Source does not gate on declared env_flag {env_flag}")
            )
        if "environ.get" not in src and "getenv" not in src:
            issues.append(
                _issue("error", "PATCH_NO_ENV_GUARD", pfile.name, "Opt-in patch must read an explicit environment gate")
            )
    return issues, len(patch_files)


def audit_layer_inversion_and_code_hygiene(
    files: list[tuple[str, str]],
    *,
    external_pr: bool = False,
    added_lines_by_file: dict[str, set[int]] | None = None,
) -> list[dict[str, Any]]:
    """Detect generic->model layer inversions, markdownlint traps, and redline leaks."""
    issues: list[dict[str, Any]] = []
    for rel, content in files:
        norm = rel.replace("\\", "/")
        added = None if added_lines_by_file is None else added_lines_by_file.get(norm)
        if norm.endswith(".py") and norm.startswith(_GENERIC_LAYER_PREFIXES):
            for m in _MODEL_IMPORT_RE.finditer(content):
                line = content[: m.start()].count("\n") + 1
                if added is not None and line not in added:
                    continue
                issues.append(
                    _issue(
                        "error",
                        "LAYER_INVERSION_OPS_TO_MODEL",
                        norm,
                        f"Generic layer imports model-specific module `models.{m.group(1)}`; lift shared logic into ops/ or framework.",
                        line=line,
                    )
                )
        if norm.endswith(".md") and ("triton/docs/" in norm or external_pr):
            for idx, ln in enumerate(content.splitlines(), 1):
                if added is not None and idx not in added:
                    continue
                if ln.startswith("  - "):
                    issues.append(
                        _issue(
                            "error",
                            "MD_TWO_SPACE_NESTED_BULLET",
                            norm,
                            "Use 4-space nested bullets (`    - `) instead of 2-space (`  - `) to satisfy markdownlint.",
                            line=idx,
                        )
                    )
        if norm.endswith(".py") and "def __call__(" in content and "_defer_" in content and "do_not_compile" not in content:
            issues.append(
                _issue(
                    "warning",
                    "CALL_OVERRIDE_WITHOUT_COMPILE_GUARD",
                    norm,
                    "Model `__call__` deferral should gate on `getattr(self, 'do_not_compile', True)` to keep eager forward hooks safe.",
                )
            )
        if external_pr:
            for code, pat in _SENSITIVE_PATTERNS:
                m = pat.search(content)
                if m:
                    line = content[: m.start()].count("\n") + 1
                    if added is not None and line not in added:
                        continue
                    issues.append(_issue("error", f"REDLINE_{code}", norm, f"Matched forbidden pattern: {m.group(0)}", line=line))
    return issues


def audit_unit_tests_anti_tautology(files: list[tuple[str, str]]) -> list[dict[str, Any]]:
    """AST scan for high-frequency CPU unit-test traps observed in community CI."""
    issues: list[dict[str, Any]] = []
    for rel, content in files:
        norm = rel.replace("\\", "/")
        if not (norm.endswith(".py") and Path(norm).name.startswith("test_")):
            continue
        is_cpu_ut = norm.startswith(("tests/ut/", "tests/"))
        try:
            tree = ast.parse(content, filename=norm)
        except SyntaxError as exc:
            issues.append(_issue("error", "UT_SYNTAX_ERROR", norm, str(exc), line=exc.lineno))
            continue

        has_npu_guard = any(k in content for k in ("monkeypatch", "patch", "skipif", "hasattr", "MagicMock"))
        for node in ast.walk(tree):
            # Trap 1: SimpleNamespace passed as hashable descriptor key (`descs=[SimpleNamespace(...)]`)
            if isinstance(node, ast.Call):
                for kw in node.keywords:
                    if kw.arg == "descs" and isinstance(kw.value, (ast.List, ast.Tuple)):
                        for elt in kw.value.elts:
                            if isinstance(elt, ast.Call) and getattr(elt.func, "id", "") == "SimpleNamespace":
                                issues.append(
                                    _issue(
                                        "error",
                                        "UT_UNHASHABLE_SIMPLENAMESPACE_KEY",
                                        norm,
                                        "SimpleNamespace is unhashable as a graph dict key; use a frozen dataclass descriptor.",
                                        line=elt.lineno,
                                    )
                                )
            # Trap 2: Unguarded torch.npu.* inside zero-NPU CPU unit test
            if is_cpu_ut and not has_npu_guard and isinstance(node, ast.Attribute):
                if node.attr == "npu" and isinstance(node.value, ast.Name) and node.value.id == "torch":
                    issues.append(
                        _issue(
                            "error",
                            "UT_UNGUARDED_TORCH_NPU_IN_CPU_TEST",
                            norm,
                            "Direct `torch.npu` access in CPU UT without mock/monkeypatch/skipif guard.",
                            line=node.lineno,
                        )
                    )
        # Trap 3: Transpose state test using only constant fill tensors (deletion of transpose still passes)
        if "transpose(" in content and "state_v_first" in content and "torch.full" in content and "arange" not in content:
            issues.append(
                _issue(
                    "warning",
                    "UT_CONSTANT_TRANSPOSE_STATE",
                    norm,
                    "Transpose state UT uses constant `torch.full` without non-uniform values (`torch.arange`); dropping transpose could still pass.",
                )
            )
    return issues


def audit_run_manifests_index_integrity(repo_root: Path) -> list[dict[str, Any]]:
    """Verify `docs/run_manifests_index.json` has `run_count == len(runs)` and no duplicate `count` key."""
    idx_path = repo_root / "docs" / "run_manifests_index.json"
    if not idx_path.is_file():
        return []
    rel = "docs/run_manifests_index.json"
    try:
        data = json.loads(idx_path.read_text(encoding="utf-8"))
    except Exception as exc:
        return [_issue("error", "RUN_MANIFESTS_INDEX_INVALID_JSON", rel, str(exc))]
    if not isinstance(data, dict):
        return [_issue("error", "RUN_MANIFESTS_INDEX_SCHEMA", rel, "Root must be a JSON object")]
    runs = data.get("runs")
    if not isinstance(runs, dict):
        return [_issue("error", "RUN_MANIFESTS_INDEX_SCHEMA", rel, "`runs` must be a JSON object")]
    issues: list[dict[str, Any]] = []
    if data.get("run_count") != len(runs):
        issues.append(
            _issue(
                "error",
                "RUN_MANIFESTS_COUNT_MISMATCH",
                rel,
                f"run_count={data.get('run_count')!r} != len(runs)={len(runs)}",
            )
        )
    if "count" in data:
        issues.append(
            _issue(
                "error",
                "RUN_MANIFESTS_DUPLICATE_COUNT_KEY",
                rel,
                "Duplicate top-level `count` key detected; use canonical `run_count` only.",
            )
        )
    return issues


def audit_repo_anti_rot(repo_root: Path) -> dict[str, Any]:
    """Run mechanical anti-rot governance across infer-rsi patches, SDK layers, and CPU UTs."""
    pack_dir = repo_root / "tools/mm_bench/qwen4_lossless_pack"
    issues, n_patches = audit_patch_lifecycle(pack_dir)

    code_files: list[tuple[str, str]] = []
    for base in (repo_root / "infer_rsi", repo_root / "devtools", pack_dir):
        if base.is_dir():
            for p in sorted(base.rglob("*.py")):
                code_files.append((str(p.relative_to(repo_root)), p.read_text(encoding="utf-8")))
    issues.extend(audit_layer_inversion_and_code_hygiene(code_files, external_pr=False))

    ut_files: list[tuple[str, str]] = []
    ut_dir = repo_root / "tests"
    if ut_dir.is_dir():
        for p in sorted(ut_dir.rglob("test_*.py")):
            if p.name == "test_quality_anti_rot_guard.py":
                continue
            ut_files.append((str(p.relative_to(repo_root)), p.read_text(encoding="utf-8")))
    issues.extend(audit_unit_tests_anti_tautology(ut_files))
    from devtools.console_audit import audit_console_anti_rot
    issues.extend(audit_console_anti_rot(repo_root))
    from infer_rsi.ops.run_archive import audit_run_id_provenance, audit_unregistered_scripts
    issues.extend(audit_unregistered_scripts(repo_root))
    issues.extend(audit_run_id_provenance(repo_root))
    issues.extend(audit_run_manifests_index_integrity(repo_root))

    errors = [i for i in issues if i["severity"] == "error"]
    warnings = [i for i in issues if i["severity"] != "error"]
    return {
        "ok": len(errors) == 0,
        "verdict": "ANTI_ROT_OK" if not errors else "ANTI_ROT_FAILED",
        "checked_patches": n_patches,
        "checked_code_files": len(code_files),
        "checked_ut_files": len(ut_files),
        "errors": errors,
        "warnings": warnings,
    }


def _git(repo_dir: Path, *args: str) -> str:
    return subprocess.run(
        ["git", *args], cwd=str(repo_dir), text=True, capture_output=True, check=True
    ).stdout


def _online_overlap_scan(target_repo: str, changed_files: list[str], pr_number: int | None) -> list[dict[str, Any]]:
    """Query GitHub open PRs touching the same non-test stems to prevent prior-art collisions."""
    try:
        cred = subprocess.run(
            ["git", "credential", "fill"], input="protocol=https\nhost=github.com\n\n", text=True, capture_output=True, check=True
        ).stdout
        tok = next(l.split("=", 1)[1] for l in cred.splitlines() if l.startswith("password="))
    except Exception:
        return [_issue("warning", "PRIOR_ART_NO_TOKEN", target_repo, "Skipped online overlap check (no github token).")]
    proxy = os.environ.get("https_proxy") or os.environ.get("HTTPS_PROXY")
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({"https": proxy, "http": proxy}) if proxy else urllib.request.ProxyHandler())
    stems = sorted({Path(f).stem for f in changed_files if not f.startswith(("tests/", "release_notes/", "docs/")) and len(Path(f).stem) >= 5})[:3]
    out: list[dict[str, Any]] = []
    for stem in stems:
        q = urllib.parse.quote(f"repo:{target_repo} is:pr is:open {stem}")
        req = urllib.request.Request(
            f"https://api.github.com/search/issues?q={q}&per_page=5",
            headers={"Authorization": f"Bearer {tok}", "Accept": "application/vnd.github+json"},
        )
        try:
            with opener.open(req, timeout=15) as r:
                items = json.loads(r.read()).get("items", [])
            for it in items:
                if pr_number is not None and it["number"] == pr_number:
                    continue
                out.append(_issue("warning", "PRIOR_ART_CANDIDATE_OVERLAP", stem, f"Open PR #{it['number']} (@{it['user']['login']}): {it['title']}"))
        except Exception as exc:
            out.append(_issue("warning", "PRIOR_ART_QUERY_ERROR", stem, str(exc)))
    return out


def _added_lines_from_diff(repo_dir: Path, base_ref: str) -> dict[str, set[int]]:
    """Parse `git diff -U0` so pr-guard only flags lines newly added by the PR."""
    diff_txt = _git(repo_dir, "diff", "-U0", f"{base_ref}...HEAD")
    added: dict[str, set[int]] = {}
    cur_file: str | None = None
    cur_line = 0
    for ln in diff_txt.splitlines():
        if ln.startswith("+++ b/"):
            cur_file = ln[6:]
            added.setdefault(cur_file, set())
        elif ln.startswith("@@ "):
            m = re.search(r"\+(\d+)(?:,(\d+))?", ln)
            cur_line = int(m.group(1)) if m else 0
        elif cur_file is not None and ln.startswith("+") and not ln.startswith("+++"):
            added[cur_file].add(cur_line)
            cur_line += 1
    return added


_RETIRING_SUBSYSTEM_RULES: tuple[tuple[str, tuple[str, ...], re.Pattern[str], str], ...] = (
    (
        "NPUGRAPH_EX",
        ("vllm_ascend/compilation/static_kernel.py", "vllm_ascend/compilation/npugraph_ex"),
        re.compile(r"\b(npugraph_ex|static_kernel_compile|enable_static_kernel|get_op_hash)\b"),
        "Retiring backend (npugraph_ex / static_kernel): retain optimization locally in infer-rsi; target expanding VllmInductorPass + Triton-Ascend + native AOT for upstream PRs.",
    ),
    (
        "FIA_HOST_GRAPH",
        ("vllm_ascend/worker/encoder_acl_graph.py",),
        re.compile(r"\b(npu_fused_infer_attention_score|build_fia_params|fia_graph_task|update_fia_params|EncoderGraphParams)\b"),
        "Retiring attention path (host-updated FIA graph tasks): retain locally in infer-rsi; target expanding device-side tiling flash_attention_v3.py (FA3) or fa_v1.py (DEVICE_LENGTH_FLASH_ATTN) for upstream PRs.",
    ),
    (
        "MRV1",
        ("vllm_ascend/worker/model_runner_v1.py",),
        re.compile(r"\bNPUModelRunnerV1\b"),
        "Retiring runner (ModelRunner V1): target expanding vllm_ascend/worker/v2/ (MRV2) for upstream PRs.",
    ),
)


def audit_upstream_architecture_half_life(
    files: list[tuple[str, str]],
    *,
    added_lines_by_file: dict[str, set[int]] | None = None,
    allow_retiring_subsystem: bool = False,
) -> list[dict[str, Any]]:
    """Gate 8: Block upstream PRs evolving retiring subsystems (FIA / npugraph_ex / MRV1).

    Only inspects added lines & touched source paths so pure-deletion migration PRs
    retiring legacy code are never blocked.
    """
    severity = "warning" if allow_retiring_subsystem else "error"
    issues: list[dict[str, Any]] = []
    seen: set[tuple[str, str]] = set()
    for rel, content in files:
        norm = rel.replace("\\", "/")
        if norm.startswith(("tests/", "docs/")):
            continue
        added = added_lines_by_file.get(norm) if added_lines_by_file is not None else None
        if added is not None and not added:
            continue  # Pure deletion / rename without added lines -> allow legacy cleanup!
        lines_list = content.splitlines()
        for tag, path_prefixes, added_pat, guidance in _RETIRING_SUBSYSTEM_RULES:
            if (tag, norm) in seen:
                continue
            path_hit = any(norm.startswith(pref) for pref in path_prefixes)
            matched_line: int | None = None
            if not path_hit:
                for idx, txt in enumerate(lines_list, 1):
                    if added is not None and idx not in added:
                        continue
                    if added_pat.search(txt):
                        matched_line = idx
                        break
            if path_hit or matched_line is not None:
                seen.add((tag, norm))
                issues.append(
                    _issue(
                        severity,
                        f"PR_RETIRING_SUBSYSTEM_{tag}",
                        norm,
                        guidance,
                        line=matched_line,
                    )
                )
    return issues


def audit_upstream_pr_preflight(
    repo_dir: Path,
    *,
    base_ref: str = "upstream/main",
    pr_number: int | None = None,
    check_online: bool = False,
    target_repo: str = "vllm-project/vllm-ascend",
    allow_retiring_subsystem: bool = False,
) -> dict[str, Any]:
    """8-gate mechanical pre-push audit for external upstream PR branches."""
    issues: list[dict[str, Any]] = []
    changed = [ln.strip() for ln in _git(repo_dir, "diff", "--name-only", f"{base_ref}...HEAD").splitlines() if ln.strip()]
    code_changed = [f for f in changed if not f.startswith(("tests/", "release_notes/", "docs/"))]

    # Gate 1: DCO & commit line-budget check
    commits = [c for c in _git(repo_dir, "rev-list", f"{base_ref}..HEAD").splitlines() if c.strip()]
    for sha in commits:
        msg = _git(repo_dir, "log", "-1", "--format=%B", sha)
        if "Signed-off-by:" not in msg:
            issues.append(_issue("error", "PR_MISSING_DCO", sha[:10], "Commit missing `Signed-off-by:` trailer (`git commit -s`)."))
        stat = _git(repo_dir, "show", "--numstat", "--format=", sha)
        lines = sum(int(p[0]) + int(p[1]) for l in stat.splitlines() if (p := l.split("\t")) and p[0].isdigit() and p[1].isdigit())
        if lines > 2000:
            issues.append(_issue("error", "PR_COMMIT_TOO_LARGE", sha[:10], f"Commit touches {lines} lines (>2000 redline)."))

    # Gate 2: Release notes fragment presence when source changes
    rn_files = [f for f in changed if f.startswith("release_notes/fragments/") and f.endswith(".yaml")]
    if code_changed and not rn_files:
        issues.append(_issue("error", "PR_MISSING_RELEASE_NOTE", "release_notes/fragments/", "Source changes require `release_notes/fragments/<PR>.yaml`."))
    if pr_number is not None and rn_files and f"release_notes/fragments/{pr_number}.yaml" not in rn_files:
        issues.append(_issue("error", "PR_RELEASE_NOTE_NAME_MISMATCH", rn_files[0], f"Expected `release_notes/fragments/{pr_number}.yaml`."))

    # Gate 3: Base freshness for CSRC/workflow changes (prevents select-tests failure)
    behind_wf = [f for f in _git(repo_dir, "diff", "--name-only", f"HEAD..{base_ref}").splitlines() if f.startswith(".github/workflows/")]
    if behind_wf:
        issues.append(_issue("error", "PR_BASE_STALE_WORKFLOW", behind_wf[0], f"Base `{base_ref}` updated workflows ({len(behind_wf)} files); rebase before `/ci run`."))

    # Gate 4: Triton ShyRa1n checklist
    triton_src = [f for f in changed if f.startswith("vllm_ascend/ops/triton/") and f.endswith(".py") and "/docs/" not in f]
    if triton_src:
        if not any(f.startswith("vllm_ascend/ops/triton/docs/") and f.endswith(".md") for f in changed):
            issues.append(_issue("warning", "TRITON_MISSING_DOC", triton_src[0], "Triton op change has no updated `vllm_ascend/ops/triton/docs/<op>.md`."))
        if not any("singlecard_ops/triton/" in f for f in changed):
            issues.append(_issue("warning", "TRITON_MISSING_E2E_TEST", triton_src[0], "Triton op change has no `singlecard_ops/triton/test_*.py` test."))

    # Gate 5 & 6: Layer inversion, markdownlint, redlines, anti-tautology UTs
    loaded = [(f, (repo_dir / f).read_text(encoding="utf-8", errors="ignore")) for f in changed if (repo_dir / f).is_file()]
    added_map = _added_lines_from_diff(repo_dir, base_ref)
    issues.extend(audit_layer_inversion_and_code_hygiene(loaded, external_pr=True, added_lines_by_file=added_map))
    issues.extend(audit_unit_tests_anti_tautology(loaded))

    # Gate 7: Optional live prior-art collision check
    if check_online and changed:
        issues.extend(_online_overlap_scan(target_repo, changed, pr_number))

    # Gate 8: Upstream Architecture Half-Life Gate (block retiring FIA / npugraph_ex / MRV1 paths)
    issues.extend(
        audit_upstream_architecture_half_life(
            loaded,
            added_lines_by_file=added_map,
            allow_retiring_subsystem=allow_retiring_subsystem,
        )
    )

    errors = [i for i in issues if i["severity"] == "error"]
    warnings = [i for i in issues if i["severity"] != "error"]
    return {
        "ok": len(errors) == 0,
        "verdict": "PR_PREFLIGHT_OK" if not errors else "PR_PREFLIGHT_BLOCKED",
        "changed_files": len(changed),
        "commits": len(commits),
        "errors": errors,
        "warnings": warnings,
    }
