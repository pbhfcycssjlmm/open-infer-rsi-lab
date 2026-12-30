# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Sanitization redline scanner and certified release-bundle verifier (zero-NPU)."""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any

from infer_rsi.core.types import CheckFinding, ReportEnvelope, Severity

_MUTABLE_TAG_RE = re.compile(r":(?:nightly[^\s@]*|latest)(?:\s|$)", re.IGNORECASE)

_REDLINE_RULES: tuple[tuple[str, re.Pattern[str], str], ...] = (
    (
        "OPS_PRIVATE_IPV4",
        re.compile(r"\b(?:10\.\d{1,3}|172\.(?:1[6-9]|2\d|3[01])|192\.168)\.\d{1,3}\.\d{1,3}\b"),
        "Private RFC1918 IPv4 address detected; remove host IPs before committing.",
    ),
    (
        "OPS_LOCAL_ABS_PATH",
        re.compile(r"(?:/" + r"Users/[A-Za-z0-9._-]+/|/" + r"home/[A-Za-z0-9._-]+/|C:\\\\Users\\\\)"),
        "Developer machine absolute path detected; use repo-relative paths.",
    ),
    (
        "OPS_SECRET_TOKEN",
        re.compile(r"\b(?:ghp_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,}|sk-[A-Za-z0-9]{20,})\b"),
        "Potential credential or API token detected; revoke and strip immediately.",
    ),
    (
        "OPS_EMPLOYEE_ID",
        re.compile(r"(?<![0-9a-fA-F])[a-zA-Z]00\d{6}\b"),
        "Potential employee ID detected; never commit personal IDs to code, docs, or GitHub.",
    ),
)

_SKIP_SUFFIXES = frozenset({".png", ".jpg", ".jpeg", ".gif", ".so", ".gz", ".tar", ".zip", ".pyc", ".bin"})


def _iter_files(paths: list[str | Path]) -> list[Path]:
    files: list[Path] = []
    for raw in paths:
        p = Path(raw)
        if p.is_file():
            files.append(p)
        elif p.is_dir():
            for child in sorted(p.rglob("*")):
                if child.is_file() and "__pycache__" not in child.parts and child.suffix.lower() not in _SKIP_SUFFIXES:
                    files.append(child)
    return files


def scan_sanitization(paths: list[str | Path]) -> ReportEnvelope:
    """Scan files or directories for IPs, local paths, and leaked tokens."""
    files = _iter_files(paths)
    findings: list[CheckFinding] = []
    for fpath in files:
        try:
            text = fpath.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue
        for lineno, line in enumerate(text.splitlines(), 1):
            for code, pat, msg in _REDLINE_RULES:
                if pat.search(line):
                    findings.append(
                        CheckFinding(
                            code=code,
                            severity=Severity.ERROR,
                            title=f"Sanitization violation in {fpath.name}:{lineno}",
                            message=msg,
                            evidence={"file": str(fpath), "line": lineno},
                            remediation="Replace sensitive literal with placeholder or env var.",
                        )
                    )
    if not findings:
        findings.append(
            CheckFinding(
                code="OPS_SANITIZE_CLEAN",
                severity=Severity.OK,
                title="Sanitization scan passed",
                message=f"Scanned {len(files)} file(s) with 0 redline violations.",
                evidence={"files_scanned": len(files)},
            )
        )
    return ReportEnvelope.from_findings(
        domain="ops",
        action="sanitize",
        findings=findings,
        data={"files_scanned": len(files)},
    )


def check_image_immutability(image_ref: str, image_digest: str = "") -> CheckFinding:
    """Reject floating mutable tags (:nightly*, :latest) unless pinned via @sha256: digest."""
    ref = (image_ref or "").strip()
    dig = (image_digest or "").strip()
    is_mutable = bool(_MUTABLE_TAG_RE.search(ref)) and ("@sha256:" not in ref)
    if is_mutable:
        return CheckFinding(
            code="OPS_BUNDLE_MUTABLE_IMAGE",
            severity=Severity.ERROR,
            title="Mutable floating container tag forbidden in certified release bundle",
            message=f"Image reference {ref!r} uses a floating tag that upstream overwrites (digest={dig or 'unset'}).",
            evidence={"image_ref": ref, "image_digest": dig},
            remediation="Pin an immutable release tag or explicit <repo>@sha256:<64-hex> RepoDigest before sealing.",
        )
    return CheckFinding(
        code="OPS_BUNDLE_IMAGE_IMMUTABLE",
        severity=Severity.OK,
        title="Release bundle image reference is non-floating",
        message=f"Image reference {ref or 'unspecified'} passed immutability check.",
        evidence={"image_ref": ref, "image_digest": dig},
    )


def verify_release_bundle(bundle_dir: str | Path) -> ReportEnvelope:
    """Verify a certified release bundle against its ``SHA256SUMS.txt`` checksum manifest."""
    root = Path(bundle_dir)
    sums_path = root / "SHA256SUMS.txt"
    findings: list[CheckFinding] = []
    if not sums_path.is_file():
        findings.append(
            CheckFinding(
                code="OPS_BUNDLE_NO_SUMS",
                severity=Severity.ERROR,
                title="Missing SHA256SUMS.txt",
                message=f"Checksum manifest not found at {sums_path}.",
                remediation="Regenerate bundle via tools/mm_bench/build_release_bundle.sh.",
            )
        )
        return ReportEnvelope.from_findings(domain="ops", action="verify-bundle", findings=findings)

    checked = 0
    bad: list[dict[str, Any]] = []
    for raw in sums_path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line:
            continue
        parts = line.split(None, 1)
        if len(parts) != 2:
            continue
        expected_hex, rel = parts[0].lower(), parts[1].lstrip("*").strip()
        target = root / rel
        checked += 1
        if not target.is_file():
            bad.append({"file": rel, "reason": "missing"})
            continue
        actual = hashlib.sha256(target.read_bytes()).hexdigest().lower()
        if actual != expected_hex:
            bad.append({"file": rel, "reason": "sha256_mismatch"})

    if bad:
        findings.append(
            CheckFinding(
                code="OPS_BUNDLE_CORRUPT",
                severity=Severity.ERROR,
                title="Release bundle integrity check failed",
                message=f"{len(bad)}/{checked} file(s) failed SHA256 verification.",
                evidence={"failures": bad},
                remediation="Re-sync certified bundle from source mirror and re-verify.",
            )
        )
    else:
        findings.append(
            CheckFinding(
                code="OPS_BUNDLE_VERIFIED",
                severity=Severity.OK,
                title="Release bundle SHA256 verified",
                message=f"All {checked}/{checked} manifest entries matched SHA256.",
                evidence={"checked": checked},
            )
        )

    img_ref, img_dig = "", ""
    mf_path = root / "MANIFEST.json"
    if mf_path.is_file():
        try:
            mf = json.loads(mf_path.read_text(encoding="utf-8"))
            img_ref = str(mf.get("base_image") or "")
            img_dig = str(mf.get("base_image_id") or "")
        except Exception:
            pass
    if not img_ref and (root / "images" / "IMAGE_DIGEST.txt").is_file():
        for ln in (root / "images" / "IMAGE_DIGEST.txt").read_text(encoding="utf-8", errors="ignore").splitlines():
            if ln.startswith("image="):
                img_ref = ln.split("=", 1)[1].strip()
            elif ln.startswith("digest="):
                img_dig = ln.split("=", 1)[1].strip()
    if img_ref:
        img_finding = check_image_immutability(img_ref, img_dig)
        if img_finding.severity != Severity.OK:
            findings.append(img_finding)

    return ReportEnvelope.from_findings(
        domain="ops",
        action="verify-bundle",
        findings=findings,
        data={"checked": checked, "failures": bad},
    )


_PKILL_9_RE = re.compile(r"\b(?:pkill|killall|kill)\s+[^\n]*(?:-9|-KILL|-SIGKILL)\b")
_PKILL_F_VAR_RE = re.compile(r"\bpkill\s+[^\n]*-f\s+[^\n]*\$[A-Za-z0-9_{]")
_VAR_GUARD_RE = re.compile(r"(?:set\s+-[^\n]*u|\[\[\s*\"?\$\{?[A-Za-z0-9_]+\}?\"?\s*=~|\$\{[A-Za-z0-9_]+:\?|\[\s+-n\s+\"?\$)")
_FUSER_RE = re.compile(r"(?:^|[;&|\s])fuser\b")
_NPU_RESET_RE = re.compile(r"\bnpu-smi\s+set\s+[^\n]*-t\s+reset\b")


def audit_launcher_script(script_text: str, *, label: str = "<script>") -> ReportEnvelope:
    """Audit NPU launcher/cleanup shell scripts against host-crippling hazards (INFER-RSI-E011)."""
    findings: list[CheckFinding] = []
    if _PKILL_9_RE.search(script_text):
        findings.append(
            CheckFinding(
                code="INFER-RSI-E011",
                severity=Severity.ERROR,
                title="SIGKILL (kill -9 / pkill -9) risks 52 GB Ascend driver HBM leak",
                message=(
                    f"{label} invokes SIGKILL (`-9`). On Ascend HDK 26.1.3+, SIGKILL on `vllm serve` "
                    "can orphan ~52 GB device HBM at the driver layer until host reboot."
                ),
                remediation="Use graceful `pkill -TERM` / `docker stop` instead of `-9`.",
            )
        )
    if _PKILL_F_VAR_RE.search(script_text) and not _VAR_GUARD_RE.search(script_text):
        findings.append(
            CheckFinding(
                code="INFER-RSI-E011",
                severity=Severity.ERROR,
                title="Unguarded shell variable in `pkill -f` risks killing entire cluster",
                message=(
                    f"{label} interpolates a shell variable inside `pkill -f` without `set -u` "
                    "or non-empty/numeric validation (`=~` / `:?`). An empty variable expands to "
                    "a broad substring (e.g. `pkill -f 'port '`) and wipes out all live workers."
                ),
                remediation="Add `set -euo pipefail` and `[[ \"$PORT\" =~ ^[0-9]{4,5}$ ]] || exit 2` before `pkill -f`.",
            )
        )
    if _FUSER_RE.search(script_text):
        findings.append(
            CheckFinding(
                code="INFER-RSI-E011",
                severity=Severity.ERROR,
                title="`fuser` on hosts with shared SFS/NFS mounts risks uninterruptible D-state",
                message=(
                    f"{label} invokes `fuser`, which traverses all mount points and can wedge "
                    "indefinitely in kernel D-state when shared SFS storage stalls."
                ),
                remediation="Inspect `/proc/*/fd` or `docker inspect` instead of `fuser`.",
            )
        )
    if _NPU_RESET_RE.search(script_text):
        findings.append(
            CheckFinding(
                code="INFER-RSI-E011",
                severity=Severity.ERROR,
                title="Card-level `npu-smi set -t reset` disrupts sibling die on dual-die Atlas A3",
                message=f"{label} resets a full dual-die A3 card, which terminates jobs on the sibling die.",
                remediation="Avoid card-level reset on shared hosts; select healthy unmounted dies.",
            )
        )
    if not findings:
        findings.append(
            CheckFinding(
                code="OPS_LAUNCHER_HYGIENE_OK",
                severity=Severity.OK,
                title="Launcher hygiene verified",
                message=f"{label}: no SIGKILL/fuser/card-reset hazards detected.",
            )
        )
    return ReportEnvelope.from_findings(domain="ops", action="audit-launcher", findings=findings)


def audit_decode_runtime_log(log_text: str, *, label: str = "<decode.log>") -> ReportEnvelope:
    """Detect post-capture synchronous static-kernel compilation stalls during serving (INFER-RSI-E012)."""
    findings: list[CheckFinding] = []
    lines = log_text.splitlines()
    serving_start_line: int | None = None
    post_capture_compiles: list[int] = []
    for idx, line in enumerate(lines, start=1):
        if serving_start_line is None and (
            "Application startup complete." in line
            or "Frozen npugraph_ex static kernel compilation" in line
            or '"POST /v1/' in line
        ):
            serving_start_line = idx
        elif serving_start_line is not None and (
            "static kernel compile start" in line
            or "Starting static kernel compilation" in line
        ):
            post_capture_compiles.append(idx)

    if post_capture_compiles:
        findings.append(
            CheckFinding(
                code="INFER-RSI-E012",
                severity=Severity.ERROR,
                title="Post-capture static kernel compilation stall during live serving",
                message=(
                    f"{label} triggered {len(post_capture_compiles)} synchronous `op_compiler` "
                    f"static-kernel compile(s) after serving started (line {serving_start_line}; "
                    f"compile lines: {post_capture_compiles[:5]}), causing 30s+ stop-the-world TTFT spikes."
                ),
                evidence={"serving_start_line": serving_start_line, "compile_lines": post_capture_compiles},
                remediation=(
                    "Apply post-capture `freeze_static_kernel_compilation()` (disarming "
                    "`static_kernel_compile` after `capture_model()` completes) and isolate "
                    "static-kernel output dirs per decode container."
                ),
            )
        )
    else:
        findings.append(
            CheckFinding(
                code="OPS_DECODE_NO_RUNTIME_SK_STALL",
                severity=Severity.OK,
                title="Zero post-capture static-kernel stalls",
                message=f"{label}: 0 static-kernel compilations detected after serving started.",
                evidence={"serving_start_line": serving_start_line},
            )
        )
    return ReportEnvelope.from_findings(
        domain="ops",
        action="audit-decode-log",
        findings=findings,
        data={"post_capture_compiles": len(post_capture_compiles)},
    )


def audit_reasoning_parser_config(
    tokenizer_config: dict[str, Any],
    *,
    reasoning_parser: str = "",
    enable_thinking: bool = True,
    label: str = "<vllm serve>",
) -> ReportEnvelope:
    """Detect missing ``--reasoning-parser`` when ``<think>``/``</think>`` are ``special: true`` (INFER-RSI-E013)."""
    decoder = tokenizer_config.get("added_tokens_decoder") or {}
    special_think_tokens: dict[str, str] = {}
    if isinstance(decoder, dict):
        for tid, meta in decoder.items():
            if not isinstance(meta, dict):
                continue
            content = str(meta.get("content") or "")
            if content in ("<think>", "</think>") and bool(meta.get("special")):
                special_think_tokens[content] = str(tid)

    findings: list[CheckFinding] = []
    if enable_thinking and special_think_tokens and not reasoning_parser.strip():
        findings.append(
            CheckFinding(
                code="INFER-RSI-E013",
                severity=Severity.ERROR,
                title="Thinking mode without `--reasoning-parser` silently strips special `</think>` delimiters",
                message=(
                    f"{label} enables thinking on a tokenizer that marks {sorted(special_think_tokens)} "
                    f"as `special: true` ({special_think_tokens}), but `--reasoning-parser` is unset. "
                    "vLLM's default `skip_special_tokens=True` strips `</think>` and glues chain-of-thought "
                    "directly onto the final answer, corrupting downstream parsers and benchmarks."
                ),
                evidence={"special_think_tokens": special_think_tokens, "reasoning_parser": reasoning_parser},
                remediation=(
                    "Pass `--reasoning-parser qwen3` (or the model's ParserEngine reasoning parser), which "
                    "automatically sets `skip_special_tokens=False` in `adjust_request()` and separates "
                    "`message.reasoning` / `usage.completion_tokens_details.reasoning_tokens` from `message.content`."
                ),
            )
        )
    else:
        findings.append(
            CheckFinding(
                code="OPS_REASONING_PARSER_OK",
                severity=Severity.OK,
                title="Reasoning parser configuration verified",
                message=(
                    f"{label}: reasoning_parser={reasoning_parser!r}, "
                    f"special_think_tokens={sorted(special_think_tokens)}, enable_thinking={enable_thinking}."
                ),
                evidence={"special_think_tokens": special_think_tokens, "reasoning_parser": reasoning_parser},
            )
        )
    return ReportEnvelope.from_findings(
        domain="ops",
        action="audit-reasoning-parser",
        findings=findings,
        data={"special_think_tokens": special_think_tokens, "reasoning_parser": reasoning_parser},
    )

