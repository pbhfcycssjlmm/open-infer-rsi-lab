#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Official Registered Linter (`launch_lint`): static launch & proxy anti-pattern gate.

Catches known silent SLA-killing or crashing combinations before any NPU boot:
  1. `LINT_MISSING_DEV_MODE_FOR_RESET`: `/reset_prefix_cache` or `--reset-url` used without `VLLM_SERVER_DEV_MODE=1`.
  2. `LINT_MBT_TOO_LARGE_A3`: `max-num-batched-tokens >= 32768` (causes A3 TTFT/throughput regression).
  3. `LINT_PROXY_BACKLOG_TOO_SMALL`: `ThreadingHTTPServer`/`HTTPServer` without `request_queue_size >= 128`.
  4. `LINT_PROXY_BLOCKING_SSE_READ`: blocking `read(8192)` / `read(4096)` used in HTTP proxy forwarding instead of `read1(...)`.
  5. `LINT_DISABLE_PREFIX_CACHING`: `--disable-prefix-caching` / `--no-enable-prefix-caching` / `enable_prefix_caching=False`.
  6. `LINT_TASK_QUEUE_ACLGRAPH_CONFLICT`: `TASK_QUEUE_ENABLE=2` combined with ACLGraph (missing `--enforce-eager`).
  7. `MODEL_PATH_UNMOUNTED`: literal absolute `--model` / `MODEL_PATH` not covered by any `docker run` mount prefix.
  8. `LINT_DOCKER_ENTRYPOINT_SKIPS_CANN_ENV`: `docker run --entrypoint bash/sh` skips image CANN `set_env.sh` without sourcing it (causes EZ1009).
  9. `LINT_A5_DEVMM_SVM_NOT_EXIST`: Atlas A5 (`Ascend950DT`) has no `/dev/devmm_svm`; explicit `--device=/dev/devmm_svm` fails container start.
  10. `LINT_A5_REQUIRES_PRIVILEGED`: Atlas A5 (`Ascend950DT`) `docker run` requires `--privileged` (else `507033 TsdOpen failed devId=0`).
"""
from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import json
import os
from pathlib import Path
import posixpath
import re
import shlex
from typing import Any

MIN_PROXY_BACKLOG = 128
MAX_SAFE_MBT_A3 = 32768


@dataclass(frozen=True)
class LintFinding:
    rule_id: str
    severity: str
    source: str
    message: str
    remediation: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _strip_comments(text: str, *, strip_docstrings: bool = False) -> str:
    body = text
    if strip_docstrings:
        body = re.sub(r'"""[\s\S]*?"""|\'\'\'[\s\S]*?\'\'\'', "", body)
    lines: list[str] = []
    for raw in body.splitlines():
        s = raw.strip()
        if s.startswith("#"):
            continue
        lines.append(raw)
    return "\n".join(lines)


def lint_launch_text(
    text: str,
    *,
    source: str = "<inline>",
    check_host_fs: bool = False,
    allow_mbt_ablation: bool = False,
    target_chip: str = "auto",
) -> list[LintFinding]:
    """Run static launch command / shell script lint rules against raw text."""
    findings: list[LintFinding] = []
    clean = _strip_comments(text)

    # Rule 1: /reset_prefix_cache or --reset-url requires VLLM_SERVER_DEV_MODE=1
    uses_reset = bool(re.search(r"(/reset_prefix_cache|--reset-url\b|--reset-urls\b)", clean))
    has_dev_mode = bool(re.search(r"\bVLLM_SERVER_DEV_MODE\s*=\s*['\"]?1['\"]?\b", clean))
    if uses_reset and not has_dev_mode:
        findings.append(LintFinding(
            rule_id="LINT_MISSING_DEV_MODE_FOR_RESET",
            severity="error",
            source=source,
            message="APC reset (`/reset_prefix_cache` or `--reset-url`) enabled without `VLLM_SERVER_DEV_MODE=1`.",
            remediation="Export `VLLM_SERVER_DEV_MODE=1` on every vLLM serve process so `/reset_prefix_cache` returns HTTP 200 instead of 404.",
        ))

    # Rule 2: max-num-batched-tokens >= 32768 degrades mixed online A3 performance
    for m in re.finditer(r"(?:--max[-_]num[-_]batched[-_]tokens|max_num_batched_tokens)\s*[=\s]\s*(\d+)", clean):
        val = int(m.group(1))
        if val >= MAX_SAFE_MBT_A3:
            findings.append(LintFinding(
                rule_id="LINT_MBT_TOO_LARGE_A3",
                severity="warning" if allow_mbt_ablation else "error",
                source=source,
                message=f"max-num-batched-tokens={val} (>= {MAX_SAFE_MBT_A3}) risks severe A3 mixed-online TTFT/TPOT degradation.",
                remediation=(
                    "Cap `--max-num-batched-tokens` below 32768 (e.g. 16384 or 8192) on Atlas A3, "
                    "or pass `--allow-mbt-ablation` ONLY for controlled A/B proof via `fast_ablation_runner`."
                ),
            ))

    # Rule 4: --disable-prefix-caching collapses shared-prefix SLA
    if re.search(
        r"(--disable-prefix-caching\b|--no-enable-prefix-caching\b|enable_prefix_caching\s*[:=]\s*False\b)",
        clean,
    ):
        findings.append(LintFinding(
            rule_id="LINT_DISABLE_PREFIX_CACHING",
            severity="error",
            source=source,
            message="Prefix caching is explicitly disabled (`--disable-prefix-caching`), which collapses shared-prefix RAG/Code-Agent SLA.",
            remediation="Remove `--disable-prefix-caching` and keep Automatic Prefix Caching (APC) enabled.",
        ))

    # Rule 5: TASK_QUEUE_ENABLE=2 conflicts with ACLGraph (when --enforce-eager is not set)
    has_tq2 = bool(re.search(r"\bTASK_QUEUE_ENABLE\s*=\s*['\"]?2['\"]?\b", clean))
    has_eager = bool(re.search(r"--enforce-eager\b|enforce_eager\s*[:=]\s*True\b", clean))
    if has_tq2 and not has_eager:
        findings.append(LintFinding(
            rule_id="LINT_TASK_QUEUE_ACLGRAPH_CONFLICT",
            severity="error",
            source=source,
            message="`TASK_QUEUE_ENABLE=2` conflicts with ACLGraph capture/replay (non-eager execution).",
            remediation="Use `TASK_QUEUE_ENABLE=1` (or unset) with ACLGraph, or add `--enforce-eager` only for debug runs.",
        ))

    # Rule 7: MODEL_PATH_UNMOUNTED (and optional --check-host-fs) in `docker run` launch scripts
    findings.extend(_check_docker_model_path_mounted(clean, source=source, check_host_fs=check_host_fs))

    # Rule 8: Overriding `docker run --entrypoint bash/sh` skips image CANN set_env.sh -> EZ1009
    joined_cmd = re.sub(r"\\\s*\n", " ", clean)
    if re.search(r"\bdocker\s+run\b", joined_cmd) and re.search(
        r"--entrypoint(?:\s*=|\s+)['\"]?(?:/bin/|/usr/bin/)?(?:bash|sh)['\"]?(?:\s|$)",
        joined_cmd,
    ):
        if not re.search(r"(?:source|\.)\s+\S*set_env\.(?:sh|bash)\b", joined_cmd):
            findings.append(LintFinding(
                rule_id="LINT_DOCKER_ENTRYPOINT_SKIPS_CANN_ENV",
                severity="error",
                source=source,
                message="`docker run --entrypoint bash/sh` bypasses the image entrypoint that sources CANN `set_env.sh` (causes EZ1009).",
                remediation="Keep the image default entrypoint, or explicitly `source /usr/local/Ascend/ascend-toolkit/set_env.sh` (and custom ops `set_env.bash`) before running vLLM.",
            ))

    # Rules 9 & 10: Atlas A5 (Ascend950DT) container guardrails (explicit --target-chip a5 -> error; auto-detected -> warning)
    chip_norm = (target_chip or "auto").strip().lower()
    is_a5_cmd = chip_norm == "a5" or (
        chip_norm == "auto"
        and bool(re.search(r"(?:\b950dt\b|ascend950|vllm[-_]ascend[^\s]*[-_]a5\b|[-_]a5[-_]\d{8})", joined_cmd, re.IGNORECASE))
    )
    if is_a5_cmd and re.search(r"\bdocker\s+run\b", joined_cmd):
        a5_sev = "error" if chip_norm == "a5" else "warning"
        if re.search(r"--device(?:=|\s+)/dev/devmm_svm\b", joined_cmd):
            findings.append(LintFinding(
                rule_id="LINT_A5_DEVMM_SVM_NOT_EXIST",
                severity=a5_sev,
                source=source,
                message="Atlas A5 (`Ascend950DT`) hosts do not expose `/dev/devmm_svm`; mounting it fails `docker run`.",
                remediation="Remove `--device=/dev/devmm_svm` on Atlas A5 and rely on `--privileged` + `ASCEND_RT_VISIBLE_DEVICES`.",
            ))
        if not re.search(r"(?:^|\s)--privileged(?:\s|$|=true)", joined_cmd):
            findings.append(LintFinding(
                rule_id="LINT_A5_REQUIRES_PRIVILEGED",
                severity=a5_sev,
                source=source,
                message="Atlas A5 (`Ascend950DT`) containers require `--privileged` to avoid `507033 TsdOpen failed devId=0`.",
                remediation="Add `--privileged` to `docker run` on Atlas A5 while isolating cards via `-e ASCEND_RT_VISIBLE_DEVICES=...`.",
            ))

    return findings


def _is_literal_abs_path(raw: str) -> bool:
    s = raw.strip().strip("'\"")
    return s.startswith("/") and "$" not in s and "`" not in s


def _expand_simple_vars(raw: str, literal_vars: dict[str, str]) -> str:
    def _sub(match: re.Match[str]) -> str:
        name = match.group(1) or match.group(2)
        return literal_vars.get(name, match.group(0))

    return re.sub(r"\$\{([A-Za-z_][A-Za-z0-9_]*)\}|\$([A-Za-z_][A-Za-z0-9_]*)", _sub, raw)


def _extract_docker_mounts(joined: str, literal_vars: dict[str, str]) -> list[tuple[str, str]]:
    """Return list of (host_src, container_target) literal absolute mount pairs."""
    mounts: list[tuple[str, str]] = []
    try:
        tokens = shlex.split(joined)
    except ValueError:
        tokens = joined.split()
    i = 0
    n = len(tokens)
    while i < n:
        tok = tokens[i]
        vol_spec = ""
        mount_spec = ""
        if tok in ("-v", "--volume") and i + 1 < n:
            vol_spec = tokens[i + 1]
            i += 2
        elif tok.startswith("--volume="):
            vol_spec = tok.split("=", 1)[1]
            i += 1
        elif tok.startswith("-v="):
            vol_spec = tok.split("=", 1)[1]
            i += 1
        elif tok == "--mount" and i + 1 < n:
            mount_spec = tokens[i + 1]
            i += 2
        elif tok.startswith("--mount="):
            mount_spec = tok.split("=", 1)[1]
            i += 1
        else:
            i += 1
            continue

        if vol_spec:
            expanded = _expand_simple_vars(vol_spec, literal_vars)
            parts = expanded.split(":")
            if len(parts) >= 2 and _is_literal_abs_path(parts[1]):
                host_src = posixpath.normpath(parts[0].strip()) if _is_literal_abs_path(parts[0]) else ""
                mounts.append((host_src, posixpath.normpath(parts[1].strip())))
        elif mount_spec:
            expanded = _expand_simple_vars(mount_spec, literal_vars)
            host_src = ""
            tgt = ""
            for item in expanded.split(","):
                if "=" not in item:
                    continue
                k, v = item.split("=", 1)
                ks = k.strip()
                if ks in ("source", "src") and _is_literal_abs_path(v):
                    host_src = posixpath.normpath(v.strip())
                elif ks in ("target", "dst", "destination") and _is_literal_abs_path(v):
                    tgt = posixpath.normpath(v.strip())
            if tgt:
                mounts.append((host_src, tgt))
    return mounts


def _resolve_host_path_for_mount(model_path: str, mounts: list[tuple[str, str]]) -> tuple[bool, str]:
    """Return (covered, resolved_host_path) preferring longest matching container mount prefix."""
    mp = posixpath.normpath(model_path)
    best: tuple[int, str, str] | None = None
    for host_src, tgt in mounts:
        if tgt == "/" or mp == tgt or mp.startswith(tgt + "/"):
            if best is None or len(tgt) > best[0]:
                best = (len(tgt), host_src, tgt)
    if best is None:
        return False, ""
    _, host_src, tgt = best
    if not host_src:
        return True, ""
    rel = posixpath.relpath(mp, tgt)
    host_resolved = host_src if rel == "." else posixpath.normpath(posixpath.join(host_src, rel))
    return True, host_resolved


def _check_docker_model_path_mounted(
    clean: str,
    *,
    source: str,
    check_host_fs: bool = False,
) -> list[LintFinding]:
    joined = re.sub(r"\\\s*\n", " ", clean)
    if not re.search(r"\bdocker\s+run\b", joined):
        return []

    literal_vars: dict[str, str] = {}
    for m in re.finditer(
        r"(?:^|[;\s])(?:export\s+|ENV\s+|-e\s+|--env(?:=|\s+))?['\"]?([A-Za-z_][A-Za-z0-9_]*)=['\"]?(/[^'\"\s$;`]+)['\"]?",
        joined,
    ):
        literal_vars[m.group(1)] = posixpath.normpath(m.group(2))

    mounts = _extract_docker_mounts(joined, literal_vars)
    mount_targets = [tgt for _, tgt in mounts]

    model_paths: list[str] = []
    seen: set[str] = set()

    def _add_candidate(raw_val: str) -> None:
        expanded = _expand_simple_vars(raw_val.strip().strip("'\""), literal_vars)
        if _is_literal_abs_path(expanded):
            norm = posixpath.normpath(expanded)
            if norm not in seen:
                seen.add(norm)
                model_paths.append(norm)

    for m in re.finditer(r"(?:--model)\s*(?:=|\s+)\s*(['\"]?)([^\s'\";]+)\1", joined):
        _add_candidate(m.group(2))
    # Also support positional `vllm serve <model_path_or_$VAR>` (when next token is not a flag)
    for m in re.finditer(r"\bvllm\s+serve\s+(['\"]?)([^\s'\";]+)\1", joined):
        tok = m.group(2).strip()
        if tok and not tok.startswith("-"):
            _add_candidate(tok)

    for key in ("MODEL_PATH", "MODEL"):
        if key in literal_vars:
            _add_candidate(literal_vars[key])

    findings: list[LintFinding] = []
    for mp in model_paths:
        covered, host_path = _resolve_host_path_for_mount(mp, mounts)
        if not covered:
            findings.append(LintFinding(
                rule_id="MODEL_PATH_UNMOUNTED",
                severity="error",
                source=source,
                message=(
                    f"Literal model path `{mp}` is not covered by any `docker run` mount "
                    f"(mounts: {mount_targets or ['<none>']})."
                ),
                remediation=f"Add `-v {mp}:{mp}:ro` to `docker run` so the model directory is visible inside the container.",
            ))
        elif check_host_fs and host_path:
            hp = Path(host_path)
            if not hp.exists() or (hp.is_dir() and not any(hp.iterdir())):
                findings.append(LintFinding(
                    rule_id="MODEL_HOST_DIR_EMPTY_OR_MISSING",
                    severity="error",
                    source=source,
                    message=f"Mounted host model path `{host_path}` (container `{mp}`) is missing or empty.",
                    remediation=f"Verify model weights exist at host path `{host_path}` or fix the `-v <host>:{mp}:ro` source path.",
                ))
    return findings


def lint_proxy_text(text: str, *, source: str = "<proxy>") -> list[LintFinding]:
    """Run static HTTP proxy anti-pattern rules (backlog & blocking SSE read)."""
    findings: list[LintFinding] = []
    clean = _strip_comments(text, strip_docstrings=True)

    # Rule 3a: ThreadingHTTPServer / HTTPServer backlog check
    uses_http_server = bool(re.search(r"\b(ThreadingHTTPServer|HTTPServer)\b", clean))
    if uses_http_server:
        q_matches = list(re.finditer(r"\brequest_queue_size\s*=\s*([A-Za-z_][A-Za-z0-9_]*|\d+)", clean))
        if not q_matches:
            findings.append(LintFinding(
                rule_id="LINT_PROXY_BACKLOG_TOO_SMALL",
                severity="error",
                source=source,
                message="HTTP server inherits stdlib default `request_queue_size = 5` (< 128), causing SYN drops at high concurrency.",
                remediation="Set `request_queue_size = 1024` (at least 128) on the `ThreadingHTTPServer` subclass.",
            ))
        else:
            for qm in q_matches:
                raw_val = qm.group(1)
                if raw_val.isdigit() and int(raw_val) < MIN_PROXY_BACKLOG:
                    findings.append(LintFinding(
                        rule_id="LINT_PROXY_BACKLOG_TOO_SMALL",
                        severity="error",
                        source=source,
                        message=f"Proxy `request_queue_size = {raw_val}` (< {MIN_PROXY_BACKLOG}) risks SYN drops under burst load.",
                        remediation="Increase `request_queue_size` to at least 128 (recommended 1024).",
                    ))

    # Rule 3b: Blocking resp.read(8192) / resp.read(4096) in streaming SSE forwarding
    if re.search(r"\bresp\.read\(\s*(?:8192|4096|16384|32768)\s*\)", clean):
        findings.append(LintFinding(
            rule_id="LINT_PROXY_BLOCKING_SSE_READ",
            severity="error",
            source=source,
            message="Proxy uses blocking `resp.read(N)` which buffers SSE tokens until full chunk/EOF and inflates TTFT.",
            remediation="Replace `resp.read(N)` with non-blocking `resp.read1(4096)` and immediately `wfile.flush()` per chunk.",
        ))

    return findings


def lint_all(
    *,
    cmd: str = "",
    scripts: list[str | Path] | None = None,
    proxy_files: list[str | Path] | None = None,
    check_host_fs: bool = False,
    allow_mbt_ablation: bool = False,
    target_chip: str = "auto",
) -> dict[str, Any]:
    """Run all launch & proxy lint checks and return a structured report."""
    findings: list[LintFinding] = []
    if cmd.strip():
        findings.extend(
            lint_launch_text(
                cmd,
                source="<cmd>",
                check_host_fs=check_host_fs,
                allow_mbt_ablation=allow_mbt_ablation,
                target_chip=target_chip,
            )
        )
        findings.extend(lint_proxy_text(cmd, source="<cmd>"))
    for sp in scripts or ():
        p = Path(sp)
        text = p.read_text(encoding="utf-8", errors="replace")
        findings.extend(
            lint_launch_text(
                text,
                source=str(p),
                check_host_fs=check_host_fs,
                allow_mbt_ablation=allow_mbt_ablation,
                target_chip=target_chip,
            )
        )
        if p.suffix == ".py":
            findings.extend(lint_proxy_text(text, source=str(p)))
    for pp in proxy_files or ():
        p = Path(pp)
        text = p.read_text(encoding="utf-8", errors="replace")
        findings.extend(lint_proxy_text(text, source=str(p)))
    errors = [f for f in findings if f.severity == "error"]
    warnings = [f for f in findings if f.severity != "error"]
    return {
        "ok": len(errors) == 0,
        "verdict": "LAUNCH_LINT_OK" if not errors else "LAUNCH_LINT_BLOCKED",
        "error_count": len(errors),
        "warning_count": len(warnings),
        "findings": [f.to_dict() for f in findings],
    }


def _main_impl(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Static linter for vLLM/Ascend launch scripts and HTTP proxies.")
    ap.add_argument("--cmd", default="", help="Inline launch command string to lint")
    ap.add_argument("--script", action="append", default=[], help="Launch shell/Python script file path (repeatable)")
    ap.add_argument("--proxy-file", action="append", default=[], help="Proxy Python/config file path (repeatable)")
    ap.add_argument("--check-host-fs", action="store_true", help="Stat resolved host mount directory for --model to catch missing/empty host dirs")
    ap.add_argument("--allow-mbt-ablation", action="store_true", help="Downgrade LINT_MBT_TOO_LARGE_A3 to warning for justified A/B ablation runs")
    ap.add_argument("--target-chip", choices=("auto", "a3", "a5", "gpu"), default="auto", help="Target hardware chip for hardware-scoped lint rules (default auto)")
    ap.add_argument("--json", action="store_true", help="Emit structured JSON report")
    args = ap.parse_args(argv)

    if not args.cmd and not args.script and not args.proxy_file:
        ap.error("Specify at least one of --cmd, --script, or --proxy-file")

    report = lint_all(
        cmd=args.cmd,
        scripts=args.script,
        proxy_files=args.proxy_file,
        check_host_fs=args.check_host_fs,
        allow_mbt_ablation=args.allow_mbt_ablation,
        target_chip=args.target_chip,
    )
    if args.json:
        print(json.dumps(report, ensure_ascii=False, indent=2))
    else:
        print(f"[{report['verdict']}] errors={report['error_count']} warnings={report['warning_count']}")
        for f in report["findings"]:
            print(f"  - [{f['severity'].upper()}] {f['rule_id']} ({f['source']}): {f['message']}")
            print(f"    Fix: {f['remediation']}")
    return 0 if report["ok"] else 2


def main(argv: list[str] | None = None) -> int:
    if os.environ.get("INFER_RSI_PROFILE_LOG", "").strip().lower() not in {"0", "off", "false", "none"}:
        try:
            from infer_rsi.ops.tool_kb_profiler import profile_cli_main
            return profile_cli_main("launch_lint", _main_impl, argv)
        except ImportError:
            pass
    return _main_impl(argv)


if __name__ == "__main__":
    raise SystemExit(main())
