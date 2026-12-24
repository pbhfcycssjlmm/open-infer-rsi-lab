# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Zero-Ad-Hoc-Script Registry & Immutable Run-Manifest Archive (`infer_rsi.ops.run_archive`).

Anti-rot governance enforcing two invariants:
  1. Every executable runner MUST be registered in `SCRIPT_REGISTRY.json` (no ad-hoc scripts).
  2. Every experiment invocation archives its exact temporary parameters, git provenance,
     hardware fingerprint, and measured metrics as an immutable Run-Manifest for post-hoc
     single-variable fairness auditing (`diff_run_manifests`).
"""
from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
from typing import Any

REGISTRY_PATH = Path(__file__).resolve().parent / "SCRIPT_REGISTRY.json"
_PRIV_IP_RE = re.compile(r"\b(?:10\.\d{1,3}|192\.168|172\.(?:1[6-9]|2\d|3[01]))\.\d{1,3}\.\d{1,3}\b")
_LOCAL_HOME_RE = re.compile(r"/(?:Users|home)/[A-Za-z0-9_.-]+/")


def load_script_registry(registry_path: Path = REGISTRY_PATH) -> dict[str, Any]:
    return json.loads(registry_path.read_text(encoding="utf-8"))


def verify_registered_script(
    script_id: str,
    *,
    repo_root: Path | None = None,
    registry_path: Path = REGISTRY_PATH,
) -> dict[str, Any]:
    """Fail-closed check ensuring `script_id` is registered, active, and present on disk."""
    reg = load_script_registry(registry_path)
    scripts = reg.get("scripts", {})
    if script_id not in scripts:
        raise ValueError(f"Unregistered script_id={script_id!r}; register in SCRIPT_REGISTRY.json first.")
    entry = scripts[script_id]
    if entry.get("status") != "active":
        raise ValueError(f"Script {script_id!r} has status={entry.get('status')!r}; only 'active' runners may execute.")
    sha256 = ""
    if repo_root is not None:
        fp = repo_root / entry["path"]
        if not fp.is_file():
            raise FileNotFoundError(f"Registered script {script_id!r} missing on disk: {entry['path']}")
        sha256 = hashlib.sha256(fp.read_bytes()).hexdigest()[:16]
    return {"script_id": script_id, **entry, "script_sha256": sha256}


def check_retired_flags(
    params_snapshot: dict[str, Any],
    *,
    registry_path: Path = REGISTRY_PATH,
) -> list[dict[str, str]]:
    """Circuit-breaker detecting any retired/harmful flag inside a Run-Spec or env snapshot."""
    retired = load_script_registry(registry_path).get("retired_flags", {})
    blob = json.dumps(params_snapshot, ensure_ascii=False)
    hits: list[dict[str, str]] = []
    for flag, reason in retired.items():
        if flag in blob:
            # Allow explicit disabled form `"FLAG": "0"` only if not enabled
            env_map = params_snapshot.get("env_vars", {}) if isinstance(params_snapshot, dict) else {}
            if isinstance(env_map, dict) and str(env_map.get(flag, "")).strip() in ("0", "false", "False"):
                continue
            hits.append({"flag": flag, "reason": reason})
    return hits


def _sanitize_value(val: Any) -> Any:
    if isinstance(val, str):
        val = _PRIV_IP_RE.sub("<REDACTED_IP>", val)
        val = _LOCAL_HOME_RE.sub("<REDACTED_HOME>/", val)
        return val
    if isinstance(val, dict):
        return {k: _sanitize_value(v) for k, v in val.items()}
    if isinstance(val, list):
        return [_sanitize_value(v) for v in val]
    return val


def archive_run_manifest(
    *,
    run_id: str,
    script_id: str,
    code_provenance: dict[str, Any],
    hardware_fingerprint: dict[str, Any],
    params_snapshot: dict[str, Any],
    result_summary: dict[str, Any],
    archive_dir: Path | str,
    repo_root: Path | None = None,
    allow_retired_flags: bool = False,
) -> Path:
    """Validate script registration + retired-flag breaker, then persist immutable Run-Manifest."""
    meta = verify_registered_script(script_id, repo_root=repo_root)
    retired_hits = check_retired_flags(params_snapshot)
    if retired_hits and not allow_retired_flags:
        names = ", ".join(h["flag"] for h in retired_hits)
        raise ValueError(f"Retired flag circuit-breaker triggered for {run_id}: {names}")

    now = datetime.now(timezone.utc)
    day_dir = Path(archive_dir) / now.strftime("%Y%m%d")
    day_dir.mkdir(parents=True, exist_ok=True)
    record = _sanitize_value(
        {
            "schema_version": "1.0",
            "run_id": run_id,
            "archived_at_utc": now.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "script_id": script_id,
            "script_path": meta["path"],
            "script_sha256": meta["script_sha256"],
            "code_provenance": code_provenance,
            "hardware_fingerprint": hardware_fingerprint,
            "params_snapshot": params_snapshot,
            "result_summary": result_summary,
        }
    )
    out_path = day_dir / f"{run_id}.json"
    out_path.write_text(json.dumps(record, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    ledger = Path(archive_dir) / "ledger.jsonl"
    summary_line = {
        "run_id": run_id,
        "archived_at_utc": record["archived_at_utc"],
        "script_id": script_id,
        "git_sha": record["code_provenance"].get("git_sha", ""),
        "hardware_profile": record["hardware_fingerprint"].get("hardware_profile", ""),
        "image_tag": record["hardware_fingerprint"].get("image_tag", ""),
        "topology": record["params_snapshot"].get("topology", ""),
        "manifest_path": str(out_path.relative_to(Path(archive_dir))),
    }
    with ledger.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(summary_line, ensure_ascii=False) + "\n")
    return out_path


def diff_run_manifests(
    manifest_a: dict[str, Any],
    manifest_b: dict[str, Any],
    *,
    allowed_diff_keys: tuple[str, ...] = (),
) -> dict[str, Any]:
    """Post-hoc single-variable audit comparing two archived Run-Manifests."""
    diffs: dict[str, dict[str, Any]] = {}
    controls = (
        ("script_id", manifest_a.get("script_id"), manifest_b.get("script_id")),
        ("git_sha", manifest_a.get("code_provenance", {}).get("git_sha"), manifest_b.get("code_provenance", {}).get("git_sha")),
        ("hardware_profile", manifest_a.get("hardware_fingerprint", {}).get("hardware_profile"), manifest_b.get("hardware_fingerprint", {}).get("hardware_profile")),
        ("image_tag", manifest_a.get("hardware_fingerprint", {}).get("image_tag"), manifest_b.get("hardware_fingerprint", {}).get("image_tag")),
        ("model_id", manifest_a.get("hardware_fingerprint", {}).get("model_id"), manifest_b.get("hardware_fingerprint", {}).get("model_id")),
    )
    for key, va, vb in controls:
        if va != vb:
            diffs[key] = {"a": va, "b": vb}

    pa = manifest_a.get("params_snapshot", {})
    pb = manifest_b.get("params_snapshot", {})
    for key in sorted(set(pa) | set(pb)):
        if pa.get(key) != pb.get(key):
            diffs[f"params.{key}"] = {"a": pa.get(key), "b": pb.get(key)}

    allowed = set(allowed_diff_keys)
    unexpected = sorted(k for k in diffs if k not in allowed)
    return {
        "run_a": manifest_a.get("run_id", ""),
        "run_b": manifest_b.get("run_id", ""),
        "diff_count": len(diffs),
        "diffs": diffs,
        "unexpected_diffs": unexpected,
        "apples_to_apples_ok": len(unexpected) == 0 if allowed else len(diffs) <= 1,
    }


def audit_unregistered_scripts(
    repo_root: Path,
    *,
    registry_path: Path = REGISTRY_PATH,
) -> list[dict[str, Any]]:
    """Anti-rot Gate 9: fail if any executable runner under scripts/ or bench/runners/ is unregistered."""
    reg = load_script_registry(registry_path)
    registered_paths = {e["path"] for e in reg.get("scripts", {}).values()}
    issues: list[dict[str, Any]] = []
    for sid, entry in reg.get("scripts", {}).items():
        fp = repo_root / entry["path"]
        if entry.get("status") == "active" and not fp.is_file():
            issues.append({"severity": "error", "check": "REGISTERED_SCRIPT_MISSING", "file": entry["path"], "message": f"Active script {sid!r} not found on disk."})
    for scan_dir in (repo_root / "scripts", repo_root / "infer_rsi" / "bench" / "runners"):
        if not scan_dir.is_dir():
            continue
        for p in sorted(scan_dir.rglob("*")):
            if not p.is_file() or p.name.startswith("__") or p.suffix not in (".sh", ".py"):
                continue
            rel = str(p.relative_to(repo_root))
            if rel not in registered_paths:
                issues.append({"severity": "error", "check": "UNREGISTERED_AD_HOC_SCRIPT", "file": rel, "message": f"Unregistered script {rel}; register in SCRIPT_REGISTRY.json or delete."})
    return issues
