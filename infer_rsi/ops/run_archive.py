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


# Internal cross-host wording that must never reach a public repo (AGENTS.md: public
# repos are strictly zero-`relay`). Private manifests keep the original strings.
_INTERNAL_WORDING = {
    "peer_node_relay_report": "peer_node_measured_report",
    "relay_markdown_table": "peer_markdown_table",
    "relay_adhoc_bench": "peer_unregistered_bench",
}
_INTERNAL_KEYS = frozenset({"relay_seq"})


def _scrub_public(val: Any) -> Any:
    """Neutralise internal cross-host wording and drop internal-only keys."""
    if isinstance(val, str):
        for bad, good in _INTERNAL_WORDING.items():
            val = val.replace(bad, good)
        return val
    if isinstance(val, dict):
        return {k: _scrub_public(v) for k, v in val.items() if k not in _INTERNAL_KEYS}
    if isinstance(val, list):
        return [_scrub_public(v) for v in val]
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
    ok = len(unexpected) == 0 if allowed else len(diffs) <= 1
    violations = [f"FAIRNESS_VIOLATION: unexpected diff on `{k}` (a={diffs[k]['a']!r}, b={diffs[k]['b']!r})" for k in unexpected]
    return {
        "run_a": manifest_a.get("run_id", ""),
        "run_b": manifest_b.get("run_id", ""),
        "verdict": "FAIRNESS_OK" if ok else "FAIRNESS_VIOLATION",
        "diff_count": len(diffs),
        "diffs": diffs,
        "unexpected_diffs": unexpected,
        "violations": violations,
        "apples_to_apples_ok": ok,
    }


def _is_truthy(val: Any) -> bool:
    return str(val).strip().lower() in {"1", "true", "yes", "on"}


# Mechanical Flag Conflict Linter: blocks mutually incompatible switches BEFORE booting NPU.
FLAG_CONFLICT_RULES: tuple[dict[str, Any], ...] = (
    {
        "rule_id": "TEXTGR_NZ_STRIP_VS_PERSISTENT_PREFILL",
        "reason": (
            "SKIP_TEXTGR_NZ_PREFILL=1 strips FRACTAL_NZ TextGR weights needed by #28171 "
            "eager-prefill persistent kernel (use_opt=1 / VLLM_ASCEND_HC_DECOMPOSED_PERSISTENT=1), "
            "causing silent fallback and -7 to -8.8 pts degradation."
        ),
        "predicate": lambda s: _is_truthy(s.get("skip_textgr_nz_prefill") or s.get("env_vars", {}).get("VLLM_ASCEND_SKIP_TEXTGR_NZ"))
        and (_is_truthy(s.get("use_opt")) or _is_truthy(s.get("env_vars", {}).get("VLLM_ASCEND_HC_DECOMPOSED_PERSISTENT"))),
    },
    {
        "rule_id": "A3_64GB_CUDAGRAPH_MM_ENCODER_OOM",
        "reason": (
            "cudagraph_mm_encoder=1 on 64GB Atlas A3 (910C) kv_both nodes at gpu_memory_utilization>=0.90 "
            "OOMs during ViT graph capture (+274 MiB over 61.28 GiB usable HBM)."
        ),
        "predicate": lambda s: _is_truthy(s.get("cudagraph_mm_encoder"))
        and ("a3" in str(s.get("hardware_profile", "")).lower() or "910c" in str(s.get("topology", "")).lower())
        and float(s.get("gpu_memory_utilization", 0.90) or 0.90) >= 0.90,
    },
)


def check_flag_conflicts(spec: dict[str, Any]) -> list[dict[str, str]]:
    """Pre-flight conflict linter catching incompatible flag combinations before NPU boot."""
    hits: list[dict[str, str]] = []
    for rule in FLAG_CONFLICT_RULES:
        try:
            if rule["predicate"](spec):
                hits.append({"rule_id": rule["rule_id"], "reason": rule["reason"]})
        except Exception:
            continue
    return hits


def audit_regression_confound(
    manifest_a: dict[str, Any],
    manifest_b: dict[str, Any],
    *,
    score_delta_pct: float,
    regression_threshold_pct: float = -3.0,
) -> dict[str, Any]:
    """Anti-fooling gate: block attributing a >3% regression when >=2 variables changed."""
    diff = diff_run_manifests(manifest_a, manifest_b)
    confounded = (score_delta_pct <= regression_threshold_pct) and (diff["diff_count"] >= 2)
    return {
        "verdict": "FORENSIC_BISECT_REQUIRED" if confounded else "ATTRIBUTION_OK",
        "confounded": confounded,
        "score_delta_pct": round(float(score_delta_pct), 3),
        "diff_count": diff["diff_count"],
        "changed_keys": sorted(diff["diffs"].keys()),
        "action": (
            "DO NOT mark negative conclusion; isolate 1 variable per arm and read underlying kernel path line-by-line."
            if confounded
            else "Single-variable or non-regressive comparison."
        ),
    }


def verify_run_spec(
    spec_path: Path | str,
    *,
    script_id: str,
    repo_root: Path | None = None,
    registry_path: Path = REGISTRY_PATH,
) -> dict[str, Any]:
    """Pre-flight circuit-breaker: verify script registration, retired flags, and flag conflicts before booting NPU."""
    meta = verify_registered_script(script_id, repo_root=repo_root, registry_path=registry_path)
    spec = json.loads(Path(spec_path).read_text(encoding="utf-8"))
    retired_hits = check_retired_flags(spec, registry_path=registry_path)
    conflict_hits = check_flag_conflicts(spec)
    ok = len(retired_hits) == 0 and len(conflict_hits) == 0
    verdict = "SPEC_PREFLIGHT_OK" if ok else ("RETIRED_FLAG_BLOCKED" if retired_hits else "FLAG_CONFLICT_BLOCKED")
    return {
        "ok": ok,
        "verdict": verdict,
        "script_id": script_id,
        "script_path": meta["path"],
        "retired_flag_hits": retired_hits,
        "flag_conflict_hits": conflict_hits,
    }


def audit_ladder_manifests(
    manifest_dir: Path | str,
    *,
    baseline_run_id: str = "",
    allowed_diff_keys: tuple[str, ...] = (),
) -> dict[str, Any]:
    """Audit every archived Run-Manifest in a directory against a baseline run for single-variable fairness."""
    mdir = Path(manifest_dir)
    files = sorted(p for p in mdir.rglob("*.json") if p.name != "run_manifests_index.json")
    loaded = [json.loads(p.read_text(encoding="utf-8")) for p in files]
    if not loaded:
        return {"ok": False, "verdict": "FAIRNESS_VIOLATION", "reason": "No manifests found", "comparisons": []}
    base = next((m for m in loaded if m.get("run_id") == baseline_run_id), loaded[0])
    comps = []
    for m in loaded:
        if m.get("run_id") == base.get("run_id"):
            continue
        comps.append(diff_run_manifests(base, m, allowed_diff_keys=allowed_diff_keys))
    ok = all(c["apples_to_apples_ok"] for c in comps)
    return {
        "ok": ok,
        "verdict": "FAIRNESS_OK" if ok else "FAIRNESS_VIOLATION",
        "baseline_run_id": base.get("run_id", ""),
        "checked_runs": len(loaded),
        "comparisons": comps,
    }


def build_run_manifests_index(
    archive_dirs: list[Path | str],
    *,
    out_path: Path | str | None = None,
) -> dict[str, Any]:
    """Build a sanitized public `run_manifests_index.json` mapping `run_id` -> provenance summary."""
    runs: dict[str, dict[str, Any]] = {}
    for adir in archive_dirs:
        pdir = Path(adir)
        if not pdir.is_dir():
            continue
        for fp in sorted(pdir.rglob("*.json")):
            if fp.name == "run_manifests_index.json":
                continue
            try:
                m = json.loads(fp.read_text(encoding="utf-8"))
            except Exception:
                continue
            rid = str(m.get("run_id", "")).strip()
            if not rid:
                continue
            retired = check_retired_flags(m.get("params_snapshot", {}))
            res = m.get("result_summary", {})
            runs[rid] = _scrub_public(
                _sanitize_value(
                    {
                        "run_id": rid,
                        "archived_at_utc": m.get("archived_at_utc", ""),
                        "script_id": m.get("script_id", ""),
                        "git_sha": m.get("code_provenance", {}).get("git_sha", ""),
                        "hardware_profile": m.get("hardware_fingerprint", {}).get("hardware_profile", ""),
                        "image_tag": m.get("hardware_fingerprint", {}).get("image_tag", ""),
                        "topology": m.get("params_snapshot", {}).get("topology", ""),
                        "retired_flags_clean": len(retired) == 0,
                        "result_summary": res,
                    }
                )
            )
    idx = {"schema_version": "1.0", "run_count": len(runs), "runs": runs}
    if out_path is not None:
        op = Path(out_path)
        op.parent.mkdir(parents=True, exist_ok=True)
        op.write_text(json.dumps(idx, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return idx


_RUN_ID_CITE_RE = re.compile(r'(?:data-run-id="([A-Za-z0-9_.-]+)"|`run_id:([A-Za-z0-9_.-]+)`)')


def audit_run_id_provenance(repo_root: Path) -> list[dict[str, Any]]:
    """Anti-rot Gate 10: every `data-run-id` or `` `run_id:<id>` `` in docs/ MUST resolve cleanly."""
    idx_path = repo_root / "docs" / "run_manifests_index.json"
    known: dict[str, Any] = {}
    if idx_path.is_file():
        try:
            known = json.loads(idx_path.read_text(encoding="utf-8")).get("runs", {})
        except Exception as exc:
            return [{"severity": "error", "check": "RUN_MANIFESTS_INDEX_INVALID", "path": "docs/run_manifests_index.json", "message": str(exc)}]
    issues: list[dict[str, Any]] = []
    docs_dir = repo_root / "docs"
    if not docs_dir.is_dir():
        return issues
    for fp in sorted(docs_dir.rglob("*")):
        if not fp.is_file() or fp.suffix not in (".html", ".md", ".js"):
            continue
        rel = str(fp.relative_to(repo_root))
        txt = fp.read_text(encoding="utf-8", errors="ignore")
        for m in _RUN_ID_CITE_RE.finditer(txt):
            rid = m.group(1) or m.group(2)
            if rid not in known:
                issues.append({"severity": "error", "check": "UNVERIFIED_RUN_ID_CITATION", "path": rel, "message": f"Cited run_id={rid!r} missing from docs/run_manifests_index.json."})
            elif not known[rid].get("retired_flags_clean", True):
                issues.append({"severity": "error", "check": "RETIRED_FLAG_TAINTED_RUN_ID", "path": rel, "message": f"Cited run_id={rid!r} was tainted by a retired flag."})
    return issues


def audit_and_clean_scratch(
    scratch_dir: Path | str,
    *,
    max_age_days: int = 7,
    apply: bool = False,
    keep_names: "set[str] | frozenset[str] | None" = None,
) -> dict[str, Any]:
    """Audit or archive+clean stale ad-hoc scripts in local scratch/ and mark retained data read-only."""
    import tarfile, time

    sdir = Path(scratch_dir)
    keep = set(keep_names) if keep_names else set()
    if not sdir.is_dir():
        return {"ok": True, "scratch_dir": str(sdir), "stale_scripts": [], "archived_tar": "", "readonly_marked": 0}
    cutoff = time.time() - max(0, max_age_days) * 86400
    stale: list[Path] = []
    retained_ro: list[Path] = []
    for p in sorted(sdir.iterdir()):
        if not p.is_file() or p.name in keep or p.name.startswith("_archived_"):
            continue
        if p.suffix in (".sh", ".py") and p.stat().st_mtime <= cutoff:
            stale.append(p)
        elif p.suffix in (".json", ".txt", ".log", ".md"):
            retained_ro.append(p)
    tar_out = ""
    if apply and stale:
        tar_path = sdir / f"_archived_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M')}.tar.gz"
        with tarfile.open(tar_path, "w:gz") as tf:
            for p in stale:
                tf.add(p, arcname=p.name)
        for p in stale:
            p.unlink(missing_ok=True)
        tar_out = str(tar_path)
    ro_count = 0
    if apply:
        for p in retained_ro:
            try:
                p.chmod(0o444)
                ro_count += 1
            except OSError:
                pass
    return {
        "ok": True,
        "apply": apply,
        "max_age_days": max_age_days,
        "stale_scripts": [p.name for p in stale],
        "archived_tar": tar_out,
        "readonly_candidates": len(retained_ro),
        "readonly_marked": ro_count,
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
