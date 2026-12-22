# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""Fingerprint-level pre-flight drift detector & customer release seal tool."""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

from infer_rsi.ops.docs_sync import resolve_repo_root

MANUAL_PATH = "docs/source/developer_guide/qwen4/qwen4_ops_troubleshoot_manual.md"

DEFAULT_UPSTREAM_MODULES: tuple[str, ...] = (
    "vllm_ascend.attention.gdn_attn_builder",
    "vllm_ascend.attention.fa3_backend",
    "vllm_ascend.worker.v2.worker",
    "vllm_ascend.models.qwen4_exp_mtp",
    "vllm_ascend.patch.worker.patch_dflash",
    "vllm.v1.spec_decode.dflash",
)

DEFAULT_INFER_RSI_FILES: tuple[str, ...] = (
    "infer_rsi/patch/platform/patch_mm_opt/qwen4_patch_registry.py",
    "infer_rsi/patch/platform/patch_mm_opt/qwen4_backbone_opt.py",
    "infer_rsi/patch/platform/patch_mm_opt/_backbone_gdn.py",
    "tools/mm_bench/auto_rsi_pipeline.py",
    "tools/mm_bench/infer_soak_guard.py",
    "docs/source/scripts/models/qwen4-35b-a3b/a3/w4a8/run_pd.sh",
)

DRIFT_IMPACT_RULES: dict[str, dict[str, Any]] = {
    "cann_version": {
        "error_codes": ["INFER-RSI-E005", "INFER-RSI-E007"],
        "manual_anchors": [f"{MANUAL_PATH}#infer-rsi-e005", f"{MANUAL_PATH}#infer-rsi-e007"],
        "action": (
            "CANN toolkit version changed: verify ACLNN_CACHE_LIMIT=2048 MALLOC_ARENA_MAX=4 RSS slope "
            "(E005) and run c=4 spec-decode compatibility smoke for open DMTP weights (E007)."
        ),
        "verify_cmd": "python3 tools/mm_bench/auto_rsi_pipeline.py safety-guard --spec-mode dmtp --max-num-seqs 12 --max-model-len 65536 --max-num-batched-tokens 2048",
    },
    "hdk_driver_version": {
        "error_codes": ["INFER-RSI-E007", "INFER-RSI-E008"],
        "manual_anchors": [f"{MANUAL_PATH}#infer-rsi-e007", f"{MANUAL_PATH}#infer-rsi-e008"],
        "action": "HDK Driver version changed: never mix pre/post-upgrade benchmark deltas; re-certify parallel A/B equivalence.",
        "verify_cmd": "python3 tools/mm_bench/auto_rsi_pipeline.py preflight",
    },
    "vllm_ascend.attention.gdn_attn_builder": {
        "error_codes": ["INFER-RSI-E001"],
        "manual_anchors": [f"{MANUAL_PATH}#infer-rsi-e001"],
        "action": (
            "Upstream GDN attention builder changed (SHA-256 drift): inspect real source diff & run "
            "qwen4_patch_registry --audit-layers to verify whether PR #25863 is native or bridge stays active."
        ),
        "verify_cmd": "python3 -m infer_rsi.patch.platform.patch_mm_opt.qwen4_patch_registry --audit-layers",
    },
    "vllm_ascend.attention.fa3_backend": {
        "error_codes": ["INFER-RSI-E004"],
        "manual_anchors": [f"{MANUAL_PATH}#infer-rsi-e004"],
        "action": "Upstream FA3 backend changed: re-verify DFLASH_FA3=0 isolation in disaggregated PD Mooncake mode (0x2a).",
        "verify_cmd": "python3 tools/mm_bench/auto_rsi_pipeline.py safety-guard --spec-mode dmtp --pd-mode",
    },
    "vllm_ascend.worker.v2.worker": {
        "error_codes": ["INFER-RSI-E008"],
        "manual_anchors": [f"{MANUAL_PATH}#infer-rsi-e008"],
        "action": "Upstream NPUWorker changed: check PR #26135 ACLGraph recapture auto-yield and worker patch compatibility.",
        "verify_cmd": "python3 -m infer_rsi.patch.platform.patch_mm_opt.qwen4_patch_registry --audit-layers",
    },
    "vllm.v1.spec_decode.dflash": {
        "error_codes": ["INFER-RSI-E006"],
        "manual_anchors": [f"{MANUAL_PATH}#infer-rsi-e006"],
        "action": "Upstream DFlash speculator changed: verify PR #75580 FULL ACLGraph capture sizes cover max concurrency.",
        "verify_cmd": "python3 tools/mm_bench/auto_rsi_pipeline.py preflight",
    },
}


def sha256_file(path: Path) -> str | None:
    try:
        h = hashlib.sha256()
        with path.open("rb") as fh:
            for chunk in iter(lambda: fh.read(65536), b""):
                h.update(chunk)
        return h.hexdigest()
    except OSError:
        return None


def _read_first_existing(paths: list[Path], max_bytes: int = 2048) -> str | None:
    for p in paths:
        try:
            if p.is_file():
                txt = p.read_text(encoding="utf-8", errors="ignore")[:max_bytes].strip()
                if txt:
                    return txt.splitlines()[0].strip()
        except OSError:
            continue
    return None


def _detect_cann_version() -> str:
    env_home = os.environ.get("ASCEND_TOOLKIT_HOME", "/usr/local/Ascend/ascend-toolkit/latest")
    cands = [
        Path(env_home) / "version.cfg",
        Path(env_home) / "aarch64-linux" / "ascend_toolkit_install.info",
        Path(env_home) / "x86_64-linux" / "ascend_toolkit_install.info",
        Path("/usr/local/Ascend/ascend-toolkit/latest/version.cfg"),
    ]
    for p in cands:
        try:
            if p.is_file():
                for line in p.read_text(encoding="utf-8", errors="ignore").splitlines():
                    low = line.lower()
                    if "version=" in low or "runtime_running_version" in low:
                        return line.strip()
                first = p.read_text(encoding="utf-8", errors="ignore").splitlines()[0].strip()
                if first:
                    return first
        except OSError:
            continue
    return "unavailable"


def _detect_driver_version() -> str:
    return _read_first_existing([
        Path("/usr/local/Ascend/driver/version.info"),
        Path("/etc/ascend_install.info"),
    ]) or "unavailable"


def resolve_module_source_path(mod_name: str) -> Path | None:
    """Resolve a dotted module path to its .py file without importing parent packages."""
    parts = mod_name.split(".")
    try:
        top_spec = importlib.util.find_spec(parts[0])
    except Exception:
        top_spec = None
    if top_spec is None:
        return None
    if len(parts) == 1:
        return Path(top_spec.origin) if top_spec.origin and Path(top_spec.origin).is_file() else None
    locs = list(top_spec.submodule_search_locations or ())
    for base in locs:
        rel = Path(base).joinpath(*parts[1:])
        py_file = rel.with_suffix(".py")
        if py_file.is_file():
            return py_file
        pkg_init = rel / "__init__.py"
        if pkg_init.is_file():
            return pkg_init
    return None


def _module_source_sha(mod_name: str) -> dict[str, Any]:
    p = resolve_module_source_path(mod_name)
    if p is None or not p.is_file():
        return {"present": False, "sha256": None}
    return {"present": True, "sha256": sha256_file(p)}


def _pkg_version(pkg: str) -> str:
    try:
        from importlib.metadata import version

        return version(pkg)
    except Exception:
        return "unavailable"


def _git_info(repo_root: Path) -> dict[str, Any]:
    try:
        sha = subprocess.check_output(
            ["git", "-C", str(repo_root), "rev-parse", "--short=12", "HEAD"],
            stderr=subprocess.DEVNULL, text=True, timeout=5,
        ).strip()
        diff_out = subprocess.check_output(
            ["git", "-C", str(repo_root), "diff", "HEAD", "--"],
            stderr=subprocess.DEVNULL, timeout=5,
        )
        dirty_sha = hashlib.sha256(diff_out).hexdigest()[:16] if diff_out else "clean"
        return {"commit": sha, "dirty_sha": dirty_sha}
    except Exception:
        return {"commit": "unavailable", "dirty_sha": "unknown"}


def capture_env_fingerprint(
    repo_root: Path | None = None,
    *,
    upstream_modules: tuple[str, ...] = DEFAULT_UPSTREAM_MODULES,
    infer_rsi_files: tuple[str, ...] = DEFAULT_INFER_RSI_FILES,
    frozen_release: bool = False,
) -> dict[str, Any]:
    """Capture cryptographic SHA-256 fingerprint of image/CANN + hooked files + local code."""
    root = (repo_root or resolve_repo_root()).resolve()
    components: dict[str, Any] = {
        "python_version": f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}",
        "vllm_version": _pkg_version("vllm"),
        "vllm_ascend_version": _pkg_version("vllm-ascend"),
        "torch_npu_version": _pkg_version("torch-npu"),
        "cann_version": _detect_cann_version(),
        "hdk_driver_version": _detect_driver_version(),
        "infer_rsi_git": _git_info(root),
        "upstream_hooked_modules": {m: _module_source_sha(m) for m in upstream_modules},
        "infer_rsi_guarded_files": {rel: sha256_file(root / rel) for rel in infer_rsi_files},
    }
    gdn_contract: dict[str, Any] = {"status": "SKIPPED_REGISTRY_UNAVAILABLE", "safe": None}
    reg_path = root / "infer_rsi" / "patch" / "platform" / "patch_mm_opt" / "qwen4_patch_registry.py"
    if reg_path.is_file():
        try:
            spec = importlib.util.spec_from_file_location("_qwen4_patch_registry_sideeffect_free", reg_path)
            if spec and spec.loader:
                mod = importlib.util.module_from_spec(spec)
                sys.modules[spec.name] = mod
                spec.loader.exec_module(mod)
                gdn_contract = mod.audit_patch_layers().get("gdn_contract_check", gdn_contract)
        except Exception:
            pass
    canonical = json.dumps(components, sort_keys=True, separators=(",", ":")).encode("utf-8")
    stack_sha256 = hashlib.sha256(canonical).hexdigest()
    return {
        "schema_version": "1.0",
        "mode": "FROZEN_CUSTOMER_SEAL" if frozen_release else "RD_DYNAMIC_CHECK",
        "captured_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "stack_sha256": stack_sha256,
        "components": components,
        "gdn_contract_check": gdn_contract,
        "manual_path": MANUAL_PATH,
    }


def _flatten_components(components: dict[str, Any]) -> dict[str, Any]:
    flat: dict[str, Any] = {}
    for k, v in components.items():
        if isinstance(v, dict):
            for sk, sv in v.items():
                flat[f"{k}:{sk}"] = sv
        else:
            flat[k] = v
    return flat


def diff_fingerprints(baseline: dict[str, Any], current: dict[str, Any]) -> dict[str, Any]:
    """Compare two stack fingerprints and emit deterministic Agent Action Items on any drift."""
    b_flat = _flatten_components(baseline.get("components") or {})
    c_flat = _flatten_components(current.get("components") or {})
    changed = [
        {"key": key, "baseline": b_flat.get(key), "current": c_flat.get(key)}
        for key in sorted(set(b_flat) | set(c_flat))
        if b_flat.get(key) != c_flat.get(key)
    ]
    actions: list[dict[str, Any]] = []
    seen_rules: set[str] = set()
    for ch in changed:
        key = ch["key"]
        rule_key = key.split(":", 1)[1] if ":" in key and key.split(":", 1)[1] in DRIFT_IMPACT_RULES else key
        rule = DRIFT_IMPACT_RULES.get(rule_key)
        if rule and rule_key not in seen_rules:
            seen_rules.add(rule_key)
            actions.append({"trigger": key, **rule})
        elif key.startswith("infer_rsi_guarded_files:") or key.startswith("infer_rsi_git:"):
            if "infer_rsi_local_code" not in seen_rules:
                seen_rules.add("infer_rsi_local_code")
                actions.append({
                    "trigger": key, "error_codes": ["INFER-RSI-E008"],
                    "manual_anchors": [f"{MANUAL_PATH}#infer-rsi-e008"],
                    "action": "Local infer-rsi patch/guard code changed: re-run zero-NPU unit tests + safety-guard and refresh lockfile after verification.",
                    "verify_cmd": "python3 -m unittest tests/mm/test_auto_rsi_pipeline.py tests/mm/test_env_fingerprint.py -v",
                })
        elif "default_generic" not in seen_rules:
            seen_rules.add("default_generic")
            actions.append({
                "trigger": key, "error_codes": ["INFER-RSI-E008"],
                "manual_anchors": [f"{MANUAL_PATH}#infer-rsi-e008"],
                "action": f"Stack component `{key}` drifted from verified lockfile: inspect diff and run preflight + safety-guard before launch.",
                "verify_cmd": "python3 tools/mm_bench/auto_rsi_pipeline.py preflight",
            })
    drifted = len(changed) > 0
    return {
        "verdict": "FINGERPRINT_DRIFT" if drifted else "FINGERPRINT_MATCH",
        "drifted": drifted, "error_code": "INFER-RSI-E008" if drifted else None,
        "baseline_sha256": baseline.get("stack_sha256"), "current_sha256": current.get("stack_sha256"),
        "changed_count": len(changed), "changed_components": changed,
        "agent_action_items": actions, "manual_ref": f"{MANUAL_PATH}#infer-rsi-e008",
    }


def format_agent_alert_card(diff_rep: dict[str, Any]) -> str:
    if not diff_rep["drifted"]:
        return f"[INFER-RSI-BEACON:FINGERPRINT-OK] stack_sha256={str(diff_rep['current_sha256'])[:16]} matches verified lockfile."
    lines = [
        f"[INFER-RSI-CODE:E008][FINGERPRINT-DRIFT] {diff_rep['changed_count']} stack component(s) changed "
        f"({str(diff_rep['baseline_sha256'])[:12]} -> {str(diff_rep['current_sha256'])[:12]}).",
        f"  Manual: {diff_rep['manual_ref']}",
        "  Changed:",
    ]
    for ch in diff_rep["changed_components"][:12]:
        lines.append(f"    - {ch['key']}: {ch['baseline']} -> {ch['current']}")
    lines.append("  Agent Action Card:")
    for act in diff_rep["agent_action_items"]:
        lines.append(f"    * [{','.join(act['error_codes'])}] {act['action']}")
        lines.append(f"      Run: {act['verify_cmd']}")
    return "\n".join(lines)


def run_fingerprint_cli(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Fingerprint-level pre-flight drift detector & release seal.")
    sub = ap.add_subparsers(dest="cmd", required=True)
    cap = sub.add_parser("capture", help="Capture current stack SHA-256 fingerprint")
    cap.add_argument("--out", default=None)
    cap.add_argument("--seal", action="store_true")
    chk = sub.add_parser("check", help="Check current stack against lockfile/seal (exit 3 on drift)")
    chk.add_argument("--lockfile", required=True)
    chk.add_argument("--json", action="store_true")
    args = ap.parse_args(argv)
    cur = capture_env_fingerprint(frozen_release=bool(getattr(args, "seal", False)))
    if args.cmd == "capture":
        txt = json.dumps(cur, indent=2, ensure_ascii=False)
        if args.out:
            Path(args.out).write_text(txt + "\n", encoding="utf-8")
        print(txt)
        return 0
    base = json.loads(Path(args.lockfile).read_text(encoding="utf-8"))
    rep = diff_fingerprints(base, cur)
    print(json.dumps(rep, indent=2, ensure_ascii=False) if args.json else format_agent_alert_card(rep))
    return 3 if rep["drifted"] else 0
