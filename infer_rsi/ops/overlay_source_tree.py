#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Official Registered Ops Tool (`overlay_source_tree`): source-tree overlay helper.

Solves two recurring container source-overlay pitfalls:
  1. Preserves prebuilt binary/build artifacts (`_build_info.py` and `*.so`, e.g.
     `csrc/*.so`) from the container image package directory into a host overlay
     source tree without ever overwriting Python source files.
  2. Emits deterministic Docker `-v` and `-e` flags for persistent compilation
     caches (`TORCH_EXTENSIONS_DIR`, `TRITON_CACHE_DIR`, `VLLM_CACHE_ROOT`,
     `ASCEND_CACHE_PATH`) to avoid 400s+ cold recompilation on every boot.
"""
from __future__ import annotations

import argparse
import ast
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import posixpath
import py_compile
import shlex
import shutil
import tempfile
from typing import Any

PRESERVED_EXACT_NAMES: frozenset[str] = frozenset({"_build_info.py"})

CACHE_ENV_SUBDIRS: dict[str, str] = {
    "TORCH_EXTENSIONS_DIR": "torch_extensions",
    "TRITON_CACHE_DIR": "triton",
    "VLLM_CACHE_ROOT": "vllm",
    "ASCEND_CACHE_PATH": "ascend",
}

DEFAULT_CONTAINER_CACHE_ROOT = "/tmp/infer_rsi_cache"


def _is_preserved_asset(path: Path) -> bool:
    if path.name in PRESERVED_EXACT_NAMES:
        return True
    if path.suffix == ".so" or ".so." in path.name:
        return True
    return False


def verify_python_syntax(
    paths: list[str | Path],
) -> dict[str, Any]:
    """Run `ast.parse` + `py_compile` on every `.py` file under `paths`.

    Writes compiled bytecode to a temporary directory so source trees are never polluted.
    """
    py_files: list[Path] = []
    seen: set[Path] = set()
    for item in paths:
        p = Path(item)
        if p.is_file() and p.suffix == ".py":
            rp = p.resolve()
            if rp not in seen:
                seen.add(rp)
                py_files.append(p)
        elif p.is_dir():
            for f in sorted(p.rglob("*.py")):
                if f.is_file() and "__pycache__" not in f.parts:
                    rp = f.resolve()
                    if rp not in seen:
                        seen.add(rp)
                        py_files.append(f)

    errors: list[dict[str, Any]] = []
    with tempfile.TemporaryDirectory() as tmpdir:
        for idx, py_file in enumerate(py_files):
            try:
                src = py_file.read_text(encoding="utf-8")
                ast.parse(src, filename=str(py_file))
                cfile = str(Path(tmpdir) / f"check_{idx}.pyc")
                py_compile.compile(str(py_file), cfile=cfile, doraise=True)
            except SyntaxError as exc:
                errors.append({
                    "file": str(py_file),
                    "line": int(exc.lineno or 0),
                    "offset": int(exc.offset or 0),
                    "message": str(exc.msg or exc),
                })
            except py_compile.PyCompileError as exc:
                errors.append({
                    "file": str(py_file),
                    "line": 0,
                    "offset": 0,
                    "message": str(exc.msg or exc),
                })
            except Exception as exc:
                errors.append({
                    "file": str(py_file),
                    "line": 0,
                    "offset": 0,
                    "message": str(exc),
                })

    return {
        "ok": len(errors) == 0,
        "checked_count": len(py_files),
        "error_count": len(errors),
        "errors": errors,
    }


def _atomic_copy_file(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp_dst = dst.parent / f".{dst.name}.tmp.{os.getpid()}"
    try:
        shutil.copy2(src, tmp_dst)
        os.replace(tmp_dst, dst)
    finally:
        if tmp_dst.exists():
            try:
                tmp_dst.unlink()
            except OSError:
                pass


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.parent / f".{path.name}.tmp.{os.getpid()}"
    try:
        tmp_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        os.replace(tmp_path, path)
    finally:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass


def backup_target_files(
    target_root: str | Path,
    rel_paths: list[Path],
    backup_dir: str | Path,
    *,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Atomically back up files under `target_root` before overwriting and record `manifest.json`."""
    t_root = Path(target_root).resolve()
    b_root = Path(backup_dir).resolve()
    files_root = b_root / "files"
    backed_up: list[str] = []
    created_files: list[str] = []

    for rel in rel_paths:
        rel_posix = rel.as_posix()
        dst = t_root / rel
        if dst.is_file():
            if not dry_run:
                _atomic_copy_file(dst, files_root / rel)
            backed_up.append(rel_posix)
        else:
            created_files.append(rel_posix)

    manifest = {
        "schema_version": 1,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "target_root": str(t_root),
        "backed_up_files": backed_up,
        "created_files": created_files,
    }
    manifest_path = b_root / "manifest.json"
    if not dry_run:
        _atomic_write_json(manifest_path, manifest)

    return {
        "ok": True,
        "dry_run": dry_run,
        "backup_dir": str(b_root),
        "manifest_path": str(manifest_path),
        "backed_up_count": len(backed_up),
        "created_count": len(created_files),
        "backed_up_files": backed_up,
        "created_files": created_files,
    }


def rollback_overlay(
    backup_dir: str | Path,
    *,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Restore backed-up files and remove newly created overlay files in 1 step from `manifest.json`."""
    b_root = Path(backup_dir).resolve()
    manifest_path = b_root / "manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Backup manifest not found: {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    t_root = Path(manifest["target_root"])
    files_root = b_root / "files"

    restored: list[str] = []
    removed: list[str] = []
    for rel_posix in manifest.get("backed_up_files", []):
        src = files_root / rel_posix
        dst = t_root / rel_posix
        if not src.is_file():
            raise FileNotFoundError(f"Backup file missing for rollback: {src}")
        if not dry_run:
            _atomic_copy_file(src, dst)
        restored.append(rel_posix)

    for rel_posix in manifest.get("created_files", []):
        dst = t_root / rel_posix
        if dst.is_file():
            if not dry_run:
                dst.unlink()
            removed.append(rel_posix)

    return {
        "ok": True,
        "dry_run": dry_run,
        "backup_dir": str(b_root),
        "target_root": str(t_root),
        "restored_count": len(restored),
        "removed_count": len(removed),
        "restored_files": restored,
        "removed_files": removed,
    }


def discover_prebuilt_assets(image_pkg_dir: str | Path) -> list[Path]:
    """Return sorted relative paths of `_build_info.py` and `*.so` under `image_pkg_dir`."""
    root = Path(image_pkg_dir)
    if not root.is_dir():
        raise FileNotFoundError(f"image_pkg_dir does not exist or is not a directory: {root}")
    found: list[Path] = []
    for item in sorted(root.rglob("*")):
        if item.is_file() and _is_preserved_asset(item):
            found.append(item.relative_to(root))
    return found


def sync_prebuilt_assets(
    image_pkg_dir: str | Path,
    overlay_pkg_dir: str | Path,
    *,
    dry_run: bool = False,
    verify_syntax: bool = False,
    backup_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Copy `_build_info.py` and `*.so` from `image_pkg_dir` into `overlay_pkg_dir`.

    Never overwrites regular `.py` source files in `overlay_pkg_dir`.
    When `verify_syntax=True`, validates `.py` files in `overlay_pkg_dir` and any
    `.py` asset from `image_pkg_dir` before copying; aborts on syntax error.
    When `backup_dir` is provided, atomically backs up target files before overwrite.
    """
    img_root = Path(image_pkg_dir)
    ovl_root = Path(overlay_pkg_dir)
    if not img_root.is_dir():
        raise FileNotFoundError(f"image_pkg_dir does not exist or is not a directory: {img_root}")
    if not ovl_root.is_dir():
        raise FileNotFoundError(f"overlay_pkg_dir does not exist or is not a directory: {ovl_root}")

    rel_paths = [
        rel for rel in discover_prebuilt_assets(img_root)
        if not (rel.suffix == ".py" and rel.name not in PRESERVED_EXACT_NAMES)
    ]

    syntax_report: dict[str, Any] | None = None
    if verify_syntax:
        check_targets: list[str | Path] = [ovl_root]
        for rel in rel_paths:
            if rel.suffix == ".py":
                check_targets.append(img_root / rel)
        syntax_report = verify_python_syntax(check_targets)
        if not syntax_report["ok"]:
            return {
                "ok": False,
                "aborted": True,
                "reason": "SYNTAX_VERIFICATION_FAILED",
                "dry_run": dry_run,
                "image_pkg_dir": str(img_root),
                "overlay_pkg_dir": str(ovl_root),
                "copied_count": 0,
                "preserved_files": [],
                "records": [],
                "syntax_check": syntax_report,
            }

    backup_report: dict[str, Any] | None = None
    if backup_dir:
        backup_report = backup_target_files(ovl_root, rel_paths, backup_dir, dry_run=dry_run)

    records: list[dict[str, Any]] = []
    for rel in rel_paths:
        src = img_root / rel
        dst = ovl_root / rel
        if not dry_run:
            _atomic_copy_file(src, dst)
        records.append({
            "rel_path": rel.as_posix(),
            "src": str(src),
            "dst": str(dst),
            "size_bytes": src.stat().st_size,
            "action": "would_copy" if dry_run else "copied",
        })

    out: dict[str, Any] = {
        "ok": True,
        "dry_run": dry_run,
        "image_pkg_dir": str(img_root),
        "overlay_pkg_dir": str(ovl_root),
        "copied_count": len(records),
        "preserved_files": [r["rel_path"] for r in records],
        "records": records,
    }
    if syntax_report is not None:
        out["syntax_check"] = syntax_report
    if backup_report is not None:
        out["backup"] = backup_report
    return out


def apply_source_patch(
    patch_dir: str | Path,
    target_pkg_dir: str | Path,
    *,
    dry_run: bool = False,
    verify_syntax: bool = True,
    backup_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Overlay source files from `patch_dir` onto `target_pkg_dir` with syntax gate & atomic backup."""
    p_root = Path(patch_dir)
    t_root = Path(target_pkg_dir)
    if not p_root.is_dir():
        raise FileNotFoundError(f"patch_dir does not exist or is not a directory: {p_root}")
    if not t_root.is_dir():
        raise FileNotFoundError(f"target_pkg_dir does not exist or is not a directory: {t_root}")

    rel_paths = [
        f.relative_to(p_root)
        for f in sorted(p_root.rglob("*"))
        if f.is_file() and "__pycache__" not in f.relative_to(p_root).parts
    ]

    syntax_report: dict[str, Any] | None = None
    if verify_syntax:
        py_candidates: list[str | Path] = [p_root / rel for rel in rel_paths if rel.suffix == ".py"]
        syntax_report = verify_python_syntax(py_candidates)
        if not syntax_report["ok"]:
            return {
                "ok": False,
                "aborted": True,
                "reason": "SYNTAX_VERIFICATION_FAILED",
                "dry_run": dry_run,
                "patch_dir": str(p_root),
                "target_pkg_dir": str(t_root),
                "applied_count": 0,
                "applied_files": [],
                "syntax_check": syntax_report,
            }

    backup_report: dict[str, Any] | None = None
    if backup_dir:
        backup_report = backup_target_files(t_root, rel_paths, backup_dir, dry_run=dry_run)

    applied: list[str] = []
    for rel in rel_paths:
        if not dry_run:
            _atomic_copy_file(p_root / rel, t_root / rel)
        applied.append(rel.as_posix())

    out: dict[str, Any] = {
        "ok": True,
        "dry_run": dry_run,
        "patch_dir": str(p_root),
        "target_pkg_dir": str(t_root),
        "applied_count": len(applied),
        "applied_files": applied,
    }
    if syntax_report is not None:
        out["syntax_check"] = syntax_report
    if backup_report is not None:
        out["backup"] = backup_report
    return out


def build_persistent_cache_docker_args(
    host_cache_root: str | Path,
    *,
    container_cache_root: str = DEFAULT_CONTAINER_CACHE_ROOT,
    create_host_dirs: bool = False,
) -> dict[str, Any]:
    """Generate Docker `-v` and `-e` flags for persistent Torch/Triton/vLLM/Ascend caches."""
    host_root = Path(host_cache_root)
    c_root = posixpath.normpath(container_cache_root)
    docker_args: list[str] = []
    env_vars: dict[str, str] = {}
    mounts: list[dict[str, str]] = []

    for env_key, subdir in CACHE_ENV_SUBDIRS.items():
        h_dir = host_root / subdir
        c_dir = posixpath.join(c_root, subdir)
        if create_host_dirs:
            h_dir.mkdir(parents=True, exist_ok=True)
        docker_args.extend(["-v", f"{h_dir}:{c_dir}", "-e", f"{env_key}={c_dir}"])
        env_vars[env_key] = c_dir
        mounts.append({"env": env_key, "host_dir": str(h_dir), "container_dir": c_dir})

    return {
        "host_cache_root": str(host_root),
        "container_cache_root": c_root,
        "env_vars": env_vars,
        "mounts": mounts,
        "docker_args": docker_args,
        "shell_snippet": shlex.join(docker_args),
    }


def _main_impl(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description=(
            "Preserve prebuilt _build_info.py/*.so into overlay source tree, verify Python syntax, "
            "create atomic rollback backups, and emit persistent cache Docker flags."
        )
    )
    ap.add_argument("--image-pkg-dir", default="", help="Original container image package directory containing prebuilt assets")
    ap.add_argument("--overlay-pkg-dir", default="", help="Host overlay package directory to receive prebuilt assets or patches")
    ap.add_argument("--patch-dir", default="", help="Optional source patch directory to overlay onto --overlay-pkg-dir")
    ap.add_argument("--host-cache-root", default="", help="Host root directory for persistent compile caches")
    ap.add_argument("--container-cache-root", default=DEFAULT_CONTAINER_CACHE_ROOT, help="Container mount root for compile caches")
    ap.add_argument("--create-cache-dirs", action="store_true", help="Create host cache subdirectories if missing (skipped on --dry-run)")
    ap.add_argument(
        "--verify-syntax",
        dest="verify_syntax",
        action="store_true",
        default=True,
        help="Run ast.parse + py_compile syntax verification on target .py files before applying (default: enabled)",
    )
    ap.add_argument(
        "--no-verify-syntax",
        dest="verify_syntax",
        action="store_false",
        help="Disable pre-apply Python syntax verification",
    )
    ap.add_argument("--backup-dir", default="", help="Directory to atomically back up overwritten files and write manifest.json")
    ap.add_argument("--rollback", default="", help="Backup directory containing manifest.json to roll back immediately")
    ap.add_argument("--dry-run", action="store_true", help="Preview actions without copying files or creating directories")
    ap.add_argument("--json", action="store_true", dest="as_json", help="Emit structured JSON output")
    args = ap.parse_args(argv)

    has_action = any((args.rollback, args.image_pkg_dir, args.patch_dir, args.host_cache_root, args.overlay_pkg_dir))
    if not has_action:
        ap.error(
            "Specify at least one of --rollback, --image-pkg-dir, --patch-dir, --overlay-pkg-dir, or --host-cache-root"
        )
    if (args.image_pkg_dir or args.patch_dir) and not args.overlay_pkg_dir:
        ap.error("--overlay-pkg-dir is required when --image-pkg-dir or --patch-dir is specified")

    result: dict[str, Any] = {"ok": True, "dry_run": args.dry_run}
    exit_code = 0

    if args.rollback:
        result["rollback"] = rollback_overlay(args.rollback, dry_run=args.dry_run)
    else:
        if args.image_pkg_dir:
            sync_res = sync_prebuilt_assets(
                args.image_pkg_dir,
                args.overlay_pkg_dir,
                dry_run=args.dry_run,
                verify_syntax=args.verify_syntax,
                backup_dir=args.backup_dir or None,
            )
            result["asset_sync"] = sync_res
            if not sync_res.get("ok"):
                result["ok"] = False
                exit_code = 2
        if args.patch_dir and exit_code == 0:
            patch_res = apply_source_patch(
                args.patch_dir,
                args.overlay_pkg_dir,
                dry_run=args.dry_run,
                verify_syntax=args.verify_syntax,
                backup_dir=args.backup_dir or None,
            )
            result["source_patch"] = patch_res
            if not patch_res.get("ok"):
                result["ok"] = False
                exit_code = 2
        if args.overlay_pkg_dir and not args.image_pkg_dir and not args.patch_dir and args.verify_syntax:
            syn_res = verify_python_syntax([args.overlay_pkg_dir])
            result["syntax_check"] = syn_res
            if not syn_res.get("ok"):
                result["ok"] = False
                exit_code = 2
        if args.host_cache_root and exit_code == 0:
            result["cache_mount"] = build_persistent_cache_docker_args(
                args.host_cache_root,
                container_cache_root=args.container_cache_root,
                create_host_dirs=args.create_cache_dirs and not args.dry_run,
            )

    if args.as_json:
        print(json.dumps(result, ensure_ascii=False, indent=2))
    else:
        if "rollback" in result:
            rb = result["rollback"]
            mode = "DRY-RUN" if args.dry_run else "DONE"
            print(f"[OVERLAY_ROLLBACK_{mode}] restored={rb['restored_count']} removed={rb['removed_count']}")
        if "asset_sync" in result:
            s = result["asset_sync"]
            if s.get("ok"):
                mode = "DRY-RUN" if args.dry_run else "SYNCED"
                print(f"[OVERLAY_ASSET_{mode}] count={s['copied_count']} files={s['preserved_files']}")
            else:
                print(f"[OVERLAY_SYNTAX_ERROR] errors={s['syntax_check']['error_count']}")
        if "source_patch" in result:
            p_res = result["source_patch"]
            if p_res.get("ok"):
                mode = "DRY-RUN" if args.dry_run else "APPLIED"
                print(f"[OVERLAY_PATCH_{mode}] count={p_res['applied_count']} files={p_res['applied_files']}")
            else:
                print(f"[OVERLAY_SYNTAX_ERROR] errors={p_res['syntax_check']['error_count']}")
        if "syntax_check" in result:
            sc = result["syntax_check"]
            tag = "OK" if sc["ok"] else "FAILED"
            print(f"[OVERLAY_SYNTAX_{tag}] checked={sc['checked_count']} errors={sc['error_count']}")
        if "cache_mount" in result:
            print(f"[PERSISTENT_CACHE_FLAGS] {result['cache_mount']['shell_snippet']}")
    return exit_code


def main(argv: list[str] | None = None) -> int:
    if os.environ.get("INFER_RSI_PROFILE_LOG"):
        try:
            from infer_rsi.ops.tool_kb_profiler import profile_cli_main
            return profile_cli_main("overlay_source_tree", _main_impl, argv)
        except ImportError:
            pass
    return _main_impl(argv)


if __name__ == "__main__":
    raise SystemExit(main())
