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
import json
from pathlib import Path
import posixpath
import shlex
import shutil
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
) -> dict[str, Any]:
    """Copy `_build_info.py` and `*.so` from `image_pkg_dir` into `overlay_pkg_dir`.

    Never overwrites regular `.py` source files in `overlay_pkg_dir`.
    """
    img_root = Path(image_pkg_dir)
    ovl_root = Path(overlay_pkg_dir)
    if not img_root.is_dir():
        raise FileNotFoundError(f"image_pkg_dir does not exist or is not a directory: {img_root}")
    if not ovl_root.is_dir():
        raise FileNotFoundError(f"overlay_pkg_dir does not exist or is not a directory: {ovl_root}")

    rel_paths = discover_prebuilt_assets(img_root)
    records: list[dict[str, Any]] = []
    for rel in rel_paths:
        if rel.suffix == ".py" and rel.name not in PRESERVED_EXACT_NAMES:
            continue
        src = img_root / rel
        dst = ovl_root / rel
        if not dry_run:
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)
        records.append({
            "rel_path": rel.as_posix(),
            "src": str(src),
            "dst": str(dst),
            "size_bytes": src.stat().st_size,
            "action": "would_copy" if dry_run else "copied",
        })

    return {
        "ok": True,
        "dry_run": dry_run,
        "image_pkg_dir": str(img_root),
        "overlay_pkg_dir": str(ovl_root),
        "copied_count": len(records),
        "preserved_files": [r["rel_path"] for r in records],
        "records": records,
    }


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


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="Preserve prebuilt _build_info.py/*.so into overlay source tree and emit persistent cache Docker flags."
    )
    ap.add_argument("--image-pkg-dir", default="", help="Original container image package directory containing prebuilt assets")
    ap.add_argument("--overlay-pkg-dir", default="", help="Host overlay package directory to receive prebuilt assets")
    ap.add_argument("--host-cache-root", default="", help="Host root directory for persistent compile caches")
    ap.add_argument("--container-cache-root", default=DEFAULT_CONTAINER_CACHE_ROOT, help="Container mount root for compile caches")
    ap.add_argument("--create-cache-dirs", action="store_true", help="Create host cache subdirectories if missing (skipped on --dry-run)")
    ap.add_argument("--dry-run", action="store_true", help="Preview actions without copying files or creating directories")
    ap.add_argument("--json", action="store_true", dest="as_json", help="Emit structured JSON output")
    args = ap.parse_args(argv)

    if not args.image_pkg_dir and not args.host_cache_root:
        ap.error("Specify at least one of --image-pkg-dir (with --overlay-pkg-dir) or --host-cache-root")
    if args.image_pkg_dir and not args.overlay_pkg_dir:
        ap.error("--overlay-pkg-dir is required when --image-pkg-dir is specified")

    result: dict[str, Any] = {"ok": True, "dry_run": args.dry_run}
    if args.image_pkg_dir:
        result["asset_sync"] = sync_prebuilt_assets(
            args.image_pkg_dir,
            args.overlay_pkg_dir,
            dry_run=args.dry_run,
        )
    if args.host_cache_root:
        result["cache_mount"] = build_persistent_cache_docker_args(
            args.host_cache_root,
            container_cache_root=args.container_cache_root,
            create_host_dirs=args.create_cache_dirs and not args.dry_run,
        )

    if args.as_json:
        print(json.dumps(result, ensure_ascii=False, indent=2))
    else:
        if "asset_sync" in result:
            s = result["asset_sync"]
            mode = "DRY-RUN" if args.dry_run else "SYNCED"
            print(f"[OVERLAY_ASSET_{mode}] count={s['copied_count']} files={s['preserved_files']}")
        if "cache_mount" in result:
            print(f"[PERSISTENT_CACHE_FLAGS] {result['cache_mount']['shell_snippet']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
