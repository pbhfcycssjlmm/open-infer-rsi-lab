# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Pre-baked 3-tier Ascend static-kernel artifact pack / verify / unpack SDK.

Solves cross-host and cross-directory static-kernel cache portability on Atlas A3:
1. Prunes leaked ``ts*_pid*_outputs`` dump directories (keeping only active ``.run`` binaries).
2. Rewrites hardcoded absolute paths in ``static_kernel_cache/CANN-*.json`` to relocatable
   relative paths on pack and target/container paths on unpack.
3. Enforces fail-fast manifest verification across ``cann_version``, ``device_name``,
   ``mtp_depth``, and deterministic ``--kv-cache-memory`` / ``kv_num_blocks``.
4. Optionally bundles Tier-2 (``VLLM_CACHE_ROOT``) and Tier-3 (``TRITON_CACHE_DIR``).
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import tarfile
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

SCHEMA_VERSION = "1.0"
MANIFEST_NAME = "manifest.json"
SK_SUBDIR = "static_kernel_compile_outputs"
SK_CACHE_SUBDIR = "static_kernel_cache"
RUNS_SUBDIR = "runs"
VLLM_SUBDIR = "vllm_cache"
TRITON_SUBDIR = "triton_cache"


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def _dir_size_bytes(path: Path) -> int:
    if not path.exists():
        return 0
    total = 0
    for p in path.rglob("*"):
        if p.is_file() and not p.is_symlink():
            total += p.stat().st_size
    return total


def _resolve_run_file(source_sk_dir: Path, raw_path: str) -> Path | None:
    """Locate a ``.run`` package referenced by ``CANN-*.json`` under ``source_sk_dir``."""
    cand = Path(raw_path)
    if not cand.is_absolute():
        rel_cand = source_sk_dir / cand
        if rel_cand.is_file():
            return rel_cand
    # Prefer local copy under source_sk_dir when raw_path points to a container mount.
    parts = cand.parts
    if SK_SUBDIR in parts:
        idx = parts.index(SK_SUBDIR)
        sub = source_sk_dir.joinpath(*parts[idx + 1 :])
        if sub.is_file():
            return sub
    if len(parts) >= 2:
        tail2 = source_sk_dir / parts[-2] / parts[-1]
        if tail2.is_file():
            return tail2
    by_name = source_sk_dir / RUNS_SUBDIR / cand.name
    if by_name.is_file():
        return by_name
    for nested in (source_sk_dir / RUNS_SUBDIR).glob(f"*/{cand.name}") if (source_sk_dir / RUNS_SUBDIR).is_dir() else ():
        if nested.is_file():
            return nested
    if cand.is_file():
        return cand
    return None


def _parse_index_metadata(index_filename: str) -> tuple[str, str]:
    """Parse ``CANN-9.3.0_Ascend910_9392.json`` -> ``('9.3.0', 'Ascend910_9392')``."""
    stem = Path(index_filename).stem
    if stem.startswith("CANN-") and "_" in stem:
        head, device = stem.split("_", 1)
        return head[len("CANN-") :], device
    return ("unknown", "unknown")


def _extract_archive(archive_path: Path, dest_dir: Path) -> None:
    name = archive_path.name
    if name.endswith(".tar.zst") or name.endswith(".tzst"):
        zstd = shutil.which("zstd")
        if not zstd:
            raise RuntimeError("zstd binary is required to unpack .tar.zst archives")
        tar_cmd = ["tar", "--use-compress-program=zstd", "-xf", str(archive_path), "-C", str(dest_dir)]
        subprocess.run(tar_cmd, check=True, capture_output=True, text=True)
        return
    with tarfile.open(archive_path, "r:*") as tf:
        try:
            tf.extractall(dest_dir, filter="data")
        except TypeError:
            tf.extractall(dest_dir)


def _create_archive(stage_dir: Path, out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    name = out_path.name
    if name.endswith(".tar.zst") or name.endswith(".tzst"):
        zstd = shutil.which("zstd")
        if not zstd:
            raise RuntimeError("zstd binary is required to create .tar.zst archives")
        cmd = ["tar", "--use-compress-program=zstd -T0 -3", "-cf", str(out_path), "-C", str(stage_dir), "."]
        subprocess.run(cmd, check=True, capture_output=True, text=True)
        return
    mode = "w:gz" if (name.endswith(".tar.gz") or name.endswith(".tgz")) else "w"
    with tarfile.open(out_path, mode) as tf:
        for item in sorted(stage_dir.iterdir()):
            tf.add(item, arcname=item.name)


def pack_static_kernel_artifact(
    source_sk_dir: str | Path,
    out_path: str | Path,
    *,
    model_id: str = "qwen4-35b-a3b",
    mtp_depth: int = 1,
    dp_size: int = 1,
    tp_size: int = 1,
    vllm_plugins: str | None = None,
    kv_cache_memory_bytes: int | None = None,
    kv_num_blocks: int | None = None,
    capture_sizes: list[int] | None = None,
    vllm_cache_dir: str | Path | None = None,
    triton_cache_dir: str | Path | None = None,
    extra_meta: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Pack active static-kernel ``.run`` binaries (+ optional Tier-2/3 caches) into a portable archive."""
    src = Path(source_sk_dir).resolve()
    out = Path(out_path).resolve()
    cache_dir = src / SK_CACHE_SUBDIR
    if not cache_dir.is_dir():
        raise FileNotFoundError(f"Missing {SK_CACHE_SUBDIR} under {src}")
    index_files = sorted(p for p in cache_dir.glob("*.json") if p.is_file())
    if not index_files:
        raise FileNotFoundError(f"No CANN-*.json cache index found under {cache_dir}")

    raw_source_bytes = _dir_size_bytes(src)
    tiers = ["tier1_static_kernel"]

    with tempfile.TemporaryDirectory(prefix="sk_artifact_pack_") as tmp:
        stage = Path(tmp)
        out_sk = stage / SK_SUBDIR
        out_cache = out_sk / SK_CACHE_SUBDIR
        out_runs = out_sk / RUNS_SUBDIR
        out_cache.mkdir(parents=True, exist_ok=True)
        out_runs.mkdir(parents=True, exist_ok=True)

        seen_run_sha: dict[str, str] = {}
        total_entries = 0
        missing_entries: list[str] = []
        cann_ver, dev_name = _parse_index_metadata(index_files[0].name)

        for idx_file in index_files:
            raw_index = json.loads(idx_file.read_text(encoding="utf-8"))
            rel_index: dict[str, str] = {}
            for key, raw_run_path in raw_index.items():
                resolved = _resolve_run_file(src, str(raw_run_path))
                if resolved is None:
                    missing_entries.append(f"{idx_file.name}:{key}")
                    continue
                run_sha = _sha256_file(resolved)
                if run_sha not in seen_run_sha:
                    # Isolate each .run in its own subdir because npugraph_ex's _query_static_kernel_cache()
                    # returns Path(cached_path).parent and _install_run_packages() globs ALL *.run in that dir.
                    # Sharing one flat dir installs all 20 .run packages on graph #1, flipping bin_type 1->0
                    # on graphs #2..#20 and invalidating their SHA256 cache keys!
                    sub_dir = out_runs / run_sha[:12]
                    sub_dir.mkdir(parents=True, exist_ok=True)
                    dst_path = sub_dir / resolved.name
                    shutil.copy2(resolved, dst_path)
                    os.chmod(dst_path, 0o755)
                    seen_run_sha[run_sha] = f"{RUNS_SUBDIR}/{run_sha[:12]}/{resolved.name}"
                rel_index[key] = seen_run_sha[run_sha]
                total_entries += 1
            (out_cache / idx_file.name).write_text(
                json.dumps(rel_index, indent=2, sort_keys=True) + "\n", encoding="utf-8"
            )

        if total_entries == 0:
            raise RuntimeError(f"No resolvable .run binaries found from {cache_dir} (missing={len(missing_entries)})")

        if vllm_cache_dir is not None and Path(vllm_cache_dir).is_dir():
            shutil.copytree(Path(vllm_cache_dir), stage / VLLM_SUBDIR, symlinks=False)
            tiers.append("tier2_torch_compile")
        if triton_cache_dir is not None and Path(triton_cache_dir).is_dir():
            shutil.copytree(Path(triton_cache_dir), stage / TRITON_SUBDIR, symlinks=False)
            tiers.append("tier3_triton")

        pruned_sk_bytes = _dir_size_bytes(out_sk)
        files_sha256: dict[str, str] = {}
        for fpath in sorted(p for p in stage.rglob("*") if p.is_file()):
            rel = fpath.relative_to(stage).as_posix()
            files_sha256[rel] = _sha256_file(fpath)

        norm_plugins = (
            ",".join(sorted(p.strip() for p in vllm_plugins.split(",") if p.strip()))
            if vllm_plugins is not None
            else ",".join(sorted(p.strip() for p in os.environ.get("VLLM_PLUGINS", "").split(",") if p.strip()))
        )
        manifest: dict[str, Any] = {
            "schema_version": SCHEMA_VERSION,
            "created_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "cann_version": cann_ver,
            "device_name": dev_name,
            "model_id": model_id,
            "mtp_depth": int(mtp_depth),
            "dp_size": int(dp_size),
            "tp_size": int(tp_size),
            "vllm_plugins": norm_plugins,
            "kv_cache_memory_bytes": kv_cache_memory_bytes,
            "kv_num_blocks": kv_num_blocks,
            "capture_sizes": list(capture_sizes or []),
            "tiers": tiers,
            "index_files": [p.name for p in index_files],
            "index_entries": total_entries,
            "active_run_count": len(seen_run_sha),
            "missing_entries": len(missing_entries),
            "raw_source_bytes": raw_source_bytes,
            "pruned_sk_bytes": pruned_sk_bytes,
            "staged_total_bytes": _dir_size_bytes(stage),
            "files_sha256": files_sha256,
        }
        if extra_meta:
            manifest["extra_meta"] = dict(extra_meta)
        (stage / MANIFEST_NAME).write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        _create_archive(stage, out)

    archive_bytes = out.stat().st_size
    bloat_ratio = round(raw_source_bytes / max(1, pruned_sk_bytes), 2)
    comp_ratio = round(manifest["staged_total_bytes"] / max(1, archive_bytes), 2)
    return {
        "ok": True,
        "artifact_path": str(out),
        "archive_bytes": archive_bytes,
        "archive_mb": round(archive_bytes / (1024 * 1024), 2),
        "raw_source_mb": round(raw_source_bytes / (1024 * 1024), 2),
        "pruned_sk_mb": round(pruned_sk_bytes / (1024 * 1024), 2),
        "bloat_reduction_x": bloat_ratio,
        "compression_ratio_x": comp_ratio,
        "active_run_count": manifest["active_run_count"],
        "index_entries": manifest["index_entries"],
        "tiers": tiers,
        "manifest": manifest,
    }


def _check_expected(manifest: dict[str, Any], expected: dict[str, Any] | None) -> list[str]:
    if not expected:
        return []
    mismatches: list[str] = []
    for key, want in expected.items():
        if want is None or (want == "" and key != "vllm_plugins"):
            continue
        got = manifest.get(key)
        if key == "vllm_plugins":
            want_norm = ",".join(sorted(p.strip() for p in str(want).split(",") if p.strip()))
            got_norm = ",".join(sorted(p.strip() for p in str(got or "").split(",") if p.strip()))
            if got_norm != want_norm:
                mismatches.append(f"{key}: artifact={got_norm!r} != expected={want_norm!r}")
            continue
        if str(got) != str(want):
            mismatches.append(f"{key}: artifact={got!r} != expected={want!r}")
    return mismatches


def _verify_extracted_dir(root: Path, expected: dict[str, Any] | None = None) -> dict[str, Any]:
    manifest_path = root / MANIFEST_NAME
    if not manifest_path.is_file():
        return {"ok": False, "errors": [f"Missing {MANIFEST_NAME} in artifact"], "manifest": {}}
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    errors: list[str] = []
    files_sha = manifest.get("files_sha256") or {}
    if not isinstance(files_sha, dict) or not files_sha:
        errors.append("Manifest files_sha256 is empty or malformed")
    for rel, want_sha in files_sha.items():
        fpath = root / rel
        if not fpath.is_file():
            errors.append(f"Missing artifact file: {rel}")
            continue
        got_sha = _sha256_file(fpath)
        if got_sha != want_sha:
            errors.append(f"SHA256 mismatch for {rel}: got={got_sha[:12]} want={want_sha[:12]}")
    errors.extend(_check_expected(manifest, expected))
    return {"ok": len(errors) == 0, "errors": errors, "manifest": manifest}


def verify_static_kernel_artifact(
    artifact_path: str | Path,
    *,
    expected: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Verify archive integrity (SHA256) and optional deployment invariant constraints."""
    arc = Path(artifact_path).resolve()
    if not arc.is_file():
        return {"ok": False, "errors": [f"Artifact not found: {arc}"], "manifest": {}}
    with tempfile.TemporaryDirectory(prefix="sk_artifact_verify_") as tmp:
        root = Path(tmp)
        _extract_archive(arc, root)
        res = _verify_extracted_dir(root, expected=expected)
        res["artifact_path"] = str(arc)
        res["archive_bytes"] = arc.stat().st_size
        return res


def unpack_static_kernel_artifact(
    artifact_path: str | Path,
    target_dir: str | Path,
    *,
    expected: dict[str, Any] | None = None,
    container_sk_root: str | None = None,
    clean_target: bool = False,
) -> dict[str, Any]:
    """Verify, unpack, and rewrite ``CANN-*.json`` index paths for any target dir or container mount.

    Args:
        artifact_path: Path to ``.tar.zst`` or ``.tar.gz`` artifact produced by ``pack_static_kernel_artifact``.
        target_dir: Destination host/container directory to unpack into.
        expected: Optional dict of invariants (``cann_version``, ``device_name``, ``mtp_depth``,
            ``kv_cache_memory_bytes``, ``kv_num_blocks``, ``model_id``) enforced before accepting the cache.
        container_sk_root: Optional container-visible path where ``<target_dir>/static_kernel_compile_outputs``
            will be bind-mounted (e.g. ``/elastic_pod/static_kernel_compile_outputs``). When omitted,
            uses the resolved host ``<target_dir>/static_kernel_compile_outputs`` path.
        clean_target: When True, wipe any pre-existing ``target_dir`` contents first.
    """
    arc = Path(artifact_path).resolve()
    dst = Path(target_dir).resolve()
    if clean_target and dst.exists():
        shutil.rmtree(dst)
    dst.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(prefix="sk_artifact_stage_") as tmp:
        stage = Path(tmp)
        _extract_archive(arc, stage)
        ver = _verify_extracted_dir(stage, expected=expected)
        if not ver["ok"]:
            return {
                "ok": False,
                "errors": ver["errors"],
                "manifest": ver["manifest"],
                "target_dir": str(dst),
            }
        for item in stage.iterdir():
            dest_item = dst / item.name
            if dest_item.exists():
                if dest_item.is_dir():
                    shutil.rmtree(dest_item)
                else:
                    dest_item.unlink()
            shutil.move(str(item), str(dest_item))

    sk_dir = dst / SK_SUBDIR
    cache_dir = sk_dir / SK_CACHE_SUBDIR
    if container_sk_root:
        cleaned = container_sk_root.rstrip("/")
        # Guard against passing the container mount root (e.g. /elastic_pod) instead of
        # /elastic_pod/static_kernel_compile_outputs, which would produce dangling JSON paths.
        effective_root = cleaned if Path(cleaned).name == SK_SUBDIR else f"{cleaned}/{SK_SUBDIR}"
    else:
        effective_root = str(sk_dir)
    rewritten_entries = 0
    for idx_file in sorted(cache_dir.glob("*.json")):
        data = json.loads(idx_file.read_text(encoding="utf-8"))
        updated: dict[str, str] = {}
        for k, rel_val in data.items():
            rel_clean = str(rel_val).lstrip("/")
            updated[k] = f"{effective_root}/{rel_clean}"
            rewritten_entries += 1
        tmp_idx = idx_file.with_suffix(".tmp")
        tmp_idx.write_text(json.dumps(updated, indent=4, sort_keys=True) + "\n", encoding="utf-8")
        tmp_idx.replace(idx_file)

    return {
        "ok": True,
        "target_dir": str(dst),
        "static_kernel_dir": str(sk_dir),
        "effective_sk_root": effective_root,
        "vllm_cache_dir": str(dst / VLLM_SUBDIR) if (dst / VLLM_SUBDIR).is_dir() else None,
        "triton_cache_dir": str(dst / TRITON_SUBDIR) if (dst / TRITON_SUBDIR).is_dir() else None,
        "rewritten_entries": rewritten_entries,
        "manifest": ver["manifest"],
    }
