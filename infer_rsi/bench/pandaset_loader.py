#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Zero-dependency HTTP-Range ZIP64 loader for PandaSet (CC BY 4.0) multi-camera scenes.

Extracts ONLY synchronized surround-view camera JPEGs (`front_camera`,
`front_left_camera`, `front_right_camera`, `back_camera`, optional `left_camera` /
`right_camera`) directly from the official PandaSet ZIP archive over HTTP Range
requests — skipping ~44 GB of LiDAR sweeps so disk & download stay ~200-250 MB.

Prior Art & Attribution:
  PandaSet is created by Scale AI, Inc. and Hesai Photonics Technology Co., Ltd.
  and released under Creative Commons Attribution 4.0 International (CC BY 4.0)
  with Scale/Hesai Dataset Terms (explicitly permitting commercial and academic
  use and redistribution with attribution and privacy non-identification).
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import struct
from typing import Any
import urllib.request
import zipfile
import zlib

VISION_SOURCE_REAL_PANDASET = "real_pandaset"
PANDASET_HF_ZIP_URL = "https://huggingface.co/datasets/georghess/pandaset/resolve/main/pandaset.zip"
PANDASET_DEFAULT_CAMS: tuple[str, ...] = (
    "front_camera",
    "front_left_camera",
    "front_right_camera",
    "back_camera",
)
PANDASET_ALL_CAMS: tuple[str, ...] = (
    "front_camera",
    "front_left_camera",
    "front_right_camera",
    "back_camera",
    "left_camera",
    "right_camera",
)

PANDASET_NOTICE_TEXT = """\
PandaSet Multi-Camera Vision Subset (AD-6 Open Commercial Benchmark)
====================================================================

Source Dataset : PandaSet (Scale AI, Inc. & Hesai Photonics Technology Co., Ltd.)
Upstream Mirror: https://huggingface.co/datasets/georghess/pandaset
Devkit         : https://github.com/scaleapi/pandaset-devkit
License        : Creative Commons Attribution 4.0 International (CC BY 4.0)
                 https://creativecommons.org/licenses/by/4.0/

Commercial Use & Redistribution:
  PandaSet is explicitly licensed for both academic and commercial use,
  adaptation, and redistribution under CC BY 4.0, subject to the PandaSet
  Dataset Terms of Use provided by Scale AI, Inc. and Hesai Photonics
  Technology Co., Ltd.

Privacy Notice (Required by PandaSet Dataset Terms):
  Users MUST NOT use this dataset in any manner to identify, re-identify, or
  invade the privacy of any individuals whose likeness or personal information
  was incidentally captured during road data collection.

Changes Made for AD-6 Benchmark:
  Selected synchronized multi-camera JPEG frames uniformly across diverse road
  scenes (omitting LiDAR point clouds) and generated `ad6_vision_manifest.json`
  plus `SHA256SUMS.txt` for reproducible inference benchmarking.
"""


@dataclass(frozen=True)
class ZipEntryMeta:
    name: str
    compress_type: int
    comp_size: int
    uncomp_size: int
    crc32: int
    local_header_offset: int


def _parse_zip64_extra(extra: bytes, comp_size: int, uncomp_size: int, local_off: int) -> tuple[int, int, int]:
    pos = 0
    while pos + 4 <= len(extra):
        hdr_id, sz = struct.unpack("<HH", extra[pos:pos + 4])
        data = extra[pos + 4:pos + 4 + sz]
        pos += 4 + sz
        if hdr_id == 0x0001:
            off = 0
            if uncomp_size == 0xFFFFFFFF and off + 8 <= len(data):
                uncomp_size = struct.unpack("<Q", data[off:off + 8])[0]
                off += 8
            if comp_size == 0xFFFFFFFF and off + 8 <= len(data):
                comp_size = struct.unpack("<Q", data[off:off + 8])[0]
                off += 8
            if local_off == 0xFFFFFFFF and off + 8 <= len(data):
                local_off = struct.unpack("<Q", data[off:off + 8])[0]
                off += 8
            break
    return comp_size, uncomp_size, local_off


def _parse_central_directory(cd_bytes: bytes) -> list[ZipEntryMeta]:
    entries: list[ZipEntryMeta] = []
    pos = 0
    n = len(cd_bytes)
    while pos + 46 <= n:
        if cd_bytes[pos:pos + 4] != b"PK\x01\x02":
            break
        comp_type = struct.unpack("<H", cd_bytes[pos + 10:pos + 12])[0]
        crc32_val, comp_sz, uncomp_sz = struct.unpack("<III", cd_bytes[pos + 16:pos + 28])
        nlen, elen, clen = struct.unpack("<HHH", cd_bytes[pos + 28:pos + 34])
        local_off = struct.unpack("<I", cd_bytes[pos + 42:pos + 46])[0]
        name = cd_bytes[pos + 46:pos + 46 + nlen].decode("utf-8", errors="replace")
        extra = cd_bytes[pos + 46 + nlen:pos + 46 + nlen + elen]
        pos += 46 + nlen + elen + clen
        if comp_sz == 0xFFFFFFFF or uncomp_sz == 0xFFFFFFFF or local_off == 0xFFFFFFFF:
            comp_sz, uncomp_sz, local_off = _parse_zip64_extra(extra, comp_sz, uncomp_sz, local_off)
        entries.append(ZipEntryMeta(name, comp_type, comp_sz, uncomp_sz, crc32_val, local_off))
    return entries


class RemoteZipRangeReader:
    """Read individual entries from a remote HTTP Range-capable ZIP/ZIP64 without downloading the archive."""

    def __init__(self, url: str, *, timeout: float = 30.0) -> None:
        self.url = url
        self.timeout = timeout
        req = urllib.request.Request(url, method="HEAD", headers={"User-Agent": "infer-rsi/ad6"})
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            self.final_url = resp.geturl()
            self.size = int(resp.headers["Content-Length"])

    def fetch_range(self, start: int, end: int) -> bytes:
        req = urllib.request.Request(
            self.final_url,
            headers={"Range": f"bytes={start}-{end}", "User-Agent": "infer-rsi/ad6"},
        )
        with urllib.request.urlopen(req, timeout=self.timeout) as resp:
            return resp.read()

    def list_entries(self) -> list[ZipEntryMeta]:
        tail_start = max(0, self.size - 65536)
        tail = self.fetch_range(tail_start, self.size - 1)
        eocd_pos = tail.rfind(b"PK\x05\x06")
        if eocd_pos < 0:
            raise ValueError(f"ZIP EOCD signature not found in remote archive: {self.url}")
        _, _, _, entries_tot, cd_size, cd_off, _ = struct.unpack("<HHHHIIH", tail[eocd_pos + 4:eocd_pos + 22])
        if cd_size == 0xFFFFFFFF or cd_off == 0xFFFFFFFF or entries_tot == 0xFFFF:
            loc_pos = tail.rfind(b"PK\x06\x07", 0, eocd_pos)
            if loc_pos < 0:
                raise ValueError("ZIP64 EOCD locator missing")
            z64_off = struct.unpack("<Q", tail[loc_pos + 8:loc_pos + 16])[0]
            z64 = self.fetch_range(z64_off, z64_off + 56)
            if z64[:4] != b"PK\x06\x06":
                raise ValueError("Invalid ZIP64 EOCD record")
            entries_tot, cd_size, cd_off = struct.unpack("<QQQ", z64[32:56])
        cd_bytes = self.fetch_range(cd_off, cd_off + cd_size - 1)
        return _parse_central_directory(cd_bytes)

    def read_entry(self, meta: ZipEntryMeta) -> bytes:
        hdr = self.fetch_range(meta.local_header_offset, meta.local_header_offset + 29)
        if hdr[:4] != b"PK\x03\x04":
            raise ValueError(f"Invalid local ZIP header for {meta.name}")
        fn_len, ex_len = struct.unpack("<HH", hdr[26:30])
        data_start = meta.local_header_offset + 30 + fn_len + ex_len
        comp = self.fetch_range(data_start, data_start + meta.comp_size - 1)
        raw = comp if meta.compress_type == zipfile.ZIP_STORED else zlib.decompress(comp, -zlib.MAX_WBITS)
        if (zlib.crc32(raw) & 0xFFFFFFFF) != meta.crc32:
            raise ValueError(f"CRC32 mismatch on remote ZIP entry {meta.name}")
        return raw


def _select_uniform_pandaset_bundles(
    entry_names: list[str],
    cam_names: tuple[str, ...],
    max_bundles: int,
) -> list[tuple[str, str, dict[str, str]]]:
    """Group `<scene>/camera/<cam>/<frame>.jpg` into synchronized bundles, uniformly spanning all scenes."""
    scene_cam_frames: dict[str, dict[str, dict[str, str]]] = {}
    cam_set = set(cam_names)
    for name in entry_names:
        if not name.lower().endswith((".jpg", ".jpeg")):
            continue
        parts = [p for p in name.split("/") if p]
        if "camera" not in parts:
            continue
        idx = parts.index("camera")
        if idx < 1 or idx + 2 >= len(parts):
            continue
        scene_id, cam, fname = parts[idx - 1], parts[idx + 1], parts[idx + 2]
        if cam not in cam_set:
            continue
        stem = Path(fname).stem
        scene_cam_frames.setdefault(scene_id, {}).setdefault(cam, {})[stem] = name

    per_scene_bundles: dict[str, list[tuple[str, str, dict[str, str]]]] = {}
    for scene_id in sorted(scene_cam_frames):
        cam_map = scene_cam_frames[scene_id]
        if not all(c in cam_map for c in cam_names):
            continue
        common_frames = sorted(set.intersection(*(set(cam_map[c]) for c in cam_names)))
        if not common_frames:
            continue
        per_scene_bundles[scene_id] = [
            (scene_id, fid, {c: cam_map[c][fid] for c in cam_names})
            for fid in common_frames
        ]

    # Round-robin pick well-spaced frames across all scenes to maximize visual/driving diversity
    scenes = sorted(per_scene_bundles)
    if not scenes:
        return []
    per_scene_quota = max(1, (max_bundles + len(scenes) - 1) // len(scenes))
    selected: list[tuple[str, str, dict[str, str]]] = []
    cursors: dict[str, list[tuple[str, str, dict[str, str]]]] = {}
    for sc in scenes:
        blist = per_scene_bundles[sc]
        if len(blist) <= per_scene_quota:
            cursors[sc] = list(blist)
        else:
            step = len(blist) / float(per_scene_quota)
            cursors[sc] = [blist[min(len(blist) - 1, int(i * step))] for i in range(per_scene_quota)]

    idx_round = 0
    while len(selected) < max_bundles:
        added = False
        for sc in scenes:
            if idx_round < len(cursors[sc]):
                selected.append(cursors[sc][idx_round])
                added = True
                if len(selected) >= max_bundles:
                    break
        if not added:
            break
        idx_round += 1
    return selected


def prepare_pandaset_dataset(
    *,
    out_dir: str | Path,
    zip_url: str = PANDASET_HF_ZIP_URL,
    local_zip: str | Path | None = None,
    num_cams: int = 4,
    max_bundles: int = 240,
    workers: int = 8,
) -> dict[str, Any]:
    """Extract synchronized CC-BY-4.0 PandaSet multi-camera JPEGs & build `ad6_vision_manifest.json`."""
    out_root = Path(out_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    cams = max(1, min(6, int(num_cams)))
    cam_names = PANDASET_DEFAULT_CAMS[:cams] if cams <= 4 else PANDASET_ALL_CAMS[:cams]

    meta_by_name: dict[str, ZipEntryMeta] = {}
    reader: RemoteZipRangeReader | None = None
    source_ref = str(local_zip) if local_zip else str(zip_url)

    if local_zip is not None:
        zp = Path(local_zip)
        if not zp.is_file():
            raise FileNotFoundError(f"Local PandaSet ZIP not found: {local_zip}")
        with zipfile.ZipFile(zp, "r") as zf:
            entry_names = zf.namelist()
    else:
        reader = RemoteZipRangeReader(zip_url)
        entries = reader.list_entries()
        meta_by_name = {e.name: e for e in entries}
        entry_names = list(meta_by_name)

    selected = _select_uniform_pandaset_bundles(entry_names, cam_names, max(1, int(max_bundles)))
    if not selected:
        raise ValueError(f"No synchronized {cams}-camera PandaSet bundles found in {source_ref}")

    jobs: list[tuple[str, str, str, str, Path]] = []
    for scene_id, frame_id, cam_to_entry in selected:
        for cam in cam_names:
            entry_name = cam_to_entry[cam]
            rel_out = Path("samples") / scene_id / cam / f"{frame_id}.jpg"
            jobs.append((scene_id, frame_id, cam, entry_name, out_root / rel_out))

    frame_meta: dict[tuple[str, str, str], tuple[str, str, int]] = {}
    if local_zip is not None:
        with zipfile.ZipFile(Path(local_zip), "r") as zf:
            for scene_id, frame_id, cam, entry_name, dst in jobs:
                raw = zf.read(entry_name)
                if raw[:3] != b"\xff\xd8\xff":
                    raise ValueError(f"Non-JPEG payload in {entry_name}")
                dst.parent.mkdir(parents=True, exist_ok=True)
                dst.write_bytes(raw)
                sha = hashlib.sha256(raw).hexdigest()
                rel = dst.relative_to(out_root).as_posix()
                frame_meta[(scene_id, frame_id, cam)] = (rel, sha, len(raw))
    else:
        assert reader is not None

        def _fetch_one(job: tuple[str, str, str, str, Path]) -> tuple[tuple[str, str, str], tuple[str, str, int]]:
            scene_id, frame_id, cam, entry_name, dst = job
            raw = reader.read_entry(meta_by_name[entry_name])
            if raw[:3] != b"\xff\xd8\xff":
                raise ValueError(f"Non-JPEG payload in remote entry {entry_name}")
            dst.parent.mkdir(parents=True, exist_ok=True)
            dst.write_bytes(raw)
            sha = hashlib.sha256(raw).hexdigest()
            rel = dst.relative_to(out_root).as_posix()
            return (scene_id, frame_id, cam), (rel, sha, len(raw))

        with ThreadPoolExecutor(max_workers=max(1, int(workers))) as pool:
            futs = [pool.submit(_fetch_one, j) for j in jobs]
            for fut in as_completed(futs):
                k, v = fut.result()
                frame_meta[k] = v

    bundles_out: list[dict[str, Any]] = []
    all_shas: list[str] = []
    all_sizes: list[int] = []
    scenes_used: set[str] = set()
    sha_lines: list[str] = []
    for scene_id, frame_id, _ in selected:
        scenes_used.add(scene_id)
        frames = []
        for cam in cam_names:
            rel, sha, sz = frame_meta[(scene_id, frame_id, cam)]
            all_shas.append(sha)
            all_sizes.append(sz)
            sha_lines.append(f"{sha}  {rel}")
            frames.append({"cam_id": cam, "rel_path": rel, "sha256": sha, "bytes": sz})
        bundles_out.append({
            "bundle_id": f"pandaset_s{scene_id}_f{frame_id}",
            "scene_hint": f"PandaSet real road scene {scene_id} frame {frame_id}",
            "frames": frames,
        })

    notice_path = out_root / "NOTICE_PANDASET_CC_BY_4.0.txt"
    notice_path.write_text(PANDASET_NOTICE_TEXT, encoding="utf-8")
    manifest: dict[str, Any] = {
        "schema_version": "1.0.0",
        "dataset": "pandaset_cc_by_4_0",
        "vision_data_source": VISION_SOURCE_REAL_PANDASET,
        "license": "CC-BY-4.0",
        "commercial_use_allowed": True,
        "attribution": "Scale AI, Inc. & Hesai Photonics Technology Co., Ltd. (PandaSet, CC BY 4.0)",
        "notice_file": notice_path.name,
        "source_url": source_ref,
        "cameras": list(cam_names),
        "scene_count": len(scenes_used),
        "bundle_count": len(bundles_out),
        "frame_count": len(all_shas),
        "unique_sha256_count": len(set(all_shas)),
        "unique_sha256_ratio": round(len(set(all_shas)) / max(len(all_shas), 1), 4),
        "avg_image_bytes": round(sum(all_sizes) / max(len(all_sizes), 1), 1),
        "total_image_bytes": sum(all_sizes),
        "bundles": bundles_out,
    }
    manifest_path = out_root / "ad6_vision_manifest.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    for extra_p in (notice_path, manifest_path):
        sha_lines.append(f"{hashlib.sha256(extra_p.read_bytes()).hexdigest()}  {extra_p.name}")
    (out_root / "SHA256SUMS.txt").write_text("\n".join(sorted(sha_lines)) + "\n", encoding="utf-8")

    return {
        "ok": True,
        "manifest_path": str(manifest_path),
        "notice_path": str(notice_path),
        "vision_data_source": VISION_SOURCE_REAL_PANDASET,
        "license": "CC-BY-4.0",
        "commercial_use_allowed": True,
        "scene_count": len(scenes_used),
        "bundle_count": len(bundles_out),
        "frame_count": len(all_shas),
        "unique_sha256_ratio": manifest["unique_sha256_ratio"],
        "avg_image_bytes": manifest["avg_image_bytes"],
        "total_image_mb": round(sum(all_sizes) / (1024 * 1024), 2),
    }
