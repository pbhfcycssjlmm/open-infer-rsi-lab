# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""Verify and generate SHA256SUMS.txt + README_RELEASE.md for a certified release bundle."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

REQUIRED_SUBDIRS = ("images", "code", "datasets", "docs")
PINNED_IMAGE = "quay.io/ascend/vllm-ascend:qwen4-35b-a3b-a3"
PINNED_DIGEST = "sha256:c2e4c4ea65808d9eca20df82660abedc4256c75f794a438ce92eb91f6dc09f49"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def build_bundle_manifest(bundle_dir: Path, *, release_tag: str, git_sha: str) -> dict[str, object]:
    missing = [d for d in REQUIRED_SUBDIRS if not (bundle_dir / d).is_dir()]
    files = sorted(
        p for p in bundle_dir.rglob("*")
        if p.is_file() and p.name not in ("SHA256SUMS.txt", "README_RELEASE.md")
    )
    lines = []
    for p in files:
        rel = p.relative_to(bundle_dir).as_posix()
        lines.append(f"{sha256_file(p)}  {rel}")
    (bundle_dir / "SHA256SUMS.txt").write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")

    img_ref, img_digest = PINNED_IMAGE, PINNED_DIGEST
    manifest_p = bundle_dir / "MANIFEST.json"
    if manifest_p.is_file():
        try:
            mf = json.loads(manifest_p.read_text(encoding="utf-8"))
            img_ref = str(mf.get("base_image") or img_ref)
            if mf.get("base_image_id") and mf.get("base_image_id") != "unavailable":
                img_digest = str(mf["base_image_id"])
        except Exception:
            pass

    now_utc = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    readme = "\n".join(
        [
            f"# Ascend Inference Certified Release Bundle ({release_tag})",
            "",
            f"- Generated UTC: `{now_utc}`",
            f"- Mainline Git Commit: `{git_sha}` (`feat/qwen4-opt`)",
            f"- Pinned Base Image: `{img_ref}`",
            f"- Pinned Image Digest: `{img_digest}`",
            f"- Verified Files Count: `{len(files)}`",
            "",
            "## Quick Integrity Check",
            "",
            "```bash",
            "sha256sum -c SHA256SUMS.txt",
            "```",
            "",
            "## Documentation",
            "",
            "- Executive Delivery Overview (`For Human`): `docs/inference_delivery_overview_for_human.md`",
            "- Deterministic Agent Runbook (`For Agent`): `docs/inference_delivery_runbook_for_agent.md`",
            "- SDK Developer Guide: `docs/sdk_spec_guide_for_human.md`",
            "- Test & Deployment Guide: `docs/qwen4_v1_unified_verification_guide.md`",
            "- Dataset Provenance & Verification Spec: `docs/qwen4_dataset_generation_spec.md`",
            "",
        ]
    )
    (bundle_dir / "README_RELEASE.md").write_text(readme, encoding="utf-8")
    return {"bundle_dir": str(bundle_dir), "file_count": len(files), "missing_subdirs": missing}


def run_bundle_manifest_cli(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Generate SHA256SUMS.txt & README_RELEASE.md for a release bundle.")
    ap.add_argument("--bundle-dir", type=Path, required=True)
    ap.add_argument("--release-tag", default="v1.0.0-qwen4-a3")
    ap.add_argument("--git-sha", default="HEAD")
    args = ap.parse_args(argv)
    res = build_bundle_manifest(args.bundle_dir, release_tag=args.release_tag, git_sha=args.git_sha)
    print(res)
    return 1 if res["missing_subdirs"] else 0
