# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Daily upstream image discovery, smoke-status tracking, and safe pruning lifecycle."""

from __future__ import annotations

import argparse
import datetime as dt
import email.utils
import json
import os
import urllib.request
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

PROTECTED_STATUSES = frozenset({"pinned_stable"})
VALID_STATUSES = frozenset(
    {"pinned_stable", "candidate_pulled", "verified_baseline", "smoke_failed", "retired"}
)


def utc_now_iso() -> str:
    return dt.datetime.now(dt.timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def parse_timestamp(raw: str) -> dt.datetime:
    if not raw:
        return dt.datetime(1970, 1, 1, tzinfo=dt.timezone.utc)
    try:
        return dt.datetime.fromisoformat(raw.replace("Z", "+00:00")).astimezone(dt.timezone.utc)
    except ValueError:
        parsed = email.utils.parsedate_to_datetime(raw)
        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=dt.timezone.utc)
        return parsed.astimezone(dt.timezone.utc)


@dataclass
class ImageRecord:
    series_key: str
    source_ref: str
    digest: str
    status: str = "candidate_pulled"
    mirror_ref: str = ""
    published_at: str = ""
    pulled_at: str = ""
    smoke_notes: str = ""
    size_gib: float = 0.0
    tags: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def load_catalog(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {"schema_version": "1.0", "updated_at_utc": utc_now_iso(), "images": []}
    return json.loads(path.read_text(encoding="utf-8"))


def save_catalog(path: Path, catalog: dict[str, Any]) -> None:
    catalog["updated_at_utc"] = utc_now_iso()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(catalog, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def discover_quay_tags(
    repo: str,
    wanted_tags: list[str],
    *,
    limit: int = 80,
    timeout: int = 20,
) -> list[dict[str, str]]:
    """Query Quay.io active tags using ambient proxy / TUN routing (no hardcoded ports)."""
    url = f"https://quay.io/api/v1/repository/{repo}/tag/?limit={limit}&onlyActiveTags=true"
    req = urllib.request.Request(url, headers={"User-Agent": "infer-rsi-image-lifecycle/1.0"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        payload = json.loads(resp.read().decode("utf-8"))
    wanted = set(wanted_tags)
    found: list[dict[str, str]] = []
    for item in payload.get("tags", []):
        name = item.get("name", "")
        if wanted and name not in wanted:
            continue
        found.append(
            {
                "tag": name,
                "source_ref": f"quay.io/{repo}:{name}",
                "digest": item.get("manifest_digest", ""),
                "published_at": parse_timestamp(item.get("last_modified", "")).isoformat().replace("+00:00", "Z"),
            }
        )
    return found


def diff_new_images(
    discovered: list[dict[str, str]],
    catalog: dict[str, Any],
    series_map: dict[str, str] | None = None,
) -> list[dict[str, str]]:
    """Return only upstream images whose (series_key, digest) is not yet recorded."""
    known = {(item.get("series_key", ""), item.get("digest", "")) for item in catalog.get("images", [])}
    known_digests = {item.get("digest", "") for item in catalog.get("images", []) if item.get("digest")}
    pending: list[dict[str, str]] = []
    for item in discovered:
        tag = item["tag"]
        series = (series_map or {}).get(tag, tag)
        digest = item.get("digest", "")
        if not digest or (series, digest) in known or digest in known_digests:
            continue
        pending.append({**item, "series_key": series})
    return pending


def upsert_image_record(catalog: dict[str, Any], record: ImageRecord) -> None:
    if record.status not in VALID_STATUSES:
        raise ValueError(f"Unsupported image status: {record.status}")
    images = catalog.setdefault("images", [])
    for idx, existing in enumerate(images):
        if existing.get("digest") == record.digest and existing.get("series_key") == record.series_key:
            images[idx] = record.to_dict()
            return
    images.append(record.to_dict())


def plan_pruning(
    catalog: dict[str, Any],
    *,
    keep_verified: int = 2,
    keep_failed: int = 1,
    max_age_days: int = 7,
    active_container_images: set[str] | None = None,
    now_utc: dt.datetime | None = None,
) -> dict[str, Any]:
    """Compute safe image retirement & deletion plan with 4 non-negotiable guardrails."""
    now = now_utc or dt.datetime.now(dt.timezone.utc)
    active = {ref.strip() for ref in (active_container_images or set()) if ref.strip()}
    by_series: dict[str, list[dict[str, Any]]] = {}
    for item in catalog.get("images", []):
        by_series.setdefault(item.get("series_key", "default"), []).append(item)

    keep_list: list[dict[str, Any]] = []
    prune_list: list[dict[str, Any]] = []

    for series, items in sorted(by_series.items()):
        ordered = sorted(
            items,
            key=lambda x: parse_timestamp(x.get("pulled_at") or x.get("published_at") or ""),
            reverse=True,
        )
        kept_verified = 0
        kept_failed = 0
        for item in ordered:
            status = item.get("status", "candidate_pulled")
            refs = {item.get("source_ref", ""), item.get("mirror_ref", ""), item.get("digest", "")}
            age_days = (now - parse_timestamp(item.get("pulled_at") or item.get("published_at") or "")).total_seconds() / 86400.0
            if status in PROTECTED_STATUSES:
                keep_list.append({**item, "keep_reason": "pinned_stable"})
                continue
            if refs & active:
                keep_list.append({**item, "keep_reason": "in_use_by_container"})
                continue
            if status == "verified_baseline":
                if kept_verified < keep_verified:
                    kept_verified += 1
                    keep_list.append({**item, "keep_reason": f"recent_verified_{kept_verified}/{keep_verified}"})
                else:
                    prune_list.append({**item, "prune_reason": f"exceeds_keep_verified({keep_verified})"})
            elif status == "smoke_failed":
                if kept_failed < keep_failed and age_days <= max_age_days:
                    kept_failed += 1
                    keep_list.append({**item, "keep_reason": f"recent_failed_debug_{kept_failed}/{keep_failed}"})
                else:
                    prune_list.append({**item, "prune_reason": "stale_smoke_failed"})
            elif status == "retired":
                prune_list.append({**item, "prune_reason": "explicitly_retired"})
            else:  # candidate_pulled
                if age_days > max_age_days:
                    prune_list.append({**item, "prune_reason": f"candidate_older_than_{max_age_days}d"})
                else:
                    keep_list.append({**item, "keep_reason": "active_candidate"})

    reclaim_gib = round(sum(float(x.get("size_gib", 0.0) or 0.0) for x in prune_list), 2)
    return {
        "evaluated_at_utc": now.replace(microsecond=0).isoformat().replace("+00:00", "Z"),
        "keep_count": len(keep_list),
        "prune_count": len(prune_list),
        "estimated_reclaim_gib": reclaim_gib,
        "keep": keep_list,
        "prune": prune_list,
    }


def build_prune_commands(prune_plan: dict[str, Any], *, runtime: str = "nerdctl") -> list[str]:
    """Generate idempotent local container-runtime deletion commands for pruned images."""
    cmds: list[str] = []
    seen: set[str] = set()
    for item in prune_plan.get("prune", []):
        for ref in (item.get("source_ref", ""), item.get("mirror_ref", "")):
            if ref and ref not in seen:
                seen.add(ref)
                cmds.append(f"{runtime} rmi {ref} || true")
    return cmds


def _cli_impl(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Daily upstream image discovery and safe pruning planner.")
    ap.add_argument("action", choices=["discover", "plan-prune"])
    ap.add_argument("--repo", default="ascend/vllm-ascend")
    ap.add_argument("--tags", default="nightly-releases-v0.35.0rc-a5,nightly-main-a5,nightly-releases-v0.35.0rc-a3")
    ap.add_argument("--catalog", required=True)
    ap.add_argument("--keep-verified", type=int, default=2)
    ap.add_argument("--keep-failed", type=int, default=1)
    ap.add_argument("--max-age-days", type=int, default=7)
    ap.add_argument("--active-images", default="")
    ap.add_argument("--runtime", default="nerdctl")
    args = ap.parse_args(argv)

    cat_path = Path(args.catalog)
    catalog = load_catalog(cat_path)
    if args.action == "discover":
        wanted = [t.strip() for t in args.tags.split(",") if t.strip()]
        discovered = discover_quay_tags(args.repo, wanted)
        pending = diff_new_images(discovered, catalog)
        print(json.dumps({"discovered": discovered, "new_to_pull": pending}, indent=2, ensure_ascii=False))
        return 0

    active = {s.strip() for s in args.active_images.split(",") if s.strip()}
    plan = plan_pruning(
        catalog,
        keep_verified=args.keep_verified,
        keep_failed=args.keep_failed,
        max_age_days=args.max_age_days,
        active_container_images=active,
    )
    plan["commands"] = build_prune_commands(plan, runtime=args.runtime)
    print(json.dumps(plan, indent=2, ensure_ascii=False))
    return 0


def _cli(argv: list[str] | None = None) -> int:
    if os.environ.get("INFER_RSI_PROFILE_LOG", "").strip().lower() not in {"0", "off", "false", "none"}:
        try:
            from infer_rsi.ops.tool_kb_profiler import profile_cli_main
            return profile_cli_main("daily_image_lifecycle", _cli_impl, argv)
        except ImportError:
            pass
    return _cli_impl(argv)


if __name__ == "__main__":
    raise SystemExit(_cli())
