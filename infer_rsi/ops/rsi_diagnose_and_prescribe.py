#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Official Ops Tool (`rsi_diagnose_and_prescribe`): joint Scorecard x Profile x Wiki diagnoser.

Combines benchmark scorecards (`cc_stage_score.json`), device profiler outputs
(`online_npu_profile_diagnose.json`), optional local knowledge-base wikis, and
optional Python source trees (`source_hotspot_locator`) to emit P0/P1/P2 ranked
action prescriptions across 4 generic inference bottleneck regimes:
  1. `MULTIMODAL_WARMUP_OR_ENCODER_SPIKE`
  2. `AICPU_FALLBACK_OR_HOST_SYNC_STALL`
  3. `QUEUEING_HOL_OR_PROXY_CEILING`
  4. `COMPUTE_BOUND_SATURATION`

Python stdlib only; supports both standalone script execution and module import.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import re
import statistics
import sys
from typing import Any, Iterable

try:
    from infer_rsi.ops.source_hotspot_locator import locate_hotspots
except ImportError:  # standalone single-file execution without PYTHONPATH
    _OPS_DIR = str(Path(__file__).resolve().parent)
    if _OPS_DIR not in sys.path:
        sys.path.insert(0, _OPS_DIR)
    from source_hotspot_locator import locate_hotspots  # type: ignore[no-redef]

DEFAULT_DIE_KV_GIB = 29.84
PY_PROXY_WARN_QPS = 65.0
PY_PROXY_CEIL_QPS = 89.0

REGIME_MM_WARMUP = "MULTIMODAL_WARMUP_OR_ENCODER_SPIKE"
REGIME_AICPU_OR_SYNC = "AICPU_FALLBACK_OR_HOST_SYNC_STALL"
REGIME_QUEUE_OR_PROXY = "QUEUEING_HOL_OR_PROXY_CEILING"
REGIME_COMPUTE_BOUND = "COMPUTE_BOUND_SATURATION"

_PRIORITY_RANK: dict[str, int] = {"P0": 0, "P1": 1, "P2": 2}
_QUEUE_SUBSETS: frozenset[str] = frozenset({
    "high_hotspot_skew",
    "high_mixed_interference",
    "high_tidal_phase_shift",
})
_WIKI_EXTS: frozenset[str] = frozenset({".md", ".txt", ".rst", ".json"})


def _safe_float(val: Any, default: float = 0.0) -> float:
    try:
        if val is None or isinstance(val, bool):
            return default
        return float(val)
    except (TypeError, ValueError):
        return default


def _extract_subsets(scorecard: dict[str, Any]) -> list[dict[str, Any]]:
    raw = (
        scorecard.get("subdatasets")
        or scorecard.get("sub_datasets")
        or scorecard.get("subsets")
        or scorecard.get("measurements")
        or []
    )
    if isinstance(raw, dict):
        return [{"sub_id": str(k), **(v if isinstance(v, dict) else {})} for k, v in raw.items()]
    return [dict(item) for item in raw if isinstance(item, dict)]


def _unwrap_profile(profile: dict[str, Any]) -> dict[str, Any]:
    if isinstance(profile.get("diagnosis"), dict):
        return profile["diagnosis"]
    return profile


def search_wiki_entries(
    wiki_dir: str | Path,
    keywords: Iterable[str],
    *,
    top_k: int = 5,
) -> list[dict[str, Any]]:
    """Keyword-rank generic wiki entries under `wiki_dir`."""
    root = Path(wiki_dir)
    if not root.is_dir():
        return []
    kw_list = [k.strip().lower() for k in keywords if k and len(k.strip()) >= 2]
    if not kw_list:
        return []

    hits: list[dict[str, Any]] = []
    for path in sorted(root.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in _WIKI_EXTS:
            continue
        if any(part.startswith(".") for part in path.relative_to(root).parts):
            continue
        try:
            text = path.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue
        low = text.lower()
        rel = path.relative_to(root).as_posix()
        rel_low = rel.lower()
        matched: list[str] = []
        score = 0
        for kw in kw_list:
            cnt = low.count(kw)
            in_path = kw in rel_low
            if cnt > 0 or in_path:
                matched.append(kw)
                score += min(cnt, 5) + (4 if in_path else 0)
        if score <= 0:
            continue
        title = path.stem
        for line in text.splitlines()[:20]:
            m = re.match(r"^\s*#\s+(.+?)\s*$", line)
            if m:
                title = m.group(1).strip()
                break
        hits.append({
            "path": rel,
            "title": title,
            "score": score,
            "matched_keywords": sorted(set(matched)),
        })

    hits.sort(key=lambda x: (-x["score"], x["path"]))
    return hits[: max(1, int(top_k))]


def _detect_multimodal(
    scorecard: dict[str, Any],
    subs: list[dict[str, Any]],
) -> dict[str, Any] | None:
    meta = scorecard.get("metadata") or {}
    mm_obj = scorecard.get("mm_warmup") if isinstance(scorecard.get("mm_warmup"), dict) else {}

    spike = bool(
        meta.get("mm_warmup_cold_spike")
        or mm_obj.get("spike")
        or mm_obj.get("cold_spike")
    )
    first_ms = _safe_float(meta.get("mm_warmup_first_frame_ms", mm_obj.get("first_frame_ms", 0.0)))
    last_ms = _safe_float(meta.get("mm_warmup_last_frame_ms", mm_obj.get("last_frame_ms", 0.0)))
    delta_ms = _safe_float(
        meta.get("mm_warmup_cold_delta_ms", mm_obj.get("cold_delta_ms", max(0.0, first_ms - last_ms)))
    )
    mm_errors = int(_safe_float(meta.get("mm_warmup_errors", mm_obj.get("errors", 0))))

    mm_subs = [
        s for s in subs
        if "multimodal" in str(s.get("sub_id", "")).lower() or bool(s.get("multimodal"))
    ]
    other_subs = [s for s in subs if s not in mm_subs]
    other_ttfts = [
        _safe_float(s.get("ttft_p95_ms"))
        for s in other_subs
        if _safe_float(s.get("ttft_p95_ms")) > 0.0
    ]
    med_other = statistics.median(other_ttfts) if other_ttfts else 0.0

    mm_ttft = max((_safe_float(s.get("ttft_p95_ms")) for s in mm_subs), default=0.0)
    mm_ratio = (mm_ttft / med_other) if (med_other > 0.0 and mm_ttft > 0.0) else 0.0
    ttft_anomaly = (mm_ratio >= 1.8 and mm_ttft >= 500.0) or (med_other == 0.0 and mm_ttft >= 2500.0)

    if not (spike or mm_errors > 0 or ttft_anomaly):
        return None

    evidence: list[str] = []
    if spike:
        evidence.append(
            f"mm_warmup cold spike detected (first={first_ms:.1f}ms, last={last_ms:.1f}ms, delta={delta_ms:.1f}ms)"
        )
    if mm_errors > 0:
        evidence.append(f"mm_warmup recorded {mm_errors} error(s) before measured rounds")
    if ttft_anomaly:
        if med_other > 0.0:
            evidence.append(
                f"multimodal TTFT p95 ({mm_ttft:.1f}ms) is {mm_ratio:.2f}x median of non-MM subsets ({med_other:.1f}ms)"
            )
        else:
            evidence.append(f"multimodal TTFT p95 elevated at {mm_ttft:.1f}ms")

    priority = "P0" if (spike or mm_errors > 0 or mm_ratio >= 2.5) else "P1"
    severity = (100 if priority == "P0" else 65) + int(min(30, mm_ratio * 5))
    return {
        "priority": priority,
        "severity": severity,
        "regime": REGIME_MM_WARMUP,
        "evidence": evidence,
        "root_cause_hypothesis": (
            "Vision encoder / multimodal preprocessing path incurred cold JIT/ACLGraph compilation or "
            "unwarmed Prefill/encoder instances before Round 1, inflating multimodal TTFT p95."
        ),
        "recommended_commands": [
            "python3 -m infer_rsi.bench.cc_stage_score --mm-warmup-per-prefill 2 --mm-warmup-target-url <prefill_url> ...",
            "python3 -m infer_rsi.ops.source_hotspot_locator --source-root <src> --subsystem multimodal --top-k 10",
            "python3 -m infer_rsi.ops.online_npu_profile_diagnose --url <engine_url> --profile-dir <out_dir>",
        ],
        "wiki_keywords": ["multimodal", "vision", "warmup", "encoder", "ttft", "mrope"],
        "_locator_ops": [],
        "_locator_subsystem": "multimodal",
    }


def _detect_aicpu_or_host_sync(
    prof: dict[str, Any],
) -> dict[str, Any] | None:
    if not prof:
        return None
    total_ms = _safe_float(prof.get("total_compute_ms"), 0.0)
    aicpu_ms = _safe_float(prof.get("aicpu_total_ms"), 0.0)
    if "aicpu_pct" in prof:
        aicpu_pct = _safe_float(prof.get("aicpu_pct"), 0.0)
    else:
        aicpu_pct = (100.0 * aicpu_ms / total_ms) if total_ms > 0.0 else 0.0

    top_aicpu = [x for x in (prof.get("top_aicpu_fallbacks") or []) if isinstance(x, dict)]
    sync_wall = prof.get("host_d2h_sync_wall") if isinstance(prof.get("host_d2h_sync_wall"), dict) else {}
    host_free_pct = _safe_float(
        prof.get("host_free_pct", sync_wall.get("npu_free_bubble_pct", 0.0)), 0.0
    )
    d2h_wall_pct = _safe_float(
        prof.get("d2h_sync_pct", sync_wall.get("wall_share_pct", 0.0)), 0.0
    )
    true_sync_ms = _safe_float(sync_wall.get("true_sync_barrier_ms", 0.0), 0.0)
    verdict = str(sync_wall.get("attribution_verdict", ""))

    has_aicpu = aicpu_pct > 2.0 or len(top_aicpu) > 0
    has_host_stall = (
        host_free_pct > 25.0
        or d2h_wall_pct > 25.0
        or verdict in ("TRUE_SYNC_OR_D2H_BARRIER", "HOST_DISPATCH_AND_METADATA_IDLE_BUBBLE")
    )
    if not (has_aicpu or has_host_stall):
        return None

    hotspot_ops: list[str] = []
    for item in top_aicpu[:5]:
        op = str(item.get("op_type") or item.get("name") or "").strip()
        if op and op not in hotspot_ops:
            hotspot_ops.append(op)
    for item in (sync_wall.get("sync_ops") or [])[:3]:
        op = str(item.get("op_type") or "").strip()
        if op and op not in hotspot_ops:
            hotspot_ops.append(op)
    for item in (sync_wall.get("true_sync_apis") or [])[:3]:
        op = str(item.get("api_name") or "").strip()
        if op and op not in hotspot_ops:
            hotspot_ops.append(op)

    evidence: list[str] = []
    if has_aicpu:
        top_desc = ", ".join(
            f"{x.get('op_type', x.get('name', 'unknown'))}({x.get('total_ms', 0)}ms)"
            for x in top_aicpu[:3]
        ) or "none listed"
        evidence.append(f"AiCPU fallback share={aicpu_pct:.2f}% ({aicpu_ms:.2f}ms); top ops: {top_desc}")
    if has_host_stall:
        evidence.append(
            f"host_free_pct={host_free_pct:.2f}%, d2h_sync_wall_pct={d2h_wall_pct:.2f}%, "
            f"true_sync_barrier_ms={true_sync_ms:.2f}ms (verdict={verdict or 'N/A'})"
        )

    is_p0 = aicpu_pct > 5.0 or host_free_pct > 40.0 or d2h_wall_pct > 35.0 or (aicpu_pct > 2.0 and len(top_aicpu) > 0)
    priority = "P0" if is_p0 else "P1"
    severity = (105 if is_p0 else 70) + int(min(30, aicpu_pct + host_free_pct * 0.3))
    op_flags = " ".join(f"--op {op}" for op in hotspot_ops[:3]) or "--subsystem runner"
    return {
        "priority": priority,
        "severity": severity,
        "regime": REGIME_AICPU_OR_SYNC,
        "top_hotspot_ops": hotspot_ops,
        "evidence": evidence,
        "root_cause_hypothesis": (
            "Device timeline is stalled by AiCPU operator fallbacks and/or host-device synchronization "
            "or eager dispatch bubbles; replace fallback ops with vector/Triton/fused kernels and remove per-step D2H syncs."
        ),
        "recommended_commands": [
            f"python3 -m infer_rsi.ops.source_hotspot_locator --source-root <src> {op_flags} --top-k 10",
            "python3 -m infer_rsi.ops.overlay_source_tree --overlay-pkg-dir <overlay_dir> --verify-syntax --backup-dir <backup_dir>",
        ],
        "wiki_keywords": ["aicpu", "fallback", "sync", "d2h", "dispatch", "bubble", "triton", "aclgraph"],
        "_locator_ops": hotspot_ops[:5],
        "_locator_subsystem": "runner" if not hotspot_ops else "",
    }


def _detect_queueing_or_proxy_ceiling(
    scorecard: dict[str, Any],
    subs: list[dict[str, Any]],
    die_kv_gib: float,
) -> dict[str, Any] | None:
    if not scorecard and not subs:
        return None
    meta = scorecard.get("metadata") or {}
    evidence: list[str] = []
    max_tail_ratio = 0.0
    worst_sub = ""
    max_qps = _safe_float(scorecard.get("effective_goodput_qps", scorecard.get("qps", 0.0)), 0.0)
    hotspot_set_gib: float | None = None
    if "hotspot_set_gib" in meta:
        hotspot_set_gib = _safe_float(meta.get("hotspot_set_gib"))
    elif "hotspot_set_gib" in scorecard:
        hotspot_set_gib = _safe_float(scorecard.get("hotspot_set_gib"))

    low_sla_queue_subs: list[str] = []
    has_hotspot_subset = False
    for s in subs:
        sid = str(s.get("sub_id", "unknown"))
        qps = _safe_float(s.get("effective_goodput_qps", s.get("qps", s.get("req_s", 0.0))), 0.0)
        max_qps = max(max_qps, qps)
        if sid == "high_hotspot_skew":
            has_hotspot_subset = True
            if hotspot_set_gib is None and "hotspot_set_gib" in s:
                hotspot_set_gib = _safe_float(s.get("hotspot_set_gib"))

        ttft_p95 = _safe_float(s.get("ttft_p95_ms"), 0.0)
        ttft_p50 = _safe_float(s.get("ttft_p50_ms"), 0.0)
        tpot_p95 = _safe_float(s.get("tpot_p95_ms"), 0.0)
        tpot_p50 = _safe_float(s.get("tpot_p50_ms"), 0.0)
        ratio = 0.0
        if ttft_p50 > 0.0 and ttft_p95 > 0.0:
            ratio = max(ratio, ttft_p95 / ttft_p50)
        if tpot_p50 > 0.0 and tpot_p95 > 0.0:
            ratio = max(ratio, tpot_p95 / tpot_p50)
        if ratio > max_tail_ratio and (sid in _QUEUE_SUBSETS or ratio >= 3.0):
            max_tail_ratio = ratio
            worst_sub = sid

        sla = s.get("sla_pass_rate")
        spread = _safe_float(s.get("spread_pct"), 0.0)
        if sid in _QUEUE_SUBSETS and (
            (sla is not None and _safe_float(sla, 1.0) < 0.90)
            or spread > 15.0
        ):
            low_sla_queue_subs.append(
                f"{sid}(sla={_safe_float(sla, 1.0):.1%}, spread={spread:.1f}%, ttft_p95={ttft_p95:.0f}ms)"
            )

    proxy_risk = max_qps >= PY_PROXY_WARN_QPS
    tail_risk = max_tail_ratio >= 2.5 or len(low_sla_queue_subs) > 0
    if not (proxy_risk or tail_risk):
        return None

    if max_tail_ratio >= 2.5:
        evidence.append(f"p95/p50 tail ratio={max_tail_ratio:.2f}x on {worst_sub}")
    if low_sla_queue_subs:
        evidence.append(f"queue/interference degradation: {', '.join(low_sla_queue_subs)}")
    if proxy_risk:
        evidence.append(
            f"peak QPS={max_qps:.1f} req/s approaches/exceeds single-process Python proxy ceiling (~{PY_PROXY_CEIL_QPS:.0f} req/s)"
        )

    affinity_verdict = "UNKNOWN_ESTIMATE_HOTSET"
    if hotspot_set_gib is not None:
        if hotspot_set_gib <= die_kv_gib:
            affinity_verdict = "SCATTER_WINS"
            evidence.append(
                f"hotspot_set_gib={hotspot_set_gib:.2f} <= die_kv_gib={die_kv_gib:.2f} (SCATTER_WINS: replicate/scatter across dies)"
            )
        else:
            affinity_verdict = "AFFINITY_WINS"
            evidence.append(
                f"hotspot_set_gib={hotspot_set_gib:.2f} > die_kv_gib={die_kv_gib:.2f} (AFFINITY_WINS: prefix-affinity routing avoids KV thrash)"
            )
    elif has_hotspot_subset:
        evidence.append(
            f"hotspot replication/affinity inflection depends on single-die KV capacity (die_kv_gib={die_kv_gib:.2f} GiB)"
        )

    is_p0 = max_qps >= 75.0 or max_tail_ratio >= 4.0 or any("sla=0." in x for x in low_sla_queue_subs)
    priority = "P0" if is_p0 else "P1"
    severity = (95 if is_p0 else 68) + int(min(25, max_tail_ratio * 3 + (15 if proxy_risk else 0)))
    return {
        "priority": priority,
        "severity": severity,
        "regime": REGIME_QUEUE_OR_PROXY,
        "affinity_inflection": affinity_verdict,
        "die_kv_gib": round(float(die_kv_gib), 2),
        "evidence": evidence,
        "root_cause_hypothesis": (
            "Head-of-line queueing on mixed/skewed workloads, suboptimal prefix scatter vs. affinity relative "
            "to single-die KV capacity, or single-process Python proxy saturation (~89 req/s ceiling)."
        ),
        "recommended_commands": [
            "curl -s <proxy_url>/metrics_lite | python3 -m json.tool",
            "python3 starter_rr_proxy.py --workers 4 --max-inflight-per-backend <c> --backends <urls>",
            f"Compare hot-prefix working set against die_kv_gib={die_kv_gib:.2f} (scatter when smaller, affinity when larger) and tune wave admission / chunked prefill.",
        ],
        "wiki_keywords": ["queueing", "hol", "proxy", "hotspot", "affinity", "scatter", "waves", "kv_cache", "router"],
        "_locator_ops": [],
        "_locator_subsystem": "runner",
    }


def _detect_compute_bound(
    scorecard: dict[str, Any],
    subs: list[dict[str, Any]],
    prof: dict[str, Any],
    other_count: int,
) -> dict[str, Any] | None:
    evidence: list[str] = []
    prof_compute_bound = False
    if prof:
        total_ms = _safe_float(prof.get("total_compute_ms"), 0.0)
        aicpu_ms = _safe_float(prof.get("aicpu_total_ms"), 0.0)
        aicpu_pct = _safe_float(prof.get("aicpu_pct"), (100.0 * aicpu_ms / total_ms) if total_ms > 0.0 else 0.0)
        top_aicpu = prof.get("top_aicpu_fallbacks") or []
        sync_wall = prof.get("host_d2h_sync_wall") if isinstance(prof.get("host_d2h_sync_wall"), dict) else {}
        host_free_pct = _safe_float(prof.get("host_free_pct", sync_wall.get("npu_free_bubble_pct", 0.0)), 0.0)
        aicore_pct = _safe_float(prof.get("aicore_pct", max(0.0, 100.0 - aicpu_pct - host_free_pct)), 0.0)
        verdict = str(sync_wall.get("attribution_verdict", ""))
        if aicpu_pct <= 2.0 and len(top_aicpu) == 0 and (
            aicore_pct >= 75.0 or host_free_pct <= 25.0 or verdict == "COMPUTE_BOUND_LOW_IDLE"
        ):
            prof_compute_bound = True
            top_ops = [
                str(x.get("op_type") or x.get("name") or "")
                for x in (prof.get("top_compute_hotspots") or [])[:3]
                if isinstance(x, dict)
            ]
            evidence.append(
                f"Device compute-saturated: aicpu_pct={aicpu_pct:.2f}%, aicore_pct={aicore_pct:.1f}%, "
                f"host_free_pct={host_free_pct:.2f}% (top compute ops: {', '.join(o for o in top_ops if o) or 'N/A'})"
            )

    max_mfu = max((_safe_float(s.get("prefill_mfu_pct")) for s in subs), default=0.0)
    max_mbu = max((_safe_float(s.get("decode_mbu_pct")) for s in subs), default=0.0)
    sc_compute_bound = (max_mfu >= 50.0 or max_mbu >= 60.0) and other_count == 0
    if sc_compute_bound:
        evidence.append(f"High hardware utilization on scorecard: max_prefill_mfu={max_mfu:.1f}%, max_decode_mbu={max_mbu:.1f}%")

    if not (prof_compute_bound or sc_compute_bound):
        return None

    top_compute_ops = [
        str(x.get("op_type") or x.get("name") or "").strip()
        for x in (prof.get("top_compute_hotspots") or [])[:3]
        if isinstance(x, dict) and str(x.get("op_type") or x.get("name") or "").strip()
    ] if prof else []
    priority = "P1" if other_count == 0 else "P2"
    severity = 55 if priority == "P1" else 30
    return {
        "priority": priority,
        "severity": severity,
        "regime": REGIME_COMPUTE_BOUND,
        "evidence": evidence,
        "root_cause_hypothesis": (
            "AiCPU fallbacks and host idle bubbles are negligible while accelerator cores are saturated; "
            "further throughput/latency gains require reducing compute/memory work per token via graph capture, "
            "operator fusion, quantization, or speculative decoding."
        ),
        "recommended_commands": [
            "python3 <open-op-wiki>/scripts/query_kb.py --bottleneck compute -q fusion --json  # (or wiki_gate.py in clean-slate branch)",
            "python3 -m infer_rsi.ops.source_hotspot_locator --source-root <src> --subsystem graph --top-k 10",
            "Evaluate static graph capture, fused Triton/AscendC kernels, lower-bit quantization, or speculative decoding / MTP.",
        ],
        "wiki_keywords": ["compute", "fusion", "graph", "quantization", "speculative", "mtp", "triton", "mfu"],
        "_locator_ops": top_compute_ops,
        "_locator_subsystem": "graph" if not top_compute_ops else "",
    }


def diagnose_and_prescribe(
    *,
    scorecard: dict[str, Any] | None = None,
    profile: dict[str, Any] | None = None,
    wiki_dir: str | Path | None = None,
    source_roots: Iterable[str | Path] = (),
    die_kv_gib: float = DEFAULT_DIE_KV_GIB,
    top_k_hotspots: int = 5,
    top_k_wiki: int = 5,
) -> dict[str, Any]:
    """Run joint Scorecard x Profile x Wiki x Source diagnosis and return P0/P1/P2 prescriptions."""
    if not scorecard and not profile:
        raise ValueError("At least one of `scorecard` or `profile` must be provided")

    sc = scorecard or {}
    subs = _extract_subsets(sc) if sc else []
    prof = _unwrap_profile(profile) if profile else {}

    raw_items: list[dict[str, Any]] = []
    mm_item = _detect_multimodal(sc, subs) if sc else None
    if mm_item:
        raw_items.append(mm_item)
    aicpu_item = _detect_aicpu_or_host_sync(prof) if prof else None
    if aicpu_item:
        raw_items.append(aicpu_item)
    queue_item = _detect_queueing_or_proxy_ceiling(sc, subs, die_kv_gib) if sc else None
    if queue_item:
        raw_items.append(queue_item)
    comp_item = _detect_compute_bound(sc, subs, prof, other_count=len(raw_items))
    if comp_item:
        raw_items.append(comp_item)

    raw_items.sort(key=lambda x: (_PRIORITY_RANK.get(x["priority"], 9), -int(x.get("severity", 0)), x["regime"]))

    roots = [str(Path(r)) for r in source_roots if str(r).strip()]
    prescriptions: list[dict[str, Any]] = []
    all_wiki_kws: list[str] = []
    for item in raw_items:
        loc_ops = list(item.pop("_locator_ops", []))
        loc_sub = str(item.pop("_locator_subsystem", ""))
        item.pop("severity", None)
        all_wiki_kws.extend(item.get("wiki_keywords", []))

        if wiki_dir:
            item["wiki_recommendations"] = search_wiki_entries(
                wiki_dir, item.get("wiki_keywords", []), top_k=top_k_wiki
            )
        if roots and (loc_ops or loc_sub):
            loc = locate_hotspots(roots, ops=loc_ops, subsystem=loc_sub, top_k=top_k_hotspots)
            item["source_hotspots"] = [
                {
                    "location": h["location"],
                    "symbol": h["symbol"],
                    "kind": h["kind"],
                    "matched_op": h["matched_op"],
                    "env_switches": h["env_switches"],
                }
                for h in loc["hotspots"]
            ]
        prescriptions.append(item)

    top_wiki = search_wiki_entries(wiki_dir, all_wiki_kws, top_k=top_k_wiki) if (wiki_dir and all_wiki_kws) else []
    dominant = prescriptions[0]["regime"] if prescriptions else "NO_CRITICAL_BOTTLENECK_DETECTED"
    return {
        "ok": True,
        "inputs": {
            "has_scorecard": bool(scorecard),
            "has_profile": bool(profile),
            "wiki_dir": str(wiki_dir) if wiki_dir else None,
            "source_roots": roots,
            "die_kv_gib": round(float(die_kv_gib), 2),
        },
        "dominant_regime": dominant,
        "prescription_count": len(prescriptions),
        "prescriptions": prescriptions,
        "wiki_recommendations": top_wiki,
    }


def format_human_summary(report: dict[str, Any]) -> str:
    """Format a concise human-readable diagnostic summary."""
    lines = [
        f"[RSI_DIAGNOSE] dominant={report['dominant_regime']} prescriptions={report['prescription_count']} "
        f"die_kv_gib={report['inputs']['die_kv_gib']}",
    ]
    if not report["prescriptions"]:
        lines.append("  No bottleneck thresholds exceeded; consider profiling under higher concurrency.")
        return "\n".join(lines)
    for idx, rx in enumerate(report["prescriptions"], start=1):
        lines.append(f"  {idx}. [{rx['priority']}] {rx['regime']}")
        for ev in rx.get("evidence", []):
            lines.append(f"     evidence: {ev}")
        lines.append(f"     hypothesis: {rx['root_cause_hypothesis']}")
        for cmd in rx.get("recommended_commands", []):
            lines.append(f"     cmd: {cmd}")
        lines.append(f"     wiki_keywords: {', '.join(rx.get('wiki_keywords', []))}")
        if rx.get("source_hotspots"):
            locs = ", ".join(f"{h['location']}({h['symbol']})" for h in rx["source_hotspots"][:3])
            lines.append(f"     source_hotspots: {locs}")
        if rx.get("wiki_recommendations"):
            wrefs = ", ".join(w["path"] for w in rx["wiki_recommendations"][:3])
            lines.append(f"     wiki_hits: {wrefs}")
    return "\n".join(lines)


def _main_impl(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="Joint Scorecard x Profile x Wiki x Source diagnoser and P0/P1/P2 action prescriber."
    )
    ap.add_argument("--scorecard", default="", help="Path to cc_stage_score JSON file")
    ap.add_argument("--profile", default="", help="Path to online_npu_profile_diagnose JSON file")
    ap.add_argument("--wiki-dir", default="", help="Optional directory of generic wiki entries to search by keywords")
    ap.add_argument("--source-root", action="append", default=[], help="Optional source root(s) for AST hotspot linkage")
    ap.add_argument("--die-kv-gib", type=float, default=DEFAULT_DIE_KV_GIB, help="Single-die KV capacity in GiB (default 29.84)")
    ap.add_argument("--out", default="", help="Optional path to write full JSON diagnosis report")
    ap.add_argument("--json", action="store_true", dest="as_json", help="Print JSON output instead of human summary")
    args = ap.parse_args(argv)

    if not args.scorecard and not args.profile:
        ap.error("Specify at least one of --scorecard or --profile")

    scorecard = json.loads(Path(args.scorecard).read_text(encoding="utf-8")) if args.scorecard else None
    profile = json.loads(Path(args.profile).read_text(encoding="utf-8")) if args.profile else None

    roots: list[str] = []
    for item in args.source_root:
        for part in item.split(","):
            if part.strip():
                roots.append(part.strip())

    report = diagnose_and_prescribe(
        scorecard=scorecard,
        profile=profile,
        wiki_dir=args.wiki_dir or None,
        source_roots=roots,
        die_kv_gib=args.die_kv_gib,
    )
    if args.out:
        out_p = Path(args.out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    if args.as_json:
        print(json.dumps(report, ensure_ascii=False, indent=2))
    else:
        print(format_human_summary(report))
    return 0


def main(argv: list[str] | None = None) -> int:
    if os.environ.get("INFER_RSI_PROFILE_LOG", "").strip().lower() not in {"0", "off", "false", "none"}:
        try:
            from infer_rsi.ops.tool_kb_profiler import profile_cli_main
            return profile_cli_main("rsi_diagnose_and_prescribe", _main_impl, argv)
        except ImportError:
            pass
    return _main_impl(argv)


if __name__ == "__main__":
    raise SystemExit(main())
