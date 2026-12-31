#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Official Registered Bench Tool (`confidence_precheck`): spread-variance diagnoser & Re-Profile trigger.

Solves two expensive optimization failure modes:
  1. Blind re-running when `confidence != high` (`spread_pct > 15%`):
     Attributes the exact offending subset(s) and round(s) to concrete root causes
     (Round-1 cold start, Zipf prefix-affinity loss, cross-round APC cache growth,
     tidal/mixed queue jitter) with targeted fixes.
  2. Premature local-optima convergence:
     Monitors score trajectory + remaining time budget and emits `REPROFILE_REQUIRED`
     when a big initial jump plateaus with `> 25 min` remaining.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import statistics
from typing import Any

DEFAULT_SPREAD_THRESHOLD_PCT = 15.0
DEFAULT_MIN_BUDGET_MIN = 25.0

_PREFIX_SENSITIVE_SUBSETS = frozenset({
    "adv_code_agent",
    "high_hotspot_skew",
    "adv_longctx_rag",
})
_QUEUE_SENSITIVE_SUBSETS = frozenset({
    "high_tidal_phase_shift",
    "high_mixed_interference",
})


def _attribute_subset_symptom(
    sub_id: str,
    spread_pct: float,
    round_qps: list[float] | None,
    metadata: dict[str, Any],
) -> tuple[str, str, str]:
    """Return (symptom_code, explanation, prescription) for a high-spread subset."""
    if round_qps and len(round_qps) >= 2:
        r1 = float(round_qps[0])
        rest = [float(x) for x in round_qps[1:]]
        med_rest = statistics.median(rest)
        # 1. Sustained monotonic cross-round growth (every step >= +5%) -> APC cache leaking across rounds
        if (
            len(round_qps) >= 3
            and round_qps[1] >= 1.05 * max(1e-6, round_qps[0])
            and round_qps[2] >= 1.05 * max(1e-6, round_qps[1])
            and (round_qps[-1] / max(1e-6, r1) >= 1.12)
        ):
            return (
                "CROSS_ROUND_CACHE_GROWTH",
                f"QPS climbs steadily across every round ({[round(x, 2) for x in round_qps]}), indicating APC state leaked across rounds.",
                "Verify `VLLM_SERVER_DEV_MODE=1`, ensure `--reset-url` returns HTTP 200 (check `apc_reset_failures == 0`), and keep per-round prefix salting enabled.",
            )
        # 2. Cold-start Round-1 dip -> insufficient warmup before Round 1
        if med_rest > 0 and r1 < 0.85 * med_rest:
            return (
                "COLD_START_ROUND1_DIP",
                f"Round 1 QPS ({r1:.2f}) lags subsequent rounds median ({med_rest:.2f}) by >15%.",
                "Increase `--warmup` and `--mm-warmup-per-prefill` (e.g. >= 2) so ACLGraph/ViT/KV channels are hot before Round 1.",
            )

    if int(metadata.get("apc_reset_failures", 0)) > 0:
        return (
            "CROSS_ROUND_CACHE_GROWTH",
            f"Metadata records apc_reset_failures={metadata.get('apc_reset_failures')}, causing non-isolated round variance.",
            "Fix `/reset_prefix_cache` endpoint (`VLLM_SERVER_DEV_MODE=1` + proxy JSON `{}` fanout) before re-scoring.",
        )

    if sub_id in _PREFIX_SENSITIVE_SUBSETS:
        return (
            "ZIPF_PREFIX_AFFINITY_MISSING",
            f"Prefix-heavy subset `{sub_id}` shows {spread_pct:.1f}% spread across rounds.",
            "Enable prefix-aware / consistent-hash routing instead of blind Round-Robin so hot Zipf prefixes hit warm APC blocks deterministically.",
        )

    if sub_id in _QUEUE_SENSITIVE_SUBSETS:
        return (
            "TIDAL_OR_MIXED_QUEUE_JITTER",
            f"Interference/tidal subset `{sub_id}` shows {spread_pct:.1f}% spread across rounds.",
            "Verify proxy `request_queue_size >= 1024`, non-blocking SSE `read1`, `--max-num-batched-tokens < 32768`, and chunked-prefill / SJF priority.",
        )

    return (
        "GENERAL_VARIANCE_OR_THERMAL",
        f"Subset `{sub_id}` exceeded spread threshold ({spread_pct:.1f}% > 15%).",
        "Check NPU power/thermal throttling, isolate worker `cpuset`, and verify zero background neighbor traffic.",
    )


def diagnose_confidence_spread(
    scorecard: dict[str, Any],
    *,
    per_subset_round_qps: dict[str, list[float]] | None = None,
    spread_threshold_pct: float = DEFAULT_SPREAD_THRESHOLD_PCT,
) -> dict[str, Any]:
    """Audit a `cc_stage_score` JSON and attribute every subset causing confidence != high."""
    raw_subs = (
        scorecard.get("subdatasets")
        or scorecard.get("sub_datasets")
        or scorecard.get("subsets")
        or scorecard.get("measurements")
        or []
    )
    if isinstance(raw_subs, dict):
        subs = [
            {"sub_id": k, **(v if isinstance(v, dict) else {})}
            for k, v in raw_subs.items()
        ]
    else:
        subs = list(raw_subs)
    metadata = scorecard.get("metadata") or {}
    round_map = per_subset_round_qps or {}

    offenders: list[dict[str, Any]] = []
    max_spread = 0.0
    for item in subs:
        sub_id = str(item.get("sub_id", "unknown"))
        spread = float(item.get("spread_pct", 0.0))
        rounds = int(item.get("rounds", 1))
        max_spread = max(max_spread, spread)
        if spread > spread_threshold_pct or rounds < 3:
            rqps = round_map.get(sub_id)
            if spread > spread_threshold_pct:
                symptom, explanation, prescription = _attribute_subset_symptom(sub_id, spread, rqps, metadata)
            else:
                symptom = "INSUFFICIENT_ROUNDS"
                explanation = f"Only {rounds} round(s) executed (high confidence requires >= 3 rounds)."
                prescription = "Run with `--rounds 3` after confirming single-round stability."
            offenders.append({
                "sub_id": sub_id,
                "spread_pct": round(spread, 2),
                "rounds": rounds,
                "round_qps": rqps or [],
                "symptom": symptom,
                "explanation": explanation,
                "prescription": prescription,
            })

    offenders.sort(key=lambda x: x["spread_pct"], reverse=True)
    conf = str(scorecard.get("confidence", "low"))
    gate_pass = (len(offenders) == 0) and (conf == "high")
    return {
        "ok": gate_pass,
        "verdict": "CONFIDENCE_HIGH_READY" if gate_pass else "CONFIDENCE_PRECHECK_ACTION_REQUIRED",
        "confidence": conf,
        "max_spread_pct": round(max_spread, 2),
        "spread_threshold_pct": float(spread_threshold_pct),
        "offender_count": len(offenders),
        "offenders": offenders,
    }


def check_reprofile_trigger(
    score_history: list[float],
    remaining_budget_min: float,
    *,
    min_budget_min: float = DEFAULT_MIN_BUDGET_MIN,
    jump_threshold_pct: float = 5.0,
    plateau_threshold_pct: float = 1.0,
) -> dict[str, Any]:
    """Detect post-breakthrough plateau with remaining time budget and trigger secondary Re-Profile."""
    scores = [float(x) for x in score_history]
    rem = float(remaining_budget_min)
    if len(scores) < 3:
        return {
            "trigger": False,
            "verdict": "INSUFFICIENT_HISTORY",
            "remaining_budget_min": rem,
            "reason": "Need at least 3 recorded iterations to detect breakthrough-then-plateau.",
        }

    deltas_pct = [
        ((scores[i] - scores[i - 1]) / max(1e-6, abs(scores[i - 1]))) * 100.0
        for i in range(1, len(scores))
    ]
    had_big_jump = any(d >= jump_threshold_pct for d in deltas_pct[:-1])
    last_delta = deltas_pct[-1]
    is_plateau = last_delta < plateau_threshold_pct

    if rem <= min_budget_min:
        return {
            "trigger": False,
            "verdict": "FINALIZE_AND_SUBMIT",
            "remaining_budget_min": rem,
            "last_delta_pct": round(last_delta, 2),
            "reason": f"Remaining budget ({rem:.1f} min <= {min_budget_min:.1f} min); lock champion and run final verification.",
        }

    if had_big_jump and is_plateau:
        return {
            "trigger": True,
            "verdict": "REPROFILE_REQUIRED",
            "remaining_budget_min": rem,
            "max_prior_jump_pct": round(max(deltas_pct[:-1]), 2),
            "last_delta_pct": round(last_delta, 2),
            "reason": (
                f"Detected major prior jump (+{max(deltas_pct[:-1]):.1f}%) followed by plateau "
                f"({last_delta:+.2f}% < {plateau_threshold_pct:.1f}%) with {rem:.1f} min left (> {min_budget_min:.1f} min)."
            ),
            "next_action": "Run `python3 -m infer_rsi.ops.online_npu_profile_diagnose` on the current champion to uncover the NEW bottleneck after earlier wins.",
        }

    return {
        "trigger": False,
        "verdict": "CONTINUE_CURRENT_TRACK",
        "remaining_budget_min": rem,
        "last_delta_pct": round(last_delta, 2),
        "reason": "Trajectory still improving or no breakthrough plateau detected yet.",
    }


def _main_impl(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="CC-Bench confidence spread prechecker and anti-plateau Re-Profile trigger.")
    ap.add_argument("--scorecard", default="", help="Path to cc_stage_score JSON output")
    ap.add_argument("--round-archive-dir", default="", help="Optional archive dir containing per-round *_r*.json files")
    ap.add_argument("--spread-threshold", type=float, default=DEFAULT_SPREAD_THRESHOLD_PCT)
    ap.add_argument("--score-history", default="", help="Comma-separated score trajectory (e.g. 62.0,78.5,79.0)")
    ap.add_argument("--remaining-min", type=float, default=0.0, help="Remaining optimization time budget in minutes")
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args(argv)

    report: dict[str, Any] = {}
    if args.scorecard:
        sc = json.loads(Path(args.scorecard).read_text(encoding="utf-8"))
        round_map: dict[str, list[float]] = {}
        if args.round_archive_dir:
            stage_id = str(sc.get("stage_id", ""))
            for rp in sorted(Path(args.round_archive_dir).glob(f"{stage_id}_*_r*.json")):
                try:
                    raw = json.loads(rp.read_text(encoding="utf-8"))
                    sid = str(raw.get("sub_id", ""))
                    if sid:
                        round_map.setdefault(sid, []).append(float(raw.get("effective_goodput_qps", 0.0)))
                except Exception:
                    continue
        report["confidence_precheck"] = diagnose_confidence_spread(
            sc, per_subset_round_qps=round_map, spread_threshold_pct=args.spread_threshold
        )
    if args.score_history:
        hist = [float(x.strip()) for x in args.score_history.split(",") if x.strip()]
        report["reprofile_trigger"] = check_reprofile_trigger(hist, args.remaining_min)

    if not report:
        ap.error("Specify --scorecard and/or --score-history")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    ok_conf = report.get("confidence_precheck", {}).get("ok", True)
    return 0 if ok_conf else 2


def main(argv: list[str] | None = None) -> int:
    if os.environ.get("INFER_RSI_PROFILE_LOG", "").strip().lower() not in {"0", "off", "false", "none"}:
        try:
            from infer_rsi.ops.tool_kb_profiler import profile_cli_main
            return profile_cli_main("confidence_precheck", _main_impl, argv)
        except ImportError:
            pass
    return _main_impl(argv)


if __name__ == "__main__":
    raise SystemExit(main())
