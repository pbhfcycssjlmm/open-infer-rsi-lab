#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Official Registered Runner (`trace_replay`): replay a real public production trace.

Closes the credibility gap in CC-Bench: instead of synthetic filler text, this replays a
publicly published production trace (Mooncake FAST'25 `toolagent_trace.jsonl` /
`conversation_trace.jsonl`, Apache-2.0) so throughput and latency are measured on
authentic request lengths, output lengths, and prefix-reuse structure.

Prior-art attribution: the trace format and the block-hash prefix model come from
`kvcache-ai/Mooncake` (FAST'25, Apache-2.0); this runner only replays them.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import subprocess
import threading
import time
from pathlib import Path
from typing import Any

from infer_rsi.bench.mooncake_trace_adapter import (
    analyze_agent_trace,
    load_mooncake_trace_jsonl,
    synthesize_replay_prompts,
)
from infer_rsi.bench._common import percentile_or_zero
from infer_rsi.bench.http_client import stream_openai_chat
from infer_rsi.bench.power_telemetry import DevicePowerSampler
from infer_rsi.bench.proofs import audit_output_quality


def _send(url: str, model: str, prompt: str, max_tokens: int, timeout_s: float) -> dict[str, Any]:
    res = stream_openai_chat(
        url,
        model,
        prompt=prompt,
        max_tokens=max_tokens,
        temperature=0.0,
        enable_thinking=False,
        timeout_s=timeout_s,
    )
    return {
        "ok": bool(res["ok"]),
        "ttft_ms": float(res["ttft_ms"]),
        "tpot_ms": float(res["tpot_ms"]),
        "itl_ms": list(res.get("itl_ms") or ()),
        "itl_p99_ms": float(res.get("itl_p99_ms") or 0.0),
        "out_tokens": int(res["output_tokens"]),
        "expected_output_tokens": int(max_tokens),
        "finish_reason": str(res.get("finish_reason") or ""),
        "error": str(res["error"]),
        "text": str(res["text"]),
    }


_pctl = percentile_or_zero  # canonical nearest-rank (floor) rule, shared across benches


def run_replay(
    url: str,
    model: str,
    prompts: list[dict[str, Any]],
    *,
    concurrency: int,
    ttft_sla_ms: float,
    tpot_sla_ms: float,
    timeout_s: float = 180.0,
) -> dict[str, Any]:
    """Closed-loop replay of a real trace; reports SLA-passing goodput on authentic shapes."""
    import concurrent.futures

    sem = threading.Semaphore(max(1, concurrency))

    def one(p: dict[str, Any]) -> dict[str, Any]:
        with sem:
            r = _send(url, model, p["prompt"], p["max_tokens"], timeout_s)
            r["target_input_tokens"] = p["target_input_tokens"]
            r.setdefault("expected_output_tokens", p["max_tokens"])
            return r

    t0 = time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, concurrency)) as pool:
        rows = list(pool.map(one, prompts))
    wall = time.perf_counter() - t0

    ok = [r for r in rows if r["ok"]]
    passed = [
        r for r in ok
        if r["ttft_ms"] <= ttft_sla_ms
        and (
            (r["out_tokens"] >= 2 and r["tpot_ms"] <= tpot_sla_ms)
            or (r["out_tokens"] == 1 and r.get("finish_reason") == "stop")
        )
    ]
    out_tokens = sum(r["out_tokens"] for r in ok)
    all_itls = [float(x) for r in ok for x in (r.get("itl_ms") or ())]
    quality = audit_output_quality([r.get("text", "") for r in ok])
    # `text` is optional for custom harnesses; absent text means quality is not
    # measured, never a silent 100. Real _send supplies it on successful streams.
    quality_measured = all("text" in r for r in ok) if ok else False
    truncated = sum(
        1 for r in ok
        if r.get("finish_reason") == "length"
        or (r["out_tokens"] >= r.get("expected_output_tokens", 0) > 0 and r.get("finish_reason") != "stop")
    )
    return {
        "total_requests": len(rows),
        "errors": len(rows) - len(ok),
        "degenerate_ratio": quality["degenerate_ratio"] if quality_measured else None,
        "truncated_ratio": round(truncated / max(len(ok), 1), 4) if quality_measured else None,
        "quality_measured": quality_measured,
        "lost_packets": len(rows) - len(ok),
        "duration_s": round(wall, 3),
        "offered_qps": round(len(rows) / max(wall, 1e-6), 3),
        "effective_goodput_qps": round(len(passed) / max(wall, 1e-6), 3),
        "sla_pass_rate": round(len(passed) / max(len(rows), 1), 4),
        "out_tok_s": round(out_tokens / max(wall, 1e-6), 2),
        "ttft_p95_ms": _pctl([r["ttft_ms"] for r in ok], 0.95),
        "tpot_p95_ms": _pctl([r["tpot_ms"] for r in ok if r["out_tokens"] > 1], 0.95),
        "itl_p50_ms": _pctl(all_itls, 0.50),
        "itl_p95_ms": _pctl(all_itls, 0.95),
        "itl_p99_ms": _pctl(all_itls, 0.99),
        "avg_target_input_tokens": round(
            sum(r["target_input_tokens"] for r in rows) / max(len(rows), 1), 1
        ),
        "sla": {"ttft_ms_max": ttft_sla_ms, "tpot_ms_max": tpot_sla_ms},
    }


def _main_impl(argv: "list[str] | None" = None) -> int:
    ap = argparse.ArgumentParser(description="Replay a real public production trace with Run-Manifest archiving")
    ap.add_argument("--url", required=True)
    ap.add_argument("--model", default="qwen4-35b-a3b")
    ap.add_argument("--trace", required=True, help="Mooncake FAST'25 JSONL trace path")
    ap.add_argument("--limit", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=20261224)
    ap.add_argument("--sweeps", default="32:200,64:200", help="concurrency:requests pairs")
    ap.add_argument("--ttft-sla-ms", type=float, default=3000.0)
    ap.add_argument("--tpot-sla-ms", type=float, default=50.0)
    ap.add_argument("--power-source", choices=("auto", "npu", "gpu", "none"), default="none")
    ap.add_argument("--chip-tag", default="Ascend950DT")
    ap.add_argument("--npu-ids", default="")
    ap.add_argument("--gpu-indices", default="")
    ap.add_argument("--warmup-reqs", type=int, default=8)
    ap.add_argument("--out", required=True)
    ap.add_argument("--archive-dir", default="")
    ap.add_argument("--run-id", default="")
    ap.add_argument("--git-sha", default="unknown")
    ap.add_argument("--hw-profile", default="")
    ap.add_argument("--image-tag", default="")
    ap.add_argument("--topology", default="")
    args = ap.parse_args(argv)

    records = load_mooncake_trace_jsonl(args.trace, limit=args.limit)
    if not records:
        raise SystemExit(f"no records parsed from {args.trace}")
    analysis = analyze_agent_trace(records)
    prompts = synthesize_replay_prompts(records)
    rng = random.Random(args.seed)
    rng.shuffle(prompts)

    npu_set = {int(x) for x in args.npu_ids.split(",") if x.strip()} if args.npu_ids else None
    gpu_set = {int(x) for x in args.gpu_indices.split(",") if x.strip()} if args.gpu_indices else None

    out: dict[str, Any] = {
        "dataset_id": "mooncake_fast25_trace_replay",
        "trace_path": Path(args.trace).name,
        "trace_records": len(records),
        "trace_analysis": analysis,
        "seed": args.seed,
        "model_id": args.model,
        "sweeps": [],
    }

    for item in args.sweeps.split(","):
        if not item.strip():
            continue
        conc, nreq = (int(x) for x in item.split(":"))
        batch = prompts[:nreq]
        # Warm-up requests must not enter the measured set: replaying the same
        # prefix twice would turn the first N requests into warm-cache samples.
        warmup_n = min(args.warmup_reqs, len(batch))
        for w in batch[:warmup_n]:
            _send(args.url, args.model, w["prompt"], min(w["max_tokens"], 16), 120.0)
        measured = batch[warmup_n:]
        if not measured:
            raise SystemExit(
                f"sweep {item!r} has {len(batch)} requests but warmup_reqs={args.warmup_reqs}; "
                "increase the sweep request count or lower --warmup-reqs"
            )

        dev_ids = gpu_set if args.power_source == "gpu" else npu_set
        sampler = DevicePowerSampler(args.power_source, chip_tag=args.chip_tag, dev_ids=dev_ids)
        sampler.start()

        res = run_replay(
            args.url, args.model, measured,
            concurrency=conc, ttft_sla_ms=args.ttft_sla_ms, tpot_sla_ms=args.tpot_sla_ms,
        )
        res["warmup_reqs_excluded"] = warmup_n

        scope = sampler.stop_summary()
        res["avg_power_w"] = scope.get("avg_w", 0.0)
        res["power_backend"] = scope.get("backend", "none")
        if res.get("avg_power_w"):
            res["tok_per_mw"] = round(res["out_tok_s"] / (res["avg_power_w"] / 1e6), 1)
        res["power_scope"] = scope
        res["concurrency"] = conc
        out["sweeps"].append(res)
        print(
            f"[trace_replay] c={conc:3d} n={len(measured)}: offered={res['offered_qps']:.2f} "
            f"goodput={res['effective_goodput_qps']:.2f} sla={res['sla_pass_rate']*100:.1f}% "
            f"err={res['errors']} ttft95={res['ttft_p95_ms']:.0f}ms tpot95={res['tpot_p95_ms']:.1f}ms",
            flush=True,
        )

    Path(args.out).write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[SAVED] {args.out}", flush=True)

    if args.archive_dir and args.run_id:
        from infer_rsi.ops.run_archive import archive_run_manifest

        archive_run_manifest(
            run_id=args.run_id,
            script_id="trace_replay",
            code_provenance={"repo": "vllm-ascend", "git_sha": args.git_sha},
            hardware_fingerprint={
                "hardware_profile": args.hw_profile,
                "image_tag": args.image_tag,
                "model_id": args.model,
                "chip_tag": args.chip_tag if args.power_source == "npu" else "",
                "power_sampled_die_ids": sorted(npu_set) if npu_set else "ALL_VISIBLE_DIES",
            },
            params_snapshot={
                "topology": args.topology,
                "trace_path": Path(args.trace).name,
                "trace_records": len(records),
                "limit": args.limit,
                "seed": args.seed,
                "sweeps": args.sweeps,
                "ttft_sla_ms": args.ttft_sla_ms,
                "tpot_sla_ms": args.tpot_sla_ms,
                "power_source": args.power_source,
                "warmup_reqs": args.warmup_reqs,
                "dataset_provenance": "kvcache-ai/Mooncake FAST'25 public trace (Apache-2.0)",
            },
            result_summary=out,
            archive_dir=args.archive_dir,
        )
        print(f"[ARCHIVE_OK] {args.run_id}", flush=True)
    return 0


def main(argv: "list[str] | None" = None) -> int:
    if os.environ.get("INFER_RSI_PROFILE_LOG", "").strip().lower() not in {"0", "off", "false", "none"}:
        try:
            from infer_rsi.ops.tool_kb_profiler import profile_cli_main
            return profile_cli_main("trace_replay", _main_impl, argv)
        except ImportError:
            pass
    return _main_impl(argv)


if __name__ == "__main__":
    raise SystemExit(main())
