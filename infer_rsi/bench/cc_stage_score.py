#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Official Registered Runner (`cc_stage_score`): measured per-stage CC-Bench v2 runner.

Design principles:
  * Per-subset APC prefix cache reset + strictly disjoint warmup before measured traffic,
    followed by post-subset APC reset (zero cross-subset cache contamination).
  * Captures real streamed completion text (`content` + `reasoning_content`) and audits
    output health: HTTP errors, dropped packets, and empty/degenerate outputs fail SLA.
  * Supports real data sources (16-domain diverse QA, Mooncake FAST'25 JSONL traces,
    deterministic real PNG multimodal frames) and dual NPU (`npu-smi`) + GPU (`nvidia-smi`)
    1s physical power sampling.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import random
import re
import subprocess
import threading
import time
import urllib.request
from pathlib import Path
from typing import Any

from infer_rsi.bench import commercial_composite as cc
from infer_rsi.bench._common import percentile_or_zero, sample_npu_power
from infer_rsi.bench.cc_scorecard import (
    COMPOSITE_LADDER,
    Anchor,
    SubDataset,
    SubMeasurement,
    build_scorecard,
    build_stacked_bar,
    compute_mfu_mbu,
)
from infer_rsi.bench.mooncake_trace_adapter import load_mooncake_trace_jsonl
from infer_rsi.bench.proofs import audit_output_quality, is_degenerate_output

_DIVERSE_TOPICS: tuple[str, ...] = (
    "distributed consensus Raft leader election",
    "Linux epoll edge-triggered socket scheduling",
    "transformer KV cache paged memory management",
    "HTTP/2 flow control and head-of-line blocking",
    "PostgreSQL MVCC vacuum and snapshot isolation",
    "ARM64 SIMD vectorization and cache-line alignment",
    "PCIe Gen5 DMA ring buffer descriptor batching",
    "Kubernetes pod eviction and QoS burstable classes",
    "MoE all-to-all dispatch load balancing",
    "B+ tree write-ahead logging and crash recovery",
    "RDMA RoCEv2 PFC pause frame congestion control",
    "Python asyncio event loop selector fairness",
    "Rust borrow checker lifetimes in async streams",
    "FP8 microscaling block exponent quantization",
    "autonomous driving sensor fusion latency budgets",
    "time-series anomaly detection with EWMA thresholds",
)


def sample_gpu_power(
    stop: threading.Event,
    samples: list[float],
    gpu_indices: "set[int] | None" = None,
) -> None:
    """1s `nvidia-smi` aggregate power sampler across selected GPU indices."""
    while not stop.is_set():
        try:
            out = subprocess.check_output(
                ["nvidia-smi", "--query-gpu=index,power.draw", "--format=csv,noheader,nounits"],
                text=True,
                timeout=4,
            )
            tot = 0.0
            for line in out.splitlines():
                parts = [p.strip() for p in line.split(",")]
                if len(parts) < 2:
                    continue
                idx = int(parts[0])
                if gpu_indices is not None and idx not in gpu_indices:
                    continue
                if parts[1] not in ("", "N/A", "[N/A]"):
                    tot += float(parts[1])
            if tot > 0:
                samples.append(tot)
        except Exception:
            pass
        stop.wait(1.0)


def stream_openai_chat(
    base_url: str,
    model: str,
    req: cc.CompositeRequest,
    *,
    timeout_s: float = 180.0,
) -> dict[str, Any]:
    """Stream one OpenAI chat request, capturing exact TTFT, TPOT, usage, and text."""
    content: Any = req.prompt
    if req.has_vision_frame:
        uri = cc.make_deterministic_png_data_uri(frame_idx=req.vision_frame_idx)
        # Prefix hygiene: shared system text precedes dynamic vision frame so APC reuses text blocks.
        content = [
            {"type": "text", "text": req.prompt},
            {"type": "image_url", "image_url": {"url": uri}},
        ]
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": content}],
        "max_tokens": req.max_tokens,
        "temperature": 0.0,
        "stream": True,
        "stream_options": {"include_usage": True},
        "chat_template_kwargs": {"enable_thinking": False},
    }
    url = base_url.rstrip("/") + "/v1/chat/completions"
    http_req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.perf_counter()
    first_tok_t: float | None = None
    chunks = 0
    usage_out: int | None = None
    usage_prompt: int | None = None
    usage_cached: int | None = None
    text_parts: list[str] = []
    try:
        with urllib.request.urlopen(http_req, timeout=timeout_s) as resp:
            for raw in resp:
                line = raw.decode("utf-8", errors="ignore").strip()
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    break
                obj = json.loads(data)
                u = obj.get("usage")
                if isinstance(u, dict):
                    if u.get("completion_tokens") is not None:
                        usage_out = int(u["completion_tokens"])
                    if u.get("prompt_tokens") is not None:
                        usage_prompt = int(u["prompt_tokens"])
                    details = u.get("prompt_tokens_details")
                    if isinstance(details, dict) and details.get("cached_tokens") is not None:
                        usage_cached = int(details["cached_tokens"])
                choices = obj.get("choices") or []
                if choices:
                    delta = choices[0].get("delta") or {}
                    tok = delta.get("content") or delta.get("reasoning_content") or ""
                    if tok:
                        if first_tok_t is None:
                            first_tok_t = time.perf_counter()
                        chunks += 1
                        text_parts.append(str(tok))
        t1 = time.perf_counter()
        out_toks = usage_out if usage_out is not None else chunks
        est_prompt = max(1, len(req.prompt) // 4 + (1024 if req.has_vision_frame else 0))
        prompt_toks = usage_prompt if (usage_prompt is not None and usage_prompt > 0) else est_prompt
        cached_toks = max(0, min(prompt_toks, usage_cached)) if usage_cached is not None else 0
        ttft_ms = ((first_tok_t - t0) * 1000.0) if first_tok_t is not None else ((t1 - t0) * 1000.0)
        gen_ms = ((t1 - first_tok_t) * 1000.0) if first_tok_t is not None else 0.0
        tpot_ms = (gen_ms / max(out_toks - 1, 1)) if out_toks > 1 else 0.0
        return {
            "req_id": req.req_id,
            "ok": True,
            "error": "",
            "ttft_ms": round(ttft_ms, 2),
            "tpot_ms": round(tpot_ms, 2),
            "prompt_tokens": prompt_toks,
            "cached_prompt_tokens": cached_toks,
            "output_tokens": out_toks,
            "max_tokens": req.max_tokens,
            "text": "".join(text_parts),
        }
    except Exception as exc:
        return {
            "req_id": req.req_id,
            "ok": False,
            "error": str(exc)[:180],
            "ttft_ms": 0.0,
            "tpot_ms": 0.0,
            "prompt_tokens": 0,
            "cached_prompt_tokens": 0,
            "output_tokens": 0,
            "max_tokens": req.max_tokens,
            "text": "",
        }


def infer_num_dies(hw_profile: str, topology: str, explicit: int = 0) -> int:
    """Resolve total active P+D dies/GPUs for per-die normalization (fail-closed if unknown)."""
    if explicit > 0:
        return int(explicit)
    blob = f"{hw_profile} {topology}".lower()
    m = re.search(r"(\d+)\s*(?:die|gpu)", blob)
    if m:
        return int(m.group(1))
    m = re.search(r"(\d+)p\+?(\d+)d", blob)
    if m:
        return int(m.group(1)) + int(m.group(2))
    m = re.search(r"dp(\d+)", blob)
    if m:
        return int(m.group(1))
    raise ValueError(
        f"Cannot infer num_dies from hw_profile={hw_profile!r}, topology={topology!r}; pass --num-dies explicitly."
    )


_CALIBRATED_LINES: tuple[str, ...] = (
    "Distributed inference scheduling balances prefill latency and decode throughput across serving replicas.\n",
    "Prefix caching reuses shared system prompts to avoid redundant attention computation on long requests.\n",
    "Disaggregated prefill and decode pools decouple compute bursts from steady token generation streams.\n",
    "Adaptive batching limits tail latency while preserving high hardware utilization under heavy traffic.\n",
    "Memory bandwidth bounds autoregressive decoding when active batch sizes remain moderate across nodes.\n",
    "Consistent routing preserves locality for repeated multi-turn sessions without overloading single workers.\n",
    "Quantized matrix kernels accelerate linear projections while maintaining output quality across benchmarks.\n",
    "Energy efficiency improves when idle power overhead is amortized across compliant serving throughput.\n",
)


def _make_calibrated_block(tag: str, target_tokens: int) -> str:
    """Build a deterministic ~target_tokens prefix block calibrated for BPE tokenizers.

    Places `tag` once at the header and cycles 8 plain English sentences (~16 BPE tokens/line,
    no per-line digit counters that BPE splits into 4+ tokens) so 16K prompts stay accurately
    near ~16K actual tokens and never overflow 32K model context limits.
    """
    header = f"[PREFIX:{tag}]\n"
    reps = max(1, (int(target_tokens) - 16) // 16)
    n = len(_CALIBRATED_LINES)
    return header + "".join(_CALIBRATED_LINES[i % n] for i in range(reps))


def build_subdataset_requests(
    sub: SubDataset,
    count: int,
    *,
    seed: int,
    prefix_tag: str = "MEAS",
    mooncake_records: list[Any] | None = None,
    concurrency: int = 0,
    shuffle_seed: int | None = None,
) -> list[cc.CompositeRequest]:
    """Deterministically build commercial requests for one sub-dataset (CC-Bench v2.1).

    `prefix_tag` MUST differ between warmup ("WARMUP") and each measured round ("MEAS-R1",
    "MEAS-R2", ...) so neither warmup nor prior rounds leak APC caches into later rounds.
    Keeping `seed` constant across rounds while varying `prefix_tag` and `shuffle_seed`
    preserves an identical prompt-length & Zipf frequency multiset across rounds.
    """
    if count <= 0:
        raise ValueError("count must be positive")
    rng = random.Random(seed)
    lo_tok, hi_tok = sub.input_tokens
    reqs: list[cc.CompositeRequest] = []

    if sub.data_source_type == "tidal_phase_shift":
        # Pure black-box 3-phase workload: Prefill-dominant -> Decode-dominant -> Prefill-dominant.
        # Ordered strictly in time (never shuffled) with zero private control-plane hooks.
        # CC-Bench v2.1 guarantees each phase has at least `concurrency` requests so P and D
        # phases form distinct full-width waves instead of overlapping inside one batch.
        phase_len = max(1, count // 3, int(concurrency))
        total_tidal = phase_len * 3
        p1_end = phase_len
        p2_end = phase_len * 2
        for i in range(total_tidal):
            topic = _DIVERSE_TOPICS[(seed + i) % len(_DIVERSE_TOPICS)]
            if i < p1_end or i >= p2_end:
                # Prefill-dominant phase: 12K-16K cold input, 48-token short output
                in_len = rng.randint(max(12288, lo_tok), hi_tok)
                prompt = (
                    _make_calibrated_block(f"{prefix_tag}-TIDAL-P-{i}", in_len)
                    + f"\n[Tidal-P-{i}] Give a 2-sentence summary on {topic}."
                )
                out_tok = 48
                key = f"{prefix_tag}:tidal_p:{i}"
            else:
                # Decode-dominant phase: 128-256 short input, 512-token long output
                prompt = (
                    f"[{prefix_tag}-TIDAL-D-{i}] Write a thorough, multi-section engineering guide "
                    f"covering architecture, failure modes, and tuning for {topic}."
                )
                out_tok = sub.output_tokens
                key = f"{prefix_tag}:tidal_d:{i}"
            reqs.append(cc.CompositeRequest(
                req_id=i, slice_id=sub.sub_id, prompt=prompt, max_tokens=out_tok,
                shared_prefix_key=key, has_vision_frame=False, vision_frame_idx=i,
            ))
        return reqs

    if sub.data_source_type == "mooncake_trace" and mooncake_records:
        sample = [mooncake_records[(seed + i) % len(mooncake_records)] for i in range(count)]
        for i, rec in enumerate(sample):
            in_tok = max(lo_tok, min(hi_tok, int(getattr(rec, "input_length", hi_tok))))
            out_tok = max(32, min(sub.output_tokens, int(getattr(rec, "output_length", sub.output_tokens))))
            hashes = list(getattr(rec, "hash_ids", ()) or ())
            h_key = f"{prefix_tag}-MC-{hashes[0]}" if hashes else f"{prefix_tag}-MC-U-{i}"
            prefix = _make_calibrated_block(h_key, max(128, in_tok - 48))
            topic = _DIVERSE_TOPICS[(seed + i) % len(_DIVERSE_TOPICS)]
            prompt = f"{prefix}\n[AgentTurn-{i}] Summarize the action plan for {topic} in 3 bullet points."
            reqs.append(cc.CompositeRequest(
                req_id=i, slice_id=sub.sub_id, prompt=prompt, max_tokens=out_tok,
                shared_prefix_key=h_key, has_vision_frame=False, vision_frame_idx=i,
            ))
        return reqs

    tenant_prefixes = [
        _make_calibrated_block(f"{prefix_tag}-{sub.sub_id}-T{t}", rng.randint(lo_tok, hi_tok))
        for t in range(16)
    ]
    shared_prefix = _make_calibrated_block(f"{prefix_tag}-{sub.sub_id}-SHARED", hi_tok)

    for i in range(count):
        topic = _DIVERSE_TOPICS[(seed + i) % len(_DIVERSE_TOPICS)]
        if sub.data_source_type == "diverse_qa":
            target_in = rng.randint(lo_tok, hi_tok)
            body = _make_calibrated_block(f"{prefix_tag}-{sub.sub_id}-U{i}", target_in) if target_in >= 64 else ""
            prompt = (
                f"{body}[{prefix_tag}-{sub.sub_id}-{i}] Explain {topic} with concrete engineering "
                f"trade-offs, failure modes, and a short checklist."
            )
            key = f"{prefix_tag}:{sub.sub_id}:unique:{i}"
        elif sub.data_source_type == "mixed_hol":
            # 25% long RAG (12K across 4 distinct prefixes) mixed with 75% short interactive chat (512)
            if i % 4 == 0:
                slot = (i // 4) % 4
                prompt = (
                    _make_calibrated_block(f"{prefix_tag}-MIX-LONG-{slot}", hi_tok)
                    + f"\n[LongTask-{i}] Extract the key latency bottleneck regarding {topic}."
                )
                key = f"{prefix_tag}:mix_long:{slot}"
            else:
                prompt = f"[{prefix_tag}-MIX-SHORT-{i}] Give a concise answer on {topic}."
                key = f"{prefix_tag}:mix_short:{i}"
        elif sub.prefix_reuse > 0:
            if sub.sub_id in ("adv_code_agent", "high_hotspot_skew"):
                alpha = 1.30 if sub.sub_id == "high_hotspot_skew" else 1.07
                rank = cc._zipf_rank(rng, 16, alpha=alpha)
                prompt = tenant_prefixes[rank] + f"\n[Tenant-{rank}-Req-{i}] Analyze {topic} concisely."
                key = f"{prefix_tag}:{sub.sub_id}:tenant:{rank}"
            else:
                prompt = shared_prefix + f"\n[Req-{i}] Answer concisely about {topic}."
                key = f"{prefix_tag}:{sub.sub_id}:shared"
        else:
            prompt = (
                _make_calibrated_block(f"{prefix_tag}-{sub.sub_id}-U{i}", rng.randint(lo_tok, hi_tok))
                + f"\n[Req-{i}] Provide a structured technical explanation of {topic}."
            )
            key = f"{prefix_tag}:{sub.sub_id}:unique:{i}"
        reqs.append(cc.CompositeRequest(
            req_id=i,
            slice_id=sub.sub_id,
            prompt=prompt,
            max_tokens=sub.output_tokens,
            shared_prefix_key=key,
            has_vision_frame=sub.multimodal,
            vision_frame_idx=i,
        ))
    if sub.data_source_type != "mooncake_trace":
        shuf_rng = random.Random(seed if shuffle_seed is None else shuffle_seed)
        shuf_rng.shuffle(reqs)
    return reqs


def run_one_subdataset(
    base_url: str,
    model: str,
    sub: SubDataset,
    *,
    count: int,
    concurrency: int,
    seed: int,
    warmup: int,
    reset_urls: list[str] | None = None,
    mooncake_records: list[Any] | None = None,
    power_samples: list[float] | None = None,
    power_sampler: Any = None,
    fault_hook: Any = None,
    sender: Any = None,
    timeout_s: float = 180.0,
    prefix_tag: str = "MEAS",
    shuffle_seed: int | None = None,
) -> dict[str, Any]:
    """Run one isolated sub-dataset: reset APC -> disjoint warmup -> measure -> reset APC."""
    send_fn = sender or (lambda u, m, r: stream_openai_chat(u, m, r, timeout_s=timeout_s))
    samples = power_samples if power_samples is not None else []
    apc_reset_pre = False
    apc_reset_post = False
    if reset_urls:
        cc.reset_prefix_cache(reset_urls)
        apc_reset_pre = True

    if warmup > 0:
        warmup_reqs = build_subdataset_requests(
            sub, warmup, seed=seed + 101, prefix_tag="WARMUP", mooncake_records=mooncake_records
        )
        # Concurrent warmup primes all P->D URMA/NIXL channels and multi-batch graph shapes before Round 1.
        with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, concurrency)) as wpool:
            list(wpool.map(lambda r: send_fn(base_url, model, r), warmup_reqs))
    else:
        warmup_reqs = []

    reqs = build_subdataset_requests(
        sub,
        count,
        seed=seed,
        prefix_tag=prefix_tag,
        mooncake_records=mooncake_records,
        concurrency=concurrency,
        shuffle_seed=shuffle_seed,
    )
    sem = threading.Semaphore(max(1, concurrency))
    completed = 0
    lock = threading.Lock()
    fault_event: dict[str, Any] = {"triggered": False}

    def one(req: cc.CompositeRequest) -> dict[str, Any]:
        nonlocal completed
        with sem:
            obs = send_fn(base_url, model, req)
        with lock:
            completed += 1
            fire = (
                fault_hook is not None
                and not fault_event["triggered"]
                and completed >= max(1, len(reqs) // 2)
            )
            if fire:
                fault_event["triggered"] = True
        if fire and fault_hook is not None:
            t_f = time.perf_counter()
            try:
                res = fault_hook()
                fault_event.update(ok=True, elapsed_ms=round((time.perf_counter() - t_f) * 1000, 2), result=res)
            except Exception as exc:
                fault_event.update(ok=False, elapsed_ms=round((time.perf_counter() - t_f) * 1000, 2), error=str(exc)[:160])
        return obs

    t0 = time.perf_counter()
    if power_sampler is not None:
        power_sampler.start()
    stats_sampler = _RouterStatsSampler(base_url) if sender is None else None
    if stats_sampler is not None:
        stats_sampler.start()
    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, concurrency)) as pool:
        rows = list(pool.map(one, reqs))
    wall = max(time.perf_counter() - t0, 1e-6)
    if stats_sampler is not None:
        stats_sampler.stop()
    if power_sampler is not None:
        power_sampler.stop()
    if reset_urls:
        cc.reset_prefix_cache(reset_urls)
        apc_reset_post = True

    ok = [r for r in rows if r["ok"]]
    # SLA pass: succeeded + non-degenerate output + meets TTFT & TPOT budgets
    passed = [
        r for r in ok
        if not is_degenerate_output(r.get("text", ""))
        and r["ttft_ms"] <= sub.ttft_sla_ms
        and (r["tpot_ms"] <= sub.tpot_sla_ms or r["output_tokens"] <= 1)
    ]
    avg_power = sum(samples) / len(samples) if samples else 0.0
    out_tok_s = sum(r["output_tokens"] for r in ok) / wall
    pool_tel = stats_sampler.summary() if stats_sampler is not None else {}
    return {
        "sub_id": sub.sub_id,
        "total_requests": len(rows),
        "passed_requests": len(passed),
        "errors": len(rows) - len(ok),
        "offered_qps": round(len(rows) / wall, 4),
        "effective_goodput_qps": round(len(passed) / wall, 4),
        "sla_pass_rate": round(len(passed) / max(len(rows), 1), 4),
        "ttft_p95_ms": percentile_or_zero([r["ttft_ms"] for r in ok], 0.95),
        "tpot_p95_ms": percentile_or_zero([r["tpot_ms"] for r in ok if r["output_tokens"] > 1], 0.95),
        "avg_power_w": round(avg_power, 1),
        "tok_per_mw": round(out_tok_s / (avg_power / 1e6), 1) if avg_power > 0 else 0.0,
        "duration_s": round(wall, 3),
        "warmup_reqs_excluded": len(warmup_reqs),
        "apc_reset_pre": apc_reset_pre,
        "apc_reset_post": apc_reset_post,
        "fault_event": fault_event,
        "lost_packets": 0 if fault_event.get("ok", True) else len(rows) - len(ok),
        "router_pool_telemetry": pool_tel,
        "raw_observations": rows,
    }


def aggregate_rounds(
    rounds: list[dict[str, Any]],
    sub: SubDataset,
    hardware_profile: str,
    *,
    num_dies: int = 1,
    model_family: str = "",
) -> SubMeasurement:
    """Aggregate multi-round observations into one SubMeasurement (never average raw tails)."""
    if not rounds:
        raise ValueError(f"no measured rounds for {sub.sub_id}")
    obs = [o for r in rounds for o in r["raw_observations"]]
    ok = [o for o in obs if o["ok"]]
    duration = sum(r["duration_s"] for r in rounds)
    passed = sum(
        int(r["passed_requests"]) if "passed_requests" in r else round(r["sla_pass_rate"] * r["total_requests"])
        for r in rounds
    )
    qps_values = [r["effective_goodput_qps"] for r in rounds]
    mean_qps = sum(qps_values) / len(qps_values)
    spread = (max(qps_values) - min(qps_values)) / mean_qps * 100.0 if mean_qps > 0 else 0.0
    out_tok_s = sum(o["output_tokens"] for o in ok) / max(duration, 1e-6)
    prompt_tok_s = sum(o.get("prompt_tokens", 0) for o in ok) / max(duration, 1e-6)
    cached_obs_tok = sum(o.get("cached_prompt_tokens", 0) for o in ok)
    cached_router_tok = sum((r.get("router_pool_telemetry") or {}).get("delta_cached_tokens", 0) for r in rounds)
    cached_prompt_tok_s = max(cached_obs_tok, cached_router_tok) / max(duration, 1e-6)
    p_weighted = sum((r.get("router_pool_telemetry") or {}).get("avg_p_live", 0.0) * r["duration_s"] for r in rounds)
    d_weighted = sum((r.get("router_pool_telemetry") or {}).get("avg_d_live", 0.0) * r["duration_s"] for r in rounds)
    avg_p_dies = round(p_weighted / max(duration, 1e-6), 2) if p_weighted > 0 else 0.0
    avg_d_dies = round(d_weighted / max(duration, 1e-6), 2) if d_weighted > 0 else 0.0
    avg_power = sum(r["avg_power_w"] * r["duration_s"] for r in rounds) / max(duration, 1e-6)
    quality = audit_output_quality([o.get("text") or "" for o in ok])
    truncated = sum(1 for o in ok if o["output_tokens"] >= o["max_tokens"])
    faults = [r["fault_event"] for r in rounds if r["fault_event"].get("triggered")]
    tpot_p95 = percentile_or_zero([o["tpot_ms"] for o in ok if o["output_tokens"] > 1], 0.95)
    roof = compute_mfu_mbu(
        hardware_profile,
        num_dies=max(int(num_dies), 1),
        prompt_tok_s=prompt_tok_s,
        cached_prompt_tok_s=cached_prompt_tok_s,
        output_tok_s=out_tok_s,
        tpot_p95_ms=tpot_p95,
        avg_p_dies=avg_p_dies,
        avg_d_dies=avg_d_dies,
        model_family=model_family,
    )
    return SubMeasurement(
        sub_id=sub.sub_id,
        hardware_profile=hardware_profile,
        offered_qps=round(sum(r["offered_qps"] for r in rounds) / len(rounds), 4),
        effective_goodput_qps=round(passed / max(duration, 1e-6), 4),
        sla_pass_rate=round(passed / max(len(obs), 1), 4),
        ttft_p95_ms=percentile_or_zero([o["ttft_ms"] for o in ok], 0.95),
        tpot_p95_ms=tpot_p95,
        tok_per_mw=round(out_tok_s / (avg_power / 1e6), 1) if avg_power > 0 else 0.0,
        errors=len(obs) - len(ok),
        total_requests=len(obs),
        degenerate_ratio=quality["degenerate_ratio"],
        truncated_ratio=round(truncated / max(len(ok), 1), 4),
        rounds=len(rounds),
        spread_pct=round(spread, 2),
        fault_leave_ms=max((f.get("elapsed_ms", 0.0) for f in faults), default=0.0),
        lost_packets=sum(r["lost_packets"] for r in rounds),
        avg_power_w=round(avg_power, 1),
        num_dies=max(int(num_dies), 1),
        prompt_tok_s=round(prompt_tok_s, 2),
        cached_prompt_tok_s=round(cached_prompt_tok_s, 2),
        output_tok_s=round(out_tok_s, 2),
        avg_p_dies=avg_p_dies,
        avg_d_dies=avg_d_dies,
        prefill_mfu_pct=roof["prefill_mfu_pct"],
        physical_mfu_pct=roof["physical_mfu_pct"],
        pool_prefill_mfu_pct=roof["pool_prefill_mfu_pct"],
        decode_mbu_pct=roof["decode_mbu_pct"],
        mfu_headroom_pct=roof["mfu_headroom_pct"],
    )


class _RouterStatsSampler:
    """1s sampler of router `/stats` for tidal-accurate time-integrated N_P(t), N_D(t) and APC cache hits."""

    def __init__(self, base_url: str) -> None:
        self._url = base_url.rstrip("/") + "/stats"
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._p_samples: list[float] = []
        self._d_samples: list[float] = []
        self._cached_first: int | None = None
        self._cached_last: int = 0
        self._rebind_first: int | None = None
        self._rebind_last: int = 0

    def _poll_once(self) -> None:
        try:
            with urllib.request.urlopen(self._url, timeout=1.5) as resp:
                obj = json.loads(resp.read().decode("utf-8", errors="ignore"))
            el = obj.get("elastic_lifecycle") or {}
            p_live = float(el.get("active_p_live", 0))
            d_live = float(el.get("active_d_live", 0))
            if p_live > 0 or d_live > 0:
                self._p_samples.append(p_live)
                self._d_samples.append(d_live)
            dl = obj.get("p_dual_ledger") or {}
            ct = int(dl.get("engine_cached_tokens", 0) or 0)
            if self._cached_first is None:
                self._cached_first = ct
            self._cached_last = ct
            rb = int(el.get("rebind_ok", 0) or 0)
            if self._rebind_first is None:
                self._rebind_first = rb
            self._rebind_last = rb
        except Exception:
            pass

    def _loop(self) -> None:
        while not self._stop.is_set():
            self._poll_once()
            self._stop.wait(1.0)

    def start(self) -> None:
        self._poll_once()
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        self._thread.join(timeout=2)
        self._poll_once()

    def summary(self) -> dict[str, Any]:
        if not self._p_samples:
            return {}
        return {
            "samples": len(self._p_samples),
            "avg_p_live": round(sum(self._p_samples) / len(self._p_samples), 2),
            "avg_d_live": round(sum(self._d_samples) / len(self._d_samples), 2),
            "delta_cached_tokens": max(0, self._cached_last - (self._cached_first or 0)),
            "delta_rebinds": max(0, self._rebind_last - (self._rebind_first or 0)),
        }


class _DevicePowerSampler:
    """Thin start/stop wrapper around NPU (`npu-smi`) or GPU (`nvidia-smi`) 1s sampling."""

    def __init__(self, source: str, samples: list[float], chip_tag: str, dev_ids: "set[int] | None") -> None:
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        if source == "npu":
            self._thread = threading.Thread(
                target=sample_npu_power, args=(self._stop, samples, chip_tag, dev_ids), daemon=True
            )
        elif source == "gpu":
            self._thread = threading.Thread(
                target=sample_gpu_power, args=(self._stop, samples, dev_ids), daemon=True
            )

    def start(self) -> None:
        if self._thread is not None:
            self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=3)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Run CC-Bench v2 per-stage commercial composite scoring")
    ap.add_argument("--url", required=True)
    ap.add_argument("--router-stats-url", default="", help="Optional router /stats URL override (defaults to --url + /stats)")
    ap.add_argument("--model", default="qwen4-35b-a3b")
    ap.add_argument("--model-family", default="", help="Optional roofline model key (e.g. qwen4_35b_a3b, deepseek_v41_flash)")
    ap.add_argument("--stage-id", required=True)
    ap.add_argument("--stage-label", required=True)
    ap.add_argument("--hw-profile", required=True)
    ap.add_argument("--num-dies", type=int, default=0, help="Total P+D dies/GPUs for per-die normalization (0=auto)")
    ap.add_argument("--image-tag", default="unknown")
    ap.add_argument("--git-sha", default="unknown")
    ap.add_argument("--topology", required=True)
    ap.add_argument("--subsets", default="", help="Comma-separated sub_ids; default all 8")
    ap.add_argument("--requests", type=int, default=48, help="Measured requests per subset per round")
    ap.add_argument("--concurrency", type=int, default=0, help="Explicit total concurrency (0=use --concurrency-per-die)")
    ap.add_argument("--concurrency-per-die", type=int, default=4, help="Load-matched concurrency per die when --concurrency=0")
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--warmup", type=int, default=24)
    ap.add_argument("--seed", type=int, default=20261225)
    ap.add_argument("--mooncake-trace", default="", help="Optional Mooncake FAST'25 JSONL trace path")
    ap.add_argument("--power-source", choices=("npu", "gpu", "none"), default="none")
    ap.add_argument("--chip-tag", default="Ascend950DT")
    ap.add_argument("--npu-ids", default="")
    ap.add_argument("--gpu-indices", default="")
    ap.add_argument("--reset-url", action="append", default=[])
    ap.add_argument("--anchors", default="", help="Optional JSON Anchor override list")
    ap.add_argument("--archive-dir", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)

    from infer_rsi.ops.run_archive import archive_run_manifest

    num_dies = infer_num_dies(args.hw_profile, args.topology, explicit=args.num_dies)
    eff_concurrency = args.concurrency if args.concurrency > 0 else max(1, num_dies * max(1, args.concurrency_per_die))

    wanted = [x.strip() for x in args.subsets.split(",") if x.strip()] if args.subsets else None
    subs = [s for s in COMPOSITE_LADDER if wanted is None or s.sub_id in wanted]
    if not subs:
        raise SystemExit("no valid sub-datasets selected")
    unknown = set(wanted or ()) - {s.sub_id for s in COMPOSITE_LADDER}
    if unknown:
        raise SystemExit(f"unknown sub-datasets: {sorted(unknown)}")
    dev_str = args.gpu_indices if args.power_source == "gpu" else args.npu_ids
    dev_ids = {int(x) for x in dev_str.split(",") if x.strip()} if dev_str else None
    mc_records = load_mooncake_trace_jsonl(args.mooncake_trace, limit=512) if args.mooncake_trace else None

    rounds: dict[str, list[dict[str, Any]]] = {s.sub_id: [] for s in subs}
    for r_idx in range(args.rounds):
        for s_idx, sub in enumerate(subs):
            samples: list[float] = []
            sampler = _DevicePowerSampler(args.power_source, samples, args.chip_tag, dev_ids) if args.power_source != "none" else None
            # CC-Bench v2.1: keep base workload seed identical across rounds so token-length
            # and Zipf frequency distributions stay 100% invariant, while salting `prefix_tag`
            # per round ("MEAS-R1", "MEAS-R2", ...) for strict inter-round APC cold isolation!
            res = run_one_subdataset(
                args.url, args.model, sub, count=args.requests, concurrency=eff_concurrency,
                seed=args.seed + s_idx * 97, warmup=args.warmup,
                reset_urls=args.reset_url, mooncake_records=mc_records,
                power_samples=samples, power_sampler=sampler,
                prefix_tag=f"MEAS-R{r_idx + 1}",
                shuffle_seed=args.seed + r_idx * 1000 + s_idx * 97,
            )
            rounds[sub.sub_id].append(res)
            raw_p = Path(args.archive_dir) / f"{args.stage_id}_{sub.sub_id}_r{r_idx + 1}.json"
            raw_p.parent.mkdir(parents=True, exist_ok=True)
            raw_p.write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
            print(
                f"[CCV2_SUB] {args.stage_id} {sub.sub_id} r={r_idx + 1}/{args.rounds} "
                f"sla={res['sla_pass_rate']:.1%} qps={res['effective_goodput_qps']} "
                f"ttft95={res['ttft_p95_ms']}ms tpot95={res['tpot_p95_ms']}ms "
                f"w={res['avg_power_w']} errs={res['errors']}",
                flush=True,
            )

    mfam = args.model_family or ("deepseek_v41_flash" if "dsv41" in args.model.lower() or "v4.1" in args.model.lower() else "qwen4_35b_a3b")
    meas = [aggregate_rounds(rounds[s.sub_id], s, args.hw_profile, num_dies=num_dies, model_family=mfam) for s in subs]
    anchors = [Anchor(**a) for a in json.loads(Path(args.anchors).read_text())] if args.anchors else []
    card = build_scorecard(subs, meas, anchors, hardware_profile=args.hw_profile, service_label=args.stage_label)
    card["stage_id"] = args.stage_id
    card["topology"] = args.topology
    card["bench_version"] = "2.1"
    card["concurrency"] = eff_concurrency
    card["concurrency_per_die"] = round(eff_concurrency / max(1, num_dies), 2)
    card["stacked_bar"] = build_stacked_bar(card)
    card["data_source"] = "MEASURED_REAL_STAGE"
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(card, ensure_ascii=False, indent=2), encoding="utf-8")
    archive_run_manifest(
        run_id=args.stage_id,
        script_id="cc_stage_score",
        code_provenance={"repo": "vllm-ascend", "git_sha": args.git_sha},
        hardware_fingerprint={"hardware_profile": args.hw_profile, "image_tag": args.image_tag, "model_id": args.model},
        params_snapshot={
            "topology": args.topology, "subsets": [s.sub_id for s in subs],
            "requests": args.requests, "concurrency": eff_concurrency, "num_dies": num_dies,
            "rounds": args.rounds, "warmup": args.warmup, "seed": args.seed,
            "power_source": args.power_source,
            "sampled_device_ids": sorted(dev_ids) if dev_ids else "ALL_VISIBLE",
        },
        result_summary={"composite_score": card["composite_score"], "confidence": card["confidence"],
                        "measurements": [m.to_dict() for m in meas]},
        archive_dir=args.archive_dir,
    )
    print(f"[CCV2_SAVED] {args.out} composite={card['composite_score']} ({card['composite_grade']}) conf={card['confidence']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
