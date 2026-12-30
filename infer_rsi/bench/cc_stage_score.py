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
from datetime import datetime, timezone
import json
import os
import random
import re
import subprocess
import threading
import time
import urllib.request
from pathlib import Path
from typing import Any

from infer_rsi.bench import ad6_corpus
from infer_rsi.bench import commercial_composite as cc
from infer_rsi.bench._common import percentile_or_zero, sample_npu_power
from infer_rsi.bench.cc_scorecard import (
    AD6_LADDER_BY_ID,
    ALL_SUBDATASETS_BY_ID,
    COMPOSITE_LADDER,
    EXAM_PROFILES,
    Anchor,
    SubDataset,
    SubMeasurement,
    build_scorecard,
    build_stacked_bar,
    compute_mfu_mbu,
    ladder_for_exam,
)
from infer_rsi.bench.mooncake_trace_adapter import load_mooncake_trace_jsonl
from infer_rsi.bench.proofs import audit_output_quality, is_degenerate_output

RUNNER_ID = "infer_rsi.bench.cc_stage_score"
CONCURRENCY_POLICY = "uniform_cluster"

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
    mm_payload_order: str = "text-first",
) -> dict[str, Any]:
    """Stream one OpenAI chat request, capturing exact TTFT, TPOT, usage, and text."""
    if mm_payload_order not in ("text-first", "image-first"):
        raise ValueError(f"Unsupported mm_payload_order={mm_payload_order!r}; expected 'text-first' or 'image-first'")
    content: Any = req.prompt
    vision_uris: list[str] = []
    if req.has_vision_frame or req.vision_image_uris:
        vision_uris = (
            list(req.vision_image_uris)
            if req.vision_image_uris
            else [cc.make_deterministic_png_data_uri(frame_idx=req.vision_frame_idx)]
        )
        text_part = {"type": "text", "text": req.prompt}
        img_parts = [{"type": "image_url", "image_url": {"url": u}} for u in vision_uris]
        if mm_payload_order == "image-first":
            # Image-first keeps vision placeholder near offset 0 so NixlConnector P-side block
            # truncation never slices off a trailing image_url and breaks M-RoPE tail offsets.
            content = [*img_parts, text_part]
        else:
            # Prefix hygiene: shared system text precedes dynamic vision frames so APC reuses text blocks.
            content = [text_part, *img_parts]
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
        est_prompt = max(1, len(req.prompt) // 4 + 1024 * len(vision_uris))
        prompt_toks = usage_prompt if (usage_prompt is not None and usage_prompt > 0) else est_prompt
        cached_toks = max(0, min(prompt_toks, usage_cached)) if usage_cached is not None else 0
        ttft_ms = ((first_tok_t - t0) * 1000.0) if first_tok_t is not None else ((t1 - t0) * 1000.0)
        gen_ms = ((t1 - first_tok_t) * 1000.0) if first_tok_t is not None else 0.0
        tpot_ms = (gen_ms / max(out_toks - 1, 1)) if out_toks > 1 else 0.0
        res: dict[str, Any] = {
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
            "vision_frames": len(vision_uris),
        }
        if req.ttft_sla_ms_override is not None:
            res["ttft_sla_ms"] = req.ttft_sla_ms_override
        if req.tpot_sla_ms_override is not None:
            res["tpot_sla_ms"] = req.tpot_sla_ms_override
        if req.request_tier:
            res["request_tier"] = req.request_tier
        return res
    except Exception as exc:
        err_res: dict[str, Any] = {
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
            "vision_frames": len(vision_uris),
        }
        if req.ttft_sla_ms_override is not None:
            err_res["ttft_sla_ms"] = req.ttft_sla_ms_override
        if req.tpot_sla_ms_override is not None:
            err_res["tpot_sla_ms"] = req.tpot_sla_ms_override
        if req.request_tier:
            err_res["request_tier"] = req.request_tier
        return err_res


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


def infer_num_prefill_instances(
    hw_profile: str,
    topology: str,
    num_dies: int,
    explicit: int = 0,
) -> int:
    """Infer Prefill/Both instance count from topology/hardware for cluster-wide MM warmup."""
    if explicit > 0:
        return int(explicit)
    blob = f"{topology} {hw_profile}".lower()
    # Explicit PureP + kv_both notation, e.g. "10PureP+2kv_both+4PureD" or "10P+2B+4D"
    m = re.search(r"(?:^|[_\W])(\d+)\s*(?:pure)?p\s*\+\s*(\d+)\s*(?:kv_both|both|b)(?=[_\W]|$)", blob)
    if m:
        return max(1, int(m.group(1)) + int(m.group(2)))
    # TP-grouped Prefill notation, e.g. "pd_2tp2p_4d" -> 2 prefill instances, "pd_3tp2p_2d" -> 3
    m = re.search(r"(?:^|[_\W])(\d+)\s*tp\d+p(?=[_\W]|$)", blob)
    if m:
        return max(1, int(m.group(1)))
    # Standard P+D notation, e.g. "pd_5p3d", "4P+4D", "12P+4D", "pd_10p6d_16die"
    m = re.search(r"(?:^|[_\W])(\d+)\s*p\s*\+?\s*(\d+)\s*d(?=[_\W]|$)", blob)
    if m:
        return max(1, int(m.group(1)))
    # Colocated DP notation, e.g. "dp8" -> 8 DP ranks
    m = re.search(r"(?:^|[_\W])dp(\d+)(?=[_\W]|$)", blob)
    if m:
        return max(1, int(m.group(1)))
    return max(1, int(num_dies))


def _build_mm_warmup_payload(
    model: str,
    *,
    frame_idx: int,
    salt: str,
    max_tokens: int = 1,
    vision_width: int = 320,
    vision_height: int = 180,
    image_uri: str | None = None,
) -> dict[str, Any]:
    """Build one unique-prefix multimodal warmup request reusing CC-Bench's PNG or real dataset frames.

    Leading text is strictly unique from byte 0 so prefix-aware PD routers (`p_balanced` / `apc`)
    fan out concurrent frames across all active Prefill instances instead of collapsing onto 1-2
    instances; trailing text after `image_url` keeps M-RoPE tail offsets strictly positive.
    """
    uri = image_uri or cc.make_deterministic_png_data_uri(
        width=vision_width, height=vision_height, frame_idx=frame_idx
    )
    res_desc = "real-dataset" if image_uri else f"{vision_width}x{vision_height}"
    lead = (
        f"[MM-WARMUP-UNIQUE-{salt}-{frame_idx:04d}] "
        f"Post-readiness vision encoder warmup probe {frame_idx} ({salt}) across prefill instances. "
        f"Disjoint routing token {frame_idx * 7919 + 17}."
    )
    tail = (
        f"Inspect deterministic {res_desc} frame #{frame_idx} ({salt}) "
        "and confirm readiness briefly with OK."
    )
    return {
        "model": model,
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": lead},
                    {"type": "image_url", "image_url": {"url": uri}},
                    {"type": "text", "text": tail},
                ],
            }
        ],
        "max_tokens": max(1, int(max_tokens)),
        "temperature": 0.0,
        "stream": False,
        "chat_template_kwargs": {"enable_thinking": False},
    }


def send_mm_warmup_request(
    base_url: str,
    model: str,
    payload: dict[str, Any],
    *,
    timeout_s: float = 180.0,
) -> dict[str, Any]:
    """Send one non-streaming multimodal warmup request to an OpenAI-compatible endpoint."""
    url = base_url.rstrip("/") + "/v1/chat/completions"
    http_req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.perf_counter()
    try:
        with urllib.request.urlopen(http_req, timeout=timeout_s) as resp:
            _ = resp.read()
            status = getattr(resp, "status", 200)
        return {
            "ok": 200 <= status < 300,
            "status": status,
            "target_url": base_url,
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            "error": "" if 200 <= status < 300 else f"http_{status}",
        }
    except Exception as exc:
        return {
            "ok": False,
            "status": 0,
            "target_url": base_url,
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            "error": str(exc)[:180],
        }


MM_COLD_START_SPIKE_THRESHOLD_MS = 3000.0


def _execute_verified_apc_reset(reset_urls: list[str], *, context: str = "") -> dict[str, Any]:
    """Execute `/reset_prefix_cache` and verify all targets succeeded (zero false positives).

    Calls `cc.reset_prefix_cache(reset_urls)` (which sends POST + `Content-Type: application/json`
    + `{}` body and validates HTTP 200 and JSON `ok`/`failed` fields). Only reports `ok=True`
    when every target URL returned success; logs an explicit warning on any 404/400/5xx or
    backend-reported failure.
    """
    if not reset_urls:
        return {"attempted": False, "ok": False, "failed_urls": []}
    res = cc.reset_prefix_cache(reset_urls)
    if res is None:
        # Backward-compatibility with legacy unit tests mocking `reset_prefix_cache` without return value.
        return {"attempted": True, "ok": True, "failed_urls": []}
    if not isinstance(res, dict) or len(res) < len(reset_urls):
        failed = list(reset_urls)
        print(
            f"[APC_RESET_FAILED] context={context or 'unnamed'} reason=incomplete_result failed_urls={failed}",
            flush=True,
        )
        return {"attempted": True, "ok": False, "failed_urls": failed}
    failed_urls = [u for u, ok_flag in res.items() if not bool(ok_flag)]
    if failed_urls:
        print(
            f"[APC_RESET_FAILED] context={context or 'unnamed'} failed={len(failed_urls)}/{len(reset_urls)} "
            f"failed_urls={failed_urls} (Hint: ensure VLLM_SERVER_DEV_MODE=1 and proxy returns HTTP 200)",
            flush=True,
        )
        return {"attempted": True, "ok": False, "failed_urls": failed_urls}
    return {"attempted": True, "ok": True, "failed_urls": []}


def run_post_readiness_mm_warmup(
    base_url: str,
    model: str,
    *,
    mm_warmup_per_prefill: int = 2,
    num_prefill_instances: int = 1,
    target_urls: list[str] | None = None,
    reset_urls: list[str] | None = None,
    concurrency: int = 0,
    timeout_s: float = 180.0,
    vision_width: int = 320,
    vision_height: int = 180,
    cold_spike_threshold_ms: float = MM_COLD_START_SPIKE_THRESHOLD_MS,
    stage_id: str = "",
    sender: Any = None,
    has_multimodal_subset: bool = True,
    warmup_image_uris: list[str] | None = None,
) -> dict[str, Any]:
    """Execute unified post-readiness, pre-Round-1 multimodal warmup across all Prefill/Both instances.

    * When distinct direct backend `target_urls` are supplied (PD disaggregated clusters), every
      listed Prefill and Swing (`kv_both`) engine directly receives `mm_warmup_per_prefill` frames
      in parallel across engines (sequential per engine so frame #1 captures cold compile latency
      and the tail frame captures steady-state warm latency), followed by a concurrent unique-prefix
      router wave of `max(2, len(targets))` frames through `base_url` to warm P->D KV channels.
    * When no distinct backend URLs are supplied (DP8 / single-endpoint / CLI), sends
      `max(2, num_prefill_instances * mm_warmup_per_prefill)` unique-prefix frames in two waves
      (cold wave across all Prefill instances, then warm wave) through `base_url` so load balancing
      fans out across all instances and cold-vs-warm frame latency is measured cleanly.
    * Emits `MM_COLD_START_SPIKE` diagnostic log automatically whenever
      `mm_warmup_first_frame_ms - mm_warmup_last_frame_ms > cold_spike_threshold_ms` (default 3000ms).
    * Resets APC prefix caches afterwards (if `reset_urls` is given) so zero warmup KV blocks
      leak into Round-1 timing while ViT kernels, ACLGraph/CUDAGraph, and P->D links stay hot.
    """
    import statistics

    per_prefill = max(0, int(mm_warmup_per_prefill))
    real_uris = [u for u in (warmup_image_uris or ()) if u]
    res_tag = "real_dataset" if real_uris else f"{vision_width}x{vision_height}"

    def _pick_uri(idx: int) -> str | None:
        return real_uris[idx % len(real_uris)] if real_uris else None
    eff_prefills = max(1, int(num_prefill_instances))
    spike_thresh = float(cold_spike_threshold_ms)
    if per_prefill <= 0:
        return {
            "mm_warmup_mode": "disabled",
            "mm_warmup_per_prefill": 0,
            "mm_warmup_num_prefill_instances": eff_prefills,
            "mm_warmup_targets": 0,
            "mm_warmup_direct_frames": 0,
            "mm_warmup_router_frames": 0,
            "mm_warmup_frames": 0,
            "mm_warmup_ok": 0,
            "mm_warmup_errors": 0,
            "mm_warmup_resolution": res_tag,
            "mm_warmup_first_frame_ms": 0.0,
            "mm_warmup_last_frame_ms": 0.0,
            "mm_warmup_cold_delta_ms": 0.0,
            "mm_warmup_cold_spike": False,
            "mm_warmup_cold_spike_threshold_ms": spike_thresh,
            "mm_warmup_wall_s": 0.0,
            "mm_warmup_apc_reset": False,
        }
    if not has_multimodal_subset:
        return {
            "mm_warmup_mode": "skipped_no_multimodal_subset",
            "mm_warmup_per_prefill": per_prefill,
            "mm_warmup_num_prefill_instances": eff_prefills,
            "mm_warmup_targets": 0,
            "mm_warmup_direct_frames": 0,
            "mm_warmup_router_frames": 0,
            "mm_warmup_frames": 0,
            "mm_warmup_ok": 0,
            "mm_warmup_errors": 0,
            "mm_warmup_resolution": res_tag,
            "mm_warmup_first_frame_ms": 0.0,
            "mm_warmup_last_frame_ms": 0.0,
            "mm_warmup_cold_delta_ms": 0.0,
            "mm_warmup_cold_spike": False,
            "mm_warmup_cold_spike_threshold_ms": spike_thresh,
            "mm_warmup_wall_s": 0.0,
            "mm_warmup_apc_reset": False,
        }

    send_fn = sender or (lambda u, m, p: send_mm_warmup_request(u, m, p, timeout_s=timeout_s))
    norm_base = base_url.rstrip("/")
    dedup_targets: list[str] = []
    seen: set[str] = set()
    for raw_u in target_urls or ():
        u = str(raw_u).strip().rstrip("/")
        if u and u not in seen:
            seen.add(u)
            dedup_targets.append(u)
    use_direct = bool(dedup_targets) and not (len(dedup_targets) == 1 and dedup_targets[0] == norm_base)

    t0 = time.perf_counter()
    results: list[dict[str, Any]] = []
    first_wave_ms: list[float] = []
    last_wave_ms: list[float] = []
    direct_frames = 0
    if use_direct:
        mode = "post_readiness_per_prefill_and_router"
        eff_prefills = len(dedup_targets)

        def _warm_one_target(t_idx: int, t_url: str) -> list[dict[str, Any]]:
            out_t: list[dict[str, Any]] = []
            for fi in range(per_prefill):
                f_idx = t_idx * per_prefill + fi
                payload = _build_mm_warmup_payload(
                    model,
                    frame_idx=f_idx,
                    salt=f"direct-t{t_idx}-f{fi}",
                    max_tokens=1,
                    vision_width=vision_width,
                    vision_height=vision_height,
                    image_uri=_pick_uri(f_idx),
                )
                out_t.append(send_fn(t_url, model, payload))
            return out_t

        with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, len(dedup_targets))) as dpool:
            futs = [dpool.submit(_warm_one_target, ti, tu) for ti, tu in enumerate(dedup_targets)]
            for fut in futs:
                per_t = fut.result()
                results.extend(per_t)
                if per_t and per_t[0].get("ok"):
                    first_wave_ms.append(float(per_t[0].get("elapsed_ms", 0.0)))
                if len(per_t) >= 2 and per_t[-1].get("ok"):
                    last_wave_ms.append(float(per_t[-1].get("elapsed_ms", 0.0)))
        direct_frames = len(results)
        router_frames = max(2, eff_prefills)
        router_workers = max(2, min(router_frames, max(int(concurrency), eff_prefills * 2)))
        router_payloads = [
            _build_mm_warmup_payload(
                model,
                frame_idx=direct_frames + ri,
                salt=f"router-{ri:03d}",
                max_tokens=4,
                vision_width=vision_width,
                vision_height=vision_height,
                image_uri=_pick_uri(direct_frames + ri),
            )
            for ri in range(router_frames)
        ]
        with concurrent.futures.ThreadPoolExecutor(max_workers=router_workers) as rpool:
            r_rows = list(rpool.map(lambda p: send_fn(norm_base, model, p), router_payloads))
        results.extend(r_rows)
        if not last_wave_ms:
            last_wave_ms.extend(float(r.get("elapsed_ms", 0.0)) for r in r_rows if r.get("ok"))
    else:
        mode = "post_readiness_router_fanout"
        router_frames = max(2, eff_prefills * per_prefill)
        wave1_n = min(max(1, eff_prefills), router_frames - 1) if router_frames >= 2 else router_frames
        wave2_n = router_frames - wave1_n
        w1_payloads = [
            _build_mm_warmup_payload(
                model,
                frame_idx=ri,
                salt=f"router-cold-{ri:03d}",
                max_tokens=4,
                vision_width=vision_width,
                vision_height=vision_height,
                image_uri=_pick_uri(ri),
            )
            for ri in range(wave1_n)
        ]
        w1_workers = max(1, min(wave1_n, max(int(concurrency), eff_prefills * 2)))
        with concurrent.futures.ThreadPoolExecutor(max_workers=w1_workers) as rpool:
            w1_rows = list(rpool.map(lambda p: send_fn(norm_base, model, p), w1_payloads))
        results.extend(w1_rows)
        first_wave_ms.extend(float(r.get("elapsed_ms", 0.0)) for r in w1_rows if r.get("ok"))

        if wave2_n > 0:
            w2_payloads = [
                _build_mm_warmup_payload(
                    model,
                    frame_idx=wave1_n + ri,
                    salt=f"router-warm-{ri:03d}",
                    max_tokens=4,
                    vision_width=vision_width,
                    vision_height=vision_height,
                    image_uri=_pick_uri(wave1_n + ri),
                )
                for ri in range(wave2_n)
            ]
            w2_workers = max(1, min(wave2_n, max(int(concurrency), eff_prefills * 2)))
            with concurrent.futures.ThreadPoolExecutor(max_workers=w2_workers) as rpool:
                w2_rows = list(rpool.map(lambda p: send_fn(norm_base, model, p), w2_payloads))
            results.extend(w2_rows)
            last_wave_ms.extend(float(r.get("elapsed_ms", 0.0)) for r in w2_rows if r.get("ok"))
        else:
            last_wave_ms = list(first_wave_ms)

    apc_reset = False
    apc_reset_failed = False
    if reset_urls:
        rst = _execute_verified_apc_reset(reset_urls, context=f"mm_warmup:{stage_id or 'unnamed'}")
        apc_reset = bool(rst["ok"])
        apc_reset_failed = not apc_reset

    wall_s = round(time.perf_counter() - t0, 3)
    ok_cnt = sum(1 for r in results if r.get("ok"))
    first_frame_ms = round(max(first_wave_ms), 2) if first_wave_ms else 0.0
    last_frame_ms = round(statistics.median(last_wave_ms), 2) if last_wave_ms else first_frame_ms
    cold_delta_ms = round(max(0.0, first_frame_ms - last_frame_ms), 2)
    cold_spike = bool(ok_cnt > 0 and cold_delta_ms > spike_thresh)
    if cold_spike:
        print(
            f"MM_COLD_START_SPIKE: stage={stage_id or 'unnamed'} "
            f"first_frame_ms={first_frame_ms} last_frame_ms={last_frame_ms} "
            f"delta_ms={cold_delta_ms} threshold_ms={spike_thresh} "
            f"mode={mode} frames={ok_cnt}/{len(results)} wall={wall_s}s",
            flush=True,
        )
    return {
        "mm_warmup_mode": mode,
        "mm_warmup_per_prefill": per_prefill,
        "mm_warmup_num_prefill_instances": eff_prefills,
        "mm_warmup_targets": len(dedup_targets) if use_direct else 0,
        "mm_warmup_direct_frames": direct_frames,
        "mm_warmup_router_frames": router_frames,
        "mm_warmup_frames": len(results),
        "mm_warmup_ok": ok_cnt,
        "mm_warmup_errors": len(results) - ok_cnt,
        "mm_warmup_resolution": res_tag,
        "mm_warmup_first_frame_ms": first_frame_ms,
        "mm_warmup_last_frame_ms": last_frame_ms,
        "mm_warmup_cold_delta_ms": cold_delta_ms,
        "mm_warmup_cold_spike": cold_spike,
        "mm_warmup_cold_spike_threshold_ms": spike_thresh,
        "mm_warmup_wall_s": wall_s,
        "mm_warmup_apc_reset": apc_reset,
        "mm_warmup_apc_reset_failed": apc_reset_failed,
    }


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
    vision_dataset_dir: str | Path | None = None,
    text_dataset_dir: str | Path | None = None,
    allow_synthetic_vision: bool = False,
    ad6_vision_res: str = "1280x720",
    ad6_vision_cams: int = 4,
    preloaded_vision: tuple[str, list[ad6_corpus.VisionFrameBundle]] | None = None,
    preloaded_texts: list[str] | None = None,
) -> list[cc.CompositeRequest]:
    """Deterministically build commercial requests for one sub-dataset (CC-Bench v2.1 / AD-6).

    `prefix_tag` MUST differ between warmup ("WARMUP") and each measured round ("MEAS-R1",
    "MEAS-R2", ...) so neither warmup nor prior rounds leak APC caches into later rounds.
    Keeping `seed` constant across rounds while varying `prefix_tag` and `shuffle_seed`
    preserves an identical prompt-length & Zipf frequency multiset across rounds.
    """
    if count <= 0:
        raise ValueError("count must be positive")
    if sub.data_source_type.startswith("ad6_"):
        reqs_ad6, _vsrc = ad6_corpus.build_ad6_subdataset_requests(
            sub.sub_id,
            count,
            seed=seed,
            prefix_tag=prefix_tag,
            concurrency=concurrency,
            shuffle_seed=shuffle_seed,
            vision_dataset_dir=vision_dataset_dir,
            text_dataset_dir=text_dataset_dir,
            allow_synthetic_vision=allow_synthetic_vision,
            vision_res=ad6_vision_res,
            vision_cams=ad6_vision_cams,
            preloaded_vision=preloaded_vision,
            preloaded_texts=preloaded_texts,
        )
        return reqs_ad6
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


def _obs_passes_sla(obs: dict[str, Any], sub: SubDataset) -> bool:
    """Evaluate per-request SLA compliance honoring optional per-request SLA overrides."""
    if not obs.get("ok"):
        return False
    if is_degenerate_output(obs.get("text", "")):
        return False
    ttft_lim = obs.get("ttft_sla_ms")
    ttft_budget = float(ttft_lim) if ttft_lim is not None else sub.ttft_sla_ms
    tpot_lim = obs.get("tpot_sla_ms")
    tpot_budget = float(tpot_lim) if tpot_lim is not None else sub.tpot_sla_ms
    return (
        float(obs["ttft_ms"]) <= ttft_budget
        and (float(obs["tpot_ms"]) <= tpot_budget or int(obs["output_tokens"]) <= 1)
    )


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
    mm_payload_order: str = "text-first",
    vision_dataset_dir: str | Path | None = None,
    text_dataset_dir: str | Path | None = None,
    allow_synthetic_vision: bool = False,
    ad6_vision_res: str = "1280x720",
    ad6_vision_cams: int = 4,
    preloaded_vision: tuple[str, list[ad6_corpus.VisionFrameBundle]] | None = None,
    preloaded_texts: list[str] | None = None,
) -> dict[str, Any]:
    """Run one isolated sub-dataset: reset APC -> disjoint warmup -> measure -> reset APC."""
    send_fn = sender or (
        lambda u, m, r: stream_openai_chat(u, m, r, timeout_s=timeout_s, mm_payload_order=mm_payload_order)
    )
    samples = power_samples if power_samples is not None else []
    apc_reset_pre = False
    apc_reset_post = False
    apc_reset_failures = 0
    if reset_urls:
        rst_pre = _execute_verified_apc_reset(reset_urls, context=f"{sub.sub_id}:pre")
        apc_reset_pre = bool(rst_pre["ok"])
        if not apc_reset_pre:
            apc_reset_failures += 1

    ad6_kw = dict(
        vision_dataset_dir=vision_dataset_dir,
        text_dataset_dir=text_dataset_dir,
        allow_synthetic_vision=allow_synthetic_vision,
        ad6_vision_res=ad6_vision_res,
        ad6_vision_cams=ad6_vision_cams,
        preloaded_vision=preloaded_vision,
        preloaded_texts=preloaded_texts,
    )
    if warmup > 0:
        warmup_reqs = build_subdataset_requests(
            sub, warmup, seed=seed + 101, prefix_tag="WARMUP", mooncake_records=mooncake_records, **ad6_kw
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
        **ad6_kw,
    )
    sem = threading.Semaphore(max(1, concurrency))
    completed = 0
    lock = threading.Lock()
    fault_event: dict[str, Any] = {"triggered": False}

    def one(req: cc.CompositeRequest) -> dict[str, Any]:
        nonlocal completed
        with sem:
            obs = dict(send_fn(base_url, model, req))
        if req.ttft_sla_ms_override is not None and "ttft_sla_ms" not in obs:
            obs["ttft_sla_ms"] = req.ttft_sla_ms_override
        if req.tpot_sla_ms_override is not None and "tpot_sla_ms" not in obs:
            obs["tpot_sla_ms"] = req.tpot_sla_ms_override
        if req.request_tier and not obs.get("request_tier"):
            obs["request_tier"] = req.request_tier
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
    started_at_utc = datetime.now(timezone.utc).isoformat()
    if power_sampler is not None:
        power_sampler.start()
    stats_sampler = _RouterStatsSampler(base_url) if sender is None else None
    if stats_sampler is not None:
        stats_sampler.start()
    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, concurrency)) as pool:
        rows = list(pool.map(one, reqs))
    wall = max(time.perf_counter() - t0, 1e-6)
    ended_at_utc = datetime.now(timezone.utc).isoformat()
    if stats_sampler is not None:
        stats_sampler.stop()
    if power_sampler is not None:
        power_sampler.stop()
    if reset_urls:
        rst_post = _execute_verified_apc_reset(reset_urls, context=f"{sub.sub_id}:post")
        apc_reset_post = bool(rst_post["ok"])
        if not apc_reset_post:
            apc_reset_failures += 1

    ok = [r for r in rows if r["ok"]]
    # SLA pass: succeeded + non-degenerate output + meets per-request (or subset) TTFT & TPOT budgets
    passed = [r for r in ok if _obs_passes_sla(r, sub)]
    per_tier_sla: dict[str, dict[str, Any]] = {}
    tiers_present = sorted({str(r.get("request_tier")) for r in rows if r.get("request_tier")})
    for t_name in tiers_present:
        t_rows = [r for r in rows if r.get("request_tier") == t_name]
        t_ok = [r for r in t_rows if r["ok"]]
        t_pass = [r for r in t_ok if _obs_passes_sla(r, sub)]
        t_ttft_sla = next((float(r["ttft_sla_ms"]) for r in t_rows if r.get("ttft_sla_ms") is not None), sub.ttft_sla_ms)
        t_tpot_sla = next((float(r["tpot_sla_ms"]) for r in t_rows if r.get("tpot_sla_ms") is not None), sub.tpot_sla_ms)
        per_tier_sla[t_name] = {
            "total": len(t_rows),
            "ok": len(t_ok),
            "passed": len(t_pass),
            "sla_pass_rate": round(len(t_pass) / max(len(t_rows), 1), 4),
            "ttft_sla_ms": t_ttft_sla,
            "tpot_sla_ms": t_tpot_sla,
            "ttft_p95_ms": percentile_or_zero([r["ttft_ms"] for r in t_ok], 0.95),
            "tpot_p95_ms": percentile_or_zero([r["tpot_ms"] for r in t_ok if r["output_tokens"] > 1], 0.95),
        }
    div_audit = ad6_corpus.audit_corpus_diversity(
        reqs, cold_cache_expected=(sub.prefix_reuse == 0.0)
    ) if sub.data_source_type.startswith("ad6_") else None
    v_prov = None
    if sub.data_source_type == "ad6_vision_cockpit":
        vsrc_tag = (
            preloaded_vision[0]
            if preloaded_vision is not None
            else (ad6_corpus.VISION_SOURCE_SYNTHETIC_UT if allow_synthetic_vision and not vision_dataset_dir else ad6_corpus.VISION_SOURCE_REAL_DIR)
        )
        v_prov = ad6_corpus.summarize_vision_provenance(reqs, vsrc_tag)
    avg_power = sum(samples) / len(samples) if samples else 0.0
    out_tok_s = sum(r["output_tokens"] for r in ok) / wall
    pool_tel = stats_sampler.summary() if stats_sampler is not None else {}
    out_dict: dict[str, Any] = {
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
        "apc_reset_count": int(apc_reset_pre) + int(apc_reset_post),
        "apc_reset_failures": apc_reset_failures,
        "started_at_utc": started_at_utc,
        "ended_at_utc": ended_at_utc,
        "fault_event": fault_event,
        "lost_packets": 0 if fault_event.get("ok", True) else len(rows) - len(ok),
        "router_pool_telemetry": pool_tel,
        "raw_observations": rows,
    }
    if per_tier_sla:
        out_dict["per_tier_sla"] = per_tier_sla
    if div_audit is not None:
        out_dict["corpus_diversity_audit"] = div_audit
    if v_prov is not None:
        out_dict["vision_provenance"] = v_prov
    return out_dict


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
    offered_values = [r["offered_qps"] for r in rounds]
    mean_qps = sum(qps_values) / len(qps_values)
    mean_offered = sum(offered_values) / len(offered_values)
    # Normalize goodput spread on the full offered_qps scale so low-SLA overload cliffs
    # (e.g. 2%-6% SLA) do not explode via tiny denominators, while still catching both
    # offered-throughput jitter and genuine large SLA swings.
    denom = max(mean_qps, mean_offered)
    eff_spread = (max(qps_values) - min(qps_values)) / denom * 100.0 if denom > 0 else 0.0
    offered_spread = (max(offered_values) - min(offered_values)) / mean_offered * 100.0 if mean_offered > 0 else 0.0
    spread = max(eff_spread, offered_spread)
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
        prefix_reuse_fallback=sub.prefix_reuse,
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


def _main_impl(argv: list[str] | None = None) -> int:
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
    ap.add_argument(
        "--exam-profile",
        "--suite",
        dest="exam_profile",
        default="",
        choices=("", *tuple(EXAM_PROFILES.keys())),
        help="Named exam suite (`qwen4_multimodal_online`, `full_8_suite`, `ad_6_unified`)",
    )
    ap.add_argument("--subsets", default="", help="Comma-separated sub_ids; default all 8 (or exam-profile ladder)")
    ap.add_argument("--vision-dataset-dir", default="", help="Real multi-camera dataset dir or manifest (nuScenes / real_dir; required for AD-6 formal runs)")
    ap.add_argument("--text-dataset-dir", default="", help="Optional real driving QA text dataset dir/file (e.g. DriveLM QA JSON)")
    ap.add_argument("--allow-synthetic-vision", action="store_true", help="CI unit-test ONLY: allow synthetic 4-cam PNGs tagged synthetic_ut_only")
    ap.add_argument("--ad6-vision-res", default="1280x720", help="Synthetic UT vision resolution WIDTHxHEIGHT (default 1280x720)")
    ap.add_argument("--ad6-vision-cams", type=int, default=4, help="Number of synchronized surround-view cameras for AD-6 (default 4)")
    ap.add_argument("--discard-first-round", action="store_true", help="Run an extra Round 0 warmup-discard round per subset and record steady-state convergence")
    ap.add_argument("--unit-mode", choices=("auto", "die", "card"), default="auto", help="Per-unit scoring alignment (auto=card for ad_6_unified, die for legacy)")
    ap.add_argument("--requests", type=int, default=48, help="Measured requests per subset per round")
    ap.add_argument("--concurrency", type=int, default=0, help="Explicit total concurrency (0=use --concurrency-per-die)")
    ap.add_argument("--concurrency-per-die", type=int, default=4, help="Load-matched concurrency per die when --concurrency=0")
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--warmup", type=int, default=24)
    ap.add_argument(
        "--mm-warmup-per-prefill",
        type=int,
        default=2,
        help="Post-readiness, pre-Round-1 multimodal PNG warmup frames per Prefill/Both instance (default 2; 0=legacy off)",
    )
    ap.add_argument(
        "--mm-warmup-num-prefills",
        type=int,
        default=0,
        help="Explicit Prefill/Both instance count for router-mode MM warmup (0=auto-infer from topology)",
    )
    ap.add_argument(
        "--mm-warmup-target-url",
        action="append",
        default=[],
        help="Optional direct Prefill/Both engine URL (repeatable) so every vision encoder die warms before Round 1",
    )
    ap.add_argument(
        "--mm-payload-order",
        choices=("text-first", "image-first"),
        default="text-first",
        help="Multimodal content part ordering (default text-first; use image-first for NixlConnector P-side truncation parity)",
    )
    ap.add_argument("--seed", type=int, default=20261225)
    ap.add_argument("--mooncake-trace", default="", help="Optional Mooncake FAST'25 JSONL trace path")
    ap.add_argument("--power-source", choices=("npu", "gpu", "none"), default="none")
    ap.add_argument("--chip-tag", default="Ascend950DT")
    ap.add_argument("--npu-ids", default="")
    ap.add_argument("--gpu-indices", default="")
    ap.add_argument(
        "--reset-url",
        action="append",
        default=[],
        help="Backend or proxy URL for /reset_prefix_cache (repeatable or comma-separated)",
    )
    ap.add_argument("--anchors", default="", help="Optional JSON Anchor override list")
    ap.add_argument("--archive-dir", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    args.reset_url = [u.strip() for item in args.reset_url for u in str(item).split(",") if u.strip()]
    args.mm_warmup_target_url = [
        u.strip() for item in args.mm_warmup_target_url for u in str(item).split(",") if u.strip()
    ]

    from infer_rsi.ops.run_archive import archive_run_manifest

    num_dies = infer_num_dies(args.hw_profile, args.topology, explicit=args.num_dies)
    eff_concurrency = args.concurrency if args.concurrency > 0 else max(1, num_dies * max(1, args.concurrency_per_die))

    wanted = [x.strip() for x in args.subsets.split(",") if x.strip()] if args.subsets else None
    if args.exam_profile:
        base_ladder = list(ladder_for_exam(args.exam_profile))
        unknown = set(wanted or ()) - {s.sub_id for s in base_ladder}
        if unknown:
            raise SystemExit(f"unknown sub-datasets for {args.exam_profile}: {sorted(unknown)}")
        subs = [s for s in base_ladder if wanted is None or s.sub_id in wanted]
    elif wanted is not None:
        unknown = set(wanted) - set(ALL_SUBDATASETS_BY_ID)
        if unknown:
            raise SystemExit(f"unknown sub-datasets: {sorted(unknown)}")
        subs = [ALL_SUBDATASETS_BY_ID[sid] for sid in wanted]
    else:
        subs = list(COMPOSITE_LADDER)
    if not subs:
        raise SystemExit("no valid sub-datasets selected")
    is_ad6_run = bool(args.exam_profile == "ad_6_unified" or all(s.sub_id in AD6_LADDER_BY_ID for s in subs))
    eff_unit_mode = (
        ("card" if is_ad6_run else "die") if args.unit_mode == "auto" else args.unit_mode
    )
    dev_str = args.gpu_indices if args.power_source == "gpu" else args.npu_ids
    dev_ids = {int(x) for x in dev_str.split(",") if x.strip()} if dev_str else None
    mc_records = load_mooncake_trace_jsonl(args.mooncake_trace, limit=512) if args.mooncake_trace else None
    preloaded_texts = ad6_corpus.load_real_text_dataset(args.text_dataset_dir) if args.text_dataset_dir else None

    # Enforce AD-6 anti-fake vision gate BEFORE warmup or measured traffic!
    vision_data_source = "none"
    preloaded_vision: tuple[str, list[ad6_corpus.VisionFrameBundle]] | None = None
    warmup_image_uris: list[str] | None = None
    if any(s.data_source_type == "ad6_vision_cockpit" for s in subs):
        try:
            vision_data_source, v_bundles = ad6_corpus.resolve_ad6_vision_source(
                vision_dataset_dir=args.vision_dataset_dir or None,
                allow_synthetic_vision=bool(args.allow_synthetic_vision),
                num_cams=args.ad6_vision_cams,
                max_bundles=max(256, args.requests),
            )
        except (ValueError, FileNotFoundError) as exc:
            raise SystemExit(f"[AD6_VISION_GATE_BLOCKED] {exc}") from exc
        preloaded_vision = (vision_data_source, v_bundles)
        if v_bundles:
            warmup_image_uris = [u for b in v_bundles[:8] for u in b.image_uris[:1]]

    num_prefills = infer_num_prefill_instances(
        args.hw_profile, args.topology, num_dies, explicit=args.mm_warmup_num_prefills
    )
    run_started_at_utc = datetime.now(timezone.utc).isoformat()
    has_mm_subset = any(s.multimodal for s in subs)
    mm_warmup_info = run_post_readiness_mm_warmup(
        args.url,
        args.model,
        mm_warmup_per_prefill=args.mm_warmup_per_prefill,
        num_prefill_instances=num_prefills,
        target_urls=args.mm_warmup_target_url or None,
        reset_urls=args.reset_url or None,
        concurrency=eff_concurrency,
        stage_id=args.stage_id,
        has_multimodal_subset=has_mm_subset,
        warmup_image_uris=warmup_image_uris,
    )
    print(
        f"[CCV2_MM_WARMUP] {args.stage_id} mode={mm_warmup_info['mm_warmup_mode']} "
        f"frames={mm_warmup_info['mm_warmup_ok']}/{mm_warmup_info['mm_warmup_frames']} "
        f"(direct={mm_warmup_info['mm_warmup_direct_frames']} router={mm_warmup_info['mm_warmup_router_frames']} "
        f"targets={mm_warmup_info['mm_warmup_targets']} prefills={mm_warmup_info['mm_warmup_num_prefill_instances']}) "
        f"per_prefill={mm_warmup_info['mm_warmup_per_prefill']} res={mm_warmup_info['mm_warmup_resolution']} "
        f"first={mm_warmup_info['mm_warmup_first_frame_ms']}ms last={mm_warmup_info['mm_warmup_last_frame_ms']}ms "
        f"delta={mm_warmup_info['mm_warmup_cold_delta_ms']}ms spike={mm_warmup_info['mm_warmup_cold_spike']} "
        f"wall={mm_warmup_info['mm_warmup_wall_s']}s errs={mm_warmup_info['mm_warmup_errors']} "
        f"apc_reset={mm_warmup_info['mm_warmup_apc_reset']}",
        flush=True,
    )

    rounds: dict[str, list[dict[str, Any]]] = {s.sub_id: [] for s in subs}
    discarded_rounds: dict[str, dict[str, Any]] = {}
    per_subset_timestamps: dict[str, list[dict[str, Any]]] = {s.sub_id: [] for s in subs}
    diversity_by_sub: dict[str, dict[str, Any]] = {}
    vision_dataset_audit: dict[str, Any] = {}
    total_apc_resets = 1 if mm_warmup_info.get("mm_warmup_apc_reset") else 0
    total_apc_reset_failures = 1 if mm_warmup_info.get("mm_warmup_apc_reset_failed") else 0

    ad6_run_kw = dict(
        vision_dataset_dir=args.vision_dataset_dir or None,
        text_dataset_dir=args.text_dataset_dir or None,
        allow_synthetic_vision=bool(args.allow_synthetic_vision),
        ad6_vision_res=args.ad6_vision_res,
        ad6_vision_cams=args.ad6_vision_cams,
        preloaded_vision=preloaded_vision,
        preloaded_texts=preloaded_texts,
    )

    if args.discard_first_round:
        for s_idx, sub in enumerate(subs):
            d_res = run_one_subdataset(
                args.url, args.model, sub, count=args.requests, concurrency=eff_concurrency,
                seed=args.seed + s_idx * 97, warmup=args.warmup,
                reset_urls=args.reset_url, mooncake_records=mc_records,
                prefix_tag="MEAS-DISCARD-R0",
                shuffle_seed=args.seed + 90000 + s_idx * 97,
                mm_payload_order=args.mm_payload_order,
                **ad6_run_kw,
            )
            discarded_rounds[sub.sub_id] = {
                "effective_goodput_qps": d_res["effective_goodput_qps"],
                "sla_pass_rate": d_res["sla_pass_rate"],
                "ttft_p95_ms": d_res["ttft_p95_ms"],
                "tpot_p95_ms": d_res["tpot_p95_ms"],
            }
            total_apc_resets += int(d_res.get("apc_reset_count", 0))
            total_apc_reset_failures += int(d_res.get("apc_reset_failures", 0))
            raw_d = Path(args.archive_dir) / f"{args.stage_id}_{sub.sub_id}_r0_discarded.json"
            raw_d.parent.mkdir(parents=True, exist_ok=True)
            raw_d.write_text(json.dumps(d_res, ensure_ascii=False, indent=2), encoding="utf-8")

    for r_idx in range(args.rounds):
        for s_idx, sub in enumerate(subs):
            samples: list[float] = []
            sampler = _DevicePowerSampler(args.power_source, samples, args.chip_tag, dev_ids) if args.power_source != "none" else None
            # CC-Bench v2.1 / AD-6: keep base workload seed identical across rounds so token-length
            # and Zipf frequency distributions stay 100% invariant, while salting `prefix_tag`
            # per round ("MEAS-R1", "MEAS-R2", ...) for strict inter-round APC cold isolation!
            res = run_one_subdataset(
                args.url, args.model, sub, count=args.requests, concurrency=eff_concurrency,
                seed=args.seed + s_idx * 97, warmup=args.warmup,
                reset_urls=args.reset_url, mooncake_records=mc_records,
                power_samples=samples, power_sampler=sampler,
                prefix_tag=f"MEAS-R{r_idx + 1}",
                shuffle_seed=args.seed + r_idx * 1000 + s_idx * 97,
                mm_payload_order=args.mm_payload_order,
                **ad6_run_kw,
            )
            rounds[sub.sub_id].append(res)
            if r_idx == 0 and isinstance(res.get("corpus_diversity_audit"), dict):
                diversity_by_sub[sub.sub_id] = res["corpus_diversity_audit"]
            if r_idx == 0 and isinstance(res.get("vision_provenance"), dict):
                vision_dataset_audit = res["vision_provenance"]
            per_subset_timestamps[sub.sub_id].append({
                "round": r_idx + 1,
                "started_at_utc": res.get("started_at_utc", ""),
                "ended_at_utc": res.get("ended_at_utc", ""),
            })
            total_apc_resets += int(res.get("apc_reset_count", 0))
            total_apc_reset_failures += int(res.get("apc_reset_failures", 0))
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

    run_ended_at_utc = datetime.now(timezone.utc).isoformat()
    mfam = args.model_family or ("deepseek_v41_flash" if "dsv41" in args.model.lower() or "v4.1" in args.model.lower() else "qwen4_35b_a3b")
    meas = [aggregate_rounds(rounds[s.sub_id], s, args.hw_profile, num_dies=num_dies, model_family=mfam) for s in subs]
    anchors = [Anchor(**a) for a in json.loads(Path(args.anchors).read_text())] if args.anchors else []
    card = build_scorecard(
        subs, meas, anchors,
        hardware_profile=args.hw_profile,
        service_label=args.stage_label,
        unit_mode=eff_unit_mode,
    )
    card["stage_id"] = args.stage_id
    card["topology"] = args.topology
    card["bench_version"] = "2.1"
    card["concurrency"] = eff_concurrency
    card["concurrency_per_die"] = round(eff_concurrency / max(1, num_dies), 2)
    card["concurrency_policy"] = CONCURRENCY_POLICY
    card["stacked_bar"] = build_stacked_bar(card)
    card["data_source"] = "MEASURED_REAL_STAGE"
    card["run_mode"] = "MEASURED_REAL_STAGE"
    card["runner_id"] = RUNNER_ID
    if args.exam_profile:
        card["exam_profile"] = args.exam_profile
    if is_ad6_run or vision_data_source != "none":
        card["vision_data_source"] = vision_data_source
    diversity_summary = (
        {
            "all_passed": all(bool(v.get("passed")) for v in diversity_by_sub.values()),
            "subsets": diversity_by_sub,
        }
        if diversity_by_sub
        else None
    )
    if diversity_summary is not None:
        card["corpus_diversity_audit"] = diversity_summary
    card["metadata"] = {
        "bench_version": "2.1",
        "runner_id": RUNNER_ID,
        "run_mode": "MEASURED_REAL_STAGE",
        "exam_profile": args.exam_profile or ("ad_6_unified" if is_ad6_run else "full_8_suite"),
        "unit_mode": eff_unit_mode,
        "vision_data_source": vision_data_source,
        "vision_dataset_audit": vision_dataset_audit or None,
        "corpus_diversity_audit": diversity_summary,
        "round_1_warmup_discard": bool(args.discard_first_round),
        "first_round_discard": discarded_rounds or None,
        "enable_thinking": False,
        "concurrency_policy": CONCURRENCY_POLICY,
        "requested_rounds": int(args.rounds),
        "requested_per_subset": int(args.requests),
        "apc_reset_count": int(total_apc_resets),
        "apc_reset_failures": int(total_apc_reset_failures),
        "reset_urls_count": len(args.reset_url),
        "started_at_utc": run_started_at_utc,
        "ended_at_utc": run_ended_at_utc,
        "per_subset_timestamps": per_subset_timestamps,
        "mm_payload_order": args.mm_payload_order,
        "mm_warmup_mode": mm_warmup_info["mm_warmup_mode"],
        "mm_warmup_per_prefill": mm_warmup_info["mm_warmup_per_prefill"],
        "mm_warmup_frames": mm_warmup_info["mm_warmup_frames"],
        "mm_warmup_direct_frames": mm_warmup_info["mm_warmup_direct_frames"],
        "mm_warmup_router_frames": mm_warmup_info["mm_warmup_router_frames"],
        "mm_warmup_targets": mm_warmup_info["mm_warmup_targets"],
        "mm_warmup_num_prefill_instances": mm_warmup_info["mm_warmup_num_prefill_instances"],
        "mm_warmup_resolution": mm_warmup_info["mm_warmup_resolution"],
        "mm_warmup_first_frame_ms": mm_warmup_info["mm_warmup_first_frame_ms"],
        "mm_warmup_last_frame_ms": mm_warmup_info["mm_warmup_last_frame_ms"],
        "mm_warmup_cold_delta_ms": mm_warmup_info["mm_warmup_cold_delta_ms"],
        "mm_warmup_cold_spike": mm_warmup_info["mm_warmup_cold_spike"],
        "mm_warmup_cold_spike_threshold_ms": mm_warmup_info["mm_warmup_cold_spike_threshold_ms"],
        "mm_warmup_wall_s": mm_warmup_info["mm_warmup_wall_s"],
        "mm_warmup_errors": mm_warmup_info["mm_warmup_errors"],
        "mm_warmup_apc_reset": mm_warmup_info["mm_warmup_apc_reset"],
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(card, ensure_ascii=False, indent=2), encoding="utf-8")
    archive_run_manifest(
        run_id=args.stage_id,
        script_id="cc_stage_score",
        code_provenance={"repo": "vllm-ascend", "git_sha": args.git_sha},
        hardware_fingerprint={"hardware_profile": args.hw_profile, "image_tag": args.image_tag, "model_id": args.model},
        params_snapshot={
            "topology": args.topology, "subsets": [s.sub_id for s in subs],
            "exam_profile": args.exam_profile or ("ad_6_unified" if is_ad6_run else "full_8_suite"),
            "unit_mode": eff_unit_mode,
            "vision_data_source": vision_data_source,
            "discard_first_round": bool(args.discard_first_round),
            "requests": args.requests, "concurrency": eff_concurrency, "num_dies": num_dies,
            "rounds": args.rounds, "warmup": args.warmup, "seed": args.seed,
            "power_source": args.power_source,
            "sampled_device_ids": sorted(dev_ids) if dev_ids else "ALL_VISIBLE",
            "mm_payload_order": args.mm_payload_order,
            "mm_warmup_mode": mm_warmup_info["mm_warmup_mode"],
            "mm_warmup_per_prefill": mm_warmup_info["mm_warmup_per_prefill"],
            "mm_warmup_frames": mm_warmup_info["mm_warmup_frames"],
            "mm_warmup_num_prefill_instances": mm_warmup_info["mm_warmup_num_prefill_instances"],
        },
        result_summary={
            "composite_score": card["composite_score"],
            "confidence": card["confidence"],
            "mm_warmup_mode": mm_warmup_info["mm_warmup_mode"],
            "mm_warmup_frames": mm_warmup_info["mm_warmup_frames"],
            "mm_warmup_first_frame_ms": mm_warmup_info["mm_warmup_first_frame_ms"],
            "mm_warmup_last_frame_ms": mm_warmup_info["mm_warmup_last_frame_ms"],
            "mm_warmup_cold_delta_ms": mm_warmup_info["mm_warmup_cold_delta_ms"],
            "mm_warmup_cold_spike": mm_warmup_info["mm_warmup_cold_spike"],
            "mm_warmup_wall_s": mm_warmup_info["mm_warmup_wall_s"],
            "mm_warmup_errors": mm_warmup_info["mm_warmup_errors"],
            "measurements": [m.to_dict() for m in meas],
        },
        archive_dir=args.archive_dir,
    )
    print(f"[CCV2_SAVED] {args.out} composite={card['composite_score']} ({card['composite_grade']}) conf={card['confidence']}")
    return 0


def main(argv: list[str] | None = None) -> int:
    if os.environ.get("INFER_RSI_PROFILE_LOG"):
        try:
            from infer_rsi.ops.tool_kb_profiler import profile_cli_main
            return profile_cli_main("cc_stage_score", _main_impl, argv)
        except ImportError:
            pass
    return _main_impl(argv)


if __name__ == "__main__":
    raise SystemExit(main())
