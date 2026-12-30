# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unified Commercial Composite Benchmark (CC-Bench v1) for Apples-to-Apples Evolution.

Unifies general cloud serving and smart-cockpit / autonomous-driving interactive
workloads into ONE deterministic 4-slice composite traffic stream so that:
  - Figure 1 (Evolution Frontier + rejected/rolled-back anchors) and
  - Figure 2 (Effective Goodput vs Ideal 100% SLA line)
are measured strictly apples-to-apples under ONE frozen image, ONE hardware
profile (Atlas A5 default, Atlas A3 toggle, or NVIDIA H800), ONE model, and ONE
composite dataset.

4 Canonical Slices (sum of weights = 1.00):
  - Slice A (30%): Code/Agent long-context Zipf-32 prefix reuse (8K-16K in / 256 out;
                   SLA: TTFT <= 1500 ms, TPOT <= 50 ms)
  - Slice B (30%): High-concurrency general online chat (1K-4K in / 256 out;
                   SLA: TTFT <= 800 ms, TPOT <= 35 ms)
  - Slice C (25%): Smart-cockpit multi-turn + lossless vision (4K shared system
                   prompt + multi-turn + optional image frame; strict SLA:
                   TTFT <= 800 ms, TPOT <= 25 ms)
  - Slice D (15%): Tidal burst + live fault injection (Prefill surge -> Decode
                   wave -> optional conditional leave; SLA: errors == 0,
                   TTFT <= 1500 ms, TPOT <= 50 ms)
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
import base64
import concurrent.futures
import json
import math
import os
import random
import struct
import threading
import time
from typing import Any, Callable
import urllib.error
import urllib.request
import zlib

from infer_rsi.bench._common import percentile as _percentile

DATASET_ID = "cc_bench_v1.1"
LEGACY_DATASET_IDS = frozenset({"cc_bench_v1", "cc_bench_v1.1"})
DEFAULT_SEED = 20261224
_PNG_CACHE: dict[tuple[int, int, int], str] = {}


def make_deterministic_png_data_uri(
    *,
    width: int = 320,
    height: int = 180,
    frame_idx: int = 0,
) -> str:
    """Generate a deterministic RGB PNG data URI using pure stdlib (no Pillow).

    Renders high-contrast lane/horizon stripes and deterministic target boxes so
    multimodal Vision Encoders + M-RoPE execute on real pixel tensors without
    external image files or non-deterministic downloads.
    """
    key = (width, height, frame_idx % 8)
    cached = _PNG_CACHE.get(key)
    if cached is not None:
        return cached

    def _chunk(tag: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(tag + data) & 0xFFFFFFFF
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", crc)

    raw_rows = bytearray()
    shift = (frame_idx % 8) * 11
    horizon = height // 3
    for y in range(height):
        raw_rows.append(0)  # PNG filter type 0 (None)
        if y < horizon:
            r, g, b = (28 + (y * 2) % 60, 48 + shift, 96 + (y % 40))
            raw_rows.extend(bytes((r, g, b)) * width)
        else:
            row = bytearray(width * 3)
            road_v = 40 + ((y - horizon) * 35) // max(1, height - horizon)
            lane_l = max(8, width // 2 - (y - horizon))
            lane_r = min(width - 8, width // 2 + (y - horizon))
            box_x = (width // 4 + shift * 4) % max(16, width - 32)
            in_box_y = horizon + 12 <= y <= horizon + 44
            for x in range(width):
                off = x * 3
                if abs(x - lane_l) <= 2 or abs(x - lane_r) <= 2:
                    row[off : off + 3] = b"\xf0\xd0\x20"
                elif in_box_y and box_x <= x <= box_x + 28:
                    row[off : off + 3] = b"\xdc\x30\x30"
                else:
                    row[off : off + 3] = bytes((road_v, road_v, min(255, road_v + 8)))
            raw_rows.extend(row)

    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    png = (
        b"\x89PNG\r\n\x1a\n"
        + _chunk(b"IHDR", ihdr)
        + _chunk(b"IDAT", zlib.compress(bytes(raw_rows), level=6))
        + _chunk(b"IEND", b"")
    )
    uri = "data:image/png;base64," + base64.b64encode(png).decode("ascii")
    _PNG_CACHE[key] = uri
    return uri


@dataclass(frozen=True)
class SliceSLA:
    slice_id: str
    name_zh: str
    weight: float
    ttft_ms_max: float
    tpot_ms_max: float
    zero_error_required: bool = True
    target_input_tokens: tuple[int, int] = (1024, 4096)
    target_output_tokens: int = 256


CANONICAL_SLICES: tuple[SliceSLA, ...] = (
    SliceSLA(
        slice_id="slice_a_code_agent",
        name_zh="代码/Agent 长上下文前缀复用",
        weight=0.30,
        ttft_ms_max=1500.0,
        tpot_ms_max=50.0,
        target_input_tokens=(8192, 16384),
        target_output_tokens=256,
    ),
    SliceSLA(
        slice_id="slice_b_online_chat",
        name_zh="通用高并发在线对话",
        weight=0.30,
        ttft_ms_max=800.0,
        tpot_ms_max=35.0,
        target_input_tokens=(1024, 4096),
        target_output_tokens=256,
    ),
    SliceSLA(
        slice_id="slice_c_smart_cockpit",
        name_zh="智能座舱多轮 + 视觉低时延交互",
        weight=0.25,
        ttft_ms_max=800.0,
        tpot_ms_max=25.0,
        target_input_tokens=(3584, 4608),
        target_output_tokens=160,
    ),
    SliceSLA(
        slice_id="slice_d_tidal_fault",
        name_zh="潮汐峰谷相变与在线故障自愈",
        weight=0.15,
        ttft_ms_max=1500.0,
        tpot_ms_max=50.0,
        target_input_tokens=(2048, 10240),
        target_output_tokens=192,
    ),
)

SLICE_BY_ID: dict[str, SliceSLA] = {s.slice_id: s for s in CANONICAL_SLICES}


@dataclass(frozen=True)
class CompositeRequest:
    req_id: int
    slice_id: str
    prompt: str
    max_tokens: int
    shared_prefix_key: str
    has_vision_frame: bool = False
    vision_frame_idx: int = 0
    priority: int | None = None
    vision_image_uris: tuple[str, ...] = ()
    vision_frame_refs: tuple[tuple[str, str, str, int], ...] = ()
    ttft_sla_ms_override: float | None = None
    tpot_sla_ms_override: float | None = None
    request_tier: str = ""


@dataclass(frozen=True)
class RequestObservation:
    req_id: int
    slice_id: str
    ok: bool
    ttft_ms: float
    tpot_ms: float
    latency_ms: float
    output_tokens: int
    error: str = ""


@dataclass(frozen=True)
class EvolutionPoint:
    stage_id: str
    label_zh: str
    hardware_profile: str  # "atlas_a5" | "atlas_a3" | "nvidia_h800"
    image_tag: str
    model_id: str
    topology: str
    dataset_id: str
    offered_qps: float
    effective_goodput_qps: float
    sla_pass_rate: float
    tok_per_mw: float
    ttft_p95_ms: float
    tpot_p95_ms: float
    errors: int = 0
    is_rejected_or_rollback: bool = False
    note: str = ""
    per_slice_pass_rate: dict[str, float] = field(default_factory=dict)


def _zipf_rank(rng: random.Random, n: int, alpha: float = 1.07) -> int:
    weights = [1.0 / ((i + 1) ** alpha) for i in range(n)]
    total = sum(weights)
    pick = rng.random() * total
    acc = 0.0
    for idx, w in enumerate(weights):
        acc += w
        if acc >= pick:
            return idx
    return n - 1


def _make_filler_block(tag: str, approx_tokens: int) -> str:
    unit = f"[{tag}] Deterministic inference workload context segment for KV prefix fidelity and scheduler stress.\n"
    reps = max(1, approx_tokens // 16)
    return "".join(f"{i:04d} {unit}" for i in range(reps))


def build_composite_dataset(
    total_requests: int = 200,
    *,
    seed: int = DEFAULT_SEED,
    scale_tokens: float = 1.0,
    enable_slice_priority: bool = False,
) -> list[CompositeRequest]:
    """Generate a deterministic 4-slice CC-Bench v1.1 workload stream."""
    if total_requests <= 0:
        raise ValueError("total_requests must be positive")
    rng = random.Random(seed)
    counts = [int(round(total_requests * s.weight)) for s in CANONICAL_SLICES]
    counts[-1] += total_requests - sum(counts)

    zipf_prefixes = [
        _make_filler_block(f"REPO-{k:02d}", max(64, int(9216 * scale_tokens))) for k in range(32)
    ]
    cockpit_sys = _make_filler_block("COCKPIT-SYS", max(64, int(3840 * scale_tokens)))
    tidal_burst = _make_filler_block("TIDAL-BURST", max(64, int(8192 * scale_tokens)))

    reqs: list[CompositeRequest] = []
    rid = 0
    for idx in range(counts[0]):
        rank = _zipf_rank(rng, 32)
        reqs.append(
            CompositeRequest(
                req_id=rid,
                slice_id="slice_a_code_agent",
                prompt=zipf_prefixes[rank] + f"\n[Task-{idx}] Audit the scheduling diff and emit a concise patch.",
                max_tokens=256,
                shared_prefix_key=f"zipf32:{rank:02d}",
                priority=0 if enable_slice_priority else None,
            )
        )
        rid += 1
    for idx in range(counts[1]):
        toks = max(64, int(rng.randint(1024, 3072) * scale_tokens))
        reqs.append(
            CompositeRequest(
                req_id=rid,
                slice_id="slice_b_online_chat",
                prompt=_make_filler_block(f"CHAT-{idx:04d}", toks) + "\nSummarize the core trade-offs in 4 bullets.",
                max_tokens=256,
                shared_prefix_key=f"chat:{idx:04d}",
                priority=-10 if enable_slice_priority else None,
            )
        )
        rid += 1
    for idx in range(counts[2]):
        turn = (idx % 4) + 1
        has_img = (idx % 3) == 0
        vision_note = "[FRAME:front_cam_lossless] " if has_img else ""
        reqs.append(
            CompositeRequest(
                req_id=rid,
                slice_id="slice_c_smart_cockpit",
                prompt=cockpit_sys + f"\n[Session-{idx // 4} Turn-{turn}] {vision_note}Report lane hazard & route.",
                max_tokens=160,
                shared_prefix_key="cockpit:sys4k",
                has_vision_frame=has_img,
                vision_frame_idx=idx,
                priority=-20 if enable_slice_priority else None,
            )
        )
        rid += 1
    for idx in range(counts[3]):
        is_surge = idx < max(1, counts[3] // 2)
        body = tidal_burst if is_surge else _make_filler_block(f"TIDAL-D-{idx:03d}", max(64, int(2048 * scale_tokens)))
        reqs.append(
            CompositeRequest(
                req_id=rid,
                slice_id="slice_d_tidal_fault",
                prompt=body + f"\n[Tidal-{'P' if is_surge else 'D'}-{idx}] Provide deterministic status response.",
                max_tokens=192,
                shared_prefix_key="tidal:surge" if is_surge else f"tidal:d:{idx:03d}",
                priority=0 if enable_slice_priority else None,
            )
        )
        rid += 1

    # Deterministic interleave so A/B/C/D run simultaneously as one commercial mix.
    rng.shuffle(reqs)
    return reqs


def evaluate_goodput(
    observations: list[RequestObservation],
    *,
    duration_s: float,
    avg_power_w: float = 0.0,
) -> dict[str, Any]:
    """Compute unified Effective Goodput (SLA-passing QPS) and per-slice breakdown."""
    dur = max(float(duration_s), 1e-6)
    total = len(observations)
    errors = sum(1 for o in observations if not o.ok)
    passed_total = 0
    out_tokens_total = 0
    per_slice: dict[str, dict[str, Any]] = {}

    for sl in CANONICAL_SLICES:
        obs = [o for o in observations if o.slice_id == sl.slice_id]
        ok_obs = [o for o in obs if o.ok]
        sla_ok = [
            o for o in ok_obs if o.ttft_ms <= sl.ttft_ms_max and (o.tpot_ms <= sl.tpot_ms_max or o.output_tokens <= 1)
        ]
        passed_total += len(sla_ok)
        out_tokens_total += sum(o.output_tokens for o in ok_obs)
        per_slice[sl.slice_id] = {
            "count": len(obs),
            "errors": len(obs) - len(ok_obs),
            "sla_passed": len(sla_ok),
            "sla_pass_rate": round(len(sla_ok) / max(len(obs), 1), 4),
            "ttft_p95_ms": round(_percentile([o.ttft_ms for o in ok_obs], 0.95) or 0.0, 2),
            "tpot_p95_ms": round(_percentile([o.tpot_ms for o in ok_obs if o.output_tokens > 1], 0.95) or 0.0, 2),
        }

    offered_qps = total / dur
    effective_goodput_qps = passed_total / dur
    out_tok_s = out_tokens_total / dur
    tok_per_mw = (out_tok_s / (avg_power_w / 1e6)) if avg_power_w > 0 else 0.0
    all_ok = [o for o in observations if o.ok]
    return {
        "dataset_id": DATASET_ID,
        "total_requests": total,
        "errors": errors,
        "duration_s": round(dur, 3),
        "offered_qps": round(offered_qps, 3),
        "ideal_100pct_qps": round(offered_qps, 3),
        "effective_goodput_qps": round(effective_goodput_qps, 3),
        "sla_pass_rate": round(passed_total / max(total, 1), 4),
        "out_tok_s": round(out_tok_s, 2),
        "tok_per_mw": round(tok_per_mw, 1),
        "ttft_p95_ms": round(_percentile([o.ttft_ms for o in all_ok], 0.95) or 0.0, 2),
        "tpot_p95_ms": round(_percentile([o.tpot_ms for o in all_ok if o.output_tokens > 1], 0.95) or 0.0, 2),
        "per_slice": per_slice,
    }


def validate_apples_to_apples(points: list[EvolutionPoint]) -> dict[str, Any]:
    """Verify every stage in a hardware ladder shares identical image, model, topology, and dataset."""
    if not points:
        return {"ok": False, "errors": ["empty evolution ladder"]}
    ref = points[0]
    errs: list[str] = []
    for p in points:
        if p.dataset_id not in LEGACY_DATASET_IDS:
            errs.append(f"{p.stage_id}: dataset_id={p.dataset_id!r} not in {sorted(LEGACY_DATASET_IDS)!r}")
        elif p.dataset_id != ref.dataset_id:
            errs.append(f"{p.stage_id}: dataset_id={p.dataset_id!r} != {ref.dataset_id!r}")
        for attr in ("hardware_profile", "image_tag", "model_id", "topology"):
            if getattr(p, attr) != getattr(ref, attr):
                errs.append(f"{p.stage_id}: {attr}={getattr(p, attr)!r} != {getattr(ref, attr)!r}")
    return {
        "ok": len(errs) == 0,
        "hardware_profile": ref.hardware_profile,
        "image_tag": ref.image_tag,
        "model_id": ref.model_id,
        "topology": ref.topology,
        "stage_count": len(points),
        "errors": errs,
    }


def aggregate_cluster_power_w(
    node_power_samples: dict[str, list[float]],
    *,
    min_nodes: int = 1,
) -> dict[str, Any]:
    """Sum measured per-node mean power (W) across all active cluster nodes without single-node *N approximation."""
    per_node: dict[str, float] = {}
    for node_id, samples in sorted(node_power_samples.items()):
        valid = [float(w) for w in samples if w > 0]
        if valid:
            per_node[node_id] = round(sum(valid) / len(valid), 1)
    total_w = round(sum(per_node.values()), 1)
    return {
        "total_power_w": total_w,
        "node_count": len(per_node),
        "per_node_avg_w": per_node,
        "all_nodes_measured": len(per_node) >= max(1, min_nodes),
    }


def _is_reset_response_ok(status: int, raw_body: bytes) -> tuple[bool, str]:
    """Validate `/reset_prefix_cache` HTTP status and optional JSON ok/failed fields."""
    if status != 200:
        return False, f"http_{status}"
    text = raw_body.decode("utf-8", errors="replace").strip()
    if not text:
        return True, ""
    try:
        parsed = json.loads(text)
    except Exception:
        return True, ""
    if isinstance(parsed, dict):
        if "ok" in parsed and not bool(parsed["ok"]):
            return False, f"json_ok_false:{text[:120]}"
        if "failed" in parsed:
            fv = parsed["failed"]
            if (isinstance(fv, int) and fv > 0) or (isinstance(fv, list) and len(fv) > 0):
                return False, f"json_failed:{fv}"
    return True, ""


def reset_prefix_cache_detailed(base_urls: list[str], timeout_s: float = 15.0) -> dict[str, dict[str, Any]]:
    """Reset vLLM prefix cache on every endpoint, strictly verifying HTTP 200 + JSON payload."""
    details: dict[str, dict[str, Any]] = {}
    for url in base_urls:
        clean = url.rstrip("/")
        ep = clean if clean.endswith("/reset_prefix_cache") else f"{clean}/reset_prefix_cache"
        try:
            req = urllib.request.Request(
                ep,
                data=b"{}",
                method="POST",
                headers={"Content-Type": "application/json"},
            )
            with urllib.request.urlopen(req, timeout=timeout_s) as resp:
                status = int(getattr(resp, "status", 200))
                raw_body = resp.read(2048)
                ok, reason = _is_reset_response_ok(status, raw_body)
                details[url] = {"ok": ok, "status": status, "error": reason}
        except urllib.error.HTTPError as exc:
            details[url] = {"ok": False, "status": int(exc.code), "error": f"http_{exc.code}"}
        except Exception as exc:
            details[url] = {"ok": False, "status": 0, "error": str(exc)[:160]}
    return details


def reset_prefix_cache(base_urls: list[str], timeout_s: float = 15.0) -> dict[str, bool]:
    """Reset vLLM prefix cache on every engine endpoint between multi-arm A/B runs."""
    details = reset_prefix_cache_detailed(base_urls, timeout_s=timeout_s)
    return {url: bool(info["ok"]) for url, info in details.items()}


def _build_chat_payload(
    model: str,
    req: CompositeRequest,
    *,
    vision_width: int = 320,
    vision_height: int = 180,
) -> dict[str, Any]:
    if req.has_vision_frame:
        uri = make_deterministic_png_data_uri(width=vision_width, height=vision_height, frame_idx=req.vision_frame_idx)
        content: Any = [
            {"type": "image_url", "image_url": {"url": uri}},
            {"type": "text", "text": req.prompt},
        ]
    else:
        content = req.prompt
    payload: dict[str, Any] = {
        "model": model,
        "messages": [{"role": "user", "content": content}],
        "max_tokens": req.max_tokens,
        "temperature": 0.0,
        "stream": True,
        "stream_options": {"include_usage": True},
        "chat_template_kwargs": {"enable_thinking": False},
    }
    if req.priority is not None:
        payload["priority"] = req.priority
    return payload


def _send_stream(
    base_url: str,
    model: str,
    req: CompositeRequest,
    timeout_s: float = 180.0,
    *,
    vision_width: int = 320,
    vision_height: int = 180,
) -> RequestObservation:
    t0 = time.perf_counter()
    first_t = None
    out_toks = 0
    payload = _build_chat_payload(
        model,
        req,
        vision_width=vision_width,
        vision_height=vision_height,
    )
    try:
        http_req = urllib.request.Request(
            f"{base_url.rstrip('/')}/v1/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(http_req, timeout=timeout_s) as resp:
            for raw in resp:
                line = raw.decode("utf-8", "ignore").strip()
                if not line.startswith("data: "):
                    continue
                body = line[6:]
                if body == "[DONE]":
                    break
                obj = json.loads(body)
                if first_t is None and obj.get("choices"):
                    delta = obj["choices"][0].get("delta", {})
                    if delta.get("content") or delta.get("reasoning_content"):
                        first_t = time.perf_counter()
                if obj.get("usage") and obj["usage"].get("completion_tokens"):
                    out_toks = int(obj["usage"]["completion_tokens"])
        t1 = time.perf_counter()
        ttft = (first_t - t0) * 1000.0 if first_t else (t1 - t0) * 1000.0
        tpot = ((t1 - first_t) * 1000.0 / max(out_toks - 1, 1)) if first_t and out_toks > 1 else 0.0
        return RequestObservation(req.req_id, req.slice_id, True, ttft, tpot, (t1 - t0) * 1000.0, out_toks)
    except Exception as exc:
        t1 = time.perf_counter()
        return RequestObservation(req.req_id, req.slice_id, False, 0.0, 0.0, (t1 - t0) * 1000.0, 0, str(exc)[:160])


def run_cc_bench_v1(
    base_url: str,
    model: str,
    *,
    concurrency: int = 64,
    total_requests: int = 200,
    avg_power_w: float = 0.0,
    seed: int = DEFAULT_SEED,
    vision_width: int = 320,
    vision_height: int = 180,
    arrival_rate_qps: float | None = None,
    fault_hook: Callable[[], dict[str, Any]] | None = None,
    fault_trigger_fraction: float = 0.5,
    enable_slice_priority: bool = False,
    reset_urls: list[str] | None = None,
) -> dict[str, Any]:
    """Execute live CC-Bench v1.1 traffic (open-loop Poisson or closed-loop) with mandatory PNG vision & optional fault hook."""
    cache_reset = reset_prefix_cache(reset_urls) if reset_urls else {}
    reqs = build_composite_dataset(
        total_requests=total_requests,
        seed=seed,
        enable_slice_priority=enable_slice_priority,
    )
    rng = random.Random(seed + 1337)
    fault_event: dict[str, Any] = {"triggered": False}
    trigger_idx = max(1, int(len(reqs) * fault_trigger_fraction))
    fault_lock = threading.Lock()
    sem = threading.Semaphore(max(1, concurrency))
    completed = 0

    def _run_one(r: CompositeRequest) -> RequestObservation:
        nonlocal completed
        try:
            obs_item = _send_stream(
                base_url,
                model,
                r,
                vision_width=vision_width,
                vision_height=vision_height,
            )
        finally:
            sem.release()
        if fault_hook is not None:
            fire = False
            with fault_lock:
                completed += 1
                if completed == trigger_idx and not fault_event["triggered"]:
                    fault_event["triggered"] = True
                    fire = True
            if fire:
                ft0 = time.perf_counter()
                try:
                    res = fault_hook()
                    fault_event.update({"ok": True, "elapsed_ms": round((time.perf_counter() - ft0) * 1000.0, 2), "result": res})
                except Exception as exc:
                    fault_event.update({"ok": False, "elapsed_ms": round((time.perf_counter() - ft0) * 1000.0, 2), "error": str(exc)[:160]})
        return obs_item

    t0 = time.perf_counter()
    obs: list[RequestObservation] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, concurrency)) as pool:
        futs: list[concurrent.futures.Future[RequestObservation]] = []
        next_t = t0
        for r in reqs:
            if arrival_rate_qps is not None and arrival_rate_qps > 0:
                next_t += rng.expovariate(arrival_rate_qps)
                wait_s = next_t - time.perf_counter()
                if wait_s > 0:
                    time.sleep(wait_s)
            sem.acquire()
            futs.append(pool.submit(_run_one, r))
        for fut in concurrent.futures.as_completed(futs):
            obs.append(fut.result())
    dur = time.perf_counter() - t0
    summary = evaluate_goodput(obs, duration_s=dur, avg_power_w=avg_power_w)
    summary["concurrency"] = concurrency
    summary["seed"] = seed
    summary["arrival_mode"] = "poisson_open_loop" if (arrival_rate_qps and arrival_rate_qps > 0) else "closed_loop"
    summary["arrival_rate_qps"] = arrival_rate_qps
    summary["vision_requests"] = sum(1 for r in reqs if r.has_vision_frame)
    summary["enable_slice_priority"] = enable_slice_priority
    summary["cache_reset"] = cache_reset
    summary["fault_event"] = fault_event
    return summary


def make_routeserver_rebind_hook(
    admin_base_url: str,
    *,
    instance_name: str,
    ip: str,
    port: int,
    from_role: str = "decode",
    to_role: str = "prefill",
    drain_timeout_ms: int = 5000,
    timeout_s: float = 15.0,
) -> Callable[[], dict[str, Any]]:
    """Build a fault_hook calling RouteServer POST /cluster/instance/rebind-role."""
    payload = {
        "instance_name": instance_name,
        "ip": ip,
        "port": int(port),
        "from_role": from_role,
        "to_role": to_role,
        "drain_timeout_ms": int(drain_timeout_ms),
    }

    def _hook() -> dict[str, Any]:
        req = urllib.request.Request(
            f"{admin_base_url.rstrip('/')}/cluster/instance/rebind-role",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            body = resp.read().decode("utf-8", errors="replace")
            return {"status": resp.status, "payload": payload, "body": body[:200]}

    return _hook


def _main_impl(argv: list[str] | None = None) -> int:
    import argparse

    p = argparse.ArgumentParser(description="Run Unified Commercial Composite Benchmark (CC-Bench v1.1)")
    p.add_argument("--base-url", required=True)
    p.add_argument("--model", default="qwen4-35b-a3b")
    p.add_argument("--concurrency", type=int, default=64)
    p.add_argument("--total-requests", type=int, default=200)
    p.add_argument("--seed", type=int, default=DEFAULT_SEED)
    p.add_argument("--arrival-rate-qps", type=float, default=None)
    p.add_argument("--enable-slice-priority", action="store_true")
    p.add_argument("--reset-url", action="append", default=[])
    p.add_argument("--rebind-admin-url", default="", help="Optional RouteServer admin URL for mid-run rebind-role")
    p.add_argument("--rebind-instance", default="")
    p.add_argument("--rebind-ip", default="127.0.0.1")
    p.add_argument("--rebind-port", type=int, default=0)
    p.add_argument("--rebind-from-role", default="decode")
    p.add_argument("--rebind-to-role", default="prefill")
    p.add_argument("--rebind-drain-ms", type=int, default=5000)
    p.add_argument("--output-json", default="")
    args = p.parse_args(argv)
    hook = None
    if args.rebind_admin_url and args.rebind_instance and args.rebind_port > 0:
        hook = make_routeserver_rebind_hook(
            args.rebind_admin_url,
            instance_name=args.rebind_instance,
            ip=args.rebind_ip,
            port=args.rebind_port,
            from_role=args.rebind_from_role,
            to_role=args.rebind_to_role,
            drain_timeout_ms=args.rebind_drain_ms,
        )
    res = run_cc_bench_v1(
        args.base_url,
        args.model,
        concurrency=args.concurrency,
        total_requests=args.total_requests,
        seed=args.seed,
        arrival_rate_qps=args.arrival_rate_qps,
        fault_hook=hook,
        enable_slice_priority=args.enable_slice_priority,
        reset_urls=args.reset_url or None,
    )
    txt = json.dumps(res, indent=2, ensure_ascii=False)
    if args.output_json:
        with open(args.output_json, "w", encoding="utf-8") as fh:
            fh.write(txt + "\n")
    print(txt)
    return 0


def main(argv: list[str] | None = None) -> int:
    if os.environ.get("INFER_RSI_PROFILE_LOG"):
        try:
            from infer_rsi.ops.tool_kb_profiler import profile_cli_main
            return profile_cli_main("cc_bench_v1_1", _main_impl, argv)
        except ImportError:
            pass
    return _main_impl(argv)


if __name__ == "__main__":
    raise SystemExit(main())
