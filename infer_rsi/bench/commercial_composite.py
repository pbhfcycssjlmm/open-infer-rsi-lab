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
import concurrent.futures
import json
import math
import random
import time
from typing import Any
import urllib.request

DATASET_ID = "cc_bench_v1"
DEFAULT_SEED = 20261224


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
) -> list[CompositeRequest]:
    """Generate a deterministic 4-slice CC-Bench v1 workload stream."""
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
            )
        )
        rid += 1
    for idx in range(counts[2]):
        turn = (idx % 4) + 1
        has_img = (idx % 3) == 0
        vision_note = "[FRAME:front_cam_720p_lossless] " if has_img else ""
        reqs.append(
            CompositeRequest(
                req_id=rid,
                slice_id="slice_c_smart_cockpit",
                prompt=cockpit_sys + f"\n[Session-{idx // 4} Turn-{turn}] {vision_note}Report lane hazard & route.",
                max_tokens=160,
                shared_prefix_key="cockpit:sys4k",
                has_vision_frame=has_img,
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
            )
        )
        rid += 1

    # Deterministic interleave so A/B/C/D run simultaneously as one commercial mix.
    rng.shuffle(reqs)
    return reqs


def _percentile(vals: list[float], q: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    return s[min(len(s) - 1, int(math.floor(len(s) * q)))]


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
            "ttft_p95_ms": round(_percentile([o.ttft_ms for o in ok_obs], 0.95), 2),
            "tpot_p95_ms": round(_percentile([o.tpot_ms for o in ok_obs if o.output_tokens > 1], 0.95), 2),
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
        "ttft_p95_ms": round(_percentile([o.ttft_ms for o in all_ok], 0.95), 2),
        "tpot_p95_ms": round(_percentile([o.tpot_ms for o in all_ok if o.output_tokens > 1], 0.95), 2),
        "per_slice": per_slice,
    }


def validate_apples_to_apples(points: list[EvolutionPoint]) -> dict[str, Any]:
    """Verify every stage in a hardware ladder shares identical image, model, topology, and dataset."""
    if not points:
        return {"ok": False, "errors": ["empty evolution ladder"]}
    ref = points[0]
    errs: list[str] = []
    for p in points:
        if p.dataset_id != DATASET_ID:
            errs.append(f"{p.stage_id}: dataset_id={p.dataset_id!r} != {DATASET_ID!r}")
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


def _send_stream(base_url: str, model: str, req: CompositeRequest, timeout_s: float = 180.0) -> RequestObservation:
    t0 = time.perf_counter()
    first_t = None
    out_toks = 0
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": req.prompt}],
        "max_tokens": req.max_tokens,
        "temperature": 0.0,
        "stream": True,
        "stream_options": {"include_usage": True},
        "chat_template_kwargs": {"enable_thinking": False},
    }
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
) -> dict[str, Any]:
    """Execute live CC-Bench v1 traffic at a target concurrency against an OpenAI-compatible endpoint."""
    reqs = build_composite_dataset(total_requests=total_requests, seed=seed)
    t0 = time.perf_counter()
    obs: list[RequestObservation] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as pool:
        futs = [pool.submit(_send_stream, base_url, model, r) for r in reqs]
        for fut in concurrent.futures.as_completed(futs):
            obs.append(fut.result())
    dur = time.perf_counter() - t0
    summary = evaluate_goodput(obs, duration_s=dur, avg_power_w=avg_power_w)
    summary["concurrency"] = concurrency
    summary["seed"] = seed
    return summary
