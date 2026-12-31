# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Best-of-breed load-generator adapters (`vllm bench serve`, `aiperf`, builtin patch layer).

Routing philosophy: use whichever community engine is strongest for each workload class,
and fall back to the built-in Keep-Alive open-loop window runner when an external tool is
absent OR lacks a capability (tiered per-request SLAs, multi-phase tidal windows, inline
CJK/AST semantic grading):
  - ``multimodal_custom`` -> ``vllm`` (`custom_image` + client-side base64 pre-encoding)
  - ``trace_replay`` / ``multiturn_session`` / ``ramp_curve`` -> ``aiperf`` (`mooncake_trace`
    + `X-Session-Affinity` + smooth ramp) -> ``vllm`` (`timed_trace`) -> ``builtin``
  - ``open_loop_poisson`` -> ``vllm`` (`--request-rate` + `--burstiness`) -> ``aiperf`` -> ``builtin``
  - ``tiered_hol`` / ``tidal_elastic`` / ``semantic_fc_ast`` -> ``builtin`` patch layer
"""
from __future__ import annotations

import concurrent.futures
import json
import random
import shutil
import threading
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable

from infer_rsi.bench._common import percentile_or_zero
from infer_rsi.bench.http_client import stream_openai_chat
from infer_rsi.bench.proofs import audit_output_quality, is_degenerate_output


@dataclass
class BenchRequestSpec:
    """Canonical engine-agnostic request item shared across vLLM, AIPerf, and builtin runners."""

    req_id: int
    prompt: str = ""
    messages: list[dict[str, Any]] | None = None
    vision_paths: list[str] = field(default_factory=list)
    vision_uris: list[str] = field(default_factory=list)
    max_tokens: int = 128
    ignore_eos: bool = False
    timestamp_ms: float | None = None
    session_id: str = ""
    request_tier: str = "default"
    ttft_sla_ms: float = 2000.0
    tpot_sla_ms: float = 50.0
    itl_sla_ms: float = 120.0
    expected_tool_call: dict[str, Any] | None = None
    hash_ids: list[int] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def detect_available_engines() -> dict[str, bool]:
    """Probe installed external benchmark engines without adding Python dependencies."""
    return {
        "vllm": shutil.which("vllm") is not None,
        "aiperf": shutil.which("aiperf") is not None,
        "builtin": True,
    }


def select_best_engine(
    workload_kind: str,
    available: dict[str, bool] | None = None,
    *,
    preferred: str = "auto",
) -> tuple[str, str]:
    """Choose the strongest engine for `workload_kind` and explain the decision."""
    avail = available if available is not None else detect_available_engines()
    pref = (preferred or "auto").strip().lower()
    if pref != "auto":
        if pref == "builtin":
            return "builtin", "explicitly requested builtin Keep-Alive open-loop runner"
        if avail.get(pref):
            return pref, f"explicitly requested {pref}"
        return "builtin", f"requested {pref} not installed; fell back to builtin patch layer"

    kind = (workload_kind or "open_loop_poisson").strip().lower()
    if kind == "multimodal_custom":
        if avail.get("vllm"):
            return "vllm", "vllm bench serve excels at custom_image with client-side base64 pre-encoding"
        return "builtin", "vllm not installed; builtin pre-encodes multimodal JSON before t0"
    if kind in ("trace_replay", "multiturn_session", "ramp_curve"):
        if avail.get("aiperf"):
            return "aiperf", f"aiperf excels at {kind} (mooncake_trace, X-Session-Affinity, smooth ramp)"
        if avail.get("vllm") and kind == "trace_replay":
            return "vllm", "aiperf absent; using vllm bench serve timed_trace"
        return "builtin", f"neither aiperf nor suitable vllm mode installed for {kind}; using builtin open-loop"
    if kind == "open_loop_poisson":
        if avail.get("vllm"):
            return "vllm", "vllm bench serve supports native --request-rate, --burstiness, and --goodput"
        if avail.get("aiperf"):
            return "aiperf", "vllm absent; using aiperf open-loop rate mode"
        return "builtin", "using builtin Keep-Alive Poisson open-loop runner"
    if kind in ("tiered_hol", "tidal_elastic", "semantic_fc_ast"):
        return "builtin", f"builtin patch layer natively handles {kind} (per-request SLA, tidal phases, CJK/AST)"
    return "builtin", f"unknown workload_kind={kind!r}; using builtin open-loop runner"


def export_vllm_custom_jsonl(specs: list[BenchRequestSpec], out_path: str | Path) -> Path:
    """Export canonical specs to `vllm bench serve --dataset-name custom_image` JSONL."""
    dest = Path(out_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with dest.open("w", encoding="utf-8") as fh:
        for s in specs:
            if s.vision_paths or s.vision_uris:
                parts: list[dict[str, Any]] = [{"type": "text", "text": s.prompt}]
                for p in s.vision_paths:
                    parts.append({"type": "image_url", "image_url": {"url": f"file://{p}" if not p.startswith(("http", "data:", "file://")) else p}})
                for u in s.vision_uris:
                    parts.append({"type": "image_url", "image_url": {"url": u}})
                row: dict[str, Any] = {"content": parts, "output_tokens": int(s.max_tokens)}
            else:
                row = {"prompt": s.prompt, "output_tokens": int(s.max_tokens)}
            if s.timestamp_ms is not None:
                row["timestamp"] = round(float(s.timestamp_ms), 2)
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    return dest


def export_aiperf_mooncake_jsonl(specs: list[BenchRequestSpec], out_path: str | Path) -> Path:
    """Export canonical specs to NVIDIA AIPerf `mooncake_trace` JSONL format."""
    dest = Path(out_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with dest.open("w", encoding="utf-8") as fh:
        for s in specs:
            row: dict[str, Any] = {
                "timestamp": int(round(float(s.timestamp_ms or 0.0))),
                "input_length": max(1, len(s.prompt) // 3),
                "output_length": int(s.max_tokens),
                "hash_ids": list(s.hash_ids),
            }
            if s.session_id:
                row["session_id"] = s.session_id
            if s.messages:
                row["messages"] = s.messages
            elif s.prompt:
                row["text_input"] = s.prompt
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    return dest


def build_vllm_bench_cmd(
    *,
    base_url: str,
    model: str,
    dataset_name: str,
    dataset_path: str | Path,
    tokenizer: str | None = None,
    request_rate: float = 0.0,
    burstiness: float = 1.0,
    num_prompts: int = 200,
    max_concurrency: int | None = None,
    goodput: tuple[str, ...] = ("ttft:2000", "tpot:50"),
    result_dir: str | Path = ".",
    extra_args: list[str] | None = None,
) -> list[str]:
    """Build deterministic `vllm bench serve` CLI command aligned with vLLM 0.36+."""
    cmd = [
        "vllm", "bench", "serve",
        "--backend", "openai-chat",
        "--base-url", base_url.rstrip("/"),
        "--endpoint", "/v1/chat/completions",
        "--model", model,
        "--dataset-name", dataset_name,
        "--dataset-path", str(dataset_path),
        "--num-prompts", str(int(num_prompts)),
        "--request-rate", str(float(request_rate) if request_rate > 0 else "inf"),
        "--burstiness", str(float(burstiness)),
        "--percentile-metrics", "ttft,tpot,itl,e2el",
        "--metric-percentiles", "50,95,99",
        "--save-result",
        "--save-detailed",
        "--result-dir", str(result_dir),
    ]
    if tokenizer:
        cmd.extend(["--tokenizer", str(tokenizer)])
    if max_concurrency is not None and int(max_concurrency) > 0:
        cmd.extend(["--max-concurrency", str(int(max_concurrency))])
    if dataset_name in ("custom", "custom_image", "custom_audio"):
        cmd.extend(["--custom-output-len", "-1"])
    if dataset_name == "custom_image":
        cmd.append("--custom-ensure-client-side-data")
    # vLLM --goodput accepts only "ttft", "tpot", "e2el" (not "itl").
    valid_goodput = [g for g in goodput if g.split(":", 1)[0].strip().lower() in ("ttft", "tpot", "e2el")]
    if valid_goodput:
        cmd.append("--goodput")
        cmd.extend(valid_goodput)
    if extra_args:
        cmd.extend(extra_args)
    return cmd


def build_aiperf_cmd(
    *,
    base_url: str,
    model: str,
    dataset_path: str | Path,
    tokenizer: str | None = None,
    dataset_type: str = "mooncake_trace",
    request_rate: float = 0.0,
    num_prompts: int = 0,
    ramp_duration_s: float = 0.0,
    fixed_schedule: bool = False,
    artifact_dir: str | Path = ".",
    extra_args: list[str] | None = None,
) -> list[str]:
    """Build deterministic NVIDIA `aiperf profile` CLI command."""
    url = base_url.rstrip("/")
    if not url.endswith("/v1"):
        url = f"{url}/v1"
    cmd = [
        "aiperf", "profile",
        "--model", model,
        "--url", url,
        "--endpoint-type", "chat",
        "--streaming",
        "--ui-type", "none",
        "--custom-dataset-type", dataset_type,
        "--input-file", str(dataset_path),
        "--output-artifact-dir", str(artifact_dir),
    ]
    if tokenizer:
        cmd.extend(["--tokenizer", str(tokenizer), "--tokenizer-trust-remote-code"])
    if fixed_schedule:
        cmd.append("--fixed-schedule")
    elif request_rate > 0:
        cmd.extend(["--no-fixed-schedule", "--request-rate", str(float(request_rate))])
        if int(num_prompts) > 0:
            cmd.extend(["--request-count", str(int(num_prompts))])
    if ramp_duration_s > 0:
        cmd.extend(["--request-rate-ramp-duration", str(float(ramp_duration_s))])
    if extra_args:
        cmd.extend(extra_args)
    return cmd


def parse_vllm_bench_detailed(result_json: str | Path | dict[str, Any]) -> dict[str, Any]:
    """Normalize `vllm bench serve --save-detailed` JSON into canonical summary metrics."""
    raw = json.loads(Path(result_json).read_text(encoding="utf-8")) if isinstance(result_json, (str, Path)) else result_json
    completed = int(raw.get("completed") or 0)
    failed = int(raw.get("failed") or 0)
    total = completed + failed
    goodput = float(raw.get("request_goodput") or 0.0)
    req_tput = float(raw.get("request_throughput") or 0.0)
    # Prefer vLLM's measured peak concurrency; fall back to Little's Law estimate from latencies.
    max_users = int(raw.get("max_concurrent_requests") or 0)
    if max_users <= 0 and isinstance(raw.get("start_times"), list) and isinstance(raw.get("latencies"), list):
        ev: list[tuple[float, int]] = []
        for st, lat in zip(raw["start_times"], raw["latencies"]):
            if st is not None and lat is not None and float(lat) >= 0.0:
                ev.append((float(st), 1))
                ev.append((float(st) + float(lat), -1))
        ev.sort(key=lambda x: (x[0], x[1]))
        cur = 0
        for _t, d in ev:
            cur += d
            if cur > max_users:
                max_users = cur
    if max_users <= 0 and req_tput > 0.0 and raw.get("mean_e2el_ms"):
        max_users = max(1, int(round(req_tput * float(raw["mean_e2el_ms"]) / 1000.0)))
    gen_texts = raw.get("generated_texts")
    quality = (
        audit_output_quality([str(t or "") for t in gen_texts if t])
        if isinstance(gen_texts, list) and gen_texts
        else None
    )
    degen_ratio = float(quality["degenerate_ratio"]) if quality is not None else 0.0
    sla_rate = (goodput / req_tput) if req_tput > 0 else 0.0
    if quality is not None and degen_ratio > 0.0:
        # Penalize CJK/JSON degeneracy that upstream vLLM --goodput does not check.
        sla_rate = max(0.0, sla_rate * (1.0 - degen_ratio))
    eff_goodput = req_tput * sla_rate
    return {
        "engine": "vllm",
        "total_requests": total,
        "errors": failed,
        "wall_s": round(float(raw.get("duration") or 0.0), 3),
        "offered_qps": round(req_tput, 4),
        "effective_goodput_qps": round(eff_goodput, 4),
        "sla_pass_rate": round(sla_rate, 4),
        "max_active_users": int(max_users),
        "ttft_p50_ms": round(float(raw.get("median_ttft_ms") or raw.get("p50_ttft_ms") or 0.0), 2),
        "ttft_p95_ms": round(float(raw.get("p95_ttft_ms") or raw.get("p99_ttft_ms") or 0.0), 2),
        "tpot_p50_ms": round(float(raw.get("median_tpot_ms") or raw.get("p50_tpot_ms") or 0.0), 2),
        "tpot_p95_ms": round(float(raw.get("p95_tpot_ms") or raw.get("p99_tpot_ms") or 0.0), 2),
        "itl_p95_ms": round(float(raw.get("p95_itl_ms") or 0.0), 2),
        "itl_p99_ms": round(float(raw.get("p99_itl_ms") or 0.0), 2),
        "output_tok_s": round(float(raw.get("output_throughput") or 0.0), 2),
        "degenerate_ratio": degen_ratio,
    }


def parse_aiperf_export(export_json: str | Path | dict[str, Any]) -> dict[str, Any]:
    """Normalize NVIDIA `aiperf` `profile_export_aiperf.json` into canonical summary metrics."""
    raw = json.loads(Path(export_json).read_text(encoding="utf-8")) if isinstance(export_json, (str, Path)) else export_json

    def _stat(name: str, field_key: str) -> float:
        entry = raw.get(name) or {}
        if not isinstance(entry, dict):
            return 0.0
        return round(float(entry.get(field_key) or 0.0), 2)

    req_count = int((raw.get("request_count") or {}).get("avg") or (raw.get("request_count") or {}).get("count") or raw.get("total_requests") or 0)
    err_count = int((raw.get("error_request_count") or {}).get("avg") or raw.get("error_count") or raw.get("errors") or 0)
    offered = _stat("request_throughput", "avg")
    lat_avg_ms = _stat("request_latency", "avg")
    max_users = int(round(offered * lat_avg_ms / 1000.0)) if offered > 0 and lat_avg_ms > 0 else 0
    return {
        "engine": "aiperf",
        "total_requests": req_count + err_count,
        "errors": err_count,
        "offered_qps": offered,
        "effective_goodput_qps": round(offered, 4) if err_count == 0 else 0.0,
        "sla_pass_rate": round(float(raw.get("sla_pass_rate") or (1.0 if req_count > 0 and err_count == 0 else 0.0)), 4),
        "max_active_users": max_users,
        "ttft_p50_ms": _stat("time_to_first_token", "p50"),
        "ttft_p95_ms": _stat("time_to_first_token", "p95"),
        "tpot_p50_ms": _stat("time_per_output_token", "p50"),
        "tpot_p95_ms": _stat("time_per_output_token", "p95"),
        "itl_p95_ms": _stat("inter_token_latency", "p95"),
        "itl_p99_ms": _stat("inter_token_latency", "p99"),
        "output_tok_s": _stat("output_token_throughput", "avg"),
    }


def evaluate_detailed_records(
    records: list[dict[str, Any]],
    *,
    specs_by_id: dict[int, BenchRequestSpec] | None = None,
    window_start_s: float = 0.0,
    window_end_s: float | None = None,
    wall_s: float | None = None,
) -> dict[str, Any]:
    """Summarize raw per-request records over an optional steady-state window `[start, end)`."""
    scoped = [
        r for r in records
        if float(r.get("sent_s", 0.0)) >= window_start_s
        and (window_end_s is None or float(r.get("sent_s", 0.0)) < window_end_s)
    ]
    if not scoped:
        scoped = list(records)
    if wall_s is not None and wall_s > 0.0:
        eff_wall = float(wall_s)
    elif window_end_s is not None and window_end_s > window_start_s:
        eff_wall = float(window_end_s - window_start_s)
    elif scoped:
        t_min = min(float(r.get("sent_s", 0.0)) for r in scoped)
        t_max = max(float(r.get("done_s", t_min)) for r in scoped)
        eff_wall = max(0.001, t_max - t_min)
    else:
        eff_wall = 0.001

    ok = [r for r in scoped if r.get("ok")]
    passed: list[dict[str, Any]] = []
    for r in ok:
        if is_degenerate_output(str(r.get("text") or "")):
            continue
        spec = specs_by_id.get(int(r.get("req_id", -1))) if specs_by_id else None
        ttft_lim = float(r.get("ttft_sla_ms") if r.get("ttft_sla_ms") is not None else (spec.ttft_sla_ms if spec else 2000.0))
        tpot_lim = float(r.get("tpot_sla_ms") if r.get("tpot_sla_ms") is not None else (spec.tpot_sla_ms if spec else 50.0))
        itl_lim = float(r.get("itl_sla_ms") if r.get("itl_sla_ms") is not None else (spec.itl_sla_ms if spec else 0.0))
        out_toks = int(r.get("output_tokens") or 0)
        tpot_ok = (out_toks >= 2 and float(r["tpot_ms"]) <= tpot_lim) or (out_toks == 1 and r.get("finish_reason") == "stop")
        itl_val = float(r.get("itl_p99_ms") or 0.0)
        itl_ok = (itl_lim <= 0.0 or itl_val <= 0.0 or itl_val <= itl_lim)
        if float(r["ttft_ms"]) <= ttft_lim and tpot_ok and itl_ok:
            passed.append(r)

    events: list[tuple[float, int]] = []
    for r in scoped:
        events.append((float(r.get("sent_s", 0.0)), 1))
        events.append((float(r.get("done_s", r.get("sent_s", 0.0))), -1))
    events.sort(key=lambda x: (x[0], x[1]))
    cur_users = 0
    max_users = 0
    for _t, delta in events:
        cur_users += delta
        if cur_users > max_users:
            max_users = cur_users

    all_itls = [float(x) for r in ok for x in (r.get("itl_ms") or ())]
    out_toks_sum = sum(int(r.get("output_tokens") or 0) for r in ok)
    prompt_toks_sum = sum(int(r.get("prompt_tokens") or 0) for r in ok)
    quality = audit_output_quality([str(r.get("text") or "") for r in ok])
    truncated = sum(
        1 for r in ok
        if r.get("finish_reason") == "length"
        or (int(r.get("output_tokens") or 0) >= int(r.get("max_tokens") or 0) > 0 and r.get("finish_reason") != "stop")
    )
    dispatch_span_s = 0.0
    if scoped:
        t_first = min(float(r.get("sent_s", 0.0)) for r in scoped)
        t_last = max(float(r.get("sent_s", t_first)) for r in scoped)
        dispatch_span_s = max(0.0, t_last - t_first)
    window_underfilled = bool(
        window_end_s is not None
        and window_end_s > window_start_s
        and dispatch_span_s < 0.85 * (float(window_end_s) - float(window_start_s))
    )
    saturated_reqs = sum(1 for r in scoped if float(r.get("sem_wait_ms") or 0.0) > 50.0)
    offered = round(len(scoped) / eff_wall, 4)
    return {
        "total_requests": len(scoped),
        "passed_requests": len(passed),
        "errors": len(scoped) - len(ok),
        "wall_s": round(eff_wall, 3),
        "offered_qps": offered,
        "achieved_qps": offered,
        "window_underfilled": window_underfilled,
        "loadgen_saturated_requests": saturated_reqs,
        "effective_goodput_qps": round(len(passed) / eff_wall, 4),
        "sla_pass_rate": round(len(passed) / max(len(scoped), 1), 4),
        "max_active_users": int(max_users),
        "ttft_p50_ms": percentile_or_zero([float(r["ttft_ms"]) for r in ok], 0.50),
        "ttft_p95_ms": percentile_or_zero([float(r["ttft_ms"]) for r in ok], 0.95),
        "tpot_p50_ms": percentile_or_zero([float(r["tpot_ms"]) for r in ok if int(r.get("output_tokens") or 0) > 1], 0.50),
        "tpot_p95_ms": percentile_or_zero([float(r["tpot_ms"]) for r in ok if int(r.get("output_tokens") or 0) > 1], 0.95),
        "itl_p95_ms": percentile_or_zero(all_itls, 0.95),
        "itl_p99_ms": percentile_or_zero(all_itls, 0.99),
        "output_tok_s": round(out_toks_sum / eff_wall, 2),
        "prompt_tok_s": round(prompt_toks_sum / eff_wall, 2),
        "degenerate_ratio": quality["degenerate_ratio"],
        "truncated_ratio": round(truncated / max(len(ok), 1), 4),
        "raw_observations": scoped,
    }


def _schedule_offsets_s(
    specs: list[BenchRequestSpec],
    *,
    arrival_mode: str,
    arrival_rate_qps: float,
    burstiness: float,
    seed: int,
) -> list[float]:
    if arrival_mode == "closed_loop" or (arrival_mode != "trace" and arrival_rate_qps <= 0.0):
        return [0.0] * len(specs)
    if arrival_mode == "trace":
        base_ms = min((float(s.timestamp_ms or 0.0) for s in specs), default=0.0)
        return [max(0.0, (float(s.timestamp_ms or 0.0) - base_ms) / 1000.0) for s in specs]
    rng = random.Random(seed)
    offsets: list[float] = []
    t = 0.0
    shape = max(0.05, float(burstiness))
    mean_gap = 1.0 / max(float(arrival_rate_qps), 1e-6)
    for _ in specs:
        offsets.append(t)
        gap = rng.expovariate(arrival_rate_qps) if abs(shape - 1.0) < 1e-6 else rng.gammavariate(shape, mean_gap / shape)
        t += gap
    return offsets


def run_open_loop_window(
    base_url: str,
    model: str,
    specs: list[BenchRequestSpec],
    *,
    arrival_mode: str = "poisson",
    arrival_rate_qps: float = 0.0,
    burstiness: float = 1.0,
    max_concurrency: int = 128,
    warmup_s: float = 0.0,
    steady_s: float = 0.0,
    seed: int = 42,
    timeout_s: float = 180.0,
    sender: Callable[[BenchRequestSpec], dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Execute specs under open-loop Poisson/Gamma/Trace arrival with steady-state window slicing."""
    offsets = _schedule_offsets_s(
        specs, arrival_mode=arrival_mode, arrival_rate_qps=arrival_rate_qps, burstiness=burstiness, seed=seed
    )
    sem = threading.Semaphore(max(1, int(max_concurrency)))
    t0 = time.monotonic()
    send_fn = sender or (
        lambda s: stream_openai_chat(
            base_url, model,
            prompt=s.prompt if s.messages is None else None,
            messages=s.messages, vision_uris=s.vision_uris,
            max_tokens=s.max_tokens, ignore_eos=s.ignore_eos,
            timeout_s=timeout_s, req_id=s.req_id,
        )
    )

    def _run_one(pair: tuple[BenchRequestSpec, float]) -> dict[str, Any]:
        spec, offset_s = pair
        if offset_s > 0.0:
            wait = offset_s - (time.monotonic() - t0)
            if wait > 0.0:
                time.sleep(wait)
        wait_t0 = time.monotonic()
        with sem:
            sem_wait_ms = (time.monotonic() - wait_t0) * 1000.0
            sent_s = time.monotonic() - t0
            obs = dict(send_fn(spec))
            done_s = time.monotonic() - t0
        obs["req_id"] = spec.req_id
        obs["sem_wait_ms"] = round(sem_wait_ms, 2)
        obs["sent_s"] = round(sent_s, 4)
        obs["done_s"] = round(done_s, 4)
        obs.setdefault("ttft_sla_ms", spec.ttft_sla_ms)
        obs.setdefault("tpot_sla_ms", spec.tpot_sla_ms)
        obs.setdefault("itl_sla_ms", spec.itl_sla_ms)
        obs.setdefault("request_tier", spec.request_tier)
        obs.setdefault("max_tokens", spec.max_tokens)
        return obs

    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, min(len(specs) or 1, max_concurrency))) as pool:
        records = list(pool.map(_run_one, zip(specs, offsets)))
    total_wall = max(0.001, time.monotonic() - t0)
    win_start = max(0.0, float(warmup_s))
    win_end = (win_start + float(steady_s)) if steady_s > 0.0 else None
    specs_by_id = {s.req_id: s for s in specs}
    summary = evaluate_detailed_records(
        records, specs_by_id=specs_by_id, window_start_s=win_start, window_end_s=win_end,
        wall_s=None if steady_s > 0.0 else total_wall,
    )
    summary["arrival_mode"] = arrival_mode
    summary["arrival_rate_qps"] = round(float(arrival_rate_qps), 4)
    summary["target_qps"] = round(float(arrival_rate_qps), 4)
    summary["burstiness"] = round(float(burstiness), 3)
    return summary


_SCENARIO_TO_WORKLOAD_KIND: dict[str, str] = {
    "vision_realtime_1cam": "multimodal_custom",
    "vision_surround_4cam": "multimodal_custom",
    "multiturn_chat": "multiturn_session",
    "hot_manual_rag": "open_loop_poisson",
    "short_fc_online": "semantic_fc_ast",
    "cold_longctx_hol": "tiered_hol",
    "tidal_multi_phase": "tidal_elastic",
}


def workload_kind_for_scenario(scenario: str) -> str:
    """Map a real-scenario name to its best-of-breed engine routing category."""
    return _SCENARIO_TO_WORKLOAD_KIND.get((scenario or "").strip().lower(), "open_loop_poisson")


def execute_with_engine(
    engine: str,
    base_url: str,
    model: str,
    specs: list[BenchRequestSpec],
    *,
    tokenizer: str | None = None,
    workload_kind: str = "open_loop_poisson",
    arrival_mode: str = "poisson",
    arrival_rate_qps: float = 0.0,
    burstiness: float = 1.0,
    max_concurrency: int = 128,
    warmup_s: float = 0.0,
    steady_s: float = 0.0,
    seed: int = 42,
    timeout_s: float = 180.0,
    work_dir: str | Path | None = None,
    runner_fn: Callable[..., Any] | None = None,
    sender: Callable[[BenchRequestSpec], dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Dispatch workload to `vllm bench serve`, `aiperf`, or builtin Keep-Alive open-loop runner.

    Falls back gracefully to the builtin runner if an external engine exits non-zero or fails
    to emit its result artifact, recording `engine_used` and `engine_fallback_reason`.
    """
    import subprocess
    import tempfile

    exec_fn = runner_fn or subprocess.run
    eng = (engine or "builtin").strip().lower()
    if sender is not None or eng == "builtin":
        rep = run_open_loop_window(
            base_url, model, specs,
            arrival_mode=arrival_mode, arrival_rate_qps=arrival_rate_qps, burstiness=burstiness,
            max_concurrency=max_concurrency, warmup_s=warmup_s, steady_s=steady_s, seed=seed,
            timeout_s=timeout_s, sender=sender,
        )
        rep["engine_used"] = "builtin"
        rep["engine_requested"] = eng
        return rep

    def _stderr_tail(proc: Any) -> str:
        err = str(getattr(proc, "stderr", "") or "").strip()
        if not err:
            return ""
        tail = " | ".join(ln.strip() for ln in err.splitlines()[-3:] if ln.strip())
        return f": {tail[:180]}"

    goodput_spec: tuple[str, ...] = ("ttft:2000", "tpot:50")
    if specs:
        s0 = specs[0]
        goodput_spec = (f"ttft:{int(round(s0.ttft_sla_ms))}", f"tpot:{int(round(s0.tpot_sla_ms))}")

    fallback_reason = ""
    with tempfile.TemporaryDirectory(prefix="infer_rsi_lg_") as td:
        out_root = Path(work_dir) if work_dir is not None else Path(td)
        out_root.mkdir(parents=True, exist_ok=True)
        try:
            if eng == "vllm":
                has_mm = any(s.vision_paths or s.vision_uris for s in specs)
                ds_name = "custom_image" if (has_mm or workload_kind == "multimodal_custom") else "timed_trace" if arrival_mode == "trace" else "custom"
                ds_path = export_vllm_custom_jsonl(specs, out_root / "vllm_input.jsonl")
                cmd = build_vllm_bench_cmd(
                    base_url=base_url, model=model, tokenizer=tokenizer, dataset_name=ds_name,
                    dataset_path=ds_path, request_rate=arrival_rate_qps, burstiness=burstiness,
                    num_prompts=len(specs), max_concurrency=max_concurrency,
                    goodput=goodput_spec, result_dir=out_root,
                )
                proc = exec_fn(cmd, capture_output=True, text=True, timeout=max(30.0, timeout_s * 4), check=False)
                if int(getattr(proc, "returncode", 1)) == 0:
                    cands = sorted(
                        (p for p in out_root.glob("*.json") if p.name != "profile_export_aiperf.json"),
                        key=lambda p: p.stat().st_mtime,
                        reverse=True,
                    )
                    if cands:
                        rep = parse_vllm_bench_detailed(cands[0])
                        if int(rep.get("total_requests") or 0) > 0 and int(rep.get("errors") or 0) >= int(rep.get("total_requests") or 0):
                            fallback_reason = f"vllm 100% failed ({rep['errors']}/{rep['total_requests']})"
                        else:
                            rep["engine_used"] = "vllm"
                            rep["engine_requested"] = eng
                            rep["arrival_mode"] = arrival_mode
                            rep["arrival_rate_qps"] = round(float(arrival_rate_qps), 4)
                            return rep
                    else:
                        fallback_reason = "vllm emitted no result JSON"
                else:
                    fallback_reason = f"vllm exit code {getattr(proc, 'returncode', 1)}{_stderr_tail(proc)}"
            elif eng == "aiperf":
                ds_path = export_aiperf_mooncake_jsonl(specs, out_root / "aiperf_input.jsonl")
                cmd = build_aiperf_cmd(
                    base_url=base_url, model=model, tokenizer=tokenizer, dataset_path=ds_path,
                    dataset_type="mooncake_trace", request_rate=arrival_rate_qps,
                    num_prompts=len(specs),
                    fixed_schedule=(arrival_mode == "trace"), artifact_dir=out_root,
                )
                proc = exec_fn(cmd, capture_output=True, text=True, timeout=max(30.0, timeout_s * 4), check=False)
                export_p = out_root / "profile_export_aiperf.json"
                if int(getattr(proc, "returncode", 1)) == 0 and export_p.is_file():
                    rep = parse_aiperf_export(export_p)
                    rep["engine_used"] = "aiperf"
                    rep["engine_requested"] = eng
                    rep["arrival_mode"] = arrival_mode
                    rep["arrival_rate_qps"] = round(float(arrival_rate_qps), 4)
                    return rep
                fallback_reason = (
                    f"aiperf exit code {getattr(proc, 'returncode', 1)}{_stderr_tail(proc)}"
                    if int(getattr(proc, "returncode", 1)) != 0
                    else "aiperf emitted no profile_export_aiperf.json"
                )
            else:
                fallback_reason = f"unsupported engine={eng!r}"
        except Exception as exc:
            fallback_reason = f"{eng} dispatch error: {str(exc)[:120]}"

    rep = run_open_loop_window(
        base_url, model, specs,
        arrival_mode=arrival_mode, arrival_rate_qps=arrival_rate_qps, burstiness=burstiness,
        max_concurrency=max_concurrency, warmup_s=warmup_s, steady_s=steady_s, seed=seed,
        timeout_s=timeout_s,
    )
    rep["engine_used"] = "builtin"
    rep["engine_requested"] = eng
    rep["engine_fallback_reason"] = fallback_reason
    return rep
