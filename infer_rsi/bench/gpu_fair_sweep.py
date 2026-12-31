#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Compatibility shim (`gpu_fair_sweep`) delegating GPU sweeps to `cc_fair_sweep --power-source gpu`.

Retains legacy public helper symbols (`PowerSampler`, `one_req`, `run_phase`, `run_mm_warmup`,
`build_workload`, `make_text`, `zipf_weights`) for existing unit tests while routing CLI
execution through the unified `infer_rsi.bench.cc_fair_sweep` runner.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import random
import statistics
import subprocess
import threading
import time
from typing import Any

try:
    import aiohttp
except ModuleNotFoundError:  # zero-GPU tests and offline tooling may not install it
    aiohttp = None  # type: ignore[assignment]

from infer_rsi.bench import cc_fair_sweep

MODEL = "qwen4-35b-a3b"
_VOCAB = (
    "Disaggregated prefill decode cluster scheduling enforces bounded load asymmetry "
    "across parallel prefill and decode engines with fast remote KV transfer. "
).split()


def make_text(words: int, tag: str) -> str:
    reps = (words // len(_VOCAB)) + 2
    return f"[TENANT:{tag}] " + " ".join((_VOCAB * reps)[:words])


def zipf_weights(n: int, alpha: float = 1.30) -> list[float]:
    w = [1.0 / ((i + 1) ** alpha) for i in range(n)]
    s = sum(w)
    return [x / s for x in w]


class PowerSampler:
    """1 s `nvidia-smi power.draw` wrapper reusing `power_telemetry.parse_nvidia_smi_power`."""

    def __init__(self, gpu_indices: set[int] | None = None) -> None:
        self.samples_w: list[float] = []
        self.sampled_indices: list[int] = []
        self._gpu_indices = set(gpu_indices) if gpu_indices is not None else None
        self._stop = threading.Event()
        self._thr = threading.Thread(target=self._run, daemon=True)

    def start(self) -> None:
        self._thr.start()

    def _run(self) -> None:
        from infer_rsi.bench.power_telemetry import parse_nvidia_smi_power

        while not self._stop.is_set():
            try:
                out = subprocess.check_output(
                    ["nvidia-smi", "--query-gpu=index,power.draw", "--format=csv,noheader,nounits"],
                    text=True,
                    timeout=3,
                )
                tot, seen = parse_nvidia_smi_power(out, dev_ids=self._gpu_indices)
                if seen:
                    self.samples_w.append(tot)
                    self.sampled_indices = seen
            except Exception:
                pass
            self._stop.wait(1.0)

    def stop_summary(self) -> dict[str, Any]:
        self._stop.set()
        self._thr.join(timeout=2)
        if not self.samples_w:
            return {"samples": 0, "avg_w": 0.0, "peak_w": 0.0, "sampled_gpu_count": 0, "gpu_indices": []}
        return {
            "samples": len(self.samples_w),
            "avg_w": round(sum(self.samples_w) / len(self.samples_w), 1),
            "peak_w": round(max(self.samples_w), 1),
            "sampled_gpu_count": len(self.sampled_indices),
            "gpu_indices": list(self.sampled_indices),
        }


async def one_req(sess: Any, url: str, sys_msg: str, user_msg: str, max_tok: int) -> dict[str, Any]:
    if aiohttp is None:
        return {"ok": False, "err": "aiohttp_not_installed"}
    payload = {
        "model": MODEL,
        "messages": [{"role": "system", "content": sys_msg}, {"role": "user", "content": user_msg}],
        "max_tokens": max_tok,
        "temperature": 0.0,
        "stream": True,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    t0, first_t, chunks = time.perf_counter(), None, 0
    try:
        async with sess.post(f"{url}/v1/chat/completions", json=payload, timeout=aiohttp.ClientTimeout(total=180)) as resp:
            if resp.status != 200:
                return {"ok": False, "err": f"http_{resp.status}"}
            async for raw in resp.content:
                ln = raw.decode("utf-8", errors="ignore").strip()
                if not ln.startswith("data:"):
                    continue
                d = ln[5:].strip()
                if d == "[DONE]":
                    break
                try:
                    choices = json.loads(d).get("choices") or []
                except Exception:
                    continue
                if choices and (choices[0].get("delta", {}).get("content") or ""):
                    if first_t is None:
                        first_t = time.perf_counter()
                    chunks += 1
    except Exception as exc:
        return {"ok": False, "err": str(exc)[:100]}
    t1 = time.perf_counter()
    if first_t is None:
        return {"ok": False, "err": "no_tok"}
    ttft = (first_t - t0) * 1000.0
    tpot = ((t1 - first_t) * 1000.0) / max(1, chunks - 1) if chunks > 1 else 0.0
    return {"ok": True, "ttft_ms": round(ttft, 2), "tpot_ms": round(tpot, 2), "chunks": chunks}


async def run_phase(
    sess: Any, url: str, name: str, items: list[tuple[str, str, int]],
    conc: int, fault_cb=None, gpu_indices: set[int] | None = None,
) -> dict[str, Any]:
    sem, done_cnt, fault_fired, fault_task = asyncio.Semaphore(conc), 0, False, None
    pwr = PowerSampler(gpu_indices)
    pwr.start()

    async def worker(item: tuple[str, str, int]) -> dict[str, Any]:
        nonlocal done_cnt, fault_fired, fault_task
        async with sem:
            res = await one_req(sess, url, item[0], item[1], item[2])
            done_cnt += 1
            if fault_cb is not None and not fault_fired and done_cnt >= len(items) // 3:
                fault_fired = True
                fault_task = asyncio.create_task(fault_cb())
            return res

    t0 = time.perf_counter()
    rows = await asyncio.gather(*[worker(x) for x in items])
    if fault_task is not None:
        await fault_task
    wall, p_info = time.perf_counter() - t0, pwr.stop_summary()
    ok = [r for r in rows if r["ok"]]
    ttfts = sorted(r["ttft_ms"] for r in ok)
    steady = sorted(r["ttft_ms"] for r in ok[len(ok) // 4 :]) if len(ok) >= 8 else ttfts
    tpots = sorted(r["tpot_ms"] for r in ok if r["tpot_ms"] > 0)
    out_tps = sum(r["chunks"] for r in ok) / max(1e-6, wall)
    p = lambda a, q: round(a[min(len(a) - 1, int(len(a) * q))], 2) if a else 0.0
    out = {
        "phase": name, "conc": conc, "ok": len(ok), "errs": len(rows) - len(ok),
        "wall_s": round(wall, 3), "qps": round(len(ok) / max(1e-6, wall), 2),
        "out_tok_s": round(out_tps, 1), "power": p_info,
        "out_tok_per_mw": round(out_tps / (p_info["avg_w"] / 1e6), 1) if p_info["avg_w"] > 0 else 0.0,
        "ttft_p50_ms": p(ttfts, 0.50), "ttft_p95_ms": p(ttfts, 0.95),
        "steady_ttft_p95_ms": p(steady, 0.95), "tpot_p50_ms": p(tpots, 0.50), "tpot_p95_ms": p(tpots, 0.95),
    }
    print("PHASE_GPU:", json.dumps(out), flush=True)
    return out


def build_workload(seed: int, tenants: int, zipf_alpha: float) -> dict[str, list[tuple[str, str, int]]]:
    rng = random.Random(seed)
    t_texts = [make_text(7200, f"t8_{i}") for i in range(tenants)]
    w, cockpit = zipf_weights(tenants, zipf_alpha), make_text(2900, "shared_cockpit_vss_4k")
    return {
        "p1": [(rng.choices(t_texts, weights=w, k=1)[0], f"Turn {i}: concise status?", 24) for i in range(256)],
        "p2": [(cockpit, f"Driver cmd {i}: set AC 22C and check lane.", 24) for i in range(256)],
        "p3": [(rng.choices(t_texts, weights=w, k=1)[0], f"Snapback {i}: concise status?", 24) for i in range(128)],
    }


async def run_mm_warmup(
    sess: Any, rs_url: str, *, mm_warmup_per_prefill: int = 2, num_prefillers: int = 4,
    model: str = MODEL, cold_spike_threshold_ms: float = 3000.0, arm: str = "",
) -> dict[str, Any]:
    from infer_rsi.bench.cc_stage_score import _build_mm_warmup_payload

    per_p, n_p, thresh = max(0, int(mm_warmup_per_prefill)), max(1, int(num_prefillers)), float(cold_spike_threshold_ms)
    base = {
        "mm_warmup_per_prefill": per_p, "mm_warmup_num_prefill_instances": n_p,
        "mm_warmup_resolution": "320x180", "mm_warmup_cold_spike_threshold_ms": thresh,
    }
    if per_p <= 0:
        return {**base, "mm_warmup_mode": "disabled", "mm_warmup_frames": 0, "mm_warmup_ok": 0,
                "mm_warmup_errors": 0, "mm_warmup_first_frame_ms": 0.0, "mm_warmup_last_frame_ms": 0.0,
                "mm_warmup_cold_delta_ms": 0.0, "mm_warmup_cold_spike": False, "mm_warmup_wall_s": 0.0}
    total_frames = max(2, n_p * per_p)
    wave1_n = min(n_p, total_frames - 1) if total_frames >= 2 else total_frames
    wave2_n, t0 = total_frames - wave1_n, time.perf_counter()

    async def _send_one(idx: int, tag: str) -> tuple[bool, float]:
        payload = _build_mm_warmup_payload(model, frame_idx=idx, salt=f"gpu-{tag}-{idx:03d}",
                                           max_tokens=4, vision_width=320, vision_height=180)
        req_t0 = time.perf_counter()
        try:
            async with sess.post(f"{rs_url.rstrip('/')}/v1/chat/completions", json=payload,
                                 timeout=aiohttp.ClientTimeout(total=180)) as resp:
                await resp.read()
                return 200 <= resp.status < 300, round((time.perf_counter() - req_t0) * 1000.0, 2)
        except Exception:
            return False, round((time.perf_counter() - req_t0) * 1000.0, 2)

    w1 = await asyncio.gather(*[_send_one(i, "cold") for i in range(wave1_n)])
    w2 = await asyncio.gather(*[_send_one(wave1_n + i, "warm") for i in range(wave2_n)]) if wave2_n > 0 else []
    ok_cnt = sum(1 for ok, _ in list(w1) + list(w2) if ok)
    w1_ms, w2_ms = [ms for ok, ms in w1 if ok], [ms for ok, ms in w2 if ok]
    first_ms = round(max(w1_ms), 2) if w1_ms else 0.0
    last_ms = round(statistics.median(w2_ms), 2) if w2_ms else first_ms
    delta_ms = round(max(0.0, first_ms - last_ms), 2)
    return {
        **base, "mm_warmup_mode": "post_readiness_router_fanout", "mm_warmup_frames": total_frames,
        "mm_warmup_ok": ok_cnt, "mm_warmup_errors": total_frames - ok_cnt,
        "mm_warmup_first_frame_ms": first_ms, "mm_warmup_last_frame_ms": last_ms,
        "mm_warmup_cold_delta_ms": delta_ms, "mm_warmup_cold_spike": bool(ok_cnt > 0 and delta_ms > thresh),
        "mm_warmup_wall_s": round(time.perf_counter() - t0, 3),
    }


def translate_legacy_argv(argv: list[str] | None = None) -> list[str]:
    """Translate legacy `gpu_fair_sweep` CLI flags to `cc_fair_sweep --power-source gpu`."""
    ap = argparse.ArgumentParser(add_help=False)
    ap.add_argument("--rs-url", "--url", dest="url", required=True)
    ap.add_argument("--arm", "--tag", dest="tag", default="")
    ap.add_argument("--run-id", default="")
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--gpu-indices", "--dev-ids", "--npu-ids", dest="dev_ids", default="")
    ap.add_argument("--hw-profile", default="nvidia_gpu_unknown")
    ap.add_argument("--image-tag", default="unknown")
    ap.add_argument("--git-sha", default="unknown")
    ap.add_argument("--topology", default="unknown")
    ap.add_argument("--params-json", default="{}")
    ap.add_argument("--archive-dir", default="")
    ap.add_argument("--out", required=True)
    args, unknown = ap.parse_known_args(argv)
    tag = args.run_id or args.tag or "gpu_fair_sweep"
    forwarded = [
        "--url", args.url, "--model", args.model, "--tag", tag,
        "--hw-profile", args.hw_profile or "nvidia_gpu_unknown",
        "--image-tag", args.image_tag or "unknown", "--git-sha", args.git_sha or "unknown",
        "--topology", args.topology or "unknown", "--chip-tag", "NVIDIA-GPU",
        "--power-source", "gpu", "--script-id", "gpu_fair_sweep",
        "--params-json", args.params_json or "{}", "--out", args.out,
    ]
    if args.dev_ids:
        forwarded.extend(["--dev-ids", args.dev_ids])
    if args.archive_dir:
        forwarded.extend(["--archive-dir", args.archive_dir])
    # Drop legacy-only flags that cc_fair_sweep does not accept; forward any shared cc_fair_sweep flags.
    legacy_only = {"--fault-leave-inst", "--fault-leave-ip", "--fault-leave-port", "--seed",
                   "--tenants", "--zipf-alpha", "--warmup-reqs", "--mm-warmup-per-prefill",
                   "--mm-warmup-num-prefills"}
    skip_next = False
    for tok in unknown:
        if skip_next:
            skip_next = False
            continue
        flag = tok.split("=", 1)[0]
        if flag in legacy_only:
            skip_next = "=" not in tok
            continue
        forwarded.append(tok)
    return forwarded


def _cli_impl(argv: list[str] | None = None) -> int:
    return cc_fair_sweep.main(translate_legacy_argv(argv))


def main(argv: list[str] | None = None) -> int:
    return _cli(argv)


def _cli(argv: list[str] | None = None) -> int:
    if os.environ.get("INFER_RSI_PROFILE_LOG"):
        try:
            from infer_rsi.ops.tool_kb_profiler import profile_cli_main
            return profile_cli_main("gpu_fair_sweep", _cli_impl, argv)
        except ImportError:
            pass
    return _cli_impl(argv)


if __name__ == "__main__":
    raise SystemExit(_cli())
