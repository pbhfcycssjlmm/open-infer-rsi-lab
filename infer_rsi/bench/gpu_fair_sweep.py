#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Official Registered Runner (`gpu_fair_sweep`): GPU (`nvidia-smi`) fair sweep + auto Run-Manifest archive.

Cross-vendor counterpart of `cc_fair_sweep` (which samples `npu-smi`). Same three-phase
commercial workload ladder (Zipf-32 10K multi-tenant storm / shared-cockpit 4K hot
prefix / Zipf snapback with optional conditional fault-leave), 1 s physical power
sampling, and mandatory immutable Run-Manifest archive.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import random
import subprocess
import threading
import time
from pathlib import Path
from typing import Any

try:
    import aiohttp
except ModuleNotFoundError:  # zero-GPU tests and offline tooling may not install it
    aiohttp = None  # type: ignore[assignment]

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
    """1 s `nvidia-smi power.draw` aggregate sampler (cluster Watts).

    Sums EVERY GPU visible to `nvidia-smi`. When the container can see more GPUs than
    the engines actually use, tok/MW is overstated unless `--gpu-indices` narrows the set,
    so the sampled count and indices are always reported alongside the wattage.
    """

    def __init__(self, gpu_indices: set[int] | None = None) -> None:
        self.samples_w: list[float] = []
        self.sampled_indices: list[int] = []
        self._gpu_indices = gpu_indices
        self._stop = threading.Event()
        self._thr = threading.Thread(target=self._run, daemon=True)

    def start(self) -> None:
        self._thr.start()

    def _run(self) -> None:
        while not self._stop.is_set():
            try:
                out = subprocess.check_output(
                    ["nvidia-smi", "--query-gpu=index,power.draw", "--format=csv,noheader,nounits"],
                    text=True,
                    timeout=3,
                )
                tot = 0.0
                seen: list[int] = []
                for line in out.splitlines():
                    if "," not in line:
                        continue
                    idx_s, w_s = (x.strip() for x in line.split(",", 1))
                    if not idx_s.isdigit() or not w_s:
                        continue
                    idx = int(idx_s)
                    if self._gpu_indices is not None and idx not in self._gpu_indices:
                        continue
                    tot += float(w_s)
                    seen.append(idx)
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


async def one_req(
    sess: aiohttp.ClientSession, url: str, sys_msg: str, user_msg: str, max_tok: int
) -> dict[str, Any]:
    payload = {
        "model": MODEL,
        "messages": [
            {"role": "system", "content": sys_msg},
            {"role": "user", "content": user_msg},
        ],
        "max_tokens": max_tok,
        "temperature": 0.0,
        "stream": True,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    t0 = time.perf_counter()
    first_t = None
    chunks = 0
    try:
        if aiohttp is None:
            return {"ok": False, "err": "aiohttp_not_installed"}
        async with sess.post(
            f"{url}/v1/chat/completions", json=payload, timeout=aiohttp.ClientTimeout(total=180)
        ) as resp:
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
                    obj = json.loads(d)
                except Exception:
                    continue
                choices = obj.get("choices") or []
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
    sess: aiohttp.ClientSession,
    url: str,
    name: str,
    items: list[tuple[str, str, int]],
    conc: int,
    fault_cb=None,
    gpu_indices: set[int] | None = None,
) -> dict[str, Any]:
    sem = asyncio.Semaphore(conc)
    done_cnt = 0
    fault_fired = False
    fault_task = None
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
        # Complete fault injection before the caller closes its HTTP session.
        await fault_task
    wall = time.perf_counter() - t0
    p_info = pwr.stop_summary()
    ok = [r for r in rows if r["ok"]]
    ttfts = sorted(r["ttft_ms"] for r in ok)
    steady = sorted(r["ttft_ms"] for r in ok[len(ok) // 4 :]) if len(ok) >= 8 else ttfts
    tpots = sorted(r["tpot_ms"] for r in ok if r["tpot_ms"] > 0)
    out_toks = sum(r["chunks"] for r in ok)
    out_tps = out_toks / max(1e-6, wall)
    tok_per_mw = round(out_tps / (p_info["avg_w"] / 1e6), 1) if p_info["avg_w"] > 0 else 0.0

    def _p(a: list[float], q: float) -> float:
        return round(a[min(len(a) - 1, int(len(a) * q))], 2) if a else 0.0

    out = {
        "phase": name,
        "conc": conc,
        "ok": len(ok),
        "errs": len(rows) - len(ok),
        "wall_s": round(wall, 3),
        "qps": round(len(ok) / max(1e-6, wall), 2),
        "out_tok_s": round(out_tps, 1),
        "power": p_info,
        "out_tok_per_mw": tok_per_mw,
        "ttft_p50_ms": _p(ttfts, 0.50),
        "ttft_p95_ms": _p(ttfts, 0.95),
        "steady_ttft_p95_ms": _p(steady, 0.95),
        "tpot_p50_ms": _p(tpots, 0.50),
        "tpot_p95_ms": _p(tpots, 0.95),
    }
    print("PHASE_GPU:", json.dumps(out), flush=True)
    return out


def build_workload(seed: int, tenants: int, zipf_alpha: float) -> dict[str, list[tuple[str, str, int]]]:
    """Deterministic cold-isolated three-phase workload (Zipf storm / cockpit / snapback)."""
    rng = random.Random(seed)
    tenant_texts = [make_text(7200, f"t8_{i}") for i in range(tenants)]
    w = zipf_weights(tenants, zipf_alpha)
    cockpit = make_text(2900, "shared_cockpit_vss_4k")
    return {
        "p1": [
            (rng.choices(tenant_texts, weights=w, k=1)[0], f"Turn {i}: concise status?", 24)
            for i in range(256)
        ],
        "p2": [(cockpit, f"Driver cmd {i}: set AC 22C and check lane.", 24) for i in range(256)],
        "p3": [
            (rng.choices(tenant_texts, weights=w, k=1)[0], f"Snapback {i}: concise status?", 24)
            for i in range(128)
        ],
    }


async def run_mm_warmup(
    sess: aiohttp.ClientSession,
    rs_url: str,
    *,
    mm_warmup_per_prefill: int = 2,
    num_prefillers: int = 4,
    model: str = MODEL,
    cold_spike_threshold_ms: float = 3000.0,
    arm: str = "",
) -> dict[str, Any]:
    """Post-readiness, pre-Phase-1 two-wave unique-prefix 320x180 PNG warmup across GPU Prefillers."""
    import statistics
    from infer_rsi.bench.cc_stage_score import _build_mm_warmup_payload

    per_p = max(0, int(mm_warmup_per_prefill))
    n_p = max(1, int(num_prefillers))
    thresh = float(cold_spike_threshold_ms)
    if per_p <= 0:
        return {
            "mm_warmup_mode": "disabled",
            "mm_warmup_per_prefill": 0,
            "mm_warmup_num_prefill_instances": n_p,
            "mm_warmup_frames": 0,
            "mm_warmup_ok": 0,
            "mm_warmup_errors": 0,
            "mm_warmup_resolution": "320x180",
            "mm_warmup_first_frame_ms": 0.0,
            "mm_warmup_last_frame_ms": 0.0,
            "mm_warmup_cold_delta_ms": 0.0,
            "mm_warmup_cold_spike": False,
            "mm_warmup_cold_spike_threshold_ms": thresh,
            "mm_warmup_wall_s": 0.0,
        }

    total_frames = max(2, n_p * per_p)
    wave1_n = min(n_p, total_frames - 1) if total_frames >= 2 else total_frames
    wave2_n = total_frames - wave1_n
    t0 = time.perf_counter()

    async def _send_one(idx: int, tag: str) -> tuple[bool, float]:
        payload = _build_mm_warmup_payload(
            model,
            frame_idx=idx,
            salt=f"gpu-{tag}-{idx:03d}",
            max_tokens=4,
            vision_width=320,
            vision_height=180,
        )
        req_t0 = time.perf_counter()
        try:
            async with sess.post(
                f"{rs_url.rstrip('/')}/v1/chat/completions",
                json=payload,
                timeout=aiohttp.ClientTimeout(total=180),
            ) as resp:
                await resp.read()
                ok = 200 <= resp.status < 300
                return ok, round((time.perf_counter() - req_t0) * 1000.0, 2)
        except Exception:
            return False, round((time.perf_counter() - req_t0) * 1000.0, 2)

    w1 = await asyncio.gather(*[_send_one(i, "cold") for i in range(wave1_n)])
    w2 = await asyncio.gather(*[_send_one(wave1_n + i, "warm") for i in range(wave2_n)]) if wave2_n > 0 else []
    results = list(w1) + list(w2)
    wall_s = round(time.perf_counter() - t0, 3)
    ok_cnt = sum(1 for ok, _ in results if ok)
    w1_ms = [ms for ok, ms in w1 if ok]
    w2_ms = [ms for ok, ms in w2 if ok]
    first_ms = round(max(w1_ms), 2) if w1_ms else 0.0
    last_ms = round(statistics.median(w2_ms), 2) if w2_ms else first_ms
    delta_ms = round(max(0.0, first_ms - last_ms), 2)
    cold_spike = bool(ok_cnt > 0 and delta_ms > thresh)
    if cold_spike:
        print(
            f"MM_COLD_START_SPIKE: stage={arm or 'gpu_sweep'} first_frame_ms={first_ms} "
            f"last_frame_ms={last_ms} delta_ms={delta_ms} threshold_ms={thresh} "
            f"frames={ok_cnt}/{total_frames} wall={wall_s}s",
            flush=True,
        )
    return {
        "mm_warmup_mode": "post_readiness_router_fanout",
        "mm_warmup_per_prefill": per_p,
        "mm_warmup_num_prefill_instances": n_p,
        "mm_warmup_frames": total_frames,
        "mm_warmup_ok": ok_cnt,
        "mm_warmup_errors": total_frames - ok_cnt,
        "mm_warmup_resolution": "320x180",
        "mm_warmup_first_frame_ms": first_ms,
        "mm_warmup_last_frame_ms": last_ms,
        "mm_warmup_cold_delta_ms": delta_ms,
        "mm_warmup_cold_spike": cold_spike,
        "mm_warmup_cold_spike_threshold_ms": thresh,
        "mm_warmup_wall_s": wall_s,
    }


async def main() -> None:
    if aiohttp is None:
        raise SystemExit("gpu_fair_sweep requires `aiohttp` (pip install aiohttp)")

    ap = argparse.ArgumentParser()
    ap.add_argument("--rs-url", required=True)
    ap.add_argument("--arm", required=True, help="arm label, e.g. apc_abc6 / sr_bring")
    ap.add_argument("--fault-leave-inst", default="")
    ap.add_argument("--fault-leave-ip", default="127.0.0.1")
    ap.add_argument("--fault-leave-port", type=int, default=22553)
    ap.add_argument("--seed", type=int, default=20261224)
    ap.add_argument("--tenants", type=int, default=32)
    ap.add_argument("--zipf-alpha", type=float, default=1.30)
    ap.add_argument("--warmup-reqs", type=int, default=24)
    ap.add_argument(
        "--mm-warmup-per-prefill",
        type=int,
        default=2,
        help="Post-readiness, pre-Phase-1 multimodal PNG warmup frames per Prefill instance (default 2; 0=off)",
    )
    ap.add_argument(
        "--mm-warmup-num-prefills",
        type=int,
        default=0,
        help="Explicit Prefill instance count for MM warmup (0=auto-infer from --topology, fallback 4)",
    )
    ap.add_argument(
        "--gpu-indices",
        default="",
        help="Comma-separated GPU indices actually running the engines; restricts the "
        "power denominator. Empty means all visible GPUs (then verify sampled_gpu_count).",
    )
    ap.add_argument("--out", required=True)
    ap.add_argument("--archive-dir", default="", help="Run-Manifest archive dir (mandatory for delivery)")
    ap.add_argument("--run-id", default="")
    ap.add_argument("--git-sha", default="")
    ap.add_argument("--hw-profile", default="")
    ap.add_argument("--image-tag", default="")
    ap.add_argument("--topology", default="")
    ap.add_argument("--params-json", default="{}")
    args = ap.parse_args()

    gpu_set = (
        {int(x) for x in args.gpu_indices.split(",") if x.strip()}
        if args.gpu_indices
        else None
    )

    wl = build_workload(args.seed, args.tenants, args.zipf_alpha)
    conn = aiohttp.TCPConnector(limit=256)
    async with aiohttp.ClientSession(connector=conn) as sess:
        short_w = make_text(80, "nixl_warm")
        for i in range(args.warmup_reqs):
            r = await one_req(sess, args.rs_url, short_w, f"warm {i}", 8)
            if not r["ok"]:
                print(f"WARM_WARN_{i}: {r}", flush=True)
        print("WARMUP_DONE", flush=True)

        from infer_rsi.bench.cc_stage_score import infer_num_prefill_instances

        n_prefills = infer_num_prefill_instances(
            args.hw_profile, args.topology, num_dies=4, explicit=args.mm_warmup_num_prefills
        )
        mm_warm = await run_mm_warmup(
            sess,
            args.rs_url,
            mm_warmup_per_prefill=args.mm_warmup_per_prefill,
            num_prefillers=n_prefills,
            arm=args.arm,
        )
        print("MM_WARMUP_GPU:", json.dumps(mm_warm), flush=True)

        fault_res: dict[str, Any] = {}

        async def do_fault_leave() -> None:
            if not args.fault_leave_inst:
                return
            body = {
                "instance_names": [args.fault_leave_inst],
                "expected_routes": {
                    args.fault_leave_inst: {
                        "ip": args.fault_leave_ip,
                        "port": args.fault_leave_port,
                        "role": "decode",
                    }
                },
            }
            t0 = time.perf_counter()
            async with sess.post(
                f"{args.rs_url}/cluster/instance/leave/conditional",
                json=body,
                timeout=aiohttp.ClientTimeout(total=30),
            ) as r:
                fault_res["status"] = r.status
                fault_res["body"] = (await r.text())[:200]
                fault_res["ms"] = round((time.perf_counter() - t0) * 1000.0, 1)
            print("FAULT_LEAVE_RESULT:", json.dumps(fault_res), flush=True)

        r1 = await run_phase(sess, args.rs_url, "P1_zipf32_10k_c64", wl["p1"], 64, gpu_indices=gpu_set)
        r2 = await run_phase(sess, args.rs_url, "P2_cockpit_4k_c64", wl["p2"], 64, gpu_indices=gpu_set)
        r3 = await run_phase(
            sess,
            args.rs_url,
            "P3_snapback_fault_c48",
            wl["p3"],
            48,
            fault_cb=do_fault_leave if args.fault_leave_inst else None,
            gpu_indices=gpu_set,
        )

    out = {"arm": args.arm, "metadata": mm_warm, "phases": [r1, r2, r3], "fault_leave": fault_res}
    Path(args.out).write_text(json.dumps(out, indent=2, ensure_ascii=False))
    print(f"SAVED_GPU_SWEEP: {args.out}", flush=True)

    if args.archive_dir and args.run_id:
        from infer_rsi.ops.run_archive import archive_run_manifest

        params = json.loads(args.params_json or "{}")
        params.update(
            {
                "topology": args.topology,
                "arm": args.arm,
                "seed_base": args.seed,
                "tenants": args.tenants,
                "zipf_alpha": args.zipf_alpha,
                "warmup_reqs": args.warmup_reqs,
                "mm_warmup_mode": mm_warm["mm_warmup_mode"],
                "mm_warmup_per_prefill": mm_warm["mm_warmup_per_prefill"],
                "mm_warmup_frames": mm_warm["mm_warmup_frames"],
                "mm_warmup_num_prefill_instances": mm_warm["mm_warmup_num_prefill_instances"],
                "rs_url": args.rs_url,
            }
        )
        archive_run_manifest(
            run_id=args.run_id,
            script_id="gpu_fair_sweep",
            code_provenance={"repo": "vllm", "git_sha": args.git_sha},
            hardware_fingerprint={
                "hardware_profile": args.hw_profile,
                "image_tag": args.image_tag,
                "model_id": MODEL,
            },
            params_snapshot=params,
            result_summary=out,
            archive_dir=args.archive_dir,
        )
        print(f"ARCHIVED_RUN_MANIFEST: {args.run_id}", flush=True)


def _cli_impl(argv: list[str] | None = None) -> int:
    asyncio.run(main())
    return 0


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
