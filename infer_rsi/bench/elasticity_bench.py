# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CC-Elasticity Bench v1.0: Black-box resilience benchmarks for production cloud serving.

Covers three real production stress phenomena omitted by steady-state ladders:
  1. `dual_surge_scaleout`: P+D simultaneous overload -> Wakeup scale-out recovery time & 0-error gate.
  2. `fast_jitter_anti_thrash`: Rapid 3s alternating P/D spikes -> verifies zero thrashing rebinds.
  3. `overload_qos_shedding`: 2x capacity flood mixing high/bulk priority -> verifies high-prio SLA >= 95% + clean 429s.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import statistics
import time
import urllib.request
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

SCENARIOS = ("dual_surge_scaleout", "fast_jitter_anti_thrash", "overload_qos_shedding")


@dataclass
class WaveSpec:
    wave_id: str
    start_s: float
    duration_s: float
    concurrency: int
    prompt_tokens: int
    max_tokens: int
    priority: str = "high"  # "high" | "bulk"
    kind: str = "mixed"  # "prefill_spike" | "decode_spike" | "dual_surge" | "steady"


def build_scenario_waves(
    scenario: str,
    *,
    base_concurrency: int = 32,
    surge_multiplier: float = 2.0,
) -> list[WaveSpec]:
    """Deterministically generate time-axis workload waves for a resilience scenario."""
    if scenario not in SCENARIOS:
        raise ValueError(f"Unknown elasticity scenario: {scenario!r} (expected one of {SCENARIOS})")
    base_c = max(4, int(base_concurrency))
    surge_c = max(base_c + 4, int(round(base_c * surge_multiplier)))

    if scenario == "dual_surge_scaleout":
        return [
            WaveSpec("steady_baseline", 0.0, 20.0, base_c, 2048, 96, "high", "steady"),
            WaveSpec("dual_pd_surge_p", 20.0, 45.0, surge_c // 2, 8192, 64, "high", "dual_surge"),
            WaveSpec("dual_pd_surge_d", 20.0, 45.0, surge_c - surge_c // 2, 512, 256, "high", "dual_surge"),
            WaveSpec("post_surge_cooldown", 65.0, 15.0, base_c, 2048, 96, "high", "steady"),
        ]

    if scenario == "fast_jitter_anti_thrash":
        waves: list[WaveSpec] = []
        t = 0.0
        for idx in range(12):
            if idx % 2 == 0:
                waves.append(WaveSpec(f"p_jitter_{idx}", t, 3.0, base_c, 6144, 32, "high", "prefill_spike"))
            else:
                waves.append(WaveSpec(f"d_jitter_{idx}", t, 3.0, base_c, 256, 192, "high", "decode_spike"))
            t += 3.0
        return waves

    # overload_qos_shedding: 60% high-priority online + 40% bulk batch at 2x capacity
    high_c = max(4, int(round(surge_c * 0.60)))
    bulk_c = max(4, surge_c - high_c)
    return [
        WaveSpec("online_high_prio", 0.0, 35.0, high_c, 1536, 96, "high", "steady"),
        WaveSpec("bulk_flood", 5.0, 25.0, bulk_c, 6144, 192, "bulk", "dual_surge"),
    ]


@dataclass
class ReqSample:
    wave_id: str
    priority: str
    sent_s: float
    done_s: float
    status: int
    ttft_ms: float
    tpot_ms: float
    ok: bool


def evaluate_elasticity_results(
    scenario: str,
    samples: list[ReqSample],
    *,
    rebind_count_delta: int = 0,
    scaleout_recovery_s: float | None = None,
    ttft_sla_ms: float = 1500.0,
    tpot_sla_ms: float = 35.0,
) -> dict[str, Any]:
    """Compute scenario-specific pass/fail gates from black-box request samples."""
    total = len(samples)
    ok_samples = [s for s in samples if s.ok and s.status == 200]
    status_429 = sum(1 for s in samples if s.status == 429)
    hard_errors = sum(1 for s in samples if not s.ok and s.status != 429)

    def _sla_rate(subset: list[ReqSample]) -> float:
        if not subset:
            return 0.0
        passed = sum(
            1 for s in subset
            if s.ok and s.status == 200 and s.ttft_ms <= ttft_sla_ms and s.tpot_ms <= tpot_sla_ms
        )
        return round(passed / len(subset), 4)

    def _p95(vals: list[float]) -> float:
        if not vals:
            return 0.0
        ordered = sorted(vals)
        idx = min(len(ordered) - 1, int(0.95 * (len(ordered) - 1)))
        return round(ordered[idx], 2)

    high_sub = [s for s in samples if s.priority == "high"]
    bulk_sub = [s for s in samples if s.priority == "bulk"]
    high_ok = [s for s in ok_samples if s.priority == "high"]
    high_sla = _sla_rate(high_sub)
    overall_sla = _sla_rate(samples)
    ttft_p95 = _p95([s.ttft_ms for s in ok_samples])
    tpot_p95 = _p95([s.tpot_ms for s in ok_samples])
    high_ttft_p95 = _p95([s.ttft_ms for s in high_ok])
    high_tpot_p95 = _p95([s.tpot_ms for s in high_ok])

    gates: dict[str, bool] = {"zero_5xx_hard_errors": hard_errors == 0}
    if scenario == "dual_surge_scaleout":
        gates["no_blind_tidal_thrash"] = rebind_count_delta == 0
        gates["recovery_within_8s"] = scaleout_recovery_s is not None and scaleout_recovery_s <= 8.0
        gates["high_sla_preserved"] = high_sla >= 0.85
    elif scenario == "fast_jitter_anti_thrash":
        gates["zero_thrash_rebinds"] = rebind_count_delta == 0
        gates["jitter_sla_ge_80pct"] = overall_sla >= 0.80
    elif scenario == "overload_qos_shedding":
        gates["high_prio_sla_ge_95pct"] = high_sla >= 0.95
        gates["bulk_clean_429_shedding"] = (status_429 > 0 or _sla_rate(bulk_sub) >= 0.85) and hard_errors == 0

    return {
        "bench_name": "CC-Elasticity v1.0",
        "scenario": scenario,
        "total_requests": total,
        "ok_200": len(ok_samples),
        "shed_429": status_429,
        "hard_errors": hard_errors,
        "overall_sla_rate": overall_sla,
        "high_priority_sla_rate": high_sla,
        "bulk_priority_sla_rate": _sla_rate(bulk_sub),
        "ttft_p95_ms": ttft_p95,
        "tpot_p95_ms": tpot_p95,
        "high_ttft_p95_ms": high_ttft_p95,
        "high_tpot_p95_ms": high_tpot_p95,
        "rebind_count_delta": rebind_count_delta,
        "scaleout_recovery_s": scaleout_recovery_s,
        "gates": gates,
        "passed": all(gates.values()),
    }


async def _fire_one_request(
    url: str,
    model: str,
    wave: WaveSpec,
    seq_idx: int,
    t0: float,
    timeout_s: float = 90.0,
) -> ReqSample:
    """Send a single streaming OpenAI chat request with X-Priority header and measure TTFT/TPOT."""
    sent_s = time.monotonic() - t0
    pad_words = max(16, int(wave.prompt_tokens * 0.72))
    prompt = f"[{wave.wave_id}-{seq_idx}] " + ("cloud inference elasticity probe " * (pad_words // 4))
    payload = json.dumps(
        {
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": wave.max_tokens,
            "temperature": 0.0,
            "stream": True,
        }
    ).encode("utf-8")

    def _blocking_stream() -> ReqSample:
        req = urllib.request.Request(
            f"{url.rstrip('/')}/v1/chat/completions",
            data=payload,
            headers={"Content-Type": "application/json", "X-Priority": wave.priority},
            method="POST",
        )
        t_req = time.monotonic()
        first_tok_t: float | None = None
        chunks = 0
        try:
            with urllib.request.urlopen(req, timeout=timeout_s) as resp:
                status = getattr(resp, "status", 200)
                for raw_line in resp:
                    if raw_line.startswith(b"data:") and b"[DONE]" not in raw_line:
                        if first_tok_t is None:
                            first_tok_t = time.monotonic()
                        chunks += 1
                done_t = time.monotonic()
                ttft_ms = ((first_tok_t or done_t) - t_req) * 1000.0
                gen_ms = max(0.0, (done_t - (first_tok_t or done_t)) * 1000.0)
                tpot_ms = gen_ms / max(1, chunks - 1) if chunks > 1 else 0.0
                return ReqSample(wave.wave_id, wave.priority, sent_s, done_t - t0, status, ttft_ms, tpot_ms, status == 200)
        except urllib.error.HTTPError as exc:
            return ReqSample(wave.wave_id, wave.priority, sent_s, time.monotonic() - t0, exc.code, 0.0, 0.0, False)
        except Exception:
            return ReqSample(wave.wave_id, wave.priority, sent_s, time.monotonic() - t0, 599, 0.0, 0.0, False)

    return await asyncio.to_thread(_blocking_stream)


def _fetch_router_stats(url: str, timeout_s: float = 3.0) -> dict[str, Any]:
    """Best-effort query of router `/stats` for real tidal rebind and QoS shedding telemetry."""
    try:
        with urllib.request.urlopen(f"{url.rstrip('/')}/stats", timeout=timeout_s) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except Exception:
        return {}


def extract_rebind_total(stats: dict[str, Any]) -> int:
    """Sum `p_to_d_rebinds + d_to_p_rebinds` from router `/stats` JSON (0 if unavailable)."""
    tc = stats.get("tidal_controller") or {}
    return int(tc.get("p_to_d_rebinds", 0)) + int(tc.get("d_to_p_rebinds", 0))


def parse_standby_endpoints(spec: str) -> list[tuple[str, str, int]]:
    """Parse comma-separated `role=host:port` standby endpoints for `dual_surge_scaleout`."""
    out: list[tuple[str, str, int]] = []
    for raw in (spec or "").split(","):
        item = raw.strip()
        if not item:
            continue
        if "=" not in item:
            raise ValueError(f"Invalid standby endpoint {item!r} (expected role=host:port)")
        role, hp = item.split("=", 1)
        role = role.strip().lower()
        if role not in ("prefill", "decode"):
            raise ValueError(f"Unsupported standby role {role!r} (expected prefill|decode)")
        host, port_s = hp.rsplit(":", 1)
        out.append((role, host.strip(), int(port_s)))
    return out


def _post_json(url: str, body: dict[str, Any] | None = None, timeout_s: float = 30.0) -> tuple[int, str]:
    data = b"" if body is None else json.dumps(body).encode("utf-8")
    headers = {"Content-Type": "application/json"} if body is not None else {}
    req = urllib.request.Request(url, data=data, headers=headers, method="POST")
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        return getattr(resp, "status", 200), resp.read().decode("utf-8", errors="replace")


def _pool_pressure_from_stats(stats: dict[str, Any]) -> tuple[float, float, float]:
    """Return `(p_mean_tokens, d_mean_reqs, d_mean_tpot_ms)` from router `/stats`."""
    ps = [x for x in (stats.get("prefillers") or []) if x.get("state") == "live"]
    ds = [x for x in (stats.get("decoders") or []) if x.get("state") == "live"]
    p_tok = sum(max(0.0, float(x.get("active_tokens", 0))) for x in ps) / max(1, len(ps))
    d_req = sum(max(0.0, float(x.get("active_reqs", 0))) for x in ds) / max(1, len(ds))
    tpots = [float(x.get("ewma_tpot_ms", 0.0)) for x in ds if float(x.get("ewma_tpot_ms", 0.0)) > 0.0]
    d_tpot = sum(tpots) / len(tpots) if tpots else 0.0
    return p_tok, d_req, d_tpot


def _wakeup_prewarm_and_join_one(
    router_url: str, model: str, role: str, host: str, port: int
) -> dict[str, Any]:
    """Wake a sleeping vLLM engine, run a 1-token prewarm probe, and join it into the router pool."""
    t0 = time.monotonic()
    _post_json(f"http://{host}:{port}/wake_up", None, timeout_s=30.0)
    t_wake = time.monotonic()
    _post_json(
        f"http://{host}:{port}/v1/chat/completions",
        {"model": model, "messages": [{"role": "user", "content": "warmup"}], "max_tokens": 1, "temperature": 0.0},
        timeout_s=30.0,
    )
    t_warm = time.monotonic()
    _post_json(f"{router_url.rstrip('/')}/instances/add", {"role": role, "host": host, "port": port}, timeout_s=10.0)
    t_join = time.monotonic()
    return {
        "role": role,
        "host": host,
        "port": port,
        "wakeup_s": round(t_wake - t0, 3),
        "prewarm_s": round(t_warm - t_wake, 3),
        "join_s": round(t_join - t_warm, 3),
        "total_s": round(t_join - t0, 3),
    }


async def run_scenario_live(
    url: str,
    model: str,
    scenario: str,
    *,
    base_concurrency: int = 32,
    surge_multiplier: float = 2.0,
    ttft_sla_ms: float = 1500.0,
    tpot_sla_ms: float = 35.0,
    standby_endpoints: list[tuple[str, str, int]] | None = None,
    scaleout_trigger_p_tokens: float = 4000.0,
    scaleout_trigger_d_reqs: float = 10.0,
    scaleout_trigger_tpot_ms: float = 24.0,
) -> dict[str, Any]:
    waves = build_scenario_waves(scenario, base_concurrency=base_concurrency, surge_multiplier=surge_multiplier)
    stats_before = await asyncio.to_thread(_fetch_router_stats, url)
    rebinds_before = extract_rebind_total(stats_before)
    shed_before = int((stats_before.get("admission_control") or {}).get("bulk_shed_429", 0))
    t0 = time.monotonic()
    samples: list[ReqSample] = []
    scaleout_meta: dict[str, Any] = {"triggered": False, "recovery_s": None, "steps": []}
    stop_monitor = asyncio.Event()

    async def _scaleout_watchdog() -> None:
        if scenario != "dual_surge_scaleout" or not standby_endpoints:
            return
        while not stop_monitor.is_set():
            await asyncio.sleep(0.25)
            st = await asyncio.to_thread(_fetch_router_stats, url)
            p_tok, d_req, d_tpot = _pool_pressure_from_stats(st)
            dual_hot = p_tok >= scaleout_trigger_p_tokens and (
                d_req >= scaleout_trigger_d_reqs or d_tpot >= scaleout_trigger_tpot_ms
            )
            if dual_hot:
                t_trig = time.monotonic()
                scaleout_meta["triggered"] = True
                scaleout_meta["trigger_s"] = round(t_trig - t0, 3)
                scaleout_meta["trigger_pressure"] = {
                    "p_mean_tokens": round(p_tok, 1),
                    "d_mean_reqs": round(d_req, 2),
                    "d_mean_tpot_ms": round(d_tpot, 2),
                }
                steps = await asyncio.gather(
                    *[
                        asyncio.to_thread(_wakeup_prewarm_and_join_one, url, model, role, host, port)
                        for role, host, port in standby_endpoints
                    ]
                )
                scaleout_meta["steps"] = list(steps)
                scaleout_meta["recovery_s"] = round(time.monotonic() - t_trig, 3)
                return

    async def _run_wave(w: WaveSpec) -> None:
        delay = w.start_s - (time.monotonic() - t0)
        if delay > 0:
            await asyncio.sleep(delay)
        end_t = t0 + w.start_s + w.duration_s
        seq = 0

        async def _worker(wid: int) -> None:
            nonlocal seq
            while time.monotonic() < end_t:
                seq += 1
                s = await _fire_one_request(url, model, w, seq * 100 + wid, t0)
                samples.append(s)

        await asyncio.gather(*[_worker(i) for i in range(w.concurrency)])

    mon_task = asyncio.create_task(_scaleout_watchdog())
    await asyncio.gather(*[_run_wave(w) for w in waves])
    stop_monitor.set()
    await mon_task
    stats_after = await asyncio.to_thread(_fetch_router_stats, url)
    rebind_delta = max(0, extract_rebind_total(stats_after) - rebinds_before)
    shed_after = int((stats_after.get("admission_control") or {}).get("bulk_shed_429", 0))
    res = evaluate_elasticity_results(
        scenario,
        samples,
        rebind_count_delta=rebind_delta,
        scaleout_recovery_s=scaleout_meta["recovery_s"],
        ttft_sla_ms=ttft_sla_ms,
        tpot_sla_ms=tpot_sla_ms,
    )
    res["router_shed_429_delta"] = max(0, shed_after - shed_before)
    if standby_endpoints:
        res["scaleout_telemetry"] = scaleout_meta
    res["waves"] = [asdict(w) for w in waves]
    return res


def _cli_impl(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="CC-Elasticity Bench v1.0 black-box resilience suite.")
    ap.add_argument("--scenario", choices=SCENARIOS, required=True)
    ap.add_argument("--url", default="")
    ap.add_argument("--model", default="qwen4-35b-a3b")
    ap.add_argument("--base-concurrency", type=int, default=32)
    ap.add_argument("--surge-multiplier", type=float, default=2.0)
    ap.add_argument("--ttft-sla-ms", type=float, default=1500.0)
    ap.add_argument("--tpot-sla-ms", type=float, default=35.0)
    ap.add_argument("--standby-endpoints", default="", help="Comma-separated role=host:port for dual_surge_scaleout")
    ap.add_argument("--scaleout-trigger-p-tokens", type=float, default=4000.0)
    ap.add_argument("--scaleout-trigger-d-reqs", type=float, default=10.0)
    ap.add_argument("--scaleout-trigger-tpot-ms", type=float, default=24.0)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--out", default="")
    args = ap.parse_args(argv)

    if args.dry_run or not args.url:
        waves = [asdict(w) for w in build_scenario_waves(args.scenario, base_concurrency=args.base_concurrency, surge_multiplier=args.surge_multiplier)]
        print(json.dumps({"scenario": args.scenario, "waves": waves}, indent=2, ensure_ascii=False))
        return 0

    result = asyncio.run(
        run_scenario_live(
            args.url,
            args.model,
            args.scenario,
            base_concurrency=args.base_concurrency,
            surge_multiplier=args.surge_multiplier,
            ttft_sla_ms=args.ttft_sla_ms,
            tpot_sla_ms=args.tpot_sla_ms,
            standby_endpoints=parse_standby_endpoints(args.standby_endpoints),
            scaleout_trigger_p_tokens=args.scaleout_trigger_p_tokens,
            scaleout_trigger_d_reqs=args.scaleout_trigger_d_reqs,
            scaleout_trigger_tpot_ms=args.scaleout_trigger_tpot_ms,
        )
    )
    text = json.dumps(result, indent=2, ensure_ascii=False)
    if args.out:
        Path(args.out).write_text(text + "\n", encoding="utf-8")
    print(text)
    return 0 if result["passed"] else 1


def _cli(argv: list[str] | None = None) -> int:
    if os.environ.get("INFER_RSI_PROFILE_LOG"):
        try:
            from infer_rsi.ops.tool_kb_profiler import profile_cli_main
            return profile_cli_main("cc_elasticity_bench", _cli_impl, argv)
        except ImportError:
            pass
    return _cli_impl(argv)


if __name__ == "__main__":
    raise SystemExit(_cli())
