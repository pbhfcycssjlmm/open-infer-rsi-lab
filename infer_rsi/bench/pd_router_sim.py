# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Physically calibrated, zero-dependency discrete-event PD router simulator.

Models finite per-die LRU HBM prefix caches, real inflight request occupancy
(calibrated to silicon: ~25ms warm Prefill vs ~1,200ms cold Prefill vs ~6,000ms
Decode occupancy), and bounded-load spillover across N=8..128 nodes comparing:
  1. ``least-total-load``  — load-only P & D routing (prefix-blind baseline)
  2. ``apc-kv-aware``      — symmetric KV-aware bounded routing (identical P/D slack)
  3. ``sticky-dual``       — stateless consistent hash on both P & D (no spill)
  4. ``sr-bring``            — state-asymmetric bounded-load dual-pool co-routing
                               (zero-skew LRU home + high P_slack + tight D_slack
                               + bitwise warm-shadow cascade + non-destructive snapback)
  5. ``entropy-auto-fanout`` — online sliding-window top-1 concentration gate: engages
                               balanced-replica P+D fanout when top-1 share >= 60%
                               (shared-schema cockpit) and stays pure ``sr-bring`` under
                               multi-tenant Zipf / Mooncake FAST'25 traces.
"""
from __future__ import annotations

import argparse
from collections import Counter, OrderedDict, deque
from dataclasses import dataclass, field
import heapq
import json
import math
from pathlib import Path
import random
from typing import Any, Iterable

_STRATEGIES = (
    "least-total-load",
    "apc-kv-aware",
    "sticky-dual",
    "sr-bring",
    "entropy-auto-fanout",
)


@dataclass(frozen=True)
class SimConfig:
    n_nodes: int = 16
    p_frac: float = 0.5
    n_requests: int = 4000
    zipf_s: float = 1.30
    n_tenants: int = 0                  # 0 => auto-scale working set to 1.87x single-die HBM
    die_lru_slots: int = 40             # prefixes fitting in 1 die HBM (e.g., ~988K/24K)
    prefill_tokens: int = 15360
    decode_tokens: int = 256
    warm_p_ms: float = 25.0             # warm APC hit Prefill latency
    cold_p_ms: float = 1200.0           # cold miss Prefill recompute (~48x warm)
    decode_ms: float = 6000.0           # Decode occupancy (~240x warm Prefill)
    target_d_conc: int = 16             # steady inflight requests per Decode die
    p_slack: int = 32
    d_slack: int = 4
    sym_slack: int = 4                  # symmetric KV-aware slack applied to both P & D
    hot_prefix_threshold: int = 8
    concentration_threshold: float = 0.60
    concentration_disarm: float = 0.45
    concentration_window: int = 64
    die_block_slots: int = 2048         # ~1.05M tok/die at 512-tok blocks (Mooncake FAST25)
    kv_transfer_cost_per_token: float = 1.0
    seed: int = 1234

    @property
    def n_p(self) -> int:
        return max(1, int(round(self.n_nodes * self.p_frac)))

    @property
    def n_d(self) -> int:
        return max(1, self.n_nodes - self.n_p)

    @property
    def eff_tenants(self) -> int:
        if self.n_tenants > 0:
            return self.n_tenants
        # Working set = 1.87x single-die HBM (scaled with cluster, capped at 0.72*pool)
        return min(max(self.die_lru_slots * 2, int(self.n_d * self.die_lru_slots * 0.45)), 2048)


def _zipf_weights(n: int, s: float) -> list[float]:
    if s <= 0:
        return [1.0] * n
    return [1.0 / ((rank + 1) ** s) for rank in range(n)]


def _sample_requests(cfg: SimConfig) -> list[tuple[float, int]]:
    rng = random.Random(cfg.seed)
    nt = cfg.eff_tenants
    weights = _zipf_weights(nt, cfg.zipf_s)
    tenants = list(range(nt))
    # Arrival rate scales linearly with Decode pool capacity so inflight ~= target_d_conc * n_d
    mean_iat = cfg.decode_ms / max(1.0, float(cfg.n_d * cfg.target_d_conc))
    out: list[tuple[float, int]] = []
    t = 0.0
    for _ in range(cfg.n_requests):
        t += rng.expovariate(1.0 / mean_iat)
        out.append((t, rng.choices(tenants, weights=weights, k=1)[0]))
    return out


@dataclass
class _Die:
    lru: OrderedDict[int, None] = field(default_factory=OrderedDict)
    active: int = 0
    total_reqs: int = 0
    free_at: float = 0.0
    home_count: int = 0

    def has(self, k: int) -> bool:
        return k in self.lru

    def touch(self, k: int, cap: int) -> None:
        if k in self.lru:
            self.lru.move_to_end(k)
        else:
            self.lru[k] = None
            if len(self.lru) > cap:
                self.lru.popitem(last=False)


def _argmin_active(dies: list[_Die]) -> int:
    return min(range(len(dies)), key=lambda i: (dies[i].active, dies[i].total_reqs, i))


def _hrw_pick(key: int, candidates: list[int], dies: list[_Die]) -> int:
    return min(
        candidates,
        key=lambda i: (dies[i].active, ((key * 0x9E3779B185EBCA87 + i * 0xBF58476D1CE4E5B9) >> 16) & 0xFFFF),
    )


def _simulate(strategy: str, cfg: SimConfig, requests: list[tuple[float, int]]) -> dict[str, float]:
    P = [_Die() for _ in range(cfg.n_p)]
    D = [_Die() for _ in range(cfg.n_d)]
    p_home: dict[int, int] = {}
    d_home: dict[int, int] = {}
    d_shadows: dict[int, set[int]] = {}
    p_fanout_rr: dict[int, int] = {}
    d_fanout_rr: dict[int, int] = {}
    win: deque[int] = deque()
    win_cnt: Counter[int] = Counter()
    fanout_armed = False
    p_events: list[tuple[float, int]] = []
    d_events: list[tuple[float, int]] = []
    p_hits = d_hits = 0
    transfer_tokens = 0
    p_waits: list[float] = []
    d_peaks: list[int] = [0] * cfg.n_d
    cap = cfg.die_lru_slots

    for arrival, key in requests:
        while p_events and p_events[0][0] <= arrival:
            _, idx = heapq.heappop(p_events)
            P[idx].active = max(0, P[idx].active - 1)
        while d_events and d_events[0][0] <= arrival:
            _, idx = heapq.heappop(d_events)
            D[idx].active = max(0, D[idx].active - 1)

        top_key = -1
        if strategy == "entropy-auto-fanout":
            win.append(key)
            win_cnt[key] += 1
            if len(win) > cfg.concentration_window:
                old = win.popleft()
                win_cnt[old] -= 1
                if win_cnt[old] <= 0:
                    del win_cnt[old]
            if len(win) >= min(16, cfg.concentration_window):
                top_key, top_c = win_cnt.most_common(1)[0]
                share = top_c / len(win)
                if not fanout_armed and share >= cfg.concentration_threshold:
                    fanout_armed = True
                elif fanout_armed and share < cfg.concentration_disarm:
                    fanout_armed = False

        min_p = min(x.active for x in P)
        min_d = min(x.active for x in D)
        auto_hot = strategy == "entropy-auto-fanout" and fanout_armed and key == top_key

        # ---- Prefill routing ----
        if strategy == "least-total-load":
            p = _argmin_active(P)
        elif strategy == "sticky-dual":
            p = (key * 2654435761) % cfg.n_p
        elif strategy == "apc-kv-aware":
            holders = [i for i in range(cfg.n_p) if P[i].has(key) and P[i].active <= min_p + cfg.sym_slack]
            p = min(holders, key=lambda i: (P[i].active, i)) if holders else _argmin_active(P)
        elif auto_hot:
            cold = [i for i in range(cfg.n_p) if not P[i].has(key)]
            if cold:
                p = min(cold, key=lambda i: (P[i].active, i))
            else:
                rr = p_fanout_rr.get(key, 0) % cfg.n_p
                p_fanout_rr[key] = rr + 1
                p = min(range(cfg.n_p), key=lambda i: (P[i].active, (i - rr) % cfg.n_p))
        elif strategy in ("sr-bring", "entropy-auto-fanout"):
            if key not in p_home:
                h = min(range(cfg.n_p), key=lambda i: (P[i].home_count, P[i].active, i))
                p_home[key] = h
                P[h].home_count += 1
            h = p_home[key]
            if P[h].active <= min_p + cfg.p_slack:
                p = h
            else:
                elig = [i for i in range(cfg.n_p) if P[i].active <= min_p + cfg.p_slack]
                p = _hrw_pick(key, elig or list(range(cfg.n_p)), P)
        else:
            raise ValueError(f"unknown strategy {strategy!r}")

        p_hit = P[p].has(key)
        if p_hit:
            p_hits += 1
        p_svc = cfg.warm_p_ms if p_hit else cfg.cold_p_ms
        # Concurrency on a single P die serializes prefill compute
        p_start = max(arrival, P[p].free_at)
        p_finish = p_start + p_svc
        p_waits.append(p_finish - arrival)
        P[p].free_at = p_finish
        P[p].active += 1
        P[p].total_reqs += 1
        P[p].touch(key, cap)
        heapq.heappush(p_events, (p_finish, p))

        # ---- Decode routing ----
        if strategy == "least-total-load":
            d = _argmin_active(D)
        elif strategy == "sticky-dual":
            d = (key * 40503 + 17) % cfg.n_d
        elif strategy == "apc-kv-aware":
            holders = [i for i in range(cfg.n_d) if D[i].has(key) and D[i].active <= min_d + cfg.sym_slack]
            d = min(holders, key=lambda i: (D[i].active, i)) if holders else _argmin_active(D)
        elif auto_hot:
            cold = [i for i in range(cfg.n_d) if not D[i].has(key)]
            if cold:
                d = min(cold, key=lambda i: (D[i].active, i))
            else:
                rr = d_fanout_rr.get(key, 0) % cfg.n_d
                d_fanout_rr[key] = rr + 1
                d = min(range(cfg.n_d), key=lambda i: (D[i].active, (i - rr) % cfg.n_d))
        elif strategy in ("sr-bring", "entropy-auto-fanout"):
            if key not in d_home:
                h = min(range(cfg.n_d), key=lambda i: (D[i].home_count, D[i].active, i))
                d_home[key] = h
                D[h].home_count += 1
            h = d_home[key]
            if D[h].active <= min_d + cfg.d_slack:
                d = h
            else:
                sh = [s for s in d_shadows.get(key, ()) if D[s].has(key) and D[s].active <= min_d + cfg.d_slack]
                if sh:
                    d = min(sh, key=lambda i: (D[i].active, i))
                else:
                    elig = [i for i in range(cfg.n_d) if D[i].active <= min_d + cfg.d_slack]
                    d = _hrw_pick(key, elig or list(range(cfg.n_d)), D)
                    d_shadows.setdefault(key, set()).add(d)
        else:
            raise ValueError(strategy)

        d_hit = D[d].has(key)
        if d_hit:
            d_hits += 1
        else:
            transfer_tokens += cfg.prefill_tokens
        D[d].active += 1
        D[d].total_reqs += 1
        if D[d].active > d_peaks[d]:
            d_peaks[d] = D[d].active
        D[d].touch(key, cap)
        heapq.heappush(d_events, (p_finish + cfg.decode_ms, d))

    n = len(requests)
    mean_d = sum(x.total_reqs for x in D) / max(1, cfg.n_d)
    d_cv = math.sqrt(sum((x.total_reqs - mean_d) ** 2 for x in D) / max(1, cfg.n_d)) / max(1e-6, mean_d)
    d_peak_ratio = max(d_peaks) / max(1.0, sum(d_peaks) / max(1, cfg.n_d))
    waits_sorted = sorted(p_waits)
    q_p95 = waits_sorted[int(round(0.95 * (len(waits_sorted) - 1)))] if waits_sorted else 0.0
    max_transfer = cfg.prefill_tokens * n * cfg.kv_transfer_cost_per_token
    return {
        "p_hit": round(p_hits / n, 4) if n else 0.0,
        "d_hit": round(d_hits / n, 4) if n else 0.0,
        "d_skew": round(d_peak_ratio, 4),
        "rdma_ratio": round(transfer_tokens * cfg.kv_transfer_cost_per_token / max_transfer, 4) if max_transfer else 0.0,
        "queue_p95_ms": round(q_p95, 2),
    }


from infer_rsi.bench.pd_router_trace import load_fast25_trace, simulate_trace


def run_trace_sim(
    strategy: str,
    records: Iterable[dict[str, Any]],
    cfg: SimConfig | None = None,
    *,
    ts_scale_ms: float = 1.0,
) -> dict[str, float]:
    c = cfg or SimConfig()
    return simulate_trace(strategy, c, list(records), ts_scale_ms=ts_scale_ms)


def run_sim(strategy: str, cfg: SimConfig | None = None) -> dict[str, float]:
    c = cfg or SimConfig()
    return _simulate(strategy, c, _sample_requests(c))


def compare_strategies(cfg: SimConfig | None = None) -> dict[str, dict[str, float]]:
    c = cfg or SimConfig()
    reqs = _sample_requests(c)
    return {s: _simulate(s, c, reqs) for s in _STRATEGIES}


def sweep(
    nodes: Iterable[int] = (8, 16, 32, 64, 128),
    zipf: Iterable[float] = (0.0, 1.0, 1.30, 1.35),
    n_requests: int = 4000,
    seed: int = 1234,
) -> dict[str, object]:
    ns = [int(n) for n in nodes]
    zs = [float(z) for z in zipf]
    results: dict[str, dict[str, dict[str, dict[str, float]]]] = {}
    for n in ns:
        nk = f"N{n}"
        results[nk] = {}
        for z in zs:
            cfg = SimConfig(n_nodes=n, zipf_s=z, n_requests=n_requests, seed=seed)
            results[nk][f"zipf{z:.2f}"] = compare_strategies(cfg)
    return {"nodes": ns, "zipf": zs, "n_requests": n_requests, "seed": seed, "results": results}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Physically calibrated discrete-event PD router simulator")
    ap.add_argument("--nodes", default="8,16,32,64,128")
    ap.add_argument("--zipf", default="0,1.0,1.30,1.35")
    ap.add_argument("--trace", default="", help="Mooncake FAST'25 JSONL trace path")
    ap.add_argument("--requests", type=int, default=4000)
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args(argv)
    ns = [int(x) for x in args.nodes.split(",") if x.strip()]
    if args.trace:
        recs = load_fast25_trace(args.trace)
        out = {f"N{n}": {s: run_trace_sim(s, recs, SimConfig(n_nodes=n, seed=args.seed)) for s in _STRATEGIES} for n in ns}
        print(json.dumps(out, indent=2))
        return 0
    zs = [float(x) for x in args.zipf.split(",") if x.strip()]
    res = sweep(ns, zs, n_requests=args.requests, seed=args.seed)
    if args.json:
        print(json.dumps(res, indent=2))
    else:
        for nk, zmap in res["results"].items():  # type: ignore[union-attr]
            for zk, smap in zmap.items():
                print(f"== {nk} {zk} ==")
                for s, m in smap.items():
                    print(
                        f"  {s:<20} P-Hit={m['p_hit']:.3f} D-Hit={m['d_hit']:.3f} "
                        f"D-PeakSkew={m['d_skew']:.2f}x RDMA={m['rdma_ratio']:.3f} P-TTFT95={m['queue_p95_ms']:.0f}ms"
                    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
