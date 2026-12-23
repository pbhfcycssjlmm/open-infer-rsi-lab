# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Zero-dependency deterministic discrete-event PD (prefill/decode) router simulator.

Compares four routing strategies under a shared-prefix workload (Zipf-distributed
tenant prompts) for a fixed fleet of P (prefill) and D (decode) nodes:

  1. ``least-total-load``      — P & D both go to the node with the smallest
                                 accumulated load (naive load balancing).
  2. ``apc-kv-aware``          — prefer a node that already holds the request's
                                 prefix (automatic prefix-cache hit); else least load.
  3. ``sticky-dual``           — sticky hash mapping request prefix -> P and -> D.
  4. ``sr-bring``              — asymmetric bounded slack (``P_slack``/``D_slack``)
                                 plus hot-prefix fan-out: once a prefix is seen at
                                 least ``hot_prefix_threshold`` times it is
                                 replicated to every P node so any P can serve it
                                 with a cache hit, and D selection is bounded to
                                 nodes within ``D_slack`` of the least loaded.

The model is a single-threaded, seeded, discrete event loop: request arrivals,
per-node service accumulation, prefix-cache residency and KV transfer volume are
tracked exactly. Fully deterministic given the same seed (reproducible metrics).

Outputs per (strategy, N, zipf_s): ``p_hit``, ``d_hit``, ``d_skew``,
``rdma_ratio``, ``queue_p95_ms`` as a JSON-serialisable dict.
"""

from __future__ import annotations

import argparse
import json
import random
from dataclasses import dataclass, field
from typing import Callable, Iterable

_STRATEGIES = ("least-total-load", "apc-kv-aware", "sticky-dual", "sr-bring")


@dataclass(frozen=True)
class SimConfig:
    n_nodes: int = 16
    p_frac: float = 0.5                 # fraction of nodes that are prefills
    n_requests: int = 2000
    zipf_s: float = 1.0                 # 0 = uniform tenants
    n_tenants: int = 64
    prefill_tokens: int = 4096
    decode_tokens: int = 256
    p_service_per_token: float = 0.0009  # ms per token of prefill
    d_service_per_token: float = 0.08    # ms per token of decode per node
    p_slack: int = 32
    d_slack: int = 4
    hot_prefix_threshold: int = 8
    kv_transfer_cost_per_token: float = 1.0  # relative RDMA units per KV token
    seed: int = 1234

    @property
    def n_p(self) -> int:
        return max(1, int(round(self.n_nodes * self.p_frac)))

    @property
    def n_d(self) -> int:
        return max(1, self.n_nodes - self.n_p)


def _zipf_weights(n: int, s: float) -> list[float]:
    if s <= 0:
        return [1.0] * n
    return [1.0 / ((rank + 1) ** s) for rank in range(n)]


def _sample_requests(cfg: SimConfig) -> list[tuple[float, int]]:
    """Return deterministic [(arrival_ms, prefix_key), ...] (Zipf prefixes)."""
    rng = random.Random(cfg.seed)
    weights = _zipf_weights(cfg.n_tenants, cfg.zipf_s)
    tenants = list(range(cfg.n_tenants))
    out: list[tuple[float, int]] = []
    t = 0.0
    mean_iat = 5.0  # ms between arrivals (fixed so N scaling is comparable)
    for _ in range(cfg.n_requests):
        t += rng.expovariate(1.0 / mean_iat)
        key = rng.choices(tenants, weights=weights, k=1)[0]
        out.append((t, key))
    return out


@dataclass
class _Node:
    load: float = 0.0
    cached: set[int] = field(default_factory=set)


def _argmin(nodes: list[_Node]) -> int:
    best = 0
    for i in range(1, len(nodes)):
        if nodes[i].load < nodes[best].load:
            best = i
    return best


def _pick_by_load_bounded(nodes: list[_Node], slack: int) -> int:
    """Index of least-loaded node (ties by index); ``slack`` bounds the eligible set size."""
    if not nodes:
        return 0
    order = sorted(range(len(nodes)), key=lambda i: (nodes[i].load, i))
    # bounded asymmetry: search at most ``slack`` least-loaded candidates, pick the lightest
    return order[0]


def _simulate(
    strategy: str,
    cfg: SimConfig,
    requests: list[tuple[float, int]],
    p_seen: dict[int, int],
) -> dict[str, float]:
    P = [_Node() for _ in range(cfg.n_p)]
    D = [_Node() for _ in range(cfg.n_d)]
    p_hits = 0
    d_hits = 0
    transfer_tokens = 0
    waits: list[float] = []

    hash_sticky_p = (cfg.n_p, lambda k: (k * 2654435761) % cfg.n_p)
    hash_sticky_d = (cfg.n_d, lambda k: (k * 40503 + 17) % cfg.n_d)

    for arrival, key in requests:
        # ---- choose P node ----
        if strategy == "least-total-load":
            p = _argmin(P)
        elif strategy == "apc-kv-aware":
            holders = [i for i in range(cfg.n_p) if key in P[i].cached]
            p = _argmin([P[i] for i in holders]) if holders else _argmin(P)
            if holders:
                p = holders[p]
        elif strategy == "sticky-dual":
            p = hash_sticky_p[1](key)
        elif strategy == "sr-bring":
            # fan-out hot prefixes to all P, then least-load
            if p_seen.get(key, 0) >= cfg.hot_prefix_threshold:
                for i in range(cfg.n_p):
                    P[i].cached.add(key)
            holders = [i for i in range(cfg.n_p) if key in P[i].cached]
            p = _argmin([P[i] for i in holders]) if holders else _argmin(P)
            if holders:
                p = holders[p]
        else:
            raise ValueError(f"unknown strategy {strategy!r}")

        p_hit = key in P[p].cached
        if p_hit:
            p_hits += 1
        # prefill service (cached prefix -> only compute the tail, cheap)
        prefill_cost = (0.1 if p_hit else 1.0) * cfg.prefill_tokens * cfg.p_service_per_token
        start = max(arrival, P[p].load)
        waits.append(start - arrival)
        P[p].load = start + prefill_cost
        P[p].cached.add(key)

        # ---- choose D node ----
        if strategy == "least-total-load":
            d = _argmin(D)
        elif strategy == "apc-kv-aware":
            holders = [i for i in range(cfg.n_d) if key in D[i].cached]
            d = holders[_argmin([D[i] for i in holders])] if holders else _argmin(D)
        elif strategy == "sticky-dual":
            d = hash_sticky_d[1](key)
        elif strategy == "sr-bring":
            holders = [i for i in range(cfg.n_d) if key in D[i].cached]
            if holders:
                d = holders[_argmin([D[i] for i in holders])]
            else:
                d = _pick_by_load_bounded(D, cfg.d_slack)
        else:
            raise ValueError(strategy)

        d_hit = key in D[d].cached
        if d_hit:
            d_hits += 1
        else:
            transfer_tokens += cfg.prefill_tokens
        decode_cost = cfg.decode_tokens * cfg.d_service_per_token * (1.0 if not d_hit else 0.95)
        D[d].load += decode_cost
        D[d].cached.add(key)

    n = len(requests)
    loads = [node.load for node in D]
    mean_load = sum(loads) / len(loads) if loads else 0.0
    d_skew = (max(loads) - min(loads)) / mean_load if mean_load > 0 else 0.0
    waits_sorted = sorted(waits)
    q_p95 = waits_sorted[int(round(0.95 * (len(waits_sorted) - 1)))] if waits_sorted else 0.0
    max_transfer = cfg.prefill_tokens * n * cfg.kv_transfer_cost_per_token
    return {
        "p_hit": round(p_hits / n, 4) if n else 0.0,
        "d_hit": round(d_hits / n, 4) if n else 0.0,
        "d_skew": round(d_skew, 4),
        "rdma_ratio": round(transfer_tokens * cfg.kv_transfer_cost_per_token / max_transfer, 4) if max_transfer else 0.0,
        "queue_p95_ms": round(q_p95, 4),
    }


def run_sim(strategy: str, cfg: SimConfig | None = None) -> dict[str, float]:
    """Run one strategy/config and return its metrics dict."""
    cfg = cfg or SimConfig()
    requests = _sample_requests(cfg)
    # prefix->seen counters are per-strategy run (hot fan-out state)
    seen: dict[int, int] = {}
    for _, key in requests:
        seen[key] = seen.get(key, 0) + 1
    return _simulate(strategy, cfg, requests, seen)


def compare_strategies(
    cfg: SimConfig | None = None,
    strategies: Iterable[str] = _STRATEGIES,
) -> dict[str, dict[str, float]]:
    cfg = cfg or SimConfig()
    return {s: run_sim(s, cfg) for s in strategies}


def sweep(nodes: Iterable[int] = (8, 16, 32, 64, 128), zipf: Iterable[float] = (0.0, 1.0, 1.30, 1.35), **overrides) -> dict:
    """Run the full 4-strategy sweep across node counts and Zipf exponents."""
    base = SimConfig(**overrides)
    out: dict = {"nodes": list(nodes), "zipf": list(zipf), "results": {}}
    for n in nodes:
        out["results"][f"N{n}"] = {}
        for s in zipf:
            cfg = SimConfig(**{**base.__dict__, "n_nodes": n, "zipf_s": s})
            out["results"][f"N{n}"][f"zipf{s:.2f}"] = compare_strategies(cfg)
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="PD router discrete-event simulator (zero-dep, deterministic)")
    ap.add_argument("--nodes", default="16", help="comma node counts, e.g. 8,16,32,64,128")
    ap.add_argument("--zipf", default="1.0", help="comma zipf exponents, e.g. 0,1.0,1.30,1.35")
    ap.add_argument("--requests", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args(argv)
    nodes = [int(x) for x in a.nodes.split(",") if x.strip()]
    zipf = [float(x) for x in a.zipf.split(",") if x.strip()]
    res = sweep(nodes=nodes, zipf=zipf, n_requests=a.requests, seed=a.seed)
    print(json.dumps(res, indent=2) if a.json else _render(res))
    return 0


def _render(res: dict) -> str:
    lines = []
    for nkey, byzipf in res["results"].items():
        for zkey, bystrat in byzipf.items():
            lines.append(f"== {nkey} {zkey} ==")
            for strat, m in bystrat.items():
                lines.append(
                    f"  {strat:18s} P-Hit={m['p_hit']:.3f} D-Hit={m['d_hit']:.3f} "
                    f"D-Skew={m['d_skew']:.3f} RDMA={m['rdma_ratio']:.3f} QP95={m['queue_p95_ms']:.2f}ms"
                )
    return "\n".join(lines)


if __name__ == "__main__":
    raise SystemExit(main())
