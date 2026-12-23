# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Faithful discrete-event implementations of 5 public SOTA PD/LLM routers for
head-to-head evaluation on real Mooncake FAST'25 traces alongside SR-BRing.

Prior-art attribution (Apache-2.0 / MIT public architectures & papers):
  1. ``dynamo-kv-score``    — NVIDIA Dynamo KV-aware router
                              (score = overlap_weight * matched_blocks - load_weight * active_load)
  2. ``llmd-prefix-scorer`` — llm-d Endpoint Picker (EPP) weighted scorer
                              (w_prefix * hit_frac + w_queue * (1 - norm_active))
  3. ``preble-e2``          — Preble (ICLR'25) E2 compute+queue cost minimizer
                              (argmin_i [wait_i + (1 - hit_frac_i) * cold_svc])
  4. ``sglang-cache-aware`` — SGLang Router cache-aware threshold switch
                              (tree-match when balanced; shortest-queue when imbalanced)
  5. ``aibrix-cache-load``  — AIBrix PR #3701 decode-side prefix affinity + load
                              fallback (bounded single-table prefix-to-pod affinity)
"""
from __future__ import annotations

import heapq
from typing import Any

from infer_rsi.bench.pd_router_sim import SimConfig, _Die, _argmin_active
from infer_rsi.bench.pd_router_trace import _block_prefix_hit, _chain_keys

SOTA_BASELINES: tuple[str, ...] = (
    "dynamo-kv-score",
    "llmd-prefix-scorer",
    "preble-e2",
    "sglang-cache-aware",
    "aibrix-cache-load",
)


def _pick_p_sota(
    strategy: str,
    P: list[_Die],
    hids: list[int],
    ckeys: list[int],
    arrival: float,
    cold_svc: float,
    aibrix_p_map: dict[int, int],
    cfg: SimConfig,
) -> int:
    n_blocks = max(1, len(hids))
    if strategy == "dynamo-kv-score":
        # NVIDIA Dynamo: maximize overlap_weight * overlap_blocks - load_weight * active_reqs
        return max(
            range(len(P)),
            key=lambda i: (2.0 * _block_prefix_hit(P[i], hids) * n_blocks - 4.0 * P[i].active, -i),
        )
    if strategy == "llmd-prefix-scorer":
        # llm-d EPP default weights: prefix-cache-scorer (2.0) + queue-depth-scorer (1.0)
        max_act = max(1, max(d.active for d in P))
        return max(
            range(len(P)),
            key=lambda i: (2.0 * _block_prefix_hit(P[i], hids) + 1.0 * (1.0 - P[i].active / max_act), -i),
        )
    if strategy == "preble-e2":
        # Preble ICLR'25 E2: minimize expected queueing + non-cached prefill compute time
        return min(
            range(len(P)),
            key=lambda i: (
                max(0.0, P[i].free_at - arrival) + (1.0 - _block_prefix_hit(P[i], hids)) * cold_svc,
                P[i].active,
                i,
            ),
        )
    if strategy == "sglang-cache-aware":
        acts = [d.active for d in P]
        lo, hi = min(acts), max(acts)
        if hi > max(1, lo) * 1.1 and (hi - lo) >= max(4, cfg.sym_slack // 2):
            return _argmin_active(P)
        return max(range(len(P)), key=lambda i: (_block_prefix_hit(P[i], hids), -P[i].active, -i))
    if strategy == "aibrix-cache-load":
        min_act = min(d.active for d in P)
        for depth in range(len(ckeys) - 1, -1, -1):
            pod = aibrix_p_map.get(ckeys[depth])
            if pod is not None and P[pod].has(hids[depth]) and P[pod].active <= min_act + cfg.sym_slack:
                return pod
        return _argmin_active(P)
    raise ValueError(f"Unknown SOTA baseline: {strategy}")


def _pick_d_sota(
    strategy: str,
    D: list[_Die],
    hids: list[int],
    ckeys: list[int],
    aibrix_d_map: dict[int, int],
    cfg: SimConfig,
) -> int:
    if strategy in ("dynamo-kv-score", "llmd-prefix-scorer", "preble-e2"):
        # Standard disaggregated decode routing in Dynamo / llm-d / Preble: least-active load
        return _argmin_active(D)
    if strategy == "sglang-cache-aware":
        acts = [d.active for d in D]
        lo, hi = min(acts), max(acts)
        if hi > max(1, lo) * 1.1 and (hi - lo) >= max(2, cfg.d_slack):
            return _argmin_active(D)
        return max(range(len(D)), key=lambda i: (_block_prefix_hit(D[i], hids), -D[i].active, -i))
    if strategy == "aibrix-cache-load":
        # AIBrix #3701: decode-side prefix affinity with bounded load fallback
        min_act = min(d.active for d in D)
        for depth in range(len(ckeys) - 1, -1, -1):
            pod = aibrix_d_map.get(ckeys[depth])
            if pod is not None and D[pod].has(hids[depth]) and D[pod].active <= min_act + cfg.sym_slack:
                return pod
        return _argmin_active(D)
    raise ValueError(f"Unknown SOTA baseline: {strategy}")


def simulate_sota_trace(
    strategy: str,
    cfg: SimConfig,
    records: list[dict[str, Any]],
    *,
    ts_scale_ms: float = 1.0,
) -> dict[str, float]:
    """Replay a Mooncake FAST'25 trace under one of the 5 public SOTA routers."""
    P, D = [_Die() for _ in range(cfg.n_p)], [_Die() for _ in range(cfg.n_d)]
    aibrix_p_map: dict[int, int] = {}
    aibrix_d_map: dict[int, int] = {}
    p_ev: list[tuple[float, int]] = []
    d_ev: list[tuple[float, int]] = []
    p_hit_sum = d_hit_sum = total_in_tok = transfer_tok = 0.0
    p_waits: list[float] = []
    d_peaks = [0] * cfg.n_d
    bcap = cfg.die_block_slots
    t0 = records[0]["timestamp"] if records else 0.0

    for rec in records:
        arrival = (rec["timestamp"] - t0) * ts_scale_ms
        hids: list[int] = rec["hash_ids"]
        ckeys = _chain_keys(hids)
        in_tok = float(rec["input_length"])
        out_tok = float(rec["output_length"])
        cold_svc = cfg.cold_p_ms * (in_tok / max(1.0, float(cfg.prefill_tokens)))
        total_in_tok += in_tok
        while p_ev and p_ev[0][0] <= arrival:
            _, idx = heapq.heappop(p_ev)
            P[idx].active = max(0, P[idx].active - 1)
        while d_ev and d_ev[0][0] <= arrival:
            _, idx = heapq.heappop(d_ev)
            D[idx].active = max(0, D[idx].active - 1)

        p = _pick_p_sota(strategy, P, hids, ckeys, arrival, cold_svc, aibrix_p_map, cfg)
        ph = _block_prefix_hit(P[p], hids)
        p_hit_sum += ph
        p_svc = cfg.warm_p_ms + (1.0 - ph) * cold_svc
        p_finish = max(arrival, P[p].free_at) + p_svc
        p_waits.append(p_finish - arrival)
        P[p].free_at = p_finish
        P[p].active += 1
        P[p].total_reqs += 1
        for bh in hids:
            P[p].touch(bh, bcap)
        if strategy == "aibrix-cache-load":
            for ck in ckeys:
                aibrix_p_map[ck] = p
        heapq.heappush(p_ev, (p_finish, p))

        d = _pick_d_sota(strategy, D, hids, ckeys, aibrix_d_map, cfg)
        dh = _block_prefix_hit(D[d], hids)
        d_hit_sum += dh
        transfer_tok += (1.0 - dh) * in_tok
        D[d].active += 1
        D[d].total_reqs += 1
        if D[d].active > d_peaks[d]:
            d_peaks[d] = D[d].active
        for bh in hids:
            D[d].touch(bh, bcap)
        if strategy == "aibrix-cache-load":
            for ck in ckeys:
                aibrix_d_map[ck] = d
        heapq.heappush(d_ev, (p_finish + out_tok * (cfg.decode_ms / max(1.0, float(cfg.decode_tokens))), d))

    n = len(records)
    d_peak_ratio = max(d_peaks) / max(1.0, sum(d_peaks) / max(1, cfg.n_d))
    ws = sorted(p_waits)
    q_p95 = ws[int(round(0.95 * (len(ws) - 1)))] if ws else 0.0
    return {
        "p_hit": round(p_hit_sum / n, 4) if n else 0.0,
        "d_hit": round(d_hit_sum / n, 4) if n else 0.0,
        "d_skew": round(d_peak_ratio, 4),
        "rdma_ratio": round(transfer_tok / total_in_tok, 4) if total_in_tok else 0.0,
        "queue_p95_ms": round(q_p95, 2),
    }
