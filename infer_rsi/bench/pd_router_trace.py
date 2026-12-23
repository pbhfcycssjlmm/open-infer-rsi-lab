# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Mooncake FAST'25 block-level finite-LRU trace replay for PD router simulation."""
from __future__ import annotations

from collections import Counter, deque
import heapq
import json
from pathlib import Path
from typing import Any, Iterable, TYPE_CHECKING

if TYPE_CHECKING:
    from infer_rsi.bench.pd_router_sim import SimConfig, _Die


def load_fast25_trace(source: str | Path | Iterable[str]) -> list[dict[str, Any]]:
    """Parse a Mooncake FAST'25 JSONL trace (timestamp, input_length, output_length, hash_ids)."""
    lines = Path(source).read_text(encoding="utf-8").splitlines() if isinstance(source, (str, Path)) else source
    out: list[dict[str, Any]] = []
    for raw in lines:
        s = raw.strip()
        if not s:
            continue
        rec = json.loads(s)
        hids = [int(h) for h in (rec.get("hash_ids") or ())]
        if not hids:
            hids = [abs(hash(str(rec.get("prefix_key", len(out))))) % 100000]
        out.append({
            "timestamp": float(rec.get("timestamp", 0.0)),
            "input_length": max(1, int(rec.get("input_length", 512))),
            "output_length": max(1, int(rec.get("output_length", 64))),
            "hash_ids": hids,
        })
    out.sort(key=lambda r: r["timestamp"])
    return out


def _block_prefix_hit(die: _Die, hids: list[int]) -> float:
    matched = 0
    for h in hids:
        if die.has(h):
            matched += 1
        else:
            break
    return matched / len(hids) if hids else 0.0


def _chain_keys(hids: list[int], max_depth: int = 32) -> list[int]:
    out: list[int] = []
    acc = 0x9E3779B97F4A7C15
    for h in hids[:max_depth]:
        acc = ((acc * 0xBF58476D1CE4E5B9) ^ (h + 0x94D049BB133111EB)) & 0xFFFFFFFFFFFFFFFF
        out.append(acc)
    return out


def _pick_lpm_srbring(
    dies: list[_Die],
    ckeys: list[int],
    hids: list[int],
    home: dict[int, int],
    shadows: dict[int, set[int]],
    slack: int,
    min_act: int,
    *,
    is_prefill: bool,
    arrival: float,
    cold_svc: float,
    hot_keys: set[int],
) -> int:
    """Hierarchical LPM SR-BRing with cost-anchored Prefill gate and bounded Decode spill."""
    from infer_rsi.bench.pd_router_sim import _hrw_pick

    min_wait = min(max(0.0, d.free_at - arrival) for d in dies) if is_prefill else 0.0
    for depth in range(len(ckeys) - 1, -1, -1):
        ck = ckeys[depth]
        if ck in hot_keys:
            continue
        h = home.get(ck)
        if h is not None and dies[h].has(hids[depth]):
            frac = (depth + 1) / max(1, len(hids))
            if is_prefill:
                # Cost-anchored gate: stay at home iff queueing + remaining compute <= cold on lightest die
                h_est = max(0.0, dies[h].free_at - arrival) + (1.0 - frac) * cold_svc
                if dies[h].active <= min_act + slack and h_est <= min_wait + cold_svc:
                    return h
                sh = [
                    s for s in shadows.get(ck, ())
                    if dies[s].has(hids[depth])
                    and max(0.0, dies[s].free_at - arrival) + (1.0 - frac) * cold_svc <= min_wait + cold_svc
                ]
                if sh:
                    return min(sh, key=lambda i: (max(0.0, dies[i].free_at - arrival), i))
                chosen = min(range(len(dies)), key=lambda i: (max(0.0, dies[i].free_at - arrival), dies[i].active, i))
                shadows.setdefault(ck, set()).add(chosen)
                return chosen
            if dies[h].active <= min_act + slack:
                return h
            sh = [s for s in shadows.get(ck, ()) if dies[s].has(hids[depth]) and dies[s].active <= min_act + slack]
            if sh:
                return min(sh, key=lambda i: (dies[i].active, i))
            elig = [i for i in range(len(dies)) if dies[i].active <= min_act + slack]
            chosen = _hrw_pick(ck, elig or list(range(len(dies))), dies)
            shadows.setdefault(ck, set()).add(chosen)
            return chosen
    if is_prefill:
        return min(range(len(dies)), key=lambda i: (max(0.0, dies[i].free_at - arrival), dies[i].home_count, i))
    return min(range(len(dies)), key=lambda i: (dies[i].active, dies[i].home_count, i))


def simulate_trace(
    strategy: str,
    cfg: SimConfig,
    records: list[dict[str, Any]],
    *,
    ts_scale_ms: float = 1.0,
) -> dict[str, float]:
    """Block-level finite-LRU discrete-event replay of real Mooncake FAST'25 traces."""
    from infer_rsi.bench.pd_router_sim import _Die, _argmin_active

    P, D = [_Die() for _ in range(cfg.n_p)], [_Die() for _ in range(cfg.n_d)]
    p_home: dict[int, int] = {}
    d_home: dict[int, int] = {}
    p_shadows: dict[int, set[int]] = {}
    d_shadows: dict[int, set[int]] = {}
    win: deque[tuple[int, ...]] = deque()
    win_cnt: Counter[int] = Counter()
    hot_keys: set[int] = set()
    p_ev: list[tuple[float, int]] = []
    d_ev: list[tuple[float, int]] = []
    p_hit_sum = d_hit_sum = 0.0
    total_in_tok = transfer_tok = 0.0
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

        if strategy == "entropy-auto-fanout":
            head = tuple(ckeys[:8])
            win.append(head)
            for ck in head:
                win_cnt[ck] += 1
            if len(win) > cfg.concentration_window:
                for ck in win.popleft():
                    win_cnt[ck] -= 1
                    if win_cnt[ck] <= 0:
                        del win_cnt[ck]
            if len(win) >= min(16, cfg.concentration_window):
                wlen = len(win)
                for ck in head:
                    share = win_cnt[ck] / wlen
                    if share >= cfg.concentration_threshold:
                        hot_keys.add(ck)
                for ck in list(hot_keys):
                    if win_cnt.get(ck, 0) / wlen < cfg.concentration_disarm:
                        hot_keys.discard(ck)

        min_p = min(x.active for x in P)
        min_d = min(x.active for x in D)
        active_hot = hot_keys if strategy == "entropy-auto-fanout" else set()

        if strategy == "least-total-load":
            p = _argmin_active(P)
        elif strategy == "sticky-dual":
            p = (ckeys[-1] * 2654435761) % cfg.n_p
        elif strategy == "apc-kv-aware":
            elig = [i for i in range(cfg.n_p) if P[i].active <= min_p + cfg.sym_slack]
            p = max(elig, key=lambda i: (_block_prefix_hit(P[i], hids), -P[i].active, -i))
        elif strategy in ("sr-bring", "entropy-auto-fanout"):
            p = _pick_lpm_srbring(
                P, ckeys, hids, p_home, p_shadows, cfg.p_slack, min_p,
                is_prefill=True, arrival=arrival, cold_svc=cold_svc, hot_keys=active_hot,
            )
            for ck in ckeys:
                if ck not in active_hot and ck not in p_home:
                    p_home[ck] = p
                    P[p].home_count += 1
        else:
            raise ValueError(strategy)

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
        heapq.heappush(p_ev, (p_finish, p))

        if strategy == "least-total-load":
            d = _argmin_active(D)
        elif strategy == "sticky-dual":
            d = (ckeys[-1] * 40503 + 17) % cfg.n_d
        elif strategy == "apc-kv-aware":
            elig = [i for i in range(cfg.n_d) if D[i].active <= min_d + cfg.sym_slack]
            d = max(elig, key=lambda i: (_block_prefix_hit(D[i], hids), -D[i].active, -i))
        elif strategy in ("sr-bring", "entropy-auto-fanout"):
            d = _pick_lpm_srbring(
                D, ckeys, hids, d_home, d_shadows, cfg.d_slack, min_d,
                is_prefill=False, arrival=arrival, cold_svc=cold_svc, hot_keys=active_hot,
            )
            for ck in ckeys:
                if ck not in active_hot and ck not in d_home:
                    d_home[ck] = d
                    D[d].home_count += 1
        else:
            raise ValueError(strategy)

        dh = _block_prefix_hit(D[d], hids)
        d_hit_sum += dh
        transfer_tok += (1.0 - dh) * in_tok
        D[d].active += 1
        D[d].total_reqs += 1
        if D[d].active > d_peaks[d]:
            d_peaks[d] = D[d].active
        for bh in hids:
            D[d].touch(bh, bcap)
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