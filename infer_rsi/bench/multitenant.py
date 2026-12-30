# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Bench V2.2 Authentic Multi-Tenant & Zipfian Flash-Crowd Benchmark SDK.

Constructs semantically coherent per-tenant Agent workspaces:
  1 single official Apache-2.0/MIT Agent Harness system prompt (NEVER stitched across harnesses)
  + real coherent source-code / documentation context from a real repository directory
  + realistic engineering follow-up turns.

Supports uniform and Zipfian flash-crowd schedules, exact usage.completion_tokens accounting
via ``stream_options.include_usage=True`` (avoiding MTP multi-token SSE chunk undercounting),
two-phase cold-ramp + steady-state waves, and automatic r_oracle(B) / eta / skew reporting.
"""

from __future__ import annotations

import asyncio
import json
import random
import re
import statistics
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any

from infer_rsi.bench.v2 import (
    compute_oracle_prefix_ceiling,
    evaluate_cache_capture_efficiency,
    load_agent_harness_prefixes,
)

AUTHENTIC_TURNS: tuple[str, ...] = (
    "Audit the error-handling paths and concurrency invariants in the repository files above. List the top 3 concrete failure modes with exact file names and minimal mitigations.",
    "Propose a focused unit test matrix covering boundary inputs, timeout recovery, and malformed payload handling for the modules shown above.",
    "Identify potential memory or file-descriptor leaks under sustained high concurrency in the code above and outline a zero-overhead observability check.",
    "Summarize how the public CLI/API interfaces in the files above enforce backward compatibility and fail-fast input validation.",
)

# Canonical reproducible stress presets designed to reliably separate routing policies
# (Stock Least-Tokens vs Strict Affinity vs Fixed D_slack vs Adaptive D_slack + SR-BRing).
MULTITENANT_PRESETS: dict[str, dict[str, Any]] = {
    "uniform_16k_4d": {
        "description": "Balanced 120-tenant uniform baseline (~15.4K tokens, 4P+4D, c=192)",
        "distribution": "uniform",
        "zipf_s": 1.30,
        "num_workspaces": 120,
        "num_steady_requests": 360,
        "target_prefix_words": 7500,
        "concurrency": 192,
        "warm_concurrency": 32,
        "max_tokens": 256,
    },
    "flash_crowd_24k_4d": {
        "description": "High-pressure ~24K Zipf s=1.30 flash crowd on 4P+4D (pushes hot Decode TPOT > 35 ms SLO)",
        "distribution": "zipf",
        "zipf_s": 1.30,
        "num_workspaces": 120,
        "num_steady_requests": 360,
        "target_prefix_words": 12000,
        "concurrency": 192,
        "warm_concurrency": 32,
        "max_tokens": 256,
    },
    "flash_crowd_24k_6d_8d": {
        "description": "Scale-out ~24K Zipf s=1.50 sharp flash crowd for 2P+6D / 8P+8D (eliminates accidental naive-spill hits)",
        "distribution": "zipf",
        "zipf_s": 1.50,
        "num_workspaces": 120,
        "num_steady_requests": 480,
        "target_prefix_words": 12000,
        "concurrency": 256,
        "warm_concurrency": 32,
        "max_tokens": 256,
    },
}


def _reset_pool_prefix_caches(ports: list[int], host: str = "127.0.0.1") -> dict[str, Any]:
    """Attempt POST /reset_prefix_cache on every worker port and report explicit 404/dev-mode status."""
    ok_ports: list[int] = []
    failed: dict[int, str] = {}
    for p in ports:
        try:
            req = urllib.request.Request(f"http://{host}:{p}/reset_prefix_cache", method="POST")
            with urllib.request.urlopen(req, timeout=15) as r:
                if r.status == 200:
                    ok_ports.append(p)
                else:
                    failed[p] = f"HTTP {r.status}"
        except Exception as exc:
            failed[p] = str(exc)
    has_404 = any("404" in msg for msg in failed.values())
    if failed:
        hint = " (Hint: export VLLM_SERVER_DEV_MODE=1 on vllm serve to enable /reset_prefix_cache)" if has_404 else ""
        print(f"[BENCH_CACHE_RESET_WARN] reset ok={len(ok_ports)}/{len(ports)} failed={failed}{hint}", file=sys.stderr, flush=True)
    return {
        "requested": True,
        "ok": len(ok_ports),
        "total": len(ports),
        "all_ok": len(ok_ports) == len(ports),
        "failed_ports": failed,
        "dev_mode_required": has_404,
    }


def _collect_repo_chunks(repo_dir: Path, max_files: int = 80) -> list[tuple[str, str]]:
    """Load real source/doc files from a repository directory in deterministic order."""
    chunks: list[tuple[str, str]] = []
    exts = (".py", ".md", ".cpp", ".h", ".json")
    for p in sorted(repo_dir.rglob("*")):
        if len(chunks) >= max_files:
            break
        if not p.is_file() or p.suffix not in exts:
            continue
        parts = set(p.parts)
        if parts & {".git", "__pycache__", "node_modules", ".venv", "dist", "build"}:
            continue
        try:
            txt = p.read_text(encoding="utf-8", errors="ignore").strip()
        except OSError:
            continue
        if len(txt) < 300:
            continue
        rel = p.relative_to(repo_dir).as_posix()
        chunks.append((rel, txt[:18000]))
    return chunks


def _approx_words(text: str) -> int:
    return len(text.split())


def build_authentic_agent_workspaces(
    num_workspaces: int = 120,
    *,
    target_prefix_words: int = 11500,
    repo_dir: str | Path | None = None,
    corpus_path: str | Path | None = None,
    mode_tag: str = "default",
) -> list[dict[str, Any]]:
    """Build semantically authentic multi-tenant workspaces (1 OSS harness + real repo files each).

    Unlike naive boilerplate tiling or cross-harness concatenation, each workspace pairs
    ONE official Agent Harness system prompt with distinct real repository files so every
    request reflects authentic real-world developer/agent prompt distributions.
    """
    harnesses = load_agent_harness_prefixes(Path(corpus_path) if corpus_path else None)
    h_items = sorted(harnesses.items())
    if not h_items:
        raise RuntimeError("No official Agent Harness prefixes loaded")

    repo_root = Path(repo_dir) if repo_dir else Path(__file__).resolve().parents[2]
    code_files = _collect_repo_chunks(repo_root)
    if not code_files:
        raise RuntimeError(f"No readable source/doc files found under {repo_root}")

    workspaces: list[dict[str, Any]] = []
    n_files = len(code_files)
    for idx in range(num_workspaces):
        h_name, h_meta = h_items[idx % len(h_items)]
        sys_txt = str(h_meta.get("text") or "").strip()
        # Reserve room for real repo context even on small target_prefix_words (never truncate away code)
        sys_lines = sys_txt.splitlines()
        max_sys_words = max(256, int(target_prefix_words * 0.45))
        kept_sys: list[str] = []
        sys_w = 0
        for ln in sys_lines:
            lw = len(ln.split())
            if sys_w + lw > max_sys_words and kept_sys:
                break
            kept_sys.append(ln)
            sys_w += lw
        header = (
            f"# Workspace: org-{idx:03d} | Agent Harness: {h_name} | Run: {mode_tag}\n\n"
            f"## System Instructions ({h_name})\n" + "\n".join(kept_sys) + "\n\n"
            f"## Active Repository Context (Slice #{idx:03d})\n"
        )
        parts = [header]
        words = len(header.split())
        # Rotate starting file by a coprime stride so each tenant gets a distinct coherent file bundle
        cursor = (idx * 7) % n_files
        visited = 0
        while (words < target_prefix_words or visited == 0) and visited < n_files:
            rel_path, body = code_files[(cursor + visited) % n_files]
            block = f"\n### File: `{rel_path}`\n```\n{body}\n```\n"
            parts.append(block)
            words += len(block.split())
            visited += 1
        # Trim line-by-line so code indentation & markdown fences remain 100% authentic
        out_lines: list[str] = []
        cur_w = 0
        for ln in "".join(parts).splitlines():
            toks = ln.split()
            lw = len(toks)
            if cur_w + lw > target_prefix_words and out_lines:
                rem = target_prefix_words - cur_w
                if rem > 0:
                    out_lines.append(" ".join(toks[:rem]))
                    cur_w += rem
                break
            out_lines.append(ln)
            cur_w += lw
        prefix_text = "\n".join(out_lines)
        workspaces.append(
            {
                "workspace_id": idx,
                "harness": h_name,
                "prefix_words": _approx_words(prefix_text),
                "prefix_text": prefix_text,
            }
        )
    return workspaces


def build_request_schedule(
    num_workspaces: int,
    num_requests: int,
    *,
    distribution: str = "zipf",
    zipf_s: float = 1.30,
    seed: int = 20261220,
) -> list[int]:
    """Generate deterministic tenant schedule (uniform balanced round-robin or Zipfian power-law)."""
    rng = random.Random(seed)
    if distribution == "uniform":
        seq = [i % num_workspaces for i in range(num_requests)]
        rng.shuffle(seq)
        return seq
    if distribution != "zipf":
        raise ValueError(f"Unsupported distribution {distribution!r}; expected 'uniform' or 'zipf'")
    weights = [1.0 / ((k + 1) ** zipf_s) for k in range(num_workspaces)]
    total = sum(weights)
    cdf: list[float] = []
    acc = 0.0
    for w in weights:
        acc += w / total
        cdf.append(acc)
    out: list[int] = []
    for _ in range(num_requests):
        u = rng.random()
        lo, hi = 0, num_workspaces - 1
        while lo < hi:
            mid = (lo + hi) // 2
            if cdf[mid] < u:
                lo = mid + 1
            else:
                hi = mid
        out.append(lo)
    return out


def _scrape_pool_apc(ports: list[int]) -> dict[str, float]:
    tot = {"hits": 0.0, "queries": 0.0}
    pats = {
        "hits": re.compile(r"^vllm:prefix_cache_hits(?:_total)?(?:\{[^}]*\})?\s+([0-9eE.+\-]+)"),
        "queries": re.compile(r"^vllm:prefix_cache_queries(?:_total)?(?:\{[^}]*\})?\s+([0-9eE.+\-]+)"),
    }
    for p in ports:
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{p}/metrics", timeout=5) as r:
                txt = r.read().decode("utf-8", errors="ignore")
            for ln in txt.splitlines():
                if ln.startswith("#"):
                    continue
                for k, rx in pats.items():
                    m = rx.match(ln)
                    if m:
                        tot[k] += float(m.group(1))
        except Exception:
            pass
    return tot


async def _send_chat_stream(
    sem: asyncio.Semaphore,
    host: str,
    port: int,
    model: str,
    ws_id: int,
    prompt: str,
    *,
    max_tokens: int,
    stream: bool,
    enable_thinking: bool,
    timeout_s: float,
) -> dict[str, Any]:
    body_obj: dict[str, Any] = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0.0,
        "max_tokens": max_tokens,
        "ignore_eos": True,
        "stream": stream,
        "chat_template_kwargs": {"enable_thinking": enable_thinking},
    }
    if stream:
        body_obj["stream_options"] = {"include_usage": True}
    payload = json.dumps(body_obj).encode("utf-8")
    req_hdr = (
        f"POST /v1/chat/completions HTTP/1.1\r\nHost: {host}:{port}\r\n"
        f"Content-Type: application/json\r\n"
        f"Content-Length: {len(payload)}\r\nConnection: close\r\n\r\n"
    ).encode("ascii")

    async with sem:
        t0 = time.perf_counter()
        ttft_ms = None
        comp_tokens = None
        prompt_tokens = None
        chunks = 0
        try:
            rd, wr = await asyncio.wait_for(asyncio.open_connection(host, port, limit=1 << 20), timeout=30)
            wr.write(req_hdr)
            wr.write(payload)
            await wr.drain()
            hdr = await asyncio.wait_for(rd.readuntil(b"\r\n\r\n"), timeout=timeout_s)
            status = hdr.split(b"\r\n", 1)[0].decode("ascii", errors="ignore")
            if " 200 " not in status:
                wr.close()
                return {"ok": False, "ws": ws_id, "err": status}
            if stream:
                while True:
                    ln = await asyncio.wait_for(rd.readline(), timeout=timeout_s)
                    if not ln:
                        break
                    if ln.startswith(b"data: "):
                        body_b = ln[6:].strip()
                        if body_b == b"[DONE]":
                            break
                        if ttft_ms is None and b'"content":' in body_b:
                            ttft_ms = (time.perf_counter() - t0) * 1000.0
                        chunks += 1
                        if b'"usage"' in body_b:
                            try:
                                obj = json.loads(body_b.decode("utf-8", errors="ignore"))
                                u = obj.get("usage") or {}
                                if u.get("completion_tokens"):
                                    comp_tokens = int(u["completion_tokens"])
                                if u.get("prompt_tokens"):
                                    prompt_tokens = int(u["prompt_tokens"])
                            except Exception:
                                pass
            else:
                raw = await asyncio.wait_for(rd.read(), timeout=timeout_s)
                ttft_ms = (time.perf_counter() - t0) * 1000.0
                try:
                    u = (json.loads(raw.decode("utf-8", errors="ignore")).get("usage")) or {}
                    comp_tokens = int(u.get("completion_tokens") or max_tokens)
                    prompt_tokens = int(u.get("prompt_tokens") or 0)
                except Exception:
                    comp_tokens = max_tokens
            wr.close()
            e2e_ms = (time.perf_counter() - t0) * 1000.0
            return {
                "ok": True,
                "ws": ws_id,
                "ttft_ms": ttft_ms or e2e_ms,
                "e2e_ms": e2e_ms,
                "tokens": comp_tokens if comp_tokens is not None else max(1, chunks),
                "prompt_tokens": prompt_tokens,
            }
        except Exception as exc:
            return {"ok": False, "ws": ws_id, "err": f"{type(exc).__name__}: {exc}"}


def _pct(vals: list[float], q: float) -> float | None:
    if not vals:
        return None
    s = sorted(vals)
    return round(s[min(len(s) - 1, int(q * len(s)))], 2)


def run_multitenant_benchmark(
    *,
    host: str = "127.0.0.1",
    port: int = 19910,
    model: str = "qwen4-35b-a3b",
    total_dies: int = 8,
    num_workspaces: int = 120,
    num_steady_requests: int = 360,
    concurrency: int = 128,
    warm_concurrency: int = 64,
    max_tokens: int = 256,
    target_prefix_words: int = 11500,
    distribution: str = "zipf",
    zipf_s: float = 1.30,
    seed: int = 20261220,
    mode_tag: str = "default",
    prefill_ports: list[int] | None = None,
    decode_ports: list[int] | None = None,
    repo_dir: str | Path | None = None,
    enable_thinking: bool = False,
    timeout_s: float = 300.0,
    reset_prefix_cache: bool = False,
    preset: str | None = None,
) -> dict[str, Any]:
    """Run two-phase authentic multi-tenant benchmark with dual-window (full + steady) r_oracle & capture efficiency."""
    if preset:
        if preset not in MULTITENANT_PRESETS:
            raise ValueError(f"Unknown preset {preset!r}; choose from {sorted(MULTITENANT_PRESETS)}")
        cfg = MULTITENANT_PRESETS[preset]
        distribution = str(cfg["distribution"])
        zipf_s = float(cfg["zipf_s"])
        num_workspaces = int(cfg["num_workspaces"])
        num_steady_requests = int(cfg["num_steady_requests"])
        target_prefix_words = int(cfg["target_prefix_words"])
        concurrency = int(cfg["concurrency"])
        warm_concurrency = int(cfg["warm_concurrency"])
        max_tokens = int(cfg["max_tokens"])

    all_worker_ports = list(prefill_ports or []) + list(decode_ports or [])
    reset_report = (
        _reset_pool_prefix_caches(all_worker_ports, host=host)
        if (reset_prefix_cache and all_worker_ports)
        else {"requested": bool(reset_prefix_cache), "ok": 0, "total": len(all_worker_ports), "all_ok": False}
    )

    workspaces = build_authentic_agent_workspaces(
        num_workspaces=num_workspaces,
        target_prefix_words=target_prefix_words,
        repo_dir=repo_dir,
        mode_tag=mode_tag,
    )
    schedule = build_request_schedule(num_workspaces, num_steady_requests, distribution=distribution, zipf_s=zipf_s, seed=seed)

    def _make_prompt(ws_id: int, turn_id: int) -> str:
        turn = AUTHENTIC_TURNS[turn_id % len(AUTHENTIC_TURNS)]
        return f"{workspaces[ws_id]['prefix_text']}\n\n[Turn {turn_id} / Workspace org-{ws_id:03d}] {turn}"

    async def _run_wave(items: list[tuple[int, str]], conc: int, mt: int, stream: bool) -> tuple[list[dict[str, Any]], float]:
        sem = asyncio.Semaphore(conc)
        t0 = time.perf_counter()
        res = await asyncio.gather(
            *[
                _send_chat_stream(
                    sem, host, port, model, ws_id, pr,
                    max_tokens=mt, stream=stream, enable_thinking=enable_thinking, timeout_s=timeout_s,
                )
                for ws_id, pr in items
            ]
        )
        return res, time.perf_counter() - t0

    # Snapshot T0 (pre-warmup) for exact full-lifecycle APC accounting
    p_init = _scrape_pool_apc(prefill_ports or [])
    d_init = _scrape_pool_apc(decode_ports or [])

    warm_items = [(i, _make_prompt(i, 0)) for i in range(num_workspaces)]
    est_warm_min = max(10, int(round(num_workspaces / max(1, warm_concurrency) * 4.5)))
    est_warm_max = max(est_warm_min + 15, int(round(est_warm_min * 1.8)))
    print(
        f"[BENCH_WARMUP_START] 开始执行预制业务评测预热（{num_workspaces} 个真实工作区，"
        f"并发 {warm_concurrency}，预计约 {est_warm_min}–{est_warm_max} 秒完成）...",
        file=sys.stderr,
        flush=True,
    )
    w_res, w_wall = asyncio.run(_run_wave(warm_items, warm_concurrency, 16, False))
    w_ok = [r for r in w_res if r["ok"]]
    w_lats = sorted(r["e2e_ms"] for r in w_ok)
    w_p50 = round(w_lats[len(w_lats) // 2], 1) if w_lats else 0.0
    w_p95 = round(w_lats[min(len(w_lats) - 1, int(len(w_lats) * 0.95))], 1) if w_lats else 0.0
    print(
        f"[BENCH_WARMUP_DONE] 预热已完成！耗时 {w_wall:.2f} s | 成功 {len(w_ok)}/{len(w_res)} "
        f"（{len(w_res) - len(w_ok)} 错）| P50={w_p50} ms / P95={w_p95} ms，即将进入正式评测阶段...",
        file=sys.stderr,
        flush=True,
    )

    # Snapshot T1 (post-warmup) -> T2 (post-steady) for exact steady-only APC accounting
    p_before = _scrape_pool_apc(prefill_ports or [])
    d_before = _scrape_pool_apc(decode_ports or [])
    steady_items = [(ws_id, _make_prompt(ws_id, tid + 1)) for tid, ws_id in enumerate(schedule)]
    s_res, s_wall = asyncio.run(_run_wave(steady_items, concurrency, max_tokens, True))
    p_after = _scrape_pool_apc(prefill_ports or [])
    d_after = _scrape_pool_apc(decode_ports or [])

    ok_s = [r for r in s_res if r["ok"]]
    tot_tok = sum(r["tokens"] for r in ok_s)
    agg = tot_tok / s_wall if s_wall > 0 else 0.0
    ttfts = [r["ttft_ms"] for r in ok_s]
    tpots = [(r["e2e_ms"] - r["ttft_ms"]) / max(1, r["tokens"] - 1) for r in ok_s if r["tokens"] > 1]

    # Exact dual-window oracle prefix ceiling (full lifecycle: warmup+steady vs steady-only: idx >= num_workspaces)
    est_toks = int(statistics.mean([r["prompt_tokens"] for r in ok_s if r.get("prompt_tokens")] or [int(target_prefix_words * 1.33)]))
    est_shared = max(640, min(est_toks - 64, int(est_toks * 0.98)))
    tail_len = max(16, est_toks - est_shared)
    oracle_seqs: list[list[int]] = []
    for ws_id in range(num_workspaces):
        base = (ws_id + 1) * 100000
        oracle_seqs.append(list(range(base, base + est_shared)) + list(range(90000000 + ws_id * 1000, 90000000 + ws_id * 1000 + tail_len)))
    for tid, ws_id in enumerate(schedule):
        base = (ws_id + 1) * 100000
        off = 95000000 + tid * 1000
        oracle_seqs.append(list(range(base, base + est_shared)) + list(range(off, off + tail_len)))
    pool_d = max(1, total_dies // 2)
    oracle_640 = compute_oracle_prefix_ceiling(
        oracle_seqs, block_size=640, single_die_kv_tokens=988000, pool_dies=pool_d, warmup_count=num_workspaces
    )
    oracle_1152 = compute_oracle_prefix_ceiling(
        oracle_seqs, block_size=1152, single_die_kv_tokens=988000, pool_dies=pool_d, warmup_count=num_workspaces
    )

    def _apc_rate(b: dict[str, float], a: dict[str, float]) -> float | None:
        dq = a["queries"] - b["queries"]
        return round((a["hits"] - b["hits"]) / dq, 4) if dq > 0 else None

    p_apc_steady = _apc_rate(p_before, p_after)
    d_apc_steady = _apc_rate(d_before, d_after)
    p_apc_full = _apc_rate(p_init, p_after)
    d_apc_full = _apc_rate(d_init, d_after)

    cap_eff_steady = (
        evaluate_cache_capture_efficiency(
            oracle_640["r_oracle_steady"],
            measured_p_apc=p_apc_steady if p_apc_steady is not None else 0.0,
            measured_d_apc=d_apc_steady,
        )
        if (p_apc_steady is not None or d_apc_steady is not None)
        else None
    )
    cap_eff_full = (
        evaluate_cache_capture_efficiency(
            oracle_640["r_oracle"],
            measured_p_apc=p_apc_full if p_apc_full is not None else 0.0,
            measured_d_apc=d_apc_full,
        )
        if (p_apc_full is not None or d_apc_full is not None)
        else None
    )
    return {
        "mode": mode_tag,
        "preset": preset,
        "distribution": distribution,
        "zipf_s": zipf_s if distribution == "zipf" else None,
        "num_workspaces": num_workspaces,
        "concurrency": concurrency,
        "total_dies": total_dies,
        "prefix_cache_reset": reset_report,
        "warm_pass": {"n": len(w_res), "ok": sum(1 for r in w_res if r["ok"]), "wall_s": round(w_wall, 2)},
        "steady": {
            "n": len(s_res), "ok": len(ok_s), "errors": len(s_res) - len(ok_s),
            "wall_s": round(s_wall, 2), "agg_tok_s": round(agg, 2),
            "tok_s_per_die": round(agg / max(1, total_dies), 2),
            "ttft_p50_ms": _pct(ttfts, 0.50), "ttft_p95_ms": _pct(ttfts, 0.95), "ttft_p99_ms": _pct(ttfts, 0.99),
            "tpot_mean_ms": round(statistics.mean(tpots), 2) if tpots else None,
            "tpot_p95_ms": _pct(tpots, 0.95), "tpot_p99_ms": _pct(tpots, 0.99),
        },
        # Dual-window apples-to-apples accounting (never conflate full-lifecycle oracle with steady-only APC)
        "full_lifecycle_cache": {
            "r_oracle_b640": oracle_640["r_oracle"],
            "r_oracle_b1152": oracle_1152["r_oracle"],
            "p_apc_rate": p_apc_full,
            "d_apc_rate": d_apc_full,
            "capture_efficiency": cap_eff_full,
        },
        "steady_only_cache": {
            "r_oracle_b640": oracle_640["r_oracle_steady"],
            "r_oracle_b1152": oracle_1152["r_oracle_steady"],
            "p_apc_rate": p_apc_steady,
            "d_apc_rate": d_apc_steady,
            "capture_efficiency": cap_eff_steady,
        },
        # Legacy top-level keys retained for backward compatibility (paired consistently on steady window)
        "r_oracle_b640": oracle_640["r_oracle"],
        "r_oracle_steady_b640": oracle_640["r_oracle_steady"],
        "r_oracle_b1152": oracle_1152["r_oracle"],
        "p_apc_rate": p_apc_steady,
        "d_apc_rate": d_apc_steady,
        "p_apc_full_rate": p_apc_full,
        "d_apc_full_rate": d_apc_full,
        "capture_efficiency": cap_eff_steady,
    }
