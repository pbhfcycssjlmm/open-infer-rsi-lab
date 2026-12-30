# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the open-infer-rsi-lab project
"""4-Regime Re-Profile Benchmark & Hardware Pipe Analyzer (stdlib-only).

Runs apples-to-apples Control vs Candidate A/B on the same node:
  1. Deterministic greedy parity check across 4 multi-domain prompts.
  2. Per-regime full-length untimed warmup (at full target ``prompt_toks``,
     eliminating cold shape/ACLNN cache jitter on 16K prefill chunks).
  3. Isolated timed sweep with profiler OFF (zero profiler overhead).
  4. Steady-state ``/start_profile`` -> fresh-salt wave -> ``/stop_profile``
     and Top-20 NPU kernel + PipeUtilization CSV analysis.
"""
from __future__ import annotations

from collections import defaultdict
import concurrent.futures
import csv
from dataclasses import dataclass
import json
import os
from pathlib import Path
import time
from typing import Any
import urllib.request

DEFAULT_MODEL = "qwen4-35b-a3b"

_CHUNK = (
    "Ascend NPU disaggregated inference measures memory bandwidth, matrix compute, "
    "sparse attention prefix reuse, recurrent state checkpoints, and bounded-load routing. "
)


@dataclass(frozen=True)
class ReprofileRegime:
    name: str
    prompt_toks: int
    max_tokens: int
    concurrency: int
    num_reqs: int


CANONICAL_REGIMES: tuple[ReprofileRegime, ...] = (
    ReprofileRegime("r1_c1_decode_4k", 4096, 64, 1, 6),
    ReprofileRegime("r2_c32_decode_2k", 2048, 64, 32, 64),
    ReprofileRegime("r3_c64_decode_1k", 1024, 64, 64, 128),
    ReprofileRegime("r4_c4_prefill_16k", 16384, 16, 4, 8),
)


def make_prompt(target_tokens: int, salt: str) -> str:
    """Synthesize a deterministic prompt of approximately ``target_tokens`` tokens."""
    words_needed = max(32, int(target_tokens * 0.72))
    unit_words = _CHUNK.split()
    reps = (words_needed // len(unit_words)) + 2
    body = " ".join((unit_words * reps)[:words_needed])
    return f"[SESSION:{salt}] Summarize the system bottlenecks in the following log:\n{body}\nSummary:"


def _post_empty(url: str, timeout_s: float = 120.0) -> int:
    req = urllib.request.Request(
        url,
        data=b"{}",
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        resp.read()
        return int(resp.status)


def one_stream_req(
    base_url: str,
    prompt: str,
    max_tokens: int,
    *,
    model: str = DEFAULT_MODEL,
    temperature: float = 0.0,
    timeout_s: float = 300.0,
) -> dict[str, Any]:
    """Send one streaming OpenAI chat completion request and measure TTFT/TPOT/ITL."""
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": temperature,
        "stream": True,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    req = urllib.request.Request(
        f"{base_url.rstrip('/')}/v1/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.perf_counter()
    first_t: float | None = None
    prev_t: float | None = None
    tokens: list[str] = []
    itls: list[float] = []
    err: str | None = None
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            if resp.status != 200:
                return {"ok": False, "err": f"http_{resp.status}"}
            for raw in resp:
                line = raw.decode("utf-8", errors="ignore").strip()
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    break
                try:
                    obj = json.loads(data)
                except Exception:
                    continue
                delta = obj.get("choices", [{}])[0].get("delta", {})
                txt = delta.get("content") or ""
                if txt:
                    now = time.perf_counter()
                    if first_t is None:
                        first_t = now
                    elif prev_t is not None:
                        itls.append((now - prev_t) * 1000.0)
                    prev_t = now
                    tokens.append(txt)
    except Exception as exc:
        err = str(exc)
    t1 = time.perf_counter()
    if err or first_t is None:
        return {"ok": False, "err": err or "no_tok"}
    ttft_ms = (first_t - t0) * 1000.0
    total_ms = (t1 - t0) * 1000.0
    gen_ms = max(0.001, (t1 - first_t) * 1000.0)
    n_chunks = len(tokens)
    tpot_ms = gen_ms / max(1, n_chunks - 1) if n_chunks > 1 else 0.0
    return {
        "ok": True,
        "ttft_ms": ttft_ms,
        "total_ms": total_ms,
        "tpot_ms": tpot_ms,
        "itls": itls,
        "n_chunks": n_chunks,
        "text": "".join(tokens),
    }


def classify_kernel(op_type: str, name: str) -> str:
    s = f"{op_type} {name}".lower()
    if any(k in s for k in ("gateddelta", "recurrent", "chunk_gated", "gdn", "causalconv", "conv1d", "mamba", "fla_")):
        return "GDN/SSM"
    if any(k in s for k in ("qsa", "flashattention", "pagedattention", "attention", "rope", "mrope", "indexer", "lightning", "gbsa", "kv_cache", "reshapeandcache")):
        return "QSA/Attn"
    if any(k in s for k in ("groupedmatmul", "moe", "routing", "topk", "dispatch", "combine_expert", "finalize_routing", "swiglu", "geglu")):
        return "MoE/GMM"
    if any(k in s for k in ("textgated", "hc_combine", "hc_mix", "gatedresidual", "hyperconnection")):
        return "HC/TextGR"
    if any(k in s for k in ("rmsnorm", "layernorm", "norm", "foreachadd", "add", "mul", "silu", "sigmoid")):
        return "Norm/Elem"
    if any(k in s for k in ("quant", "dequant", "mxfp", "cast", "transdata")):
        return "Quant/Cast"
    if any(k in s for k in ("matmul", "gemm", "linear")):
        return "DenseMatMul"
    if any(k in s for k in ("allreduce", "allgather", "reducescatter", "hccl", "mc2")):
        return "Comm"
    return "Other"


def analyze_prof_dir(prof_dir: Path) -> dict[str, Any]:
    """Parse latest Ascend ``kernel_details.csv`` into Top-20 ops and hardware pipes."""
    csvs = sorted(prof_dir.rglob("kernel_details.csv"), key=lambda p: p.stat().st_mtime)
    if not csvs:
        return {"error": f"no kernel_details.csv under {prof_dir}"}
    kcsv = csvs[-1]
    by_op: dict[tuple[str, str], dict[str, Any]] = defaultdict(
        lambda: {"count": 0, "dur_us": 0.0, "wait_us": 0.0, "mac_t": 0.0, "aic_t": 0.0, "vec_t": 0.0, "aiv_t": 0.0, "mte2_t": 0.0, "sample_name": ""}
    )
    by_mod: dict[str, float] = defaultdict(float)
    total_dur = 0.0
    total_kernels = 0
    with kcsv.open("r", encoding="utf-8", errors="ignore") as f:
        for row in csv.DictReader(f):
            op_type = (row.get("Type") or row.get("OP Type") or "Unknown").strip()
            name = (row.get("Name") or "").strip()
            core = (row.get("Accelerator Core") or "").strip()
            if any(skip in op_type.upper() for skip in ("EVENT_WAIT", "MODEL_WAIT", "NOTIFY_WAIT", "MEMCPY_ASYNC")):
                continue

            def _f(k: str) -> float:
                try:
                    return float((row.get(k) or "0").strip())
                except Exception:
                    return 0.0

            dur = _f("Duration(us)")
            if dur <= 0:
                continue
            total_dur += dur
            total_kernels += 1
            d = by_op[(op_type, core)]
            d["count"] += 1
            d["dur_us"] += dur
            d["wait_us"] += _f("Wait Time(us)")
            d["aic_t"] += _f("aicore_time(us)")
            d["mac_t"] += _f("aic_mac_time(us)")
            d["aiv_t"] += _f("aiv_time(us)")
            d["vec_t"] += _f("aiv_vec_time(us)")
            d["mte2_t"] += _f("aiv_mte2_time(us)") + _f("aic_mte2_time(us)")
            if not d["sample_name"]:
                d["sample_name"] = name[:64]
            by_mod[classify_kernel(op_type, name)] += dur

    top20 = []
    for (op_type, core), d in sorted(by_op.items(), key=lambda kv: kv[1]["dur_us"], reverse=True)[:20]:
        pct = 100.0 * d["dur_us"] / max(1e-6, total_dur)
        mac_r = 100.0 * d["mac_t"] / d["aic_t"] if d["aic_t"] > 0 else 0.0
        vec_r = 100.0 * d["vec_t"] / d["aiv_t"] if d["aiv_t"] > 0 else 0.0
        mte2_r = 100.0 * d["mte2_t"] / (d["aic_t"] + d["aiv_t"]) if (d["aic_t"] + d["aiv_t"]) > 0 else 0.0
        top20.append({
            "op_type": op_type,
            "core": core,
            "count": d["count"],
            "total_ms": round(d["dur_us"] / 1000.0, 3),
            "avg_us": round(d["dur_us"] / max(1, d["count"]), 2),
            "pct": round(pct, 2),
            "mac_pct": round(mac_r, 1),
            "vec_pct": round(vec_r, 1),
            "mte2_pct": round(mte2_r, 1),
            "sample": d["sample_name"],
        })
    mod_pct = {k: round(100.0 * v / max(1e-6, total_dur), 2) for k, v in sorted(by_mod.items(), key=lambda kv: kv[1], reverse=True)}
    return {
        "csv": str(kcsv),
        "total_compute_ms": round(total_dur / 1000.0, 3),
        "total_kernels": total_kernels,
        "module_pct": mod_pct,
        "top20": top20,
    }


def _pct(arr: list[float], q: float) -> float:
    if not arr:
        return 0.0
    idx = min(len(arr) - 1, int(len(arr) * q))
    return round(arr[idx], 2)


def run_regime(
    base_url: str,
    regime: ReprofileRegime,
    *,
    model: str = DEFAULT_MODEL,
    prof_dir: Path | None = None,
    warmup_max_reqs: int = 4,
    warmup_max_tokens: int = 16,
    prof_settle_s: float = 2.0,
) -> dict[str, Any]:
    """Run one regime: full-length untimed warmup -> timed sweep -> steady-state profile."""
    # Full-length untimed warmup at target prompt_toks so large chunked-prefill
    # shapes (e.g. 16K / 8192-chunk) and ACLNN caches are warm before request #1.
    n_warm = max(1, min(warmup_max_reqs, regime.concurrency))
    warm_prompts = [make_prompt(regime.prompt_toks, f"warm_{regime.name}_{i}_{int(time.time())}") for i in range(n_warm)]
    with concurrent.futures.ThreadPoolExecutor(max_workers=n_warm) as pool:
        list(pool.map(lambda p: one_stream_req(base_url, p, warmup_max_tokens, model=model), warm_prompts))

    prompts = [make_prompt(regime.prompt_toks, f"{regime.name}_{i}_{int(time.time())}") for i in range(regime.num_reqs)]
    t0 = time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, regime.concurrency)) as pool:
        results = list(pool.map(lambda p: one_stream_req(base_url, p, regime.max_tokens, model=model), prompts))
    wall = time.perf_counter() - t0
    ok = [r for r in results if r.get("ok")]
    errs = len(results) - len(ok)
    ttfts = sorted(r["ttft_ms"] for r in ok)
    tpots = sorted(r["tpot_ms"] for r in ok if r["tpot_ms"] > 0)
    all_itls = sorted(x for r in ok for x in r["itls"])
    tot_tok = sum(r["n_chunks"] for r in ok)

    prof_summary: dict[str, Any] | None = None
    if prof_dir is not None:
        before = set(prof_dir.rglob("kernel_details.csv"))
        st1 = _post_empty(f"{base_url.rstrip('/')}/start_profile")
        p_prompts = [make_prompt(regime.prompt_toks, f"prof_{regime.name}_{i}_{int(time.time())}") for i in range(regime.concurrency)]
        with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, regime.concurrency)) as pool:
            list(pool.map(lambda p: one_stream_req(base_url, p, min(regime.max_tokens, 32), model=model), p_prompts))
        st2 = _post_empty(f"{base_url.rstrip('/')}/stop_profile")
        if prof_settle_s > 0:
            time.sleep(prof_settle_s)
        after = sorted(set(prof_dir.rglob("kernel_details.csv")) - before, key=lambda p: p.stat().st_mtime)
        if after:
            prof_summary = analyze_prof_dir(after[-1].parent.parent)
            prof_summary["http_start_stop"] = [st1, st2]
        else:
            prof_summary = {"http_start_stop": [st1, st2], "note": "no new kernel_details.csv found"}

    return {
        "regime": regime.name,
        "prompt_toks": regime.prompt_toks,
        "warmup_reqs": n_warm,
        "warmup_prompt_toks": regime.prompt_toks,
        "concurrency": regime.concurrency,
        "num_reqs": regime.num_reqs,
        "ok": len(ok),
        "errs": errs,
        "wall_s": round(wall, 3),
        "qps": round(len(ok) / max(1e-6, wall), 3),
        "out_tok_s": round(tot_tok / max(1e-6, wall), 1),
        "ttft_p50_ms": _pct(ttfts, 0.50),
        "ttft_p95_ms": _pct(ttfts, 0.95),
        "tpot_p50_ms": _pct(tpots, 0.50),
        "tpot_p95_ms": _pct(tpots, 0.95),
        "itl_p50_ms": _pct(all_itls, 0.50),
        "itl_p99_ms": _pct(all_itls, 0.99),
        "profile": prof_summary,
    }


def run_greedy_parity(
    url_a: str,
    url_b: str,
    *,
    model: str = DEFAULT_MODEL,
    max_tokens: int = 96,
) -> dict[str, Any]:
    """Verify deterministic greedy output parity across 4 multi-domain prompts."""
    test_prompts = (
        "Explain in 3 concise bullet points why disaggregated LLM serving separates prefill and decode pools.",
        "Write a Python function to compute the longest increasing subsequence in O(n log n) time.",
        "Calculate step-by-step: 47 * 83 + 192 / 16 - 55.",
        "List 5 critical safety checks for an autonomous vehicle cabin voice controller in Drive gear.",
    )
    matches = 0
    details = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        for idx, p in enumerate(test_prompts):
            fa = pool.submit(one_stream_req, url_a, p, max_tokens, model=model, temperature=0.0)
            fb = pool.submit(one_stream_req, url_b, p, max_tokens, model=model, temperature=0.0)
            ra, rb = fa.result(), fb.result()
            same = bool(ra.get("ok") and rb.get("ok") and ra["text"] == rb["text"])
            if same:
                matches += 1
            details.append({
                "idx": idx,
                "exact_match": same,
                "len_a": len(ra.get("text", "")),
                "len_b": len(rb.get("text", "")),
            })
    return {"exact_matches": matches, "total": len(test_prompts), "details": details}


def compute_reprofile_deltas(control: list[dict[str, Any]], candidate: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Compute per-regime macro latency/QPS and micro NPU compute deltas."""
    deltas = []
    for c, n in zip(control, candidate):
        cp, np_ = c.get("profile") or {}, n.get("profile") or {}
        c_ms = float(cp.get("total_compute_ms") or 0.0)
        n_ms = float(np_.get("total_compute_ms") or 0.0)
        deltas.append({
            "regime": c["regime"],
            "qps_delta_pct": round((n["qps"] / max(1e-6, c["qps"]) - 1.0) * 100.0, 2),
            "ttft_p50_delta_pct": round((n["ttft_p50_ms"] / max(1e-6, c["ttft_p50_ms"]) - 1.0) * 100.0, 2),
            "tpot_p50_delta_pct": round((n["tpot_p50_ms"] / max(1e-6, c["tpot_p50_ms"]) - 1.0) * 100.0, 2)
            if c["tpot_p50_ms"] > 0
            else 0.0,
            "itl_p50_delta_pct": round((n["itl_p50_ms"] / max(1e-6, c["itl_p50_ms"]) - 1.0) * 100.0, 2)
            if c["itl_p50_ms"] > 0
            else 0.0,
            "npu_compute_delta_pct": round((n_ms / c_ms - 1.0) * 100.0, 2) if c_ms > 0 and n_ms > 0 else None,
            "kernel_count_delta": (
                int(np_.get("total_kernels", 0)) - int(cp.get("total_kernels", 0))
                if "total_kernels" in cp and "total_kernels" in np_
                else None
            ),
        })
    return deltas


def run_reprofile_4regime(
    ctrl_url: str,
    *,
    cand_url: str = "",
    model: str = DEFAULT_MODEL,
    ctrl_prof_dir: Path | None = None,
    cand_prof_dir: Path | None = None,
    regimes: tuple[ReprofileRegime, ...] = CANONICAL_REGIMES,
    warmup_max_reqs: int = 4,
    warmup_max_tokens: int = 16,
    prof_settle_s: float = 2.0,
) -> dict[str, Any]:
    """Execute full 4-Regime Re-Profile A/B (with full-length warmup & steady-state profiler)."""
    out: dict[str, Any] = {"model": model, "control": [], "candidate": [], "parity": None, "deltas": []}
    if cand_url:
        out["parity"] = run_greedy_parity(ctrl_url, cand_url, model=model)
    for reg in regimes:
        out["control"].append(
            run_regime(
                ctrl_url,
                reg,
                model=model,
                prof_dir=ctrl_prof_dir,
                warmup_max_reqs=warmup_max_reqs,
                warmup_max_tokens=warmup_max_tokens,
                prof_settle_s=prof_settle_s,
            )
        )
        if cand_url:
            out["candidate"].append(
                run_regime(
                    cand_url,
                    reg,
                    model=model,
                    prof_dir=cand_prof_dir,
                    warmup_max_reqs=warmup_max_reqs,
                    warmup_max_tokens=warmup_max_tokens,
                    prof_settle_s=prof_settle_s,
                )
            )
    if out["candidate"]:
        out["deltas"] = compute_reprofile_deltas(out["control"], out["candidate"])
    return out


_SHORTHAND_REGIMES: dict[str, ReprofileRegime] = {
    "1k_c16": ReprofileRegime("1k_c16", 1024, 64, 16, 48),
    "4k_c64": ReprofileRegime("4k_c64", 4096, 64, 64, 128),
    "1k_c128": ReprofileRegime("1k_c128", 1024, 64, 128, 256),
    "16k_c4": ReprofileRegime("16k_c4", 16384, 16, 4, 8),
}


def parse_regimes_csv(raw: str) -> tuple[ReprofileRegime, ...]:
    if not raw or raw.strip().lower() == "all":
        return CANONICAL_REGIMES
    by_name = {r.name: r for r in CANONICAL_REGIMES}
    by_name.update(_SHORTHAND_REGIMES)
    out: list[ReprofileRegime] = []
    for tok in (x.strip() for x in raw.split(",") if x.strip()):
        if tok in by_name:
            out.append(by_name[tok])
        else:
            raise ValueError(f"Unknown regime {tok!r}; choices={sorted(by_name)}")
    return tuple(out) or CANONICAL_REGIMES


def _main_impl(argv: list[str] | None = None) -> int:
    import argparse

    ap = argparse.ArgumentParser(description="4-Regime Full-Length Warmup Re-Profile Benchmark")
    ap.add_argument("--url", required=True, help="Control (or single-target) OpenAI base URL")
    ap.add_argument("--cand-url", default="", help="Optional Candidate OpenAI base URL for A/B")
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--regimes", default="all", help="Comma-separated regime names or 'all'")
    ap.add_argument("--ctrl-prof-dir", default="", help="Optional profiler output dir for control")
    ap.add_argument("--cand-prof-dir", default="", help="Optional profiler output dir for candidate")
    ap.add_argument("--warmup-max-reqs", type=int, default=4)
    ap.add_argument("--warmup-max-tokens", type=int, default=16)
    ap.add_argument("--output-json", "--out", dest="output_json", required=True)
    args = ap.parse_args(argv)

    regs = parse_regimes_csv(args.regimes)
    res = run_reprofile_4regime(
        args.url,
        cand_url=args.cand_url,
        model=args.model,
        ctrl_prof_dir=Path(args.ctrl_prof_dir) if args.ctrl_prof_dir else None,
        cand_prof_dir=Path(args.cand_prof_dir) if args.cand_prof_dir else None,
        regimes=regs,
        warmup_max_reqs=args.warmup_max_reqs,
        warmup_max_tokens=args.warmup_max_tokens,
    )
    out_p = Path(args.output_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(res, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    for r in res["control"]:
        print(
            f"[REPROFILE][CTRL] {r['regime']}: qps={r['qps']} tok/s={r['out_tok_s']} "
            f"ttft50={r['ttft_p50_ms']}ms tpot50={r['tpot_p50_ms']}ms itl50={r['itl_p50_ms']}ms errs={r['errs']}",
            flush=True,
        )
    for r in res["candidate"]:
        print(
            f"[REPROFILE][CAND] {r['regime']}: qps={r['qps']} tok/s={r['out_tok_s']} "
            f"ttft50={r['ttft_p50_ms']}ms tpot50={r['tpot_p50_ms']}ms itl50={r['itl_p50_ms']}ms errs={r['errs']}",
            flush=True,
        )
    for d in res["deltas"]:
        print(f"[REPROFILE][DELTA] {d['regime']}: qps={d['qps_delta_pct']:+.2f}% tpot50={d['tpot_p50_delta_pct']:+.2f}% itl50={d['itl_p50_delta_pct']:+.2f}%", flush=True)
    return 0


def main(argv: list[str] | None = None) -> int:
    if os.environ.get("INFER_RSI_PROFILE_LOG"):
        try:
            from infer_rsi.ops.tool_kb_profiler import profile_cli_main
            return profile_cli_main("reprofile_4regime", _main_impl, argv)
        except ImportError:
            pass
    return _main_impl(argv)


if __name__ == "__main__":
    raise SystemExit(main())
