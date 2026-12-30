# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Prior-Art Attribution:
#   - Spec-Bench 6-domain prompt taxonomy (MT-Bench, Translation, Summarization,
#     QA, Math Reasoning, RAG): adapted from hemingkx/Spec-Bench (Apache-2.0,
#     Xia et al., "Unlocking Efficiency in Large Language Model Inference:
#     A Comprehensive Survey of Speculative Decoding", ACL 2024 Findings).
#   - Multi-concurrency serving throughput & acceptance-length methodology:
#     inspired by SPEED-Bench (MLSys 2026).
"""Zero-dependency Open-Authority Speculative Benchmark Runner (SpecBench / MATH500)."""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import re
import time
import urllib.request
from pathlib import Path
from typing import Any

MT_SUBCATS = frozenset(
    {"writing", "roleplay", "reasoning", "math", "coding", "extraction", "stem", "humanities"}
)


def default_specbench_dataset(caller_file: Path | None = None) -> Path:
    """Resolve bundled SpecBench 120-item stratified JSONL in repo or standalone bundle."""
    cands: list[Path] = []
    if caller_file is not None:
        cands.append(caller_file.resolve().parent / "data" / "spec_bench_120_stratified.jsonl")
    here = Path(__file__).resolve()
    for anc in here.parents:
        cands.append(anc / "tools" / "mm_bench" / "data" / "spec_bench_120_stratified.jsonl")
        cands.append(anc / "data" / "spec_bench_120_stratified.jsonl")
    for p in cands:
        if p.is_file():
            return p
    return cands[0]


def normalize_domain(category: str) -> str:
    cat = (category or "general").strip().lower()
    return "mt_bench" if cat in MT_SUBCATS else cat


def load_specbench_prompts(path: Path, per_domain: int = 0) -> list[dict[str, Any]]:
    """Load Spec-Bench (turns/category) or generic (prompt/problem) JSONL deterministically."""
    rows: list[dict[str, Any]] = []
    by_dom: dict[str, list[dict[str, Any]]] = {}
    for idx, line in enumerate(path.read_text(encoding="utf-8").splitlines()):
        line = line.strip()
        if not line:
            continue
        obj = json.loads(line)
        turns = obj.get("turns")
        prompt = str(turns[0] if isinstance(turns, list) and turns else obj.get("prompt") or obj.get("problem") or "")
        if not prompt:
            continue
        dom = normalize_domain(str(obj.get("domain") or obj.get("category") or "general"))
        item = {"id": obj.get("question_id", idx), "domain": dom, "prompt": prompt}
        by_dom.setdefault(dom, []).append(item)
    for dom in sorted(by_dom):
        bucket = by_dom[dom]
        rows.extend(bucket[:per_domain] if per_domain > 0 else bucket)
    return rows


def scrape_spec_metrics(base_url: str) -> dict[str, float]:
    """Read vLLM Prometheus speculative-decoding counters (accepted tokens & drafts)."""
    out: dict[str, float] = {}
    try:
        with urllib.request.urlopen(f"{base_url.rstrip('/')}/metrics", timeout=10) as r:
            text = r.read().decode("utf-8", errors="ignore")
    except Exception:
        return out
    for ln in text.splitlines():
        if not ln or ln.startswith("#") or "spec_decode" not in ln:
            continue
        m = re.match(r"^([a-zA-Z0-9_:]+)(?:\{[^}]*\})?\s+([-+0-9.eE]+)$", ln.strip())
        if m:
            out[m.group(1)] = out.get(m.group(1), 0.0) + float(m.group(2))
    return out


def _post_one(
    base_url: str,
    model: str,
    item: dict[str, Any],
    max_tokens: int,
    timeout_s: float,
    enable_thinking: bool,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "model": model,
        "messages": [{"role": "user", "content": item["prompt"]}],
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "stream": True,
        "stream_options": {"include_usage": True},
        "chat_template_kwargs": {"enable_thinking": enable_thinking},
    }
    req = urllib.request.Request(
        f"{base_url.rstrip('/')}/v1/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.monotonic()
    ttft: float | None = None
    out_toks = 0
    in_toks = 0
    chunks = 0
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            for raw_ln in resp:
                ln = raw_ln.decode("utf-8", errors="ignore").strip()
                if not ln.startswith("data:"):
                    continue
                body = ln[5:].strip()
                if body == "[DONE]":
                    break
                ev = json.loads(body)
                usage = ev.get("usage")
                if isinstance(usage, dict):
                    out_toks = int(usage.get("completion_tokens") or out_toks)
                    in_toks = int(usage.get("prompt_tokens") or in_toks)
                choices = ev.get("choices") or []
                if choices:
                    delta = choices[0].get("delta") or {}
                    if (delta.get("content") or delta.get("reasoning_content")) and ttft is None:
                        ttft = time.monotonic() - t0
                    if delta.get("content") or delta.get("reasoning_content"):
                        chunks += 1
        dur = time.monotonic() - t0
        eff_out = out_toks if out_toks > 0 else chunks
        eff_ttft = ttft if ttft is not None else dur
        tpot_ms = ((dur - eff_ttft) * 1000.0 / max(1, eff_out - 1)) if eff_out > 1 else 0.0
        return {
            "ok": True, "domain": item["domain"], "in_tok": in_toks, "out_tok": eff_out,
            "ttft_s": eff_ttft, "dur_s": dur, "tpot_ms": tpot_ms,
        }
    except Exception as exc:
        return {"ok": False, "domain": item["domain"], "error": repr(exc), "dur_s": time.monotonic() - t0}


def run_concurrency_level(
    base_url: str,
    model: str,
    items: list[dict[str, Any]],
    *,
    concurrency: int,
    max_tokens: int,
    timeout_s: float,
    enable_thinking: bool,
) -> dict[str, Any]:
    m0 = scrape_spec_metrics(base_url)
    t_wall0 = time.monotonic()
    with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as ex:
        futs = [
            ex.submit(_post_one, base_url, model, it, max_tokens, timeout_s, enable_thinking)
            for it in items
        ]
        res = [f.result() for f in futs]
    wall_s = max(time.monotonic() - t_wall0, 1e-6)
    m1 = scrape_spec_metrics(base_url)

    ok_rows = [r for r in res if r["ok"]]
    fails = len(res) - len(ok_rows)
    tot_out = sum(r["out_tok"] for r in ok_rows)
    mean_out = round(tot_out / max(1, len(ok_rows)), 2)
    mean_ttft = round(sum(r["ttft_s"] for r in ok_rows) / max(1, len(ok_rows)), 3)
    mean_tpot = round(sum(r["tpot_ms"] for r in ok_rows) / max(1, len(ok_rows)), 2)
    thr = round(tot_out / wall_s, 2)

    d_drafts = m1.get("vllm:spec_decode_num_drafts_total", 0.0) - m0.get("vllm:spec_decode_num_drafts_total", 0.0)
    d_acc = m1.get("vllm:spec_decode_num_accepted_tokens_total", 0.0) - m0.get("vllm:spec_decode_num_accepted_tokens_total", 0.0)
    d_dtok = m1.get("vllm:spec_decode_num_draft_tokens_total", 0.0) - m0.get("vllm:spec_decode_num_draft_tokens_total", 0.0)
    al = round(1.0 + d_acc / d_drafts, 3) if d_drafts > 0 else None
    ar = round(d_acc / d_dtok, 4) if d_dtok > 0 else None

    by_dom: dict[str, dict[str, Any]] = {}
    for dom in sorted({r["domain"] for r in res}):
        d_ok = [r for r in ok_rows if r["domain"] == dom]
        by_dom[dom] = {
            "n_ok": len(d_ok),
            "mean_out": round(sum(r["out_tok"] for r in d_ok) / max(1, len(d_ok)), 1),
            "tpot_ms": round(sum(r["tpot_ms"] for r in d_ok) / max(1, len(d_ok)), 2),
        }
    return {
        "concurrency": concurrency, "n_total": len(items), "failed": fails, "wall_s": round(wall_s, 2),
        "tok_s": thr, "ttft_s": mean_ttft, "tpot_ms": mean_tpot, "al": al, "ar": ar,
        "mean_out": mean_out, "by_domain": by_dom,
    }


def run_specbench_cli(argv: list[str] | None = None, *, caller_file: Path | None = None) -> int:
    ap = argparse.ArgumentParser(description="Tier C Open SpecBench/SPEED-Bench serving evaluator")
    ap.add_argument("--base-url", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--dataset", default=str(default_specbench_dataset(caller_file)))
    ap.add_argument("--per-domain", type=int, default=0, help="Cap prompts per domain (0=all)")
    ap.add_argument("--concurrencies", default="1,4,8,12")
    ap.add_argument("--max-tokens", type=int, default=512)
    ap.add_argument("--timeout-s", type=float, default=180.0)
    ap.add_argument("--enable-thinking", action="store_true")
    ap.add_argument("--arm-label", default="arm")
    ap.add_argument("--out-json", default="")
    args = ap.parse_args(argv)

    items = load_specbench_prompts(Path(args.dataset), per_domain=args.per_domain)
    if not items:
        raise SystemExit(f"No prompts loaded from {args.dataset}")
    concs = [int(x) for x in args.concurrencies.split(",") if x.strip()]
    results = []
    for c in concs:
        row = run_concurrency_level(
            args.base_url, args.model, items, concurrency=c,
            max_tokens=args.max_tokens, timeout_s=args.timeout_s, enable_thinking=args.enable_thinking,
        )
        results.append(row)
        print(f"[{args.arm_label}] c={c} thr={row['tok_s']} tpot={row['tpot_ms']}ms al={row['al']} ar={row['ar']} mean_out={row['mean_out']} fail={row['failed']}", flush=True)
    report = {"arm": args.arm_label, "dataset": args.dataset, "n_prompts": len(items), "results": results}
    txt = json.dumps(report, indent=2, ensure_ascii=False)
    if args.out_json:
        Path(args.out_json).write_text(txt + "\n", encoding="utf-8")
    else:
        print(txt)
    return 0
