# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Delivery-grade silent pre-traffic warm-up readiness gate for Ascend PD / vLLM endpoints.

Pre-built benchmark suites already include built-in warm-up waves; this gate specifically protects
customer self-service chat trials and live production cutovers right after ``/health`` turns 200.

Supports three configuration tiers aligned 1-to-1 with customer business scenarios:
1. Default profile (``default``): zero-config P->D RDMA link + short/medium warm-up.
2. Scenario profiles matching the customer whitepaper: ``agent_rag``, ``mixed_chat``,
   ``cold_long_qa``, ``long_context_1m``, ``deep_thinking`` (with backward-compatible aliases).
3. Customer custom JSON config (``--config <file.json>``) and/or fixed system-prompt pre-heating
   (``--system-prompt-file <file.txt>``) to pre-populate Prefill/Decode APC before traffic opens.
"""

from __future__ import annotations

import json
import os
import statistics
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Sequence

try:
    from infer_rsi.ops.prefill_capacity_model import steady_state_gate
except ImportError:
    def steady_state_gate(rounds: Sequence[float], tol: float = 0.02) -> dict[str, Any]:
        """Standalone fallback: discard round 1; find first consecutive pair within ``tol``."""
        vals = [float(x) for x in rounds]
        if len(vals) < 3:
            return {"ok": False, "reason": "need >=3 rounds (1 discard + 2 to compare)"}
        for i in range(2, len(vals)):
            a, b = vals[i - 1], vals[i]
            if a > 0 and abs(b - a) / a <= tol:
                return {
                    "ok": True,
                    "steady_from_round": i + 1,
                    "steady_value": round(b, 1),
                    "first_round_penalty_x": round(vals[-1] / vals[0], 3) if vals[0] > 0 else None,
                    "rounds_used": vals,
                }
        return {"ok": False, "reason": f"no two consecutive rounds within {tol:.0%}"}

PROFILE_ALIASES: dict[str, str] = {
    "online_chat": "mixed_chat",
    "coding_agent": "agent_rag",
    "enterprise_rag": "cold_long_qa",
    "reasoning": "deep_thinking",
    "cockpit": "smart_cockpit",
    "automotive": "smart_cockpit",
}

BUILTIN_WARMUP_PROFILES: dict[str, dict[str, Any]] = {
    "default": {
        "scenario_label": "通用开箱默认配置（全 P->D RDMA 建链 + 短/中分桶）",
        "recommended_topology": "4P+4D",
        "description": "Balanced PD delivery default: warms P->D RDMA links and short/medium decode buckets.",
        "num_prefillers": 4,
        "num_decoders": 4,
        "concurrency": 4,
        "enable_thinking": False,
        "require_reasoning_split": False,
        "max_ready_latency_ms": 5000.0,
        "buckets": [
            {"name": "pd_link_short", "prompt_words": 48, "max_tokens": 16, "count": 6},
            {"name": "pd_link_medium", "prompt_words": 384, "max_tokens": 24, "count": 2},
        ],
        "customer_system_prompts": [],
    },
    "agent_rag": {
        "scenario_label": "多轮 Agent / RAG / 工具调用（主力场景，高复用 >= 76%）",
        "recommended_topology": "4P+4D",
        "description": "Multi-turn Agent / RAG / tool-calling: pre-heats shared context into Prefill & Decode APC.",
        "num_prefillers": 4,
        "num_decoders": 4,
        "concurrency": 4,
        "enable_thinking": False,
        "require_reasoning_split": False,
        "max_ready_latency_ms": 6000.0,
        "buckets": [
            {"name": "agent_rag_shared_prefix", "prompt_words": 1536, "max_tokens": 24, "count": 6},
            {"name": "agent_rag_tool_turn", "prompt_words": 128, "max_tokens": 32, "count": 4},
        ],
        "customer_system_prompts": [],
    },
    "mixed_chat": {
        "scenario_label": "中度多轮 / 混合在线对话（中复用 65%–75%）",
        "recommended_topology": "5P+3D",
        "description": "Moderate multi-turn / mixed online chat: saturates dialogue buckets with strict latency gate.",
        "num_prefillers": 5,
        "num_decoders": 3,
        "concurrency": 4,
        "enable_thinking": False,
        "require_reasoning_split": False,
        "max_ready_latency_ms": 2500.0,
        "buckets": [
            {"name": "chat_short", "prompt_words": 64, "max_tokens": 16, "count": 6},
            {"name": "chat_dialogue", "prompt_words": 512, "max_tokens": 32, "count": 4},
        ],
        "customer_system_prompts": [],
    },
    "cold_long_qa": {
        "scenario_label": "冷启动长文档问答 / 零复用流量（低复用 < 62%）",
        "recommended_topology": "6P+2D / 3P+1D",
        "description": "Cold long-document QA / zero-reuse traffic: warms long prefill chunks and all P->D channels.",
        "num_prefillers": 6,
        "num_decoders": 2,
        "concurrency": 4,
        "enable_thinking": False,
        "require_reasoning_split": False,
        "max_ready_latency_ms": 8000.0,
        "buckets": [
            {"name": "cold_long_chunk", "prompt_words": 3072, "max_tokens": 16, "count": 6},
            {"name": "cold_short_qa", "prompt_words": 128, "max_tokens": 24, "count": 4},
        ],
        "customer_system_prompts": [],
    },
    "long_context_1m": {
        "scenario_label": "超长上下文扫描（128K – 1M，单卡 TP=1）",
        "recommended_topology": "TP=1",
        "description": "Ultra-long context scan (128K-1M on single-die TP=1): warms long chunked prefill path.",
        "num_prefillers": 1,
        "num_decoders": 1,
        "concurrency": 2,
        "enable_thinking": False,
        "require_reasoning_split": False,
        "max_ready_latency_ms": 10000.0,
        "buckets": [
            {"name": "long_ctx_chunk", "prompt_words": 4096, "max_tokens": 16, "count": 3},
            {"name": "long_ctx_tail", "prompt_words": 128, "max_tokens": 16, "count": 2},
        ],
        "customer_system_prompts": [],
    },
    "deep_thinking": {
        "scenario_label": "深度思考模式（enable_thinking=true + reasoning-parser 拆分校验）",
        "recommended_topology": "4P+4D",
        "description": "Deep-thinking service: warms CoT decode and enforces reasoning_content split verification.",
        "num_prefillers": 4,
        "num_decoders": 4,
        "concurrency": 2,
        "enable_thinking": True,
        "require_reasoning_split": True,
        "max_ready_latency_ms": 15000.0,
        "buckets": [
            {"name": "cot_verify", "prompt_words": 48, "max_tokens": 64, "count": 4},
        ],
        "customer_system_prompts": [],
    },
    "smart_cockpit": {
        "scenario_label": "智能座舱多模态车控档（2K/4K 车控 Schema + 1 图 / 4–6 环视图 ViT 预热）",
        "recommended_topology": "5P+3D",
        "description": "Smart cockpit ASR->VLM->TTS warm-up: pre-heats 2K/4K COVESA tool schema APC and 1-img / 4-img surround-view ViT buckets.",
        "num_prefillers": 5,
        "num_decoders": 3,
        "concurrency": 4,
        "enable_thinking": False,
        "require_reasoning_split": False,
        "max_ready_latency_ms": 2500.0,
        "buckets": [
            {"name": "cockpit_tool_schema_4k", "prompt_words": 1600, "max_tokens": 32, "count": 4},
            {"name": "cockpit_asr_short_ctrl", "prompt_words": 64, "max_tokens": 32, "count": 4},
            {"name": "cockpit_vit_1img", "prompt_words": 128, "max_tokens": 24, "count": 1, "num_images": 1},
            {"name": "cockpit_vit_4img_surround", "prompt_words": 256, "max_tokens": 24, "count": 1, "num_images": 4},
        ],
        "customer_system_prompts": [],
    },
}


def _canonical_profile_name(profile: str) -> str:
    return PROFILE_ALIASES.get(profile, profile)


def list_warmup_profiles() -> dict[str, dict[str, Any]]:
    """Return deep-copied dictionary of all built-in delivery warm-up profiles."""
    return json.loads(json.dumps(BUILTIN_WARMUP_PROFILES))


def build_warmup_config_template(profile: str = "default") -> dict[str, Any]:
    """Return a clean customer-editable JSON config template derived from a built-in profile."""
    canon = _canonical_profile_name(profile)
    if canon not in BUILTIN_WARMUP_PROFILES:
        raise ValueError(f"Unknown warmup profile {profile!r}; choose from {sorted(BUILTIN_WARMUP_PROFILES)}")
    cfg = json.loads(json.dumps(BUILTIN_WARMUP_PROFILES[canon]))
    cfg["profile"] = canon
    cfg["model"] = "qwen4-35b-a3b"
    cfg["customer_system_prompts"] = [
        "Optional: paste fixed customer system prompt(s) here (or pass --system-prompt-file) to pre-heat P/D APC."
    ]
    return cfg


def resolve_warmup_config(
    *,
    profile: str = "default",
    config_path: str | Path | None = None,
    system_prompt_files: list[str | Path] | None = None,
    overrides: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Merge built-in profile -> optional customer JSON config -> system prompt files -> CLI overrides."""
    canon = _canonical_profile_name(profile)
    if canon not in BUILTIN_WARMUP_PROFILES:
        raise ValueError(f"Unknown warmup profile {profile!r}; choose from {sorted(BUILTIN_WARMUP_PROFILES)}")
    cfg: dict[str, Any] = json.loads(json.dumps(BUILTIN_WARMUP_PROFILES[canon]))
    cfg["profile"] = canon
    cfg["config_source"] = f"builtin:{canon}"

    if config_path:
        p = Path(config_path)
        custom = json.loads(p.read_text(encoding="utf-8"))
        base_prof = custom.get("base_profile") or custom.get("profile")
        if isinstance(base_prof, str):
            base_canon = _canonical_profile_name(base_prof)
            if base_canon in BUILTIN_WARMUP_PROFILES:
                cfg = json.loads(json.dumps(BUILTIN_WARMUP_PROFILES[base_canon]))
                cfg["profile"] = base_canon
        cfg.update(custom)
        cfg["config_source"] = f"custom:{p.name}"

    sys_prompts = list(cfg.get("customer_system_prompts") or [])
    for sp in system_prompt_files or []:
        txt = Path(sp).read_text(encoding="utf-8").strip()
        if txt:
            sys_prompts.append(txt)
    cfg["customer_system_prompts"] = sys_prompts

    for k, v in (overrides or {}).items():
        if v is not None:
            cfg[k] = v
    return cfg


def wait_for_health(base_url: str, *, timeout_s: float = 120.0, poll_interval_s: float = 2.0) -> dict[str, Any]:
    """Wait until ``/healthcheck`` or ``/health`` returns HTTP 200."""
    root = base_url.rstrip("/")
    deadline = time.monotonic() + timeout_s
    t0 = time.monotonic()
    last_err = ""
    while time.monotonic() < deadline:
        for path in ("/healthcheck", "/health"):
            try:
                req = urllib.request.Request(f"{root}{path}", method="GET")
                with urllib.request.urlopen(req, timeout=3.0) as resp:
                    if resp.status == 200:
                        return {
                            "healthy": True,
                            "endpoint": f"{root}{path}",
                            "wait_s": round(time.monotonic() - t0, 2),
                        }
            except Exception as exc:
                last_err = str(exc)
        time.sleep(poll_interval_s)
    return {
        "healthy": False,
        "endpoint": root,
        "wait_s": round(time.monotonic() - t0, 2),
        "error": last_err or "health timeout",
    }


def _synthesize_prompt(bucket_name: str, prompt_words: int, idx: int) -> str:
    base = (
        "Ascend inference readiness warmup token stream covering prefill chunking, "
        "KV cache page allocation, RDMA transfer link activation, and ACLGraph decode dispatch. "
    )
    words = base.split()
    reps = max(1, (max(8, prompt_words) // len(words)) + 1)
    body = " ".join((words * reps)[: max(8, prompt_words)])
    return f"[Warmup bucket={bucket_name} probe={idx}] {body}\nRespond briefly with OK."


def _send_probe(
    base_url: str,
    model: str,
    messages: list[dict[str, str]],
    *,
    bucket: str,
    max_tokens: int,
    timeout_s: float,
    enable_thinking: bool,
) -> dict[str, Any]:
    url = f"{base_url.rstrip('/')}/v1/chat/completions"
    payload = json.dumps(
        {
            "model": model,
            "messages": messages,
            "temperature": 0.0,
            "max_tokens": max_tokens,
            "stream": False,
            "chat_template_kwargs": {"enable_thinking": enable_thinking},
        }
    ).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=payload,
        method="POST",
        headers={"Content-Type": "application/json"},
    )
    t0 = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
            dt_ms = (time.perf_counter() - t0) * 1000.0
            body = json.loads(raw)
            usage = body.get("usage") or {}
            msg = ((body.get("choices") or [{}])[0]).get("message") or {}
            has_reasoning = bool(msg.get("reasoning_content") or msg.get("reasoning"))
            return {
                "ok": True,
                "bucket": bucket,
                "status": resp.status,
                "latency_ms": round(dt_ms, 2),
                "completion_tokens": int(usage.get("completion_tokens") or 0),
                "has_reasoning_split": has_reasoning,
            }
    except Exception as exc:
        dt_ms = (time.perf_counter() - t0) * 1000.0
        return {"ok": False, "bucket": bucket, "status": 0, "latency_ms": round(dt_ms, 2), "error": str(exc)}


def estimate_warmup_duration_s(cfg: dict[str, Any], total_probes: int) -> dict[str, int]:
    """Estimate realistic wall-clock warm-up duration range (seconds) for operator/customer ETA."""
    n_slots = max(int(cfg.get("num_prefillers") or 1), int(cfg.get("num_decoders") or 1))
    conc = max(1, int(cfg.get("concurrency") or 1))
    waves = max(1, (max(0, total_probes - 2) + conc - 1) // conc)
    # Cold P->D RDMA link activation takes ~15-18s across first wave + ~1-2s per warm wave
    base_min = 15 + max(4, n_slots * 2) + waves * 2
    if cfg.get("enable_thinking") or cfg.get("profile") in ("cold_long_qa", "long_context_1m", "deep_thinking"):
        base_min += 10
    est_min = max(10, int(base_min))
    est_max = max(est_min + 15, int(round(est_min * 1.6)))
    return {"min_s": est_min, "max_s": est_max}


def run_warmup_gate(
    base_url: str,
    *,
    model: str = "qwen4-35b-a3b",
    profile: str = "default",
    config_path: str | Path | None = None,
    system_prompt_files: list[str | Path] | None = None,
    num_probes: int | None = None,
    concurrency: int | None = None,
    max_tokens: int | None = None,
    health_timeout_s: float = 120.0,
    request_timeout_s: float = 60.0,
    enable_thinking: bool | None = None,
    announce: bool = True,
    steady_rounds: Sequence[float] | None = None,
    steady_tol: float = 0.02,
) -> dict[str, Any]:
    """Execute delivery-grade health wait + 3-tier silent warm-up gate and emit ready status."""
    if os.environ.get("INFER_RSI_PROFILE_LOG"):
        try:
            from infer_rsi.ops.tool_kb_profiler import ToolProfileSpan
            with ToolProfileSpan("warmup_gate", subcommand=str(profile)) as span:
                res = _run_warmup_gate_body(
                    base_url,
                    model=model,
                    profile=profile,
                    config_path=config_path,
                    system_prompt_files=system_prompt_files,
                    num_probes=num_probes,
                    concurrency=concurrency,
                    max_tokens=max_tokens,
                    health_timeout_s=health_timeout_s,
                    request_timeout_s=request_timeout_s,
                    enable_thinking=enable_thinking,
                    announce=announce,
                    steady_rounds=steady_rounds,
                    steady_tol=steady_tol,
                )
                span.exit_code = 0 if res.get("passed") else 1
                span.outcome_tag = "pass" if res.get("passed") else "fail"
                return res
        except ImportError:
            pass
    return _run_warmup_gate_body(
        base_url,
        model=model,
        profile=profile,
        config_path=config_path,
        system_prompt_files=system_prompt_files,
        num_probes=num_probes,
        concurrency=concurrency,
        max_tokens=max_tokens,
        health_timeout_s=health_timeout_s,
        request_timeout_s=request_timeout_s,
        enable_thinking=enable_thinking,
        announce=announce,
        steady_rounds=steady_rounds,
        steady_tol=steady_tol,
    )


def _run_warmup_gate_body(
    base_url: str,
    *,
    model: str,
    profile: str,
    config_path: str | Path | None,
    system_prompt_files: list[str | Path] | None,
    num_probes: int | None,
    concurrency: int | None,
    max_tokens: int | None,
    health_timeout_s: float,
    request_timeout_s: float,
    enable_thinking: bool | None,
    announce: bool,
    steady_rounds: Sequence[float] | None,
    steady_tol: float,
) -> dict[str, Any]:
    """Internal implementation of run_warmup_gate."""
    cfg = resolve_warmup_config(
        profile=profile,
        config_path=config_path,
        system_prompt_files=system_prompt_files,
        overrides={"concurrency": concurrency, "enable_thinking": enable_thinking},
    )
    eff_model = str(cfg.get("model") or model)
    eff_conc = max(1, int(cfg.get("concurrency") or 4))
    eff_think = bool(cfg.get("enable_thinking", False))
    req_split = bool(cfg.get("require_reasoning_split", False))
    max_ready_ms = float(cfg.get("max_ready_latency_ms") or 10000.0)
    scenario_label = str(cfg.get("scenario_label") or cfg["profile"])

    t_start = time.monotonic()
    health = wait_for_health(base_url, timeout_s=health_timeout_s)
    if not health["healthy"]:
        return {
            "passed": False,
            "ready_banner": "SERVICE_WARMUP_BLOCKED: health endpoint unreachable",
            "profile": cfg["profile"],
            "scenario_label": scenario_label,
            "config_source": cfg["config_source"],
            "health": health,
            "probes": [],
            "warmup_wall_s": round(time.monotonic() - t_start, 2),
        }

    # Build probe plan first so we can announce exact probe count and realistic ETA before warming up
    first_mt = int(max_tokens or 16)
    jobs: list[tuple[str, list[dict[str, str]], int]] = []
    if num_probes is not None:
        for i in range(1, max(1, num_probes)):
            jobs.append(("default_probe", [{"role": "user", "content": _synthesize_prompt("default", 48, i)}], first_mt))
    else:
        idx = 1
        for b in cfg.get("buckets") or []:
            bname = str(b.get("name") or "bucket")
            bwords = int(b.get("prompt_words") or b.get("prompt_tokens_approx") or 64)
            bmt = int(max_tokens or b.get("max_tokens") or 16)
            bcnt = max(1, int(b.get("count") or 1))
            for _ in range(bcnt):
                jobs.append((bname, [{"role": "user", "content": _synthesize_prompt(bname, bwords, idx)}], bmt))
                idx += 1

    # Customer fixed system prompts: warm every Prefill/Decode worker slot so first live turn hits APC
    n_slots = max(int(cfg.get("num_prefillers") or 1), int(cfg.get("num_decoders") or 1))
    sys_prompts = [s for s in (cfg.get("customer_system_prompts") or []) if isinstance(s, str) and s.strip()]
    for sidx, sp_txt in enumerate(sys_prompts):
        for slot in range(n_slots):
            msgs = [
                {"role": "system", "content": sp_txt},
                {"role": "user", "content": f"System-prefix warmup check #{sidx}-{slot}: reply OK."},
            ]
            jobs.append((f"customer_sys_prefix_{sidx}", msgs, min(16, first_mt)))

    total_planned = 2 + len(jobs)
    est_eta = estimate_warmup_duration_s(cfg, total_planned)
    start_banner = (
        f"SERVICE_WARMUP_START: 开始执行全链路预热（场景={scenario_label}，"
        f"共 {total_planned} 条探针，预计约 {est_eta['min_s']}–{est_eta['max_s']} 秒完成，请稍候）..."
    )
    if announce:
        print(start_banner, file=sys.stderr, flush=True)

    first = _send_probe(
        base_url,
        eff_model,
        [{"role": "user", "content": _synthesize_prompt("cold_probe0", 32, 0)}],
        bucket="cold_probe0",
        max_tokens=first_mt,
        timeout_s=request_timeout_s,
        enable_thinking=eff_think,
    )

    wave: list[dict[str, Any]] = []
    if jobs:
        with ThreadPoolExecutor(max_workers=min(eff_conc, len(jobs))) as pool:
            futs = [
                pool.submit(
                    _send_probe,
                    base_url,
                    eff_model,
                    msgs,
                    bucket=bname,
                    max_tokens=mt,
                    timeout_s=request_timeout_s,
                    enable_thinking=eff_think,
                )
                for bname, msgs, mt in jobs
            ]
            wave = [f.result() for f in futs]

    post = _send_probe(
        base_url,
        eff_model,
        [{"role": "user", "content": _synthesize_prompt("post_ready", 32, 999)}],
        bucket="post_ready",
        max_tokens=first_mt,
        timeout_s=request_timeout_s,
        enable_thinking=eff_think,
    )
    all_probes = [first, *wave, post]
    errs = [p for p in all_probes if not p["ok"]]
    split_ok = (not req_split) or any(p.get("has_reasoning_split") for p in all_probes if p["ok"])
    latency_ok = post["ok"] and post["latency_ms"] <= max_ready_ms
    steady_gate_res = steady_state_gate(steady_rounds, tol=steady_tol) if steady_rounds is not None else None
    steady_ok = True if steady_gate_res is None else bool(steady_gate_res.get("ok"))
    passed = (len(errs) == 0) and split_ok and latency_ok and steady_ok
    warm_lats = [p["latency_ms"] for p in wave if p["ok"]]
    banner = (
        "SERVICE_WARMUP_READY: 服务已热身完毕，可以开始正式对话体验"
        if passed
        else f"SERVICE_WARMUP_FAILED: errors={len(errs)}, split_ok={split_ok}, latency_ok={latency_ok}"
    )
    wall_s = round(time.monotonic() - t_start, 2)
    speedup_x = (
        round(first["latency_ms"] / max(0.01, post["latency_ms"]), 2)
        if first["ok"] and post["ok"]
        else None
    )
    ok_cnt = len(all_probes) - len(errs)
    split_lbl = "通过" if (req_split and split_ok) else ("未通过" if req_split else "未开启")
    speedup_txt = f"提速 {speedup_x}x" if speedup_x is not None else "N/A"
    completion_summary = (
        f"预热统计：耗时 {wall_s} s | 探针 {ok_cnt}/{len(all_probes)} 成功（{len(errs)} 错）| "
        f"冷启动首包 {first['latency_ms']:.1f} ms -> 热身后就绪 {post['latency_ms']:.1f} ms（{speedup_txt}）| "
        f"客户前缀预热 {len(sys_prompts)} 条 | 思考拆分校验={split_lbl}"
    )
    if announce:
        print(banner, file=sys.stderr, flush=True)
        print(completion_summary, file=sys.stderr, flush=True)
    res: dict[str, Any] = {
        "passed": passed,
        "start_banner": start_banner,
        "estimated_duration_s": est_eta,
        "ready_banner": banner,
        "completion_summary": completion_summary,
        "profile": cfg["profile"],
        "scenario_label": scenario_label,
        "config_source": cfg["config_source"],
        "health": health,
        "num_probes_total": len(all_probes),
        "customer_prefixes_warmed": len(sys_prompts),
        "errors": len(errs),
        "reasoning_split_verified": split_ok,
        "cold_first_probe_ms": first["latency_ms"],
        "warm_wave_median_ms": round(statistics.median(warm_lats), 2) if warm_lats else None,
        "post_warmup_ready_ms": post["latency_ms"],
        "max_ready_latency_ms": max_ready_ms,
        "cold_to_warm_speedup_x": speedup_x,
        "warmup_wall_s": wall_s,
        "probes": all_probes,
    }
    if steady_gate_res is not None:
        res["steady_state_gate"] = steady_gate_res
    return res


def check_steady_state_gate(rounds: Sequence[float], *, steady_tol: float = 0.02) -> dict[str, Any]:
    """Opt-in steady-state convergence helper (discards round 1; checks 2 consecutive rounds within ``steady_tol``)."""
    return steady_state_gate(rounds, tol=steady_tol)
