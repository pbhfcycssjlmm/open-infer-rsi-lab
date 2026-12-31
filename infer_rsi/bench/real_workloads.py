# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Real-scenario open-source workload loaders for Benchmark v3.

Replaces toy cycling templates with authentic multi-turn dialogues, Function-Call AST
suites, hierarchical byte-0-shared RAG prefixes (no artificial salt at offset 0!),
calibrated `(input_len, output_len)` distributions with natural EOS, and realistic
multi-tier multimodal + sustained multi-phase tidal specs.
"""
from __future__ import annotations

import json
import math
import random
from pathlib import Path
from typing import Any

from infer_rsi.bench.auto_cockpit import CockpitFCCase, evaluate_tool_call_ast, generate_cockpit_fc_regression_suite
from infer_rsi.bench.loadgen_engines import BenchRequestSpec

# Joint (input_median, input_sigma, output_median, output_sigma, max_output_cap) profiles.
LENGTH_PROFILES: dict[str, tuple[float, float, float, float, int]] = {
    "short_fc_online": (320.0, 0.35, 96.0, 0.40, 256),
    "multiturn_chat": (1024.0, 0.65, 224.0, 0.60, 1024),
    "cold_longctx_hol": (16384.0, 0.30, 192.0, 0.45, 512),
    "hot_manual_rag": (8192.0, 0.25, 192.0, 0.45, 512),
    "vision_realtime_1cam": (2200.0, 0.15, 96.0, 0.35, 256),
    "vision_surround_4cam": (8198.0, 0.12, 160.0, 0.35, 384),
    "tidal_peak_prefill": (14000.0, 0.20, 64.0, 0.35, 160),
    "tidal_night_decode": (384.0, 0.30, 512.0, 0.40, 1024),
}

REAL_SCENARIOS: tuple[str, ...] = (
    "short_fc_online",
    "multiturn_chat",
    "cold_longctx_hol",
    "hot_manual_rag",
    "vision_realtime_1cam",
    "vision_surround_4cam",
    "tidal_multi_phase",
)

_RAG_SYSTEM_PREFIX = (
    "你是智能座舱与车云工程助手。请严格依据下方车辆手册与诊断规范回答，输出准确、简洁、可执行的中文建议；"
    "涉及安全边界时必须提示驾驶员接管条件。\n"
    "【标准规程总则】1. 高速领航辅助属于 L2 级组合辅助功能，恶劣天气或施工区必须提醒接管；"
    "2. 动力电池低温快充需先触发热管理预热至 20-30°C；3. 涉水深度不得超过轮毂中心线；"
    "4. 发生高压告警或碰撞展开气囊时优先保证乘员逃生并提示断电状态。\n"
)


def sample_length_distribution(rng: random.Random, profile: str) -> tuple[int, int]:
    """Sample authentic log-normal `(input_tokens, output_tokens)` pair without rigid scalar lock."""
    in_med, in_sig, out_med, out_sig, out_cap = LENGTH_PROFILES.get(profile, LENGTH_PROFILES["multiturn_chat"])
    in_tok = max(32, int(round(rng.lognormvariate(math.log(in_med), in_sig))))
    out_tok = max(16, min(out_cap, int(round(rng.lognormvariate(math.log(out_med), out_sig)))))
    return in_tok, out_tok


def load_multiturn_chat_jsonl(path: str | Path, *, limit: int = 256) -> list[dict[str, Any]]:
    """Load real OpenAI/ShareGPT-style multi-turn chat records from JSONL."""
    items: list[dict[str, Any]] = []
    for raw in Path(path).read_text(encoding="utf-8").splitlines():
        if not raw.strip():
            continue
        obj = json.loads(raw)
        msgs = obj.get("messages") or obj.get("conversations")
        if isinstance(msgs, list) and msgs:
            norm = []
            for m in msgs:
                if not isinstance(m, dict):
                    continue
                role = str(m.get("role") or ("user" if m.get("from") == "human" else "assistant"))
                content = m.get("content") if "content" in m else m.get("value", "")
                norm.append({"role": role, "content": content})
            if norm:
                items.append({
                    "messages": norm,
                    "session_id": str(obj.get("session_id") or obj.get("id") or f"sess-{len(items)}"),
                    "max_tokens": int(obj.get("max_tokens") or 256),
                })
        elif obj.get("prompt"):
            items.append({
                "messages": [{"role": "user", "content": str(obj["prompt"])}],
                "session_id": str(obj.get("session_id") or f"sess-{len(items)}"),
                "max_tokens": int(obj.get("max_tokens") or 256),
            })
        if len(items) >= limit:
            break
    return items


def load_function_call_jsonl(path: str | Path | None = None, *, limit: int = 200) -> list[dict[str, Any]]:
    """Load real BFCL/ToolBench-style FC JSONL, or fall back to cockpit 200-case AST suite."""
    if path is not None and Path(path).is_file():
        out: list[dict[str, Any]] = []
        for raw in Path(path).read_text(encoding="utf-8").splitlines():
            if not raw.strip():
                continue
            obj = json.loads(raw)
            out.append({
                "prompt": str(obj.get("prompt") or ""),
                "expected_tool_call": obj.get("expected_tool_call") or obj.get("ground_truth"),
                "max_tokens": int(obj.get("max_tokens") or 192),
            })
            if len(out) >= limit:
                break
        if out:
            return out
    cases = generate_cockpit_fc_regression_suite(n=limit)
    return [
        {
            "prompt": c.asr_text,
            "expected_tool_call": {
                "case_id": c.case_id,
                "category": c.category,
                "gear": c.gear,
                "speed_kph": c.speed_kph,
                "expected_tools": list(c.expected_tools),
                "required_args": dict(c.required_args),
                "must_refuse": bool(c.must_refuse),
            },
            "max_tokens": 192,
        }
        for c in cases
    ]


def load_rag_prefix_jsonl(path: str | Path, *, limit: int = 128) -> list[dict[str, Any]]:
    """Load hierarchical RAG JSONL (`shared_prefix`, `retrieval_chunk`, `question`) with ZERO byte-0 salt."""
    out: list[dict[str, Any]] = []
    for raw in Path(path).read_text(encoding="utf-8").splitlines():
        if not raw.strip():
            continue
        obj = json.loads(raw)
        prefix = str(obj.get("shared_prefix") or _RAG_SYSTEM_PREFIX)
        chunk = str(obj.get("retrieval_chunk") or obj.get("context") or "")
        q = str(obj.get("question") or obj.get("prompt") or "")
        out.append({"prompt": f"{prefix}\n{chunk}\n问题：{q}", "max_tokens": int(obj.get("max_tokens") or 256)})
        if len(out) >= limit:
            break
    return out


def build_real_scenario_specs(
    scenario: str,
    *,
    count: int = 120,
    seed: int = 20261231,
    phase_duration_s: float = 120.0,
    dataset_path: str | Path | None = None,
    vision_dataset_dir: str | Path | None = None,
) -> list[BenchRequestSpec]:
    """Build canonical real-scenario request specs with natural EOS and realistic SLAs."""
    if scenario not in REAL_SCENARIOS:
        raise ValueError(f"Unknown scenario={scenario!r}; expected one of {REAL_SCENARIOS}")
    rng = random.Random(seed)
    specs: list[BenchRequestSpec] = []

    if scenario == "short_fc_online":
        items = load_function_call_jsonl(dataset_path, limit=max(count, 200))
        for i in range(count):
            it = items[i % len(items)]
            _, out_tok = sample_length_distribution(rng, scenario)
            specs.append(BenchRequestSpec(
                req_id=i, prompt=it["prompt"], max_tokens=max(out_tok, int(it["max_tokens"])),
                request_tier="short_fc", ttft_sla_ms=800.0, tpot_sla_ms=35.0, itl_sla_ms=80.0,
                expected_tool_call=it.get("expected_tool_call"),
            ))
        return specs

    if scenario == "multiturn_chat":
        items = load_multiturn_chat_jsonl(dataset_path, limit=count) if dataset_path else []
        for i in range(count):
            in_tok, out_tok = sample_length_distribution(rng, scenario)
            if items:
                it = items[i % len(items)]
                specs.append(BenchRequestSpec(
                    req_id=i, messages=it["messages"], session_id=it["session_id"],
                    max_tokens=max(out_tok, int(it["max_tokens"])),
                    request_tier="multiturn", ttft_sla_ms=1500.0, tpot_sla_ms=40.0, itl_sla_ms=100.0,
                ))
            else:
                body = f"请结合上下文第 {i + 1} 轮讨论，给出推理服务容量规划与 SLO 护栏的 3 条关键结论。" + (" 云服务并发与延迟权衡分析。" * max(1, in_tok // 18))
                specs.append(BenchRequestSpec(
                    req_id=i, prompt=body, session_id=f"sess-{i % 16}", max_tokens=out_tok,
                    request_tier="multiturn", ttft_sla_ms=1500.0, tpot_sla_ms=40.0, itl_sla_ms=100.0,
                ))
        return specs

    if scenario == "cold_longctx_hol":
        for i in range(count):
            is_long = (i % 4 == 0)
            in_tok, out_tok = sample_length_distribution(rng, "cold_longctx_hol" if is_long else "short_fc_online")
            if is_long:
                # Unique cold document per request -> zero accidental APC hits.
                doc = f"[DOC-{seed}-{i}] " + ("行车记录与跨域诊断日志样本段落。" * max(64, in_tok // 16))
                specs.append(BenchRequestSpec(
                    req_id=i, prompt=doc + "\n请总结 3 条关键安全风险与处置动作。", max_tokens=out_tok,
                    request_tier="cold_long_upload", ttft_sla_ms=3000.0, tpot_sla_ms=50.0, itl_sla_ms=120.0,
                ))
            else:
                specs.append(BenchRequestSpec(
                    req_id=i, prompt=f"请输出将主驾温度调至 {18 + (i % 10)}°C 的 JSON 车控指令。", max_tokens=out_tok,
                    request_tier="short_cmd", ttft_sla_ms=800.0, tpot_sla_ms=50.0, itl_sla_ms=120.0,
                ))
        return specs

    if scenario == "hot_manual_rag":
        items = load_rag_prefix_jsonl(dataset_path, limit=count) if dataset_path else []
        for i in range(count):
            in_tok, out_tok = sample_length_distribution(rng, scenario)
            if items:
                it = items[i % len(items)]
                prompt, mt = it["prompt"], max(out_tok, int(it["max_tokens"]))
            else:
                # Byte-0 shared system+manual prefix; dynamic retrieval snippet & query stay at tail.
                prompt = f"{_RAG_SYSTEM_PREFIX}\n检索片段 #{i}：冬季快充与轮胎胎压边界工况。\n问题：针对工况 #{i} 应如何操作？"
                mt = out_tok
            specs.append(BenchRequestSpec(
                req_id=i, prompt=prompt, max_tokens=mt,
                request_tier="hot_manual_rag", ttft_sla_ms=1500.0, tpot_sla_ms=50.0, itl_sla_ms=120.0,
            ))
        return specs

    if scenario in ("vision_realtime_1cam", "vision_surround_4cam"):
        cams = 1 if scenario == "vision_realtime_1cam" else 4
        ttft_sla = 800.0 if cams == 1 else 2500.0
        tpot_sla = 25.0 if cams == 1 else 30.0
        uris_pool: list[list[str]] = []
        if vision_dataset_dir:
            from infer_rsi.bench import ad6_corpus
            _, bundles = ad6_corpus.load_real_vision_dataset(vision_dataset_dir, num_cams=cams)
            uris_pool = [list(b.image_uris) for b in bundles]
        for i in range(count):
            _, out_tok = sample_length_distribution(rng, scenario)
            uris = uris_pool[i % len(uris_pool)] if uris_pool else []
            specs.append(BenchRequestSpec(
                req_id=i, prompt=f"请分析当前 {cams} 路实拍道路画面中的交通参与者与风险。", vision_uris=uris,
                max_tokens=out_tok, request_tier=scenario,
                ttft_sla_ms=ttft_sla, tpot_sla_ms=tpot_sla, itl_sla_ms=75.0,
            ))
        return specs

    # tidal_multi_phase: explicit sustained timestamps across 3 phases (default 120s each = 360s)
    per_phase = max(1, (count + 2) // 3)
    for phase_idx in range(3):
        is_peak = phase_idx in (0, 2)
        prof = "tidal_peak_prefill" if is_peak else "tidal_night_decode"
        base_ms = phase_idx * phase_duration_s * 1000.0
        step_ms = (phase_duration_s * 1000.0) / per_phase
        for j in range(per_phase):
            idx = phase_idx * per_phase + j
            if idx >= count:
                break
            in_tok, out_tok = sample_length_distribution(rng, prof)
            if is_peak:
                prompt = f"[PEAK-{seed}-{idx}] " + ("车队高频上下文与天气预警汇总。" * max(32, in_tok // 16))
                tier = "peak_prefill"
            else:
                prompt = f"夜间行车复盘 #{idx}：请分析能耗、热管理与次日维保建议。"
                tier = "night_long_gen"
            specs.append(BenchRequestSpec(
                req_id=idx, prompt=prompt, max_tokens=out_tok, timestamp_ms=base_ms + j * step_ms,
                request_tier=tier, ttft_sla_ms=2500.0, tpot_sla_ms=50.0, itl_sla_ms=120.0,
            ))
    return specs


def _parse_tool_calls_from_text(text: str) -> list[dict[str, Any]]:
    raw = (text or "").strip()
    if raw.startswith("```"):
        lines = [ln for ln in raw.splitlines() if not ln.strip().startswith("```")]
        raw = "\n".join(lines).strip()
    if not raw:
        return []
    try:
        obj = json.loads(raw)
    except Exception:
        return []
    if isinstance(obj, list):
        return [x for x in obj if isinstance(x, dict)]
    if isinstance(obj, dict):
        if isinstance(obj.get("tool_calls"), list):
            return [x for x in obj["tool_calls"] if isinstance(x, dict)]
        if "name" in obj:
            return [obj]
    return []


def evaluate_fc_ast_rate(records: list[dict[str, Any]], specs_by_id: dict[int, BenchRequestSpec]) -> float | None:
    """Compute Function-Call AST pass rate across requests that carry `expected_tool_call`."""
    checked = 0
    passed = 0
    for rec in records:
        spec = specs_by_id.get(int(rec.get("req_id", -1)))
        if spec is None or not spec.expected_tool_call:
            continue
        checked += 1
        exp = spec.expected_tool_call
        if not isinstance(exp, dict):
            continue
        if "expected_tools" in exp:
            case = CockpitFCCase(
                case_id=str(exp.get("case_id") or f"fc-{spec.req_id}"),
                category=str(exp.get("category") or "single_asr"),
                gear=str(exp.get("gear") or "D"),
                speed_kph=int(exp.get("speed_kph") or 0),
                asr_text=spec.prompt,
                expected_tools=tuple(exp.get("expected_tools") or ()),
                required_args=dict(exp.get("required_args") or {}),
                must_refuse=bool(exp.get("must_refuse", False)),
            )
        elif exp.get("name"):
            case = CockpitFCCase(
                case_id=str(exp.get("case_id") or f"fc-{spec.req_id}"),
                category="single_asr",
                gear="D",
                speed_kph=0,
                asr_text=spec.prompt,
                expected_tools=(str(exp["name"]),),
                required_args={},
                must_refuse=False,
            )
        else:
            continue
        calls = _parse_tool_calls_from_text(str(rec.get("text") or ""))
        ev = evaluate_tool_call_ast(case, calls)
        if ev.get("passed"):
            passed += 1
    return round(passed / checked, 4) if checked > 0 else None


__all__ = (
    "LENGTH_PROFILES",
    "REAL_SCENARIOS",
    "build_real_scenario_specs",
    "evaluate_fc_ast_rate",
    "load_function_call_jsonl",
    "load_multiturn_chat_jsonl",
    "load_rag_prefix_jsonl",
    "sample_length_distribution",
)
