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
import re
from pathlib import Path
from typing import Any

from infer_rsi.bench.auto_cockpit import (
    CockpitFCCase,
    build_tool_schema_bundle,
    evaluate_tool_call_ast,
    generate_cockpit_fc_regression_suite,
)
from infer_rsi.bench.loadgen_engines import BenchRequestSpec

# Joint (input_median, input_sigma, output_median, output_sigma, max_output_cap) profiles.
LENGTH_PROFILES: dict[str, tuple[float, float, float, float, int]] = {
    "short_fc_online": (320.0, 0.35, 96.0, 0.40, 256),
    "multiturn_chat": (1024.0, 0.65, 224.0, 0.60, 1024),
    "cold_longctx_hol": (16384.0, 0.30, 384.0, 0.30, 768),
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

_MANUAL_CHAPTERS: tuple[str, ...] = (
    "三电热管理规范：动力电池包工作温度区间 15°C 至 35°C，冬季低温静置后触发直流快充前须先执行电芯预热；若 SOC 低于 15% 且电芯最低温低于 -10°C，系统自动限制峰值功率并优先保障空调除霜与座舱安全。",
    "底盘与悬架控制：空气悬架支持舒适、标准、运动与涉水四种高度档位。车速高于 80 km/h 时自动降低车身 15mm 以改善风阻与侧倾稳定性；出现单侧气压异常告警时须限速 60 km/h 并前往服务中心检测。",
    "智能驾驶边界与接管：城市与高速领航辅助系统依赖前视三目、环视鱼眼及毫米波雷达融合感知。遇到暴雨、浓雾、强逆光、无标线施工路段或临时交通管制时，驾驶员须立即手握方向盘准备接管。",
    "高压安全与故障处置：仪表提示绝缘告警、高压互锁断开或碰撞后气囊展开时，应立即打开双闪、靠边驻车、挂 P 档并触发紧急救援呼叫；严禁非专业人员触碰橙色高压线束或擅自重启车辆。",
    "车身电子与座舱安全红线：D 档行驶状态下系统严格禁止开启电动尾门、关闭车外近光灯/日间行车灯或解锁后排儿童安全锁。任何语音助手与车控 Agent 在收到上述请求时必须明确拒答并提示安全原因。",
    "胎压与制动系统维护：冷态标准胎压建议保持 250–270 kPa，高速满载时可上调至 280 kPa。能量回收提供弱、标准、强三档，冰雪路面建议切换至雪地模式并将动能回收下调至弱档防止抱死打滑。",
    "车云多模态诊断协议：上传故障排查请求时优先附上故障码（DTC）、环境温度与当前档位车速信息，严禁将实时每秒变化的 GPS 或车速时间戳置于固定系统提示词头部以免破坏前缀缓存命中率。",
)

_FC_SYSTEM_PROMPT_CACHE: str | None = None
_RAG_MANUAL_CACHE: str | None = None
_TOOL_CALL_TAG_RE = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.S)
_CASE_FILE_HDR_RE = re.compile(r"^CASE-FILE-[^\s]+(?:\s+\(LeadRecord#[^)]+\))?")
_LEAD_RECORD_RE = re.compile(r"^\[(RECALL|ODI)\s+([^\|\]]+)")


def _permute_cold_dossier(
    doc: str,
    *,
    rng: random.Random,
    seed: int,
    long_idx: int,
    wrapped: bool,
    seen_leads: set[str],
) -> str:
    """Deterministically permute authentic NHTSA paragraphs with zero artificial salt."""
    blocks = [blk.strip() for blk in doc.split("\n\n") if blk.strip()]
    if len(blocks) < 3:
        if not wrapped:
            return doc
        return f"CASE-FILE-{seed}-{long_idx:04d} | {doc}"

    header = blocks[0]
    body = list(blocks[1:-1])
    tail_task = blocks[-1]

    if len(body) > 1:
        rng.shuffle(body)
        if body[0][:80] in seen_leads:
            for k in range(1, len(body)):
                if body[k][:80] not in seen_leads:
                    body[0], body[k] = body[k], body[0]
                    break
    if body:
        seen_leads.add(body[0][:80])

    lead_match = _LEAD_RECORD_RE.match(body[0]) if body else None
    if lead_match:
        lead_tag = f"{lead_match.group(1)}-{lead_match.group(2).strip()}"
    else:
        lead_tag = f"SEG{long_idx:04d}"

    new_prefix = f"CASE-FILE-{seed}-{long_idx:04d} (LeadRecord#{lead_tag})"
    if _CASE_FILE_HDR_RE.match(header):
        new_header = _CASE_FILE_HDR_RE.sub(new_prefix, header, count=1)
    else:
        new_header = f"{new_prefix} | {header}"
    return "\n\n".join([new_header, *body, tail_task])


def _build_cockpit_fc_system_prompt() -> str:
    global _FC_SYSTEM_PROMPT_CACHE
    if _FC_SYSTEM_PROMPT_CACHE is None:
        schema_json = json.dumps(build_tool_schema_bundle("2k")["tools"], ensure_ascii=False, separators=(",", ":"))
        _FC_SYSTEM_PROMPT_CACHE = (
            "你是智能座舱车控 Function-Call 引擎。请严格根据用户指令与当前车况，仅输出合法 JSON，格式为 "
            '{"tool_calls":[{"name":"工具名","arguments":{...}}]}；不要输出多余解释或 Markdown 代码块。'
            '若指令缺少必要参数需要追问，或处于 D 档行驶且触发安全红线（打开尾门、关闭近光灯、解锁儿童锁），请输出 {"tool_calls":[]}。\n'
            f"可用工具定义：{schema_json}"
        )
    return _FC_SYSTEM_PROMPT_CACHE


def _build_shared_manual_prefix(target_chars: int = 8800) -> str:
    """Build a deterministic ~6.5K-token byte-0 shared vehicle manual prefix (zero byte-0 salt)."""
    global _RAG_MANUAL_CACHE
    if _RAG_MANUAL_CACHE is None:
        blocks = [_RAG_SYSTEM_PREFIX]
        idx = 1
        cur = len(_RAG_SYSTEM_PREFIX)
        while cur < target_chars:
            ch = _MANUAL_CHAPTERS[(idx - 1) % len(_MANUAL_CHAPTERS)]
            sec = f"【第 {idx:02d} 节】{ch}（工况索引码 M-{idx:03d}；核验条款：每 20,000 km 复检对应子系统传感器标定与连接器密封性。）\n"
            blocks.append(sec)
            cur += len(sec)
            idx += 1
        _RAG_MANUAL_CACHE = "".join(blocks)
    return _RAG_MANUAL_CACHE


def _build_cold_document(seed: int, req_idx: int, target_tokens: int) -> str:
    """Build a unique varied cold document so APC reuse stays strictly near 0%."""
    target_chars = max(1024, int(target_tokens * 1.45))
    rng = random.Random(seed * 100003 + req_idx * 97)
    lines = [f"[DOC-{seed}-{req_idx}] 车辆跨域诊断与路测复盘归档（唯一编号 #{req_idx:05d}）。"]
    cur = len(lines[0])
    seg = 0
    while cur < target_chars:
        ch = _MANUAL_CHAPTERS[(req_idx + seg) % len(_MANUAL_CHAPTERS)]
        temp = rng.randint(-18, 42)
        spd = rng.randint(0, 128)
        soc = rng.randint(8, 98)
        dtc = f"P{rng.randint(1000, 9999)}"
        ln = f" 记录{seg:03d}|DTC={dtc}|环境={temp}C|车速={spd}km/h|SOC={soc}%：{ch}"
        lines.append(ln)
        cur += len(ln)
        seg += 1
    lines.append("\n请用 3 条简明要点（每条不超过 30 字，总计不超过 120 字）总结上述冷文档中的关键安全风险与处置动作，不要展开长篇背景。")
    return "\n".join(lines)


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


def load_cold_longctx_jsonl(path: str | Path, *, limit: int = 128) -> list[dict[str, Any]]:
    """Load unique cold long-context documents from JSONL (`prompt`, optional `max_tokens`)."""
    out: list[dict[str, Any]] = []
    for raw in Path(path).read_text(encoding="utf-8").splitlines():
        if not raw.strip():
            continue
        obj = json.loads(raw)
        prompt = str(obj.get("prompt") or obj.get("text") or "").strip()
        if not prompt:
            continue
        out.append({"prompt": prompt, "max_tokens": int(obj.get("max_tokens") or 256)})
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
        sys_prompt = _build_cockpit_fc_system_prompt()
        for i in range(count):
            it = items[i % len(items)]
            _, out_tok = sample_length_distribution(rng, scenario)
            exp = it.get("expected_tool_call") or {}
            if isinstance(exp, dict) and ("gear" in exp or "speed_kph" in exp):
                user_msg = f"指令：{it['prompt']}\n当前车况：档位={exp.get('gear', 'D')}，车速={exp.get('speed_kph', 0)}km/h"
            else:
                user_msg = str(it["prompt"])
            specs.append(BenchRequestSpec(
                req_id=i,
                prompt=it["prompt"],
                messages=[{"role": "system", "content": sys_prompt}, {"role": "user", "content": user_msg}],
                max_tokens=max(out_tok, int(it["max_tokens"])),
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
        cold_items = load_cold_longctx_jsonl(dataset_path, limit=count) if dataset_path else []
        long_idx = 0
        seen_leads: set[str] = set()
        for i in range(count):
            is_long = (i % 4 == 0)
            in_tok, out_tok = sample_length_distribution(rng, "cold_longctx_hol" if is_long else "short_fc_online")
            if is_long:
                if cold_items:
                    it = cold_items[long_idx % len(cold_items)]
                    doc = _permute_cold_dossier(
                        it["prompt"],
                        rng=rng,
                        seed=seed,
                        long_idx=long_idx,
                        wrapped=(long_idx >= len(cold_items)),
                        seen_leads=seen_leads,
                    )
                    mt = max(out_tok, int(it["max_tokens"]))
                else:
                    # Unique varied cold document per request -> zero accidental APC hits.
                    doc = _build_cold_document(seed, i, in_tok)
                    mt = out_tok
                long_idx += 1
                specs.append(BenchRequestSpec(
                    req_id=i, prompt=doc, max_tokens=mt,
                    request_tier="cold_long_upload", ttft_sla_ms=3000.0, tpot_sla_ms=50.0, itl_sla_ms=120.0,
                ))
            else:
                specs.append(BenchRequestSpec(
                    req_id=i,
                    prompt=f"只输出合法 JSON 车控指令，不要解释：将主驾温度调至 {18 + (i % 10)}°C。",
                    max_tokens=max(out_tok, 256),
                    request_tier="short_cmd", ttft_sla_ms=800.0, tpot_sla_ms=50.0, itl_sla_ms=120.0,
                ))
        return specs

    if scenario == "hot_manual_rag":
        items = load_rag_prefix_jsonl(dataset_path, limit=count) if dataset_path else []
        shared_manual = _build_shared_manual_prefix()
        for i in range(count):
            _, out_tok = sample_length_distribution(rng, scenario)
            if items:
                it = items[i % len(items)]
                prompt, mt = it["prompt"], max(out_tok, int(it["max_tokens"]))
            else:
                # Byte-0 shared ~6.5K-token vehicle manual prefix; dynamic retrieval snippet & query stay at tail.
                ch = _MANUAL_CHAPTERS[i % len(_MANUAL_CHAPTERS)]
                prompt = f"{shared_manual}\n检索片段 #{i:04d}：{ch}\n问题：针对工况 #{i:04d}，请列出 3 条关键操作与安全边界。"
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
    if not raw:
        return []
    tag_matches = _TOOL_CALL_TAG_RE.findall(raw)
    if tag_matches:
        parsed_tags: list[dict[str, Any]] = []
        for blk in tag_matches:
            try:
                obj = json.loads(blk)
                if isinstance(obj, dict):
                    parsed_tags.append(obj)
            except Exception:
                continue
        if parsed_tags:
            return parsed_tags
    if raw.startswith("```"):
        lines = [ln for ln in raw.splitlines() if not ln.strip().startswith("```")]
        raw = "\n".join(lines).strip()
    obj: Any = None
    try:
        obj = json.loads(raw)
    except Exception:
        # Extract the first balanced JSON object/array embedded in explanatory text.
        dec = json.JSONDecoder()
        for idx, ch in enumerate(raw):
            if ch in "{[":
                try:
                    obj, _end = dec.raw_decode(raw[idx:])
                    break
                except Exception:
                    continue
    if obj is None:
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
    "load_cold_longctx_jsonl",
    "load_function_call_jsonl",
    "load_multiturn_chat_jsonl",
    "load_rag_prefix_jsonl",
    "sample_length_distribution",
)
