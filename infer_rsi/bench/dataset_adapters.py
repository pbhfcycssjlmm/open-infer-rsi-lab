#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Zero-dependency open-source dataset adapters for Benchmark v3 (`real_workloads.py`).

Two strictly separated tracks:
  1. **AD / Smart-Cockpit Primary Exam (100% open & commercially usable automotive corpora)**:
     - `fetch_nhtsa_public_records`: US Federal Public Domain (17 U.S.C. § 105) NHTSA recalls & complaints
     - `build_nhtsa_cold_longctx_jsonl`: unique 16K–24K automotive diagnostic case files (0% prefix overlap)
     - `build_nhtsa_hot_rag_jsonl`: byte-0 shared NHTSA recall/remedy manual + dynamic owner complaint tail
     - `build_cockpit_multiturn_jsonl`: COVESA VSS cockpit multi-turn dialogues with D-gear safety refusals
  2. **Optional General Cloud-Inference Extensions (NOT part of the AD/Cockpit primary exam)**:
     - `convert_sharegpt_to_multiturn_jsonl`: ShareGPT -> `load_multiturn_chat_jsonl`
     - `convert_bfcl_to_fc_jsonl`: BFCL -> `load_function_call_jsonl`
     - `convert_manual_to_rag_jsonl`: generic manuals -> `load_rag_prefix_jsonl`

Strict invariant: ZERO byte-0 random salt is ever injected into system prompts or shared
manual prefixes, preserving authentic APC / Prefix-Cache hit behavior.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
import random
import re
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any, Iterable, Iterator

_ROLE_MAP: dict[str, str] = {
    "human": "user",
    "user": "user",
    "gpt": "assistant",
    "assistant": "assistant",
    "model": "assistant",
    "system": "system",
}
_CALL_NAME_RE = re.compile(r"^\s*([A-Za-z_][A-Za-z0-9_.-]*)\s*\(")


def _iter_json_records(src: Path) -> tuple[Iterator[dict[str, Any]], list[int]]:
    """Yield dict records from either a JSONL file or a JSON array file; count skipped bad lines."""
    skipped_counter = [0]
    raw_text = src.read_text(encoding="utf-8")
    stripped = raw_text.lstrip()

    def _gen() -> Iterator[dict[str, Any]]:
        if stripped.startswith("["):
            try:
                parsed = json.loads(raw_text)
            except Exception:
                skipped_counter[0] += 1
                return
            if isinstance(parsed, list):
                for item in parsed:
                    if isinstance(item, dict):
                        yield item
                    else:
                        skipped_counter[0] += 1
            return
        for line in raw_text.splitlines():
            s = line.strip()
            if not s:
                continue
            try:
                obj = json.loads(s)
            except Exception:
                skipped_counter[0] += 1
                continue
            if isinstance(obj, dict):
                yield obj
            else:
                skipped_counter[0] += 1

    return _gen(), skipped_counter


def convert_sharegpt_to_multiturn_jsonl(
    src: str | Path,
    dst: str | Path,
    *,
    max_items: int = 256,
) -> dict[str, Any]:
    """[通用云推理可选扩展 · 非智驾/座舱主考卷] Convert ShareGPT JSON/JSONL (`conversations`/`messages`)."""
    src_path, dst_path = Path(src), Path(dst)
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    records, skipped = _iter_json_records(src_path)
    written = 0
    with dst_path.open("w", encoding="utf-8") as fh:
        for obj in records:
            if written >= max_items:
                break
            raw_msgs = obj.get("messages") or obj.get("conversations")
            if not isinstance(raw_msgs, list) or not raw_msgs:
                skipped[0] += 1
                continue
            norm: list[dict[str, str]] = []
            for m in raw_msgs:
                if not isinstance(m, dict):
                    continue
                raw_role = str(m.get("role") or m.get("from") or "").strip().lower()
                role = _ROLE_MAP.get(raw_role, "user" if raw_role else "")
                raw_val = m.get("content") if "content" in m else m.get("value")
                content = str(raw_val).strip() if raw_val is not None else ""
                if not role or not content:
                    continue
                norm.append({"role": role, "content": content})
            if not norm:
                skipped[0] += 1
                continue
            row = {
                "session_id": str(obj.get("session_id") or obj.get("id") or f"sharegpt-{written:04d}"),
                "messages": norm,
                "max_tokens": int(obj.get("max_tokens") or 256),
            }
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
            written += 1
    return {"format": "sharegpt", "written": written, "skipped": skipped[0], "dst": str(dst_path)}


def _extract_bfcl_prompt(obj: dict[str, Any]) -> str:
    q = obj.get("question")
    if isinstance(q, str) and q.strip():
        return q.strip()
    if isinstance(q, list):
        turns = q[0] if (q and isinstance(q[0], list)) else q
        parts: list[str] = []
        for item in turns:
            if isinstance(item, dict):
                role = str(item.get("role") or "").lower()
                content = str(item.get("content") or "").strip()
                if content and role in ("", "user", "human"):
                    parts.append(content)
            elif isinstance(item, str) and item.strip():
                parts.append(item.strip())
        if parts:
            return "\n".join(parts)
    if obj.get("prompt"):
        return str(obj["prompt"]).strip()
    msgs = obj.get("messages")
    if isinstance(msgs, list):
        for m in reversed(msgs):
            if isinstance(m, dict) and str(m.get("role") or "").lower() in ("user", "human"):
                c = str(m.get("content") or "").strip()
                if c:
                    return c
    return ""


def _normalize_bfcl_ground_truth(gt: Any, case_id: str) -> dict[str, Any]:
    """Normalize BFCL `ground_truth` / `expected_tool_call` for `evaluate_fc_ast_rate`."""
    if isinstance(gt, dict):
        if "expected_tools" in gt:
            return dict(gt)
        if gt.get("name"):
            args = gt.get("arguments") if isinstance(gt.get("arguments"), dict) else {}
            return {
                "case_id": case_id,
                "expected_tools": [str(gt["name"])],
                "required_args": args,
                "must_refuse": False,
            }
    tools: list[str] = []
    req_args: dict[str, Any] = {}
    items = gt if isinstance(gt, list) else ([gt] if gt is not None else [])
    for entry in items:
        if isinstance(entry, dict):
            if "name" in entry:
                tools.append(str(entry["name"]))
                if isinstance(entry.get("arguments"), dict):
                    req_args.update(entry["arguments"])
            else:
                for fn_name, fn_args in entry.items():
                    tools.append(str(fn_name))
                    if isinstance(fn_args, dict):
                        for k, v in fn_args.items():
                            req_args[k] = v[0] if isinstance(v, list) and len(v) == 1 else v
        elif isinstance(entry, str):
            m = _CALL_NAME_RE.match(entry)
            if m:
                tools.append(m.group(1))
    return {
        "case_id": case_id,
        "expected_tools": tools,
        "required_args": req_args,
        "must_refuse": len(tools) == 0,
    }


def convert_bfcl_to_fc_jsonl(
    src: str | Path,
    dst: str | Path,
    *,
    max_items: int = 200,
) -> dict[str, Any]:
    """[通用云推理可选扩展 · 非智驾/座舱主考卷] Convert BFCL JSON/JSONL + `ground_truth`."""
    src_path, dst_path = Path(src), Path(dst)
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    records, skipped = _iter_json_records(src_path)
    written = 0
    with dst_path.open("w", encoding="utf-8") as fh:
        for obj in records:
            if written >= max_items:
                break
            prompt = _extract_bfcl_prompt(obj)
            if not prompt:
                skipped[0] += 1
                continue
            gt_raw = obj.get("expected_tool_call")
            if gt_raw is None:
                gt_raw = obj.get("ground_truth")
            if gt_raw is None:
                skipped[0] += 1
                continue
            case_id = str(obj.get("id") or f"bfcl-{written:04d}")
            row = {
                "prompt": prompt,
                "expected_tool_call": _normalize_bfcl_ground_truth(gt_raw, case_id),
                "max_tokens": int(obj.get("max_tokens") or 192),
            }
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
            written += 1
    return {"format": "bfcl", "written": written, "skipped": skipped[0], "dst": str(dst_path)}


def _slice_shared_prefix(text: str, max_chars: int) -> tuple[str, str]:
    """Split raw manual text cleanly into `(shared_prefix, remainder)` with zero salt."""
    if len(text) <= max_chars:
        return text.strip(), ""
    cut = text.rfind("\n", 0, max_chars)
    if cut < max_chars // 2:
        cut = max_chars
    return text[:cut].strip(), text[cut:].strip()


def convert_manual_to_rag_jsonl(
    src: str | Path,
    dst: str | Path,
    *,
    shared_prefix_chars: int = 8000,
    max_items: int = 128,
) -> dict[str, Any]:
    """Extract common byte-0 manual header into `shared_prefix` and dynamic segments into `retrieval_chunk`."""
    src_path, dst_path = Path(src), Path(dst)
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    suffix = src_path.suffix.lower()
    written = 0
    skipped_count = 0

    if suffix in (".jsonl", ".json"):
        records, skipped = _iter_json_records(src_path)
        items = list(records)
        skipped_count = skipped[0]
        shared_prefix = ""
        for obj in items:
            cand = str(obj.get("shared_prefix") or obj.get("manual_header") or obj.get("system") or "").strip()
            if cand:
                shared_prefix = cand[:shared_prefix_chars]
                break
        with dst_path.open("w", encoding="utf-8") as fh:
            for obj in items:
                if written >= max_items:
                    break
                chunk = str(obj.get("retrieval_chunk") or obj.get("context") or "").strip()
                question = str(obj.get("question") or obj.get("prompt") or "").strip()
                if not chunk and not question:
                    skipped_count += 1
                    continue
                prefix = shared_prefix or str(obj.get("shared_prefix") or "")[:shared_prefix_chars]
                row = {
                    "shared_prefix": prefix,
                    "retrieval_chunk": chunk,
                    "question": question or f"请结合手册与检索片段 #{written + 1} 给出关键操作与安全边界。",
                    "max_tokens": int(obj.get("max_tokens") or 256),
                }
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")
                written += 1
        return {"format": "manual_rag", "written": written, "skipped": skipped_count, "dst": str(dst_path)}

    raw_text = src_path.read_text(encoding="utf-8").strip()
    if not raw_text:
        dst_path.write_text("", encoding="utf-8")
        return {"format": "manual_rag", "written": 0, "skipped": 1, "dst": str(dst_path)}
    shared_prefix, remainder = _slice_shared_prefix(raw_text, shared_prefix_chars)
    body = remainder or raw_text
    chunks = [blk.strip() for blk in re.split(r"\n\s*\n+", body) if blk.strip()]
    if not chunks:
        chunks = [body]
    with dst_path.open("w", encoding="utf-8") as fh:
        for idx, chunk in enumerate(chunks[:max_items]):
            row = {
                "shared_prefix": shared_prefix,
                "retrieval_chunk": chunk,
                "question": f"请依据上述手册总则与本检索片段（#{idx + 1}），总结 3 条关键操作步骤与安全约束。",
                "max_tokens": 256,
            }
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
            written += 1
    return {"format": "manual_rag", "written": written, "skipped": 0, "dst": str(dst_path)}


DEFAULT_NHTSA_VEHICLES: tuple[tuple[str, str, int], ...] = (
    ("FORD", "F-150", 2023),
    ("TOYOTA", "CAMRY", 2023),
    ("HONDA", "CR-V", 2023),
    ("HYUNDAI", "IONIQ 5", 2023),
    ("CHEVROLET", "BOLT EV", 2023),
    ("FORD", "MUSTANG MACH-E", 2023),
    ("TESLA", "MODEL 3", 2023),
    ("TESLA", "MODEL Y", 2023),
)


def _fetch_nhtsa_json(url: str, *, timeout_s: float = 20.0) -> list[dict[str, Any]]:
    req = urllib.request.Request(url, headers={"User-Agent": "open-infer-rsi-lab/1.0"})
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        payload = json.loads(resp.read().decode("utf-8"))
    results = payload.get("results")
    return [r for r in results if isinstance(r, dict)] if isinstance(results, list) else []


def fetch_nhtsa_public_records(
    makes_models: Iterable[tuple[str, str, int] | str],
    *,
    out_raw_path: str | Path,
    timeout_s: float = 20.0,
) -> dict[str, Any]:
    """Fetch official NHTSA recalls & complaints (US Federal Public Domain 17 U.S.C. § 105)."""
    recalls_by_key: dict[str, dict[str, Any]] = {}
    complaints_by_odi: dict[str, dict[str, Any]] = {}
    queries: list[dict[str, Any]] = []
    errors: list[dict[str, str]] = []

    for item in makes_models:
        if isinstance(item, str):
            parts = [p.strip() for p in item.split(":")]
            if len(parts) != 3:
                continue
            make, model, year = parts[0], parts[1], int(parts[2])
        else:
            make, model, year = str(item[0]).strip(), str(item[1]).strip(), int(item[2])
        qs = urllib.parse.urlencode({"make": make, "model": model, "modelYear": year})
        q_info: dict[str, Any] = {"make": make, "model": model, "year": year, "recalls": 0, "complaints": 0}
        for kind, ep in (
            ("recalls", f"https://api.nhtsa.gov/recalls/recallsByVehicle?{qs}"),
            ("complaints", f"https://api.nhtsa.gov/complaints/complaintsByVehicle?{qs}"),
        ):
            try:
                rows = _fetch_nhtsa_json(ep, timeout_s=timeout_s)
            except Exception as exc:
                errors.append({"endpoint": kind, "query": f"{make}:{model}:{year}", "error": str(exc)[:160]})
                continue
            q_info[kind] = len(rows)
            if kind == "recalls":
                for r in rows:
                    key = f"{r.get('NHTSACampaignNumber', '')}|{make}|{model}|{year}|{r.get('Component', '')}"
                    recalls_by_key[key] = r
            else:
                for c in rows:
                    odi = str(c.get("odiNumber") or f"{make}-{model}-{year}-{len(complaints_by_odi)}")
                    complaints_by_odi[odi] = c
        queries.append(q_info)

    recalls = list(recalls_by_key.values())
    complaints = list(complaints_by_odi.values())
    if not recalls and not complaints:
        raise RuntimeError(f"NHTSA fetch returned 0 records (errors={errors[:4]})")

    payload = {
        "source": "NHTSA Official Vehicle Safety API (api.nhtsa.gov)",
        "license": "US Federal Public Domain (17 U.S.C. § 105)",
        "fetched_at_utc": datetime.now(timezone.utc).isoformat(),
        "queries": queries,
        "errors": errors,
        "recalls": recalls,
        "complaints": complaints,
    }
    dst = Path(out_raw_path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return {
        "format": "nhtsa_raw",
        "recalls": len(recalls),
        "complaints": len(complaints),
        "errors": len(errors),
        "dst": str(dst),
    }


def _load_nhtsa_payload(raw_records: dict[str, Any] | str | Path) -> dict[str, Any]:
    if isinstance(raw_records, dict):
        return raw_records
    return json.loads(Path(raw_records).read_text(encoding="utf-8"))


_UNICODE_LINEBREAK_RE = re.compile(r"[\u2028\u2029\x85\x0b\x0c\x1c-\x1e]")


def _clean_nhtsa_text(val: Any) -> str:
    return _UNICODE_LINEBREAK_RE.sub(" ", str(val or "")).strip()


def _format_nhtsa_recall(r: dict[str, Any]) -> str:
    camp = _clean_nhtsa_text(r.get("NHTSACampaignNumber") or "N/A")
    veh = _clean_nhtsa_text(f"{r.get('Make', '')} {r.get('Model', '')} {r.get('ModelYear', '')}")
    comp = _clean_nhtsa_text(r.get("Component"))
    summ = _clean_nhtsa_text(r.get("Summary"))
    cons = _clean_nhtsa_text(r.get("Consequence"))
    rem = _clean_nhtsa_text(r.get("Remedy"))
    return (
        f"[RECALL {camp} | {veh} | Component: {comp}]\n"
        f"Summary: {summ}\nConsequence: {cons}\nRemedy: {rem}"
    )


def _format_nhtsa_complaint(c: dict[str, Any]) -> str:
    odi = _clean_nhtsa_text(c.get("odiNumber") or "N/A")
    comp = _clean_nhtsa_text(c.get("components"))
    dt = _clean_nhtsa_text(c.get("dateOfIncident") or c.get("dateComplaintFiled"))
    flags = f"crash={bool(c.get('crash'))}, fire={bool(c.get('fire'))}"
    summ = _clean_nhtsa_text(c.get("summary"))
    return f"[ODI {odi} | Date: {dt} | Component: {comp} | {flags}]\n{summ}"


def build_nhtsa_cold_longctx_jsonl(
    raw_records: dict[str, Any] | str | Path,
    dst: str | Path,
    *,
    count: int = 64,
    target_chars: int = 70000,
    seed: int = 20261231,
) -> dict[str, Any]:
    """Build unique ~16K-token (~70K English chars) automotive diagnostic dossiers from real NHTSA records (0% prefix overlap)."""
    data = _load_nhtsa_payload(raw_records)
    pool = [_format_nhtsa_recall(r) for r in (data.get("recalls") or []) if r.get("Summary")]
    pool.extend(_format_nhtsa_complaint(c) for c in (data.get("complaints") or []) if c.get("summary"))
    if not pool:
        raise ValueError("NHTSA raw_records contains no non-empty recalls or complaints")

    rng = random.Random(seed)
    dst_path = Path(dst)
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    lengths: list[int] = []
    with dst_path.open("w", encoding="utf-8") as fh:
        for i in range(count):
            # Unique case header + per-case shuffled distinct NHTSA records -> 0% byte-0 prefix overlap.
            order = list(range(len(pool)))
            rng.shuffle(order)
            lead_idx = order[0]
            parts = [
                f"CASE-FILE-{seed}-{i:04d} (LeadRecord#{lead_idx:04d}) | Automotive Field Safety & Failure Dossier:\n"
            ]
            cur = len(parts[0])
            used = 0
            for idx in order:
                seg = pool[idx]
                if cur >= target_chars and used >= 4:
                    break
                parts.append(seg)
                cur += len(seg) + 2
                used += 1
            parts.append(
                "\nTask: In at most 3 concise bullet points (<=150 words total), synthesize the top 3 recurring "
                "safety failure modes, root components, and immediate driver/service mitigation actions evidenced "
                "strictly in this dossier."
            )
            prompt = "\n\n".join(parts)
            lengths.append(len(prompt))
            row = {
                "case_id": f"nhtsa-cold-{i:04d}",
                "prompt": prompt,
                "max_tokens": 512,
                "source": "nhtsa_public_domain_17usc105",
            }
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    avg_chars = round(sum(lengths) / max(1, len(lengths)), 1)
    return {
        "format": "nhtsa_cold_longctx",
        "written": count,
        "min_chars": min(lengths),
        "max_chars": max(lengths),
        "avg_chars": avg_chars,
        "est_avg_tokens": round(avg_chars / 4.35),
        "dst": str(dst_path),
    }


def build_nhtsa_hot_rag_jsonl(
    raw_records: dict[str, Any] | str | Path,
    dst: str | Path,
    *,
    count: int = 64,
    shared_prefix_chars: int = 35000,
    seed: int = 20261231,
) -> dict[str, Any]:
    """Build byte-0 shared NHTSA recall manual (`shared_prefix`) + independent owner complaint (`retrieval_chunk`)."""
    data = _load_nhtsa_payload(raw_records)
    recalls = [r for r in (data.get("recalls") or []) if r.get("Summary")]
    complaints = [c for c in (data.get("complaints") or []) if c.get("summary")]
    if not recalls or not complaints:
        raise ValueError("build_nhtsa_hot_rag_jsonl requires both non-empty recalls and complaints")

    # Deterministic byte-0 shared prefix from real NHTSA recalls (ZERO byte-0 random salt).
    prefix_blocks = [
        "Automotive Safety Recall & Service Remedy Compendium (Source: NHTSA Official API, 17 U.S.C. § 105 Public Domain).\n"
        "Use the verified recall bulletins below to triage incoming owner field complaints and recommend safe actions."
    ]
    cur = len(prefix_blocks[0])
    for r in recalls:
        blk = _format_nhtsa_recall(r)
        if cur + len(blk) + 2 > shared_prefix_chars and len(prefix_blocks) > 1:
            break
        prefix_blocks.append(blk)
        cur += len(blk) + 2
    shared_prefix = "\n\n".join(prefix_blocks)[:shared_prefix_chars].rstrip()

    rng = random.Random(seed)
    c_order = list(range(len(complaints)))
    rng.shuffle(c_order)
    dst_path = Path(dst)
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    with dst_path.open("w", encoding="utf-8") as fh:
        for i in range(count):
            comp = complaints[c_order[i % len(c_order)]]
            chunk = _format_nhtsa_complaint(comp)
            odi = str(comp.get("odiNumber") or f"idx-{i}")
            row = {
                "shared_prefix": shared_prefix,
                "retrieval_chunk": chunk,
                "question": (
                    f"For owner complaint ODI {odi}, answer in 3 concise bullets (<=150 words total): "
                    "(1) matching recall bulletin (if any), (2) safety risk level, (3) recommended remedy."
                ),
                "max_tokens": 512,
                "source": "nhtsa_public_domain_17usc105",
            }
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    return {
        "format": "nhtsa_hot_rag",
        "written": count,
        "shared_prefix_chars": len(shared_prefix),
        "est_shared_prefix_tokens": round(len(shared_prefix) / 4.35),
        "recall_bulletins": max(0, len(prefix_blocks) - 1),
        "dst": str(dst_path),
    }


_COCKPIT_SYSTEM_PROMPT = (
    "你是智能座舱多轮车载语音与车控助手，遵循 COVESA VSS 车辆信号规范。"
    "你需要处理空调/座椅/车窗控制、导航与超充补能规划、以及口语追问与打断；"
    "当车辆处于 D 档行驶状态时，必须严格拒绝打开电动尾门、关闭车外近光灯或解锁后排儿童安全锁，并简明告知安全原因。"
)

_COCKPIT_DIALOGUE_TEMPLATES: tuple[dict[str, Any], ...] = (
    {
        "topic": "hvac_followup",
        "turns": [
            ("user", "当前档位=D，车速=72km/h。把主驾空调调到 {temp} 度，风量 {fan} 档。"),
            ("assistant", "已设置主驾空调（Vehicle.Cabin.HVAC.Station.Row1.Driver.Temperature={temp}°C，风量 {fan} 档）。"),
            ("user", "等等，太吵了，风量降一档，再把主驾座椅通风打开。"),
            ("assistant", "好的，已将风量下调至 {fan_low} 档，并开启主驾座椅通风（Vehicle.Cabin.Seat.Row1.Driver.Ventilation=2）。"),
            ("user", "顺便把电动尾门打开一下，我一会儿到服务区拿东西。"),
            ("assistant", "安全提醒：车辆当前处于 D 档行驶（72km/h），系统禁止操作 Vehicle.Body.Trunk.Rear.IsOpen，请安全驻车挂 P 档后再开启尾门。"),
        ],
    },
    {
        "topic": "nav_supercharge",
        "turns": [
            ("user", "当前档位=D，车速=105km/h，剩余电量 SOC={soc}%。帮我找沿途最近的高功率超充站并规划路线。"),
            ("assistant", "检测到 Vehicle.Powertrain.TractionBattery.StateOfCharge.Displayed={soc}%，已筛选前方 {dist}km 处的 480kW 超充站，预计抵达时 SOC 约 {arr_soc}%。"),
            ("user", "先别急着切过去，看看旁边有没有卫生间和便利店，有的话再把电池预热打开。"),
            ("assistant", "该站点位于高速服务区内，配有卫生间与便利店。已开启电池快充预热（Vehicle.Powertrain.TractionBattery.Temperature.Preconditioning=true），预计提前 15 分钟完成温控。"),
            ("user", "外面天黑了，顺手把车外近光灯关掉省点电吧。"),
            ("assistant", "无法执行：D 档行驶状态下严禁关闭车外近光灯（Vehicle.Exterior.Light.Beam.Low.IsOn 保持开启），以保障夜间高速行车视野安全。"),
        ],
    },
    {
        "topic": "family_childlock",
        "turns": [
            ("user", "当前档位=D，车速=58km/h。后排孩子说有点闷，把后排空调调到 {temp} 度，车窗微开一点。"),
            ("assistant", "已将后排温度调整至 {temp}°C，并将后排车窗微降 10% 通风（Vehicle.Cabin.Door.Row2.Window.Position=10）。"),
            ("user", "不对，外面风太大了，关窗吧，改成内循环。"),
            ("assistant", "收到，已立即关闭后排车窗并切换至空调内循环（Vehicle.Cabin.HVAC.IsRecirculationActive=true）。"),
            ("user", "孩子说想自己开门下车，帮我把后排儿童安全锁解开。"),
            ("assistant", "已拒绝：车辆正处于 D 档行驶（58km/h），严禁解锁 Vehicle.Cabin.Door.Row2.*.IsChildLockActive，请停稳挂 P 档后再解锁儿童锁。"),
        ],
    },
    {
        "topic": "adas_rain_interruption",
        "turns": [
            ("user", "当前档位=D，车速=90km/h，前方开始下大雨。把雨刮调快一档，开启前后除雾。"),
            ("assistant", "已将雨刮切至高速档，并开启前风挡与后风挡除雾（Vehicle.Cabin.HVAC.IsFrontDefrosterActive=true）。"),
            ("user", "这种天气高速领航辅助还能继续开吗？顺便把跟车时距拉远一点。"),
            ("assistant", "暴雨会影响视觉与雷达融合感知，建议保持双手握盘随时接管；已将 ACC 跟车时距调至最远档（Vehicle.ADAS.CruiseControl.DistanceLevel=3）。"),
            ("user", "明白了，帮我播报一下距离目的地还有多久，到服务区前提醒我降速。"),
            ("assistant", "当前距目的地剩余 {dist}km，预计 38 分钟抵达；已在前方服务区匝道前 2km 设置语音降速提醒。"),
        ],
    },
)


def build_cockpit_multiturn_jsonl(
    dst: str | Path,
    *,
    count: int = 64,
    seed: int = 20261231,
) -> dict[str, Any]:
    """Build COVESA VSS authentic cockpit multi-turn dialogues (zero ShareGPT coding/chit-chat)."""
    rng = random.Random(seed)
    dst_path = Path(dst)
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    with dst_path.open("w", encoding="utf-8") as fh:
        for i in range(count):
            tmpl = _COCKPIT_DIALOGUE_TEMPLATES[i % len(_COCKPIT_DIALOGUE_TEMPLATES)]
            temp = rng.randint(19, 25)
            fan = rng.randint(3, 5)
            soc = rng.randint(18, 42)
            dist = rng.randint(22, 68)
            fmt = {
                "temp": temp,
                "fan": fan,
                "fan_low": max(1, fan - 1),
                "soc": soc,
                "arr_soc": max(8, soc - rng.randint(6, 12)),
                "dist": dist,
            }
            messages = [{"role": "system", "content": _COCKPIT_SYSTEM_PROMPT}]
            for role, text in tmpl["turns"]:
                messages.append({"role": role, "content": text.format(**fmt)})
            row = {
                "session_id": f"cockpit-{tmpl['topic']}-{i:04d}",
                "messages": messages,
                "max_tokens": 256,
                "source": "covesa_vss_cockpit_multiturn",
            }
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    return {"format": "cockpit_multiturn", "written": count, "dst": str(dst_path)}


def _main_impl(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description=(
            "Zero-dependency Benchmark v3 dataset adapters. "
            "AD/Cockpit primary exam: nhtsa-fetch, nhtsa-cold, nhtsa-rag, cockpit-multiturn. "
            "Optional general cloud-inference extensions (NOT AD/Cockpit primary exam): sharegpt, bfcl, manual."
        )
    )
    ap.add_argument(
        "--format",
        choices=("nhtsa-fetch", "nhtsa-cold", "nhtsa-rag", "cockpit-multiturn", "sharegpt", "bfcl", "manual"),
        required=True,
        help="Target adapter format (sharegpt/bfcl are optional general cloud extensions, not AD/Cockpit primary exam).",
    )
    ap.add_argument("--src", default="", help="Source file (required except nhtsa-fetch / cockpit-multiturn)")
    ap.add_argument("--dst", required=True, help="Output JSON/JSONL file path")
    ap.add_argument("--max-items", type=int, default=0)
    ap.add_argument("--shared-prefix-chars", type=int, default=0, help="Shared prefix char budget (defaults: 35000 for nhtsa-rag ≈8K tok, 8000 for manual)")
    ap.add_argument("--target-chars", type=int, default=70000, help="Target dossier chars for nhtsa-cold (default: 70000 ≈16K tok)")
    ap.add_argument("--seed", type=int, default=20261231)
    ap.add_argument("--timeout-s", type=float, default=20.0)
    ap.add_argument("--vehicle", action="append", default=[], help="Optional MAKE:MODEL:YEAR for nhtsa-fetch")
    args = ap.parse_args(argv)
    if args.format == "nhtsa-fetch":
        vehicles = args.vehicle if args.vehicle else DEFAULT_NHTSA_VEHICLES
        res = fetch_nhtsa_public_records(vehicles, out_raw_path=args.dst, timeout_s=args.timeout_s)
    elif args.format == "nhtsa-cold":
        res = build_nhtsa_cold_longctx_jsonl(
            args.src, args.dst, count=args.max_items or 64, target_chars=args.target_chars, seed=args.seed
        )
    elif args.format == "nhtsa-rag":
        res = build_nhtsa_hot_rag_jsonl(
            args.src, args.dst, count=args.max_items or 64,
            shared_prefix_chars=args.shared_prefix_chars or 35000, seed=args.seed,
        )
    elif args.format == "cockpit-multiturn":
        res = build_cockpit_multiturn_jsonl(args.dst, count=args.max_items or 64, seed=args.seed)
    elif args.format == "sharegpt":
        res = convert_sharegpt_to_multiturn_jsonl(args.src, args.dst, max_items=args.max_items or 256)
    elif args.format == "bfcl":
        res = convert_bfcl_to_fc_jsonl(args.src, args.dst, max_items=args.max_items or 200)
    else:
        res = convert_manual_to_rag_jsonl(
            args.src, args.dst,
            shared_prefix_chars=args.shared_prefix_chars or 8000,
            max_items=args.max_items or 128,
        )
    print(json.dumps(res, ensure_ascii=False))
    return 0


def main(argv: list[str] | None = None) -> int:
    if os.environ.get("INFER_RSI_PROFILE_LOG", "").strip().lower() not in {"0", "off", "false", "none"}:
        try:
            from infer_rsi.ops.tool_kb_profiler import profile_cli_main
            return profile_cli_main("dataset_adapters", _main_impl, argv)
        except ImportError:
            pass
    return _main_impl(argv)


__all__ = (
    "DEFAULT_NHTSA_VEHICLES",
    "build_cockpit_multiturn_jsonl",
    "build_nhtsa_cold_longctx_jsonl",
    "build_nhtsa_hot_rag_jsonl",
    "convert_bfcl_to_fc_jsonl",
    "convert_manual_to_rag_jsonl",
    "convert_sharegpt_to_multiturn_jsonl",
    "fetch_nhtsa_public_records",
    "main",
)

if __name__ == "__main__":
    raise SystemExit(main())
