#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Official Registered Ops Tool (`online_npu_profile_diagnose`): zero-restart NPU profiler & hotspot diagnoser.

Capabilities:
  1. Zero-restart online trigger: `POST /start_profile` -> 1 prefill + 3 decode probes -> `POST /stop_profile`.
  2. Offline/online trace analyzer supporting both `kernel_details.csv` and `ascend_pytorch_profiler_*.db`.
  3. Directly reports:
       - Top-5 `AiCPU` fallback operators (excluding benign hardware metadata),
       - Host D2H / synchronization wall breakdown,
       - Top-5 overall compute hotspots,
       - Actionable optimization recommendations mapped to source-code file/symbol keywords.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import csv
import json
import os
from pathlib import Path
import sqlite3
import time
from typing import Any, Callable
import urllib.error
import urllib.request

try:
    from infer_rsi.trace._npu_audit_rules import _is_benign_metadata_aicpu
except ImportError:  # standalone single-file execution without PYTHONPATH
    _BENIGN_META_AICPU = (
        "genericblocksparseattentionmetadata",
        "lightningindexerv2metadata",
        "computefametadata",
    )

    def _is_benign_metadata_aicpu(name: str, ktype: str) -> bool:
        hay = f"{name} {ktype}".lower()
        return any(tok in hay for tok in _BENIGN_META_AICPU)

SOURCE_KEYWORD_MAP: tuple[tuple[tuple[str, ...], str, str], ...] = (
    (
        ("moe", "gating", "topk", "routing", "groupedmatmul", "permute", "unpermute"),
        "Replace AiCPU/unfused MoE routing or small-batch scatter with fused vector/AscendC MoE kernel.",
        "vllm_ascend/ops/fused_moe/ (select_experts, moe_gate_add, fused_experts)",
    ),
    (
        ("gdn", "deltanet", "linear_attn", "causal_conv", "recurrent", "chunk_gated"),
        "Eliminate AiCPU fallback or host sync in linear-attention/GDN decode path; verify Triton/AscendC dispatch.",
        "vllm_ascend/ops/linear_attn/ (fused_recurrent_gated_delta_rule, causal_conv1d)",
    ),
    (
        ("rotary", "rope", "mrope", "pos_emb"),
        "Fuse M-RoPE / NeoX RoPE into single vector kernel to avoid scalar index casts.",
        "vllm_ascend/ops/rotary_embedding.py (forward_oot, mrope)",
    ),
    (
        ("argmax", "sample", "multinomial", "topp", "rejection", "penalt"),
        "Keep greedy/top-p sampling and rejection sampler on NPU; avoid D2H token sync per step.",
        "vllm_ascend/worker/v2/sample/ (sampler.py, rejection_sampler.py)",
    ),
    (
        ("maskedfill", "searchsorted"),
        "Replace per-step MaskedFill/SearchSorted AiCPU fallbacks with fused AiCore/Triton metadata kernels.",
        "vllm_ascend/attention/ or vllm_ascend/ops/triton/ (locate exact call site via source_hotspot_locator.py)",
    ),
    (
        ("cast", "transdata", "nonzero", "where", "masked_select", "index", "gather", "scatter"),
        "Eliminate dynamic-shape AiCPU indexing/nonzero/cast ops by pre-allocating static index buffers.",
        "vllm_ascend/worker/v2/ (model_runner.py, input_batch.py, attn_metadata)",
    ),
    (
        ("memcpy", "d2h", "dtoh", "sync", "event_wait", "notify_wait", "streamsync"),
        "Remove per-step `.item()` / `.cpu()` / `torch.npu.synchronize()` barriers on decode hot path.",
        "vllm_ascend/worker/v2/model_runner.py (execute_model, sample_tokens, async_scheduling)",
    ),
)


def _match_source_pointer(op_name: str, op_type: str = "") -> tuple[str, str]:
    blob = f"{op_name} {op_type}".lower()
    for keywords, action, pointer in SOURCE_KEYWORD_MAP:
        if any(k in blob for k in keywords):
            return action, pointer
    return (
        "Profile op input shapes/dtypes and replace with fused AiCore/Triton or static ACLGraph path.",
        "vllm_ascend/ops/ (check custom_ops registration & compilation_config)",
    )


def _http_post_json(url: str, payload: dict[str, Any], timeout_s: float = 30.0) -> dict[str, Any]:
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            body = resp.read(2048).decode("utf-8", errors="replace")
            status = int(getattr(resp, "status", 200))
        return {"ok": 200 <= status < 300, "status": status, "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2), "body": body}
    except urllib.error.HTTPError as exc:
        err_body = ""
        try:
            err_body = exc.read(512).decode("utf-8", errors="replace")
        except Exception:
            pass
        return {
            "ok": False,
            "status": int(exc.code),
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            "error": f"HTTP {exc.code}: {exc.reason}"[:180],
            "body": err_body,
        }
    except Exception as exc:
        return {"ok": False, "status": 0, "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2), "error": str(exc)[:180]}


def trigger_online_profile(
    base_url: str,
    model: str,
    *,
    prefill_steps: int = 1,
    decode_steps: int = 3,
    prefill_chars: int = 4096,
    decode_max_tokens: int = 32,
    timeout_s: float = 60.0,
    poster: Callable[[str, dict[str, Any], float], dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Zero-restart online profile trigger: /start_profile -> prefill+decode steps -> /stop_profile."""
    post_fn = poster or _http_post_json
    base = base_url.rstrip("/")
    start_res = post_fn(f"{base}/start_profile", {}, timeout_s)
    if not start_res.get("ok"):
        status = start_res.get("status", 0)
        return {
            "ok": False,
            "aborted": True,
            "error": (
                f"POST /start_profile returned status={status}; server was likely not launched with "
                "VLLM_SERVER_DEV_MODE=1 and --profiler-config '{\"profiler\":\"torch\",\"torch_profiler_dir\":\"<dir>\"}'. "
                "Aborting immediately without sending probes."
            ),
            "start_profile": start_res,
            "stop_profile": None,
            "prefill_steps": int(prefill_steps),
            "decode_steps": int(decode_steps),
            "probes_ok": 0,
            "probes_total": 0,
            "probes": [],
        }
    probe_results: list[dict[str, Any]] = []
    try:
        for i in range(max(0, int(prefill_steps))):
            prompt = ("Distributed serving prefill profiler probe. " * max(1, prefill_chars // 42))[:prefill_chars]
            payload = {
                "model": model,
                "messages": [{"role": "user", "content": f"[PROF-PREFILL-{i}] {prompt}\nSummarize in 1 sentence."}],
                "max_tokens": 4,
                "temperature": 0.0,
                "chat_template_kwargs": {"enable_thinking": False},
            }
            r = post_fn(f"{base}/v1/chat/completions", payload, timeout_s)
            probe_results.append({"kind": "prefill", "step": i + 1, **r})
        for i in range(max(0, int(decode_steps))):
            payload = {
                "model": model,
                "messages": [{"role": "user", "content": f"[PROF-DECODE-{i}] List 5 key NPU kernel optimization rules."}],
                "max_tokens": max(1, int(decode_max_tokens)),
                "temperature": 0.0,
                "chat_template_kwargs": {"enable_thinking": False},
            }
            r = post_fn(f"{base}/v1/chat/completions", payload, timeout_s)
            probe_results.append({"kind": "decode", "step": i + 1, **r})
    finally:
        stop_res = post_fn(f"{base}/stop_profile", {}, timeout_s)

    return {
        "ok": bool(start_res.get("ok")) and bool(stop_res.get("ok")),
        "start_profile": start_res,
        "stop_profile": stop_res,
        "prefill_steps": int(prefill_steps),
        "decode_steps": int(decode_steps),
        "probes_ok": sum(1 for r in probe_results if r.get("ok")),
        "probes_total": len(probe_results),
        "probes": probe_results,
    }


_SYNC_KEYWORDS = ("event_wait", "model_wait", "notify_wait", "streamsync", "synchronize", "dtoh", "d2h", "memcpydtoh", "memcpy_d2h")


def _find_sibling_artifact(target: Path, search_root: Path, filename: str) -> Path | None:
    direct = target.parent / filename
    if direct.is_file():
        return direct
    if search_root.is_dir():
        found = sorted(search_root.rglob(filename), key=lambda x: x.stat().st_mtime)
        if found:
            return found[-1]
    return None


def _detect_with_stack_flag(target: Path, search_root: Path) -> bool | None:
    candidates: list[Path] = []
    for base in (target.parent, target.parent.parent, search_root if search_root.is_dir() else target.parent):
        if base.is_dir():
            candidates.extend(sorted(base.glob("profiler_info_*.json")))
    for info_p in candidates:
        try:
            payload = json.loads(info_p.read_text(encoding="utf-8", errors="ignore"))
            val = payload.get("config", {}).get("common_config", {}).get("with_stack")
            if isinstance(val, bool):
                return val
        except Exception:
            continue
    return None


def _load_step_trace_time_csv(csv_path: Path) -> dict[str, float] | None:
    comp_us = 0.0
    free_us = 0.0
    comm_us = 0.0
    stage_us = 0.0
    seen = False
    with csv_path.open("r", encoding="utf-8", errors="ignore") as f:
        for r in csv.DictReader(f):
            def _f(k: str) -> float:
                try:
                    return float((r.get(k) or "0").strip())
                except Exception:
                    return 0.0
            c = _f("Computing")
            fr = _f("Free")
            cm = _f("Communication(Not Overlapped)")
            st = _f("Stage")
            if c > 0.0 or fr > 0.0 or st > 0.0:
                seen = True
                comp_us += c
                free_us += fr
                comm_us += cm
                stage_us += st
    if not seen:
        return None
    denom = max(1e-6, comp_us + free_us + comm_us)
    return {
        "computing_ms": round(comp_us / 1000.0, 3),
        "free_ms": round(free_us / 1000.0, 3),
        "comm_not_overlapped_ms": round(comm_us / 1000.0, 3),
        "stage_ms": round(stage_us / 1000.0, 3),
        "free_share_pct": round(100.0 * free_us / denom, 2),
    }


def _load_api_statistic_csv(csv_path: Path, *, top_k: int = 5) -> dict[str, Any]:
    true_sync_rows: list[dict[str, Any]] = []
    async_memcpy_rows: list[dict[str, Any]] = []
    dispatch_rows: list[dict[str, Any]] = []
    acl_launch_us = 0.0
    node_launch_us = 0.0
    tiling_ws_us = 0.0
    other_acl_us = 0.0
    total_acl_us = 0.0

    with csv_path.open("r", encoding="utf-8", errors="ignore") as f:
        for r in csv.DictReader(f):
            level = (r.get("Level") or "").strip().lower()
            api_name = (r.get("API Name") or r.get("Name") or "").strip()
            if not api_name:
                continue

            def _f(k: str) -> float:
                try:
                    return float((r.get(k) or "0").strip())
                except Exception:
                    return 0.0

            dur_us = _f("Time(us)")
            count = int(round(_f("Count")))
            avg_us = _f("Avg(us)")
            max_us = _f("Max(us)")
            if dur_us <= 0.0 and count <= 0:
                continue

            rec = {
                "api_name": api_name,
                "level": level or "acl",
                "count": count,
                "total_ms": round(dur_us / 1000.0, 3),
                "avg_us": round(avg_us, 2),
                "max_us": round(max_us, 2),
                "_dur_us": dur_us,
            }
            low = api_name.lower()

            if level == "node":
                if "launch" in low:
                    node_launch_us += dur_us
                continue

            total_acl_us += dur_us
            is_true_sync = (
                "aclrtSynchronize".lower() in low
                or "streamsync" in low
                or ("memcpy" in low and "async" not in low)
                or "memcpydtoh" in low
            )
            is_async_memcpy = "memcpyasync" in low
            if is_true_sync:
                true_sync_rows.append(rec)
            elif is_async_memcpy:
                async_memcpy_rows.append(rec)
            else:
                dispatch_rows.append(rec)
                if "launchkernel" in low or low == "launch":
                    acl_launch_us += dur_us
                elif "getworkspacesize" in low or low.endswith("_tiling"):
                    tiling_ws_us += dur_us
                else:
                    other_acl_us += dur_us

    def _top(items: list[dict[str, Any]]) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for it in sorted(items, key=lambda x: x["_dur_us"], reverse=True)[:top_k]:
            out.append({k: v for k, v in it.items() if k != "_dur_us"})
        return out

    true_sync_us = sum(x["_dur_us"] for x in true_sync_rows)
    async_memcpy_us = sum(x["_dur_us"] for x in async_memcpy_rows)
    return {
        "true_sync_barrier_ms": round(true_sync_us / 1000.0, 3),
        "true_sync_apis": _top(true_sync_rows),
        "async_memcpy_ms": round(async_memcpy_us / 1000.0, 3),
        "async_memcpy_apis": _top(async_memcpy_rows),
        "cann_host_dispatch": {
            "total_acl_host_ms": round(total_acl_us / 1000.0, 3),
            "acl_kernel_launch_ms": round(acl_launch_us / 1000.0, 3),
            "node_launch_ms": round(node_launch_us / 1000.0, 3),
            "tiling_and_workspace_ms": round(tiling_ws_us / 1000.0, 3),
            "other_acl_host_ms": round(other_acl_us / 1000.0, 3),
            "top_host_dispatch_apis": _top(dispatch_rows),
        },
    }


def _load_rows_from_kernel_csv(csv_path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with csv_path.open("r", encoding="utf-8", errors="ignore") as f:
        for r in csv.DictReader(f):
            name = (r.get("Name") or r.get("OP Name") or "").strip()
            op_type = (r.get("Type") or r.get("OP Type") or "Unknown").strip()
            core = (r.get("Accelerator Core") or r.get("Task Type") or "").strip()

            def _f(key: str) -> float:
                try:
                    return float((r.get(key) or "0").strip())
                except Exception:
                    return 0.0

            dur_us = _f("Duration(us)")
            wait_us = _f("Wait Time(us)")
            if dur_us <= 0.0 and wait_us <= 0.0:
                continue
            rows.append({
                "name": name or op_type,
                "op_type": op_type,
                "core": core,
                "dur_us": dur_us,
                "wait_us": wait_us,
            })
    return rows


def _load_rows_from_profiler_db(db_path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    con = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    try:
        tables = {r[0] for r in con.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        if not {"TASK", "COMPUTE_TASK_INFO", "STRING_IDS"}.issubset(tables):
            return rows
        q = (
            "SELECT s_name.value, s_type.value, s_tt.value, (t.endNs - t.startNs) / 1000.0 AS dur_us "
            "FROM TASK t JOIN COMPUTE_TASK_INFO c ON t.globalTaskId = c.globalTaskId "
            "LEFT JOIN STRING_IDS s_name ON c.name = s_name.id "
            "LEFT JOIN STRING_IDS s_type ON c.opType = s_type.id "
            "LEFT JOIN STRING_IDS s_tt ON c.taskType = s_tt.id"
        )
        for name, op_type, task_type, dur_us in con.execute(q):
            d = float(dur_us or 0.0)
            if d <= 0.0:
                continue
            rows.append({
                "name": str(name or op_type or "Unknown"),
                "op_type": str(op_type or "Unknown"),
                "core": str(task_type or ""),
                "dur_us": d,
                "wait_us": 0.0,
            })
    finally:
        con.close()
    return rows


def diagnose_profile_artifact(path: str | Path, *, top_k: int = 5) -> dict[str, Any]:
    """Parse `kernel_details.csv` or `ascend_pytorch_profiler_*.db` into Top-5 AiCPU + D2H sync diagnosis."""
    p = Path(path)
    target: Path | None = None
    backend = ""
    if p.is_file():
        target = p
        backend = "profiler_db" if p.suffix == ".db" else "kernel_details_csv"
    elif p.is_dir():
        dbs = sorted(p.rglob("ascend_pytorch_profiler_*.db"), key=lambda x: x.stat().st_mtime)
        csvs = sorted(p.rglob("kernel_details.csv"), key=lambda x: x.stat().st_mtime)
        if csvs:
            target = csvs[-1]
            backend = "kernel_details_csv"
        elif dbs:
            target = dbs[-1]
            backend = "profiler_db"
    if target is None or not target.is_file():
        return {"ok": False, "error": f"No kernel_details.csv or ascend_pytorch_profiler_*.db found under {p}"}

    rows = _load_rows_from_profiler_db(target) if backend == "profiler_db" else _load_rows_from_kernel_csv(target)
    total_dur_us = sum(r["dur_us"] for r in rows)
    total_wait_us = sum(r["wait_us"] for r in rows)

    aicpu_agg: dict[tuple[str, str], dict[str, Any]] = defaultdict(lambda: {"count": 0, "dur_us": 0.0})
    sync_agg: dict[str, dict[str, Any]] = defaultdict(lambda: {"count": 0, "dur_us": 0.0})
    overall_agg: dict[tuple[str, str], dict[str, Any]] = defaultdict(lambda: {"count": 0, "dur_us": 0.0, "core": ""})

    for r in rows:
        name, op_type, core, dur_us = r["name"], r["op_type"], r["core"], r["dur_us"]
        core_u = core.upper()
        blob = f"{name} {op_type}".lower()

        is_sync = any(k in blob for k in _SYNC_KEYWORDS)
        if is_sync:
            sync_agg[op_type]["count"] += 1
            sync_agg[op_type]["dur_us"] += dur_us
        else:
            o = overall_agg[(op_type, name)]
            o["count"] += 1
            o["dur_us"] += dur_us
            o["core"] = core

        is_aicpu = ("AI_CPU" in core_u or "AICPU" in core_u or "aicpu" in blob) and not _is_benign_metadata_aicpu(name, op_type)
        if is_aicpu:
            a = aicpu_agg[(op_type, name)]
            a["count"] += 1
            a["dur_us"] += dur_us

    def _fmt_entry(op_type: str, name: str, count: int, dur_us: float, core: str = "") -> dict[str, Any]:
        action, pointer = _match_source_pointer(name, op_type)
        return {
            "op_type": op_type,
            "name": name[:80],
            "core": core,
            "count": count,
            "total_ms": round(dur_us / 1000.0, 3),
            "pct_total": round(100.0 * dur_us / max(1e-6, total_dur_us), 2),
            "recommended_action": action,
            "source_pointer": pointer,
        }

    top_aicpu = [
        _fmt_entry(ot, nm, d["count"], d["dur_us"], "AI_CPU")
        for (ot, nm), d in sorted(aicpu_agg.items(), key=lambda kv: kv[1]["dur_us"], reverse=True)[:top_k]
    ]
    top_overall = [
        _fmt_entry(ot, nm, d["count"], d["dur_us"], d["core"])
        for (ot, nm), d in sorted(overall_agg.items(), key=lambda kv: kv[1]["dur_us"], reverse=True)[:top_k]
    ]
    sync_dur_us = sum(d["dur_us"] for d in sync_agg.values())
    d2h_wall_ms = round((sync_dur_us + total_wait_us) / 1000.0, 3)
    d2h_wall_pct = round(100.0 * (sync_dur_us + total_wait_us) / max(1e-6, total_dur_us + total_wait_us), 2)
    sync_ops = [
        {"op_type": ot, "count": d["count"], "total_ms": round(d["dur_us"] / 1000.0, 3)}
        for ot, d in sorted(sync_agg.items(), key=lambda kv: kv[1]["dur_us"], reverse=True)[:top_k]
    ]

    api_stat_path = _find_sibling_artifact(target, p, "api_statistic.csv")
    step_trace_path = _find_sibling_artifact(target, p, "step_trace_time.csv")
    with_stack_flag = _detect_with_stack_flag(target, p)

    step_trace_info = _load_step_trace_time_csv(step_trace_path) if step_trace_path is not None else None
    if step_trace_info is not None:
        npu_free_bubble_ms = step_trace_info["free_ms"]
        npu_free_bubble_pct = step_trace_info["free_share_pct"]
    else:
        npu_free_bubble_ms = round(total_wait_us / 1000.0, 3)
        npu_free_bubble_pct = round(100.0 * total_wait_us / max(1e-6, total_dur_us + total_wait_us), 2)

    api_stat_info = _load_api_statistic_csv(api_stat_path, top_k=top_k) if api_stat_path is not None else None
    kernel_sync_ms = round(sync_dur_us / 1000.0, 3)
    if api_stat_info is not None:
        true_sync_barrier_ms = round(api_stat_info["true_sync_barrier_ms"] + kernel_sync_ms, 3)
        true_sync_apis = api_stat_info["true_sync_apis"]
        async_memcpy_ms = api_stat_info["async_memcpy_ms"]
        async_memcpy_apis = api_stat_info["async_memcpy_apis"]
        cann_host_dispatch = api_stat_info["cann_host_dispatch"]
        if npu_free_bubble_pct < 25.0 and true_sync_barrier_ms < max(50.0, 0.2 * (total_dur_us / 1000.0)):
            attribution_verdict = "COMPUTE_BOUND_LOW_IDLE"
            attribution_note = (
                f"Low NPU Free bubble ({npu_free_bubble_pct:.2f}%, {npu_free_bubble_ms:.2f}ms) and low true sync "
                f"({true_sync_barrier_ms:.2f}ms); bottleneck is device compute."
            )
        elif true_sync_barrier_ms >= max(50.0, 0.2 * max(1e-6, npu_free_bubble_ms)):
            attribution_verdict = "TRUE_SYNC_OR_D2H_BARRIER"
            attribution_note = (
                f"Blocking host-NPU sync/D2H barriers ({true_sync_barrier_ms:.2f}ms) account for a significant share "
                f"of NPU Free bubble ({npu_free_bubble_ms:.2f}ms)."
            )
        else:
            attribution_verdict = "HOST_DISPATCH_AND_METADATA_IDLE_BUBBLE"
            attribution_note = (
                f"Wait Time / NPU Free ({npu_free_bubble_ms:.2f}ms, {npu_free_bubble_pct:.2f}%) is dominated by host "
                f"eager dispatch/tiling/metadata overhead (CANN ACL host={cann_host_dispatch['total_acl_host_ms']:.2f}ms) "
                f"rather than blocking aclrtSynchronize/MemcpyDtoH ({true_sync_barrier_ms:.2f}ms)."
            )
    else:
        true_sync_barrier_ms = kernel_sync_ms
        true_sync_apis = []
        async_memcpy_ms = 0.0
        async_memcpy_apis = []
        cann_host_dispatch = None
        attribution_verdict = "WAIT_TIME_ONLY_NO_API_STAT"
        attribution_note = (
            "api_statistic.csv not found; sync_and_wait_ms mixes kernel sync ops with NPU Wait Time (Free idle bubble)."
        )

    with_stack_inflation_warning = bool(
        with_stack_flag is True
        or (
            api_stat_info is not None
            and npu_free_bubble_pct >= 80.0
            and true_sync_barrier_ms < 0.1 * max(1e-6, npu_free_bubble_ms)
        )
    )

    return {
        "ok": True,
        "artifact": str(target),
        "backend": backend,
        "total_kernels": len(rows),
        "total_compute_ms": round(total_dur_us / 1000.0, 3),
        "top_aicpu_fallbacks": top_aicpu,
        "aicpu_total_ms": round(sum(d["dur_us"] for d in aicpu_agg.values()) / 1000.0, 3),
        "host_d2h_sync_wall": {
            "sync_and_wait_ms": d2h_wall_ms,
            "wall_share_pct": d2h_wall_pct,
            "sync_ops": sync_ops,
            "npu_free_bubble_ms": npu_free_bubble_ms,
            "npu_free_bubble_pct": npu_free_bubble_pct,
            "true_sync_barrier_ms": true_sync_barrier_ms,
            "true_sync_apis": true_sync_apis,
            "async_memcpy_ms": async_memcpy_ms,
            "async_memcpy_apis": async_memcpy_apis,
            "cann_host_dispatch": cann_host_dispatch,
            "api_statistic_found": api_stat_info is not None,
            "api_statistic_artifact": str(api_stat_path) if api_stat_path is not None else None,
            "step_trace_time_found": step_trace_info is not None,
            "step_trace_time": step_trace_info,
            "attribution_verdict": attribution_verdict,
            "attribution_note": attribution_note,
            "with_stack_enabled": with_stack_flag,
            "with_stack_inflation_warning": with_stack_inflation_warning,
            "source_pointer": "vllm_ascend/worker/v2/model_runner.py (execute_model, sample_tokens, async_scheduling)",
        },
        "top_compute_hotspots": top_overall,
    }


def _main_impl(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Zero-restart online NPU profiler trigger + Top-5 hotspot diagnoser.")
    ap.add_argument("--url", default="", help="Optional running vLLM server URL to trigger /start_profile -> /stop_profile")
    ap.add_argument("--model", default="qwen4-35b-a3b")
    ap.add_argument("--prefill-steps", type=int, default=1)
    ap.add_argument("--decode-steps", type=int, default=3)
    ap.add_argument("--profile-dir", "--dir", dest="profile_dir", required=True, help="Profiler output dir or direct kernel_details.csv/.db path")
    ap.add_argument("--wait-artifact-s", type=float, default=None, help="Seconds to wait for async profiler flush after --url /stop_profile (default: 5.0 with --url else 0.0)")
    ap.add_argument("--top-k", type=int, default=5)
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args(argv)

    out: dict[str, Any] = {}
    if args.url:
        trig = trigger_online_profile(
            args.url, args.model, prefill_steps=args.prefill_steps, decode_steps=args.decode_steps
        )
        out["online_trigger"] = trig
        if not trig.get("ok"):
            print(json.dumps(out, ensure_ascii=False, indent=2))
            return 2
    wait_s = args.wait_artifact_s if args.wait_artifact_s is not None else (5.0 if args.url else 0.0)
    diag = diagnose_profile_artifact(args.profile_dir, top_k=args.top_k)
    if not diag.get("ok") and wait_s > 0.0:
        deadline = time.monotonic() + wait_s
        while not diag.get("ok") and time.monotonic() < deadline:
            time.sleep(min(0.5, max(0.05, deadline - time.monotonic())))
            diag = diagnose_profile_artifact(args.profile_dir, top_k=args.top_k)
    out["diagnosis"] = diag
    print(json.dumps(out, ensure_ascii=False, indent=2))
    return 0 if out["diagnosis"].get("ok") else 2


def main(argv: list[str] | None = None) -> int:
    if os.environ.get("INFER_RSI_PROFILE_LOG", "").strip().lower() not in {"0", "off", "false", "none"}:
        try:
            from infer_rsi.ops.tool_kb_profiler import profile_cli_main
            return profile_cli_main("online_npu_profile_diagnose", _main_impl, argv)
        except ImportError:
            pass
    return _main_impl(argv)


if __name__ == "__main__":
    raise SystemExit(main())
