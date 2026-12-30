# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""InferSoak-Guard online chaos soak driver, telemetry samplers, and preflight checks."""

from __future__ import annotations

import argparse
import concurrent.futures
import http.client
import importlib.util
import json
import os
import re
import shutil
import subprocess
import sys
import time
import urllib.parse
import urllib.request
from dataclasses import asdict
from typing import Any

from infer_rsi.verify._soak_stats import (
    DEFAULT_LIMITS,
    IdleSnapshot,
    MetricLimit,
    SlopeForecast,
    SoakVerdict,
    build_scaled_limits,
    check_plateau,
    check_zero_return,
    evaluate_stopping_rule,
    forecast_metric_tte,
    min_requests_poisson,
    theil_sen_slope_ci95,
)


def parse_prometheus_metrics(text: str) -> dict[str, float]:
    out: dict[str, float] = {}
    for line in text.splitlines():
        if not line or line.startswith("#"):
            continue
        parts = line.rsplit(" ", 1)
        if len(parts) != 2:
            continue
        key = parts[0].split("{", 1)[0].strip()
        try:
            val = float(parts[1])
        except ValueError:
            continue
        out[key] = out.get(key, 0.0) + val
    return out


def parse_npu_smi_output(raw: str, npu_ids: list[int] | None = None) -> tuple[float, float]:
    max_hbm, max_temp, cur_idx, cur_card_temp = 0.0, 0.0, -1, 0.0
    for line in raw.splitlines():
        m_temp = re.search(r"\|\s*(\d+)\s+Ascend\w*\s*\|\s*\w+\s*\|\s*[\d.\-]+\s+(\d+)", line)
        if m_temp:
            cur_card_temp = float(m_temp.group(2))
            continue
        if re.search(r"[0-9A-Fa-f]{4}:[0-9A-Fa-f]{2}:[0-9A-Fa-f]{2}\.[0-9]", line):
            cur_idx += 1
            m_hbm = re.search(r"(\d+)\s*/\s*(\d+)\s*\|$", line)
            if npu_ids is None or cur_idx in npu_ids:
                max_temp = max(max_temp, cur_card_temp)
                if m_hbm:
                    max_hbm = max(max_hbm, float(m_hbm.group(1)))
    return max_hbm, max_temp


def sample_npu_smi(npu_ids: list[int] | None = None) -> tuple[float, float]:
    try:
        raw = subprocess.check_output(["npu-smi", "info"], text=True, timeout=10)
    except Exception:
        return 0.0, 0.0
    return parse_npu_smi_output(raw, npu_ids=npu_ids)


def sample_proc_resources_detail(
    pids: list[int], watch_dirs: list[str],
) -> tuple[float, int, int, dict[str, float]]:
    rss_kb, fds, files = 0.0, 0, 0
    per_pid_mb: dict[str, float] = {}
    for pid in pids:
        try:
            with open(f"/proc/{pid}/status", encoding="utf-8") as fh:
                for ln in fh:
                    if ln.startswith("VmRSS:"):
                        val_kb = float(ln.split()[1])
                        rss_kb += val_kb
                        per_pid_mb[str(pid)] = round(val_kb / 1024.0, 2)
                        break
            fds += len(os.listdir(f"/proc/{pid}/fd"))
        except OSError:
            pass
    for d in watch_dirs:
        try:
            files += len(os.listdir(d))
        except OSError:
            pass
    return rss_kb / 1024.0, fds, files, per_pid_mb


def sample_proc_resources(pids: list[int], watch_dirs: list[str]) -> tuple[float, int, int]:
    rss_mb, fds, files, _ = sample_proc_resources_detail(pids, watch_dirs)
    return rss_mb, fds, files


def run_golden_probe(base_url: str, model: str, prompt: str) -> tuple[bool, str]:
    body = json.dumps({"model": model, "prompt": prompt, "max_tokens": 16, "temperature": 0.0}).encode()
    req = urllib.request.Request(
        f"{base_url.rstrip('/')}/v1/completions", data=body, headers={"Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(req, timeout=60) as resp:
            data = json.loads(resp.read().decode())
        return True, str(data["choices"][0]["text"])
    except Exception as exc:
        return False, f"ERR:{exc}"


def send_aborted_request(base_url: str, model: str, prompt: str) -> None:
    parsed = urllib.parse.urlparse(base_url)
    host = parsed.hostname or "127.0.0.1"
    port = parsed.port or (443 if parsed.scheme == "https" else 80)
    conn = http.client.HTTPConnection(host, port, timeout=10)
    try:
        body = json.dumps({"model": model, "prompt": prompt, "max_tokens": 256, "temperature": 0.0, "stream": True})
        conn.request("POST", "/v1/completions", body=body, headers={"Content-Type": "application/json"})
        conn.getresponse().read(64)
    except Exception:
        pass
    finally:
        conn.close()


def collect_idle_snapshot(
    base_url: str, model: str, pulse_idx: int, t0: float, *,
    pids: list[int], npu_ids: list[int] | None, watch_dirs: list[str],
    golden_prompt: str, metrics_url: str = "",
) -> IdleSnapshot:
    metrics_txt = ""
    target_metrics = metrics_url.strip() or f"{base_url.rstrip('/')}/metrics"
    try:
        with urllib.request.urlopen(target_metrics, timeout=15) as r:
            metrics_txt = r.read().decode()
    except Exception:
        pass
    pm = parse_prometheus_metrics(metrics_txt)
    kv_pct = pm.get("vllm:gpu_cache_usage_perc", pm.get("vllm:kv_cache_usage_perc", 0.0)) * 100.0
    free_blk = pm.get("vllm_profiling_free_kvcache_blocks")
    recomp = pm.get("vllm_profiling_scheduler:recompute_events_total", pm.get("vllm:num_preemptions_total", 0.0))
    hbm, temp = sample_npu_smi(npu_ids)
    rss, fds, nfiles, per_pid_mb = sample_proc_resources_detail(pids, watch_dirs)
    g_ok, g_txt = run_golden_probe(base_url, model, golden_prompt)
    return IdleSnapshot(
        timestamp_s=round(time.monotonic() - t0, 3), pulse_idx=pulse_idx,
        npu_hbm_max_mb=hbm, npu_temp_max_c=temp, host_rss_mb=round(rss, 2),
        open_fds=fds, kv_cache_usage_pct=round(kv_pct, 3), free_kv_blocks=free_blk,
        recompute_events=recomp, tmp_shm_files=nfiles, golden_text=g_txt,
        golden_ok=g_ok, per_pid_rss_mb=per_pid_mb,
    )


def run_chaos_pulse(
    base_url: str, model: str, num_reqs: int, concurrency: int, abort_ratio: float,
    pulse_idx: int = 0, error_log: list[dict[str, Any]] | None = None,
) -> tuple[int, int]:
    prompts = [
        "Summarize distributed KV cache eviction in two sentences.",
        "Explain memory fragmentation in paged attention. " * 24,
        "Write a binary search tree insertion function in Python with edge cases.",
    ]
    ok_cnt, err_cnt = 0, 0

    def _one(idx: int) -> tuple[int, dict[str, Any] | None]:
        req_id = f"p{pulse_idx}_r{idx}"
        p = f"[{req_id}] " + prompts[idx % len(prompts)]
        if abort_ratio > 0.0 and (idx % max(1, int(round(1.0 / abort_ratio))) == 0):
            send_aborted_request(base_url, model, p)
            return 1, None
        body = json.dumps({"model": model, "prompt": p, "max_tokens": 64, "temperature": 0.0}).encode()
        req = urllib.request.Request(
            f"{base_url.rstrip('/')}/v1/completions", data=body,
            headers={"Content-Type": "application/json", "X-Request-Id": req_id},
        )
        t_req = time.monotonic()
        try:
            with urllib.request.urlopen(req, timeout=120) as r:
                json.loads(r.read().decode())
            return 1, None
        except Exception as exc:
            return 0, {
                "event": "request_error", "req_id": req_id, "pulse_idx": pulse_idx,
                "latency_ms": round((time.monotonic() - t_req) * 1000.0, 2),
                "error": repr(exc), "ts_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            }

    with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as ex:
        for rc, err_rec in ex.map(_one, range(num_reqs)):
            if rc:
                ok_cnt += 1
            else:
                err_cnt += 1
                if error_log is not None and err_rec is not None:
                    error_log.append(err_rec)
    return ok_cnt, err_cnt


def detect_mindstudio_tools() -> dict[str, bool]:
    return {
        "msmemscope": shutil.which("msmemscope") is not None,
        "msserviceprofiler": shutil.which("msserviceprofiler") is not None,
    }


def run_preflight_check(base_url: str = "") -> dict[str, Any]:
    py_ok = sys.version_info >= (3, 9)
    npu_smi_path = shutil.which("npu-smi")
    tools = detect_mindstudio_tools()
    torch_npu_ok = importlib.util.find_spec("torch_npu") is not None
    missing_opt = [name for name, present in tools.items() if not present]
    endpoint_ok: bool | None = None
    if base_url:
        try:
            with urllib.request.urlopen(f"{base_url.rstrip('/')}/health", timeout=5) as r:
                endpoint_ok = (r.status == 200)
        except Exception:
            endpoint_ok = False
    if not py_ok:
        status, action = "BLOCKED", "REPORT_BLOCKER"
    elif missing_opt:
        status, action = "READY_WITH_OPTIONAL_MISSING", "ASK_USER_BEFORE_INSTALL"
    else:
        status, action = "READY", "PROCEED"
    prompt_zh = (
        f"预检完成：核心长稳门禁 infer_soak_guard.py 零依赖可直接运行；检测到可选昇腾深度取证工具缺失（{', '.join(missing_opt)}）。"
        "是否允许现在安装以启用 MindStudio 源码级泄漏调用栈抓取（在线 pip 或离线 wheel）？"
        "若暂不安装，将直接以零依赖模式运行，并在异常时自动降级导出 PyTorch NPU 内存快照 + JSONL 黑匣子日志。"
        if missing_opt
        else "预检全部通过：核心长稳工具与昇腾 MindStudio 深度取证工具均已就绪，可直接开始执行。"
    )
    return {
        "status": status, "core_ready": py_ok,
        "python_version": ".".join(str(x) for x in sys.version_info[:3]),
        "npu_smi_available": npu_smi_path is not None, "endpoint_healthy": endpoint_ok,
        "optional_tools": {
            "msmemscope": {"installed": tools["msmemscope"], "install_online": "pip install msmemscope",
                           "install_offline": "pip install --no-index --find-links ./wheels msmemscope"},
            "msserviceprofiler": {"installed": tools["msserviceprofiler"], "install_online": "pip install msserviceprofiler",
                                  "install_offline": "pip install --no-index --find-links ./wheels msserviceprofiler"},
        },
        "missing_optional_tools": missing_opt,
        "fallback_available": {"torch_npu_snapshot": torch_npu_ok, "jsonl_blackbox": True, "server_log_tail": True},
        "agent_action": action, "auto_install_forbidden": True, "suggested_user_prompt": prompt_zh,
    }


def append_blackbox_event(path: str, record: dict[str, Any]) -> None:
    if not path:
        return
    with open(path, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(record, ensure_ascii=False) + "\n")


def run_soak_guard_cli(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="InferSoak-Guard: accelerated chaos soak + TTE optimal stopping")
    ap.add_argument("--preflight-json", action="store_true")
    ap.add_argument("--base-url", default="http://127.0.0.1:8000")
    ap.add_argument("--metrics-url", default="")
    ap.add_argument("--model", default="")
    ap.add_argument("--pulses", type=int, default=6)
    ap.add_argument("--reqs-per-pulse", type=int, default=64)
    ap.add_argument("--warmup-reqs", type=int, default=0)
    ap.add_argument("--concurrency", type=int, default=8)
    ap.add_argument("--abort-ratio", type=float, default=0.10)
    ap.add_argument("--drain-s", type=float, default=3.0)
    ap.add_argument("--target-err-rate", type=float, default=1e-3)
    ap.add_argument("--confidence", type=float, default=0.95)
    ap.add_argument("--min-tte-hours", type=float, default=168.0)
    ap.add_argument("--apc-enabled", action="store_true", help="Allow bounded idle KV cache retention from APC")
    ap.add_argument("--warmup-trim-frac", type=float, default=0.2, help="Initial pulse fraction excluded from steady-state HBM/APC baseline")
    ap.add_argument("--pids", default="")
    ap.add_argument("--npu-ids", default="")
    ap.add_argument("--watch-dirs", default="/tmp/vllm_http_temp")
    ap.add_argument("--on-leak-cmd", default="")
    ap.add_argument("--events-jsonl", default="")
    ap.add_argument("--server-log", default="")
    ap.add_argument("--out-json", default="")
    raw_argv = list(sys.argv[1:]) if argv is None else list(argv)
    args = ap.parse_args(raw_argv)

    if args.preflight_json:
        pf = run_preflight_check(base_url=args.base_url if "--base-url" in raw_argv else "")
        txt = json.dumps(pf, indent=2, ensure_ascii=False)
        if args.out_json:
            with open(args.out_json, "w", encoding="utf-8") as fh:
                fh.write(txt)
        print(txt)
        return 0 if pf["core_ready"] else 1
    if not args.model:
        ap.error("--model is required unless --preflight-json is specified")

    pids = [int(x) for x in args.pids.split(",") if x.strip()]
    limits = build_scaled_limits(len(pids))
    npu_ids = [int(x) for x in args.npu_ids.split(",") if x.strip()] or None
    watch_dirs = [d.strip() for d in args.watch_dirs.split(",") if d.strip()]
    tools_avail = detect_mindstudio_tools()
    golden_prompt = "Golden stability probe: compute 17 * 23 and explain briefly."
    if args.warmup_reqs > 0:
        w_ok, w_err = run_chaos_pulse(
            args.base_url, args.model, args.warmup_reqs, args.concurrency, args.abort_ratio, pulse_idx=-1,
        )
        time.sleep(args.drain_s)
        append_blackbox_event(args.events_jsonl, {
            "event": "warmup_settled", "ts_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "warmup_reqs": args.warmup_reqs, "ok": w_ok, "err": w_err,
        })
    t0 = time.monotonic()
    snaps = [collect_idle_snapshot(
        args.base_url, args.model, 0, t0, pids=pids, npu_ids=npu_ids,
        watch_dirs=watch_dirs, golden_prompt=golden_prompt, metrics_url=args.metrics_url,
    )]
    append_blackbox_event(args.events_jsonl, {
        "event": "init_baseline", "ts_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "mindstudio_tools": tools_avail, "snapshot": asdict(snaps[0]),
    })
    total_ok, total_err, err_records = 0, 0, []
    verdict: SoakVerdict | None = None
    for p_idx in range(1, args.pulses + 1):
        pulse_errs: list[dict[str, Any]] = []
        ok, err = run_chaos_pulse(
            args.base_url, args.model, args.reqs_per_pulse, args.concurrency, args.abort_ratio,
            pulse_idx=p_idx, error_log=pulse_errs,
        )
        total_ok, total_err = total_ok + ok, total_err + err
        err_records.extend(pulse_errs)
        for rec in pulse_errs:
            append_blackbox_event(args.events_jsonl, rec)
        time.sleep(args.drain_s)
        snaps.append(collect_idle_snapshot(
            args.base_url, args.model, p_idx, t0, pids=pids, npu_ids=npu_ids,
            watch_dirs=watch_dirs, golden_prompt=golden_prompt, metrics_url=args.metrics_url,
        ))
        verdict = evaluate_stopping_rule(
            snaps, total_ok, total_err, time.monotonic() - t0,
            target_err_rate=args.target_err_rate, confidence=args.confidence,
            min_tte_hours=args.min_tte_hours, limits=limits,
            apc_enabled=args.apc_enabled, warmup_trim_frac=args.warmup_trim_frac,
        )
        append_blackbox_event(args.events_jsonl, {
            "event": "pulse_summary", "pulse_idx": p_idx,
            "ts_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "ok": ok, "err": err, "status": verdict.status,
            "snapshot": asdict(snaps[-1]), "reasons": verdict.reasons,
        })
        if verdict.status in ("FAIL_FAST", "EARLY_STOP_PASS"):
            break

    assert verdict is not None
    server_tail: list[str] = []
    if verdict.status == "FAIL_FAST":
        if args.server_log and os.path.exists(args.server_log):
            try:
                with open(args.server_log, encoding="utf-8", errors="ignore") as sf:
                    server_tail = sf.readlines()[-80:]
            except OSError:
                pass
        if args.on_leak_cmd:
            subprocess.run(args.on_leak_cmd, shell=True, check=False)
    report = {
        "verdict": asdict(verdict), "mindstudio_tools": tools_avail,
        "install_and_fallback_guide": {
            "core_tool": "Zero external deps (pure Python 3.9+ stdlib).",
            "optional_mindstudio_online": "pip install msmemscope msserviceprofiler",
            "optional_mindstudio_offline": "Bundle wheels via pip download msmemscope msserviceprofiler -d ./wheels and install with --no-index --find-links ./wheels.",
            "no_mindstudio_fallback": "Use built-in torch.npu.memory._dump_snapshot() (.pickle) + this black-box JSONL + server_log_tail for offline MindStudio Insight analysis.",
        },
        "error_samples": err_records[:50], "server_log_tail": server_tail,
        "idle_snapshots": [asdict(s) for s in snaps],
    }
    txt = json.dumps(report, indent=2, ensure_ascii=False)
    if args.out_json:
        with open(args.out_json, "w", encoding="utf-8") as fh:
            fh.write(txt)
    print(txt)
    return 0 if verdict.status != "FAIL_FAST" else 2
