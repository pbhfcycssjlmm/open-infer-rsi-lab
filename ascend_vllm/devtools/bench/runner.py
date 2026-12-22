# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Zero-dependency online OpenAI-compatible serving benchmark runner (``mallm bench run``)."""

from __future__ import annotations

import concurrent.futures
import json
import math
import re
import time
import urllib.request
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable

from ascend_vllm.devtools.bench.proofs import audit_output_quality, seal_bench_proof
from ascend_vllm.devtools.bench.schema import BenchArmMetrics
from ascend_vllm.devtools.core.types import CheckFinding, ReportEnvelope, Severity
from ascend_vllm.devtools.spec.eval_suite import compute_acceptance_from_counters, load_specbench_dataset

DEFAULT_SMOKE_PROMPTS: tuple[dict[str, Any], ...] = (
    {"id": "smoke_0", "domain": "coding", "prompt": "Write a concise Python ring buffer with unit tests."},
    {"id": "smoke_1", "domain": "math", "prompt": "Prove that there are infinitely many primes congruent to 3 mod 4."},
    {"id": "smoke_2", "domain": "reasoning", "prompt": "Explain Raft leader election and log compaction clearly."},
    {"id": "smoke_3", "domain": "coding", "prompt": "Implement Dijkstra's shortest path in C++20 with complexity analysis."},
)


@dataclass(frozen=True)
class BenchRunConfig:
    """Configuration for an online serving benchmark sweep."""

    base_url: str
    model: str
    arm: str
    host_profile: str
    concurrencies: tuple[int, ...] = (1, 4)
    num_requests_per_c: int = 4
    max_tokens: int = 256
    dies: int = 1
    endpoint_mode: str = "chat"  # chat | completions
    enable_thinking: bool = False
    timeout_s: float = 180.0
    warmup_requests: int = 1
    warmup_concurrency: int = 0
    dataset_path: str | None = None
    per_domain: int = 0
    commit_sha: str = ""
    image_digest: str = ""
    min_mean_out_tokens: float = 16.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def check_endpoint_health(base_url: str, timeout_s: float = 10.0) -> bool:
    """Return True if ``/health`` or PD proxy ``/healthcheck`` responds HTTP 2xx."""
    root = base_url.rstrip("/")
    for path in ("/health", "/healthcheck"):
        try:
            with urllib.request.urlopen(f"{root}{path}", timeout=timeout_s) as resp:
                if 200 <= getattr(resp, "status", 200) < 300:
                    return True
        except Exception:
            continue
    return False


def scrape_prometheus_spec_metrics(base_url: str, timeout_s: float = 10.0) -> dict[str, float]:
    """Read vLLM Prometheus speculative-decoding counters from ``/metrics``."""
    out: dict[str, float] = {}
    try:
        with urllib.request.urlopen(f"{base_url.rstrip('/')}/metrics", timeout=timeout_s) as resp:
            text = resp.read().decode("utf-8", errors="ignore")
    except Exception:
        return out
    for ln in text.splitlines():
        if not ln or ln.startswith("#") or "spec_decode" not in ln:
            continue
        m = re.match(r"^([a-zA-Z0-9_:]+)(?:\{[^}]*\})?\s+([-+0-9.eE]+)$", ln.strip())
        if m:
            out[m.group(1)] = out.get(m.group(1), 0.0) + float(m.group(2))
    return out


def _pctl(vals: list[float], q: float) -> float | None:
    if not vals:
        return None
    s = sorted(vals)
    return round(s[min(len(s) - 1, max(0, math.ceil(q * len(s)) - 1))], 2)


def _send_openai_request(cfg: BenchRunConfig, item: dict[str, Any]) -> dict[str, Any]:
    """Execute one streaming OpenAI chat or completions request via stdlib urllib."""
    t0 = time.perf_counter()
    ttft_ms: float | None = None
    out_tokens = 0
    chunks = 0
    text_parts: list[str] = []
    text_len = 0
    if cfg.endpoint_mode == "completions":
        url = f"{cfg.base_url.rstrip('/')}/v1/completions"
        payload: dict[str, Any] = {
            "model": cfg.model,
            "prompt": item["prompt"],
            "max_tokens": cfg.max_tokens,
            "temperature": 0.0,
            "stream": True,
            "stream_options": {"include_usage": True},
        }
    else:
        url = f"{cfg.base_url.rstrip('/')}/v1/chat/completions"
        payload = {
            "model": cfg.model,
            "messages": [{"role": "user", "content": item["prompt"]}],
            "max_tokens": cfg.max_tokens,
            "temperature": 0.0,
            "stream": True,
            "stream_options": {"include_usage": True},
            "chat_template_kwargs": {"enable_thinking": cfg.enable_thinking},
        }
    req = urllib.request.Request(url, data=json.dumps(payload).encode("utf-8"), headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=cfg.timeout_s) as resp:
            ctype = (resp.headers.get("Content-Type") or "").lower()
            if "text/event-stream" not in ctype and cfg.endpoint_mode == "completions":
                raw = resp.read().decode("utf-8", errors="ignore")
                if not raw.lstrip().startswith("data:"):
                    d = json.loads(raw)
                    dt_ms = (time.perf_counter() - t0) * 1000.0
                    out_tokens = int((d.get("usage") or {}).get("completion_tokens") or 0)
                    choices = d.get("choices") or []
                    txt = str((choices[0].get("text") or "") if choices else "")[:4096]
                    return {"ok": True, "out_tokens": out_tokens, "ttft_ms": round(dt_ms, 2), "wall_ms": round(dt_ms, 2), "text": txt}
                lines = raw.splitlines()
            else:
                lines = (raw_ln.decode("utf-8", errors="ignore") for raw_ln in resp)
            for raw_ln in lines:
                ln = raw_ln.strip()
                if not ln.startswith("data:"):
                    continue
                body = ln[5:].strip()
                if body == "[DONE]":
                    break
                ev = json.loads(body)
                usage = ev.get("usage")
                if isinstance(usage, dict) and usage.get("completion_tokens"):
                    out_tokens = int(usage["completion_tokens"])
                choices = ev.get("choices") or []
                if choices:
                    c0 = choices[0]
                    tok_txt = (c0.get("delta") or {}).get("content") or (c0.get("delta") or {}).get("reasoning_content") or c0.get("text")
                    if tok_txt:
                        if ttft_ms is None:
                            ttft_ms = (time.perf_counter() - t0) * 1000.0
                        chunks += 1
                        if text_len < 4096:
                            piece = str(tok_txt)[: 4096 - text_len]
                            text_parts.append(piece)
                            text_len += len(piece)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        return {
            "ok": True,
            "out_tokens": out_tokens or chunks,
            "ttft_ms": round(ttft_ms or dt_ms, 2),
            "wall_ms": round(dt_ms, 2),
            "text": "".join(text_parts),
        }
    except Exception as exc:
        return {"ok": False, "error": str(exc), "out_tokens": 0, "ttft_ms": None, "wall_ms": round((time.perf_counter() - t0) * 1000.0, 2)}


def run_serving_bench(
    cfg: BenchRunConfig,
    *,
    health_fn: Callable[[str], bool] = check_endpoint_health,
    metrics_fn: Callable[[str], dict[str, float]] = scrape_prometheus_spec_metrics,
    request_fn: Callable[[BenchRunConfig, dict[str, Any]], dict[str, Any]] = _send_openai_request,
) -> ReportEnvelope:
    """Run a multi-concurrency online serving benchmark and emit ``BenchArmMetrics`` records."""
    if not cfg.host_profile.strip():
        raise ValueError("BenchRunConfig.host_profile must be non-empty")
    if not health_fn(cfg.base_url):
        return ReportEnvelope.from_findings(
            domain="bench",
            action="run",
            host_profile=cfg.host_profile,
            findings=[
                CheckFinding(
                    code="BENCH_ENDPOINT_UNHEALTHY",
                    severity=Severity.ERROR,
                    title="Target serving endpoint unreachable",
                    message=f"GET {cfg.base_url.rstrip('/')}/health failed.",
                    remediation="Verify server process is running and --base-url port is reachable.",
                )
            ],
            data={"config": cfg.to_dict(), "arms": []},
        )

    prompts = (
        load_specbench_dataset(cfg.dataset_path, per_domain=cfg.per_domain)
        if cfg.dataset_path
        else list(DEFAULT_SMOKE_PROMPTS)
    )
    if not prompts:
        raise ValueError("No benchmark prompts loaded")

    warm_n = max(0, cfg.warmup_requests)
    if warm_n > 0:
        warm_conc = cfg.warmup_concurrency if cfg.warmup_concurrency > 0 else min(warm_n, max(1, cfg.dies))
        if warm_conc > 1:
            with concurrent.futures.ThreadPoolExecutor(max_workers=warm_conc) as wex:
                list(wex.map(lambda i: request_fn(cfg, prompts[i % len(prompts)]), range(warm_n)))
        else:
            for i in range(warm_n):
                request_fn(cfg, prompts[i % len(prompts)])

    arms: list[BenchArmMetrics] = []
    findings: list[CheckFinding] = []
    sampled_texts: list[str] = []
    for conc in cfg.concurrencies:
        nreq = max(conc, cfg.num_requests_per_c)
        m0 = metrics_fn(cfg.base_url)
        t0 = time.perf_counter()
        with concurrent.futures.ThreadPoolExecutor(max_workers=conc) as ex:
            rows = list(ex.map(lambda i: request_fn(cfg, prompts[i % len(prompts)]), range(nreq)))
        wall_s = max(1e-6, time.perf_counter() - t0)
        m1 = metrics_fn(cfg.base_url)

        ok_rows = [r for r in rows if r.get("ok")]
        for r in ok_rows:
            if isinstance(r.get("text"), str):
                sampled_texts.append(r["text"])
        errs = len(rows) - len(ok_rows)
        tot_out = sum(int(r.get("out_tokens") or 0) for r in ok_rows)
        tps = round(tot_out / wall_s, 2)
        tpot_ms = round((1000.0 * conc * wall_s / tot_out), 2) if tot_out > 0 else None
        ttft_vals = [float(r["ttft_ms"]) for r in ok_rows if r.get("ttft_ms") is not None]
        ttft_p50 = _pctl(ttft_vals, 0.50)
        ttft_p95 = _pctl(ttft_vals, 0.95)
        spec_delta = compute_acceptance_from_counters(m0, m1)
        al = spec_delta["acceptance_length"] if spec_delta["drafts"] > 0 else None
        mean_out = (tot_out / len(ok_rows)) if ok_rows else 0.0

        arms.append(
            BenchArmMetrics(
                arm=cfg.arm,
                host_profile=cfg.host_profile,
                concurrency=conc,
                tok_s=tps,
                dies=cfg.dies,
                ttft_p95_ms=ttft_p95,
                tpot_ms=tpot_ms,
                al=al,
                errors=errs,
                commit_sha=cfg.commit_sha,
                notes=f"nreq={nreq} mean_out={mean_out:.1f}",
            )
        )
        if (
            len(ttft_vals) >= 4
            and ttft_p50 is not None
            and ttft_p50 > 0
            and ttft_p95 is not None
            and ttft_p95 > 3.0 * ttft_p50
            and (ttft_p95 - ttft_p50) >= 200.0
        ):
            findings.append(
                CheckFinding(
                    code="ANOMALY_COLD_JIT_CONTAMINATION",
                    severity=Severity.WARN,
                    title=f"Cold-worker or JIT TTFT spike at c={conc}",
                    message=(
                        f"TTFT P95={ttft_p95:.1f}ms > 3.0x P50={ttft_p50:.1f}ms "
                        f"(ratio={ttft_p95 / ttft_p50:.2f}x); likely un-warmed PD prefill "
                        "worker or mid-benchmark Triton/ACLNN JIT."
                    ),
                    evidence={
                        "concurrency": conc,
                        "ttft_p50_ms": ttft_p50,
                        "ttft_p95_ms": ttft_p95,
                        "ratio": round(ttft_p95 / ttft_p50, 2),
                    },
                    remediation="Increase --warmup >= 3*dies and ensure --warmup-concurrency >= dies (or 0 for auto).",
                )
            )
        if errs > 0:
            findings.append(
                CheckFinding(
                    code="BENCH_RUN_ERRORS",
                    severity=Severity.ERROR,
                    title=f"Serving errors at c={conc}",
                    message=f"{errs}/{nreq} requests failed at concurrency={conc}.",
                    evidence={"concurrency": conc, "errors": errs, "total": nreq},
                )
            )
        elif mean_out < cfg.min_mean_out_tokens:
            findings.append(
                CheckFinding(
                    code="BENCH_EARLY_EOS_WARN",
                    severity=Severity.WARN,
                    title=f"Low mean output length at c={conc}",
                    message=f"mean_out={mean_out:.1f} < {cfg.min_mean_out_tokens:.1f} tokens.",
                    evidence={"concurrency": conc, "mean_out": round(mean_out, 2)},
                )
            )
        else:
            findings.append(
                CheckFinding(
                    code="BENCH_TIER_OK",
                    severity=Severity.OK,
                    title=f"Concurrency c={conc} completed cleanly",
                    message=f"c={conc}: {tps:.2f} tok/s ({round(tps / max(1, cfg.dies), 2):.2f}/die), TPOT={tpot_ms}ms, AL={al}.",
                )
            )

    output_quality = audit_output_quality(sampled_texts) if sampled_texts else None
    if output_quality and output_quality["degenerate_ratio"] > 0.0:
        sev = Severity.ERROR if output_quality["degenerate_ratio"] > 0.25 else Severity.WARN
        findings.append(
            CheckFinding(
                code="BENCH_OUTPUT_DRIFT",
                severity=sev,
                title="Serving output quality drift detected",
                message=(
                    f"degenerate={output_quality['degenerate_count']}/{output_quality['total']} "
                    f"(empty={output_quality['empty']}, corrupted={output_quality['corrupted']}, "
                    f"repetitive={output_quality['repetitive']})."
                ),
                evidence=output_quality,
                remediation="Inspect sampled outputs for EOS truncation, logit corruption, or repetition loops.",
            )
        )

    arm_dicts = [a.to_dict() for a in arms]
    proof = seal_bench_proof(
        cfg.to_dict(),
        arm_dicts,
        dataset_path=cfg.dataset_path,
        prompts=prompts,
        candidate_sha=cfg.commit_sha,
        image_digest=cfg.image_digest,
    )
    return ReportEnvelope.from_findings(
        domain="bench",
        action="run",
        findings=findings,
        host_profile=cfg.host_profile,
        data={
            "config": cfg.to_dict(),
            "arms": arm_dicts,
            "proof": proof.to_dict(),
            "output_quality": output_quality,
        },
    )
