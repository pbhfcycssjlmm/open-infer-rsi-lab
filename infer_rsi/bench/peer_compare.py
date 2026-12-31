# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Black-Box Peer/Competitor Same-Dataset Comparison Tool (`infer-rsi bench peer-compare`).

Runs identical standardized prompts against two OpenAI-compatible inference
endpoints (Service A vs Service B) — or compares two saved benchmark JSON
records — and emits a transparent gap table covering TTFT, TPOT, throughput,
APC cache sensitivity, and error rate.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from pathlib import Path
import time
from typing import Any

from infer_rsi.bench._common import percentile_or_zero
from infer_rsi.bench.http_client import stream_openai_chat


@dataclass
class PeerEndpointMetrics:
    name: str
    base_url: str
    requests_ok: int
    requests_err: int
    ttft_p50_ms: float
    ttft_p95_ms: float
    tpot_p50_ms: float
    tpot_p95_ms: float
    throughput_tok_s: float
    apc_speedup_x: float = 1.0
    notes: str = ""
    itl_p50_ms: float = 0.0
    itl_p95_ms: float = 0.0
    itl_p99_ms: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _pct(vals: list[float], q: float) -> float:
    return percentile_or_zero(vals, q)


def probe_openai_endpoint(
    name: str,
    base_url: str,
    *,
    model: str,
    prompts: list[str],
    max_tokens: int = 64,
    timeout_s: float = 60.0,
) -> PeerEndpointMetrics:
    """Probe an OpenAI-compatible endpoint via streaming SSE for true TTFT/TPOT/ITL."""
    ttfts: list[float] = []
    tpots: list[float] = []
    itls: list[float] = []
    total_out_toks = 0
    ok = err = 0
    t_wall0 = time.monotonic()

    for idx, prompt in enumerate(prompts):
        res = stream_openai_chat(
            base_url,
            model,
            prompt=prompt,
            max_tokens=max_tokens,
            temperature=0.0,
            timeout_s=timeout_s,
            req_id=idx,
        )
        if not res.get("ok"):
            err += 1
            continue
        out_toks = int(res.get("output_tokens") or 0)
        total_out_toks += max(out_toks, 1)
        ttfts.append(float(res["ttft_ms"]))
        if out_toks > 1:
            tpots.append(float(res["tpot_ms"]))
        itls.extend(float(x) for x in res.get("itl_ms", ()))
        ok += 1

    wall_s = max(time.monotonic() - t_wall0, 1e-3)
    return PeerEndpointMetrics(
        name=name,
        base_url=base_url,
        requests_ok=ok,
        requests_err=err,
        ttft_p50_ms=_pct(ttfts, 0.50),
        ttft_p95_ms=_pct(ttfts, 0.95),
        tpot_p50_ms=_pct(tpots, 0.50),
        tpot_p95_ms=_pct(tpots, 0.95),
        throughput_tok_s=round(total_out_toks / wall_s, 2),
        itl_p50_ms=_pct(itls, 0.50),
        itl_p95_ms=_pct(itls, 0.95),
        itl_p99_ms=_pct(itls, 0.99),
    )


def build_peer_comparison_report(
    ours: PeerEndpointMetrics,
    peer: PeerEndpointMetrics,
    *,
    dataset_name: str = "standard_blackbox_suite",
) -> dict[str, Any]:
    """Compute signed percentage deltas (ours vs peer) & plain-language verdict."""
    def _delta(a: float, b: float) -> float:
        return round(100.0 * (a - b) / max(b, 1e-6), 2)

    deltas = {
        "throughput_pct": _delta(ours.throughput_tok_s, peer.throughput_tok_s),
        "ttft_p95_pct": _delta(ours.ttft_p95_ms, peer.ttft_p95_ms),
        "tpot_p95_pct": _delta(ours.tpot_p95_ms, peer.tpot_p95_ms),
        "error_delta": ours.requests_err - peer.requests_err,
    }
    wins = sum(
        [
            deltas["throughput_pct"] > 0,
            deltas["ttft_p95_pct"] < 0,
            deltas["tpot_p95_pct"] < 0,
            ours.requests_err <= peer.requests_err,
        ]
    )
    return {
        "schema_version": "peer_compare_v1",
        "dataset": dataset_name,
        "ours": ours.to_dict(),
        "peer": peer.to_dict(),
        "deltas_ours_vs_peer": deltas,
        "verdict": f"{ours.name} leads on {wins}/4 axes vs {peer.name} (throughput {deltas['throughput_pct']:+.1f}%, TTFT P95 {deltas['ttft_p95_pct']:+.1f}%, TPOT P95 {deltas['tpot_p95_pct']:+.1f}%).",
    }


def render_peer_comparison_markdown(report: dict[str, Any]) -> str:
    """Render a crisp customer/engineer-ready Markdown A-vs-B comparison table."""
    a, b, d = report["ours"], report["peer"], report["deltas_ours_vs_peer"]
    lines = [
        f"## 同口径黑盒对比报告（数据集：`{report['dataset']}`）",
        "",
        f"| 指标 | {a['name']}（我方） | {b['name']}（对比方） | 差异（我方 vs 对比方） |",
        "|---|---:|---:|---:|",
        f"| 有效吞吐 (`tok/s`) | {a['throughput_tok_s']:.2f} | {b['throughput_tok_s']:.2f} | {d['throughput_pct']:+.2f}% |",
        f"| TTFT P50 / P95 (`ms`) | {a['ttft_p50_ms']:.1f} / {a['ttft_p95_ms']:.1f} | {b['ttft_p50_ms']:.1f} / {b['ttft_p95_ms']:.1f} | {d['ttft_p95_pct']:+.2f}% (P95) |",
        f"| TPOT P50 / P95 (`ms`) | {a['tpot_p50_ms']:.2f} / {a['tpot_p95_ms']:.2f} | {b['tpot_p50_ms']:.2f} / {b['tpot_p95_ms']:.2f} | {d['tpot_p95_pct']:+.2f}% (P95) |",
        f"| 成功 / 报错请求数 | {a['requests_ok']} / {a['requests_err']} | {b['requests_ok']} / {b['requests_err']} | {d['error_delta']:+d} err |",
        "",
        f"> 结论：{report['verdict']}",
    ]
    return "\n".join(lines) + "\n"


def load_peer_metrics_json(path: str | Path) -> PeerEndpointMetrics:
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    return PeerEndpointMetrics(
        name=str(raw.get("name", Path(path).stem)),
        base_url=str(raw.get("base_url", "")),
        requests_ok=int(raw.get("requests_ok", 0)),
        requests_err=int(raw.get("requests_err", 0)),
        ttft_p50_ms=float(raw.get("ttft_p50_ms", 0.0)),
        ttft_p95_ms=float(raw.get("ttft_p95_ms", 0.0)),
        tpot_p50_ms=float(raw.get("tpot_p50_ms", 0.0)),
        tpot_p95_ms=float(raw.get("tpot_p95_ms", 0.0)),
        throughput_tok_s=float(raw.get("throughput_tok_s", 0.0)),
        apc_speedup_x=float(raw.get("apc_speedup_x", 1.0)),
        notes=str(raw.get("notes", "")),
        itl_p50_ms=float(raw.get("itl_p50_ms", 0.0)),
        itl_p95_ms=float(raw.get("itl_p95_ms", 0.0)),
        itl_p99_ms=float(raw.get("itl_p99_ms", 0.0)),
    )
