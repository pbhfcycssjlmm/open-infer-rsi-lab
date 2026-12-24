# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Zero-Reinvention Adapter for Open-Source Multi-Turn Stateful Agent Traces.

Prior-art attribution (strictly reusing community-standard trace formats):
- `kvcache-ai/Mooncake` FAST'25 public production traces (`toolagent_trace.jsonl`
  23,608 requests & `conversation_trace.jsonl` 12,031 requests, Apache-2.0).
- `LMCache/lmcache-agent-trace` real multi-turn agent trajectories (OpenHands /
  mini-SWE-agent / coding-agent loops).
- Compatible with NVIDIA AIPerf `--user-centric-rate` / Mooncake trace replay.

Provides:
1. `load_mooncake_trace_jsonl(path)` -> parses standard `{timestamp, input_length,
   output_length, hash_ids}` records.
2. `analyze_agent_trace(records)` -> extracts exact prefix-reuse ceiling, turn-by-turn
   context growth, inter-arrival / think-time quantiles, and prefix-tree fork factor
   (feeding directly into `infer-rsi hardware-sizing` and `benchmark_datasets_and_oracle_spec.md`).
3. `synthesize_replay_prompts(records)` -> deterministically maps block `hash_ids`
   to repeatable text chunks so existing OpenAI-compatible serving harnesses replay
   authentic prefix-sharing & fork topology without reinventing a trace format.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from pathlib import Path
from typing import Any

from infer_rsi.bench._common import percentile


@dataclass
class AgentTraceRecord:
    timestamp_ms: int
    input_length: int
    output_length: int
    hash_ids: tuple[int, ...]


def load_mooncake_trace_jsonl(path: str | Path, *, limit: int | None = None) -> list[AgentTraceRecord]:
    """Load standard Mooncake FAST'25 JSONL trace (`toolagent_trace.jsonl` / `conversation_trace.jsonl`)."""
    out: list[AgentTraceRecord] = []
    with Path(path).open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            raw = json.loads(line)
            out.append(
                AgentTraceRecord(
                    timestamp_ms=int(raw.get("timestamp", 0)),
                    input_length=int(raw.get("input_length", 0)),
                    output_length=int(raw.get("output_length", 0)),
                    hash_ids=tuple(int(h) for h in (raw.get("hash_ids") or ())),
                )
            )
            if limit is not None and len(out) >= limit:
                break
    return out


def analyze_agent_trace(records: list[AgentTraceRecord], *, block_tokens: int = 512) -> dict[str, Any]:
    """Summarize prefix reuse ceiling, context growth, think-time gaps, and fork factor."""
    if not records:
        return {
            "num_requests": 0,
            "avg_input_tokens": 0.0,
            "p95_input_tokens": 0,
            "avg_output_tokens": 0.0,
            "oracle_prefix_hit_rate": 0.0,
            "fork_parent_blocks": 0,
            "p50_inter_turn_gap_ms": 0.0,
        }

    seen_prefixes: set[tuple[int, ...]] = set()
    children_by_parent: dict[tuple[int, ...], set[int]] = {}
    last_ts_by_root: dict[int, int] = {}
    think_gaps_ms: list[int] = []

    total_in = total_out = matched_toks = 0
    in_lens: list[int] = []

    for rec in records:
        total_in += rec.input_length
        total_out += rec.output_length
        in_lens.append(rec.input_length)
        hids = rec.hash_ids
        if hids:
            root = hids[0]
            if root in last_ts_by_root and rec.timestamp_ms >= last_ts_by_root[root]:
                think_gaps_ms.append(rec.timestamp_ms - last_ts_by_root[root])
            last_ts_by_root[root] = rec.timestamp_ms

        matched_blocks = 0
        prefix: list[int] = []
        for idx, hid in enumerate(hids):
            parent = tuple(prefix)
            if idx > 0:
                children_by_parent.setdefault(parent, set()).add(hid)
            prefix.append(hid)
            key = tuple(prefix)
            if key in seen_prefixes and matched_blocks == idx:
                matched_blocks += 1
            seen_prefixes.add(key)

        matched_toks += min(rec.input_length, matched_blocks * block_tokens)

    in_lens.sort()
    think_gaps_ms.sort()
    p95_in = percentile(in_lens, 0.95, ndigits=0) or 0
    p50_gap = float(think_gaps_ms[len(think_gaps_ms) // 2]) if think_gaps_ms else 0.0
    fork_parents = sum(1 for kids in children_by_parent.values() if len(kids) > 1)

    return {
        "schema_version": "open_agent_trace_analysis_v1",
        "num_requests": len(records),
        "avg_input_tokens": round(total_in / len(records), 1),
        "p95_input_tokens": p95_in,
        "max_input_tokens": in_lens[-1],
        "avg_output_tokens": round(total_out / len(records), 1),
        "oracle_prefix_hit_rate": round(matched_toks / max(total_in, 1), 4),
        "unique_session_roots": len(last_ts_by_root),
        "fork_parent_blocks": fork_parents,
        "p50_inter_turn_gap_ms": round(p50_gap, 1),
    }


def synthesize_replay_prompts(records: list[AgentTraceRecord], *, chars_per_block: int = 128) -> list[dict[str, Any]]:
    """Map Mooncake block `hash_ids` deterministically to prefix-preserving prompt strings."""
    prompts: list[dict[str, Any]] = []
    for idx, rec in enumerate(records):
        blocks = [f"[BLK-{hid:08x}] " + ("ctx " * max(1, (chars_per_block - 16) // 4)) for hid in rec.hash_ids]
        prompts.append(
            {
                "req_idx": idx,
                "timestamp_ms": rec.timestamp_ms,
                "target_input_tokens": rec.input_length,
                "max_tokens": max(1, rec.output_length),
                "prompt": "".join(blocks) or f"[EMPTY-{idx}]",
            }
        )
    return prompts
