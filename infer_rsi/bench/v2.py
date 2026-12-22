# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Bench V2: State-Asymmetric, Fixed-APC, Thinking-Aware & Energy-Coupled Benchmark SDK.

Bench V1 (frozen for v0.34.0 Crown longitudinal comparability) remains untouched.
Bench V2 matches vLLM 0.35.0+ generational capabilities:
  1. Controlled Fixed-APC stratification (0% / 50% / 80% / 98%) with Prometheus drift guard;
  2. Authentic business workload archetypes paired with explicit Model-to-Workload fit;
  3. Thinking-mode telemetry (unclosed-<think> guard, reasoning length, truncation rate);
  4. Unified single-container NPU package wattage (tok/MW, J/tok, Prefill vs Decode pool W);
  5. Tri-digest anti-reward-hacking proof integration.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from infer_rsi.advisor.pareto import recommend_state_asymmetric_topology
from infer_rsi.core.types import CheckFinding, ReportEnvelope, Severity

BENCH_V2_SCHEMA_VERSION = "2.0.0"

# 16 diverse multi-domain prompts replacing V1's 4-template short loop to avoid AL bias.
DIVERSE_SHORT_PROMPTS: tuple[str, ...] = (
    "Implement a lock-free single-producer single-consumer ring buffer in C++17 with memory ordering notes.",
    "Explain why Raft requires a leader to commit at least one entry from its current term before committing prior terms.",
    "Write a PostgreSQL query using a window function to compute a 7-day rolling retention rate by signup cohort.",
    "Summarize the memory-bandwidth vs compute trade-off between MHA, GQA, and MLA during long-context decode.",
    "Draft a concise postmortem checklist for an intermittent TCP keep-alive EOF error behind a reverse proxy.",
    "Design a JSON tool-call schema for querying inventory levels, reserving stock, and rolling back failed orders.",
    "Compare B-tree and LSM-tree write amplification under random 4KB updates and sequential range scans.",
    "Explain how speculative decoding preserves the exact target token distribution via rejection sampling.",
    "Refactor a recursive Python directory walker into an iterative generator that avoids symlink cycles.",
    "Analyze why unaligned chunked-prefill budgets silently truncate Mamba recurrent state checkpoints.",
    "Write a unit test plan for validating floating-point quantization parity without optional-stopping bias.",
    "Describe three concrete causes of host RSS growth in long-running accelerator inference services.",
    "Compare consistent hashing with bounded loads against round-robin routing for prefix-cached LLM serving.",
    "Explain how RoPE partial rotary factor interacts with head dimension folding during INT8 KV compression.",
    "Outline a minimal Prometheus alert rule set for detecting P95 TTFT tail spikes and KV cache eviction storms.",
    "Derive the throughput-latency crossover between prefill-heavy and decode-heavy disaggregated serving pools.",
)


@dataclass(frozen=True)
class BenchV2Archetype:
    """Declarative workload specification for Bench V2 generational evaluation."""

    name: str
    category: str
    description: str
    prompt_words: int
    target_apc_hit: float
    max_tokens: int
    enable_thinking: bool
    tpot_sla_ms: float
    ttft_p95_sla_ms: float
    recommended_models: tuple[str, ...]
    non_target_models: tuple[str, ...] = ()
    default_concurrencies: tuple[int, ...] = (64, 128)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


BENCH_V2_ARCHETYPES: dict[str, BenchV2Archetype] = {
    "agent_rag_multiturn": BenchV2Archetype(
        name="agent_rag_multiturn",
        category="production_workhorse",
        description="Multi-turn Agent / RAG / tool-calling with ~80% shared 16K context and 512-token response",
        prompt_words=1600,
        target_apc_hit=0.80,
        max_tokens=512,
        enable_thinking=False,
        tpot_sla_ms=35.0,
        ttft_p95_sla_ms=3000.0,
        recommended_models=("qwen4-35b-a3b", "qwen4-27b"),
        default_concurrencies=(64, 128, 192),
    ),
    "fim_interactive": BenchV2Archetype(
        name="fim_interactive",
        category="low_latency_coding_assist",
        description="IDE real-time code completion (FIM) / inline edit with high repo prefix reuse and strict TPOT",
        prompt_words=400,
        target_apc_hit=0.80,
        max_tokens=192,
        enable_thinking=False,
        tpot_sla_ms=20.0,
        ttft_p95_sla_ms=600.0,
        recommended_models=("qwen4-35b-a3b",),
        default_concurrencies=(32, 64, 128),
    ),
    "short_diverse_decode": BenchV2Archetype(
        name="short_diverse_decode",
        category="decode_ceiling",
        description="16-domain diverse short-input decode ceiling (replaces V1 4-template loop; 0% APC)",
        prompt_words=48,
        target_apc_hit=0.0,
        max_tokens=256,
        enable_thinking=False,
        tpot_sla_ms=30.0,
        ttft_p95_sla_ms=1000.0,
        recommended_models=("qwen4-35b-a3b", "qwen4-27b"),
        default_concurrencies=(64, 128, 192),
    ),
    "fixed_apc_0pct_16k": BenchV2Archetype(
        name="fixed_apc_0pct_16k",
        category="topology_phase_matrix",
        description="Zero-confound 0% cold 16K prefill-bound anchor for P:D topology crossover",
        prompt_words=1600,
        target_apc_hit=0.0,
        max_tokens=256,
        enable_thinking=False,
        tpot_sla_ms=35.0,
        ttft_p95_sla_ms=12000.0,
        recommended_models=("qwen4-35b-a3b", "qwen4-27b"),
        default_concurrencies=(32, 64),
    ),
    "fixed_apc_80pct_16k": BenchV2Archetype(
        name="fixed_apc_80pct_16k",
        category="topology_phase_matrix",
        description="Zero-confound 80% steady-state 16K prefix reuse anchor for P:D topology crossover",
        prompt_words=1600,
        target_apc_hit=0.80,
        max_tokens=256,
        enable_thinking=False,
        tpot_sla_ms=35.0,
        ttft_p95_sla_ms=4000.0,
        recommended_models=("qwen4-35b-a3b", "qwen4-27b"),
        default_concurrencies=(64, 128),
    ),
    "fixed_apc_98pct_16k": BenchV2Archetype(
        name="fixed_apc_98pct_16k",
        category="topology_phase_matrix",
        description="Zero-confound 98% hot shared-prefix 16K anchor for high-reuse decode scaling",
        prompt_words=1600,
        target_apc_hit=0.98,
        max_tokens=256,
        enable_thinking=False,
        tpot_sla_ms=35.0,
        ttft_p95_sla_ms=3000.0,
        recommended_models=("qwen4-35b-a3b", "qwen4-27b"),
        default_concurrencies=(128, 192, 256),
    ),
    "long_ctx_scan_128k": BenchV2Archetype(
        name="long_ctx_scan_128k",
        category="long_context",
        description="128K document / repository scan verifying linear prefill scaling and flat decode TPOT",
        prompt_words=12800,
        target_apc_hit=0.0,
        max_tokens=256,
        enable_thinking=False,
        tpot_sla_ms=30.0,
        ttft_p95_sla_ms=25000.0,
        recommended_models=("qwen4-35b-a3b", "qwen4-27b"),
        default_concurrencies=(1, 4),
    ),
    "coding_long_output_27b": BenchV2Archetype(
        name="coding_long_output_27b",
        category="heavy_coding_flagship",
        description="Heavy long-output Coding (16K repo context + 2048-token code generation) for dense/flagship models",
        prompt_words=1600,
        target_apc_hit=0.85,
        max_tokens=2048,
        enable_thinking=False,
        tpot_sla_ms=35.0,
        ttft_p95_sla_ms=3000.0,
        recommended_models=("qwen4-27b", "qwen4-max"),
        non_target_models=("qwen4-35b-a3b",),
        default_concurrencies=(32, 64),
    ),
    "thinking_reasoning": BenchV2Archetype(
        name="thinking_reasoning",
        category="reasoning_mode",
        description="Thinking-ON workload (enable_thinking=true, 4096-token budget) tracking chain length & truncation",
        prompt_words=256,
        target_apc_hit=0.50,
        max_tokens=4096,
        enable_thinking=True,
        tpot_sla_ms=35.0,
        ttft_p95_sla_ms=3000.0,
        recommended_models=("qwen4-35b-a3b", "qwen4-27b", "qwen4-max"),
        default_concurrencies=(16, 32, 64),
    ),
    "multitenant_uniform_120ws": BenchV2Archetype(
        name="multitenant_uniform_120ws",
        category="multitenant_routing",
        description="120 authentic single-harness+repo workspaces (1.84M working set > 1 replica KV) uniform distribution",
        prompt_words=11500,
        target_apc_hit=0.98,
        max_tokens=256,
        enable_thinking=False,
        tpot_sla_ms=35.0,
        ttft_p95_sla_ms=2000.0,
        recommended_models=("qwen4-35b-a3b", "qwen4-27b"),
        default_concurrencies=(96, 128, 192),
    ),
    "multitenant_zipf_flashcrowd_s130": BenchV2Archetype(
        name="multitenant_zipf_flashcrowd_s130",
        category="multitenant_routing",
        description="120 authentic single-harness+repo workspaces under Zipf s=1.30 single-tenant flash-crowd storm (35.8% top-1)",
        prompt_words=11500,
        target_apc_hit=0.98,
        max_tokens=256,
        enable_thinking=False,
        tpot_sla_ms=35.0,
        ttft_p95_sla_ms=2500.0,
        recommended_models=("qwen4-35b-a3b", "qwen4-27b"),
        default_concurrencies=(128, 192),
    ),
    "multitenant_24k_zipf": BenchV2Archetype(
        name="multitenant_24k_zipf",
        category="multitenant_routing",
        description="16-die 8P+8D 120/240-tenant 24K Zipf authentic Agent+repo cloud cluster benchmark",
        prompt_words=18000,
        target_apc_hit=0.976,
        max_tokens=256,
        enable_thinking=False,
        tpot_sla_ms=30.0,
        ttft_p95_sla_ms=3000.0,
        recommended_models=("qwen4-35b-a3b", "qwen4-27b"),
        default_concurrencies=(64, 128, 192),
    ),
    "multimodal_40k_agent": BenchV2Archetype(
        name="multimodal_40k_agent",
        category="multimodal_visual_agent",
        description="40K multi-image (4-8 shared images) multi-turn visual Agent + streaming tool-calling benchmark",
        prompt_words=12000,
        target_apc_hit=0.52,
        max_tokens=256,
        enable_thinking=False,
        tpot_sla_ms=30.0,
        ttft_p95_sla_ms=4000.0,
        recommended_models=("qwen4-35b-a3b", "qwen4-27b"),
        default_concurrencies=(16, 32, 64),
    ),
}


def get_bench_v2_archetype(name: str) -> BenchV2Archetype:
    if name not in BENCH_V2_ARCHETYPES:
        valid = ", ".join(sorted(BENCH_V2_ARCHETYPES))
        raise ValueError(f"Unknown Bench V2 archetype {name!r}; expected one of: {valid}")
    return BENCH_V2_ARCHETYPES[name]


def _default_harness_corpus_path() -> Path | None:
    here = Path(__file__).resolve()
    for anc in (here, *here.parents):
        for rel in (
            ("infer_rsi", "data", "agent_harness_prefixes.json"),
            ("data", "agent_harness_prefixes.json"),
        ):
            cand = anc.joinpath(*rel)
            if cand.is_file():
                return cand
    return None


def load_agent_harness_prefixes(corpus_path: Path | None = None) -> dict[str, dict[str, Any]]:
    """Load official permissive open-source (Apache-2.0/MIT) Agent Harness system prompts."""
    p = corpus_path or _default_harness_corpus_path()
    if p is None or not p.is_file():
        return {}
    raw = json.loads(p.read_text(encoding="utf-8"))
    return dict(raw.get("harnesses") or {})


def list_agent_harnesses(corpus_path: Path | None = None) -> list[dict[str, Any]]:
    """Return license & provenance summary of all loaded open-source Agent Harnesses."""
    out: list[dict[str, Any]] = []
    for key, item in sorted(load_agent_harness_prefixes(corpus_path).items()):
        out.append({
            "harness": key,
            "repo": item.get("repo"),
            "license": item.get("license"),
            "words": item.get("words"),
            "chars": item.get("chars"),
            "sha256": item.get("sha256"),
        })
    return out


def _compose_harness_words(
    harnesses: dict[str, dict[str, Any]],
    harness_name: str,
    target_words: int,
    *,
    offset: int = 0,
) -> tuple[str, list[str]]:
    """Slice authentic open-source Agent Harness words to exact length without synthetic filler."""
    if not harnesses or target_words <= 0:
        return "", []
    if harness_name == "multi_harness":
        ordered = sorted(harnesses.keys())
        pool = " ".join(str(harnesses[k].get("text", "")) for k in ordered).split()
        used = ordered
    else:
        if harness_name not in harnesses:
            valid = ", ".join(["multi_harness", *sorted(harnesses.keys())])
            raise ValueError(f"Unknown Agent Harness {harness_name!r}; expected one of: {valid}")
        pool = str(harnesses[harness_name].get("text", "")).split()
        used = [harness_name]
    if not pool:
        return "", used
    n = len(pool)
    start = offset % n
    words: list[str] = []
    idx = start
    while len(words) < target_words:
        take = min(target_words - len(words), n - idx)
        words.extend(pool[idx : idx + take])
        idx = 0
    return " ".join(words), used


def build_controlled_apc_prompts(
    archetype_name: str,
    count: int,
    *,
    run_salt: str = "v2",
    seed_count: int = 8,
    prefix_source: str = "agent_harness",
    harness_name: str = "multi_harness",
    corpus_path: Path | None = None,
) -> dict[str, Any]:
    """Generate deterministic prompts matching an archetype's exact target_apc_hit ratio.

    ``prefix_source='agent_harness'`` (default) uses verbatim Apache-2.0/MIT official Agent
    Harness system prompts (Codex CLI, Gemini CLI, Cline, Aider, SWE-agent) for realistic
    MoE expert routing and customer/paper credibility; ``prefix_source='synthetic'`` provides
    an explicit A/B control baseline.
    """
    spec = get_bench_v2_archetype(archetype_name)
    if count <= 0:
        raise ValueError("count must be >= 1")
    if prefix_source not in ("agent_harness", "synthetic"):
        raise ValueError(f"Unsupported prefix_source {prefix_source!r}; use 'agent_harness' or 'synthetic'")
    r = max(0.0, min(1.0, float(spec.target_apc_hit)))
    shared_w = int(round(spec.prompt_words * r))
    tail_w = max(0, spec.prompt_words - shared_w)

    harnesses = load_agent_harness_prefixes(corpus_path) if prefix_source == "agent_harness" else {}
    effective_source = "agent_harness" if harnesses else "synthetic"
    used_harnesses: list[str] = []
    if shared_w > 0:
        if effective_source == "agent_harness":
            body, used_harnesses = _compose_harness_words(harnesses, harness_name, shared_w)
            shared_prefix = f"[SYSTEM_HARNESS:{harness_name}:{run_salt}]\n{body}"
        else:
            shared_prefix = (
                f"SHARED_{archetype_name}_{run_salt}: "
                + " ".join(f"ctx_{run_salt}_{k}_tok" for k in range(shared_w))
            )
    else:
        shared_prefix = ""

    seed_prompts = (
        [f"{shared_prefix}\nWarmup seed {i}: acknowledge." for i in range(max(0, seed_count))]
        if shared_w > 0
        else []
    )
    eval_prompts: list[str] = []
    for i in range(count):
        base_q = DIVERSE_SHORT_PROMPTS[i % len(DIVERSE_SHORT_PROMPTS)]
        if shared_w == 0 and spec.prompt_words <= 64:
            eval_prompts.append(f"[{run_salt}_req_{i}] {base_q}")
        elif shared_w == 0:
            if effective_source == "agent_harness":
                uniq, h_used = _compose_harness_words(harnesses, harness_name, tail_w, offset=(i + 1) * 97)
                if not used_harnesses:
                    used_harnesses = h_used
                eval_prompts.append(f"[COLD_SESSION_{run_salt}_{i}]\n{uniq}\nTask: {base_q}")
            else:
                uniq = " ".join(f"cold_{run_salt}_{i}_{k}" for k in range(tail_w))
                eval_prompts.append(f"UNIQUE_{run_salt}_{i}: {uniq}\nTask: {base_q}")
        elif tail_w == 0:
            eval_prompts.append(f"{shared_prefix}\nTask {i}: {base_q}")
        else:
            if effective_source == "agent_harness":
                tail, _ = _compose_harness_words(harnesses, harness_name, tail_w, offset=shared_w + (i + 1) * 73)
                eval_prompts.append(f"{shared_prefix}\n[TURN_CONTEXT_{i}]\n{tail}\nTask: {base_q}")
            else:
                tail = " ".join(f"tail_{run_salt}_{i}_{k}" for k in range(tail_w))
                eval_prompts.append(f"{shared_prefix} UNIQUE_TAIL_{i}: {tail}\nTask: {base_q}")
    digest = hashlib.sha256("\n".join(eval_prompts).encode("utf-8")).hexdigest()
    return {
        "archetype": spec.name,
        "prefix_source": effective_source,
        "harness_name": harness_name if effective_source == "agent_harness" else None,
        "used_harnesses": used_harnesses,
        "harness_licenses": {k: harnesses[k].get("license") for k in used_harnesses} if harnesses else {},
        "target_apc_hit": r,
        "shared_words": shared_w,
        "unique_tail_words": tail_w,
        "seed_prompts": seed_prompts,
        "eval_prompts": eval_prompts,
        "dataset_sha256": digest,
    }


def compute_oracle_prefix_ceiling(
    token_sequences: list[list[int]] | list[str],
    *,
    block_size: int = 640,
    single_die_kv_tokens: int = 988_000,
    pool_dies: int = 4,
    warmup_count: int = 0,
) -> dict[str, Any]:
    """Compute intrinsic dataset Oracle Prefix-Cache Ceiling r_oracle(B) and working-set pressure.

    Accepts either pre-tokenized ``list[list[int]]`` or raw ``list[str]`` (whitespace-split fallback
    for zero-dependency offline estimates). Under an infinite-capacity global block trie aligned to
    ``block_size`` tokens, every full block whose prefix chain appeared in an earlier request is an
    Oracle hit. When ``warmup_count > 0``, also computes ``r_oracle_steady`` exclusively over
    post-warmup requests (indices >= warmup_count) for exact apples-to-apples steady-window capture
    efficiency without conflating cold-ramp and steady-state windows.
    """
    if block_size <= 0:
        raise ValueError("block_size must be >= 1")
    seqs: list[list[Any]] = [
        s.split() if isinstance(s, str) else list(s) for s in token_sequences
    ]
    seen_chains: set[bytes] = set()
    total_tokens = 0
    oracle_hit_tokens = 0
    steady_total_tokens = 0
    steady_hit_tokens = 0
    unique_blocks = 0
    for idx, seq in enumerate(seqs):
        in_steady = idx >= warmup_count
        total_tokens += len(seq)
        if in_steady:
            steady_total_tokens += len(seq)
        n_full = len(seq) // block_size
        chain_hash = b""
        still_matching = True
        for bi in range(n_full):
            blk = seq[bi * block_size : (bi + 1) * block_size]
            blk_bytes = "|".join(str(x) for x in blk).encode("utf-8")
            chain_hash = hashlib.sha256(chain_hash + b":" + blk_bytes).digest()
            if still_matching and chain_hash in seen_chains:
                oracle_hit_tokens += block_size
                if in_steady:
                    steady_hit_tokens += block_size
            else:
                still_matching = False
                if chain_hash not in seen_chains:
                    seen_chains.add(chain_hash)
                    unique_blocks += 1
    r_oracle = (oracle_hit_tokens / total_tokens) if total_tokens > 0 else 0.0
    r_oracle_steady = (steady_hit_tokens / steady_total_tokens) if steady_total_tokens > 0 else r_oracle
    working_set_tokens = unique_blocks * block_size
    die_ratio = (working_set_tokens / single_die_kv_tokens) if single_die_kv_tokens > 0 else 0.0
    agg_cap = single_die_kv_tokens * max(1, pool_dies)
    in_lru_cliff = working_set_tokens > single_die_kv_tokens and working_set_tokens < agg_cap
    return {
        "num_requests": len(seqs),
        "warmup_count": warmup_count,
        "block_size": block_size,
        "total_input_tokens": total_tokens,
        "oracle_hit_tokens": oracle_hit_tokens,
        "r_oracle": round(r_oracle, 4),
        "r_oracle_pct": round(r_oracle * 100.0, 2),
        "steady_input_tokens": steady_total_tokens,
        "steady_oracle_hit_tokens": steady_hit_tokens,
        "r_oracle_steady": round(r_oracle_steady, 4),
        "r_oracle_steady_pct": round(r_oracle_steady * 100.0, 2),
        "unique_blocks": unique_blocks,
        "working_set_tokens": working_set_tokens,
        "working_set_to_die_ratio": round(die_ratio, 3),
        "multi_tenant_lru_cliff_regime": in_lru_cliff,
    }


def evaluate_cache_capture_efficiency(
    r_oracle: float,
    measured_p_apc: float,
    measured_d_apc: float | None = None,
) -> dict[str, Any]:
    """Compute Prefill/Decode Cache Capture Efficiency eta = r_actual / r_oracle."""
    if r_oracle <= 0.0:
        return {
            "r_oracle": 0.0,
            "measured_p_apc": round(measured_p_apc, 4),
            "measured_d_apc": round(measured_d_apc, 4) if measured_d_apc is not None else None,
            "eta_p": None,
            "eta_d": None,
        }
    eta_p = min(1.0, max(0.0, measured_p_apc / r_oracle))
    eta_d = (
        min(1.0, max(0.0, measured_d_apc / r_oracle))
        if measured_d_apc is not None
        else None
    )
    return {
        "r_oracle": round(r_oracle, 4),
        "measured_p_apc": round(measured_p_apc, 4),
        "measured_d_apc": round(measured_d_apc, 4) if measured_d_apc is not None else None,
        "eta_p": round(eta_p, 4),
        "eta_p_pct": round(eta_p * 100.0, 2),
        "eta_d": round(eta_d, 4) if eta_d is not None else None,
        "eta_d_pct": round(eta_d * 100.0, 2) if eta_d is not None else None,
    }


def audit_apc_drift(
    target_apc_hit: float,
    measured_apc_hit: float,
    *,
    tolerance: float = 0.08,
) -> CheckFinding:
    """Detect prefix-cache sequential-warmup or eviction confound."""
    drift = abs(float(measured_apc_hit) - float(target_apc_hit))
    if drift > tolerance:
        return CheckFinding(
            code="BENCH_V2_APC_CONFOUND_DETECTED",
            severity=Severity.ERROR,
            title="Controlled APC hit rate drifted beyond tolerance",
            message=(
                f"measured_apc_hit={measured_apc_hit:.3f} deviates from target={target_apc_hit:.3f} "
                f"by {drift:.3f} (> {tolerance:.3f}); sequential warmup or KV eviction confounded this arm."
            ),
            evidence={"target_apc_hit": target_apc_hit, "measured_apc_hit": measured_apc_hit, "drift": round(drift, 4)},
            remediation="Use unique per-arm salts for cold arms or seed all prefill instances before timed high-APC arms.",
        )
    return CheckFinding(
        code="BENCH_V2_APC_CONTROLLED_OK",
        severity=Severity.OK,
        title="Controlled APC hit rate verified",
        message=f"measured_apc_hit={measured_apc_hit:.3f} matches target={target_apc_hit:.3f} (drift={drift:.3f}).",
        evidence={"target_apc_hit": target_apc_hit, "measured_apc_hit": measured_apc_hit, "drift": round(drift, 4)},
    )


_NPU_POWER_RE = re.compile(r"^\|\s*(\d+)\s+Ascend\S*\s*\|\s*\S+\s*\|\s*([0-9]+(?:\.[0-9]+)?)\s+")


def parse_npu_smi_package_power(text: str, target_npus: set[int] | None = None) -> dict[int, float]:
    """Parse per-NPU package wattage (W) from `npu-smi info` output (tolerates Health=Alarm rows)."""
    watts: dict[int, float] = {}
    for line in text.splitlines():
        m = _NPU_POWER_RE.match(line)
        if not m:
            continue
        nid = int(m.group(1))
        if target_npus is not None and nid not in target_npus:
            continue
        if nid not in watts:
            watts[nid] = float(m.group(2))
    return watts


def summarize_power_telemetry(
    samples: list[dict[int, float]],
    tok_s: float,
    *,
    prefill_npus: tuple[int, ...] = (),
    decode_npus: tuple[int, ...] = (),
) -> dict[str, Any]:
    """Compute tok/MW, J/tok, and Prefill-vs-Decode pool power asymmetry from package wattage samples."""
    valid = [s for s in samples if s]
    if not valid:
        return {"power_samples": 0, "avg_power_w": None, "peak_power_w": None, "tok_per_mw": None, "j_per_tok": None}
    totals = [sum(s.values()) for s in valid]
    avg_w = sum(totals) / len(totals)
    peak_w = max(totals)
    prefill_w = (
        round(sum(sum(s.get(n, 0.0) for n in prefill_npus) for s in valid) / len(valid), 1) if prefill_npus else None
    )
    decode_w = (
        round(sum(sum(s.get(n, 0.0) for n in decode_npus) for s in valid) / len(valid), 1) if decode_npus else None
    )
    return {
        "power_samples": len(valid),
        "avg_power_w": round(avg_w, 1),
        "peak_power_w": round(peak_w, 1),
        "prefill_pool_w": prefill_w,
        "decode_pool_w": decode_w,
        "tok_per_mw": round(tok_s * 1e6 / avg_w, 0) if avg_w > 0 else None,
        "j_per_tok": round(avg_w / tok_s, 4) if tok_s > 0 else None,
    }


def _pctl(values: list[int], q: float) -> int | None:
    if not values:
        return None
    s = sorted(values)
    return s[min(len(s) - 1, max(0, math.ceil(q * len(s)) - 1))]


def summarize_thinking_outputs(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate thinking-mode telemetry (unclosed <think>, length truncation, reasoning length)."""
    n = len(records)
    if n == 0:
        return {"total": 0, "unclosed_think_count": 0, "length_truncated_count": 0, "truncation_rate": 0.0}
    unclosed = 0
    truncated = 0
    comp_tokens: list[int] = []
    reason_chars: list[int] = []
    for r in records:
        txt = str(r.get("raw_text") or r.get("text") or "")
        if "<think>" in txt and "</think>" not in txt:
            unclosed += 1
        if str(r.get("finish_reason") or "").lower() == "length":
            truncated += 1
        if r.get("completion_tokens") is not None:
            comp_tokens.append(int(r["completion_tokens"]))
        if "<think>" in txt and "</think>" in txt:
            reason_chars.append(len(txt.split("<think>", 1)[1].split("</think>", 1)[0]))
        elif r.get("reasoning_chars") is not None:
            reason_chars.append(int(r["reasoning_chars"]))
    return {
        "total": n,
        "unclosed_think_count": unclosed,
        "length_truncated_count": truncated,
        "truncation_rate": round(truncated / n, 4),
        "p50_completion_tokens": _pctl(comp_tokens, 0.50),
        "p95_completion_tokens": _pctl(comp_tokens, 0.95),
        "max_completion_tokens": max(comp_tokens) if comp_tokens else None,
        "avg_reasoning_chars": round(sum(reason_chars) / len(reason_chars), 1) if reason_chars else 0.0,
    }


def build_bench_v2_plan(
    archetype_name: str,
    *,
    total_dies: int = 8,
    host_profile: str = "320vcpu_a3_910c",
    model_profile: str = "qwen4-35b-a3b",
) -> ReportEnvelope:
    """Build a Model-to-Workload-checked Bench V2 execution plan coupled with State-Asymmetric topology."""
    spec = get_bench_v2_archetype(archetype_name)
    topo = recommend_state_asymmetric_topology(
        total_dies=total_dies,
        apc_hit_rate=spec.target_apc_hit,
        context_tokens=max(1024, spec.prompt_words * 10),
    )
    findings: list[CheckFinding] = []
    if model_profile in spec.non_target_models:
        findings.append(
            CheckFinding(
                code="BENCH_V2_MODEL_WORKLOAD_MISMATCH",
                severity=Severity.WARN,
                title="Model-to-Workload fit warning",
                message=(
                    f"Archetype {spec.name!r} targets {spec.recommended_models}, not {model_profile!r}; "
                    "avoid presenting this workload as a primary commercial positioning for this model."
                ),
                evidence={"model_profile": model_profile, "recommended_models": list(spec.recommended_models)},
            )
        )
    findings.append(
        CheckFinding(
            code="BENCH_V2_PLAN_READY",
            severity=Severity.OK,
            title=f"Bench V2 plan: {spec.name} on {topo.topology_label}",
            message=(
                f"archetype={spec.name} target_apc={spec.target_apc_hit:.0%} max_tokens={spec.max_tokens} "
                f"thinking={spec.enable_thinking} -> topology={topo.topology_label} (MBT={topo.recommended_mbt})"
            ),
            evidence={"archetype": spec.to_dict(), "topology": topo.to_dict()},
        )
    )
    return ReportEnvelope.from_findings(
        domain="bench",
        action="v2_plan",
        findings=findings,
        profile=model_profile,
        host_profile=host_profile,
        data={
            "bench_schema_version": BENCH_V2_SCHEMA_VERSION,
            "archetype": spec.to_dict(),
            "topology": topo.to_dict(),
        },
    )
