# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Draft architecture co-design, RoPE-safe config synthesizer, and KV budget studio."""

from __future__ import annotations

import copy
import math
from typing import Any

from ascend_vllm.devtools.core.profiles import ModelProfile
from ascend_vllm.devtools.spec.schema import DraftBillRow, DraftKVBudget, DraftVariantSpec

_DTYPE_BYTES = {"bfloat16": 2, "float16": 2, "bf16": 2, "fp16": 2, "int8": 1, "c8": 1}


def compute_safe_partial_rotary_factor(head_dim: int, mrope_section: tuple[int, ...]) -> float:
    """Compute partial_rotary_factor satisfying sum(mrope_section) == rotary_dim // 2."""
    if head_dim <= 0 or head_dim % 2 != 0:
        raise ValueError(f"head_dim must be a positive even integer, got {head_dim}")
    rotary_dim = 2 * sum(int(x) for x in mrope_section)
    if rotary_dim <= 0 or rotary_dim > head_dim:
        raise ValueError(
            f"mrope_section {mrope_section} requires rotary_dim={rotary_dim} which exceeds head_dim={head_dim}"
        )
    return rotary_dim / float(head_dim)


def build_draft_variant_config(
    base_config: dict[str, Any],
    variant: DraftVariantSpec,
    *,
    mrope_section: tuple[int, ...] = (11, 11, 10),
) -> dict[str, Any]:
    """Synthesize a validated HuggingFace draft config.json for dummy sweeps or training."""
    if variant.num_layers <= 0:
        raise ValueError("variant.num_layers must be positive")
    if variant.num_attention_heads % variant.num_kv_heads != 0:
        raise ValueError("num_attention_heads must be divisible by num_kv_heads")
    full_set = sorted(set(int(i) for i in variant.full_attention_layer_ids))
    if any(i < 0 or i >= variant.num_layers for i in full_set):
        raise ValueError(f"full_attention_layer_ids {full_set} out of range for {variant.num_layers} layers")

    cfg = copy.deepcopy(base_config)
    dcfg = dict(cfg.get("dflash_config") or {})
    rot_section = tuple((cfg.get("rope_scaling") or {}).get("mrope_section") or mrope_section)
    safe_prf = compute_safe_partial_rotary_factor(variant.head_dim, rot_section)
    prf = float(variant.partial_rotary_factor) if variant.partial_rotary_factor is not None else safe_prf
    if int(round(variant.head_dim * prf)) // 2 != sum(rot_section):
        raise ValueError(
            f"Invalid partial_rotary_factor={prf} for head_dim={variant.head_dim} and mrope_section={rot_section}; "
            f"expected {safe_prf:.4f}"
        )

    layer_types = [
        "full_attention" if idx in full_set else "sliding_attention" for idx in range(variant.num_layers)
    ]
    cfg["num_hidden_layers"] = variant.num_layers
    cfg["num_attention_heads"] = variant.num_attention_heads
    cfg["num_key_value_heads"] = variant.num_kv_heads
    cfg["head_dim"] = variant.head_dim
    cfg["partial_rotary_factor"] = prf
    cfg["rotary_percent"] = prf
    cfg["layer_types"] = layer_types
    cfg["max_window_layers"] = variant.num_layers - len(full_set)
    cfg["sliding_window"] = variant.swa_window_size + 1
    cfg["use_sliding_window"] = len(full_set) < variant.num_layers
    if variant.intermediate_size is not None:
        cfg["intermediate_size"] = int(variant.intermediate_size)

    dcfg["swa_window_size"] = variant.swa_window_size
    dcfg["full_attention_layer_ids"] = full_set
    dcfg["hc_count"] = variant.hc_count
    dcfg["use_hc"] = variant.hc_count > 1
    dcfg["partial_rotary_factor"] = prf
    dcfg["rotary_percent"] = prf
    cfg["hc_count"] = variant.hc_count
    cfg["dflash_config"] = dcfg
    return cfg


def estimate_draft_kv_budget(
    profile: ModelProfile,
    *,
    label: str,
    num_draft_layers: int,
    full_attention_layers: int,
    num_kv_heads: int | None = None,
    head_dim: int | None = None,
    kv_dtype: str = "bfloat16",
    real_page_kv: bool = True,
    available_kv_gib: float = 23.5,
    max_model_len: int = 65536,
) -> DraftKVBudget:
    """Analytically project pool block size, blocks, and 64K/128K concurrency."""
    dtype_key = kv_dtype.strip().lower()
    if dtype_key not in _DTYPE_BYTES:
        raise ValueError(f"Unsupported kv_dtype {kv_dtype!r}; expected one of {sorted(_DTYPE_BYTES)}")
    elem_bytes = _DTYPE_BYTES[dtype_key]
    nkv = int(num_kv_heads or profile.default_draft_num_kv_heads)
    hdim = int(head_dim or profile.default_draft_head_dim)
    swa_layers = max(0, num_draft_layers - full_attention_layers)
    # Per-layer bytes for one logical block (block_size tokens for K and V).
    raw_full_layer_bytes = 2 * profile.default_block_size * nkv * hdim * elem_bytes
    raw_swa_page_bytes = 2 * profile.kernel_page_size * nkv * hdim * elem_bytes
    if real_page_kv:
        draft_bytes = full_attention_layers * raw_full_layer_bytes + swa_layers * raw_swa_page_bytes
    else:
        draft_bytes = num_draft_layers * profile.target_shared_page_bytes

    base_pool = profile.target_shared_slots * profile.target_shared_page_bytes + profile.target_ple_bytes_per_block
    pool_bytes = base_pool + draft_bytes
    avail_bytes = int(available_kv_gib * (1024**3))
    est_blocks = max(1, avail_bytes // pool_bytes)

    # Target uses 6 groups (~66 blks/req at 64K); each extra full-attn or SWA draft group adds blocks.
    qsa_blks = math.ceil(max_model_len / profile.default_block_size)
    base_req_blks = qsa_blks + 9  # 1 PLE + 4 GDN + lookahead/padding
    extra_groups = (1 if swa_layers > 0 else 0) + (1 if full_attention_layers > 0 else 0)
    req_blks = base_req_blks + extra_groups * qsa_blks
    est_conc = est_blocks / float(req_blks)
    return DraftKVBudget(
        label=label,
        kv_dtype=dtype_key,
        real_page_kv=real_page_kv,
        num_draft_layers=num_draft_layers,
        full_attention_layers=full_attention_layers,
        draft_bytes_per_block=draft_bytes,
        pool_bytes_per_block=pool_bytes,
        est_pool_blocks=est_blocks,
        kv_groups=6 + extra_groups,
        est_max_concurrency=round(est_conc, 2),
        est_kv_tokens=int(est_conc * max_model_len),
    )


def analyze_draft_bill(
    rows: list[DraftBillRow],
    *,
    baseline_name: str = "mtp1_base",
    sota_al: float = 1.76,
    target_al: float = 2.65,
) -> dict[str, Any]:
    """Turn silicon sweep rows into a ranked AL* break-even & Pareto bill."""
    by_name = {r.name: r for r in rows}
    if baseline_name not in by_name:
        raise KeyError(f"Baseline {baseline_name!r} not found in rows: {sorted(by_name)}")
    base = by_name[baseline_name]
    analyzed: list[dict[str, Any]] = []
    for row in rows:
        shared_c = sorted(set(base.step_ms_by_c) & set(row.step_ms_by_c))
        al_star: dict[int, float] = {}
        gain_at_target: dict[int, float] = {}
        for c in shared_c:
            b_ms = float(base.step_ms_by_c[c])
            r_ms = float(row.step_ms_by_c[c])
            req_al = sota_al * (r_ms / b_ms)
            al_star[c] = round(req_al, 3)
            gain_at_target[c] = round(((target_al / req_al) - 1.0) * 100.0, 2)
        avg_al_star = round(sum(al_star.values()) / len(al_star), 3) if al_star else 0.0
        analyzed.append(
            {
                "name": row.name,
                "k": row.k,
                "is_baseline": row.name == baseline_name,
                "step_ms_by_c": row.step_ms_by_c,
                "al_star_by_c": al_star,
                "avg_al_star": avg_al_star,
                "projected_gain_pct_at_target_al": gain_at_target,
                "kv_tokens": row.kv_tokens,
                "pool_mb_per_block": row.pool_mb_per_block,
                "notes": row.notes,
            }
        )
    candidates = [r for r in analyzed if not r["is_baseline"]]
    candidates.sort(key=lambda r: (r["avg_al_star"], -(r["kv_tokens"] or 0)))
    return {
        "baseline": baseline_name,
        "sota_al": sota_al,
        "target_al": target_al,
        "ranked_candidates": candidates,
        "all_rows": analyzed,
    }
