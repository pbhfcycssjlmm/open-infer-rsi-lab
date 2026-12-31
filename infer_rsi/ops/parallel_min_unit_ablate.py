#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Official Registered Ops Tool (`parallel_min_unit_ablate`): HBM-aware multi-arm ablator.

Computes the minimum viable instance slice `U = min_unit_dies` from model config/size,
per-die HBM capacity, and minimum KV headroom (never hardcoding 1 die), then derives
parallel arm count `K = floor(N_idle / U)`:
  * `K >= 2`: allocates disjoint device slices, cpuset core ranges, ports, and logs.
  * `K == 1`: degrades cleanly to 60s Fail-Fast serial screening (never forces OOM split).
  * `N_idle < U`: fails closed with `INSUFFICIENT_HBM_DIES`.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import json
import math
import os
from pathlib import Path
from typing import Any

BYTES_PER_PARAM_BY_QUANT: dict[str, float] = {
    "fp4": 0.55,
    "w4a8": 0.55,
    "int4": 0.55,
    "awq": 0.55,
    "gptq": 0.55,
    "fp8": 1.05,
    "w8a8": 1.05,
    "int8": 1.05,
    "bf16": 2.05,
    "fp16": 2.05,
    "fp32": 4.05,
}

_GIB = float(1024 ** 3)


@dataclass(frozen=True)
class UnitSizingResult:
    weight_gib: float
    kv_min_gib: float
    die_hbm_gib: float
    usable_hbm_per_die_gib: float
    min_unit_dies: int
    idle_dies: int
    parallel_arms: int
    execution_mode: str
    reason: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def estimate_params_b_from_config(config_path: str | Path) -> tuple[float, str]:
    """Estimate total model parameters (in billions) and inferred quantization from config.json."""
    cfg = json.loads(Path(config_path).read_text(encoding="utf-8"))
    if "num_parameters_b" in cfg:
        params_b = float(cfg["num_parameters_b"])
    else:
        layers = int(cfg.get("num_hidden_layers", 32))
        hidden = int(cfg.get("hidden_size", 4096))
        vocab = int(cfg.get("vocab_size", 151936))
        inter = int(cfg.get("intermediate_size", hidden * 4))
        n_experts = int(cfg.get("num_experts", cfg.get("num_routed_experts", 0)) or 0)
        moe_inter = int(cfg.get("moe_intermediate_size", inter))
        n_heads = int(cfg.get("num_attention_heads", 32))
        n_kv = int(cfg.get("num_key_value_heads", n_heads))
        head_dim = int(cfg.get("head_dim", hidden // max(1, n_heads)))

        # Embedding + LM head
        embed_params = 2 * vocab * hidden
        # Attention projections per layer: Q + K + V + O
        q_dim = n_heads * head_dim
        kv_dim = n_kv * head_dim
        attn_per_layer = hidden * q_dim + 2 * hidden * kv_dim + q_dim * hidden
        # MLP / MoE per layer (SwiGLU = 3 matrices)
        if n_experts > 1:
            shared_inter = int(cfg.get("shared_expert_intermediate_size", moe_inter))
            mlp_per_layer = 3 * hidden * moe_inter * n_experts + 3 * hidden * shared_inter + hidden * n_experts
        else:
            mlp_per_layer = 3 * hidden * inter
        total_params = embed_params + layers * (attn_per_layer + mlp_per_layer)
        params_b = total_params / 1e9

    qcfg = cfg.get("quantization_config") or {}
    qmethod = str(qcfg.get("quant_method", cfg.get("quantization", ""))).lower()
    bits = int(qcfg.get("bits", 0) or 0)
    if bits == 4 or any(k in qmethod for k in ("w4", "int4", "fp4", "awq", "gptq")):
        quant = "w4a8"
    elif bits == 8 or any(k in qmethod for k in ("w8", "fp8", "int8")):
        quant = "w8a8"
    else:
        dtype = str(cfg.get("torch_dtype", "bfloat16")).lower()
        quant = "fp32" if "32" in dtype else "bf16"
    return round(params_b, 3), quant


def _next_valid_tp(raw_dies: int) -> int:
    if raw_dies <= 1:
        return 1
    p = 1
    while p < raw_dies:
        p *= 2
    return p


def compute_min_unit_sizing(
    *,
    idle_dies: int,
    die_hbm_gib: float = 64.0,
    kv_min_gib: float = 12.0,
    weight_gib: float | None = None,
    model_params_b: float | None = None,
    quantization: str = "bf16",
    model_config: str | Path | None = None,
    gpu_mem_util: float = 0.90,
    runtime_overhead_gib: float = 4.0,
) -> UnitSizingResult:
    """Compute minimum viable dies `U` and parallel arm count `K = floor(N_idle / U)`."""
    if weight_gib is None:
        q = quantization.lower().strip()
        if model_config is not None:
            params_b, inferred_q = estimate_params_b_from_config(model_config)
            if not quantization or quantization == "auto":
                q = inferred_q
        elif model_params_b is not None:
            params_b = float(model_params_b)
        else:
            raise ValueError("Provide one of --weight-gib, --model-params-b, or --model-config")
        bpp = BYTES_PER_PARAM_BY_QUANT.get(q, 2.05)
        weight_gib = round((params_b * 1e9 * bpp) / _GIB, 2)
    else:
        weight_gib = round(float(weight_gib), 2)

    usable = max(1.0, float(die_hbm_gib) * float(gpu_mem_util) - float(runtime_overhead_gib))
    raw_dies = max(1, math.ceil((weight_gib + float(kv_min_gib)) / usable))
    u_dies = _next_valid_tp(raw_dies)
    n_idle = max(0, int(idle_dies))
    k_arms = n_idle // u_dies

    if k_arms <= 0:
        mode = "insufficient_dies"
        reason = f"Need at least U={u_dies} dies (weight={weight_gib}GiB + kv>={kv_min_gib}GiB), only N_idle={n_idle} available."
    elif k_arms == 1:
        mode = "serial_fail_fast_60s"
        reason = f"K=floor({n_idle}/{u_dies})=1: degrade cleanly to 60s Fail-Fast serial screening (no forced OOM split)."
    else:
        mode = "parallel_multi_arm"
        reason = f"K=floor({n_idle}/{u_dies})={k_arms} concurrent arms with disjoint devices, cpusets, and ports."

    return UnitSizingResult(
        weight_gib=weight_gib,
        kv_min_gib=float(kv_min_gib),
        die_hbm_gib=float(die_hbm_gib),
        usable_hbm_per_die_gib=round(usable, 2),
        min_unit_dies=u_dies,
        idle_dies=n_idle,
        parallel_arms=k_arms,
        execution_mode=mode,
        reason=reason,
    )


def build_parallel_ablation_plan(
    arms: list[dict[str, Any]],
    *,
    idle_die_ids: list[int],
    sizing: UnitSizingResult,
    total_cpus: int = 192,
    base_port: int = 19000,
    port_stride: int = 10,
    log_dir: str = "ablation_logs",
    fail_fast_s: int = 60,
) -> dict[str, Any]:
    """Allocate non-overlapping device slices, cpusets, ports, and logs for each ablation arm."""
    if not arms:
        raise ValueError("arms list must be non-empty")
    if sizing.parallel_arms <= 0:
        return {
            "ok": False,
            "verdict": "INSUFFICIENT_HBM_DIES",
            "sizing": sizing.to_dict(),
            "waves": [],
            "slots": [],
        }

    u = sizing.min_unit_dies
    k = min(sizing.parallel_arms, len(arms))
    sorted_dies = list(idle_die_ids[: sizing.parallel_arms * u])
    cpus_per_slot = max(1, int(total_cpus) // max(1, k))

    slot_templates: list[dict[str, Any]] = []
    for s_idx in range(k):
        dev_slice = sorted_dies[s_idx * u : (s_idx + 1) * u]
        cpu_lo = s_idx * cpus_per_slot
        cpu_hi = min(int(total_cpus) - 1, (s_idx + 1) * cpus_per_slot - 1)
        slot_templates.append({
            "slot_id": s_idx,
            "device_ids": dev_slice,
            "ascend_rt_visible_devices": ",".join(str(d) for d in dev_slice),
            "cpuset": f"{cpu_lo}-{cpu_hi}",
            "port": int(base_port) + s_idx * int(port_stride),
        })

    waves: list[list[dict[str, Any]]] = []
    all_assigned: list[dict[str, Any]] = []
    for w_start in range(0, len(arms), k):
        wave_arms = arms[w_start : w_start + k]
        wave_entries: list[dict[str, Any]] = []
        for idx, arm in enumerate(wave_arms):
            tpl = slot_templates[idx]
            arm_id = str(arm.get("arm_id") or f"arm_{w_start + idx}")
            entry = {
                "wave": len(waves) + 1,
                "arm_id": arm_id,
                "slot_id": tpl["slot_id"],
                "device_ids": tpl["device_ids"],
                "ascend_rt_visible_devices": tpl["ascend_rt_visible_devices"],
                "cpuset": tpl["cpuset"],
                "port": tpl["port"],
                "log_path": f"{log_dir}/{arm_id}.log",
                "out_json": f"{log_dir}/{arm_id}_probe.json",
                "fail_fast_s": int(fail_fast_s),
                "extra_env": dict(arm.get("extra_env") or {}),
                "extra_args": list(arm.get("extra_args") or []),
            }
            wave_entries.append(entry)
            all_assigned.append(entry)
        waves.append(wave_entries)

    return {
        "ok": True,
        "verdict": "PLAN_READY",
        "execution_mode": sizing.execution_mode,
        "sizing": sizing.to_dict(),
        "concurrent_slots": k,
        "num_waves": len(waves),
        "waves": waves,
        "slots": all_assigned,
    }


def rank_ablation_probes(
    results: list[dict[str, Any]],
    *,
    baseline_arm_id: str = "",
) -> dict[str, Any]:
    """Rank short-probe arm outputs by SLA compliance, goodput QPS, and tail latency."""
    if not results:
        return {"ok": False, "ranked": [], "winner": None}
    base_qps = 0.0
    if baseline_arm_id:
        for r in results:
            if r.get("arm_id") == baseline_arm_id:
                base_qps = float(r.get("effective_goodput_qps", 0.0))
                break
    if base_qps <= 0.0:
        base_qps = float(results[0].get("effective_goodput_qps", 0.0))

    scored: list[dict[str, Any]] = []
    for r in results:
        ok = bool(r.get("ok", True)) and int(r.get("errors", 0)) == 0
        sla = float(r.get("sla_pass_rate", 0.0))
        qps = float(r.get("effective_goodput_qps", 0.0))
        ttft = float(r.get("ttft_p95_ms", 1e9))
        tpot = float(r.get("tpot_p95_ms", 1e9))
        speedup = round(qps / base_qps, 4) if base_qps > 0 else 0.0
        scored.append({
            "arm_id": str(r.get("arm_id", "unknown")),
            "ok": ok,
            "sla_pass_rate": sla,
            "effective_goodput_qps": qps,
            "ttft_p95_ms": ttft,
            "tpot_p95_ms": tpot,
            "speedup_vs_base": speedup,
            "_sort_key": (1 if ok else 0, round(sla, 4), round(qps, 4), -ttft, -tpot),
        })
    scored.sort(key=lambda x: x["_sort_key"], reverse=True)
    for rank, item in enumerate(scored, start=1):
        item["rank"] = rank
        del item["_sort_key"]
    return {
        "ok": True,
        "baseline_qps": base_qps,
        "winner": scored[0] if scored else None,
        "ranked": scored,
    }


def _main_impl(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="HBM-aware minimum-unit parallel multi-arm ablator.")
    ap.add_argument("--model-config", default="", help="Path to model config.json")
    ap.add_argument("--model-params-b", type=float, default=0.0, help="Total model parameters in billions")
    ap.add_argument("--weight-gib", type=float, default=0.0, help="Explicit weight size in GiB")
    ap.add_argument("--quantization", default="auto", help="Quantization (w4a8, w8a8, fp8, bf16, auto)")
    ap.add_argument("--die-hbm-gib", type=float, default=64.0, help="Per-die HBM capacity in GiB (default 64)")
    ap.add_argument("--kv-min-gib", type=float, default=12.0, help="Minimum KV cache headroom GiB per unit")
    ap.add_argument("--idle-dies", required=True, help="Comma-separated idle die IDs (e.g. 0,1,2,3,4,5,6,7)")
    ap.add_argument("--arms", default="base,cand_a,cand_b", help="Comma-separated arm IDs or JSON file path")
    ap.add_argument("--total-cpus", type=int, default=192)
    ap.add_argument("--base-port", type=int, default=19000)
    ap.add_argument("--fail-fast-s", type=int, default=60)
    ap.add_argument("--dry-run", action="store_true", help="Emit parallel ablation plan JSON without launching")
    ap.add_argument("--out", default="", help="Optional output JSON path")
    args = ap.parse_args(argv)

    die_ids = [int(x.strip()) for x in args.idle_dies.split(",") if x.strip()]
    sizing = compute_min_unit_sizing(
        idle_dies=len(die_ids),
        die_hbm_gib=args.die_hbm_gib,
        kv_min_gib=args.kv_min_gib,
        weight_gib=args.weight_gib if args.weight_gib > 0 else None,
        model_params_b=args.model_params_b if args.model_params_b > 0 else None,
        quantization=args.quantization,
        model_config=args.model_config or None,
    )
    arms_p = Path(args.arms)
    if arms_p.is_file():
        arms = json.loads(arms_p.read_text(encoding="utf-8"))
    else:
        arms = [{"arm_id": a.strip()} for a in args.arms.split(",") if a.strip()]

    plan = build_parallel_ablation_plan(
        arms,
        idle_die_ids=die_ids,
        sizing=sizing,
        total_cpus=args.total_cpus,
        base_port=args.base_port,
        fail_fast_s=args.fail_fast_s,
    )
    payload = json.dumps(plan, ensure_ascii=False, indent=2)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(payload, encoding="utf-8")
    print(payload)
    return 0 if plan["ok"] else 2


def main(argv: list[str] | None = None) -> int:
    if os.environ.get("INFER_RSI_PROFILE_LOG", "").strip().lower() not in {"0", "off", "false", "none"}:
        try:
            from infer_rsi.ops.tool_kb_profiler import profile_cli_main
            return profile_cli_main("parallel_min_unit_ablate", _main_impl, argv)
        except ImportError:
            pass
    return _main_impl(argv)


if __name__ == "__main__":
    raise SystemExit(main())
