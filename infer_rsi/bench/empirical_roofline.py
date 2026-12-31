# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Cross-hardware single-die Empirical Roofline micro-benchmark.

Measures achievable silicon compute (Dense BF16/FP16 GEMM + MoE grouped-shape GEMM)
and HBM memory bandwidth (STREAM Copy & Triad) on a single NPU/GPU/CPU device with
zero chip-name branching, producing a normalized JSON calibration report consumed by
`infer_rsi.bench.cc_scorecard.compute_mfu_mbu`.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import platform
import statistics
import sys
import time
from pathlib import Path
from typing import Any

from infer_rsi.bench.cc_scorecard import HW_ROOFLINE_SPEC

EMPIRICAL_ROOFLINE_SCHEMA_VERSION = "1.0.0"

DEFAULT_DENSE_GEMM_SHAPES: tuple[tuple[int, int, int], ...] = (
    (4096, 4096, 4096),
    (2048, 8192, 4096),
)
DEFAULT_MOE_GROUPED_SHAPES: tuple[tuple[int, int, int, int], ...] = (
    (8, 512, 2048, 4096),
)
DEFAULT_STREAM_SIZES_MIB: tuple[int, ...] = (256, 512)

CPU_DEFAULT_DENSE_GEMM_SHAPES: tuple[tuple[int, int, int], ...] = (
    (256, 256, 256),
    (128, 512, 256),
)
CPU_DEFAULT_MOE_GROUPED_SHAPES: tuple[tuple[int, int, int, int], ...] = (
    (8, 64, 128, 256),
)
CPU_DEFAULT_STREAM_SIZES_MIB: tuple[int, ...] = (8, 16)


def _percentile(sorted_vals: list[float], pct: float) -> float:
    if not sorted_vals:
        return 0.0
    if len(sorted_vals) == 1:
        return float(sorted_vals[0])
    rank = (pct / 100.0) * (len(sorted_vals) - 1)
    lo = int(math.floor(rank))
    hi = min(lo + 1, len(sorted_vals) - 1)
    frac = rank - lo
    return float(sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac)


def _import_torch() -> Any | None:
    try:
        import torch  # type: ignore

        return torch
    except Exception:
        return None


def detect_backend(requested: str = "auto", *, torch_mod: Any | None = None) -> tuple[str, str]:
    """Resolve runtime backend (`npu`, `cuda`, `cpu`) without chip-name branching."""
    req = (requested or "auto").strip().lower()
    if req not in ("auto", "npu", "cuda", "cpu"):
        raise ValueError(f"Unsupported backend {requested!r}; expected auto|npu|cuda|cpu")
    if req == "cpu":
        return "cpu", platform.processor() or platform.machine() or "cpu"

    torch = torch_mod if torch_mod is not None else _import_torch()
    if torch is None:
        if req == "auto":
            return "cpu", platform.processor() or platform.machine() or "cpu"
        raise RuntimeError(f"Backend {req!r} requested, but PyTorch is not installed.")

    if req in ("auto", "npu"):
        try:
            import torch_npu  # type: ignore  # noqa: F401
        except Exception:
            pass
        npu_api = getattr(torch, "npu", None)
        if npu_api is not None and callable(getattr(npu_api, "is_available", None)) and npu_api.is_available():
            dev_name = "npu:0"
            try:
                dev_name = str(npu_api.get_device_name(0))
            except Exception:
                pass
            return "npu", dev_name
        if req == "npu":
            raise RuntimeError("Backend 'npu' requested, but torch.npu.is_available() is False.")

    if req in ("auto", "cuda"):
        cuda_api = getattr(torch, "cuda", None)
        if cuda_api is not None and callable(getattr(cuda_api, "is_available", None)) and cuda_api.is_available():
            dev_name = "cuda:0"
            try:
                dev_name = str(cuda_api.get_device_name(0))
            except Exception:
                pass
            return "cuda", dev_name
        if req == "cuda":
            raise RuntimeError("Backend 'cuda' requested, but torch.cuda.is_available() is False.")

    return "cpu", platform.processor() or platform.machine() or "cpu"


def _sync_device(torch_mod: Any, backend: str) -> None:
    if backend == "npu":
        torch_mod.npu.synchronize()
    elif backend == "cuda":
        torch_mod.cuda.synchronize()


def _resolve_dtype(torch_mod: Any, dtype_name: str, backend: str) -> tuple[Any, str, int]:
    key = dtype_name.strip().lower()
    if key == "bf16":
        return torch_mod.bfloat16, "bf16", 2
    if key == "fp16":
        if backend == "cpu":
            return torch_mod.float32, "fp32", 4
        return torch_mod.float16, "fp16", 2
    if key == "fp32":
        return torch_mod.float32, "fp32", 4
    raise ValueError(f"Unsupported dtype {dtype_name!r}; expected bf16|fp16|fp32")


def _time_op(
    fn: Any,
    *,
    torch_mod: Any,
    backend: str,
    warmup_iters: int,
    measure_iters: int,
) -> list[float]:
    for _ in range(max(1, warmup_iters)):
        fn()
    _sync_device(torch_mod, backend)
    latencies_s: list[float] = []
    for _ in range(max(1, measure_iters)):
        _sync_device(torch_mod, backend)
        t0 = time.perf_counter()
        fn()
        _sync_device(torch_mod, backend)
        latencies_s.append(max(time.perf_counter() - t0, 1e-9))
    return latencies_s


def _summarize_gemm(
    name: str,
    category: str,
    shape: dict[str, int],
    dtype_label: str,
    flops: float,
    latencies_s: list[float],
    warmup_iters: int,
    measure_iters: int,
) -> dict[str, Any]:
    lat_ms = sorted(x * 1000.0 for x in latencies_s)
    tflops_samples = sorted((flops / x) / 1e12 for x in latencies_s)
    return {
        "name": name,
        "category": category,
        "shape": shape,
        "dtype": dtype_label,
        "flops": int(flops),
        "warmup_iters": warmup_iters,
        "measure_iters": measure_iters,
        "median_ms": round(statistics.median(lat_ms), 4),
        "p90_ms": round(_percentile(lat_ms, 90.0), 4),
        "min_ms": round(lat_ms[0], 4),
        "median_tflops": round(statistics.median(tflops_samples), 3),
        "p90_tflops": round(_percentile(tflops_samples, 90.0), 3),
    }


def _summarize_stream(
    name: str,
    op_kind: str,
    size_mib: int,
    dtype_label: str,
    bytes_moved: int,
    latencies_s: list[float],
    warmup_iters: int,
    measure_iters: int,
) -> dict[str, Any]:
    lat_ms = sorted(x * 1000.0 for x in latencies_s)
    gb_s_samples = sorted((bytes_moved / x) / 1e9 for x in latencies_s)
    med_gb_s = statistics.median(gb_s_samples)
    p90_gb_s = _percentile(gb_s_samples, 90.0)
    return {
        "name": name,
        "category": "hbm_stream",
        "op": op_kind,
        "size_mib": size_mib,
        "dtype": dtype_label,
        "bytes_moved": int(bytes_moved),
        "warmup_iters": warmup_iters,
        "measure_iters": measure_iters,
        "median_ms": round(statistics.median(lat_ms), 4),
        "p90_ms": round(_percentile(lat_ms, 90.0), 4),
        "min_ms": round(lat_ms[0], 4),
        "median_gb_s": round(med_gb_s, 3),
        "p90_gb_s": round(p90_gb_s, 3),
        "median_tb_s": round(med_gb_s / 1000.0, 4),
        "p90_tb_s": round(p90_gb_s / 1000.0, 4),
    }


def _run_dry_run_cases(
    *,
    hardware_profile: str,
    dtype_label: str,
    dense_shapes: tuple[tuple[int, int, int], ...],
    moe_shapes: tuple[tuple[int, int, int, int], ...],
    stream_sizes_mib: tuple[int, ...],
    warmup_iters: int,
    measure_iters: int,
    theoretical_tflops: float,
    theoretical_hbm_tb_s: float,
) -> list[dict[str, Any]]:
    """Pure-Python deterministic offline dry-run requiring zero accelerator or PyTorch."""
    base_tflops = theoretical_tflops if theoretical_tflops > 0.0 else 100.0
    base_tb_s = theoretical_hbm_tb_s if theoretical_hbm_tb_s > 0.0 else 1.0
    cases: list[dict[str, Any]] = []
    for idx, (m, n, k) in enumerate(dense_shapes):
        flops = float(2 * m * n * k)
        eff_tflops = base_tflops * (0.78 - 0.03 * idx)
        med_s = flops / (eff_tflops * 1e12)
        samples = [med_s * (0.98 + 0.01 * (i % 5)) for i in range(max(1, measure_iters))]
        cases.append(
            _summarize_gemm(
                f"dense_gemm_{m}x{n}x{k}",
                "dense_gemm",
                {"M": m, "N": n, "K": k},
                dtype_label,
                flops,
                samples,
                warmup_iters,
                measure_iters,
            )
        )
    for g, m, n, k in moe_shapes:
        flops = float(2 * g * m * n * k)
        eff_tflops = base_tflops * 0.56
        med_s = flops / (eff_tflops * 1e12)
        samples = [med_s * (0.97 + 0.015 * (i % 5)) for i in range(max(1, measure_iters))]
        cases.append(
            _summarize_gemm(
                f"moe_grouped_{g}x{m}x{n}x{k}",
                "moe_grouped_gemm",
                {"G": g, "M": m, "N": n, "K": k},
                dtype_label,
                flops,
                samples,
                warmup_iters,
                measure_iters,
            )
        )
    for size_mib in stream_sizes_mib:
        tensor_bytes = size_mib * 1024 * 1024
        for op_kind, mult, ratio in (("copy", 2, 0.82), ("triad", 3, 0.79)):
            bytes_moved = tensor_bytes * mult
            eff_gb_s = base_tb_s * 1000.0 * ratio
            med_s = bytes_moved / (eff_gb_s * 1e9)
            samples = [med_s * (0.98 + 0.01 * (i % 5)) for i in range(max(1, measure_iters))]
            cases.append(
                _summarize_stream(
                    f"hbm_stream_{op_kind}_{size_mib}mib",
                    op_kind,
                    size_mib,
                    dtype_label,
                    bytes_moved,
                    samples,
                    warmup_iters,
                    measure_iters,
                )
            )
    return cases


def _run_torch_cases(
    *,
    torch_mod: Any,
    backend: str,
    device_index: int,
    dtype_name: str,
    dense_shapes: tuple[tuple[int, int, int], ...],
    moe_shapes: tuple[tuple[int, int, int, int], ...],
    stream_sizes_mib: tuple[int, ...],
    warmup_iters: int,
    measure_iters: int,
) -> tuple[list[dict[str, Any]], str]:
    device = torch_mod.device("cpu") if backend == "cpu" else torch_mod.device(f"{backend}:{device_index}")
    dtype, dtype_label, elem_bytes = _resolve_dtype(torch_mod, dtype_name, backend)
    cases: list[dict[str, Any]] = []

    with torch_mod.no_grad():
        for m, n, k in dense_shapes:
            a = torch_mod.randn((m, k), dtype=dtype, device=device)
            b = torch_mod.randn((k, n), dtype=dtype, device=device)
            c = torch_mod.empty((m, n), dtype=dtype, device=device)
            lats = _time_op(
                lambda: torch_mod.matmul(a, b, out=c),
                torch_mod=torch_mod,
                backend=backend,
                warmup_iters=warmup_iters,
                measure_iters=measure_iters,
            )
            cases.append(
                _summarize_gemm(
                    f"dense_gemm_{m}x{n}x{k}",
                    "dense_gemm",
                    {"M": m, "N": n, "K": k},
                    dtype_label,
                    float(2 * m * n * k),
                    lats,
                    warmup_iters,
                    measure_iters,
                )
            )
            del a, b, c

        for g, m, n, k in moe_shapes:
            a = torch_mod.randn((g, m, k), dtype=dtype, device=device)
            b = torch_mod.randn((g, k, n), dtype=dtype, device=device)
            c = torch_mod.empty((g, m, n), dtype=dtype, device=device)
            lats = _time_op(
                lambda: torch_mod.bmm(a, b, out=c),
                torch_mod=torch_mod,
                backend=backend,
                warmup_iters=warmup_iters,
                measure_iters=measure_iters,
            )
            cases.append(
                _summarize_gemm(
                    f"moe_grouped_{g}x{m}x{n}x{k}",
                    "moe_grouped_gemm",
                    {"G": g, "M": m, "N": n, "K": k},
                    dtype_label,
                    float(2 * g * m * n * k),
                    lats,
                    warmup_iters,
                    measure_iters,
                )
            )
            del a, b, c

        for size_mib in stream_sizes_mib:
            n_elems = max(1, (size_mib * 1024 * 1024) // elem_bytes)
            tensor_bytes = n_elems * elem_bytes
            src = torch_mod.ones(n_elems, dtype=dtype, device=device)
            dst = torch_mod.empty_like(src)
            lats_copy = _time_op(
                lambda: dst.copy_(src),
                torch_mod=torch_mod,
                backend=backend,
                warmup_iters=warmup_iters,
                measure_iters=measure_iters,
            )
            cases.append(
                _summarize_stream(
                    f"hbm_stream_copy_{size_mib}mib",
                    "copy",
                    size_mib,
                    dtype_label,
                    tensor_bytes * 2,
                    lats_copy,
                    warmup_iters,
                    measure_iters,
                )
            )
            b_vec = torch_mod.ones(n_elems, dtype=dtype, device=device)
            lats_triad = _time_op(
                lambda: torch_mod.add(src, b_vec, alpha=2.0, out=dst),
                torch_mod=torch_mod,
                backend=backend,
                warmup_iters=warmup_iters,
                measure_iters=measure_iters,
            )
            cases.append(
                _summarize_stream(
                    f"hbm_stream_triad_{size_mib}mib",
                    "triad",
                    size_mib,
                    dtype_label,
                    tensor_bytes * 3,
                    lats_triad,
                    warmup_iters,
                    measure_iters,
                )
            )
            del src, dst, b_vec
    return cases, dtype_label


def run_empirical_roofline(
    *,
    hardware_profile: str = "generic_single_die",
    backend: str = "auto",
    device_index: int = 0,
    dtype: str = "bf16",
    warmup_iters: int = 5,
    measure_iters: int = 20,
    stream_sizes_mib: tuple[int, ...] | None = None,
    theoretical_tflops: float | None = None,
    theoretical_hbm_tb_s: float | None = None,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Execute single-die GEMM + MoE Grouped GEMM + HBM STREAM roofline benchmark."""
    torch_mod = None if dry_run else _import_torch()
    resolved_backend, device_name = detect_backend(backend, torch_mod=torch_mod)
    if dry_run:
        device_name = f"{device_name} (dry-run)"

    spec_tflops, spec_tb_s, _ = HW_ROOFLINE_SPEC.get(hardware_profile, (0.0, 0.0, 45.0))
    theo_tflops = float(theoretical_tflops) if theoretical_tflops is not None else float(spec_tflops)
    theo_tb_s = float(theoretical_hbm_tb_s) if theoretical_hbm_tb_s is not None else float(spec_tb_s)

    is_cpu = resolved_backend == "cpu"
    dense_shapes = CPU_DEFAULT_DENSE_GEMM_SHAPES if is_cpu else DEFAULT_DENSE_GEMM_SHAPES
    moe_shapes = CPU_DEFAULT_MOE_GROUPED_SHAPES if is_cpu else DEFAULT_MOE_GROUPED_SHAPES
    stream_mib = (
        stream_sizes_mib
        if stream_sizes_mib is not None
        else (CPU_DEFAULT_STREAM_SIZES_MIB if is_cpu else DEFAULT_STREAM_SIZES_MIB)
    )

    if dry_run or torch_mod is None:
        if not dry_run and torch_mod is None:
            raise RuntimeError("PyTorch is required for live execution; pass --dry-run for pure-Python offline run.")
        eff_dtype = dtype.strip().lower()
        cases = _run_dry_run_cases(
            hardware_profile=hardware_profile,
            dtype_label=eff_dtype,
            dense_shapes=dense_shapes,
            moe_shapes=moe_shapes,
            stream_sizes_mib=stream_mib,
            warmup_iters=warmup_iters,
            measure_iters=measure_iters,
            theoretical_tflops=theo_tflops,
            theoretical_hbm_tb_s=theo_tb_s,
        )
    else:
        cases, eff_dtype = _run_torch_cases(
            torch_mod=torch_mod,
            backend=resolved_backend,
            device_index=device_index,
            dtype_name=dtype,
            dense_shapes=dense_shapes,
            moe_shapes=moe_shapes,
            stream_sizes_mib=stream_mib,
            warmup_iters=warmup_iters,
            measure_iters=measure_iters,
        )

    dense_vals = [float(c["median_tflops"]) for c in cases if c["category"] == "dense_gemm"]
    moe_vals = [float(c["median_tflops"]) for c in cases if c["category"] == "moe_grouped_gemm"]
    stream_vals = [float(c["median_tb_s"]) for c in cases if c["category"] == "hbm_stream"]

    gemm_peak = round(max(dense_vals) if dense_vals else 0.0, 3)
    moe_peak = round(max(moe_vals) if moe_vals else 0.0, 3)
    hbm_peak = round(max(stream_vals) if stream_vals else 0.0, 4)

    compute_ratio = round(100.0 * gemm_peak / theo_tflops, 2) if theo_tflops > 0.0 else 0.0
    bw_ratio = round(100.0 * hbm_peak / theo_tb_s, 2) if theo_tb_s > 0.0 else 0.0
    ridge_point = round(gemm_peak / hbm_peak, 2) if hbm_peak > 0.0 else 0.0

    return {
        "schema_version": EMPIRICAL_ROOFLINE_SCHEMA_VERSION,
        "hardware_profile": hardware_profile,
        "backend": resolved_backend,
        "device_name": device_name,
        "dtype": eff_dtype,
        "dry_run": bool(dry_run),
        "gemm_peak_tflops": gemm_peak,
        "moe_grouped_gemm_tflops": moe_peak,
        "hbm_stream_tb_s": hbm_peak,
        "theoretical_tflops": round(theo_tflops, 3),
        "theoretical_hbm_tb_s": round(theo_tb_s, 4),
        "achievable_compute_ratio_pct": compute_ratio,
        "achievable_bw_ratio_pct": bw_ratio,
        "ridge_point_flops_per_byte": ridge_point,
        "cases": cases,
    }


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Single-die Empirical Roofline micro-benchmark (GEMM + MoE + HBM STREAM).")
    p.add_argument("--hardware-profile", default="generic_single_die", help="Hardware profile key (e.g. atlas_a3_910c_8die)")
    p.add_argument("--backend", default="auto", choices=("auto", "npu", "cuda", "cpu"), help="Execution backend")
    p.add_argument("--device-index", type=int, default=0, help="Device ordinal for npu/cuda")
    p.add_argument("--dtype", default="bf16", choices=("bf16", "fp16", "fp32"), help="Compute & stream dtype")
    p.add_argument("--warmup-iters", type=int, default=5, help="Warmup iterations per case")
    p.add_argument("--measure-iters", type=int, default=20, help="Timed iterations per case")
    p.add_argument("--stream-sizes-mib", default="", help="Comma-separated STREAM tensor sizes in MiB (e.g. 256,512)")
    p.add_argument("--theoretical-tflops", type=float, default=None, help="Override theoretical per-die TFLOPs")
    p.add_argument("--theoretical-hbm-tb-s", type=float, default=None, help="Override theoretical per-die HBM TB/s")
    p.add_argument("--dry-run", action="store_true", help="Pure-Python offline dry-run without accelerator or PyTorch")
    p.add_argument("--out", default="", help="Optional output JSON path")
    return p


def _main_impl(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    stream_sizes: tuple[int, ...] | None = None
    if args.stream_sizes_mib.strip():
        stream_sizes = tuple(int(x.strip()) for x in args.stream_sizes_mib.split(",") if x.strip())
    report = run_empirical_roofline(
        hardware_profile=args.hardware_profile,
        backend=args.backend,
        device_index=args.device_index,
        dtype=args.dtype,
        warmup_iters=args.warmup_iters,
        measure_iters=args.measure_iters,
        stream_sizes_mib=stream_sizes,
        theoretical_tflops=args.theoretical_tflops,
        theoretical_hbm_tb_s=args.theoretical_hbm_tb_s,
        dry_run=args.dry_run,
    )
    rendered = json.dumps(report, indent=2, ensure_ascii=False)
    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(rendered + "\n", encoding="utf-8")
    print(rendered)
    return 0


def main(argv: list[str] | None = None) -> int:
    if os.environ.get("INFER_RSI_PROFILE_LOG", "").strip().lower() not in {"0", "off", "false", "none"}:
        try:
            from infer_rsi.ops.tool_kb_profiler import profile_cli_main
            return profile_cli_main("empirical_roofline", _main_impl, argv)
        except ImportError:
            pass
    return _main_impl(argv)


if __name__ == "__main__":
    sys.exit(main())
