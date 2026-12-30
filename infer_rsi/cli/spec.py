# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CLI domain ``infer-rsi spec`` (speculative decoding lab & draft vocab calibration)."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from infer_rsi.advisor import evaluate_speculation_oracle
from infer_rsi.core.types import ExitCode
from infer_rsi.spec import (
    DRAFT_VOCAB_PRESETS,
    DraftBillRow,
    DraftVariantSpec,
    SpecConfig,
    SpecLab,
    auto_select_draft_vocab,
    calibrate_draft_vocab_map,
    load_token_counts_json,
)
from infer_rsi.spec.breakeven import format_breakeven_markdown


def _parse_c_map(raw: str) -> dict[int, float]:
    out: dict[int, float] = {}
    for pair in (raw or "").split(","):
        pair = pair.strip()
        if not pair:
            continue
        k_s, v_s = pair.split(":", 1)
        out[int(k_s.strip())] = float(v_s.strip())
    return out


def _parse_int_csv(raw: str) -> tuple[int, ...]:
    vals = [x.strip() for x in (raw or "").split(",") if x.strip()]
    return tuple(int(v) for v in vals)


def _cmd_spec_doctor(args: argparse.Namespace) -> int:
    lab = SpecLab(args.profile)
    cfg = SpecConfig(
        method=args.method,
        k=args.k,
        draft_layers=args.draft_layers,
        full_attention_layers=args.full_layers,
        draft_num_heads=args.num_heads,
        draft_num_kv_heads=args.kv_heads,
        draft_head_dim=args.head_dim,
        draft_query_slots=args.query_slots,
        draft_kv_dtype=args.kv_dtype,
        backend="c8_headfold" if args.backend == "c8" else args.backend,
        real_page_kv=args.real_page_kv,
        decoupled_k=not args.no_decoupled_k,
        pd_mode=args.pd_mode,
        kv_connector=args.kv_connector,
        driver_version=args.driver,
        max_num_seqs=args.max_num_seqs,
        decode_cg_max_reqs=args.decode_cg_max_reqs,
        host_profile=args.host_profile,
    )
    rep = lab.doctor(cfg, env=os.environ if args.check_env else None)
    if args.json:
        print(rep.to_json())
    else:
        print(f"[{rep.status}] {rep.summary} (profile={rep.profile}, host={rep.host_profile})")
        for f in rep.findings:
            print(f"  - [{f.severity.value.upper():5s}] {f.code}: {f.message}")
            if f.remediation:
                print(f"      fix: {f.remediation}")
    return int(rep.exit_code)


def _cmd_spec_breakeven(args: argparse.Namespace) -> int:
    lab = SpecLab(args.profile)
    cand_ms = _parse_c_map(args.cand_ms)
    sota_ms = _parse_c_map(args.sota_ms) if args.sota_ms else None
    rates = [float(x) for x in args.pos_rates.split(",") if x.strip()] if args.pos_rates else None
    rep = lab.breakeven(
        cand_ms,
        cand_k=args.cand_k,
        sota_step_ms_by_c=sota_ms,
        sota_al=args.sota_al,
        pos_rates=rates,
        min_speedup_pct=args.min_speedup_pct,
    )
    print(json.dumps(rep.to_dict(), indent=2, ensure_ascii=False) if args.json else format_breakeven_markdown(rep))
    if args.strict_guard and not rep.strict_guard_passed:
        return int(ExitCode.FAIL)
    return int(ExitCode.OK)


def _cmd_spec_draft_config(args: argparse.Namespace) -> int:
    lab = SpecLab(args.profile)
    base = json.loads(Path(args.base_config).read_text(encoding="utf-8"))
    variant = DraftVariantSpec(
        name=args.name,
        num_layers=args.layers,
        full_attention_layer_ids=_parse_int_csv(args.full_layer_ids),
        head_dim=args.head_dim,
        num_attention_heads=args.num_heads,
        num_kv_heads=args.kv_heads,
        hc_count=args.hc,
        swa_window_size=args.swa_window,
    )
    out_cfg = lab.synthesize_draft_config(base, variant)
    text = json.dumps(out_cfg, indent=2, ensure_ascii=False)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(text + "\n", encoding="utf-8")
    if args.json or not args.out:
        print(text)
    else:
        print(f"Wrote validated draft config ({variant.name}) -> {args.out}")
    return int(ExitCode.OK)


def _cmd_spec_kv_budget(args: argparse.Namespace) -> int:
    lab = SpecLab(args.profile)
    res = lab.kv_budget(
        label=args.label,
        num_draft_layers=args.layers,
        full_attention_layers=args.full_layers,
        kv_dtype=args.kv_dtype,
        real_page_kv=args.real_page_kv,
        available_kv_gib=args.avail_gib,
        max_model_len=args.max_model_len,
    )
    if args.json:
        print(json.dumps(res.to_dict(), indent=2, ensure_ascii=False))
    else:
        print(
            f"[{res.label}] dtype={res.kv_dtype} real_page={res.real_page_kv} "
            f"pool={res.pool_bytes_per_block / 1048576:.2f} MB/blk blocks={res.est_pool_blocks} "
            f"groups={res.kv_groups} conc={res.est_max_concurrency:.2f}x tokens={res.est_kv_tokens:,}"
        )
    return int(ExitCode.OK)


def _cmd_spec_bill(args: argparse.Namespace) -> int:
    lab = SpecLab(args.profile)
    raw = json.loads(Path(args.input).read_text(encoding="utf-8"))
    rows = [
        DraftBillRow(
            name=str(r["name"]),
            k=int(r.get("k", 3)),
            step_ms_by_c={int(k): float(v) for k, v in r["step_ms_by_c"].items()},
            kv_tokens=r.get("kv_tokens"),
            pool_mb_per_block=r.get("pool_mb_per_block"),
            notes=str(r.get("notes", "")),
        )
        for r in raw
    ]
    res = lab.analyze_bill(rows, baseline_name=args.baseline, target_al=args.target_al)
    if args.json:
        print(json.dumps(res, indent=2, ensure_ascii=False))
    else:
        print(f"Spec Bill (baseline={res['baseline']}, sota_al={res['sota_al']}, target_al={res['target_al']}):")
        for idx, r in enumerate(res["ranked_candidates"], 1):
            print(f"  {idx}. {r['name']} (K={r['k']}): avg_AL*={r['avg_al_star']:.3f} kv={r['kv_tokens']}")
    return int(ExitCode.OK)


def _cmd_spec_parity(args: argparse.Namespace) -> int:
    ref = json.loads(Path(args.ref).read_text(encoding="utf-8"))
    cand = json.loads(Path(args.cand).read_text(encoding="utf-8"))
    ref_list = ref["parity"] if isinstance(ref, dict) else ref
    cand_list = cand["parity"] if isinstance(cand, dict) else cand
    rep = SpecLab.check_parity(ref_list, cand_list, prefix_chars=args.prefix_chars)
    print(rep.to_json() if args.json else f"[{rep.status}] {rep.summary}")
    return int(rep.exit_code)


def _cmd_spec_oracle(args: argparse.Namespace) -> int:
    rep = evaluate_speculation_oracle(
        step_ms=args.step_ms,
        accept_rate=args.accept_rate,
        draft_saving_ms=args.draft_saving_ms,
        draft_coverage=args.draft_coverage,
        num_spec_tokens=args.num_spec_tokens,
    )
    print(json.dumps(rep, indent=2, ensure_ascii=False))
    return 0 if rep.get("net_gain_pct", 0.0) >= 0.0 else 2


def _cmd_spec_calibrate_vocab(args: argparse.Namespace) -> int:
    if args.list_presets:
        print(json.dumps(DRAFT_VOCAB_PRESETS, indent=2, ensure_ascii=False))
        return 0
    if not args.input_counts or not args.out:
        raise SystemExit("infer-rsi spec calibrate-vocab requires --input-counts and --out (or --list-presets)")
    counts = load_token_counts_json(args.input_counts)
    if args.auto:
        sel = auto_select_draft_vocab(
            counts,
            full_vocab_size=args.full_vocab_size,
            concurrency=args.concurrency,
        )
        res = sel.get("result")
        if not sel["selected"] or res is None:
            print(json.dumps({k: v for k, v in sel.items() if k != "result"}, indent=2, ensure_ascii=False))
            return 2
        out_p = Path(args.out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(res, separators=(",", ":")), encoding="utf-8")
        print(json.dumps({k: v for k, v in sel.items() if k != "result"}, indent=2, ensure_ascii=False))
        return 0
    preset = DRAFT_VOCAB_PRESETS.get(args.preset) if args.preset else None
    draft_size = args.draft_vocab_size or (preset["draft_vocab_size"] if preset else 32768)
    min_cov = args.min_coverage if args.min_coverage is not None else (preset["min_coverage"] if preset else 0.980)
    res = calibrate_draft_vocab_map(
        counts,
        draft_vocab_size=draft_size,
        full_vocab_size=args.full_vocab_size,
        min_coverage=min_cov,
    )
    summary = {k: v for k, v in res.items() if k != "vocab_map"}
    if not res["gate_ok"] and not args.allow_low_coverage:
        print(json.dumps(summary, indent=2, ensure_ascii=False))
        return 2
    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(res, separators=(",", ":")), encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


def register_spec_subparser(top: argparse._SubParsersAction) -> None:
    p_spec = top.add_parser("spec", help="Speculative decoding diagnostics, budget & draft vocab calibration")
    sp = p_spec.add_subparsers(dest="action", required=True)

    s_doc = sp.add_parser("doctor", help="Audit speculative backend, PD, driver & ACLGraph guardrails")
    s_doc.add_argument("--profile", default="qwen4-35b-a3b")
    s_doc.add_argument("--method", default="dmtp")
    s_doc.add_argument("--k", type=int, default=3)
    s_doc.add_argument("--draft-layers", type=int, default=5)
    s_doc.add_argument("--full-layers", type=int, default=1)
    s_doc.add_argument("--num-heads", type=int, default=16)
    s_doc.add_argument("--kv-heads", type=int, default=2)
    s_doc.add_argument("--head-dim", type=int, default=256)
    s_doc.add_argument("--query-slots", type=int, default=8)
    s_doc.add_argument("--kv-dtype", default="bfloat16")
    s_doc.add_argument("--backend", choices=["fia", "fa3", "c8", "c8_headfold"], default="fia")
    s_doc.add_argument("--real-page-kv", action="store_true")
    s_doc.add_argument("--no-decoupled-k", action="store_true")
    s_doc.add_argument("--pd-mode", action="store_true")
    s_doc.add_argument("--kv-connector", default="")
    s_doc.add_argument("--driver", default="25.5.1")
    s_doc.add_argument("--max-num-seqs", type=int, default=16)
    s_doc.add_argument("--decode-cg-max-reqs", type=int, default=None)
    s_doc.add_argument("--host-profile", default="320vcpu_a3_910c")
    s_doc.add_argument("--check-env", action="store_true")
    s_doc.add_argument("--json", action="store_true")
    s_doc.set_defaults(func=_cmd_spec_doctor)

    s_be = sp.add_parser("breakeven", help="Compute AL* break-even & speedup projections")
    s_be.add_argument("--profile", default="qwen4-35b-a3b")
    s_be.add_argument("--cand-ms", required=True, help="CSV c:ms pairs, e.g. 1:21.54,4:28.33")
    s_be.add_argument("--cand-k", type=int, required=True)
    s_be.add_argument("--sota-ms", default="")
    s_be.add_argument("--sota-al", type=float, default=None)
    s_be.add_argument("--pos-rates", default="")
    s_be.add_argument("--min-speedup-pct", type=float, default=0.0)
    s_be.add_argument("--strict-guard", action="store_true")
    s_be.add_argument("--json", action="store_true")
    s_be.set_defaults(func=_cmd_spec_breakeven)

    s_dc = sp.add_parser("draft-config", help="Synthesize RoPE-safe draft variant config.json")
    s_dc.add_argument("--profile", default="qwen4-35b-a3b")
    s_dc.add_argument("--base-config", required=True)
    s_dc.add_argument("--name", required=True)
    s_dc.add_argument("--layers", type=int, default=3)
    s_dc.add_argument("--full-layer-ids", default="")
    s_dc.add_argument("--head-dim", type=int, default=256)
    s_dc.add_argument("--num-heads", type=int, default=16)
    s_dc.add_argument("--kv-heads", type=int, default=2)
    s_dc.add_argument("--hc", type=int, default=4)
    s_dc.add_argument("--swa-window", type=int, default=2048)
    s_dc.add_argument("--out", default="")
    s_dc.add_argument("--json", action="store_true")
    s_dc.set_defaults(func=_cmd_spec_draft_config)

    s_kv = sp.add_parser("kv-budget", help="Project draft KV bytes/block & 64K/128K pool size")
    s_kv.add_argument("--profile", default="qwen4-35b-a3b")
    s_kv.add_argument("--label", default="candidate")
    s_kv.add_argument("--layers", type=int, default=3)
    s_kv.add_argument("--full-layers", type=int, default=0)
    s_kv.add_argument("--kv-dtype", default="int8")
    s_kv.add_argument("--real-page-kv", action="store_true")
    s_kv.add_argument("--avail-gib", type=float, default=23.5)
    s_kv.add_argument("--max-model-len", type=int, default=65536)
    s_kv.add_argument("--json", action="store_true")
    s_kv.set_defaults(func=_cmd_spec_kv_budget)

    s_bl = sp.add_parser("bill", help="Rank silicon sweep rows into an AL* hardware bill")
    s_bl.add_argument("--profile", default="qwen4-35b-a3b")
    s_bl.add_argument("--input", required=True)
    s_bl.add_argument("--baseline", default="mtp1_base")
    s_bl.add_argument("--target-al", type=float, default=2.65)
    s_bl.add_argument("--json", action="store_true")
    s_bl.set_defaults(func=_cmd_spec_bill)

    s_pr = sp.add_parser("parity", help="Compare greedy candidate vs BF16 reference outputs")
    s_pr.add_argument("--ref", required=True)
    s_pr.add_argument("--cand", required=True)
    s_pr.add_argument("--prefix-chars", type=int, default=3)
    s_pr.add_argument("--json", action="store_true")
    s_pr.set_defaults(func=_cmd_spec_parity)

    s_or = sp.add_parser("oracle", help="Compute exact speculation throughput gain and break-even coverage gate")
    s_or.add_argument("--step-ms", type=float, required=True)
    s_or.add_argument("--accept-rate", type=float, required=True)
    s_or.add_argument("--draft-saving-ms", type=float, required=True)
    s_or.add_argument("--draft-coverage", type=float, default=1.0)
    s_or.add_argument("--num-spec-tokens", type=int, default=1)
    s_or.set_defaults(func=_cmd_spec_oracle)

    s_cv = sp.add_parser("calibrate-vocab", help="Build Cube-aligned truncated draft vocab map with fail-closed coverage gate")
    s_cv.add_argument("--input-counts", default="", help="JSON dict {token_id: count} or token ID lists")
    s_cv.add_argument("--out", default="", help="Output draft_vocab_map.json path")
    s_cv.add_argument("--preset", choices=tuple(DRAFT_VOCAB_PRESETS), default="", help="Domain preset size & coverage gate")
    s_cv.add_argument("--draft-vocab-size", type=int, default=0, help="Override 256-aligned draft vocab size")
    s_cv.add_argument("--full-vocab-size", type=int, default=248320)
    s_cv.add_argument("--min-coverage", type=float, default=None)
    s_cv.add_argument("--allow-low-coverage", action="store_true")
    s_cv.add_argument("--list-presets", action="store_true")
    s_cv.add_argument("--auto", action="store_true", help="Auto-compute dynamic gate and pick smallest 256-aligned vocab")
    s_cv.add_argument("--concurrency", type=int, default=64)
    s_cv.set_defaults(func=_cmd_spec_calibrate_vocab)
