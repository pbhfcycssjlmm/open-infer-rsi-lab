# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CLI handlers for ``mallm spec ...`` subcommands."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from ascend_vllm.devtools.core.types import ExitCode
from ascend_vllm.devtools.spec.breakeven import format_breakeven_markdown
from ascend_vllm.devtools.spec.lab import SpecLab
from ascend_vllm.devtools.spec.schema import DraftBillRow, DraftVariantSpec, SpecConfig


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
    if args.json:
        print(json.dumps(rep.to_dict(), indent=2, ensure_ascii=False))
    else:
        print(format_breakeven_markdown(rep))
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
    if args.json:
        print(rep.to_json())
    else:
        print(f"[{rep.status}] {rep.summary}")
    return int(rep.exit_code)
