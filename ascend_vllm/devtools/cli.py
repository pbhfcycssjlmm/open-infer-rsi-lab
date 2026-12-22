# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unified git-style CLI entrypoint (``mallm`` / ``ascend-vllm`` / ``python -m ascend_vllm.devtools``)."""

from __future__ import annotations

import argparse
import json
import sys

from ascend_vllm.devtools import __version__
from ascend_vllm.devtools._cli_campaign import register_campaign_subparsers
from ascend_vllm.devtools._cli_phase2 import register_phase2_subparsers
from ascend_vllm.devtools._cli_phase3 import register_phase3_subparsers
from ascend_vllm.devtools._cli_spec import (
    _cmd_spec_bill,
    _cmd_spec_breakeven,
    _cmd_spec_doctor,
    _cmd_spec_draft_config,
    _cmd_spec_kv_budget,
    _cmd_spec_parity,
)
from ascend_vllm.devtools.core.profiles import get_profile, list_profiles, load_profile_file
from ascend_vllm.devtools.core.types import ExitCode
from ascend_vllm.devtools.testing import format_red_green_markdown, run_red_green_selftest


def _cmd_selftest(args: argparse.Namespace) -> int:
    rep = run_red_green_selftest(polarity=args.polarity or None, domain=args.domain or None)
    env = rep.to_envelope()
    print(env.to_json() if args.json else format_red_green_markdown(rep))
    return int(env.exit_code)


def _cmd_profiles(args: argparse.Namespace) -> int:
    if args.action == "show":
        if not args.target:
            raise SystemExit("mallm profiles show requires a profile name")
        prof = get_profile(args.target)
        print(json.dumps(prof.to_dict(), indent=2, ensure_ascii=False))
        return int(ExitCode.OK)
    if args.action == "load":
        if not args.target:
            raise SystemExit("mallm profiles load requires a JSON file path")
        loaded = load_profile_file(args.target, register=True)
        if args.json:
            print(json.dumps([p.to_dict() for p in loaded], indent=2, ensure_ascii=False))
        else:
            for p in loaded:
                print(f"[LOADED] {p.name} (family={p.family}, block={p.default_block_size})")
        return int(ExitCode.OK)
    profs = list_profiles()
    if args.json:
        print(json.dumps([p.to_dict() for p in profs], indent=2, ensure_ascii=False))
    else:
        for p in profs:
            hosts = ", ".join(h.name for h in p.host_profiles) or "generic"
            print(f"- {p.name} (family={p.family}, block={p.default_block_size}, hosts=[{hosts}])")
    return int(ExitCode.OK)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="mallm",
        description="Ascend vLLM Developer Tools SDK CLI (zero-NPU).",
    )
    parser.add_argument("--version", action="version", version=f"mallm-devtools {__version__}")
    top = parser.add_subparsers(dest="domain", required=True)

    # profiles (supports `mallm profiles`, `profiles list`, `profiles show <name>`, `profiles load <file>`)
    p_prof = top.add_parser("profiles", help="Inspect or load declarative ModelProfiles")
    p_prof.add_argument("action", nargs="?", choices=("list", "show", "load"), default="list")
    p_prof.add_argument("target", nargs="?", default="", help="Profile name (show) or JSON path (load)")
    p_prof.add_argument("--json", action="store_true")
    p_prof.set_defaults(func=_cmd_profiles)

    # spec
    p_spec = top.add_parser("spec", help="Speculative Decoding Workshop SDK")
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

    register_phase2_subparsers(top)
    register_phase3_subparsers(top)
    register_campaign_subparsers(top)

    p_st = top.add_parser("selftest", help="Replay Red-Green postmortem regression suite (zero-NPU)")
    p_st.add_argument("--polarity", choices=["red", "green", ""], default="")
    p_st.add_argument("--domain", default="", help="Optional domain filter (advisor|spec|bench|verify|ops)")
    p_st.add_argument("--json", action="store_true")
    p_st.set_defaults(func=_cmd_selftest)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
