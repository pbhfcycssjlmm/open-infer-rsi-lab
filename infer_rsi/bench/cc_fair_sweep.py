#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Official Registered Runner (`cc_fair_sweep`): Fair CC-Bench v1.1 Sweep + Auto Run-Manifest Archive."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import sys
import threading

from infer_rsi.bench import commercial_composite as cc
from infer_rsi.ops.run_archive import archive_run_manifest


def _sample_power(stop: threading.Event, samples: list[float], chip_tag: str, npu_ids: set[int] | None) -> None:
    while not stop.is_set():
        try:
            out = subprocess.check_output(["npu-smi", "info"], text=True, timeout=4)
            tot = 0.0
            for line in out.splitlines():
                if chip_tag not in line:
                    continue
                cols = [x.strip() for x in line.split("|") if x.strip()]
                if len(cols) < 3:
                    continue
                nid = int(cols[0].split()[0])
                if npu_ids is not None and nid not in npu_ids:
                    continue
                ok_idx = next((i for i, c in enumerate(cols) if c in ("OK", "Alarm", "Warning")), -1)
                if ok_idx >= 0 and ok_idx + 1 < len(cols):
                    w_tok = cols[ok_idx + 1].split()[0]
                    if w_tok != "-":
                        tot += float(w_tok)
            if tot > 0:
                samples.append(tot)
        except Exception:
            pass
        stop.wait(1.0)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Fair CC-Bench v1.1 sweep with Run-Manifest archiving")
    ap.add_argument("--url", required=True)
    ap.add_argument("--model", default="qwen4-35b-a3b")
    ap.add_argument("--tag", required=True)
    ap.add_argument("--hw-profile", required=True)
    ap.add_argument("--image-tag", required=True)
    ap.add_argument("--git-sha", default="unknown")
    ap.add_argument("--topology", required=True)
    ap.add_argument("--chip-tag", default="Ascend950DT")
    ap.add_argument("--npu-ids", default="")
    ap.add_argument("--sweeps", default="32:160,64:200,128:240")
    ap.add_argument("--enable-slice-priority", action="store_true")
    ap.add_argument("--reset-urls", default="")
    ap.add_argument("--poisson-qps", type=float, default=0.0)
    ap.add_argument("--poisson-n", type=int, default=200)
    ap.add_argument("--rebind-admin-url", default="")
    ap.add_argument("--rebind-instance", default="")
    ap.add_argument("--rebind-port", type=int, default=0)
    ap.add_argument("--rebind-from-role", default="prefill")
    ap.add_argument("--rebind-to-role", default="decode")
    ap.add_argument("--params-json", default="{}")
    ap.add_argument("--archive-dir", default="")
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)

    npu_set = {int(x) for x in args.npu_ids.split(",") if x.strip()} if args.npu_ids else None
    # Record the ACTUAL power-sampling scope so tok/MW is never ambiguous: an empty
    # --npu-ids means "all dies visible to npu-smi", which is NOT the same as "0..7"
    # on hosts with a different die count or when only a subset is mounted.
    power_scope = sorted(npu_set) if npu_set is not None else "ALL_VISIBLE_DIES"
    reset_list = [u.strip() for u in args.reset_urls.split(",") if u.strip()]
    extra_params = json.loads(args.params_json) if args.params_json else {}
    out: dict = {
        "mode": args.tag,
        "dataset_id": cc.DATASET_ID,
        "hardware_profile": args.hw_profile,
        "image_tag": args.image_tag,
        "git_sha": args.git_sha,
        "model_id": args.model,
        "topology": args.topology,
        "enable_slice_priority": args.enable_slice_priority,
        "sweeps": [],
    }
    if reset_list:
        out["initial_cache_reset"] = cc.reset_prefix_cache(reset_list)
    for item in args.sweeps.split(","):
        if not item.strip():
            continue
        conc, nreq = (int(x) for x in item.split(":"))
        cc.run_cc_bench_v1(
            args.url, args.model, concurrency=min(conc, 32), total_requests=32,
            seed=1000 + conc, enable_slice_priority=args.enable_slice_priority,
        )
        pw: list[float] = []
        stop = threading.Event()
        th = threading.Thread(target=_sample_power, args=(stop, pw, args.chip_tag, npu_set), daemon=True)
        th.start()
        res = cc.run_cc_bench_v1(
            args.url, args.model, concurrency=conc, total_requests=nreq,
            seed=20261224 + conc, enable_slice_priority=args.enable_slice_priority,
        )
        stop.set()
        th.join(timeout=2)
        avg_w = round(sum(pw) / len(pw), 1) if pw else 0.0
        res["avg_power_w"] = avg_w
        res["tok_per_mw"] = round(res["out_tok_s"] / (avg_w / 1e6), 1) if avg_w > 0 else 0.0
        out["sweeps"].append(res)
        sl = res["per_slice"]
        print(
            f"[{args.tag}] c={conc:3d} n={nreq}: off={res['offered_qps']:.2f} goodput={res['effective_goodput_qps']:.2f} "
            f"sla={res['sla_pass_rate']*100:.1f}% err={res['errors']} ttft95={res['ttft_p95_ms']:.0f}ms "
            f"tpot95={res['tpot_p95_ms']:.1f}ms W={avg_w:.0f} tok/MW={res['tok_per_mw']:.0f} | "
            f"A={sl['slice_a_code_agent']['sla_pass_rate']*100:.0f}% B={sl['slice_b_online_chat']['sla_pass_rate']*100:.0f}% "
            f"C={sl['slice_c_smart_cockpit']['sla_pass_rate']*100:.0f}% D={sl['slice_d_tidal_fault']['sla_pass_rate']*100:.0f}%",
            flush=True,
        )
    if args.poisson_qps > 0:
        hook = None
        if args.rebind_admin_url and args.rebind_instance and args.rebind_port > 0:
            hook = cc.make_routeserver_rebind_hook(
                args.rebind_admin_url, instance_name=args.rebind_instance, ip="127.0.0.1",
                port=args.rebind_port, from_role=args.rebind_from_role, to_role=args.rebind_to_role,
            )
        pw = []
        stop = threading.Event()
        th = threading.Thread(target=_sample_power, args=(stop, pw, args.chip_tag, npu_set), daemon=True)
        th.start()
        pres = cc.run_cc_bench_v1(
            args.url, args.model, concurrency=128, total_requests=args.poisson_n,
            seed=20261299, arrival_rate_qps=args.poisson_qps,
            fault_hook=hook, enable_slice_priority=args.enable_slice_priority,
        )
        stop.set()
        th.join(timeout=2)
        avg_w = round(sum(pw) / len(pw), 1) if pw else 0.0
        pres["avg_power_w"] = avg_w
        pres["tok_per_mw"] = round(pres["out_tok_s"] / (avg_w / 1e6), 1) if avg_w > 0 else 0.0
        out["poisson_rebind"] = pres
        print(
            f"[{args.tag}] POISSON {args.poisson_qps}qps: goodput={pres['effective_goodput_qps']:.2f} "
            f"sla={pres['sla_pass_rate']*100:.1f}% err={pres['errors']} fault={pres['fault_event']}",
            flush=True,
        )
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    if args.archive_dir:
        mpath = archive_run_manifest(
            run_id=args.tag,
            script_id="cc_fair_sweep",
            code_provenance={"repo": "vllm-ascend", "branch": "feat/qwen4-35b-a3b", "git_sha": args.git_sha},
            hardware_fingerprint={
                "hardware_profile": args.hw_profile,
                "image_tag": args.image_tag,
                "model_id": args.model,
                "chip_tag": args.chip_tag,
                "npu_ids": args.npu_ids or "ALL_VISIBLE_DIES",
                "power_sampled_die_ids": power_scope,
                "power_scope_note": (
                    "tok/MW denominator sums ONLY the dies listed in power_sampled_die_ids; "
                    "cross-hardware tok/MW is comparable only when both sides sample the "
                    "same number of dies as they actually run on."
                ),
            },
            params_snapshot={
                "topology": args.topology,
                "sweeps": args.sweeps,
                "enable_slice_priority": args.enable_slice_priority,
                "poisson_qps": args.poisson_qps,
                "warmup_reqs": 32,
                "seed_base": 20261224,
                **extra_params,
            },
            result_summary={
                "sweeps": [
                    {k: s[k] for k in ("concurrency", "offered_qps", "effective_goodput_qps", "sla_pass_rate", "ttft_p95_ms", "tpot_p95_ms", "avg_power_w", "tok_per_mw", "errors")}
                    for s in out["sweeps"]
                ],
                "poisson_rebind_ok": out.get("poisson_rebind", {}).get("fault_event", {}).get("ok"),
            },
            archive_dir=args.archive_dir,
        )
        print(f"[ARCHIVE_OK] {mpath}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
