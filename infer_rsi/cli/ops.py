# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CLI domain ``infer-rsi ops`` (NPU probe, warmup, fingerprint, artifacts, profiles & campaign)."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from infer_rsi.campaign import (
    CampaignArm,
    compute_pareto_frontier,
    load_campaign_arms,
    record_campaign_arm,
    render_campaign_markdown,
)
from infer_rsi.core.profiles import get_profile, list_profiles, load_profile_file
from infer_rsi.core.types import ExitCode
from infer_rsi.hardware.npu_telemetry import (
    DEFAULT_IDLE_HBM_THRESHOLD_MIB,
    format_npu_probe_text,
    probe_npus,
)
from infer_rsi.ops import (
    audit_and_clean_scratch,
    audit_ladder_manifests,
    audit_unregistered_scripts,
    build_bundle_manifest,
    build_run_manifests_index,
    build_warmup_config_template,
    capture_env_fingerprint,
    diff_fingerprints,
    diff_run_manifests,
    format_agent_alert_card,
    list_warmup_profiles,
    load_script_registry,
    pack_static_kernel_artifact,
    probe_nextgen_substrate,
    run_warmup_gate,
    scan_sanitization,
    unpack_static_kernel_artifact,
    validate_boot_plan,
    verify_release_bundle,
    verify_run_spec,
    verify_static_kernel_artifact,
)


def _cmd_npu_probe(args: argparse.Namespace) -> int:
    rep = probe_npus(
        backend=args.backend,
        include_power=bool(args.power),
        idle_hbm_threshold_mib=args.idle_hbm_mib,
    )
    print(json.dumps(rep, indent=2, ensure_ascii=False) if args.json else format_npu_probe_text(rep))
    return 0 if rep.get("ok") else 2


def _cmd_sanitize(args: argparse.Namespace) -> int:
    rep = scan_sanitization(args.paths)
    if args.json:
        print(rep.to_json())
    else:
        print(f"[{rep.status}] {rep.summary}")
        for f in rep.findings:
            if f.severity.value == "error":
                print(f"  - [{f.code}] {f.evidence.get('file')}:{f.evidence.get('line')} {f.message}")
    return int(rep.exit_code)


def _cmd_verify_bundle(args: argparse.Namespace) -> int:
    rep = verify_release_bundle(args.bundle_dir)
    print(rep.to_json() if args.json else f"[{rep.status}] {rep.summary}")
    return int(rep.exit_code)


def _cmd_build_manifest(args: argparse.Namespace) -> int:
    res = build_bundle_manifest(Path(args.bundle_dir), release_tag=args.release_tag, git_sha=args.git_sha)
    print(json.dumps(res, indent=2, ensure_ascii=False))
    return 1 if res["missing_subdirs"] else 0


def _cmd_fingerprint(args: argparse.Namespace) -> int:
    cur = capture_env_fingerprint(frozen_release=bool(args.seal))
    if args.lockfile:
        base = json.loads(Path(args.lockfile).read_text(encoding="utf-8"))
        rep = diff_fingerprints(base, cur)
        print(json.dumps(rep, indent=2, ensure_ascii=False) if args.json else format_agent_alert_card(rep))
        return 3 if rep["drifted"] else 0
    txt = json.dumps(cur, indent=2, ensure_ascii=False)
    if args.out:
        Path(args.out).write_text(txt + "\n", encoding="utf-8")
    print(txt)
    return 0


def _cmd_nextgen_probe(args: argparse.Namespace) -> int:
    pkgs = [p.strip() for p in args.packages.split(",") if p.strip()] if args.packages else None
    rep = probe_nextgen_substrate(
        vllm_ascend_root=args.vllm_ascend_root or None,
        installed_packages=pkgs,
        active_env=dict(os.environ),
    )
    print(json.dumps(rep.to_dict(), indent=2, ensure_ascii=False))
    return 0


def _cmd_sk_artifact(args: argparse.Namespace) -> int:
    expected = {
        "cann_version": getattr(args, "expect_cann", None),
        "device_name": getattr(args, "expect_device", None),
        "mtp_depth": getattr(args, "expect_mtp", None),
        "dp_size": getattr(args, "expect_dp_size", None),
        "tp_size": getattr(args, "expect_tp_size", None),
        "vllm_plugins": getattr(args, "expect_vllm_plugins", None),
        "kv_cache_memory_bytes": getattr(args, "expect_kv_bytes", None),
        "kv_num_blocks": getattr(args, "expect_kv_blocks", None),
        "model_id": getattr(args, "expect_model", None),
    }
    if args.subaction == "pack":
        caps = [int(x) for x in args.capture_sizes.split(",") if x.strip()] if args.capture_sizes else []
        res = pack_static_kernel_artifact(
            args.source_sk_dir,
            args.out,
            model_id=args.model_id,
            mtp_depth=args.mtp_depth,
            dp_size=args.dp_size,
            tp_size=args.tp_size,
            vllm_plugins=args.vllm_plugins,
            kv_cache_memory_bytes=args.kv_cache_memory_bytes,
            kv_num_blocks=args.kv_num_blocks,
            capture_sizes=caps,
            vllm_cache_dir=args.vllm_cache_dir or None,
            triton_cache_dir=args.triton_cache_dir or None,
        )
    elif args.subaction == "verify":
        res = verify_static_kernel_artifact(args.artifact, expected=expected)
    else:
        res = unpack_static_kernel_artifact(
            args.artifact,
            args.target_dir,
            expected=expected,
            container_sk_root=args.container_sk_root or None,
            clean_target=bool(args.clean),
        )
    print(json.dumps(res, indent=2, ensure_ascii=False))
    return 0 if res.get("ok") else 2


def _cmd_warmup_gate(args: argparse.Namespace) -> int:
    if args.list_profiles:
        print(json.dumps(list_warmup_profiles(), indent=2, ensure_ascii=False))
        return 0
    if args.print_config_template:
        print(json.dumps(build_warmup_config_template(args.profile), indent=2, ensure_ascii=False))
        return 0
    if not args.base_url:
        raise SystemExit("infer-rsi ops warmup-gate requires --base-url unless --list-profiles or --print-config-template is set")
    res = run_warmup_gate(
        args.base_url,
        model=args.model,
        profile=args.profile,
        config_path=args.config or None,
        system_prompt_files=args.system_prompt_file or None,
        num_probes=args.num_probes,
        concurrency=args.concurrency,
        max_tokens=args.max_tokens,
        health_timeout_s=args.health_timeout,
        request_timeout_s=args.request_timeout,
        enable_thinking=True if args.enable_thinking else None,
    )
    print(json.dumps(res, indent=2, ensure_ascii=False))
    return 0 if res.get("passed") else 2


def _cmd_profiles(args: argparse.Namespace) -> int:
    if args.subaction == "show":
        if not args.target:
            raise SystemExit("infer-rsi ops profiles show requires a profile name")
        prof = get_profile(args.target)
        print(json.dumps(prof.to_dict(), indent=2, ensure_ascii=False))
        return int(ExitCode.OK)
    if args.subaction == "load":
        if not args.target:
            raise SystemExit("infer-rsi ops profiles load requires a JSON file path")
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


def _cmd_campaign_record(args: argparse.Namespace) -> int:
    arm = CampaignArm(
        arm_id=args.arm_id,
        model_profile=args.profile,
        host_profile=args.host_profile,
        image_ref=args.image_ref,
        git_sha=args.git_sha,
        topology=args.topology,
        workload=args.workload,
        tok_s_per_die=args.tok_s_per_die,
        ttft_p95_ms=args.ttft_p95_ms,
        tpot_ms=args.tpot_ms,
        tok_per_mw=args.tok_per_mw,
        mme_score=args.mme_score,
        errors=args.errors,
        status=args.status,
        notes=args.notes,
    )
    env = record_campaign_arm(args.ledger, arm, allow_floating=args.allow_floating)
    print(env.to_json() if args.json else env.format_text())
    return int(env.exit_code)


def _cmd_campaign_frontier(args: argparse.Namespace) -> int:
    arms = load_campaign_arms(args.ledger, host_profile=args.host_profile, workload=args.workload or None)
    env = compute_pareto_frontier(
        arms, host_profile=args.host_profile, workload=args.workload or None, min_mme=args.min_mme,
    )
    print(env.to_json() if args.json else env.format_text())
    return int(env.exit_code)


def _cmd_campaign_export_md(args: argparse.Namespace) -> int:
    arms = load_campaign_arms(args.ledger, host_profile=args.host_profile or None, workload=args.workload or None)
    if args.json:
        print(json.dumps([a.to_dict() for a in arms], indent=2, ensure_ascii=False))
    else:
        print(render_campaign_markdown(arms, title=args.title))
    return int(ExitCode.OK)


def _cmd_scripts(args: argparse.Namespace) -> int:
    if args.subaction == "audit":
        issues = audit_unregistered_scripts(Path(args.repo_root).resolve())
        res = {"ok": len(issues) == 0, "issues": issues}
        print(json.dumps(res, indent=2, ensure_ascii=False))
        return 0 if res["ok"] else 1
    reg = load_script_registry()
    if args.json:
        print(json.dumps(reg, indent=2, ensure_ascii=False))
    else:
        for sid, info in sorted(reg.get("scripts", {}).items()):
            print(f"{sid:24s} [{info.get('status')}] {info.get('path')} -> {info.get('cli_entrypoint')}")
    return 0


def _cmd_audit_runs(args: argparse.Namespace) -> int:
    if args.dir:
        rep = audit_ladder_manifests(
            Path(args.dir),
            baseline_run_id=args.baseline or "",
            allowed_diff_keys=tuple(args.allow_diff or ()),
        )
        print(json.dumps(rep, indent=2, ensure_ascii=False))
        return 0 if rep["ok"] else 2
    if not args.manifest_a or not args.manifest_b:
        raise SystemExit("Provide either `manifest_a manifest_b` or `--dir <archive_dir>`")
    ma = json.loads(Path(args.manifest_a).read_text(encoding="utf-8"))
    mb = json.loads(Path(args.manifest_b).read_text(encoding="utf-8"))
    diff = diff_run_manifests(ma, mb, allowed_diff_keys=tuple(args.allow_diff or ()))
    print(json.dumps(diff, indent=2, ensure_ascii=False))
    return 0 if diff["apples_to_apples_ok"] else 2


def _cmd_verify_spec(args: argparse.Namespace) -> int:
    rep = verify_run_spec(
        Path(args.spec_json),
        script_id=args.script_id,
        repo_root=Path(args.repo_root).resolve() if args.repo_root else None,
    )
    print(json.dumps(rep, indent=2, ensure_ascii=False))
    return 0 if rep["ok"] else 2


def _cmd_index_manifests(args: argparse.Namespace) -> int:
    idx = build_run_manifests_index([Path(d) for d in args.archive_dirs], out_path=Path(args.out))
    print(json.dumps({"ok": True, "run_count": idx["run_count"], "out": args.out}, indent=2, ensure_ascii=False))
    return 0


def _cmd_boot_guard(args: argparse.Namespace) -> int:
    res = validate_boot_plan(
        platform=args.platform,
        device_ids=args.device_ids,
        avail_ram_gib=args.avail_ram_gib,
        model_weight_gib=args.model_weight_gib,
        requested_parallel_boots=args.parallel_boots,
        auto_clean_foreign=not args.strict_foreign_env,
    )
    if args.emit_shell:
        if not res["ok"]:
            print(json.dumps(res, ensure_ascii=False, indent=2))
            return int(ExitCode.FAIL)
        print(res["device_env"]["export_line"])
        return int(ExitCode.OK)
    print(json.dumps(res, ensure_ascii=False, indent=2))
    return int(ExitCode.OK if res["ok"] else ExitCode.FAIL)


def _cmd_scratch_hygiene(args: argparse.Namespace) -> int:
    rep = audit_and_clean_scratch(
        Path(args.scratch_dir),
        max_age_days=args.max_age_days,
        apply=bool(args.apply),
    )
    print(json.dumps(rep, indent=2, ensure_ascii=False))
    return 0


def register_ops_subparser(top: argparse._SubParsersAction) -> None:
    p_ops = top.add_parser("ops", help="NPU telemetry probe, warmup gate, release hygiene, profiles & campaign")
    op = p_ops.add_subparsers(dest="action", required=True)

    o_np = op.add_parser("npu-probe", help="Read-only Ascend NPU telemetry probe (DSMI / DCMI / npu-smi)")
    o_np.add_argument("--backend", choices=("auto", "dsmi", "dcmi"), default="auto")
    o_np.add_argument("--power", action="store_true", help="Include per-die power sensor read")
    o_np.add_argument("--idle-hbm-mib", type=int, default=DEFAULT_IDLE_HBM_THRESHOLD_MIB)
    o_np.add_argument("--json", action="store_true")
    o_np.set_defaults(func=_cmd_npu_probe)

    o_wg = op.add_parser("warmup-gate", help="Run delivery-grade pre-traffic warm-up gate (default / preset / custom)")
    o_wg.add_argument("--base-url", default="", help="Target router or vLLM OpenAI base URL")
    o_wg.add_argument("--model", default="qwen4-35b-a3b")
    o_wg.add_argument(
        "--profile",
        default="default",
        choices=(
            "default",
            "agent_rag",
            "mixed_chat",
            "cold_long_qa",
            "long_context_1m",
            "deep_thinking",
            "smart_cockpit",
            "cockpit",
            "online_chat",
            "coding_agent",
            "enterprise_rag",
            "reasoning",
        ),
    )
    o_wg.add_argument("--config", default="")
    o_wg.add_argument("--system-prompt-file", action="append", default=[])
    o_wg.add_argument("--list-profiles", action="store_true")
    o_wg.add_argument("--print-config-template", action="store_true")
    o_wg.add_argument("--num-probes", type=int, default=None)
    o_wg.add_argument("--concurrency", type=int, default=None)
    o_wg.add_argument("--max-tokens", type=int, default=None)
    o_wg.add_argument("--health-timeout", type=float, default=120.0)
    o_wg.add_argument("--request-timeout", type=float, default=60.0)
    o_wg.add_argument("--enable-thinking", action="store_true")
    o_wg.set_defaults(func=_cmd_warmup_gate)

    o_fp = op.add_parser("fingerprint", help="Capture or verify SHA-256 stack fingerprint (INFER-RSI-E008)")
    o_fp.add_argument("mode", nargs="?", choices=("capture", "check"), default=None)
    o_fp.add_argument("--lockfile", default="")
    o_fp.add_argument("--out", default="")
    o_fp.add_argument("--seal", action="store_true")
    o_fp.add_argument("--json", action="store_true")
    o_fp.set_defaults(func=_cmd_fingerprint)

    o_san = op.add_parser("sanitize", help="Scan files/dirs for IP/path/secret redline leaks")
    o_san.add_argument("paths", nargs="+")
    o_san.add_argument("--json", action="store_true")
    o_san.set_defaults(func=_cmd_sanitize)

    o_bun = op.add_parser("verify-bundle", help="Verify certified release bundle SHA256SUMS.txt")
    o_bun.add_argument("bundle_dir")
    o_bun.add_argument("--json", action="store_true")
    o_bun.set_defaults(func=_cmd_verify_bundle)

    o_man = op.add_parser("build-manifest", help="Generate SHA256SUMS.txt & README_RELEASE.md")
    o_man.add_argument("--bundle-dir", required=True)
    o_man.add_argument("--release-tag", default="v1.0.0-qwen4-a3")
    o_man.add_argument("--git-sha", default="HEAD")
    o_man.add_argument("--json", action="store_true")
    o_man.set_defaults(func=_cmd_build_manifest)

    o_sk = op.add_parser("kernel-artifact", help="Pack, verify, or unpack portable pre-baked static-kernel artifacts")
    skp = o_sk.add_subparsers(dest="subaction", required=True)
    sk_pk = skp.add_parser("pack", help="Prune leaked dumps and pack portable 3-tier static-kernel artifact")
    sk_pk.add_argument("--source-sk-dir", required=True)
    sk_pk.add_argument("--out", required=True)
    sk_pk.add_argument("--model-id", default="qwen4-35b-a3b")
    sk_pk.add_argument("--mtp-depth", type=int, default=1)
    sk_pk.add_argument("--dp-size", type=int, default=1)
    sk_pk.add_argument("--tp-size", type=int, default=1)
    sk_pk.add_argument("--vllm-plugins", default=None)
    sk_pk.add_argument("--kv-cache-memory-bytes", type=int, default=None)
    sk_pk.add_argument("--kv-num-blocks", type=int, default=None)
    sk_pk.add_argument("--capture-sizes", default="1,2,4,8,12,16,24,32,48,64")
    sk_pk.add_argument("--vllm-cache-dir", default="")
    sk_pk.add_argument("--triton-cache-dir", default="")
    sk_pk.set_defaults(func=_cmd_sk_artifact)
    for sub_name, help_msg in (("verify", "Verify artifact SHA256 & manifest invariants"), ("unpack", "Verify, unpack & rewrite CANN index paths")):
        sub = skp.add_parser(sub_name, help=help_msg)
        sub.add_argument("--artifact", required=True)
        if sub_name == "unpack":
            sub.add_argument("--target-dir", required=True)
            sub.add_argument("--container-sk-root", default="")
            sub.add_argument("--clean", action="store_true")
        sub.add_argument("--expect-cann", default=None)
        sub.add_argument("--expect-device", default=None)
        sub.add_argument("--expect-mtp", type=int, default=None)
        sub.add_argument("--expect-dp-size", type=int, default=None)
        sub.add_argument("--expect-tp-size", type=int, default=None)
        sub.add_argument("--expect-vllm-plugins", default=None)
        sub.add_argument("--expect-kv-bytes", type=int, default=None)
        sub.add_argument("--expect-kv-blocks", type=int, default=None)
        sub.add_argument("--expect-model", default=None)
        sub.set_defaults(func=_cmd_sk_artifact)

    o_ng = op.add_parser("nextgen-probe", help="Audit next-gen Ascend substrate readiness (FA3/FA_v1/Triton/Inductor/CaMem)")
    o_ng.add_argument("--vllm-ascend-root", default="")
    o_ng.add_argument("--packages", default="")
    o_ng.set_defaults(func=_cmd_nextgen_probe)

    o_prof = op.add_parser("profiles", help="Inspect or load declarative ModelProfiles")
    o_prof.add_argument("subaction", nargs="?", choices=("list", "show", "load"), default="list")
    o_prof.add_argument("target", nargs="?", default="", help="Profile name (show) or JSON path (load)")
    o_prof.add_argument("--json", action="store_true")
    o_prof.set_defaults(func=_cmd_profiles)

    o_camp = op.add_parser("campaign", help="Experiment campaign ledger & same-host Pareto frontier")
    cp = o_camp.add_subparsers(dest="subaction", required=True)
    c_rec = cp.add_parser("record", help="Append a verified arm to a campaign JSONL ledger")
    c_rec.add_argument("--ledger", required=True)
    c_rec.add_argument("--arm-id", required=True)
    c_rec.add_argument("--profile", default="qwen4-35b-a3b")
    c_rec.add_argument("--host-profile", required=True)
    c_rec.add_argument("--image-ref", required=True)
    c_rec.add_argument("--git-sha", default="")
    c_rec.add_argument("--topology", default="3P+1D")
    c_rec.add_argument("--workload", default="16k_shared")
    c_rec.add_argument("--tok-s-per-die", type=float, required=True)
    c_rec.add_argument("--ttft-p95-ms", type=float, default=None)
    c_rec.add_argument("--tpot-ms", type=float, default=None)
    c_rec.add_argument("--tok-per-mw", type=float, default=None)
    c_rec.add_argument("--mme-score", type=float, default=None)
    c_rec.add_argument("--errors", type=int, default=0)
    c_rec.add_argument("--status", default="verified")
    c_rec.add_argument("--notes", default="")
    c_rec.add_argument("--allow-floating", action="store_true")
    c_rec.add_argument("--json", action="store_true")
    c_rec.set_defaults(func=_cmd_campaign_record)

    c_fr = cp.add_parser("frontier", help="Compute same-host Pareto-optimal frontier")
    c_fr.add_argument("--ledger", required=True)
    c_fr.add_argument("--host-profile", required=True)
    c_fr.add_argument("--workload", default="")
    c_fr.add_argument("--min-mme", type=float, default=None)
    c_fr.add_argument("--json", action="store_true")
    c_fr.set_defaults(func=_cmd_campaign_frontier)

    c_md = cp.add_parser("export-md", help="Render campaign ledger as a Markdown table")
    c_md.add_argument("--ledger", required=True)
    c_md.add_argument("--host-profile", default="")
    c_md.add_argument("--workload", default="")
    c_md.add_argument("--title", default="Campaign Ledger")
    c_md.add_argument("--json", action="store_true")
    c_md.set_defaults(func=_cmd_campaign_export_md)

    o_scr = op.add_parser("scripts", help="Inspect or audit official SCRIPT_REGISTRY.json (zero ad-hoc scripts)")
    o_scr.add_argument("subaction", nargs="?", choices=("list", "audit"), default="list")
    o_scr.add_argument("--repo-root", default=".")
    o_scr.add_argument("--json", action="store_true")
    o_scr.set_defaults(func=_cmd_scripts)

    o_ar = op.add_parser("audit-runs", help="Post-hoc single-variable fairness diff (pairwise or ladder directory)")
    o_ar.add_argument("manifest_a", nargs="?", default="")
    o_ar.add_argument("manifest_b", nargs="?", default="")
    o_ar.add_argument("--dir", default="", help="Audit all manifests in a directory against --baseline")
    o_ar.add_argument("--baseline", default="", help="Baseline run_id for --dir ladder audit")
    o_ar.add_argument("--allow-diff", action="append", default=[], help="Allowed single-variable diff key (repeatable)")
    o_ar.add_argument("--json", action="store_true")
    o_ar.set_defaults(func=_cmd_audit_runs)

    o_vs = op.add_parser("verify-spec", help="Pre-flight circuit-breaker checking script registration and zero retired flags")
    o_vs.add_argument("spec_json")
    o_vs.add_argument("--script-id", required=True)
    o_vs.add_argument("--repo-root", default="")
    o_vs.set_defaults(func=_cmd_verify_spec)

    o_im = op.add_parser("index-manifests", help="Build sanitized docs/run_manifests_index.json for Gate 10 run_id provenance")
    o_im.add_argument("archive_dirs", nargs="+")
    o_im.add_argument("--out", default="docs/run_manifests_index.json")
    o_im.set_defaults(func=_cmd_index_manifests)

    o_sh = op.add_parser("scratch-hygiene", help="Audit or archive stale scratch/*.sh (>N days) and mark retained logs read-only")
    o_sh.add_argument("--scratch-dir", required=True)
    o_sh.add_argument("--max-age-days", type=int, default=7)
    o_sh.add_argument("--apply", action="store_true")
    o_sh.set_defaults(func=_cmd_scratch_hygiene)

    o_bg = op.add_parser("boot-guard", help="Auto-detect GPU/NPU visible-device env & check host RAM before multi-engine boot")
    o_bg.add_argument("--platform", default="auto", choices=("auto", "nvidia", "ascend"))
    o_bg.add_argument("--device-ids", required=True)
    o_bg.add_argument("--avail-ram-gib", type=float, required=True)
    o_bg.add_argument("--model-weight-gib", type=float, required=True)
    o_bg.add_argument("--parallel-boots", type=int, default=1)
    o_bg.add_argument("--strict-foreign-env", action="store_true")
    o_bg.add_argument("--emit-shell", action="store_true")
    o_bg.set_defaults(func=_cmd_boot_guard)
