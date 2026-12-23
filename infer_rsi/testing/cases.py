# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""Built-in Red-Green Postmortem Replay cases distilled from real Atlas A3 incidents."""

from __future__ import annotations

import copy
import tempfile
from pathlib import Path

from infer_rsi.advisor import (
    DoctorRequest,
    ScenarioSpec,
    advise_deployment,
    run_preflight_doctor,
)
from infer_rsi.bench import (
    BenchArmMetrics,
    BenchRunConfig,
    audit_output_quality,
    compare_bench_arms,
    compare_bench_runs,
    run_serving_bench,
)
from infer_rsi.ops import (
    audit_decode_runtime_log,
    audit_launcher_script,
    audit_reasoning_parser_config,
    build_bundle_manifest,
    capture_env_fingerprint,
    diff_fingerprints,
    scan_sanitization,
    verify_release_bundle,
)
from infer_rsi.spec import SpecConfig, audit_spec_config, compute_safe_partial_rotary_factor
from infer_rsi.testing.schema import CaseExecutionResult, PostmortemCase
from infer_rsi.trace import summarize_trace_events
from infer_rsi.verify import (
    SoakSample,
    analyze_rss_soak,
    evaluate_mme_gate,
    evaluate_sequential_agreement,
)


def _codes_of(rep, *, only_errors: bool = False) -> tuple[str, ...]:
    if only_errors:
        return tuple(f.code for f in rep.findings if f.severity.value == "error")
    return tuple(f.code for f in rep.findings)


def _clean_env(**extra: str) -> dict[str, str]:
    base = {
        "ACLNN_CACHE_LIMIT": "2048",
        "MALLOC_ARENA_MAX": "4",
        "MALLOC_TRIM_THRESHOLD_": "131072",
    }
    base.update(extra)
    return base


def _red_001_partial_plugins() -> CaseExecutionResult:
    rep = run_preflight_doctor(
        DoctorRequest(spec_mode="mtp", max_num_seqs=16, decode_cg_max=16),
        env=_clean_env(VLLM_PLUGINS="ascend"),
    )
    return CaseExecutionResult(int(rep.exit_code), _codes_of(rep), "VLLM_PLUGINS=ascend blocked")


def _red_002_whitespace_plugins() -> CaseExecutionResult:
    rep = run_preflight_doctor(
        DoctorRequest(spec_mode="mtp", max_num_seqs=16, decode_cg_max=16),
        env=_clean_env(VLLM_PLUGINS="ascend, ascend_model"),
    )
    return CaseExecutionResult(int(rep.exit_code), _codes_of(rep), "comma-space VLLM_PLUGINS blocked")


def _red_015_dual_pkg_platform_only_plugins() -> CaseExecutionResult:
    rep = run_preflight_doctor(
        DoctorRequest(spec_mode="mtp", max_num_seqs=16, decode_cg_max=16, is_pd=True),
        env=_clean_env(VLLM_PLUGINS="infer_rsi"),
    )
    return CaseExecutionResult(int(rep.exit_code), _codes_of(rep), "dual-pkg VLLM_PLUGINS=infer_rsi blocked")


def _red_016_employee_id_leak() -> CaseExecutionResult:
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "leak_id.md"
        p.write_text("container_name=" + "z" + "00123456-qwen4-exp\n", encoding="utf-8")
        rep = scan_sanitization([p])
    return CaseExecutionResult(int(rep.exit_code), _codes_of(rep), "employee ID literal blocked")


def _red_017_wrapper_only_trace_false_pass() -> CaseExecutionResult:
    rep = summarize_trace_events([{"ph": "X", "cat": "Trace", "name": "PyTorch Profiler (0)", "dur": 1521974.0}])
    return CaseExecutionResult(int(rep.exit_code), _codes_of(rep), "wrapper-only trace flagged instead of false PASS")


def _red_018_env_cann_and_strict_driver_drift() -> CaseExecutionResult:
    old_cann = run_preflight_doctor(
        DoctorRequest(spec_mode="mtp", driver_version="25.5.1", cann_version="8.5.0", max_num_seqs=16, decode_cg_max=16),
        env=_clean_env(),
    )
    strict_drv = run_preflight_doctor(
        DoctorRequest(spec_mode="mtp", driver_version="25.5.2", cann_version="9.3.0.P253", strict_env=True, max_num_seqs=16, decode_cg_max=16),
        env=_clean_env(),
    )
    codes = _codes_of(old_cann, only_errors=True) + _codes_of(strict_drv, only_errors=True)
    ec = 2 if (int(old_cann.exit_code) == 2 and int(strict_drv.exit_code) == 2) else 0
    return CaseExecutionResult(ec, codes, "CANN<9.2 & strict driver drift blocked")


def _red_019_bench_proof_drift_and_degenerate_output() -> CaseExecutionResult:
    b = BenchArmMetrics(arm="base", host_profile="320vcpu_a3_910c", concurrency=8, tok_s=240.0, tpot_ms=11.5)
    c = BenchArmMetrics(arm="cand", host_profile="320vcpu_a3_910c", concurrency=8, tok_s=260.0, tpot_ms=10.5)
    rep = compare_bench_runs(
        [b], [c],
        baseline_proof={"harness_sha256": "aaaa" * 16, "dataset_sha256": "1111" * 16},
        candidate_proof={"harness_sha256": "bbbb" * 16, "dataset_sha256": "2222" * 16},
    )
    qual = audit_output_quality(["the same four words " * 8, "ok valid answer"])
    codes = _codes_of(rep, only_errors=True)
    ec = 2 if (int(rep.exit_code) == 2 and qual["repetitive"] == 1) else 0
    return CaseExecutionResult(ec, codes, "harness/dataset drift & output loop caught")


def _red_020_mutable_nightly_bundle_tag() -> CaseExecutionResult:
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        for sub in ("images", "code", "datasets", "docs"):
            (root / sub).mkdir()
        (root / "images" / "IMAGE_DIGEST.txt").write_text(
            "image=quay.io/ascend/vllm-ascend:nightly-main-a3\ndigest=sha256:d773\n",
            encoding="utf-8",
        )
        build_bundle_manifest(root, release_tag="v2_nightly_bad", git_sha="deadbeef")
        ver = verify_release_bundle(root)
    return CaseExecutionResult(int(ver.exit_code), _codes_of(ver, only_errors=True), "floating :nightly tag blocked in bundle")


def _red_021_mamba_chunk_truncation_and_cold_jit() -> CaseExecutionResult:
    doc = run_preflight_doctor(
        DoctorRequest(
            spec_mode="mtp",
            driver_version="25.5.1",
            cann_version="9.3.0.P253",
            max_num_seqs=16,
            decode_cg_max=16,
            max_num_batched_tokens=2048,
            enable_prefix_caching=True,
            mamba_block_size=1152,
        ),
        env=_clean_env(),
    )
    ttfts = iter([120.0, 125.0, 130.0, 4600.0])
    cfg = BenchRunConfig(
        base_url="http://127.0.0.1:9999",
        model="qwen4-35b-a3b",
        arm="cold_jit_spike",
        host_profile="320vcpu_a3_910c",
        concurrencies=(4,),
        num_requests_per_c=4,
        dies=4,
        warmup_requests=0,
    )
    bench_rep = run_serving_bench(
        cfg,
        health_fn=lambda _: True,
        metrics_fn=lambda _: {},
        request_fn=lambda _c, _i: {
            "ok": True,
            "out_tokens": 64,
            "ttft_ms": next(ttfts),
            "wall_ms": 200.0,
            "text": "Clean distinct response",
        },
    )
    codes = _codes_of(doc, only_errors=True) + tuple(
        f.code for f in bench_rep.findings if f.code == "ANOMALY_COLD_JIT_CONTAMINATION"
    )
    ec = 2 if (int(doc.exit_code) == 2 and "ANOMALY_COLD_JIT_CONTAMINATION" in codes) else 0
    return CaseExecutionResult(ec, codes, "Mamba MBT=2048 truncation & 3x cold-JIT TTFT spike caught")


def _red_022_mooncake_pd_nhd_layout_and_mme_upper_tail() -> CaseExecutionResult:
    doc = run_preflight_doctor(
        DoctorRequest(spec_mode="mtp", driver_version="25.5.1", cann_version="9.3.0.P253", is_pd=True),
        env=_clean_env(VLLM_KV_CACHE_LAYOUT="BLNHC"),
    )
    mme_above = evaluate_mme_gate(total_score=2223.15, errors=0, unparsed=1, claim_lossless=True)
    codes = _codes_of(doc, only_errors=True)
    ec = 2 if (int(doc.exit_code) == 2 and int(mme_above.exit_code) == 0) else 0
    return CaseExecutionResult(ec, codes, "Mooncake PD BLNHC blocked & MME +3.12sigma upper tail PASS")


def _green_009_betting_cs_and_proof_match() -> CaseExecutionResult:
    cs = evaluate_sequential_agreement([1] * 285 + [0] * 15, population_size=2374, alpha=0.01, floor_rate=0.90)
    b = BenchArmMetrics(arm="base", host_profile="320vcpu_a3_910c", concurrency=8, tok_s=240.0, tpot_ms=11.5)
    c = BenchArmMetrics(arm="cand", host_profile="320vcpu_a3_910c", concurrency=8, tok_s=261.44, tpot_ms=10.68)
    proof = {"harness_sha256": "aaaa" * 16, "dataset_sha256": "1111" * 16}
    rep = compare_bench_runs([b], [c], baseline_proof=proof, candidate_proof=proof)
    ok = (cs["decision"] == "PASS") and (int(rep.exit_code) == 0)
    return CaseExecutionResult(0 if ok else 2, _codes_of(rep, only_errors=True), "betting CS PASS + tri-digest proof match")


def _green_008_bundle_manifest_and_verify() -> CaseExecutionResult:
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        for sub in ("images", "code", "datasets", "docs"):
            (root / sub).mkdir()
        (root / "images" / "IMAGE_DIGEST.txt").write_text("image=test\ndigest=sha256:abc\n", encoding="utf-8")
        (root / "docs" / "inference_delivery_overview_for_human.md").write_text("# OK\n", encoding="utf-8")
        res = build_bundle_manifest(root, release_tag="v1_2_sdk_test", git_sha="deadbeef")
        ver = verify_release_bundle(root)
    ok = (not res["missing_subdirs"]) and (int(ver.exit_code) == 0)
    return CaseExecutionResult(0 if ok else 2, _codes_of(ver, only_errors=True), "bundle manifest + SHA256 verify PASS")


def _green_007_full_dual_pkg_plugin_allowlist() -> CaseExecutionResult:
    full = "infer_rsi,ascend_model,ascend_model_loader,ascend_service_profiling,ascend_kv_connector"
    rep = run_preflight_doctor(
        DoctorRequest(
            spec_mode="mtp",
            driver_version="25.5.1",
            cann_version="",
            max_num_seqs=16,
            decode_cg_max=16,
            is_pd=True,
        ),
        env=_clean_env(VLLM_PLUGINS=full),
    )
    return CaseExecutionResult(int(rep.exit_code), _codes_of(rep), "full dual-pkg VLLM_PLUGINS allowlist PASS")


def _red_003_aclgraph_cliff() -> CaseExecutionResult:
    rep = run_preflight_doctor(
        DoctorRequest(spec_mode="mtp", max_num_seqs=64, decode_cg_max=16),
        env=_clean_env(),
    )
    return CaseExecutionResult(int(rep.exit_code), _codes_of(rep), "decode_cg_max < max_num_seqs blocked")


def _red_004_driver_2613_dmtp() -> CaseExecutionResult:
    rep = run_preflight_doctor(
        DoctorRequest(spec_mode="dmtp", driver_version="26.1.3", max_num_seqs=12, decode_cg_max=16),
        env=_clean_env(),
    )
    return CaseExecutionResult(int(rep.exit_code), _codes_of(rep), "Driver 26.1.3 + dmtp blocked")


def _red_005_pd_dmtp_v1() -> CaseExecutionResult:
    rep = run_preflight_doctor(
        DoctorRequest(spec_mode="dmtp", is_pd=True, max_num_seqs=12, decode_cg_max=16),
        env=_clean_env(),
    )
    return CaseExecutionResult(int(rep.exit_code), _codes_of(rep), "V1 PD-DMTP without C8 blocked")


def _red_006_dmtp_batched_4096() -> CaseExecutionResult:
    rep = run_preflight_doctor(
        DoctorRequest(spec_mode="dmtp", max_num_seqs=12, decode_cg_max=16, max_num_batched_tokens=4096),
        env=_clean_env(),
    )
    return CaseExecutionResult(int(rep.exit_code), _codes_of(rep), "DMTP batched>2048 blocked")


def _red_007_c8_missing_real_page_kv() -> CaseExecutionResult:
    rep = audit_spec_config(
        SpecConfig(method="dmtp", backend="c8_headfold", draft_kv_dtype="int8", real_page_kv=False, driver_version="25.5.1")
    )
    return CaseExecutionResult(int(rep.exit_code), _codes_of(rep, only_errors=True), "C8 without REAL_PAGE_KV blocked")


def _red_008_pd_fa3_0x2a() -> CaseExecutionResult:
    rep = audit_spec_config(
        SpecConfig(method="dmtp", backend="fa3", pd_mode=True, driver_version="25.5.1")
    )
    return CaseExecutionResult(int(rep.exit_code), _codes_of(rep, only_errors=True), "PD + FA3 0x2a blocked")


def _red_009_rope_geometry_mismatch() -> CaseExecutionResult:
    # mrope_section=(11, 11, 10) needs rotary_dim >= 2 * sum = 64 -> head_dim=64 requires prf=1.0 (0.5 -> 32 crashes!)
    safe_prf = compute_safe_partial_rotary_factor(64, (11, 11, 10))
    if int(64 * 0.5) < 2 * sum((11, 11, 10)) and safe_prf == 1.0:
        return CaseExecutionResult(2, ("SPEC_ROPE_DIM_MISMATCH",), f"caught 0.5->32 vs safe prf={safe_prf}")
    return CaseExecutionResult(0, (), "failed to detect RoPE geometry mismatch")


def _red_010_cross_host_bench_mix() -> CaseExecutionResult:
    b = BenchArmMetrics(arm="base", host_profile="320vcpu_a3_910c", concurrency=8, tok_s=261.44, tpot_ms=11.0)
    c = BenchArmMetrics(arm="cand", host_profile="192vcpu_a3_910c", concurrency=8, tok_s=202.80, tpot_ms=14.0)
    rep = compare_bench_arms(b, c)
    return CaseExecutionResult(int(rep.exit_code), _codes_of(rep, only_errors=True), "cross-host comparison blocked")


def _red_011_mme_gate_and_lossless() -> CaseExecutionResult:
    hard = evaluate_mme_gate(total_score=2110.0, errors=0, claim_lossless=False)
    lossless = evaluate_mme_gate(total_score=2155.0, errors=0, claim_lossless=True)
    codes = _codes_of(hard, only_errors=True) + _codes_of(lossless, only_errors=True)
    ec = 2 if (int(hard.exit_code) == 2 and int(lossless.exit_code) == 2) else 0
    return CaseExecutionResult(ec, codes, "MME -3% hard breach & -2sigma breach blocked")


def _red_012_soak_rss_leak() -> CaseExecutionResult:
    samples = [
        SoakSample(elapsed_s=0.0, requests=0, rss_mb=12000.0),
        SoakSample(elapsed_s=1800.0, requests=1000, rss_mb=12413.5),
        SoakSample(elapsed_s=3600.0, requests=2000, rss_mb=12827.0),
    ]
    rep = analyze_rss_soak(samples, headroom_gb=64.0, sla_hours=168.0)
    return CaseExecutionResult(int(rep.exit_code), _codes_of(rep, only_errors=True), "RSS leak TTE < 168h blocked")


def _red_013_fingerprint_drift() -> CaseExecutionResult:
    base = capture_env_fingerprint()
    mutated = copy.deepcopy(base)
    mutated["components"]["cann_version"] = "9.9.9-simulated-drift"
    rep = diff_fingerprints(base, mutated)
    codes = (rep["error_code"],) if rep.get("error_code") else ()
    return CaseExecutionResult(3 if rep["drifted"] else 0, codes, "CANN version drift -> INFER-RSI-E008")


def _red_014_sanitize_leak() -> CaseExecutionResult:
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "leaked.md"
        # Assemble synthetic violation dynamically so this test module stays 100% clean under sanitize_guard.
        p.write_text("host=" + "10." + "20." + "30." + "40" + " path=/" + "Users" + "/demo/work\n", encoding="utf-8")
        rep = scan_sanitization([p])
    return CaseExecutionResult(int(rep.exit_code), _codes_of(rep), "IP & local path leak blocked")


def _red_023_sigkill_fuser_launcher_hazards() -> CaseExecutionResult:
    bad_script = "#!/usr/bin/env bash\npkill -9 -f 'vllm serve'\nfuser -v /dev/davinci0\n"
    rep = audit_launcher_script(bad_script, label="bad_cleanup.sh")
    return CaseExecutionResult(int(rep.exit_code), _codes_of(rep, only_errors=True), "SIGKILL & fuser hazards blocked")


def _red_024_post_capture_static_kernel_stall() -> CaseExecutionResult:
    log_txt = (
        "[op_compiler] static kernel compile start\n"
        "INFO: Application startup complete.\n"
        'INFO: 127.0.0.1:51118 - "POST /v1/chat/completions HTTP/1.1" 200 OK\n'
        "[op_compiler] static kernel compile start\n"
    )
    rep = audit_decode_runtime_log(log_txt, label="decode_0.log")
    return CaseExecutionResult(
        int(rep.exit_code),
        _codes_of(rep, only_errors=True),
        "post-capture static-kernel compile stall blocked",
    )


def _red_025_special_think_tokens_missing_reasoning_parser() -> CaseExecutionResult:
    tok_cfg = {
        "added_tokens_decoder": {
            "248068": {"content": "<think>", "special": True},
            "248069": {"content": "</think>", "special": True},
        }
    }
    rep = audit_reasoning_parser_config(tok_cfg, reasoning_parser="", enable_thinking=True, label="qwen4-o17")
    return CaseExecutionResult(
        int(rep.exit_code),
        _codes_of(rep, only_errors=True),
        "special </think> without --reasoning-parser blocked",
    )


def _green_001_320vcpu_crown_v23() -> CaseExecutionResult:
    rep = run_preflight_doctor(
        DoctorRequest(spec_mode="mtp", driver_version="25.5.1", cann_version="", max_num_seqs=16, decode_cg_max=16),
        env=_clean_env(),
    )
    return CaseExecutionResult(int(rep.exit_code), _codes_of(rep), "320vcpu Crown V23.1 hygiene PASS")


def _green_002_192vcpu_multicell_sweet_spot() -> CaseExecutionResult:
    plan = advise_deployment(ScenarioSpec(host_profile="192vcpu_a3_910c", workload="prod_pd"))
    ok = ("3P+1D" in plan.topology) and any("1.49x" in w for w in plan.warnings)
    return CaseExecutionResult(0 if ok else 2, (), f"192vcpu routed -> {plan.topology}")


def _green_003_c8_real_page_kv_safe() -> CaseExecutionResult:
    rep = audit_spec_config(
        SpecConfig(method="dmtp", backend="c8_headfold", draft_kv_dtype="int8", real_page_kv=True, pd_mode=True, driver_version="25.5.1")
    )
    return CaseExecutionResult(int(rep.exit_code), _codes_of(rep, only_errors=True), "C8 + REAL_PAGE_KV + FA3=0 PASS")


def _green_004_same_host_bench_compare() -> CaseExecutionResult:
    b = BenchArmMetrics(arm="base", host_profile="320vcpu_a3_910c", concurrency=8, tok_s=240.0, tpot_ms=11.5)
    c = BenchArmMetrics(arm="cand", host_profile="320vcpu_a3_910c", concurrency=8, tok_s=261.44, tpot_ms=10.68)
    rep = compare_bench_arms(b, c)
    return CaseExecutionResult(int(rep.exit_code), _codes_of(rep, only_errors=True), "same-host delta PASS")


def _green_005_certified_mme_and_soak() -> CaseExecutionResult:
    mme = evaluate_mme_gate(total_score=2169.01, errors=0, claim_lossless=True)
    soak = analyze_rss_soak(
        [
            SoakSample(elapsed_s=0.0, requests=0, rss_mb=12000.0),
            SoakSample(elapsed_s=600.0, requests=15000, rss_mb=12020.0),
            SoakSample(elapsed_s=1363.8, requests=30000, rss_mb=12045.0),
        ],
        headroom_gb=64.0, sla_hours=168.0,
    )
    ec = max(int(mme.exit_code), int(soak.exit_code))
    return CaseExecutionResult(ec, _codes_of(mme, only_errors=True) + _codes_of(soak, only_errors=True), "Crown V23.1 MME + Soak PASS")


def _green_006_clean_fingerprint_and_hygiene() -> CaseExecutionResult:
    base = capture_env_fingerprint()
    diff = diff_fingerprints(base, base)
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "clean.md"
        p.write_text("Certified Qwen4-35B-A3B 3P+1D Crown V23.1 report (261.44 tok/s/die).\n", encoding="utf-8")
        san = scan_sanitization([p])
    ok = (not diff["drifted"]) and (int(san.exit_code) == 0)
    return CaseExecutionResult(0 if ok else 2, _codes_of(san), "fingerprint match + clean hygiene PASS")


BUILTIN_POSTMORTEM_CASES: tuple[PostmortemCase, ...] = (
    PostmortemCase("RED-001", "RED", "advisor", "Partial VLLM_PLUGINS=ascend drops ascend_model", "192-TierD / PR#27156", (2,), ("VLLM-PLUGINS-PARTIAL",), _red_001_partial_plugins),
    PostmortemCase("RED-002", "RED", "advisor", "Comma-space VLLM_PLUGINS='ascend, ascend_model' skips ascend_model", "PR#27156 review", (2,), ("VLLM-PLUGINS-PARTIAL",), _red_002_whitespace_plugins),
    PostmortemCase("RED-003", "RED", "advisor", "Decode ACLGraph ceiling < max_num_seqs causes latency cliff", "INFER-RSI-E006 / 192-TierB", (2,), ("INFER-RSI-E006",), _red_003_aclgraph_cliff),
    PostmortemCase("RED-004", "RED", "advisor", "HDK Driver 26.1.3 unstable under DMTP (507035)", "INFER-RSI-E007 / new1", (2,), ("INFER-RSI-E007",), _red_004_driver_2613_dmtp),
    PostmortemCase("RED-005", "RED", "advisor", "V1 PD-DMTP blocked without C8_HeadFold", "INFER-RSI-E003 / 3-Walls", (2,), ("INFER-RSI-E003",), _red_005_pd_dmtp_v1),
    PostmortemCase("RED-006", "RED", "advisor", "Standalone DMTP batched>2048 risks early_eos / 507035", "INFER-RSI-E004 / TierA", (2,), ("INFER-RSI-E004",), _red_006_dmtp_batched_4096),
    PostmortemCase("RED-007", "RED", "spec", "C8_HeadFold without REAL_PAGE_KV causes 1020 MiB FIA copy OOM", "V2 Track-C Arm1", (2,), ("SPEC_C8_REQUIRES_REAL_PAGE_KV",), _red_007_c8_missing_real_page_kv),
    PostmortemCase("RED-008", "RED", "spec", "Disaggregated PD with DFLASH_FA3=1 triggers 0x2a", "Mooncake PD 0x2a", (2,), ("SPEC_FA3_MOONCAKE_0X2A",), _red_008_pd_fa3_0x2a),
    PostmortemCase("RED-009", "RED", "spec", "Draft head_dim=64 partial_rotary_factor=0.5 RoPE mismatch", "V2 Draft-Studio", (2,), ("SPEC_ROPE_DIM_MISMATCH",), _red_009_rope_geometry_mismatch),
    PostmortemCase("RED-010", "RED", "bench", "Cross-host 320vcpu vs 192vcpu delta mixing forbidden", "Multi-Host Isolation", (2,), ("BENCH_HOST_PROFILE_MISMATCH",), _red_010_cross_host_bench_mix),
    PostmortemCase("RED-011", "RED", "verify", "MME -3% hard drop and outside ±2sigma lossless claim blocked", "MME Lossless Gate", (2,), ("VERIFY_MME_HARD_GATE", "VERIFY_MME_LOSSLESS_BAND"), _red_011_mme_gate_and_lossless),
    PostmortemCase("RED-012", "RED", "verify", "Unbounded ACLNN cache +827 MB/h RSS leak breaches 168h TTE", "INFER-RSI-E005 / Soak", (2,), ("VERIFY_SOAK_TTE",), _red_012_soak_rss_leak),
    PostmortemCase("RED-013", "RED", "ops", "Stack/CANN SHA-256 drift triggers INFER-RSI-E008 Action Card", "INFER-RSI-E008 / Seal", (3,), ("INFER-RSI-E008",), _red_013_fingerprint_drift),
    PostmortemCase("RED-014", "RED", "ops", "Private IP or local path leak blocked by sanitization redline", "Git Redline Guard", (2,), ("OPS_PRIVATE_IPV4",), _red_014_sanitize_leak),
    PostmortemCase("RED-015", "RED", "advisor", "Dual-package VLLM_PLUGINS=infer_rsi drops general plugins", "192-TierD #207", (2,), ("VLLM-PLUGINS-PARTIAL",), _red_015_dual_pkg_platform_only_plugins),
    PostmortemCase("RED-016", "RED", "ops", "Employee ID literal blocked by sanitization redline", "Git/GitHub Privacy Guard", (2,), ("OPS_EMPLOYEE_ID",), _red_016_employee_id_leak),
    PostmortemCase("RED-017", "RED", "trace", "Wrapper-only PyTorch Profiler trace flagged instead of false 100% compute PASS", "old SDK E2E", (1,), ("TRACE_EMPTY_WRAPPER_ONLY",), _red_017_wrapper_only_trace_false_pass),
    PostmortemCase("RED-018", "RED", "advisor", "Unsupported CANN<9.2 & strict HDK driver drift blocked at pre-flight", "Env Preflight Seal", (2,), ("ENV-CANN-UNSUPPORTED", "ENV-DRIVER-DRIFT"), _red_018_env_cann_and_strict_driver_drift),
    PostmortemCase("RED-019", "RED", "bench", "Bench harness/dataset digest drift and output repetition loops blocked", "Anti-Reward-Hacking V1.3", (2,), ("BENCH_HARNESS_DRIFT", "BENCH_DATASET_DRIFT"), _red_019_bench_proof_drift_and_degenerate_output),
    PostmortemCase("RED-020", "RED", "ops", "Floating :nightly container tag blocked in certified release bundle", "Image Repro Guard", (2,), ("OPS_BUNDLE_MUTABLE_IMAGE",), _red_020_mutable_nightly_bundle_tag),
    PostmortemCase("RED-021", "RED", "advisor", "Hybrid APC MBT=2048 Mamba block truncation & 3x cold-JIT TTFT spike caught", "O3B / O2 Discovery", (2,), ("INFER-RSI-E009", "ANOMALY_COLD_JIT_CONTAMINATION"), _red_021_mamba_chunk_truncation_and_cold_jit),
    PostmortemCase("RED-022", "RED", "advisor", "Mooncake PD BLNHC layout blocked & MME >+2sigma passes lossless gate", "O4 / ArmE Discovery", (2,), ("INFER-RSI-E010",), _red_022_mooncake_pd_nhd_layout_and_mme_upper_tail),
    PostmortemCase("RED-023", "RED", "ops", "SIGKILL (52GB driver HBM leak) & fuser (SFS D-state) hazards blocked", "HDK 26.1.3 #253 / old SFS", (2,), ("INFER-RSI-E011",), _red_023_sigkill_fuser_launcher_hazards),
    PostmortemCase("RED-024", "RED", "ops", "Post-capture live-serving static_kernel_compile 35s stall detected", "O9 6P+2D / PR#28", (2,), ("INFER-RSI-E012",), _red_024_post_capture_static_kernel_stall),
    PostmortemCase("RED-025", "RED", "ops", "Thinking mode without --reasoning-parser silently strips special </think>", "O17 Qwen4 MME", (2,), ("INFER-RSI-E013",), _red_025_special_think_tokens_missing_reasoning_parser),
    PostmortemCase("GREEN-001", "GREEN", "advisor", "320vcpu 3P+1D Crown V23.1 certified hygiene passes", "Crown V23.1", (0,), (), _green_001_320vcpu_crown_v23),
    PostmortemCase("GREEN-002", "GREEN", "advisor", "192vcpu prod PD routes to multi-cell 3P+1D sweet spot", "192vcpu TierB", (0,), (), _green_002_192vcpu_multicell_sweet_spot),
    PostmortemCase("GREEN-003", "GREEN", "spec", "C8_HeadFold + REAL_PAGE_KV + FA3=0 passes spec doctor", "V2 Track-C PD", (0,), (), _green_003_c8_real_page_kv_safe),
    PostmortemCase("GREEN-004", "GREEN", "bench", "Same-host 320vcpu bench compare passes cleanly", "Same-Host Bench", (0,), (), _green_004_same_host_bench_compare),
    PostmortemCase("GREEN-005", "GREEN", "verify", "Crown V23.1 MME 2169.01 + Soak TTE 427.69h passes", "99.99% Cert", (0,), (), _green_005_certified_mme_and_soak),
    PostmortemCase("GREEN-006", "GREEN", "ops", "Unchanged stack fingerprint & clean docs pass ops gate", "Clean Release", (0,), (), _green_006_clean_fingerprint_and_hygiene),
    PostmortemCase("GREEN-007", "GREEN", "advisor", "Full 5-plugin dual-package VLLM_PLUGINS allowlist passes PD doctor", "192-TierD #207", (0,), (), _green_007_full_dual_pkg_plugin_allowlist),
    PostmortemCase("GREEN-008", "GREEN", "ops", "Bundle with images/IMAGE_DIGEST.txt passes manifest & SHA256 verify", "old SDK E2E", (0,), (), _green_008_bundle_manifest_and_verify),
    PostmortemCase("GREEN-009", "GREEN", "verify", "Finite-population betting CS and tri-digest bench proof match pass", "Anti-Reward-Hacking V1.3", (0,), (), _green_009_betting_cs_and_proof_match),
)
