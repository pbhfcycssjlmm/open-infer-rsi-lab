# SPDX-License-Identifier: Apache-2.0
"""Single-Source-of-Truth Optimal Engine & Router Profile + Cross-HW Parity Guard.

Architecture rule:
  1. Maintain ONE universal `COMMON_OPTIMAL_PROFILE` shared across all hardware platforms.
  2. Per-hardware overrides live ONLY in `HW_DELTA_OVERRIDES`, and EVERY delta MUST carry
     an explicit `reason` + `evidence` string so legacy workarounds never silently linger.
  3. `audit_runner_config_parity()` mechanically checks registered hardware runners so a
     proven optimization (e.g. ECCPUConnector, TASK_QUEUE_ENABLE=1, HBM Engram) can NEVER
     be applied to one platform and forgotten on another.
"""
from __future__ import annotations

import copy
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class ProfileDelta:
    value: Any
    reason: str
    evidence: str


COMMON_OPTIMAL_PROFILE: dict[str, Any] = {
    "engine": {
        "enable_chunked_prefill": True,
        "enable_prefix_caching": True,
        "enable_mamba_shared_prefix_checkpoint": True,
        "mamba_ssm_cache_dtype": "bfloat16",
        "kv_cache_layout": "BLHNC",
        "engram_cpu_offload": False,
        "ec_cpu_bytes": 2147483648,
        "scheduling_policy": "priority",
        "speculative_method": "mtp",
        "num_speculative_tokens": 1,
        "prefill_max_num_batched_tokens": 16384,
        "decode_max_num_batched_tokens": 8192,
        "decode_max_num_seqs": 128,
        "multistream_overlap_shared_expert": True,
    },
    "env": {
        "OMP_NUM_THREADS": "4",
        "GBSA_PAGE_SIZE": "128",
        "ASCEND_ENABLE_USE_FABRIC_MEM": "1",
        "HCCL_BUFFSIZE": "1024",
        "TASK_QUEUE_ENABLE": "1",
        "ACLNN_CACHE_LIMIT": "2048",
        "VLLM_KV_CACHE_LAYOUT": "BLHNC",
        "VLLM_ASCEND_GDN_PREFILL_VFIRST_FALSE": "1",
        "VLLM_ASCEND_MOONCAKE_KV_BOTH": "1",
        "VLLM_ASCEND_HC_DECOMPOSED_ACLGRAPH": "1",
        "VLLM_ASCEND_HC_DECOMPOSED_PERSISTENT": "1",
        "VLLM_ASCEND_HC_DECOMPOSED_MAX_ROWS": "1024",
        "VLLM_ASCEND_PREFILL_MTP_ATTN_ONLY": "1",
        "VLLM_ASCEND_PREFILL_MTP_KV_ONLY": "1",
    },
    "router": {
        "routing_policy": "p_balanced",
        "min_prefix_hash_bytes": 512,
        "auto_fanout_concentration": 0.33,
        "auto_fanout_disarm": 0.22,
        "prefill_backup_depth": 2,
        "enable_dual_ledger_prefix": True,
        "enable_adaptive_prefill_cost": True,
        "link_backoff_secs": 15,
        "auto_rebind_sustain_ticks": 8,
        "auto_rebind_drain_cooldown_mult": 0.0,
    },
}

HW_DELTA_OVERRIDES: dict[str, dict[str, dict[str, ProfileDelta]]] = {
    "atlas_a3_910c": {
        "engine": {
            "kv_backend": ProfileDelta("mooncake_hccs", "910C intra/inter-node Mooncake HCCS/RDMA transport", "CC-Bench v2.1 A3 5P+3D"),
            "enable_npugraph_ex": ProfileDelta(False, "dav-2201 uses native ACLGraph FULL_DECODE_ONLY (npugraph_ex off)", "A3 Stage B-E 4s capture"),
            "engram_cpu_offload": ProfileDelta(True, "64GB HBM cannot hold 19.34 GiB Engram table without starving KV cache (24.46 -> 5.12 GiB)", "A3 Wave 1 KV log 2026-12-26"),
            "prefill_max_num_batched_tokens": ProfileDelta(6400, "On 910C (376 TFLOPS), 6400 = 10x640 aligns with Mamba/GDN 640-token checkpoint boundaries for zero truncation waste while avoiding 16K convoy HoL blocking", "A3 16-Die 4-point inverted-U: 5120(S60B 69.42 med) < 6400(S61A 69.91 C med #1! / 8s 67.40 C) > 8192(S59B 69.33 high) >> 16384(S60A 62.99, mixed 59.2%)"),
            "encoder_cudagraph_token_budgets": ProfileDelta([256, 512, 1024, 4096, 8192], "5-bucket ViT ACLGraph adds 256/512 small-resolution buckets eliminating 4.27x padding waste on 320x180 (240-patch) frames", "A3 16-Die ViT-5B S58C/S59A adv_mm +6..+7 pts (82.59-84.31 A, 6r 83.45 A), S59B unlocks all-8 conf=high (max_sp=11.03%)"),
            "multistream_overlap_shared_expert": ProfileDelta(False, "On 910C kv_both swing dies, shared-expert overlap creates stream contention during Prefill chunks outweighing Decode TPOT gain", "A3 S22 80.71A vs S23 multistream=1 78.33B"),
            "gdn_internal_prefill_checkpoints": ProfileDelta("pure_p", "Enable internal GDN prefill checkpoints exclusively on pure kv_producer dies (never kv_both swing dies) for A3 shared-prefix acceleration", "A3 16-Die S54B 69.31 C med vs S53A 68.17 C med (+1.14 pts); inverse on A5 S41 (-1.40 pts)"),
            "weight_nz_mode": ProfileDelta(0, "910C small-M W8A8_NZ can regress; keep ND unless standby/ablation verified", "open-op-wiki A3 NZ audit"),
        },
        "env": {
            "VLLM_ASCEND_QSA_META_TRITON": ProfileDelta("1", "Eliminates QSA metadata host sync on 910C", "A3 Stage C"),
            "VLLM_ASCEND_MTP_BUF_OUTSIDE_COMPILE": ProfileDelta("1", "Prevents ACLGraph recapture on MTP buffers", "A3 Stage B"),
            "VLLM_ASCEND_MTP_W8A8_LM_HEAD": ProfileDelta("1", "Quantized MTP lm_head saves 910C HBM BW", "vllm-ascend#27990"),
            "VLLM_ASCEND_HC_DECOMPOSED_PREFILL_MIN_ROWS": ProfileDelta("2048", "Calibrated 910C persistent TextGR prefill crossover (+1.94 pts, 7/8 subdatasets faster)", "vllm-ascend#28171 + A3 S22 80.71A vs S19 78.77B"),
            "VLLM_ASCEND_GDN_PREFILL_VFIRST_FALSE": ProfileDelta("0", "On 910C (arch22), state_v_first=False boundary transpose regresses end-to-end score; gated off on A3 via HardwareProfile", "A3 16-Die S50A (vfirst=1) 62.51 vs S50B (vfirst=0) 63.06 (-0.55 pts); positive only on A5 (-31.9% GDN prefill)"),
        },
        "router": {
            "prefill_affinity_max_slack": ProfileDelta(4, "Balanced prefix affinity and Zipf hotspot spreading at c=48", "A3 S19/S22 c=48"),
            "auto_rebind_cooldown_secs": ProfileDelta(10, "Matches 910C drain latency", "A3 v5 12 rebinds 0 err"),
            "auto_rebind_d_overload_reqs": ProfileDelta(32, "Prevents premature P->D flips on 910C at c=48 (d=24 starved hotspot/tidal prefill)", "A3 S19/S22 d=32 vs S21r d=24"),
            "swing_count": ProfileDelta(2, "Tightening 16-Die kv_both swing cards to 2 unlocks 10 pure_p dies with gdn_ckpt + PureMtpOpt + 1.53 GiB KV; 4-point inverted-U peaks at SWING=2", "A3 16-Die SWING=6(68.72 6r) -> 3(68.89) -> 2(S57A+S57B 6r 69.53 C; +ViT-5B+MBT6400 S61A 69.91 C med #1!) -> 1(S58A 68.93 C, -0.76)"),
            "decode_tpot_slo_ms": ProfileDelta(35.0, "A3 910C decode TPOT SLA guardrail", "A3 CC-Bench v2.1"),
        },
    },
    "atlas_a5_950dt": {
        "engine": {
            "kv_backend": ProfileDelta("memfabric_device_urma", "950DT native MemFabric DEVICE_URMA KV transfer", "A5 CC-Bench v2.1"),
            "enable_npugraph_ex": ProfileDelta(False, "v0.36.0 dav-3510 uses native ACLGraph FULL_DECODE_ONLY (npugraph_ex=False avoids graph fallback overhead)", "A5 v0.36.0 S36 76.57B & S42 76.13B (0 err)"),
            "ec_cpu_bytes": ProfileDelta(0, "950DT ViT is 3x faster than 910C so ECCPUConnector CPU serialization hurts Decode TPOT more than caching saves", "A5 S6v4 EC=0 85.29A vs EC=2GB 81.08A (+3.85 pts); A3 inverse EC=2GB +9.06 pts"),
            "weight_nz_mode": ProfileDelta(2, "950DT FRACTAL_NZ accelerates GEMM (set 0 only on /sleep standby)", "A5 MME+CCv2.1"),
        },
        "env": {
            "VLLM_ASCEND_HC_DECOMPOSED_PERSISTENT": ProfileDelta("1", "950DT persistent TextGR 2D-burst kernel (2.87x; +7.13 pts A5 / +8.78 pts A3)", "vllm-ascend#28171 + A5 S6v4 vs S8b"),
            "VLLM_ASCEND_HC_DECOMPOSED_MAX_ROWS": ProfileDelta("1024", "Optimal 950DT TextGR row threshold", "vllm-ascend#28171"),
            "VLLM_ASCEND_HC_DECOMPOSED_PREFILL_MIN_ROWS": ProfileDelta("2048", "Calibrated 950DT persistent TextGR prefill crossover matching PRESET=s36_champion", "A5 v0.36.0 S36 76.57B & S42 76.13B"),
            "VLLM_ASCEND_QSA_META_TRITON": ProfileDelta("1", "Pure AI Core Triton QSA metadata removes host sync on 950DT", "A5 v0.36.0 S42 Tput 73.24 / Eff 67.88 / mm 93.24 S (50.99 QPS)"),
            "VLLM_ASCEND_MTP_W8A8_LM_HEAD": ProfileDelta("1", "Quantized MTP lm_head on Decode", "A5 5P+3D"),
        },
        "router": {
            "prefill_affinity_max_slack": ProfileDelta(4, "c=112 optimal balance between prefix stickiness and Zipf hotspot spreading", "A5 Wave 4 bracket: slack=4 85.34A > slack=6 84.39A > slack=2 83.90A"),
            "auto_rebind_sustain_ticks": ProfileDelta(4, "FastTidal 2s sustain matches 950DT 12-15s tidal waves (+8.3pp/+29.2% QPS tidal)", "A5 Wave 8-10: S13c 84.44A & v0.36.0 S36/S42 ft=4/4"),
            "auto_rebind_cooldown_secs": ProfileDelta(4, "FastTidal 4s cooldown enables responsive P<->D tracking without thrashing", "A5 Wave 8-10: S13c/S14c & v0.36.0 S36/S42 0 errors"),
            "auto_rebind_d_overload_reqs": ProfileDelta(36, "v0.36.0 950DT inverted-U sweet spot at d_reqs=36 matching PRESET=s36_champion", "A5 v0.36.0 S36 76.57B & S42 76.13B (0 err)"),
            "decode_tpot_slo_ms": ProfileDelta(25.0, "A5 950DT decode TPOT SLA guardrail", "A5 CC-Bench v2.1"),
        },
    },
    "nvidia_h800_141g": {
        "engine": {
            "kv_backend": ProfileDelta("nixl_nvlink", "H800 NVLink/RDMA NIXL PD KV transfer", "H800 5P+3D NixlConnector 6-arm suite"),
            "quantization": ProfileDelta("fp8", "Native H800 FP8 TensorCore weights", "H800 CC-Bench v2.1"),
        },
        "env": {},
        "router": {
            "prefill_affinity_max_slack": ProfileDelta(4, "Balanced prefix affinity matching H800 5P+3D multimodal baseline", "H800 5P+3D NixlConnector 78.69 B 0-err"),
            "auto_rebind_cooldown_secs": ProfileDelta(8, "Fast tidal response", "H800 5P+3D NixlConnector S4 c=64 79.71B (+13.48 vs DP=8 c=64)"),
            "auto_rebind_d_overload_reqs": ProfileDelta(36, "High-concurrency decode threshold", "H800 DP=8 c=112 83.49A vs 5P+3D c=112 77.63B"),
            "decode_tpot_slo_ms": ProfileDelta(25.0, "Standard online TPOT guardrail", "H800 CC-Bench v2.1"),
        },
    },
}


def resolve_optimal_profile(hw_key: str) -> dict[str, Any]:
    """Return merged optimal profile (COMMON_OPTIMAL_PROFILE + audited HW_DELTA_OVERRIDES)."""
    if hw_key not in HW_DELTA_OVERRIDES:
        raise ValueError(f"Unknown hardware profile {hw_key!r}; expected one of {sorted(HW_DELTA_OVERRIDES)}")
    merged = copy.deepcopy(COMMON_OPTIMAL_PROFILE)
    deltas = HW_DELTA_OVERRIDES[hw_key]
    for section, mapping in deltas.items():
        merged.setdefault(section, {})
        for k, delta in mapping.items():
            if not delta.reason.strip() or not delta.evidence.strip():
                raise ValueError(f"HW delta {hw_key}.{section}.{k} missing mandatory reason/evidence")
            merged[section][k] = delta.value
    return merged


def audit_runner_config_parity(repo_root: Path) -> list[dict[str, str]]:
    """Mechanically detect missing common optimal capabilities in registered hardware runners."""
    findings: list[dict[str, str]] = []
    runners_dir = repo_root / "infer_rsi" / "bench" / "runners"
    checks: list[tuple[str, str, str]] = [
        ("ECCPUConnector", "EC_CPU_BYTES / ECCPUConnector", "Missing multimodal vision encoder cache causes ViT recomputation."),
        ("TASK_QUEUE_ENABLE=1", "TASK_QUEUE_ENABLE=1", "Missing Ascend async task queue increases host launch overhead."),
        ("EFFECTIVE_ENV", "EFFECTIVE_ENV launch fingerprint", "Missing EFFECTIVE_ENV fingerprint risks silent parameter omission across arms."),
    ]
    for hw_name, fname in (("atlas_a3_910c", "a3_cc_ladder.sh"), ("atlas_a5_950dt", "a5_cc_ladder.sh")):
        fpath = runners_dir / fname
        if not fpath.is_file():
            continue
        txt = fpath.read_text(encoding="utf-8", errors="ignore")
        for needle, label, impact in checks:
            if needle not in txt and needle.replace('"', '\\"') not in txt:
                findings.append({
                    "severity": "should_fix",
                    "code": "RUNNER_CONFIG_PARITY_DRIFT",
                    "title": f"{fname} ({hw_name}) missing common optimal knob: {label}",
                    "detail": f"{impact} Align {fname} with COMMON_OPTIMAL_PROFILE in infer_rsi/ops/optimal_profiles.py.",
                })
    h800_path = runners_dir / "h800_cc_ladder.sh"
    if h800_path.is_file():
        h800_txt = h800_path.read_text(encoding="utf-8", errors="ignore")
        h800_checks = [
            ("EFFECTIVE_ENV", "EFFECTIVE_ENV launch fingerprint", "Missing EFFECTIVE_ENV fingerprint risks silent parameter omission across H800 arms."),
            ("VLLM_SSM_CONV_STATE_LAYOUT=DS", "VLLM_SSM_CONV_STATE_LAYOUT=DS", "Missing DS SSM conv-state layout breaks Qwen4 hybrid GDN parity on CUDA."),
            ("--mm-warmup-per-prefill", "MM_WARMUP_PER_PREFILL unified warmup", "Missing multimodal warmup flag breaks cross-hardware multimodal warmup fairness parity."),
        ]
        for needle, label, impact in h800_checks:
            if needle not in h800_txt:
                findings.append({
                    "severity": "should_fix",
                    "code": "RUNNER_CONFIG_PARITY_DRIFT",
                    "title": f"h800_cc_ladder.sh (nvidia_h800_141g) missing common optimal knob: {label}",
                    "detail": f"{impact} Align h800_cc_ladder.sh with infer_rsi/ops/optimal_profiles.py.",
                })
    return findings
