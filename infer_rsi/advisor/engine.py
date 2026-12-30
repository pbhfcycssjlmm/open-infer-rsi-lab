# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Pre-deployment Scenario Advisor and Pre-flight System Doctor SDK engine."""

from __future__ import annotations

import os
import re
from collections.abc import Mapping

from infer_rsi.advisor.schema import DeploymentPlan, DoctorRequest, ScenarioSpec
from infer_rsi.core.profiles import ModelProfile, get_profile
from infer_rsi.core.types import CheckFinding, ReportEnvelope, Severity
from infer_rsi.ops.fingerprint import _detect_cann_version, _detect_driver_version

CERTIFIED_DRIVER_VERSION = "25.5.1"
CERTIFIED_CANN_VERSION = "9.3.0.P253"
MIN_CANN_MAJOR_MINOR = (9, 2)
_VER_PAIR_RE = re.compile(r"(\d+)\.(\d+)")

REQUIRED_ENV_HYGIENE: dict[str, str] = {
    "ACLNN_CACHE_LIMIT": "2048",
    "MALLOC_ARENA_MAX": "4",
    "MALLOC_TRIM_THRESHOLD_": "131072",
}


def _normalize_ver(raw: str) -> str:
    txt = (raw or "").strip()
    if not txt or txt.lower() in ("unavailable", "none", "unknown"):
        return ""
    if "=" in txt:
        txt = txt.split("=", 1)[1].strip()
    return txt


def _parse_major_minor(ver: str) -> tuple[int, int] | None:
    m = _VER_PAIR_RE.search(ver or "")
    return (int(m.group(1)), int(m.group(2))) if m else None


def check_mamba_chunk_alignment(
    max_num_batched_tokens: int,
    mamba_block_size: int = 1152,
    *,
    max_model_len: int = 65536,
    enable_prefix_caching: bool = True,
) -> CheckFinding | None:
    """Detect silent prefill chunk truncation under hybrid Mamba/GDN prefix caching."""
    if not enable_prefix_caching or mamba_block_size <= 1 or max_num_batched_tokens < mamba_block_size:
        return None
    eff = (max_num_batched_tokens // mamba_block_size) * mamba_block_size
    if max_model_len <= eff:
        return None
    wasted = max_num_batched_tokens - eff
    waste_ratio = wasted / max_num_batched_tokens
    if waste_ratio < 0.15:
        return None
    rec = eff + mamba_block_size
    rec2 = eff + 2 * mamba_block_size
    sev = Severity.ERROR if waste_ratio >= 0.30 else Severity.WARN
    return CheckFinding(
        code="INFER-RSI-E009",
        severity=sev,
        title="Mamba block alignment truncates prefill chunk budget",
        message=(
            f"Hybrid APC clips max_num_batched_tokens={max_num_batched_tokens} to "
            f"effective chunk {eff} (mamba_block_size={mamba_block_size}, "
            f"{waste_ratio * 100.0:.1f}% unused per step; risks ~1.9x cold-prefill TTFT regression)."
        ),
        remediation=(
            f"Set --max-num-batched-tokens {rec} (or {rec2}) to align with mamba_block_size={mamba_block_size}."
        ),
        evidence={
            "max_num_batched_tokens": max_num_batched_tokens,
            "mamba_block_size": mamba_block_size,
            "effective_chunk": eff,
            "waste_pct": round(waste_ratio * 100.0, 2),
            "recommended_mbt": rec,
        },
    )


def advise_deployment(
    scenario: ScenarioSpec,
    *,
    profile: str | ModelProfile = "qwen4-35b-a3b",
) -> DeploymentPlan:
    """Deterministically route a 5-axis scenario to a verified Atlas A3 serving plan."""
    prof = get_profile(profile) if isinstance(profile, str) else profile
    hp = scenario.host_profile.strip().lower()
    drv = scenario.driver_version.strip()
    wl = scenario.workload.strip().lower()
    c = max(1, int(scenario.concurrency))
    ml = max(1024, int(scenario.max_model_len))
    warnings: list[str] = []
    blocked: list[str] = []
    dmtp_ok = not drv.startswith("26.1.")
    if not dmtp_ok:
        warnings.append("INFER-RSI-E007: HDK Driver 26.1.x triggers 507035 on DMTP; DMTP auto-excluded.")

    base_env = dict(REQUIRED_ENV_HYGIENE, INFER_RSI_GDN_INDEX_RACE_GUARD="1")
    blk_flag = f"--block-size {prof.default_block_size}"

    if wl in ("ultra_long", "tier_d", "tier_d_ultralong") or ml > 131072:
        tier = "Tier D (Ultra-Long Context 128K-1M)"
        topo = "3P+1D Crown V23.1" if hp == "320vcpu_a3_910c" else "Multi-Cell 3P+1D Crown V23.1"
        spec_mode, k = "mtp", 2
        expected = (
            "1.14M KV tok/die (1M ctx 1.09x headroom)"
            if hp == "320vcpu_a3_910c"
            else "202.8 tok/s/die (192vcpu isolated)"
        )
        flags = [blk_flag, "--max-num-batched-tokens 8192"]
        env = dict(base_env, INFER_RSI_AUTO_SYNC_CG="1")
        blocked.append("DMTP disqualified for max_model_len > 65536 without V2 All-SWA+C8.")
    elif wl in ("prod_pd", "tier_b", "tier_b_prod_pd") or ml > 65536:
        spec_mode, k = "mtp", 2
        env = dict(base_env, INFER_RSI_AUTO_SYNC_CG="1")
        if hp == "192vcpu_a3_910c":
            tier = "Tier B (Mixed PD Production · 192vcpu Sweet Spot)"
            topo = "Multi-Cell 3P+1D Crown V23.1 (4 dies/cell; prefer 2x 3P+1D over 6P+2D)"
            expected = "202.8 goodput tok/s/die (811.2 tok/s per 4-die cell, TPOT P95 34.0ms)"
            flags = ["DECODE_STATIC_KERNEL=0", "DECODE_GPU_MEM_UTIL=0.90"]
            warnings.append("192vcpu scaling note: single 6P+2D dilutes to 150.97 tok/s/die (1.49x); scale via 3P+1D cells.")
        else:
            tier = "Tier B (Mixed PD Production · 320vcpu Certified)"
            topo = "6P+2D Crown V13/V23.1 (8 Dies)" if c >= 32 else "3P+1D Crown V23.1 (low-latency/soak) or V22 (peak QPS)"
            expected = "247-261.44 tok/s/die (C=1 9.34ms, 1.442M tok/MW, 99.99% Soak PASS)"
            flags = [blk_flag]
        blocked.append("INFER-RSI-E003: V1 PD-DMTP disqualified (FA3xMooncake 0x2a; use V2 C8_HeadFold in R&D).")
    elif wl in ("mm_longin", "val100", "tier_a", "tier_a_mm_longin") and dmtp_ok:
        spec_mode, k = "dmtp", (3 if c <= 8 else 2)
        tier = "Tier A (Multimodal Long-Input Standalone <=64K)"
        topo = f"1-Die dmtp-cf K={k}"
        expected = "88.4 / 203.4 / 265.5 / 309.5 tok/s (c=1/4/8/12, 320vcpu)"
        flags = [blk_flag, "--max-num-batched-tokens 2048"]
        env = dict(
            base_env,
            VLLM_ASCEND_ENABLE_DMTP="1",
            VLLM_ASCEND_DMTP_DECOUPLED_K="1",
            VLLM_ASCEND_DMTP_MERGE_SWA_KV_GROUPS="1",
        )
    elif wl in ("general_6domain", "specbench", "tier_c", "tier_c_general_6dom") and c == 1 and dmtp_ok:
        spec_mode, k = "dmtp", 3
        tier = "Tier C (General 6-Domain c=1 Latency-First <=64K)"
        topo = "1-Die dmtp-cf K=3 (wins 5/6 domains at c=1)"
        expected = "92.4 tok/s (9.28ms TPOT; math 7.76ms, rag 8.77ms)"
        flags = [blk_flag, "--max-num-batched-tokens 2048"]
        env = dict(
            base_env,
            VLLM_ASCEND_ENABLE_DMTP="1",
            VLLM_ASCEND_DMTP_DECOUPLED_K="1",
            VLLM_ASCEND_DMTP_MERGE_SWA_KV_GROUPS="1",
        )
    else:
        spec_mode, k = "mtp", 1
        tier = "Tier C (c>=4) / Safe Standalone Default (Native MTP=1)"
        topo = "1-Die Native MTP=1 (zero external draft weights, 5x KV pool)"
        expected = "237.0 / 347.5 / 417.3 tok/s (c=4/8/12 SpecBench)"
        flags = [blk_flag, "--max-num-batched-tokens 2048"]
        env = base_env

    return DeploymentPlan(
        profile=prof.name,
        inputs=ScenarioSpec(hp, drv, ml, wl, c),
        tier=tier,
        topology=topo,
        spec_mode=spec_mode,
        num_speculative_tokens=k,
        expected_yield=expected,
        mandatory_flags=flags,
        mandatory_env=env,
        warnings=warnings,
        blocked_alternatives=blocked,
    )


def run_preflight_doctor(
    req: DoctorRequest,
    *,
    profile: str | ModelProfile = "qwen4-35b-a3b",
    env: Mapping[str, str] | None = None,
) -> ReportEnvelope:
    """Audit environment hygiene, plugins, ACLGraph ceiling, and DMTP guardrails."""
    prof = get_profile(profile) if isinstance(profile, str) else profile
    e = dict(os.environ) if env is None else dict(env)
    findings: list[CheckFinding] = []

    plugins = e.get("VLLM_PLUGINS")
    if plugins is not None:
        # Match vllm.envs.VLLM_PLUGINS exact parsing (split(",") without stripping
        # whitespace, so "ascend, ascend_model" skips ascend_model). Both 'ascend'
        # and 'infer_rsi' filter general_plugins as well, so dual-package containers
        # must include the full general plugin allowlist.
        pset = set(plugins.split(","))
        plat = "infer_rsi" if "infer_rsi" in pset else ("ascend" if "ascend" in pset else "")
        if plat:
            full_list = f"{plat},ascend_model,ascend_model_loader,ascend_service_profiling,ascend_kv_connector"
            missing_req = [p for p in ("ascend_model",) if p not in pset]
            if req.is_pd and "ascend_kv_connector" not in pset:
                missing_req.append("ascend_kv_connector")
            if missing_req:
                findings.append(
                    CheckFinding(
                        code="VLLM-PLUGINS-PARTIAL",
                        severity=Severity.ERROR,
                        title="Incomplete VLLM_PLUGINS drops required Ascend general plugins",
                        message=f"VLLM_PLUGINS={plugins!r} enables {plat!r} but misses {missing_req} (watch whitespace).",
                        remediation=f"Unset VLLM_PLUGINS (single-package) or set exact zero-space list: VLLM_PLUGINS={full_list}",
                    )
                )
            else:
                missing_gen = [
                    p for p in ("ascend_model_loader", "ascend_service_profiling", "ascend_kv_connector")
                    if p not in pset
                ]
                if missing_gen:
                    findings.append(
                        CheckFinding(
                            code="VLLM-PLUGINS-INCOMPLETE-GENERAL",
                            severity=Severity.WARN,
                            title="VLLM_PLUGINS omits Ascend general plugins",
                            message=f"VLLM_PLUGINS={plugins!r} omits {missing_gen}, which disables custom loader/KV connector/profiling.",
                            remediation=f"Set full zero-space allowlist: VLLM_PLUGINS={full_list}",
                        )
                    )

    aclnn = e.get("ACLNN_CACHE_LIMIT", "").strip()
    if not aclnn or (aclnn.isdigit() and int(aclnn) > 4096):
        findings.append(
            CheckFinding(
                code="INFER-RSI-E005",
                severity=Severity.WARN,
                title="Unbounded ACLNN cache risks host RSS growth",
                message=f"ACLNN_CACHE_LIMIT={aclnn or 'unset(10000)'} risks +827 MB/h RSS under dynamic shapes.",
                remediation="export ACLNN_CACHE_LIMIT=2048 MALLOC_ARENA_MAX=4 MALLOC_TRIM_THRESHOLD_=131072",
            )
        )

    if req.decode_cg_max is not None and req.decode_cg_max < req.max_num_seqs:
        findings.append(
            CheckFinding(
                code="INFER-RSI-E006",
                severity=Severity.ERROR,
                title="Decode ACLGraph capture ceiling below max_num_seqs",
                message=f"decode_cg_max={req.decode_cg_max} < max_num_seqs={req.max_num_seqs}.",
                remediation=f"Set decode_cudagraph_capture_request_sizes max >= {req.max_num_seqs} or INFER_RSI_AUTO_SYNC_CG=1.",
            )
        )

    mamba_align = check_mamba_chunk_alignment(
        req.max_num_batched_tokens,
        req.mamba_block_size,
        max_model_len=req.max_model_len,
        enable_prefix_caching=req.enable_prefix_caching,
    )
    if mamba_align is not None:
        findings.append(mamba_align)

    if req.is_pd:
        kv_layout = e.get("VLLM_KV_CACHE_LAYOUT", "").strip().upper()
        if kv_layout in ("NHD", "BLNHC", "LBNHC"):
            findings.append(
                CheckFinding(
                    code="INFER-RSI-E010",
                    severity=Severity.ERROR,
                    title="NHD/BLNHC KV layout incompatible with Mooncake PD on multi-KV-head TP=1",
                    message=(
                        f"VLLM_KV_CACHE_LAYOUT={kv_layout} crashes MooncakeConnectorV2 "
                        "('NHD requires exactly one KV head per TP rank') on GQA models (e.g. Qwen4 TP=1)."
                    ),
                    remediation="export VLLM_KV_CACHE_LAYOUT=BLHNC on both Prefill and Decode ranks.",
                )
            )
        elif req.enable_prefix_caching and kv_layout not in ("BLHNC", "HND", "LBHNC"):
            findings.append(
                CheckFinding(
                    code="INFER-RSI-E010",
                    severity=Severity.WARN,
                    title="Unset VLLM_KV_CACHE_LAYOUT risks BLNHC fallback on vLLM 0.35.0+ Mooncake PD",
                    message=(
                        "vLLM 0.35.0 MooncakeConnector returns legacy 'HND' (LBHNC), which falls back to "
                        "BLNHC (NHD) on block-outermost models unless vllm#59594 or VLLM_KV_CACHE_LAYOUT=BLHNC is set."
                    ),
                    remediation="export VLLM_KV_CACHE_LAYOUT=BLHNC on both Prefill and Decode ranks.",
                )
            )

    drv_raw = _detect_driver_version() if req.driver_version.strip().lower() == "auto" else req.driver_version
    cann_raw = _detect_cann_version() if req.cann_version.strip().lower() == "auto" else req.cann_version
    drv = _normalize_ver(drv_raw)
    cann = _normalize_ver(cann_raw)
    spec_mode = req.spec_mode.strip().lower()
    drift_sev = Severity.ERROR if req.strict_env else Severity.WARN

    if req.strict_env and (not drv or not cann):
        findings.append(
            CheckFinding(
                code="ENV-STACK-UNAVAILABLE",
                severity=Severity.ERROR,
                title="Strict environment check cannot detect HDK Driver or CANN",
                message=f"driver={drv or 'unavailable'}, cann={cann or 'unavailable'} under --strict-env.",
                remediation="Run inside the certified Atlas A3 container with /usr/local/Ascend/driver mounted, or drop --strict-env for offline dry-runs.",
            )
        )
    if cann:
        mm = _parse_major_minor(cann)
        if mm is not None and mm < MIN_CANN_MAJOR_MINOR:
            findings.append(
                CheckFinding(
                    code="ENV-CANN-UNSUPPORTED",
                    severity=Severity.ERROR,
                    title=f"CANN {cann} below minimum supported 9.2+",
                    message=f"Detected CANN {cann} (< 9.2); certified baseline is {CERTIFIED_CANN_VERSION}.",
                    remediation=f"Upgrade container image to certified CANN {CERTIFIED_CANN_VERSION} (quay.io/ascend/vllm-ascend:qwen4-35b-a3b-a3).",
                )
            )
        elif cann != CERTIFIED_CANN_VERSION:
            findings.append(
                CheckFinding(
                    code="ENV-CANN-DRIFT",
                    severity=drift_sev,
                    title="CANN version differs from certified release baseline",
                    message=f"Detected CANN {cann} vs certified {CERTIFIED_CANN_VERSION}; certified SLA is not guaranteed without re-verification.",
                    remediation="Run `infer-rsi ops fingerprint check --lockfile RELEASE_FINGERPRINT_SEAL.json` and re-run smoke verification.",
                )
            )

    dmtp_drv_blocked = spec_mode == "dmtp" and drv.startswith("26.1.")
    if drv and drv != CERTIFIED_DRIVER_VERSION and not dmtp_drv_blocked:
        findings.append(
            CheckFinding(
                code="ENV-DRIVER-DRIFT",
                severity=drift_sev,
                title="HDK Driver differs from certified release baseline",
                message=f"Detected HDK Driver {drv} vs certified {CERTIFIED_DRIVER_VERSION}; certified SLA is not guaranteed without re-verification.",
                remediation="Use certified HDK Driver 25.5.1 or run same-host smoke + fingerprint verification before promotion.",
            )
        )

    if spec_mode == "dmtp":
        if dmtp_drv_blocked:
            findings.append(
                CheckFinding(
                    code="INFER-RSI-E007",
                    severity=Severity.ERROR,
                    title="DMTP unstable on HDK Driver 26.1.x",
                    message=f"Driver {drv} hits error 507035 under DMTP.",
                    remediation="Use Driver 25.5.1 or switch to Non-DMTP MTP.",
                )
            )
        if req.is_pd and e.get("VLLM_ASCEND_DMTP_C8_HEADFOLD", "0") != "1":
            findings.append(
                CheckFinding(
                    code="INFER-RSI-E003",
                    severity=Severity.ERROR,
                    title="PD-DMTP blocked without C8_HeadFold",
                    message="V1 PD-DMTP hits FA3xMooncake 0x2a and loses 2.9x to Crown V22.",
                    remediation="Use Non-DMTP 3P+1D Crown V23.1 (or opt-in V2 C8_HeadFold for R&D).",
                )
            )
        if req.max_model_len > 65536 and e.get("VLLM_ASCEND_DMTP_REAL_PAGE_KV", "0") != "1":
            findings.append(
                CheckFinding(
                    code="INFER-RSI-E002",
                    severity=Severity.ERROR,
                    title="DMTP context exceeds 65536 without REAL_PAGE_KV",
                    message=f"max_model_len={req.max_model_len} exceeds V1 DMTP KV pool ceiling.",
                    remediation="Use Non-DMTP Crown V23.1, or enable VLLM_ASCEND_DMTP_REAL_PAGE_KV=1 + All-SWA.",
                )
            )
        if req.max_num_batched_tokens > 2048:
            findings.append(
                CheckFinding(
                    code="INFER-RSI-E004",
                    severity=Severity.ERROR,
                    title="Standalone DMTP batched tokens > 2048 risks early_eos",
                    message=f"max_num_batched_tokens={req.max_num_batched_tokens} > 2048.",
                    remediation="Set --max-num-batched-tokens 2048.",
                )
            )
        if e.get("VLLM_ASCEND_DMTP_MERGE_SWA_KV_GROUPS", "0") != "1":
            findings.append(
                CheckFinding(
                    code="INFER-RSI-E002",
                    severity=Severity.ERROR,
                    title="Missing VLLM_ASCEND_DMTP_MERGE_SWA_KV_GROUPS=1",
                    message="Unmerged DMTP SWA layers fragment the KV pool.",
                    remediation="export VLLM_ASCEND_DMTP_MERGE_SWA_KV_GROUPS=1",
                )
            )

    return ReportEnvelope.from_findings(
        domain="advisor",
        action="doctor",
        findings=findings,
        profile=prof.name,
        host_profile=req.host_profile,
        data={
            "request": req.to_dict(),
            "resolved_env": {
                "driver_version": drv or "unavailable",
                "cann_version": cann or "unavailable",
                "certified_driver": CERTIFIED_DRIVER_VERSION,
                "certified_cann": CERTIFIED_CANN_VERSION,
                "strict_env": req.strict_env,
            },
        },
    )


class DeploymentAdvisor:
    """High-level SDK facade for pre-deployment scenario routing & system doctor."""

    def __init__(self, profile: str | ModelProfile = "qwen4-35b-a3b") -> None:
        self.profile = get_profile(profile) if isinstance(profile, str) else profile

    def advise(self, scenario: ScenarioSpec) -> DeploymentPlan:
        return advise_deployment(scenario, profile=self.profile)

    def doctor(self, req: DoctorRequest, *, env: Mapping[str, str] | None = None) -> ReportEnvelope:
        return run_preflight_doctor(req, profile=self.profile, env=env)
