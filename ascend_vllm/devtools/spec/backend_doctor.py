# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Deterministic speculative-decoding backend, PD, driver, and ACLGraph auditor."""

from __future__ import annotations

from collections.abc import Mapping

from ascend_vllm.devtools.core.profiles import ModelProfile, get_profile
from ascend_vllm.devtools.core.types import CheckFinding, ReportEnvelope, Severity
from ascend_vllm.devtools.spec.schema import SpecConfig

_TRUE = {"1", "true", "on", "yes"}


def _env_true(env: Mapping[str, str], key: str) -> bool:
    return (env.get(key) or "").strip().lower() in _TRUE


def audit_spec_config(
    cfg: SpecConfig,
    *,
    profile: ModelProfile | str = "qwen4-35b-a3b",
    env: Mapping[str, str] | None = None,
) -> ReportEnvelope:
    """Audit a speculative-decoding configuration against Atlas A3 silicon guardrails."""
    prof = get_profile(profile) if isinstance(profile, str) else profile
    findings: list[CheckFinding] = []
    method = cfg.method.strip().lower()
    backend = cfg.backend.strip().lower()
    connector = cfg.kv_connector.strip().lower()

    # Rule 1: FA3 x MooncakeConnectorV2 0x2a ACLGraph crash wall
    if backend == "fa3" and (cfg.pd_mode or "mooncake" in connector):
        findings.append(
            CheckFinding(
                code="SPEC_FA3_MOONCAKE_0X2A",
                severity=Severity.ERROR,
                title="FA3 draft backend conflicts with Mooncake PD (0x2a)",
                message=(
                    "Enabling DFlash FA3 under MooncakeConnectorV2 PD triggers LightningIndexerV2Metadata "
                    "0x2a during FULL ACLGraph capture on Atlas A3."
                ),
                evidence={"backend": backend, "pd_mode": cfg.pd_mode, "kv_connector": cfg.kv_connector},
                remediation=(
                    "Set VLLM_ASCEND_DMTP_DFLASH_FA3=0 and switch to VLLM_ASCEND_DMTP_C8_HEADFOLD=1 "
                    "(or default FIA backend) for Mooncake PD."
                ),
            )
        )
    else:
        findings.append(
            CheckFinding(
                code="SPEC_FA3_MOONCAKE_0X2A",
                severity=Severity.OK,
                title="Draft backend / PD compatibility",
                message=f"Backend '{backend}' has no known Mooncake 0x2a conflict (pd_mode={cfg.pd_mode}).",
            )
        )

    # Rule 2: Driver 26.1.3 DMTP 507035 caveat
    if method == "dmtp" and cfg.driver_version.startswith("26.1."):
        findings.append(
            CheckFinding(
                code="SPEC_DRIVER_507035",
                severity=Severity.ERROR,
                title="DMTP unstable on HDK Driver 26.1.x (error 507035)",
                message="DMTP composite tail exhibits error 507035 on Driver 26.1.3; certified pin is 25.5.1.",
                evidence={"method": method, "driver_version": cfg.driver_version},
                remediation="Run DMTP on HDK 25.5.1 hosts, or switch to Non-DMTP (MTP=1) on Driver 26.1.x.",
            )
        )

    # Rule 3: C8_HeadFold hardware geometry & GQA<=64 check
    if backend == "c8_headfold":
        bad_gqa = cfg.draft_num_kv_heads <= 0 or (cfg.draft_num_heads % cfg.draft_num_kv_heads != 0)
        gqa_eff = (
            (cfg.draft_num_heads // cfg.draft_num_kv_heads) * cfg.draft_query_slots
            if not bad_gqa
            else -1
        )
        if bad_gqa or cfg.draft_head_dim not in (128, 256) or gqa_eff > 64 or cfg.draft_query_slots <= 0:
            findings.append(
                CheckFinding(
                    code="SPEC_C8_HEADFOLD_GEOMETRY",
                    severity=Severity.ERROR,
                    title="Invalid C8_HeadFold geometry for native CANN FIA INT8",
                    message=(
                        f"Head-fold requires NQ%NKV==0, head_dim in (128,256), and GQA_eff=(NQ/NKV)*SQ<=64 "
                        f"(got NQ={cfg.draft_num_heads}, NKV={cfg.draft_num_kv_heads}, SQ={cfg.draft_query_slots}, "
                        f"D={cfg.draft_head_dim}, GQA_eff={gqa_eff})."
                    ),
                    evidence={"gqa_eff": gqa_eff, "head_dim": cfg.draft_head_dim},
                    remediation="Ensure NQ=16, NKV=2, SQ<=8 (GQA_eff<=64), and head_dim in {128, 256}.",
                )
            )
        else:
            findings.append(
                CheckFinding(
                    code="SPEC_C8_HEADFOLD_GEOMETRY",
                    severity=Severity.OK,
                    title="C8_HeadFold geometry valid",
                    message=f"Folded NQ_eff={cfg.draft_num_heads * cfg.draft_query_slots}, GQA_eff={gqa_eff}<=64, D={cfg.draft_head_dim}.",
                )
            )
        if not cfg.real_page_kv:
            findings.append(
                CheckFinding(
                    code="SPEC_C8_REQUIRES_REAL_PAGE_KV",
                    severity=Severity.ERROR,
                    title="C8_HeadFold requires REAL_PAGE_KV contiguous layout",
                    message=(
                        "Running C8_HeadFold without VLLM_ASCEND_DMTP_REAL_PAGE_KV=1 triggers "
                        "non-contiguous interleaved (K,V) views and ~1,020 MiB FIA copy OOM."
                    ),
                    evidence={"backend": backend, "real_page_kv": cfg.real_page_kv},
                    remediation="Enable VLLM_ASCEND_DMTP_REAL_PAGE_KV=1 alongside VLLM_ASCEND_DMTP_C8_HEADFOLD=1.",
                )
            )

    # Rule 4: Decoupled-K flag required for DMTP 2 <= K < 7
    if method == "dmtp" and 2 <= cfg.k < 7 and not cfg.decoupled_k:
        findings.append(
            CheckFinding(
                code="SPEC_DECOUPLED_K_REQUIRED",
                severity=Severity.ERROR,
                title="DMTP K<7 requires VLLM_ASCEND_DMTP_DECOUPLED_K=1",
                message=f"Configured DMTP K={cfg.k} (<7) without decoupled-K enabled; 8-slot draft will mismatch.",
                evidence={"k": cfg.k, "decoupled_k": cfg.decoupled_k},
                remediation="Export VLLM_ASCEND_DMTP_DECOUPLED_K=1 (and VLLM_ASCEND_DMTP_WIDTH8_PROBE=1).",
            )
        )

    # Rule 5: ACLGraph decode capture ceiling
    if cfg.decode_cg_max_reqs is not None and cfg.decode_cg_max_reqs < cfg.max_num_seqs:
        findings.append(
            CheckFinding(
                code="SPEC_ACLGRAPH_DECODE_CAP",
                severity=Severity.WARN,
                title="Decode ACLGraph max_reqs below max_num_seqs",
                message=(
                    f"decode_cg_max_reqs={cfg.decode_cg_max_reqs} < max_num_seqs={cfg.max_num_seqs}; "
                    f"batches above {cfg.decode_cg_max_reqs} silently fall back to eager."
                ),
                evidence={
                    "decode_cg_max_reqs": cfg.decode_cg_max_reqs,
                    "max_num_seqs": cfg.max_num_seqs,
                    "req_tokens": cfg.max_num_seqs * (cfg.k + 1),
                },
                remediation=f"Set max_decode_cudagraph_capture_requests >= {cfg.max_num_seqs}.",
            )
        )

    # Rule 6: Draft HIDDEN KV padding waste
    if method == "dmtp" and not cfg.real_page_kv:
        findings.append(
            CheckFinding(
                code="SPEC_KV_PADDING_WASTE",
                severity=Severity.WARN,
                title="Draft private KV layers paying 9x-18x page_size_padded overhead",
                message="Without VLLM_ASCEND_DMTP_REAL_PAGE_KV=1, each draft layer reserves full QSA page bytes.",
                remediation="Enable VLLM_ASCEND_DMTP_REAL_PAGE_KV=1 (and VLLM_ASCEND_DMTP_MERGE_SWA_KV_GROUPS=1).",
            )
        )

    # Rule 7: Extra Full-Attention draft KV group notice
    if method == "dmtp" and cfg.full_attention_layers > 0:
        findings.append(
            CheckFinding(
                code="SPEC_FULL_ATTN_KV_GROUP",
                severity=Severity.INFO,
                title="Draft includes Full-Attention layer(s)",
                message=(
                    f"{cfg.full_attention_layers} full-attention draft layer(s) allocate an extra full-context "
                    "KV group; V2 All-SWA (full_attention_layer_ids=[]) recovers +1.5x-2.1x KV pool."
                ),
            )
        )

    # Rule 8 & 9: Live process env checks (VLLM_PLUGINS trap + C8/FA3 mutual exclusion)
    if env is not None:
        raw_plugins = env.get("VLLM_PLUGINS")
        if raw_plugins is not None:
            pset = set(raw_plugins.split(","))
            plat = "ascend_vllm" if "ascend_vllm" in pset else ("ascend" if "ascend" in pset else "")
            missing = [p for p in ("ascend_model",) if plat and p not in pset]
            if plat and cfg.pd_mode and "ascend_kv_connector" not in pset:
                missing.append("ascend_kv_connector")
            if missing:
                full_list = f"{plat},ascend_model,ascend_model_loader,ascend_service_profiling,ascend_kv_connector"
                findings.append(
                    CheckFinding(
                        code="SPEC_ENV_PLUGINS_TRAP",
                        severity=Severity.ERROR,
                        title=f"VLLM_PLUGINS={plat} drops required vllm.general_plugins",
                        message=f"VLLM_PLUGINS={raw_plugins!r} misses {missing} (watch whitespace around commas).",
                        evidence={"VLLM_PLUGINS": raw_plugins, "missing": missing},
                        remediation=f"Run `unset VLLM_PLUGINS` or set exact zero-space list: VLLM_PLUGINS={full_list}",
                    )
                )
        if _env_true(env, "VLLM_ASCEND_DMTP_C8_HEADFOLD") and _env_true(env, "VLLM_ASCEND_DMTP_DFLASH_FA3"):
            findings.append(
                CheckFinding(
                    code="SPEC_C8_FA3_MUTUAL_EXCLUSION",
                    severity=Severity.ERROR,
                    title="C8_HeadFold and DFlash FA3 cannot both be enabled",
                    message="Both VLLM_ASCEND_DMTP_C8_HEADFOLD=1 and VLLM_ASCEND_DMTP_DFLASH_FA3=1 are set.",
                    remediation="Set VLLM_ASCEND_DMTP_DFLASH_FA3=0 when enabling VLLM_ASCEND_DMTP_C8_HEADFOLD=1.",
                )
            )

    return ReportEnvelope.from_findings(
        domain="spec",
        action="doctor",
        findings=findings,
        profile=prof.name,
        host_profile=cfg.host_profile,
        data={"config": cfg.to_dict()},
    )
