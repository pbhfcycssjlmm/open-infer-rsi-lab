# SPDX-License-Identifier: Apache-2.0
"""Single-Source-of-Truth Optimal Engine & Router Profile Template + Cross-HW Parity Guard.

Clean-slate template: model-specific calibrated numbers have been cleared.
Populate `COMMON_OPTIMAL_PROFILE` and `HW_DELTA_OVERRIDES` with single-variable
verified settings and evidence from your target hardware and model.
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
        "scheduling_policy": "priority",
        "prefill_max_num_batched_tokens": 8192,
        "decode_max_num_batched_tokens": 8192,
        "decode_max_num_seqs": 128,
    },
    "env": {
        "OMP_NUM_THREADS": "4",
        "TASK_QUEUE_ENABLE": "1",
    },
    "router": {
        "routing_policy": "round_robin",
        "prefill_affinity_max_slack": 4,
        "link_backoff_secs": 15,
    },
}

HW_DELTA_OVERRIDES: dict[str, dict[str, dict[str, ProfileDelta]]] = {
    "atlas_a3_910c": {
        "engine": {
            "kv_backend": ProfileDelta(
                "tbd",
                "Template placeholder: calibrate KV transport for target deployment",
                "TBD - fill after single-variable verification",
            ),
        },
        "env": {},
        "router": {
            "decode_tpot_slo_ms": ProfileDelta(
                35.0,
                "Default online decode TPOT guardrail template",
                "TBD - calibrate against target SLA",
            ),
        },
    },
    "atlas_a5_950dt": {
        "engine": {
            "kv_backend": ProfileDelta(
                "tbd",
                "Template placeholder: calibrate KV transport for target deployment",
                "TBD - fill after single-variable verification",
            ),
        },
        "env": {},
        "router": {
            "decode_tpot_slo_ms": ProfileDelta(
                25.0,
                "Default online decode TPOT guardrail template",
                "TBD - calibrate against target SLA",
            ),
        },
    },
    "nvidia_h800_141g": {
        "engine": {
            "kv_backend": ProfileDelta(
                "tbd",
                "Template placeholder: calibrate KV transport for target deployment",
                "TBD - fill after single-variable verification",
            ),
        },
        "env": {},
        "router": {
            "decode_tpot_slo_ms": ProfileDelta(
                25.0,
                "Default online decode TPOT guardrail template",
                "TBD - calibrate against target SLA",
            ),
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
    """Mechanically detect missing common telemetry/hygiene hooks in registered hardware runners."""
    findings: list[dict[str, str]] = []
    runners_dir = repo_root / "infer_rsi" / "bench" / "runners"
    checks: list[tuple[str, str, str]] = [
        ("TASK_QUEUE_ENABLE=1", "TASK_QUEUE_ENABLE=1", "Missing Ascend async task queue increases host launch overhead."),
        ("EFFECTIVE_ENV", "EFFECTIVE_ENV launch fingerprint", "Missing EFFECTIVE_ENV fingerprint risks silent parameter omission across arms."),
    ]
    for hw_name, fname in (("atlas_a3_910c", "a3_cc_ladder.sh"), ("atlas_a5_950dt", "a5_cc_ladder.sh")):
        fpath = runners_dir / fname
        if not fpath.is_file():
            continue
        txt = fpath.read_text(encoding="utf-8", errors="ignore")
        for needle, label, impact in checks:
            if needle not in txt and needle.replace('"', '\"') not in txt:
                findings.append({
                    "severity": "should_fix",
                    "code": "RUNNER_CONFIG_PARITY_DRIFT",
                    "title": f"{fname} ({hw_name}) missing common knob: {label}",
                    "detail": f"{impact} Align {fname} with COMMON_OPTIMAL_PROFILE in infer_rsi/ops/optimal_profiles.py.",
                })
    h800_path = runners_dir / "h800_cc_ladder.sh"
    if h800_path.is_file():
        h800_txt = h800_path.read_text(encoding="utf-8", errors="ignore")
        for needle, label, impact in (
            ("EFFECTIVE_ENV", "EFFECTIVE_ENV launch fingerprint", "Missing EFFECTIVE_ENV fingerprint risks silent parameter omission across H800 arms."),
            ("--mm-warmup-per-prefill", "MM_WARMUP_PER_PREFILL unified warmup", "Missing multimodal warmup flag breaks cross-hardware multimodal warmup fairness parity."),
        ):
            if needle not in h800_txt:
                findings.append({
                    "severity": "should_fix",
                    "code": "RUNNER_CONFIG_PARITY_DRIFT",
                    "title": f"h800_cc_ladder.sh (nvidia_h800_141g) missing common knob: {label}",
                    "detail": f"{impact} Align h800_cc_ladder.sh with infer_rsi/ops/optimal_profiles.py.",
                })
    return findings
