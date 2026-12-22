# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
#
# Prior-Art Attribution:
#   - Spec-Bench 6-domain prompt taxonomy (MT-Bench, Translation, Summarization,
#     QA, Math Reasoning, RAG): adapted from hemingkx/Spec-Bench (Apache-2.0,
#     Xia et al., ACL 2024 Findings).
#   - Multi-concurrency serving throughput & acceptance-length methodology:
#     inspired by SPEED-Bench (MLSys 2026).
"""SpecBench stratified dataset utilities, Prometheus AL math, and parity auditing."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

from ascend_vllm.devtools.core.types import CheckFinding, ReportEnvelope, Severity

MT_SUBCATS = frozenset(
    {"writing", "roleplay", "reasoning", "math", "coding", "extraction", "stem", "humanities"}
)


def normalize_domain(category: str) -> str:
    """Map fine-grained MT-Bench subcategories to the canonical Spec-Bench 6-domain set."""
    cat = (category or "general").strip().lower()
    return "mt_bench" if cat in MT_SUBCATS else cat


def load_specbench_dataset(path: str | Path, *, per_domain: int = 0) -> list[dict[str, Any]]:
    """Load Spec-Bench (turns/category) or generic (prompt/problem) JSONL deterministically."""
    src = Path(path)
    by_dom: dict[str, list[dict[str, Any]]] = {}
    for idx, raw in enumerate(src.read_text(encoding="utf-8").splitlines()):
        line = raw.strip()
        if not line:
            continue
        obj = json.loads(line)
        turns = obj.get("turns")
        prompt = str(turns[0] if isinstance(turns, list) and turns else obj.get("prompt") or obj.get("problem") or "")
        if not prompt:
            continue
        dom = normalize_domain(str(obj.get("domain") or obj.get("category") or "general"))
        by_dom.setdefault(dom, []).append({"id": obj.get("question_id", idx), "domain": dom, "prompt": prompt})
    rows: list[dict[str, Any]] = []
    for dom in sorted(by_dom):
        bucket = by_dom[dom]
        rows.extend(bucket[:per_domain] if per_domain > 0 else bucket)
    return rows


def compute_acceptance_from_counters(
    before: dict[str, float],
    after: dict[str, float],
    *,
    k: int | None = None,
) -> dict[str, float]:
    """Compute exact Prometheus-delta drafts, accepted tokens, AL, and acceptance rate."""
    drafts = sum(v for key, v in after.items() if "num_drafts_total" in key) - sum(
        v for key, v in before.items() if "num_drafts_total" in key
    )
    accepted = sum(v for key, v in after.items() if "num_accepted_tokens_total" in key) - sum(
        v for key, v in before.items() if "num_accepted_tokens_total" in key
    )
    draft_tokens = sum(v for key, v in after.items() if "num_draft_tokens_total" in key) - sum(
        v for key, v in before.items() if "num_draft_tokens_total" in key
    )
    al = (1.0 + accepted / drafts) if drafts > 0 else 0.0
    if draft_tokens > 0:
        ar = accepted / draft_tokens
    elif drafts > 0 and k and k > 0:
        ar = accepted / (drafts * k)
    else:
        ar = 0.0
    return {
        "drafts": float(max(0.0, drafts)),
        "accepted_tokens": float(max(0.0, accepted)),
        "acceptance_length": round(al, 4),
        "acceptance_rate": round(ar, 4),
    }


def compare_greedy_parity(
    ref_texts: list[str],
    cand_texts: list[str],
    *,
    prefix_chars: int = 3,
    min_exact_ratio: float = 0.75,
    min_prefix_ratio: float = 0.80,
) -> ReportEnvelope:
    """Compare greedy candidate outputs against a BF16 reference with exact & prefix-N metrics."""
    n = min(len(ref_texts), len(cand_texts))
    if n == 0:
        raise ValueError("ref_texts and cand_texts must both be non-empty")
    exact = 0
    prefix_ok = 0
    diffs: list[dict[str, Any]] = []
    for i in range(n):
        a, b = ref_texts[i], cand_texts[i]
        if a == b:
            exact += 1
            prefix_ok += 1
            continue
        if a[:prefix_chars] == b[:prefix_chars]:
            prefix_ok += 1
        div_idx = next((j for j, (ca, cb) in enumerate(zip(a, b)) if ca != cb), min(len(a), len(b)))
        diffs.append(
            {
                "index": i,
                "first_diff_char": div_idx,
                "ref_snippet": a[max(0, div_idx - 12) : div_idx + 28],
                "cand_snippet": b[max(0, div_idx - 12) : div_idx + 28],
            }
        )
    exact_ratio = exact / float(n)
    prefix_ratio = prefix_ok / float(n)
    findings = [
        CheckFinding(
            code="SPEC_PARITY_EXACT",
            severity=Severity.OK if exact_ratio >= min_exact_ratio else Severity.WARN,
            title="Greedy exact-match parity",
            message=f"Exact match {exact}/{n} ({exact_ratio * 100:.1f}%), threshold >= {min_exact_ratio * 100:.1f}%.",
            evidence={"exact": exact, "total": n, "ratio": round(exact_ratio, 4)},
        ),
        CheckFinding(
            code="SPEC_PARITY_PREFIX",
            severity=Severity.OK if prefix_ratio >= min_prefix_ratio else Severity.ERROR,
            title=f"Prefix-{prefix_chars} greedy consistency",
            message=f"Prefix-{prefix_chars} match {prefix_ok}/{n} ({prefix_ratio * 100:.1f}%), threshold >= {min_prefix_ratio * 100:.1f}%.",
            evidence={"prefix_match": prefix_ok, "total": n, "ratio": round(prefix_ratio, 4)},
        ),
    ]
    return ReportEnvelope.from_findings(
        domain="spec",
        action="parity",
        findings=findings,
        data={"exact": exact, "prefix_match": prefix_ok, "total": n, "diffs": diffs},
    )


def summarize_specbench_records(
    records: list[dict[str, Any]],
    *,
    host_profile: str = "unknown",
    min_mean_out_tokens: float = 16.0,
) -> ReportEnvelope:
    """Aggregate per-request SpecBench outputs into domain metrics + anti-early-EOS checks."""
    if not records:
        raise ValueError("records must be non-empty")
    by_dom: dict[str, list[dict[str, Any]]] = {}
    ok_rows = [r for r in records if not r.get("error")]
    err_cnt = len(records) - len(ok_rows)
    for r in ok_rows:
        dom = normalize_domain(str(r.get("domain") or "general"))
        by_dom.setdefault(dom, []).append(r)

    def _pctl(vals: list[float], q: float) -> float:
        if not vals:
            return 0.0
        s = sorted(vals)
        idx = min(len(s) - 1, max(0, math.ceil(q * len(s)) - 1))
        return round(s[idx], 4)

    dom_stats: dict[str, dict[str, Any]] = {}
    for dom, items in sorted(by_dom.items()):
        outs = [int(x.get("out_tokens", 0)) for x in items]
        ttfts = [float(x["ttft_s"]) for x in items if x.get("ttft_s") is not None]
        dom_stats[dom] = {
            "count": len(items),
            "mean_out_tokens": round(sum(outs) / len(outs), 2) if outs else 0.0,
            "p50_ttft_s": _pctl(ttfts, 0.50),
            "p95_ttft_s": _pctl(ttfts, 0.95),
        }
    all_outs = [int(x.get("out_tokens", 0)) for x in ok_rows]
    mean_out = round(sum(all_outs) / len(all_outs), 2) if all_outs else 0.0
    findings = [
        CheckFinding(
            code="SPEC_BENCH_ERRORS",
            severity=Severity.OK if err_cnt == 0 else Severity.ERROR,
            title="Zero-error serving check",
            message=f"Errors: {err_cnt}/{len(records)}.",
            evidence={"errors": err_cnt, "total": len(records)},
        ),
        CheckFinding(
            code="SPEC_BENCH_EARLY_EOS",
            severity=Severity.OK if mean_out >= min_mean_out_tokens else Severity.WARN,
            title="Anti-early-EOS output length guard",
            message=f"Mean output length {mean_out} tokens (guard >= {min_mean_out_tokens}).",
            evidence={"mean_out_tokens": mean_out},
        ),
    ]
    return ReportEnvelope.from_findings(
        domain="spec",
        action="bench-summary",
        findings=findings,
        host_profile=host_profile,
        data={"total": len(records), "ok": len(ok_rows), "errors": err_cnt, "mean_out_tokens": mean_out, "domains": dom_stats},
    )
