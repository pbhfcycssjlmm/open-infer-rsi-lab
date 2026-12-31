#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Single-variable anti-confounding A/B ablation funnel & immutable experiment ledger.

Generic stdlib-only acceleration toolkit for iterative inference optimization:
  1. Persistent compile cache mapping (`build_persistent_cache_env`) for
     TORCHINDUCTOR_CACHE_DIR / TRITON_CACHE_DIR / VLLM_CACHE_ROOT to avoid
     wasting 60-100s on cold recompilation across container restarts.
  2. Strict single-variable diff audit (`audit_single_variable_diff`) that blocks
     direct attribution (`CONFOUNDED_MULTI_VAR`) whenever >=2 variables change.
  3. Interleaved steady-state A/B evaluator (`evaluate_interleaved_ab`) aligned
     with `steady_state_gate(tol=0.02)` to eliminate round-1 warmup artifacts.
  4. Append-only immutable experiment ledger (`append_ledger` / `summarize_ledger`)
     to prevent duplicate failed trials and preserve negative results.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import statistics
from typing import Any, Mapping, Sequence

try:
    from infer_rsi.ops.prefill_capacity_model import steady_state_gate
except ImportError:
    def steady_state_gate(rounds: Sequence[float], tol: float = 0.02) -> dict[str, Any]:
        """Standalone fallback: discard round 1; find first consecutive pair within ``tol``."""
        vals = [float(x) for x in rounds]
        if len(vals) < 3:
            return {"ok": False, "reason": "need >=3 rounds (1 discard + 2 to compare)"}
        for i in range(2, len(vals)):
            a, b = vals[i - 1], vals[i]
            if a > 0 and abs(b - a) / a <= tol:
                return {
                    "ok": True,
                    "steady_from_round": i + 1,
                    "steady_value": round(b, 1),
                    "first_round_penalty_x": round(vals[-1] / vals[0], 3) if vals[0] > 0 else None,
                    "rounds_used": vals,
                }
        return {"ok": False, "reason": f"no two consecutive rounds within {tol:.0%}"}

DEFAULT_CACHE_ROOT = "/tmp/infer_rsi_compile_cache"
DEFAULT_LEDGER_PATH = "experiments.jsonl"

CACHE_ENV_SUBDIRS: tuple[tuple[str, str], ...] = (
    ("TORCHINDUCTOR_CACHE_DIR", "torchinductor"),
    ("TRITON_CACHE_DIR", "triton"),
    ("VLLM_CACHE_ROOT", "vllm"),
)


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def build_persistent_cache_env(
    cache_root: str | Path = DEFAULT_CACHE_ROOT,
    *,
    container_root: str | None = None,
    create_dirs: bool = False,
    extra_env: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """Generate and validate persistent compile cache env vars & volume mounts."""
    host_root = Path(cache_root).expanduser()
    target_root = Path(container_root) if container_root else host_root
    env: dict[str, str] = {}
    host_dirs: dict[str, str] = {}
    checks: dict[str, dict[str, Any]] = {}

    for env_key, sub in CACHE_ENV_SUBDIRS:
        h_dir = host_root / sub
        t_dir = target_root / sub
        if create_dirs:
            h_dir.mkdir(parents=True, exist_ok=True)
        env[env_key] = str(t_dir)
        host_dirs[env_key] = str(h_dir)
        exists = h_dir.exists()
        writable = os.access(h_dir, os.W_OK) if exists else os.access(host_root, os.W_OK)
        checks[env_key] = {
            "host_dir": str(h_dir),
            "target_dir": str(t_dir),
            "exists": exists,
            "writable": bool(writable),
        }

    if extra_env:
        for k, v in extra_env.items():
            env[str(k)] = str(v)

    mount_spec = f"{host_root}:{target_root}"
    docker_volume_args = ["-v", mount_spec]
    docker_env_args: list[str] = []
    for k, v in sorted(env.items()):
        docker_env_args.extend(["-e", f"{k}={v}"])

    shell_exports = "\n".join(f'export {k}="{v}"' for k, v in sorted(env.items()))
    all_ready = all(c["exists"] and c["writable"] for c in checks.values())
    return {
        "ok": True,
        "all_dirs_ready": all_ready,
        "host_cache_root": str(host_root),
        "container_cache_root": str(target_root),
        "env": env,
        "host_dirs": host_dirs,
        "checks": checks,
        "docker_volume_args": docker_volume_args,
        "docker_env_args": docker_env_args,
        "shell_exports": shell_exports,
        "note": "Mount shared compile cache volume across restarts to save ~60-100s cold compile overhead.",
    }


def _flatten_config(cfg: Mapping[str, Any], prefix: str = "") -> dict[str, Any]:
    out: dict[str, Any] = {}
    for raw_k, val in cfg.items():
        k = f"{prefix}.{raw_k}" if prefix else str(raw_k)
        if isinstance(val, Mapping):
            if val:
                out.update(_flatten_config(val, prefix=k))
            else:
                out[k] = {}
        else:
            out[k] = val
    return out


def audit_single_variable_diff(
    baseline_config: Mapping[str, Any],
    candidate_config: Mapping[str, Any],
    *,
    ignore_keys: Sequence[str] = (),
) -> dict[str, Any]:
    """Compare baseline vs candidate config dicts and flag multi-variable confounding."""
    ignored = {str(k).strip() for k in ignore_keys if str(k).strip()}
    base_flat = _flatten_config(baseline_config)
    cand_flat = _flatten_config(candidate_config)
    all_keys = sorted((set(base_flat) | set(cand_flat)) - ignored)

    changes: list[dict[str, Any]] = []
    for key in all_keys:
        in_base = key in base_flat
        in_cand = key in cand_flat
        v_base = base_flat.get(key)
        v_cand = cand_flat.get(key)
        if (in_base != in_cand) or (v_base != v_cand):
            changes.append({
                "key": key,
                "baseline": v_base if in_base else "<unset>",
                "candidate": v_cand if in_cand else "<unset>",
            })

    changed_keys = [c["key"] for c in changes]
    diff_count = len(changed_keys)
    confounded = diff_count >= 2
    if diff_count == 1:
        verdict = "SINGLE_VARIABLE_CLEAN"
        action = "Proceed with interleaved steady-state A/B evaluation."
    elif diff_count == 0:
        verdict = "NO_CHANGE"
        action = "Baseline and candidate configs are identical; modify exactly 1 variable."
    else:
        verdict = "CONFOUNDED_MULTI_VAR"
        action = (
            f"BLOCKED: {diff_count} variables changed simultaneously ({', '.join(changed_keys)}). "
            "Split into independent single-variable arms before attributing perf changes."
        )

    return {
        "ok": diff_count == 1,
        "confounded": confounded,
        "verdict": verdict,
        "diff_count": diff_count,
        "changed_keys": changed_keys,
        "changes": changes,
        "action_required": action,
    }


def _check_arm_steady(
    rounds: Sequence[float],
    *,
    steady_tol: float,
    warmup_discarded: bool,
) -> dict[str, Any]:
    vals = [float(x) for x in rounds]
    if not warmup_discarded:
        gate = steady_state_gate(vals, tol=steady_tol)
        steady_tail = vals[1:] if len(vals) >= 2 else []
        spread = (
            round((max(steady_tail) - min(steady_tail)) / max(abs(steady_tail[0]), 1e-12), 5)
            if len(steady_tail) >= 2 and steady_tail[0] > 0
            else None
        )
        return {
            "ok": bool(gate.get("ok")),
            "warmup_discarded": len(vals) >= 2,
            "steady_values": steady_tail,
            "steady_value": gate.get("steady_value"),
            "spread": spread,
            "gate": gate,
        }

    # Caller explicitly passed already-post-warmup rounds (require >=2 and consecutive within tol)
    if len(vals) < 2:
        return {
            "ok": False,
            "warmup_discarded": True,
            "steady_values": vals,
            "steady_value": None,
            "spread": None,
            "gate": {"ok": False, "reason": "need >=2 post-warmup steady rounds"},
        }
    a, b = vals[-2], vals[-1]
    rel = abs(b - a) / max(abs(a), 1e-12) if a > 0 else float("inf")
    spread = round((max(vals) - min(vals)) / max(abs(vals[0]), 1e-12), 5) if vals[0] > 0 else None
    ok = a > 0 and rel <= steady_tol
    return {
        "ok": ok,
        "warmup_discarded": True,
        "steady_values": vals,
        "steady_value": round(statistics.mean([a, b]), 3) if ok else None,
        "spread": spread,
        "gate": {
            "ok": ok,
            "steady_from_round": len(vals) if ok else None,
            "steady_value": round(b, 3) if ok else None,
            "reason": "" if ok else f"consecutive steady spread {rel:.4f} exceeds tol {steady_tol:.4f}",
            "rounds_used": vals,
        },
    }


def evaluate_interleaved_ab(
    arm_a_rounds: Sequence[float],
    arm_b_rounds: Sequence[float],
    *,
    higher_is_better: bool = True,
    steady_tol: float = 0.02,
    promote_threshold_pct: float = 1.5,
    warmup_discarded: bool = False,
    baseline_config: Mapping[str, Any] | None = None,
    candidate_config: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Evaluate interleaved A/B steady-state rounds with warmup & confounding gates."""
    diff_audit: dict[str, Any] | None = None
    changed_keys: list[str] = []
    if baseline_config is not None and candidate_config is not None:
        diff_audit = audit_single_variable_diff(baseline_config, candidate_config)
        changed_keys = list(diff_audit["changed_keys"])

    a_res = _check_arm_steady(arm_a_rounds, steady_tol=steady_tol, warmup_discarded=warmup_discarded)
    b_res = _check_arm_steady(arm_b_rounds, steady_tol=steady_tol, warmup_discarded=warmup_discarded)

    steady_a = a_res["steady_values"]
    steady_b = b_res["steady_values"]
    n_pairs = min(len(steady_a), len(steady_b))
    paired_deltas: list[float] = []
    for i in range(n_pairs):
        va, vb = steady_a[i], steady_b[i]
        if va > 0:
            raw_delta = ((vb - va) / va * 100.0) if higher_is_better else ((va - vb) / va * 100.0)
            paired_deltas.append(round(raw_delta, 4))

    base_steady = round(statistics.mean(steady_a[:n_pairs]), 4) if n_pairs > 0 else None
    cand_steady = round(statistics.mean(steady_b[:n_pairs]), 4) if n_pairs > 0 else None
    delta_pct = round(statistics.mean(paired_deltas), 3) if paired_deltas else None

    if diff_audit is not None and diff_audit["confounded"]:
        verdict = "CONFOUNDED_MULTI_VAR"
        ok = False
        reason = diff_audit["action_required"]
    elif not a_res["ok"] or not b_res["ok"] or delta_pct is None or n_pairs < 2:
        verdict = "RERUN_NEEDED_UNSTEADY"
        ok = False
        reasons = []
        if not a_res["ok"]:
            reasons.append(f"arm_a unsteady ({a_res['gate'].get('reason', 'failed gate')})")
        if not b_res["ok"]:
            reasons.append(f"arm_b unsteady ({b_res['gate'].get('reason', 'failed gate')})")
        if n_pairs < 2:
            reasons.append(f"need >=2 post-warmup paired rounds, got {n_pairs}")
        reason = "; ".join(reasons) or "steady-state gate failed"
    elif delta_pct >= promote_threshold_pct:
        verdict = "PROMOTE_TO_FULL_CLUSTER"
        ok = True
        reason = f"Paired steady delta +{delta_pct:.3f}% >= promote threshold {promote_threshold_pct:.3f}%."
    else:
        verdict = "REJECT"
        ok = True
        reason = f"Paired steady delta {delta_pct:+.3f}% < promote threshold {promote_threshold_pct:.3f}%."

    return {
        "ok": ok,
        "verdict": verdict,
        "reason": reason,
        "higher_is_better": higher_is_better,
        "steady_tol": steady_tol,
        "promote_threshold_pct": promote_threshold_pct,
        "warmup_discarded": bool(a_res["warmup_discarded"] and b_res["warmup_discarded"]),
        "baseline_steady": base_steady,
        "candidate_steady": cand_steady,
        "delta_pct": delta_pct,
        "paired_deltas_pct": paired_deltas,
        "changed_keys": changed_keys,
        "diff_audit": diff_audit,
        "arm_a_gate": a_res["gate"],
        "arm_b_gate": b_res["gate"],
        "arm_a_spread": a_res["spread"],
        "arm_b_spread": b_res["spread"],
    }


def append_ledger(
    ledger_path: str | Path = DEFAULT_LEDGER_PATH,
    *,
    round_id: str,
    changed_keys: Sequence[str],
    verdict: str,
    delta_pct: float | None,
    warmup_discarded: bool,
    baseline_steady: float | None = None,
    candidate_steady: float | None = None,
    metric_name: str = "",
    notes: str = "",
    timestamp_utc: str | None = None,
) -> dict[str, Any]:
    """Append one immutable experiment record to experiments.jsonl."""
    rec: dict[str, Any] = {
        "timestamp_utc": timestamp_utc or utc_now_iso(),
        "round_id": str(round_id).strip(),
        "changed_keys": [str(k) for k in changed_keys],
        "verdict": str(verdict).strip(),
        "delta_pct": None if delta_pct is None else round(float(delta_pct), 4),
        "warmup_discarded": bool(warmup_discarded),
    }
    if baseline_steady is not None:
        rec["baseline_steady"] = round(float(baseline_steady), 4)
    if candidate_steady is not None:
        rec["candidate_steady"] = round(float(candidate_steady), 4)
    if metric_name:
        rec["metric_name"] = str(metric_name).strip()
    if notes:
        rec["notes"] = str(notes).strip()

    target = Path(ledger_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
    return rec


def summarize_ledger(ledger_path: str | Path = DEFAULT_LEDGER_PATH) -> dict[str, Any]:
    """Summarize append-only experiment ledger to prevent duplicate trials and track negative results."""
    target = Path(ledger_path)
    entries: list[dict[str, Any]] = []
    if target.exists():
        for line in target.read_text(encoding="utf-8").splitlines():
            s = line.strip()
            if s:
                entries.append(json.loads(s))

    verdict_counts: dict[str, int] = {}
    promoted: list[dict[str, Any]] = []
    rejected: list[dict[str, Any]] = []
    confounded: list[dict[str, Any]] = []
    unsteady: list[dict[str, Any]] = []
    key_history: dict[str, dict[str, Any]] = {}

    for rec in entries:
        v = str(rec.get("verdict", "UNKNOWN"))
        verdict_counts[v] = verdict_counts.get(v, 0) + 1
        if v == "PROMOTE_TO_FULL_CLUSTER":
            promoted.append(rec)
        elif v == "REJECT":
            rejected.append(rec)
        elif v == "CONFOUNDED_MULTI_VAR":
            confounded.append(rec)
        elif v == "RERUN_NEEDED_UNSTEADY":
            unsteady.append(rec)

        sig = ",".join(sorted(str(k) for k in (rec.get("changed_keys") or []))) or "<none>"
        hist = key_history.setdefault(sig, {"trials": 0, "verdicts": [], "best_delta_pct": None})
        hist["trials"] += 1
        hist["verdicts"].append(v)
        dp = rec.get("delta_pct")
        if dp is not None:
            dp_f = float(dp)
            if hist["best_delta_pct"] is None or dp_f > hist["best_delta_pct"]:
                hist["best_delta_pct"] = round(dp_f, 4)

    return {
        "ok": True,
        "ledger_path": str(target),
        "total_entries": len(entries),
        "verdict_counts": verdict_counts,
        "promoted_count": len(promoted),
        "rejected_count": len(rejected),
        "confounded_count": len(confounded),
        "unsteady_count": len(unsteady),
        "promoted": promoted,
        "rejected": rejected,
        "confounded": confounded,
        "unsteady": unsteady,
        "tested_keys": key_history,
        "entries": entries,
    }


def _load_json_arg(raw: str) -> dict[str, Any]:
    s = raw.strip()
    if s.startswith("{"):
        obj = json.loads(s)
    else:
        obj = json.loads(Path(s).read_text(encoding="utf-8"))
    if not isinstance(obj, dict):
        raise ValueError("Config input must be a JSON object")
    return obj


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="Single-variable anti-confounding A/B ablation runner & immutable experiment ledger."
    )
    sub = ap.add_subparsers(dest="subcommand", required=True)

    p_cd = sub.add_parser("check-diff", help="Audit baseline vs candidate config for single-variable isolation.")
    p_cd.add_argument("--baseline", required=True, help="Baseline config JSON file path or inline JSON object.")
    p_cd.add_argument("--candidate", required=True, help="Candidate config JSON file path or inline JSON object.")
    p_cd.add_argument("--ignore", default="", help="Comma-separated keys to ignore.")
    p_cd.add_argument("--json", action="store_true", dest="as_json")

    p_ab = sub.add_parser("eval-ab", help="Evaluate interleaved A/B steady-state rounds with warmup & diff gates.")
    p_ab.add_argument("--arm-a", required=True, nargs="+", type=float, help="Baseline arm round values.")
    p_ab.add_argument("--arm-b", required=True, nargs="+", type=float, help="Candidate arm round values.")
    p_ab.add_argument("--lower-is-better", action="store_true", help="Set for latency/TTFT metrics.")
    p_ab.add_argument("--steady-tol", type=float, default=0.02, help="Steady-state consecutive tolerance (default 0.02).")
    p_ab.add_argument("--promote-threshold-pct", type=float, default=1.5, help="Min gain %% to promote (default 1.5).")
    p_ab.add_argument("--warmup-discarded", action="store_true", help="Input rounds already have round 1 discarded.")
    p_ab.add_argument("--baseline", default=None, help="Optional baseline config JSON file or inline JSON.")
    p_ab.add_argument("--candidate", default=None, help="Optional candidate config JSON file or inline JSON.")
    p_ab.add_argument("--ledger", default=None, help="Optional experiments.jsonl path to append verdict.")
    p_ab.add_argument("--round-id", default="ab_round", help="Round ID when appending to --ledger.")
    p_ab.add_argument("--metric-name", default="", help="Optional metric name recorded in ledger.")
    p_ab.add_argument("--notes", default="", help="Optional notes recorded in ledger.")
    p_ab.add_argument("--json", action="store_true", dest="as_json")

    p_ce = sub.add_parser("cache-env", help="Generate persistent compile cache env vars & docker mount flags.")
    p_ce.add_argument("--cache-root", default=DEFAULT_CACHE_ROOT)
    p_ce.add_argument("--container-root", default=None)
    p_ce.add_argument("--create-dirs", action="store_true")
    p_ce.add_argument("--json", action="store_true", dest="as_json")

    p_ls = sub.add_parser("ledger-summary", help="Summarize immutable experiments.jsonl ledger.")
    p_ls.add_argument("--ledger", default=DEFAULT_LEDGER_PATH)
    p_ls.add_argument("--json", action="store_true", dest="as_json")
    return ap


def _main_impl(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.subcommand == "check-diff":
        ignore = [k.strip() for k in args.ignore.split(",") if k.strip()]
        res = audit_single_variable_diff(_load_json_arg(args.baseline), _load_json_arg(args.candidate), ignore_keys=ignore)
        print(json.dumps(res, ensure_ascii=False, indent=2))
        if res["verdict"] == "SINGLE_VARIABLE_CLEAN":
            return 0
        return 2 if res["confounded"] else 1

    if args.subcommand == "eval-ab":
        base_cfg = _load_json_arg(args.baseline) if args.baseline else None
        cand_cfg = _load_json_arg(args.candidate) if args.candidate else None
        res = evaluate_interleaved_ab(
            args.arm_a,
            args.arm_b,
            higher_is_better=not args.lower_is_better,
            steady_tol=args.steady_tol,
            promote_threshold_pct=args.promote_threshold_pct,
            warmup_discarded=args.warmup_discarded,
            baseline_config=base_cfg,
            candidate_config=cand_cfg,
        )
        if args.ledger:
            rec = append_ledger(
                args.ledger,
                round_id=args.round_id,
                changed_keys=res["changed_keys"],
                verdict=res["verdict"],
                delta_pct=res["delta_pct"],
                warmup_discarded=res["warmup_discarded"],
                baseline_steady=res["baseline_steady"],
                candidate_steady=res["candidate_steady"],
                metric_name=args.metric_name,
                notes=args.notes,
            )
            res["ledger_entry"] = rec
        print(json.dumps(res, ensure_ascii=False, indent=2))
        return 0 if res["verdict"] in ("PROMOTE_TO_FULL_CLUSTER", "REJECT") else 2

    if args.subcommand == "cache-env":
        res = build_persistent_cache_env(
            args.cache_root,
            container_root=args.container_root,
            create_dirs=args.create_dirs,
        )
        print(json.dumps(res, ensure_ascii=False, indent=2) if args.as_json else res["shell_exports"])
        return 0

    if args.subcommand == "ledger-summary":
        res = summarize_ledger(args.ledger)
        print(json.dumps(res, ensure_ascii=False, indent=2))
        return 0
    return 2


def main(argv: Sequence[str] | None = None) -> int:
    if os.environ.get("INFER_RSI_PROFILE_LOG", "").strip().lower() not in {"0", "off", "false", "none"}:
        try:
            from infer_rsi.ops.tool_kb_profiler import profile_cli_main
            return profile_cli_main("fast_ablation_runner", _main_impl, argv)
        except ImportError:
            pass
    return _main_impl(argv)


if __name__ == "__main__":
    raise SystemExit(main())
