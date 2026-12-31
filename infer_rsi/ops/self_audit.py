# SPDX-License-Identifier: Apache-2.0
"""Mechanical self-audit scanner for Dual-Loop Infinite RSI (`infer-rsi audit run`).

Automates the ~70% objectively verifiable audit checks so human/agent attention focuses
on the ~30% architectural and research-direction decisions:
  1. Scorecard scientific rigor (0 errors, v2.1 isolation, confidence, MME accuracy veto,
     instance continuity per InferRSI#1876, protected-subset regression per InferRSI#1888).
  2. Intel & RFC comment-delta freshness (catches active RFC comment evolution).
  3. Repo & script-registry hygiene (blocks stray ad-hoc launch/tmp scripts).
  4. Dual-loop outer-audit auto-trigger evaluation.
"""
from __future__ import annotations

import ctypes
import datetime as dt
import json
import os
import re
import sys
from pathlib import Path
from typing import Any

MME_HARD_GATE = 2120.64  # <= 3.0% drop vs frozen G0 Pure Stock mean 2186.23
PROTECTED_SLA_REGRESSION_PTS = 5.0
HW_PEAK_BF16_TFLOPS: dict[str, float] = {
    "atlas_a3_910c_8die": 376.0,
    "atlas_a3_910c_16die": 376.0,
    "atlas_a5_950dt_8die": 640.0,
    "atlas_a5_950dt_16die": 640.0,
    "nvidia_h800_141g_8die": 989.0,
}
HW_PEAK_HBM_BW_TB_S: dict[str, float] = {
    "atlas_a3_910c_8die": 1.60,
    "atlas_a3_910c_16die": 1.60,
    "atlas_a5_950dt_8die": 3.12,   # measured single-die STREAM lower bound (3.1174 TB/s)
    "atlas_a5_950dt_16die": 3.12,  # measured single-die STREAM lower bound (3.1174 TB/s)
    "nvidia_h800_141g_8die": 4.80, # official 141GB HBM3e spec (empirical STREAM 4.2216 TB/s = 87.95%)
}
CROSS_HW_EFFICIENCY_ANOMALY_RATIO = 2.0


def _finding(severity: str, code: str, title: str, detail: str) -> dict[str, str]:
    return {"severity": severity, "code": code, "title": title, "detail": detail}


def _load_scorecard_js(path: Path) -> dict[str, Any]:
    txt = path.read_text(encoding="utf-8")
    m = re.search(r"window\.SCORECARD_DATA\s*=\s*(\{.*\})\s*;?", txt, re.S)
    if not m:
        return json.loads(txt)
    return json.loads(m.group(1))


def _entry_warmup_frames(entry: dict[str, Any]) -> int:
    """Return positive multimodal warmup frame/per-prefill count if present, else 0."""
    containers: list[dict[str, Any]] = [entry]
    for sub_key in ("metadata", "params"):
        sub = entry.get(sub_key)
        if isinstance(sub, dict):
            containers.append(sub)
    for box in containers:
        for k in ("mm_warmup_frames", "mm_warmup_per_prefill"):
            raw = box.get(k)
            if raw is None or isinstance(raw, bool):
                continue
            try:
                val = int(raw)
            except (TypeError, ValueError):
                continue
            if val > 0:
                return val
    return 0


def audit_scorecard_payload(payload: dict[str, Any], label: str = "scorecard") -> list[dict[str, str]]:
    """Audit a CC-Bench v2/v2.1 leaderboard or standalone scorecard JSON."""
    findings: list[dict[str, str]] = []
    loads = payload.get("loads")
    boards = loads.items() if isinstance(loads, dict) and loads else [(label, payload)]
    for bkey, board in boards:
        entries = board.get("entries") if isinstance(board, dict) else None
        if not isinstance(entries, list):
            entries = [board] if isinstance(board, dict) and "subdatasets" in board else []
        low_conf_ids: list[str] = []
        warmed_ids: list[str] = []
        cold_ids: list[str] = []
        for idx, e in enumerate(entries):
            eid = str(e.get("entry_id") or e.get("stage_id") or bkey)
            if _entry_warmup_frames(e) > 0:
                warmed_ids.append(eid)
            else:
                cold_ids.append(eid)
            errs = int(e.get("total_errors") or 0)
            if errs > 0:
                findings.append(_finding("must_fix", "NONZERO_ERRORS", f"{eid}: {errs} request error(s)", f"Board {bkey} fails hard 0-error gate."))
            mme = e.get("mme_score")
            if mme is not None and float(mme) < MME_HARD_GATE:
                findings.append(_finding("must_fix", "ACCURACY_GATE_VETO", f"{eid}: MME {float(mme):.2f} < {MME_HARD_GATE}", "Accuracy hard veto: entry cannot be ranked."))
            if e.get("instance_continuity") is False or int(e.get("engine_restarts") or 0) > 0:
                findings.append(_finding("must_fix", "INSTANCE_CONTINUITY_BROKEN", f"{eid}: engine restart detected", "Fails InferRSI#1876 single-incarnation continuity requirement."))
            if idx < 2 and str(e.get("confidence", "")).lower() == "low":
                low_conf_ids.append(eid)
            # Guard against APC-unaccounted Prefill MFU inflation (e.g. prefix_reuse >= 0.5
            # with cached_prompt_tok_s == 0 counting cached tokens as raw GEMM FLOPs).
            from infer_rsi.bench.cc_scorecard import LADDER_BY_ID
            hw_prof = str(e.get("hardware_profile") or "")
            hw_tf = HW_PEAK_BF16_TFLOPS.get(hw_prof, 0.0)
            if hw_tf > 0.0:
                inflated_subs: list[str] = []
                for s_row in e.get("subdatasets", []):
                    if not isinstance(s_row, dict):
                        continue
                    sid = str(s_row.get("sub_id") or "")
                    sub_def = LADDER_BY_ID.get(sid)
                    if not sub_def or sub_def.prefix_reuse < 0.5:
                        continue
                    m = s_row.get("measured") or {}
                    p_tok = float(m.get("prompt_tok_s") or 0.0)
                    c_tok = float(m.get("cached_prompt_tok_s") or 0.0)
                    pool_mfu = float(m.get("pool_prefill_mfu_pct") or 0.0)
                    if p_tok <= 0.0 or c_tok > 0.0 or pool_mfu <= 0.0:
                        continue
                    p_den = float(m.get("avg_p_dies") or 0.0)
                    if p_den <= 0.1:
                        p_den = float(max(int(m.get("num_dies") or 1), 1))
                    raw_gross_mfu = min(100.0, 100.0 * (p_tok * 6.0 / 1000.0) / (p_den * hw_tf))
                    if raw_gross_mfu >= 15.0 and pool_mfu >= 0.90 * raw_gross_mfu:
                        inflated_subs.append(f"{sid}={pool_mfu:.1f}%")
                if inflated_subs:
                    findings.append(_finding(
                        "must_fix",
                        "UNACCOUNTED_APC_MFU_INFLATION",
                        f"{eid}: pool_prefill_mfu_pct includes un-discounted APC prefix hits ({', '.join(inflated_subs)})",
                        "Recompute with prefix_reuse_fallback or real cached_prompt_tok_s so physical P-MFU excludes APC hits.",
                    ))
        if low_conf_ids:
            findings.append(_finding(
                "should_fix", "LOW_CONFIDENCE_BOARD", f"Board '{bkey}' Top-2 has {len(low_conf_ids)} low-confidence arm(s)",
                f"Re-measure Top-2 competing arm(s) on CC-Bench v2.1 per-round cold isolation ({', '.join(low_conf_ids)}).",
            ))
        if warmed_ids and cold_ids:
            findings.append(_finding(
                "should_fix", "MIXED_WARMUP_COHORT",
                f"Board '{bkey}' mixes warmed ({len(warmed_ids)}) and cold/legacy ({len(cold_ids)}) arms",
                f"Warmed (mm_warmup_frames/per_prefill > 0): {', '.join(warmed_ids)} vs "
                f"cold/unwarmed (0 or missing): {', '.join(cold_ids)}. "
                "Keep post-readiness warmed arms and legacy cold-boot arms in separate leaderboard cohorts.",
            ))
        # Protected-subset regression check (InferRSI#1888): leader vs runner-up.
        if len(entries) >= 2:
            leader, runner = entries[0], entries[1]
            r_subs = {s["sub_id"]: s for s in runner.get("subdatasets", []) if isinstance(s, dict) and "sub_id" in s}
            for ls in leader.get("subdatasets", []):
                sid = ls.get("sub_id")
                rs = r_subs.get(sid)
                if not rs:
                    continue
                l_sla = float(ls.get("dimensions", {}).get("sla", 0.0))
                r_sla = float(rs.get("dimensions", {}).get("sla", 0.0))
                if (r_sla - l_sla) > PROTECTED_SLA_REGRESSION_PTS:
                    findings.append(_finding(
                        "should_fix", "PROTECTED_SUBSET_REGRESSION",
                        f"Board '{bkey}' leader regresses '{sid}' SLA by -{r_sla - l_sla:.1f} pts",
                        f"{leader.get('entry_id')} ({l_sla:.1f}%) vs {runner.get('entry_id')} ({r_sla:.1f}%): investigate before claiming Pareto dominance (InferRSI#1888).",
                    ))
        # Cross-hardware dual-envelope (TFLOPS + HBM BW) efficiency anomaly detector:
        # compares each hardware profile's BEST arm on each subset so same-HW stock
        # baselines or superseded iterations do not emit bogus self-comparisons or duplicates.
        if bkey == "all_hw" and len(entries) >= 2:
            sub_ids = [s.get("sub_id") for s in entries[0].get("subdatasets", []) if isinstance(s, dict) and s.get("sub_id")]
            for sid in sub_ids:
                best_per_hw: dict[str, tuple[float, float | None, str, str, float]] = {}
                for e in entries:
                    hw = str(e.get("hardware_profile") or "")
                    tflops = HW_PEAK_BF16_TFLOPS.get(hw)
                    if not tflops:
                        continue
                    sub = next((x for x in e.get("subdatasets", []) if isinstance(x, dict) and x.get("sub_id") == sid), None)
                    if not sub:
                        continue
                    gp = float((sub.get("measured") or {}).get("effective_goodput_qps") or 0.0)
                    dies = max(int((sub.get("measured") or {}).get("num_dies") or 1), 1)
                    if gp > 0:
                        bw = HW_PEAK_HBM_BW_TB_S.get(hw)
                        norm_tf = gp / (dies * tflops)
                        norm_bw = (gp / (dies * bw)) if bw else None
                        prev = best_per_hw.get(hw)
                        if prev is None or norm_tf > prev[0]:
                            best_per_hw[hw] = (norm_tf, norm_bw, str(e.get("entry_id") or hw), hw, gp)
                norm_list = list(best_per_hw.values())
                if len(norm_list) >= 2:
                    norm_list.sort(key=lambda x: x[0], reverse=True)
                    best_tf, _, best_id, best_hw, best_gp = norm_list[0]
                    bw_vals = [x[1] for x in norm_list if x[1] is not None]
                    best_bw = max(bw_vals) if len(bw_vals) >= 2 else None
                    for cur_tf, cur_bw, cur_id, cur_hw, cur_gp in norm_list[1:]:
                        gap_tf = best_tf / max(cur_tf, 1e-12)
                        gap_bw = (best_bw / max(cur_bw, 1e-12)) if (best_bw is not None and cur_bw is not None) else None
                        eff_gap = min(gap_tf, gap_bw) if gap_bw is not None else gap_tf
                        if eff_gap > CROSS_HW_EFFICIENCY_ANOMALY_RATIO:
                            bw_note = f", HBM-BW {gap_bw:.2f}x" if gap_bw is not None else ""
                            findings.append(_finding(
                                "should_fix", "HW_EFFICIENCY_ANOMALY",
                                f"{cur_hw} '{sid}' trails {best_hw} by {eff_gap:.2f}x after TFLOPS/HBM-BW normalization",
                                f"{cur_id} ({cur_gp:.2f} QPS) vs {best_id} ({best_gp:.2f} QPS; TFLOPS {gap_tf:.2f}x{bw_note}): unexplained >{CROSS_HW_EFFICIENCY_ANOMALY_RATIO:.1f}x gap indicates missing config/runtime knob (check optimal_profiles.py).",
                            ))
    return findings


def audit_intel_digest(digest_path: Path, max_age_hours: float = 6.0) -> tuple[list[dict[str, str]], int]:
    """Check intel digest freshness and count unread RFC comment deltas."""
    findings: list[dict[str, str]] = []
    if not digest_path.is_file():
        return [_finding("should_fix", "INTEL_DIGEST_MISSING", "Intel digest not found", str(digest_path))], 0
    mtime = dt.datetime.fromtimestamp(digest_path.stat().st_mtime, tz=dt.timezone.utc)
    age_h = (dt.datetime.now(dt.timezone.utc) - mtime).total_seconds() / 3600.0
    if age_h > max_age_hours:
        findings.append(_finding("should_fix", "INTEL_STALE", f"Intel digest stale ({age_h:.1f}h > {max_age_hours:.0f}h)", "Run sync_intel sync && prune."))
    txt = digest_path.read_text(encoding="utf-8", errors="ignore")
    rfc_deltas = len(re.findall(r"\[\+\d+\s+new comments\]|\[UPDATED\]", txt))
    if rfc_deltas > 0:
        findings.append(_finding("nice_to_have", "RFC_COMMENT_DELTAS", f"{rfc_deltas} RFC update(s) with new comments", "Review new upstream RFC comments for roadmap/gate adoption."))
    return findings, rfc_deltas


def audit_repo_hygiene(repo_root: Path) -> list[dict[str, str]]:
    """Verify SCRIPT_REGISTRY presence and absence of stray ad-hoc scripts."""
    findings: list[dict[str, str]] = []
    reg = repo_root / "infer_rsi" / "ops" / "SCRIPT_REGISTRY.json"
    if not reg.is_file():
        findings.append(_finding("must_fix", "SCRIPT_REGISTRY_MISSING", "SCRIPT_REGISTRY.json missing", str(reg)))
    stray = [p.name for p in repo_root.iterdir() if p.is_file() and re.match(r"^(launch_|tmp_).*\.(sh|py)$", p.name)]
    if stray:
        findings.append(_finding("must_fix", "AD_HOC_SCRIPTS_FOUND", f"Stray ad-hoc script(s) at repo root: {', '.join(sorted(stray))}", "Register under infer_rsi/ or delete."))
    return findings


def _parse_opt_int(val: Any) -> int | None:
    if val is None or isinstance(val, bool):
        return None
    if isinstance(val, int):
        return val
    s = str(val).strip()
    if not s:
        return None
    try:
        return int(s)
    except ValueError:
        return None


def _is_pid_alive(pid: int) -> bool:
    if isinstance(pid, bool) or pid <= 0:
        return False
    if sys.platform == "win32":
        # On Windows, signal.CTRL_C_EVENT == 0, so os.kill(pid, 0) sends Ctrl+C or raises OSError.
        # Use read-only Win32 OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION) + GetExitCodeProcess
        # with explicit 64-bit-safe HANDLE (c_void_p) argtypes/restype to prevent truncation.
        try:
            kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
            open_proc = kernel32.OpenProcess
            get_exit = kernel32.GetExitCodeProcess
            close_handle = kernel32.CloseHandle
            for fn, argtypes, restype in (
                (open_proc, [ctypes.c_uint32, ctypes.c_int, ctypes.c_uint32], ctypes.c_void_p),
                (get_exit, [ctypes.c_void_p, ctypes.POINTER(ctypes.c_ulong)], ctypes.c_int),
                (close_handle, [ctypes.c_void_p], ctypes.c_int),
            ):
                try:
                    fn.argtypes = argtypes
                    fn.restype = restype
                except AttributeError:
                    pass
            handle = open_proc(0x1000, 0, int(pid))
            if not handle:
                return ctypes.get_last_error() == 5  # ERROR_ACCESS_DENIED => process exists
            try:
                exit_code = ctypes.c_ulong()
                ok = get_exit(handle, ctypes.byref(exit_code))
                return bool(ok and exit_code.value == 259)  # STILL_ACTIVE
            finally:
                close_handle(handle)
        except Exception:
            return False
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return False


def _probe_heartbeat_file(
    hb_path_str: str, now_dt: dt.datetime, lease_min: float, handle_updated_at: str
) -> tuple[bool, str, float | None]:
    """Return (is_alive, reason, stale_minutes) for an external handle heartbeat file."""
    hb_path = Path(hb_path_str).expanduser()
    if hb_path.is_file():
        try:
            mt = dt.datetime.fromtimestamp(hb_path.stat().st_mtime, tz=dt.timezone.utc)
            age_min: float | None = max(0.0, (now_dt - mt).total_seconds() / 60.0)
        except OSError:
            age_min = None
        try:
            raw = hb_path.read_text(encoding="utf-8", errors="ignore").strip()
            if raw.startswith("{"):
                data = json.loads(raw)
                if isinstance(data, dict):
                    hb_st = str(data.get("status") or "").strip().lower()
                    if hb_st in {"done", "failed", "cancelled"}:
                        return False, f"heartbeat reports '{hb_st}'", round(age_min, 1) if age_min is not None else 0.0
        except (OSError, ValueError):
            pass
        if age_min is not None and lease_min > 0 and age_min > lease_min:
            return False, f"heartbeat mtime stale {age_min:.1f}m (>{lease_min:.0f}m)", round(age_min, 1)
        return True, "", None
    if handle_updated_at and lease_min > 0:
        try:
            ht = dt.datetime.fromisoformat(handle_updated_at.replace("Z", "+00:00"))
            age_min = max(0.0, (now_dt - ht).total_seconds() / 60.0)
            if age_min > lease_min:
                return False, f"heartbeat missing & lease expired ({age_min:.1f}m > {lease_min:.0f}m)", round(age_min, 1)
        except ValueError:
            pass
    return True, "", None


def audit_tasktree_health(
    tree_path: Path,
    *,
    max_handle_age_hours: float | None = None,
    orphan_minutes: float = 30.0,
    default_lease_minutes: float = 45.0,
    rearm_grace_minutes: float = 2.0,
    check_pids: bool = True,
) -> list[dict[str, str]]:
    """Audit a Task-Tree JSON document for state-drift & OS/lease handle liveness (zero external deps)."""
    if not tree_path.is_file():
        return []
    try:
        doc = json.loads(tree_path.read_text(encoding="utf-8"))
    except Exception as exc:
        return [_finding("must_fix", "TASKTREE_INVALID_JSON", "Task-Tree JSON parse failed", str(exc))]

    findings: list[dict[str, str]] = []
    nodes = doc.get("nodes") or {}
    terminal = {"done", "cancelled"}
    active_id = doc.get("active_node_id")
    if active_id:
        act = nodes.get(active_id)
        if not isinstance(act, dict) or str(act.get("status", "")) in terminal:
            findings.append(_finding(
                "must_fix",
                "TASKTREE_ACTIVE_NODE_TERMINAL",
                f"Task-Tree active_node_id '{active_id}' is missing or terminal",
                "Run `tt doctor --fix` to prune terminal active focus.",
            ))

    for frame in doc.get("focus_stack") or []:
        fid = str(frame.get("node_id") or "")
        node = nodes.get(fid)
        if not isinstance(node, dict) or str(node.get("status", "")) in terminal:
            findings.append(_finding(
                "must_fix",
                "TASKTREE_TERMINAL_IN_FOCUS_STACK",
                f"Task-Tree terminal/missing node '{fid}' still in focus_stack",
                "Run `tt doctor --fix` and upgrade Task-Tree so `complete_node` auto-prunes focus_stack.",
            ))
        elif fid != active_id and str(node.get("status", "")) == "in_progress":
            findings.append(_finding(
                "should_fix",
                "TASKTREE_STACK_SUSPENDED_ACTIVE",
                f"Suspended focus_stack frame '{fid}' still marked 'in_progress'",
                "Preempted stack frames should be 'preempted' or 'paused', not 'in_progress'.",
            ))

    now_dt = dt.datetime.now(dt.timezone.utc)
    parent_ids = {str(n.get("parent_id")) for n in nodes.values() if isinstance(n, dict) and n.get("parent_id")}
    fallback_lease = float(max_handle_age_hours) * 60.0 if max_handle_age_hours is not None else float(default_lease_minutes)
    for nid, node in sorted(nodes.items()):
        if not isinstance(node, dict):
            continue
        st = str(node.get("status", ""))
        pid_ref = node.get("parent_id")
        if pid_ref and st not in terminal:
            pnode = nodes.get(str(pid_ref))
            if isinstance(pnode, dict) and str(pnode.get("status", "")) in terminal:
                findings.append(_finding(
                    "should_fix",
                    "TASKTREE_DONE_PARENT_ACTIVE_CHILD",
                    f"Active child '{nid}' ({st}) is parented under terminal node '{pid_ref}' ({pnode.get('status')})",
                    "Reparent the active child under an active parent branch so rollups stay accurate.",
                ))
        handles = node.get("async_handles") or []
        live_running = 0
        unhealthy_running = 0
        recent_clean_done = False
        for h in handles:
            if not isinstance(h, dict):
                continue
            hst = str(h.get("status", ""))
            if hst == "done" and rearm_grace_minutes > 0 and h.get("updated_at"):
                try:
                    ht = dt.datetime.fromisoformat(str(h["updated_at"]).replace("Z", "+00:00"))
                    if max(0.0, (now_dt - ht).total_seconds() / 60.0) <= rearm_grace_minutes:
                        recent_clean_done = True
                except ValueError:
                    pass
            if hst not in ("running", "waiting"):
                continue
            hid = str(h.get("handle_id") or "unknown")
            hkind = str(h.get("kind") or "")
            if st in terminal:
                findings.append(_finding(
                    "should_fix",
                    "TASKTREE_RUNNING_HANDLE_ON_TERMINAL",
                    f"Completed node '{nid}' still holds running handle '{hid}' ({hkind})",
                    "Migrate persistent handles to an active ops node or close finished handles.",
                ))
                continue
            if hst != "running":
                continue
            h_pid = _parse_opt_int(h.get("pid"))
            h_lease = _parse_opt_int(h.get("lease_minutes"))
            h_hb = str(h.get("heartbeat_file") or "").strip()
            h_upd = str(h.get("updated_at") or "")
            lease_min = float(h_lease) if (h_lease is not None and h_lease > 0) else fallback_lease
            is_live = True
            if check_pids and h_pid is not None:
                if not _is_pid_alive(h_pid):
                    findings.append(_finding(
                        "should_fix",
                        "DEAD_PID_HANDLE",
                        f"Handle '{hid}' on '{nid}' has dead local pid={h_pid}",
                        "Process exited according to os.kill(pid, 0); run `tt doctor --fix` to auto-reap.",
                    ))
                    is_live = False
            if is_live and h_hb:
                hb_ok, hb_reason, _ = _probe_heartbeat_file(h_hb, now_dt, lease_min, h_upd)
                if not hb_ok:
                    findings.append(_finding(
                        "should_fix",
                        "STALE_HANDLE",
                        f"Handle '{hid}' on '{nid}' failed heartbeat probe ({hb_reason})",
                        "Sync handle status with live runner or mark done/failed.",
                    ))
                    is_live = False
            elif is_live and (h_pid is None or not check_pids) and hkind != "cron" and lease_min > 0 and h_upd:
                try:
                    ht = dt.datetime.fromisoformat(h_upd.replace("Z", "+00:00"))
                    age_min = max(0.0, (now_dt - ht).total_seconds() / 60.0)
                    if age_min > lease_min:
                        findings.append(_finding(
                            "should_fix",
                            "STALE_HANDLE",
                            f"Handle '{hid}' on '{nid}' stale for {age_min:.1f}m (>{lease_min:.0f}m lease)",
                            "Sync handle status with live runner/relay or bind OS PID via `tt run`.",
                        ))
                        is_live = False
                except ValueError:
                    pass
            if is_live:
                live_running += 1
            else:
                unhealthy_running += 1
        if st == "in_progress" and nid not in parent_ids:
            if live_running == 0:
                stale_suffix = ""
                node_age_min: float | None = None
                if node.get("updated_at"):
                    try:
                        ut = dt.datetime.fromisoformat(str(node["updated_at"]).replace("Z", "+00:00"))
                        node_age_min = max(0.0, (now_dt - ut).total_seconds() / 60.0)
                        if orphan_minutes >= 0 and node_age_min >= orphan_minutes:
                            stale_suffix = f" (stale {node_age_min:.0f}m)"
                    except ValueError:
                        pass
                if (
                    recent_clean_done
                    and unhealthy_running == 0
                    and rearm_grace_minutes > 0
                    and node_age_min is not None
                    and node_age_min <= rearm_grace_minutes
                ):
                    continue
                findings.append(_finding(
                    "should_fix",
                    "ORPHAN_ACTIVE_TASK",
                    f"Orphan active leaf '{nid}' has no live running handle{stale_suffix}",
                    f"Leaf '{nid}' is in_progress without a live running handle; claim via `tt claim`/`tt run` or mark `paused`/`done`.",
                ))

    for note in doc.get("human_inbox") or []:
        if not str(note.get("text") or "").strip():
            findings.append(_finding(
                "should_fix",
                "TASKTREE_EMPTY_INBOX_NOTE",
                f"Human Inbox note '{note.get('note_id')}' has empty text",
                "Run `tt doctor --fix` to drop blank acked notes and enforce non-empty inbox validation.",
            ))
    return findings


def audit_tasktree_repo_hygiene(tasktree_repo: Path) -> list[dict[str, str]]:
    """Verify sibling Task-Tree-For-Agent-And-Human repository version parity and tests."""
    if not tasktree_repo.is_dir():
        return []
    findings: list[dict[str, str]] = []
    pyproject = tasktree_repo / "pyproject.toml"
    init_py = tasktree_repo / "task_tree" / "__init__.py"
    if pyproject.is_file() and init_py.is_file():
        m_proj = re.search(r'^version\s*=\s*"([^"]+)"', pyproject.read_text(encoding="utf-8"), re.M)
        m_init = re.search(r'^__version__\s*=\s*"([^"]+)"', init_py.read_text(encoding="utf-8"), re.M)
        if m_proj and m_init and m_proj.group(1) != m_init.group(1):
            findings.append(_finding(
                "should_fix",
                "TASKTREE_VERSION_MISMATCH",
                f"Task-Tree version mismatch: pyproject.toml={m_proj.group(1)} vs __init__.py={m_init.group(1)}",
                "Keep pyproject.toml and task_tree/__init__.py versions synchronized.",
            ))
    tests_dir = tasktree_repo / "tests"
    if not tests_dir.is_dir() or not list(tests_dir.glob("test_*.py")):
        findings.append(_finding("must_fix", "TASKTREE_TESTS_MISSING", "Task-Tree repo missing unit tests", str(tests_dir)))
    return findings


def audit_pr_backport_drift(
    manifest_path: Path,
    *,
    repo_roots: dict[str, Path] | None = None,
    live_head_shas: dict[str, str] | None = None,
) -> list[dict[str, str]]:
    """Audit upstream PR review-fix backport ledger (gracefully skips if manifest absent)."""
    if not manifest_path.is_file():
        return []
    from infer_rsi.ops.pr_backport_guard import audit_backport_manifest

    return audit_backport_manifest(
        manifest_path,
        repo_roots=repo_roots,
        live_head_shas=live_head_shas,
    )


def audit_tool_kb_profile(
    profile_log_path: Path | Sequence[Path],
    *,
    registry_path: Path | None = None,
    wiki_dir: Path | None = None,
    ledger_path: Path | None = None,
    out_md_path: Path | None = None,
    stale_rot_min_calls: int = 100,
) -> list[dict[str, str]]:
    """Analyze tool/KB profile JSONL(s), refresh Markdown report, and close P0/P1/stale-P2 loops."""
    raw_paths = [profile_log_path] if isinstance(profile_log_path, Path) else list(profile_log_path)
    existing_paths = [Path(p) for p in raw_paths if Path(p).is_file()]
    if not existing_paths:
        return []
    from infer_rsi.ops.tool_kb_profiler import analyze_profile_logs, render_profile_markdown

    report = analyze_profile_logs(
        existing_paths,
        registry_path=registry_path if (registry_path and registry_path.is_file()) else None,
        wiki_dir=wiki_dir if (wiki_dir and wiki_dir.is_dir()) else None,
        ledger_path=ledger_path,
    )
    if out_md_path is not None:
        out_md_path.parent.mkdir(parents=True, exist_ok=True)
        out_md_path.write_text(render_profile_markdown(report), encoding="utf-8")

    findings: list[dict[str, str]] = []
    unconsumed = report.get("unconsumed_actions") or []
    for act in unconsumed:
        if act.get("priority") == "P0" and act.get("quadrant") == "TOOL_CEILING_FIX_NOW":
            findings.append(_finding(
                "must_fix",
                "UNCONSUMED_TOOL_PROFILE_P0",
                f"Unconsumed P0 tool defect '{act['action_id']}': {act['summary']}",
                f"{act['evidence']} — {act['recommended_fix']} Then mark consumed via `tool_kb_profiler consume`.",
            ))
        elif act.get("priority") == "P1" and act.get("quadrant") == "MODEL_OR_GATE_GAP":
            findings.append(_finding(
                "should_fix",
                "UNCONSUMED_TOOL_PROFILE_P1",
                f"Unconsumed P1 model/gate gap '{act['action_id']}': {act['summary']}",
                f"{act['evidence']} — {act['recommended_fix']} Then mark consumed via `tool_kb_profiler consume`.",
            ))
    total_calls = int((report.get("summary") or {}).get("total_tool_calls") or 0)
    stale_p2 = [
        a for a in unconsumed
        if a.get("priority") == "P2" and a.get("quadrant") in ("TOOL_ROT_CANDIDATE", "MODEL_OUTGREW_TOOL")
    ]
    if total_calls >= stale_rot_min_calls and stale_p2:
        sample = ", ".join(str(a["action_id"]) for a in stale_p2[:6])
        extra = f" (+{len(stale_p2) - 6} more)" if len(stale_p2) > 6 else ""
        findings.append(_finding(
            "should_fix",
            "STALE_TOOL_ROT_UNCONSUMED",
            f"{len(stale_p2)} unconsumed P2 anti-rot/outgrew action(s) after {total_calls} profiled calls",
            f"Sample: {sample}{extra}. Resolve each by: (1) delete/merge, (2) mark `deprecated` in SCRIPT_REGISTRY.json, or (3) justify via `tool_kb_profiler consume`.",
        ))
    return findings


def evaluate_auto_trigger(
    findings: list[dict[str, str]],
    *,
    stalled_rounds: int = 0,
    hours_since_last_audit: float = 0.0,
    rfc_delta_count: int = 0,
    cooldown_hours: float = 4.0,
    prev_finding_keys: set[str] | None = None,
) -> dict[str, Any]:
    """Determine whether the Outer Meta-Audit Loop should trigger automatically.

    Anti-footgun guards:
      - Delta fingerprint: only NEW must_fix codes bypass cooldown.
      - Cooldown lock (default 4h): prevents outer-loop self-oscillation on known items.
    """
    prev_keys = prev_finding_keys or set()
    cur_keys = {f"{f['severity']}:{f['code']}:{f['title']}" for f in findings}
    new_must = [f for f in findings if f["severity"] == "must_fix" and f"{f['severity']}:{f['code']}:{f['title']}" not in prev_keys]
    must_n = sum(1 for f in findings if f["severity"] == "must_fix")
    should_n = sum(1 for f in findings if f["severity"] == "should_fix")
    in_cooldown = hours_since_last_audit > 0.0 and hours_since_last_audit < cooldown_hours
    reasons: list[str] = []
    if new_must:
        reasons.append(f"{len(new_must)} NEW must_fix gate violation(s)")
    elif must_n > 0 and not in_cooldown:
        reasons.append(f"{must_n} must_fix gate violation(s)")
    if not in_cooldown:
        if stalled_rounds >= 3:
            reasons.append(f"inner loop stalled for {stalled_rounds} consecutive rounds (<1% Pareto gain)")
        if hours_since_last_audit >= 48.0:
            reasons.append(f"{hours_since_last_audit:.1f}h elapsed since last outer audit (>=48h)")
        has_new_rfc = any(
            f["code"] == "RFC_COMMENT_DELTAS"
            and f"{f['severity']}:{f['code']}:{f['title']}" not in prev_keys
            for f in findings
        )
        if rfc_delta_count > 0 and (not prev_keys or has_new_rfc or not any(f["code"] == "RFC_COMMENT_DELTAS" for f in findings)):
            reasons.append(f"{rfc_delta_count} upstream RFC comment delta(s) require synthesis")
    trigger = bool(reasons)
    return {
        "trigger_outer_audit": trigger,
        "recommended_action": "run_outer_audit_and_pivot" if trigger else "continue_inner_loop",
        "in_cooldown": in_cooldown and not bool(new_must),
        "must_fix": must_n,
        "should_fix": should_n,
        "finding_keys": sorted(cur_keys),
        "reasons": reasons,
    }


def run_mechanical_audit(
    repo_root: Path,
    *,
    scorecard_path: Path | None = None,
    digest_path: Path | None = None,
    state_file: Path | None = None,
    tasktree_path: Path | None = None,
    tasktree_repo: Path | None = None,
    backport_manifest_path: Path | None = None,
    backport_repo_roots: dict[str, Path] | None = None,
    profile_log_path: Path | None = None,
    profile_ledger_path: Path | None = None,
    profile_report_md_path: Path | None = None,
    stalled_rounds: int = 0,
    hours_since_last_audit: float | None = None,
    cooldown_hours: float = 4.0,
    record_outer_audit: bool = False,
) -> dict[str, Any]:
    """Run all deterministic mechanical audit checks and return structured JSON."""
    now_dt = dt.datetime.now(dt.timezone.utc).replace(microsecond=0)
    prev_state: dict[str, Any] = {}
    if state_file and state_file.is_file():
        try:
            prev_state = json.loads(state_file.read_text(encoding="utf-8"))
        except Exception:
            prev_state = {}
    if hours_since_last_audit is None:
        last_ts = prev_state.get("last_outer_audit_utc")
        if last_ts:
            try:
                prev_dt = dt.datetime.fromisoformat(str(last_ts).replace("Z", "+00:00"))
                hours_since_last_audit = max(0.0, (now_dt - prev_dt).total_seconds() / 3600.0)
            except ValueError:
                hours_since_last_audit = 0.0
        else:
            hours_since_last_audit = 0.0
    findings: list[dict[str, str]] = []
    findings.extend(audit_repo_hygiene(repo_root))
    from infer_rsi.ops.optimal_profiles import audit_runner_config_parity
    findings.extend(audit_runner_config_parity(repo_root))
    sc_path = scorecard_path or (repo_root / "docs" / "series" / "scorecard_data.js")
    if sc_path.is_file():
        findings.extend(audit_scorecard_payload(_load_scorecard_js(sc_path), label=sc_path.stem))
    d_path = digest_path or (repo_root / ".local_private" / "intel_state" / "intel_digest_latest.md")
    intel_findings, rfc_deltas = audit_intel_digest(d_path)
    findings.extend(intel_findings)
    tt_path = tasktree_path or (repo_root / ".local_private" / "tasktree" / ".tasktree" / "tree.json")
    if tt_path.is_file():
        findings.extend(audit_tasktree_health(tt_path))
    tt_repo = tasktree_repo or (repo_root.parent / "Task-Tree-For-Agent-And-Human")
    if tt_repo.is_dir():
        findings.extend(audit_tasktree_repo_hygiene(tt_repo))
    bp_path = backport_manifest_path or (repo_root / ".local_private" / "state" / "pr_backport_manifest.json")
    if bp_path.is_file():
        bp_roots = dict(backport_repo_roots) if backport_repo_roots is not None else {}
        if not bp_roots:
            for key in ("vllm-ascend", "mallm"):
                cand = repo_root.parent / key
                if cand.is_dir():
                    bp_roots[key] = cand
        findings.extend(audit_pr_backport_drift(bp_path, repo_roots=bp_roots or None))
    if profile_log_path is not None:
        prof_logs: list[Path] = [profile_log_path] if profile_log_path.is_file() else []
    else:
        from infer_rsi.ops.tool_kb_profiler import discover_profile_logs
        prof_logs = discover_profile_logs(repo_root)
    if prof_logs:
        prof_ledger = profile_ledger_path or (repo_root / ".local_private" / "state" / "tool_kb_evolution_consumed.json")
        prof_md = profile_report_md_path or (repo_root / ".local_private" / "results" / "tool_kb_profile_latest.md")
        findings.extend(audit_tool_kb_profile(
            prof_logs,
            registry_path=repo_root / "infer_rsi" / "ops" / "SCRIPT_REGISTRY.json",
            ledger_path=prof_ledger,
            out_md_path=prof_md,
        ))
    prev_keys = set(prev_state.get("last_finding_keys") or [])
    trigger = evaluate_auto_trigger(
        findings,
        stalled_rounds=stalled_rounds,
        hours_since_last_audit=hours_since_last_audit,
        rfc_delta_count=rfc_deltas,
        cooldown_hours=cooldown_hours,
        prev_finding_keys=prev_keys,
    )
    if state_file:
        state_file.parent.mkdir(parents=True, exist_ok=True)
        new_state = dict(prev_state)
        new_state["last_mechanical_scan_utc"] = now_dt.isoformat().replace("+00:00", "Z")
        new_state["last_finding_keys"] = trigger["finding_keys"]
        if record_outer_audit:
            new_state["last_outer_audit_utc"] = now_dt.isoformat().replace("+00:00", "Z")
        state_file.write_text(json.dumps(new_state, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return {
        "schema_version": "1.1.0",
        "generated_at_utc": now_dt.isoformat().replace("+00:00", "Z"),
        "repo_root": str(repo_root),
        "hours_since_last_audit": round(hours_since_last_audit, 2),
        "summary": trigger,
        "findings": findings,
    }
