# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Track G-LC Phase 3B: Zero-Downtime Elastic Sleep/Wake Controller.

Orchestrates fail-closed online worker suspend/resume against Rust `proxy_rs`
V2.10 (`/stats`, `/instances/drain`, `/instances/remove`, `/instances/add`)
and vLLM-Ascend `/sleep`, `/wake_up`, `/health` endpoints:
  1. Fail-Before-Release preflight (`evaluate_nz_sleep_preflight`) BEFORE any mutation.
  2. Pool quorum check (`remaining_peers >= min_remaining_peers`).
  3. Graceful drain (`active_reqs == 0`) with automatic `/instances/add` rollback on timeout.
  4. `POST /sleep?level=1` -> optional dwell -> `POST /wake_up` -> `/health == 200`.
  5. Optional zero-recompile log audit + deterministic golden probe BEFORE re-admission.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
from pathlib import Path
import time
from typing import Any
import urllib.error
import urllib.request

from ascend_vllm.devtools.graph_lifecycle.adapters import audit_worker_log_for_recapture_invariants
from ascend_vllm.devtools.graph_lifecycle.sleep_policy import evaluate_nz_sleep_preflight


def _http_json(
    method: str,
    url: str,
    payload: dict[str, Any] | None = None,
    timeout_s: float = 15.0,
) -> tuple[int, Any]:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"Content-Type": "application/json"} if data is not None else {}
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            raw = resp.read().decode("utf-8", errors="replace").strip()
            if not raw:
                return resp.status, {}
            try:
                return resp.status, json.loads(raw)
            except json.JSONDecodeError:
                return resp.status, {"raw": raw}
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")[:300]
        return exc.code, {"error": body}
    except Exception as exc:
        return 0, {"error": str(exc)}


@dataclass
class ElasticSleepCycleReport:
    ok: bool
    verdict: str
    role: str
    worker_host: str
    worker_port: int
    level: int
    preflight_reason: str = ""
    slot_epoch_before: int | None = None
    slot_epoch_after: int | None = None
    drain_ms: float = 0.0
    sleep_ms: float = 0.0
    wake_ms: float = 0.0
    health_ms: float = 0.0
    reenter_ms: float = 0.0
    post_freeze_compiles: int | None = None
    golden_ok: bool | None = None
    rollback_triggered: bool = False
    errors: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


_LIVE_STATES = frozenset({"live", "ready"})


def _is_live_state(state: Any) -> bool:
    return str(state if state is not None else "live").strip().lower() in _LIVE_STATES


def _find_pool_entry(stats: dict[str, Any], role: str, host: str, port: int) -> tuple[dict[str, Any] | None, int]:
    key = "prefillers" if role == "prefill" else "decoders"
    nodes = [n for n in (stats.get(key) or []) if isinstance(n, dict)]
    ready_count = sum(1 for n in nodes if _is_live_state(n.get("state")))
    for n in nodes:
        if str(n.get("host")) == str(host) and int(n.get("port", -1)) == int(port):
            return n, ready_count
    return None, ready_count


def run_elastic_sleep_cycle(
    *,
    router_url: str,
    worker_host: str,
    worker_port: int,
    role: str = "decode",
    level: int = 1,
    weight_nz_mode: int = 1,
    rl_enabled: bool = False,
    allow_inference_level1_nz: bool = True,
    min_remaining_peers: int = 1,
    drain_timeout_s: float = 30.0,
    poll_interval_s: float = 0.25,
    sleep_dwell_s: float = 0.0,
    remove_while_asleep: bool = True,
    health_timeout_s: float = 15.0,
    worker_log_path: str | Path | None = None,
    require_zero_recompiles: bool = True,
    golden_model: str = "",
    golden_prompt: str = "",
    expected_golden_substring: str = "",
    request_timeout_s: float = 30.0,
) -> ElasticSleepCycleReport:
    """Execute fail-closed online drain -> sleep -> wake -> verify -> re-admit cycle."""
    r_base = router_url.rstrip("/")
    w_base = f"http://{worker_host}:{worker_port}"
    rep = ElasticSleepCycleReport(
        ok=False, verdict="GLC_SLEEP_CYCLE_FAILED", role=role,
        worker_host=worker_host, worker_port=int(worker_port), level=int(level),
    )

    # 1. Fail-Before-Release preflight BEFORE any side effect on router or worker.
    pre = evaluate_nz_sleep_preflight(
        level=level, weight_nz_mode=weight_nz_mode, rl_enabled=rl_enabled,
        allow_inference_level1_nz=allow_inference_level1_nz,
    )
    rep.preflight_reason = pre.reason
    if not pre.allowed:
        rep.verdict = "GLC_SLEEP_PREFLIGHT_REJECTED"
        rep.errors.append(pre.reason)
        return rep

    # 2. Router quorum & target presence check.
    code, stats = _http_json("GET", f"{r_base}/stats", timeout_s=request_timeout_s)
    if code != 200 or not isinstance(stats, dict):
        rep.errors.append(f"router /stats failed: HTTP {code}")
        return rep
    entry, ready_cnt = _find_pool_entry(stats, role, worker_host, worker_port)
    if entry is None:
        rep.errors.append(f"worker {role}@{worker_host}:{worker_port} not registered in router")
        return rep
    if ready_cnt - 1 < min_remaining_peers:
        rep.verdict = "GLC_SLEEP_QUORUM_REJECTED"
        rep.errors.append(f"pool quorum unsafe: ready={ready_cnt}, min_remaining_peers={min_remaining_peers}")
        return rep
    rep.slot_epoch_before = int(entry.get("slot_epoch", 0))
    inst_body = {"role": role, "host": worker_host, "port": int(worker_port)}

    # 3. Graceful drain with automatic rollback on timeout.
    t_drain = time.monotonic()
    d_code, _ = _http_json("POST", f"{r_base}/instances/drain", inst_body, timeout_s=request_timeout_s)
    if d_code != 200:
        rep.errors.append(f"router /instances/drain failed: HTTP {d_code}")
        return rep
    drained = False
    deadline = time.monotonic() + drain_timeout_s
    while time.monotonic() <= deadline:
        sc, cur_stats = _http_json("GET", f"{r_base}/stats", timeout_s=request_timeout_s)
        if sc == 200 and isinstance(cur_stats, dict):
            cur_entry, _ = _find_pool_entry(cur_stats, role, worker_host, worker_port)
            if cur_entry is None or int(cur_entry.get("active_reqs", 0)) == 0:
                drained = True
                break
        time.sleep(poll_interval_s)
    rep.drain_ms = round((time.monotonic() - t_drain) * 1000.0, 2)
    if not drained:
        rep.rollback_triggered = True
        _http_json("POST", f"{r_base}/instances/add", inst_body, timeout_s=request_timeout_s)
        rep.verdict = "GLC_DRAIN_TIMEOUT_ROLLED_BACK"
        rep.errors.append(f"drain timed out after {drain_timeout_s}s; rolled back via /instances/add")
        return rep
    if remove_while_asleep:
        _http_json("POST", f"{r_base}/instances/remove", inst_body, timeout_s=request_timeout_s)

    # 4. Worker sleep(level) -> dwell -> wake_up -> /health.
    t_sleep = time.monotonic()
    s_code, s_body = _http_json("POST", f"{w_base}/sleep?level={int(level)}", timeout_s=request_timeout_s)
    rep.sleep_ms = round((time.monotonic() - t_sleep) * 1000.0, 2)
    if s_code != 200:
        rep.rollback_triggered = True
        _http_json("POST", f"{r_base}/instances/add", inst_body, timeout_s=request_timeout_s)
        rep.verdict = "GLC_SLEEP_HTTP_FAILED_ROLLED_BACK"
        rep.errors.append(f"worker /sleep?level={level} failed: HTTP {s_code} {s_body}")
        return rep
    if sleep_dwell_s > 0:
        time.sleep(sleep_dwell_s)

    t_wake = time.monotonic()
    w_code, w_body = _http_json("POST", f"{w_base}/wake_up", timeout_s=request_timeout_s)
    rep.wake_ms = round((time.monotonic() - t_wake) * 1000.0, 2)
    if w_code != 200:
        rep.verdict = "GLC_WAKEUP_FAILED"
        rep.errors.append(f"worker /wake_up failed: HTTP {w_code} {w_body}")
        return rep

    t_hlth = time.monotonic()
    healthy = False
    h_deadline = time.monotonic() + health_timeout_s
    while time.monotonic() <= h_deadline:
        hc, _ = _http_json("GET", f"{w_base}/health", timeout_s=min(5.0, request_timeout_s))
        if hc == 200:
            healthy = True
            break
        time.sleep(poll_interval_s)
    rep.health_ms = round((time.monotonic() - t_hlth) * 1000.0, 2)
    if not healthy:
        rep.verdict = "GLC_WAKE_HEALTH_TIMEOUT"
        rep.errors.append(f"worker /health did not return 200 within {health_timeout_s}s")
        return rep

    # 5. Zero-recompile log audit & deterministic golden parity probe BEFORE re-admission.
    if worker_log_path:
        log_txt = Path(worker_log_path).read_text(encoding="utf-8", errors="replace")
        aud = audit_worker_log_for_recapture_invariants(log_txt, require_freeze_witness=False)
        rep.post_freeze_compiles = int(aud.get("post_freeze_compiles", 0))
        if require_zero_recompiles and not aud.get("ok", False):
            rep.verdict = "GLC_POST_WAKE_RECOMPILE_BLOCKED"
            rep.errors.extend(aud.get("errors") or [])
            return rep
    if golden_prompt and golden_model:
        gc_code, gc_body = _http_json(
            "POST", f"{w_base}/v1/chat/completions",
            {"model": golden_model, "messages": [{"role": "user", "content": golden_prompt}], "temperature": 0.0, "max_tokens": 32},
            timeout_s=request_timeout_s,
        )
        content = ""
        if gc_code == 200 and isinstance(gc_body, dict):
            choices = gc_body.get("choices") or []
            if choices and isinstance(choices[0], dict):
                content = str((choices[0].get("message") or {}).get("content") or "")
        rep.golden_ok = bool(gc_code == 200 and content.strip() and (not expected_golden_substring or expected_golden_substring in content))
        if not rep.golden_ok:
            rep.verdict = "GLC_POST_WAKE_GOLDEN_FAILED"
            rep.errors.append(f"post-wake golden probe failed: HTTP {gc_code} content={content[:80]!r}")
            return rep

    # 6. Seamless re-admission into proxy_rs.
    t_add = time.monotonic()
    a_code, a_body = _http_json("POST", f"{r_base}/instances/add", inst_body, timeout_s=request_timeout_s)
    rep.reenter_ms = round((time.monotonic() - t_add) * 1000.0, 2)
    if a_code != 200:
        rep.verdict = "GLC_READMIT_FAILED"
        rep.errors.append(f"router /instances/add failed: HTTP {a_code} {a_body}")
        return rep
    if isinstance(a_body, dict) and "slot_epoch" in a_body:
        rep.slot_epoch_after = int(a_body["slot_epoch"])
    rep.ok = True
    rep.verdict = "GLC_SLEEP_CYCLE_OK"
    return rep


@dataclass
class ElasticRoleRebindReport:
    ok: bool
    verdict: str
    from_role: str
    to_role: str
    worker_host: str
    worker_port: int
    used_atomic_endpoint: bool = False
    old_slot_epoch: int | None = None
    new_slot_epoch: int | None = None
    drain_ms: float = 0.0
    rebind_ms: float = 0.0
    rollback_triggered: bool = False
    errors: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def run_elastic_role_rebind(
    *,
    router_url: str,
    worker_host: str,
    worker_port: int,
    from_role: str,
    to_role: str,
    min_remaining_peers: int = 1,
    drain_timeout_s: float = 30.0,
    poll_interval_s: float = 0.25,
    request_timeout_s: float = 15.0,
) -> ElasticRoleRebindReport:
    """Zero-restart PD role switch via proxy_rs V2.11 /instances/rebind-role (V2.10 fallback)."""
    r_base = router_url.rstrip("/")
    rep = ElasticRoleRebindReport(
        ok=False, verdict="GLC_ROLE_REBIND_FAILED",
        from_role=from_role, to_role=to_role,
        worker_host=worker_host, worker_port=int(worker_port),
    )
    if from_role not in ("prefill", "decode") or to_role not in ("prefill", "decode") or from_role == to_role:
        rep.verdict = "GLC_ROLE_REBIND_INVALID_ROLES"
        rep.errors.append(f"invalid role transition {from_role!r} -> {to_role!r}")
        return rep

    code, stats = _http_json("GET", f"{r_base}/stats", timeout_s=request_timeout_s)
    if code != 200 or not isinstance(stats, dict):
        rep.errors.append(f"router /stats failed: HTTP {code}")
        return rep
    entry, ready_cnt = _find_pool_entry(stats, from_role, worker_host, worker_port)
    if entry is None:
        rep.errors.append(f"worker {from_role}@{worker_host}:{worker_port} not registered")
        return rep
    if ready_cnt - 1 < min_remaining_peers:
        rep.verdict = "GLC_ROLE_REBIND_QUORUM_REJECTED"
        rep.errors.append(f"source pool quorum unsafe: ready={ready_cnt}, min_remaining_peers={min_remaining_peers}")
        return rep

    src_body = {"role": from_role, "host": worker_host, "port": int(worker_port)}
    t_drain = time.monotonic()
    d_code, _ = _http_json("POST", f"{r_base}/instances/drain", src_body, timeout_s=request_timeout_s)
    if d_code != 200:
        rep.errors.append(f"router /instances/drain failed: HTTP {d_code}")
        return rep
    drained = False
    deadline = time.monotonic() + drain_timeout_s
    while time.monotonic() <= deadline:
        sc, cur_stats = _http_json("GET", f"{r_base}/stats", timeout_s=request_timeout_s)
        if sc == 200 and isinstance(cur_stats, dict):
            cur_entry, _ = _find_pool_entry(cur_stats, from_role, worker_host, worker_port)
            if cur_entry is None or int(cur_entry.get("active_reqs", 0)) == 0:
                drained = True
                break
        time.sleep(poll_interval_s)
    rep.drain_ms = round((time.monotonic() - t_drain) * 1000.0, 2)
    if not drained:
        rep.rollback_triggered = True
        _http_json("POST", f"{r_base}/instances/add", src_body, timeout_s=request_timeout_s)
        rep.verdict = "GLC_ROLE_REBIND_DRAIN_TIMEOUT_ROLLED_BACK"
        rep.errors.append(f"drain timed out after {drain_timeout_s}s; rolled back to {from_role}")
        return rep

    t_rebind = time.monotonic()
    rb_code, rb_body = _http_json(
        "POST", f"{r_base}/instances/rebind-role",
        {"from_role": from_role, "to_role": to_role, "host": worker_host, "port": int(worker_port)},
        timeout_s=request_timeout_s,
    )
    if rb_code == 200 and isinstance(rb_body, dict):
        rep.used_atomic_endpoint = True
        rep.old_slot_epoch = int(rb_body["old_slot_epoch"]) if "old_slot_epoch" in rb_body else None
        rep.new_slot_epoch = int(rb_body["new_slot_epoch"]) if "new_slot_epoch" in rb_body else None
    elif rb_code == 404:
        rm_code, rm_body = _http_json("POST", f"{r_base}/instances/remove", src_body, timeout_s=request_timeout_s)
        if rm_code != 200:
            rep.rollback_triggered = True
            _http_json("POST", f"{r_base}/instances/add", src_body, timeout_s=request_timeout_s)
            rep.errors.append(f"V2.10 fallback /instances/remove failed: HTTP {rm_code}")
            return rep
        add_code, add_body = _http_json(
            "POST", f"{r_base}/instances/add",
            {"role": to_role, "host": worker_host, "port": int(worker_port)},
            timeout_s=request_timeout_s,
        )
        if add_code != 200:
            rep.rollback_triggered = True
            _http_json("POST", f"{r_base}/instances/add", src_body, timeout_s=request_timeout_s)
            rep.errors.append(f"V2.10 fallback /instances/add failed: HTTP {add_code}")
            return rep
        if isinstance(rm_body, dict) and "new_slot_epoch" in rm_body:
            rep.old_slot_epoch = int(rm_body["new_slot_epoch"])
        if isinstance(add_body, dict) and "slot_epoch" in add_body:
            rep.new_slot_epoch = int(add_body["slot_epoch"])
    else:
        rep.rollback_triggered = True
        _http_json("POST", f"{r_base}/instances/add", src_body, timeout_s=request_timeout_s)
        rep.errors.append(f"router /instances/rebind-role failed: HTTP {rb_code} {rb_body}")
        return rep

    rep.rebind_ms = round((time.monotonic() - t_rebind) * 1000.0, 2)
    rep.ok = True
    rep.verdict = "GLC_ROLE_REBIND_OK"
    return rep
