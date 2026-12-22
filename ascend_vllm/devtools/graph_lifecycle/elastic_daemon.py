# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Track G-LC Phase 4B: Closed-Loop Elastic Sleep/Wake Daemon.

Connects Rust `proxy_rs` V2.10 (`/stats`, `/v1/capacity/drain-forecast`) with
Phase 4A (`plan_elastic_transition`) and fail-closed worker `/sleep` / `/wake_up`
control using asymmetric hysteresis (1-tick fast wake, N-tick cautious sleep) and
cooldown anti-thrashing guards.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
import time
from typing import Any

from ascend_vllm.devtools.graph_lifecycle.elastic_controller import (
    _find_pool_entry,
    _http_json,
    run_elastic_role_rebind,
)
from ascend_vllm.devtools.graph_lifecycle.elastic_policy import (
    DEFAULT_WAKE_TIME_MS,
    StandbyWorker,
    plan_elastic_transition,
    schedule_topology_aware_wake_waves,
)


@dataclass
class DaemonTickRecord:
    tick: int
    decision: str
    executed: bool
    action_status: str
    target: str = ""
    latency_ms: float = 0.0
    active_p_pods: int = 0
    active_d_pods: int = 0
    standby_count: int = 0
    reason: str = ""


@dataclass
class ElasticDaemonSummary:
    ok: bool
    ticks_run: int
    sleeps_executed: int = 0
    wakes_executed: int = 0
    rebinds_executed: int = 0
    rollbacks: int = 0
    standby_remaining: list[dict[str, Any]] = field(default_factory=list)
    events: list[DaemonTickRecord] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _execute_sleep_worker(
    r_base: str,
    role: str,
    host: str,
    port: int,
    *,
    drain_timeout_s: float,
    poll_s: float,
    req_timeout_s: float,
) -> tuple[bool, str, float]:
    t0 = time.monotonic()
    body = {"role": role, "host": host, "port": port}
    dc, _ = _http_json("POST", f"{r_base}/instances/drain", body, timeout_s=req_timeout_s)
    if dc != 200:
        return False, f"drain_http_{dc}", round((time.monotonic() - t0) * 1000.0, 2)
    deadline = time.monotonic() + drain_timeout_s
    drained = False
    while time.monotonic() <= deadline:
        sc, st = _http_json("GET", f"{r_base}/stats", timeout_s=req_timeout_s)
        if sc == 200 and isinstance(st, dict):
            ent, _ = _find_pool_entry(st, role, host, port)
            if ent is None or int(ent.get("active_reqs", 0)) == 0:
                drained = True
                break
        time.sleep(poll_s)
    if not drained:
        _http_json("POST", f"{r_base}/instances/add", body, timeout_s=req_timeout_s)
        return False, "drain_timeout_rolled_back", round((time.monotonic() - t0) * 1000.0, 2)
    _http_json("POST", f"{r_base}/instances/remove", body, timeout_s=req_timeout_s)
    sc, _ = _http_json("POST", f"http://{host}:{port}/sleep?level=1", timeout_s=req_timeout_s)
    ms = round((time.monotonic() - t0) * 1000.0, 2)
    if sc != 200:
        _http_json("POST", f"{r_base}/instances/add", body, timeout_s=req_timeout_s)
        return False, f"sleep_http_{sc}_rolled_back", ms
    return True, "SLEEP_OK", ms


def _execute_wake_worker(
    r_base: str,
    w: StandbyWorker,
    *,
    health_timeout_s: float,
    poll_s: float,
    req_timeout_s: float,
) -> tuple[bool, str, float]:
    t0 = time.monotonic()
    w_base = f"http://{w.host}:{w.port}"
    wc, _ = _http_json("POST", f"{w_base}/wake_up", timeout_s=req_timeout_s)
    if wc != 200:
        return False, f"wake_http_{wc}", round((time.monotonic() - t0) * 1000.0, 2)
    deadline = time.monotonic() + health_timeout_s
    healthy = False
    while time.monotonic() <= deadline:
        hc, _ = _http_json("GET", f"{w_base}/health", timeout_s=min(5.0, req_timeout_s))
        if hc == 200:
            healthy = True
            break
        time.sleep(poll_s)
    if not healthy:
        return False, "wake_health_timeout", round((time.monotonic() - t0) * 1000.0, 2)
    ac, _ = _http_json(
        "POST", f"{r_base}/instances/add", {"role": w.role, "host": w.host, "port": w.port}, timeout_s=req_timeout_s
    )
    ms = round((time.monotonic() - t0) * 1000.0, 2)
    return (ac == 200), ("WAKE_OK" if ac == 200 else f"readmit_http_{ac}"), ms


def _execute_wake_waves(
    r_base: str,
    waves: list[list[StandbyWorker]],
    *,
    health_timeout_s: float,
    poll_s: float,
    req_timeout_s: float,
) -> tuple[list[StandbyWorker], list[str], float]:
    """Wake cross-chip dies in parallel per wave and serialize co-packaged siblings."""
    t0 = time.monotonic()
    woken: list[StandbyWorker] = []
    errors: list[str] = []
    for wave in waves:
        if len(wave) == 1:
            ok, msg, _ = _execute_wake_worker(
                r_base, wave[0], health_timeout_s=health_timeout_s, poll_s=poll_s, req_timeout_s=req_timeout_s
            )
            if ok:
                woken.append(wave[0])
            else:
                errors.append(f"{wave[0].host}:{wave[0].port}:{msg}")
        else:
            with ThreadPoolExecutor(max_workers=len(wave)) as pool:
                futs = [
                    (
                        w,
                        pool.submit(
                            _execute_wake_worker,
                            r_base,
                            w,
                            health_timeout_s=health_timeout_s,
                            poll_s=poll_s,
                            req_timeout_s=req_timeout_s,
                        ),
                    )
                    for w in wave
                ]
                for w, fut in futs:
                    ok, msg, _ = fut.result()
                    if ok:
                        woken.append(w)
                    else:
                        errors.append(f"{w.host}:{w.port}:{msg}")
    return woken, errors, round((time.monotonic() - t0) * 1000.0, 2)


def run_elastic_daemon(
    *,
    router_url: str,
    max_ticks: int = 10,
    tick_interval_s: float = 5.0,
    cooldown_s: float = 15.0,
    scale_in_confirm_ticks: int = 2,
    dry_run: bool = True,
    initial_standby: list[StandbyWorker] | None = None,
    min_prefill_peers: int = 1,
    min_decode_peers: int = 1,
    allow_role_shift: bool = False,
    apc_hit_rate: float | None = None,
    avg_l_out: float = 256.0,
    weight_nz_mode: int = 1,
    rl_enabled: bool = False,
    wake_time_ms: float = DEFAULT_WAKE_TIME_MS,
    boot_time_ms: float = 300_000.0,
    avg_remaining_tokens: float = 256.0,
    drain_timeout_s: float = 30.0,
    health_timeout_s: float = 15.0,
    poll_s: float = 0.2,
    request_timeout_s: float = 15.0,
) -> ElasticDaemonSummary:
    """Run bounded closed-loop elastic sleep/wake control with hysteresis & cooldown."""
    r_base = router_url.rstrip("/")
    standby: list[StandbyWorker] = list(initial_standby or [])
    summary = ElasticDaemonSummary(ok=True, ticks_run=0)
    quiet_streak = 0
    last_mutation_ts = -1e9

    for tick in range(1, max(1, int(max_ticks)) + 1):
        summary.ticks_run = tick
        sc, stats = _http_json("GET", f"{r_base}/stats", timeout_s=request_timeout_s)
        fc, forecast = _http_json(
            "GET",
            f"{r_base}/v1/capacity/drain-forecast?boot_time_ms={boot_time_ms}&avg_remaining_tokens={avg_remaining_tokens}",
            timeout_s=request_timeout_s,
        )
        if sc != 200 or fc != 200 or not isinstance(stats, dict) or not isinstance(forecast, dict):
            summary.ok = False
            summary.events.append(DaemonTickRecord(tick=tick, decision="ERROR", executed=False, action_status=f"http_{sc}_{fc}"))
            break
        plan = plan_elastic_transition(
            stats=stats, forecast=forecast, standby_workers=standby,
            apc_hit_rate=apc_hit_rate, avg_l_out=avg_l_out,
            min_prefill_peers=min_prefill_peers, min_decode_peers=min_decode_peers,
            allow_role_shift=allow_role_shift,
            weight_nz_mode=weight_nz_mode, rl_enabled=rl_enabled, wake_time_ms=wake_time_ms,
        )
        now = time.monotonic()
        in_cooldown = (now - last_mutation_ts) < cooldown_s
        if plan.action == "SLEEP_EXCESS":
            quiet_streak += 1
        else:
            quiet_streak = 0

        rec = DaemonTickRecord(
            tick=tick, decision=plan.action, executed=False, action_status="NOOP",
            target=f"{plan.target_host}:{plan.target_port}" if plan.target_port else "",
            active_p_pods=plan.active_p_pods, active_d_pods=plan.active_d_pods,
            standby_count=len(standby), reason=plan.reason,
        )
        if plan.action == "WAKE_STANDBY" and standby:
            needed = max(1, plan.recommended_d_pods - plan.active_d_pods)
            d_standby = [s for s in standby if s.role == "decode"]
            waves = schedule_topology_aware_wake_waves(d_standby, count=min(needed, len(d_standby)))
            if dry_run:
                rec.action_status = f"DRY_RUN_WAKE_{len(waves)}W"
            else:
                woken, errs, ms = _execute_wake_waves(
                    r_base, waves, health_timeout_s=health_timeout_s, poll_s=poll_s, req_timeout_s=request_timeout_s
                )
                rec.executed = len(woken) > 0 and not errs
                rec.action_status = "WAKE_OK" if not errs else ";".join(errs)
                rec.latency_ms = ms
                for w in woken:
                    standby.remove(w)
                summary.wakes_executed += len(woken)
                if woken:
                    last_mutation_ts = time.monotonic()
                if errs:
                    summary.ok = False
        elif plan.action == "SHIFT_PD_RATIO" and allow_role_shift:
            donor = "decode" if plan.role == "prefill" else "prefill"
            if in_cooldown:
                rec.action_status = "COOLDOWN_DEFERRED"
            elif dry_run:
                rec.action_status = "DRY_RUN_REBIND"
            else:
                rb = run_elastic_role_rebind(
                    router_url=r_base,
                    worker_host=plan.target_host,
                    worker_port=plan.target_port,
                    from_role=donor,
                    to_role=plan.role,
                    min_remaining_peers=min_prefill_peers if donor == "prefill" else min_decode_peers,
                    drain_timeout_s=drain_timeout_s,
                    poll_interval_s=poll_s,
                    request_timeout_s=request_timeout_s,
                )
                rec.executed, rec.action_status, rec.latency_ms = rb.ok, rb.verdict, rb.drain_ms + rb.rebind_ms
                if rb.ok:
                    summary.rebinds_executed += 1
                    last_mutation_ts = time.monotonic()
                elif rb.rollback_triggered:
                    summary.rollbacks += 1
        elif plan.action == "SLEEP_EXCESS":
            if in_cooldown:
                rec.action_status = "COOLDOWN_DEFERRED"
            elif quiet_streak < scale_in_confirm_ticks:
                rec.action_status = f"HYSTERESIS_WAIT_{quiet_streak}_OF_{scale_in_confirm_ticks}"
            elif dry_run:
                rec.action_status = "DRY_RUN_SLEEP"
            else:
                ok, st_msg, ms = _execute_sleep_worker(
                    r_base, plan.role, plan.target_host, plan.target_port,
                    drain_timeout_s=drain_timeout_s, poll_s=poll_s, req_timeout_s=request_timeout_s,
                )
                rec.executed, rec.action_status, rec.latency_ms = ok, st_msg, ms
                if ok:
                    standby.append(StandbyWorker(role=plan.role, host=plan.target_host, port=plan.target_port, level=1))
                    summary.sleeps_executed += 1
                    quiet_streak = 0
                    last_mutation_ts = time.monotonic()
                elif "rolled_back" in st_msg:
                    summary.rollbacks += 1
        rec.standby_count = len(standby)
        summary.events.append(rec)
        if tick < max_ticks and tick_interval_s > 0:
            time.sleep(tick_interval_s)

    summary.standby_remaining = [asdict(w) for w in standby]
    return summary
