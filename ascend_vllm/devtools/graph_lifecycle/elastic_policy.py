# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Track G-LC Phase 4A: Forecast-Driven Elastic Sleep/Wake & P<->D Role-Shift Policy.

Bridges Rust `proxy_rs` V2.10 (`/stats`, `/v1/capacity/drain-forecast`),
`Track G-LC` Phase 3B (`run_elastic_sleep_cycle` ~2.7s wake vs ~475s cold boot),
and our empirical 2D State-Asymmetric Phase Boundary Law (`O13/O15/O16`).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

from ascend_vllm.devtools.graph_lifecycle.sleep_policy import evaluate_nz_sleep_preflight

DEFAULT_WAKE_TIME_MS = 3_000.0
DEFAULT_SLEEP_TIME_MS = 3_700.0
DEFAULT_COLD_BOOT_MS = 300_000.0


@dataclass(frozen=True)
class StandbyWorker:
    role: str
    host: str
    port: int
    level: int = 1
    die_id: int | None = None
    chip_id: int | None = None

    @property
    def resolved_chip_id(self) -> int | None:
        if self.chip_id is not None:
            return int(self.chip_id)
        if self.die_id is not None:
            return int(self.die_id) // 2  # Atlas A3 dual-die package shares one Host->HBM PCIe DMA uplink
        return None


def schedule_topology_aware_wake_waves(
    standby_workers: list[StandbyWorker],
    *,
    count: int | None = None,
) -> list[list[StandbyWorker]]:
    """Group standby workers into PCIe-DMA-contention-free wake waves.

    Atlas A3 empirical physics (dual-die co-packaged chip): waking two co-packaged dies
    (die 14 + die 15) simultaneously splits a single ~22.1 GB/s Host->HBM PCIe
    DMA channel (4.62-4.90s each), delaying first extra capacity by ~2.0s vs
    single-die / cross-chip parallel wake (~2.68s at ~19.7 GB/s per chip).
    Wave 1 therefore schedules at most one die per physical chip; co-packaged
    siblings serialize into subsequent waves so time-to-first-capacity stays ~2.7s.
    """
    pool = list(standby_workers[:count] if count is not None else standby_workers)
    waves: list[list[StandbyWorker]] = []
    remaining = pool
    while remaining:
        wave: list[StandbyWorker] = []
        used_chips: set[tuple[str, int]] = set()
        deferred: list[StandbyWorker] = []
        for w in remaining:
            cid = w.resolved_chip_id
            key = (w.host, cid) if cid is not None else None
            if key is not None and key in used_chips:
                deferred.append(w)
            else:
                if key is not None:
                    used_chips.add(key)
                wave.append(w)
        waves.append(wave)
        remaining = deferred
    return waves


@dataclass
class ElasticPlan:
    action: str  # WAKE_STANDBY | SLEEP_EXCESS | SHIFT_PD_RATIO | SCALE_OUT_COLD | HOLD
    reason: str
    role: str = ""
    target_host: str = ""
    target_port: int = 0
    active_p_pods: int = 0
    active_d_pods: int = 0
    recommended_p_pods: int = 0
    recommended_d_pods: int = 0
    estimated_transition_ms: float = 0.0
    preflight_ok: bool = True
    wake_waves: list[list[str]] = field(default_factory=list)
    steps: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def recommend_pd_topology(
    total_dies: int,
    *,
    apc_hit_rate: float,
    avg_l_out: float = 256.0,
) -> tuple[int, int, str]:
    """Return Pareto-optimal (p_dies, d_dies, regime) per 2D State-Asymmetric Phase Law."""
    if total_dies < 2:
        return total_dies, 0, "SINGLE_DIE_COLOCATED"
    hit = max(0.0, min(1.0, float(apc_hit_rate)))
    if float(avg_l_out) >= 1024.0 or hit >= 0.85:
        d_dies = max(1, total_dies // 2)
        p_dies = total_dies - d_dies
        regime = "REGIME_III_BALANCED_1_1"
    elif hit >= 0.65:
        d_dies = max(1, round(total_dies * 3 / 8))
        p_dies = total_dies - d_dies
        regime = "REGIME_II_MID_5_3"
    else:
        d_dies = max(1, round(total_dies / 4))
        p_dies = total_dies - d_dies
        regime = "REGIME_I_PREFILL_HEAVY_3_1"
    return p_dies, d_dies, regime


_LIVE_STATES = frozenset({"live", "ready"})


def _is_live_state(state: Any) -> bool:
    return str(state if state is not None else "live").strip().lower() in _LIVE_STATES


def _pick_drain_victim(nodes: list[dict[str, Any]]) -> dict[str, Any] | None:
    ready = [n for n in nodes if isinstance(n, dict) and _is_live_state(n.get("state"))]
    if not ready:
        return None
    # Prefer least active requests, tie-breaking by highest slot_id (LIFO elastic tail).
    return min(ready, key=lambda n: (int(n.get("active_reqs", 0)), -int(n.get("slot_id", 0))))


def plan_elastic_transition(
    *,
    stats: dict[str, Any],
    forecast: dict[str, Any],
    standby_workers: list[StandbyWorker] | None = None,
    apc_hit_rate: float | None = None,
    avg_l_out: float = 256.0,
    min_prefill_peers: int = 1,
    min_decode_peers: int = 1,
    allow_role_shift: bool = False,
    weight_nz_mode: int = 1,
    rl_enabled: bool = False,
    allow_inference_level1_nz: bool = True,
    wake_time_ms: float = DEFAULT_WAKE_TIME_MS,
) -> ElasticPlan:
    """Compute a single deterministic, fail-closed elastic action from live router telemetry."""
    p_nodes = [n for n in (stats.get("prefillers") or []) if isinstance(n, dict)]
    d_nodes = [n for n in (stats.get("decoders") or []) if isinstance(n, dict)]
    ready_p = [n for n in p_nodes if _is_live_state(n.get("state"))]
    ready_d = [n for n in d_nodes if _is_live_state(n.get("state"))]
    n_p, n_d = len(ready_p), len(ready_d)

    decision = str(forecast.get("scale_decision", "STEADY"))
    est_drain_ms = float(forecast.get("est_drain_ms", 0.0))
    boot_time_ms = float(forecast.get("boot_time_ms", DEFAULT_COLD_BOOT_MS))
    q_pressure = float(forecast.get("queue_pressure", 0.0))
    rec_d = int(forecast.get("recommended_d_pods", n_d or 1))
    standby = list(standby_workers or [])
    d_standby = [w for w in standby if w.role == "decode"]

    # 1. Warm-standby wake: rescues even short 10-60s bursts that cold boot (~300-475s) misses.
    if decision in ("PREWARM_ANNOUNCED", "SCALE_OUT", "HOLD_BURST_DRAINS_BEFORE_BOOT"):
        if d_standby and (decision != "HOLD_BURST_DRAINS_BEFORE_BOOT" or est_drain_ms > wake_time_ms):
            needed = max(1, rec_d - n_d)
            waves = schedule_topology_aware_wake_waves(d_standby, count=min(needed, len(d_standby)))
            w = waves[0][0]
            wave_strs = [[f"{x.host}:{x.port}" for x in wv] for wv in waves]
            cond_detail = (
                f"est_drain_ms={est_drain_ms:.0f} > wake_time_ms={wake_time_ms:.0f}"
                if decision == "HOLD_BURST_DRAINS_BEFORE_BOOT"
                else f"wake_time_ms={wake_time_ms:.0f} << cold_boot_ms={boot_time_ms:.0f}"
            )
            return ElasticPlan(
                action="WAKE_STANDBY",
                reason=(
                    f"router={decision} ({cond_detail}); "
                    f"wake warm level={w.level} standby {w.host}:{w.port} across {len(waves)} topology-aware wave(s)"
                ),
                role="decode", target_host=w.host, target_port=w.port,
                active_p_pods=n_p, active_d_pods=n_d,
                recommended_p_pods=n_p, recommended_d_pods=max(n_d + 1, rec_d),
                estimated_transition_ms=wake_time_ms,
                wake_waves=wave_strs,
                steps=[
                    f"POST http://{w.host}:{w.port}/wake_up",
                    f"GET http://{w.host}:{w.port}/health == 200",
                    "verify post_freeze_compiles == 0 + golden probe",
                    f"POST /instances/add role=decode {w.host}:{w.port}",
                ],
            )
        if decision in ("PREWARM_ANNOUNCED", "SCALE_OUT"):
            return ElasticPlan(
                action="SCALE_OUT_COLD",
                reason=f"router={decision} with zero sleeping decode standby; request cold pod",
                role="decode", active_p_pods=n_p, active_d_pods=n_d,
                recommended_p_pods=n_p, recommended_d_pods=max(n_d + 1, rec_d),
                estimated_transition_ms=boot_time_ms,
                steps=["provision new decode pod via K8s/HPA", "register via POST /instances/add"],
            )

    # 2. Safe scale-in to warm level=1 sleep (preserves ~2.7s wake while freeing ~53.7 GiB HBM).
    if decision == "SCALE_IN_SAFE" and n_d - 1 >= min_decode_peers:
        pre = evaluate_nz_sleep_preflight(
            level=1, weight_nz_mode=weight_nz_mode, rl_enabled=rl_enabled,
            allow_inference_level1_nz=allow_inference_level1_nz,
        )
        victim = _pick_drain_victim(ready_d)
        if pre.allowed and victim is not None:
            vh, vp = str(victim["host"]), int(victim["port"])
            return ElasticPlan(
                action="SLEEP_EXCESS",
                reason=f"router=SCALE_IN_SAFE (pressure={q_pressure:.2f}); hibernate decode {vh}:{vp} at level=1",
                role="decode", target_host=vh, target_port=vp,
                active_p_pods=n_p, active_d_pods=n_d,
                recommended_p_pods=n_p, recommended_d_pods=n_d - 1,
                estimated_transition_ms=DEFAULT_SLEEP_TIME_MS,
                preflight_ok=True,
                steps=[
                    f"POST /instances/drain role=decode {vh}:{vp}",
                    "wait active_reqs == 0 (rollback via /instances/add on timeout)",
                    f"POST /instances/remove role=decode {vh}:{vp}",
                    f"POST http://{vh}:{vp}/sleep?level=1",
                ],
            )
        return ElasticPlan(
            action="HOLD",
            reason=f"SCALE_IN_SAFE blocked by Fail-Before-Release preflight: {pre.reason}",
            active_p_pods=n_p, active_d_pods=n_d,
            recommended_p_pods=n_p, recommended_d_pods=n_d,
            preflight_ok=False,
        )

    # 3. Optional zero-restart State-Asymmetric P<->D topology rebalance.
    if allow_role_shift and apc_hit_rate is not None and (n_p + n_d) >= 4 and q_pressure < 0.85:
        opt_p, opt_d, regime = recommend_pd_topology(n_p + n_d, apc_hit_rate=apc_hit_rate, avg_l_out=avg_l_out)
        if opt_p != n_p:
            donor = "prefill" if n_p > opt_p else "decode"
            target_role = "decode" if donor == "prefill" else "prefill"
            donor_nodes = ready_p if donor == "prefill" else ready_d
            min_keep = min_prefill_peers if donor == "prefill" else min_decode_peers
            victim = _pick_drain_victim(donor_nodes) if len(donor_nodes) - 1 >= min_keep else None
            if victim is not None:
                vh, vp = str(victim["host"]), int(victim["port"])
                return ElasticPlan(
                    action="SHIFT_PD_RATIO",
                    reason=(
                        f"{regime} (apc_hit={apc_hit_rate:.2f}, avg_l_out={avg_l_out:.0f}) prefers "
                        f"{opt_p}P+{opt_d}D vs current {n_p}P+{n_d}D; shift {donor}->{target_role} on {vh}:{vp}"
                    ),
                    role=target_role, target_host=vh, target_port=vp,
                    active_p_pods=n_p, active_d_pods=n_d,
                    recommended_p_pods=opt_p, recommended_d_pods=opt_d,
                    estimated_transition_ms=DEFAULT_SLEEP_TIME_MS + wake_time_ms,
                    steps=[
                        f"POST /instances/drain role={donor} {vh}:{vp} -> wait active_reqs == 0",
                        f"POST /instances/remove role={donor} {vh}:{vp}",
                        f"rebind KV role {donor}->{target_role} (zero-restart level=1 sleep/wake)",
                        f"POST /instances/add role={target_role} {vh}:{vp}",
                    ],
                )

    return ElasticPlan(
        action="HOLD",
        reason=f"steady state: router={decision}, pressure={q_pressure:.2f}, topology={n_p}P+{n_d}D",
        active_p_pods=n_p, active_d_pods=n_d,
        recommended_p_pods=n_p, recommended_d_pods=n_d,
    )
