// SPDX-License-Identifier: Apache-2.0
//! Opt-in closed-loop automatic tidal P<->D role rebind controller.
//!
//! Monitors live Prefill/Decode queue pressure and EWMA TPOT on a fixed tick,
//! applies sustain hysteresis, donor-idle gating, hard min-P/min-D floor guards,
//! explicit `kv_both` swing-endpoint eligibility, graceful drain with timeout
//! abort recovery, and anti-oscillation cooldown before invoking zero-drop
//! `admin::rebind_backend_role`. Disabled by default (`--auto-rebind-enabled=false`).

use crate::admin::{rebind_backend_role, RebindRoleReq};
use crate::capacity::now_epoch_s;
use crate::pool::{AppState, BackendPool};
use crate::sr_bring::SlotLifecycle;
use axum::http::StatusCode;
use parking_lot::RwLock;
use serde_json::{json, Value};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::time::Duration;

#[derive(Clone, Debug)]
pub struct TidalConfig {
    pub enabled: bool,
    pub allow_all: bool,
    pub swing_endpoints: Vec<(String, u16)>,
    pub min_p: usize,
    pub min_d: usize,
    pub interval_ms: u64,
    pub cooldown_secs: u64,
    pub sustain_ticks: usize,
    pub p2d_sustain_ticks: Option<usize>,
    pub p2d_cooldown_secs: Option<u64>,
    pub drain_timeout_secs: u64,
    pub drain_cooldown_mult: f64,
    pub p_overload_tokens: i64,
    pub d_overload_reqs: i64,
    pub d_tpot_slo_ms: f64,
    pub idle_ratio: f64,
    pub tpot_donor_ratio: f64,
    pub idle_home_p: Option<usize>,
    pub idle_home_ticks: u64,
}

#[derive(Clone, Debug)]
pub struct SlotSnap {
    pub host: String,
    pub port: u16,
    pub state: SlotLifecycle,
    pub active_reqs: i64,
    pub active_tokens: i64,
    pub ewma_tpot_ms: f64,
}

#[derive(Clone, Debug, Default)]
pub struct PoolSnapshot {
    pub prefillers: Vec<SlotSnap>,
    pub decoders: Vec<SlotSnap>,
    pub pending_queue_reqs: usize,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum TidalAction {
    Noop(&'static str),
    StartDrain { from_role: &'static str, to_role: &'static str, host: String, port: u16 },
    CompleteRebind { from_role: &'static str, to_role: &'static str, host: String, port: u16 },
    AbortDrain { role: &'static str, host: String, port: u16 },
}

#[derive(Clone, Debug)]
struct DrainingTarget {
    from_role: &'static str,
    to_role: &'static str,
    host: String,
    port: u16,
    started_epoch_s: u64,
    is_idle_home: bool,
}

pub struct TidalTelemetry {
    pub p_to_d_rebinds: AtomicU64,
    pub d_to_p_rebinds: AtomicU64,
    pub idle_home_rebinds: AtomicU64,
    pub drain_aborts: AtomicU64,
    pub last_rebind_epoch_s: AtomicU64,
    state_label: RwLock<&'static str>,
    last_decision: RwLock<&'static str>,
}

impl Default for TidalTelemetry {
    fn default() -> Self {
        Self {
            p_to_d_rebinds: AtomicU64::new(0),
            d_to_p_rebinds: AtomicU64::new(0),
            idle_home_rebinds: AtomicU64::new(0),
            drain_aborts: AtomicU64::new(0),
            last_rebind_epoch_s: AtomicU64::new(0),
            state_label: RwLock::new("idle"),
            last_decision: RwLock::new("init"),
        }
    }
}

impl TidalTelemetry {
    pub fn set_status(&self, state: &'static str, decision: &'static str) {
        *self.state_label.write() = state;
        *self.last_decision.write() = decision;
    }

    pub fn stats_value(&self, cfg: &TidalConfig) -> Value {
        json!({
            "enabled": cfg.enabled,
            "allow_all": cfg.allow_all,
            "swing_endpoints_count": cfg.swing_endpoints.len(),
            "min_p": cfg.min_p,
            "min_d": cfg.min_d,
            "interval_ms": cfg.interval_ms,
            "cooldown_secs": cfg.cooldown_secs,
            "sustain_ticks": cfg.sustain_ticks,
            "p2d_sustain_ticks": cfg.p2d_sustain_ticks,
            "p2d_cooldown_secs": cfg.p2d_cooldown_secs,
            "idle_home_p": cfg.idle_home_p,
            "idle_home_ticks": cfg.idle_home_ticks,
            "state": *self.state_label.read(),
            "last_decision": *self.last_decision.read(),
            "p_to_d_rebinds": self.p_to_d_rebinds.load(Ordering::Relaxed),
            "d_to_p_rebinds": self.d_to_p_rebinds.load(Ordering::Relaxed),
            "idle_home_rebinds": self.idle_home_rebinds.load(Ordering::Relaxed),
            "drain_aborts": self.drain_aborts.load(Ordering::Relaxed),
            "last_rebind_epoch_s": self.last_rebind_epoch_s.load(Ordering::Relaxed),
        })
    }
}

pub struct TidalController {
    cfg: TidalConfig,
    draining: Option<DrainingTarget>,
    last_rebind_epoch_s: u64,
    last_rebind_dir: Option<&'static str>,
    reversal_streak: u32,
    ema_drain_secs: f64,
    need_p_ticks: usize,
    need_d_ticks: usize,
    idle_ticks: u64,
    last_completed_idle_home: bool,
}

impl TidalController {
    pub fn new(cfg: TidalConfig) -> Self {
        Self {
            cfg,
            draining: None,
            last_rebind_epoch_s: 0,
            last_rebind_dir: None,
            reversal_streak: 0,
            ema_drain_secs: 0.0,
            need_p_ticks: 0,
            need_d_ticks: 0,
            idle_ticks: 0,
            last_completed_idle_home: false,
        }
    }

    pub fn last_completed_was_idle_home(&self) -> bool {
        self.last_completed_idle_home
    }

    /// Optional drain-time dynamic cooldown multiplier (`max(cooldown, mult * EMA(T_drain))`; 0.0 = honor configured cooldown).
    pub fn effective_cooldown_secs(&self) -> u64 {
        let dyn_cd = if self.cfg.drain_cooldown_mult > 0.0 {
            (self.cfg.drain_cooldown_mult * self.ema_drain_secs).ceil() as u64
        } else {
            0
        };
        self.cfg.cooldown_secs.max(dyn_cd)
    }

    pub fn effective_sustain_for_dir(&self, next_dir: &'static str) -> usize {
        if next_dir == "p_to_d" {
            self.cfg.p2d_sustain_ticks.unwrap_or(self.cfg.sustain_ticks).max(1)
        } else {
            self.cfg.sustain_ticks.max(1)
        }
    }

    fn base_cooldown_for_dir(&self, next_dir: &'static str) -> u64 {
        if next_dir != "p_to_d" {
            return self.effective_cooldown_secs();
        }
        let cfg_cd = self.cfg.p2d_cooldown_secs.unwrap_or(self.cfg.cooldown_secs);
        let dyn_cd = if self.cfg.drain_cooldown_mult > 0.0 {
            (self.cfg.drain_cooldown_mult * self.ema_drain_secs).ceil() as u64
        } else {
            0
        };
        cfg_cd.max(dyn_cd)
    }

    /// Anti-ping-pong hysteresis: a genuine 3-phase tidal wave (e.g. D->P -> P->D -> D->P)
    /// uses directional base cooldown, while sustained rapid back-and-forth chatter
    /// (`reversal_streak >= 2` within <=15s windows) escalates (`2x`, min 24s) to kill ping-pong.
    pub fn effective_cooldown_for_dir(&self, next_dir: &'static str) -> u64 {
        let base = self.base_cooldown_for_dir(next_dir);
        match self.last_rebind_dir {
            Some(prev) if prev != next_dir && self.reversal_streak >= 2 => base.saturating_mul(2).max(24),
            _ => base,
        }
    }

    fn is_swing_eligible(&self, host: &str, port: u16) -> bool {
        if self.cfg.allow_all {
            return true;
        }
        self.cfg.swing_endpoints.iter().any(|(h, p)| h == host && *p == port)
    }

    fn pick_lightest_swing(&self, snaps: &[SlotSnap]) -> Option<(String, u16)> {
        snaps
            .iter()
            .filter(|s| s.state == SlotLifecycle::Live && self.is_swing_eligible(&s.host, s.port))
            .min_by_key(|s| (s.active_reqs, s.active_tokens, s.port))
            .map(|s| (s.host.clone(), s.port))
    }

    pub fn evaluate_tick(&mut self, snap: &PoolSnapshot, now_s: u64) -> TidalAction {
        if !self.cfg.enabled {
            return TidalAction::Noop("disabled");
        }
        if let Some(target) = self.draining.clone() {
            let donor = if target.from_role == "prefill" { &snap.prefillers } else { &snap.decoders };
            let Some(slot) = donor.iter().find(|s| s.host == target.host && s.port == target.port) else {
                self.draining = None;
                return TidalAction::Noop("target_gone");
            };
            if slot.active_reqs <= 0 {
                if target.is_idle_home {
                    self.reversal_streak = 0;
                    self.last_rebind_dir = None;
                    self.last_completed_idle_home = true;
                } else {
                    let drain_s = now_s.saturating_sub(target.started_epoch_s) as f64;
                    self.ema_drain_secs = if self.ema_drain_secs <= 0.0 {
                        drain_s
                    } else {
                        0.5 * self.ema_drain_secs + 0.5 * drain_s
                    };
                    let new_dir = if target.to_role == "prefill" { "d_to_p" } else { "p_to_d" };
                    let since_last = now_s.saturating_sub(self.last_rebind_epoch_s);
                    if matches!(self.last_rebind_dir, Some(prev) if prev != new_dir) && since_last <= 15 {
                        self.reversal_streak = self.reversal_streak.saturating_add(1).min(4);
                    } else {
                        self.reversal_streak = 0;
                    }
                    self.last_rebind_dir = Some(new_dir);
                    self.last_completed_idle_home = false;
                }
                self.draining = None;
                self.last_rebind_epoch_s = now_s;
                self.need_p_ticks = 0;
                self.need_d_ticks = 0;
                self.idle_ticks = 0;
                return TidalAction::CompleteRebind {
                    from_role: target.from_role,
                    to_role: target.to_role,
                    host: target.host,
                    port: target.port,
                };
            }
            if now_s.saturating_sub(target.started_epoch_s) >= self.cfg.drain_timeout_secs {
                self.draining = None;
                self.need_p_ticks = 0;
                self.need_d_ticks = 0;
                self.idle_ticks = 0;
                return TidalAction::AbortDrain { role: target.from_role, host: target.host, port: target.port };
            }
            return TidalAction::Noop("draining_wait");
        }
        let min_cd = self.base_cooldown_for_dir("d_to_p").min(self.base_cooldown_for_dir("p_to_d"));
        if self.last_rebind_epoch_s > 0 && now_s < self.last_rebind_epoch_s.saturating_add(min_cd) {
            self.need_p_ticks = 0;
            self.need_d_ticks = 0;
            self.idle_ticks = 0;
            return TidalAction::Noop("cooldown");
        }
        let p_live: Vec<&SlotSnap> = snap.prefillers.iter().filter(|s| s.state == SlotLifecycle::Live).collect();
        let d_live: Vec<&SlotSnap> = snap.decoders.iter().filter(|s| s.state == SlotLifecycle::Live).collect();
        if p_live.is_empty() || d_live.is_empty() {
            self.need_p_ticks = 0;
            self.need_d_ticks = 0;
            self.idle_ticks = 0;
            return TidalAction::Noop("empty_pool");
        }
        let total_inflight_reqs: i64 = snap
            .prefillers
            .iter()
            .chain(snap.decoders.iter())
            .map(|s| s.active_reqs.max(0))
            .sum();
        let total_active_tokens: i64 = snap
            .prefillers
            .iter()
            .chain(snap.decoders.iter())
            .map(|s| s.active_tokens.max(0))
            .sum();
        let is_pool_idle =
            total_inflight_reqs == 0 && total_active_tokens == 0 && snap.pending_queue_reqs == 0;
        if !is_pool_idle {
            self.idle_ticks = 0;
        } else if let Some(home_p) = self.cfg.idle_home_p {
            let total_live = p_live.len() + d_live.len();
            if home_p >= self.cfg.min_p
                && home_p.saturating_add(self.cfg.min_d) <= total_live
                && p_live.len() != home_p
            {
                self.need_p_ticks = 0;
                self.need_d_ticks = 0;
                self.idle_ticks = self.idle_ticks.saturating_add(1);
                if self.idle_ticks < self.cfg.idle_home_ticks.max(1) {
                    return TidalAction::Noop("idle_home_wait");
                }
                let (from_role, to_role, cand) = if p_live.len() > home_p {
                    ("prefill", "decode", self.pick_lightest_swing(&snap.prefillers))
                } else {
                    ("decode", "prefill", self.pick_lightest_swing(&snap.decoders))
                };
                if let Some((host, port)) = cand {
                    self.idle_ticks = 0;
                    self.draining = Some(DrainingTarget {
                        from_role,
                        to_role,
                        host: host.clone(),
                        port,
                        started_epoch_s: now_s,
                        is_idle_home: true,
                    });
                    return TidalAction::StartDrain { from_role, to_role, host, port };
                }
                return TidalAction::Noop(if from_role == "prefill" {
                    "no_eligible_p_swing"
                } else {
                    "no_eligible_d_swing"
                });
            }
            self.idle_ticks = 0;
        }
        let p_mean_tok = p_live.iter().map(|s| s.active_tokens.max(0) as f64).sum::<f64>() / p_live.len() as f64;
        let d_mean_reqs = d_live.iter().map(|s| s.active_reqs.max(0) as f64).sum::<f64>() / d_live.len() as f64;
        let tpot_vals: Vec<f64> = d_live.iter().map(|s| s.ewma_tpot_ms).filter(|v| *v > 0.0).collect();
        let d_mean_tpot = if tpot_vals.is_empty() { 0.0 } else { tpot_vals.iter().sum::<f64>() / tpot_vals.len() as f64 };

        let p_over = p_mean_tok >= self.cfg.p_overload_tokens.max(1) as f64;
        let p_idle = p_mean_tok <= (self.cfg.p_overload_tokens.max(1) as f64) * self.cfg.idle_ratio;
        let d_tpot_over = self.cfg.d_tpot_slo_ms > 0.0 && d_mean_tpot >= self.cfg.d_tpot_slo_ms * 0.90;
        let d_overload = self.cfg.d_overload_reqs.max(1) as f64;
        let d_over = d_mean_reqs >= d_overload || d_tpot_over;
        let d_idle = d_mean_reqs <= d_overload * self.cfg.idle_ratio && !d_tpot_over;
        let d_tpot_headroom = self.cfg.tpot_donor_ratio > 0.0
            && self.cfg.d_tpot_slo_ms > 0.0
            && d_mean_tpot > 0.0
            && d_mean_tpot <= self.cfg.d_tpot_slo_ms * self.cfg.tpot_donor_ratio
            && d_live.len() > self.cfg.min_d
            && (d_mean_reqs * (d_live.len() as f64) / ((d_live.len() - 1) as f64)) <= d_overload * 0.85;
        let d_can_donate = d_idle || (d_tpot_headroom && !d_over);

        if p_over && d_can_donate && d_live.len() > self.cfg.min_d {
            let base_cd = self.base_cooldown_for_dir("d_to_p");
            let eff_cd = self.effective_cooldown_for_dir("d_to_p");
            if self.last_rebind_epoch_s > 0 && now_s < self.last_rebind_epoch_s.saturating_add(eff_cd) {
                self.need_p_ticks = 0;
                self.need_d_ticks = 0;
                return TidalAction::Noop(if eff_cd > base_cd { "reverse_cooldown" } else { "cooldown" });
            }
            self.need_p_ticks += 1;
            self.need_d_ticks = 0;
            if self.need_p_ticks < self.effective_sustain_for_dir("d_to_p") {
                return TidalAction::Noop("sustain_need_p");
            }
            if let Some((host, port)) = self.pick_lightest_swing(&snap.decoders) {
                self.draining = Some(DrainingTarget {
                    from_role: "decode", to_role: "prefill", host: host.clone(), port, started_epoch_s: now_s,
                    is_idle_home: false,
                });
                return TidalAction::StartDrain { from_role: "decode", to_role: "prefill", host, port };
            }
            return TidalAction::Noop("no_eligible_d_swing");
        }
        if d_over && p_idle && p_live.len() > self.cfg.min_p {
            let base_cd = self.base_cooldown_for_dir("p_to_d");
            let eff_cd = self.effective_cooldown_for_dir("p_to_d");
            if self.last_rebind_epoch_s > 0 && now_s < self.last_rebind_epoch_s.saturating_add(eff_cd) {
                self.need_p_ticks = 0;
                self.need_d_ticks = 0;
                return TidalAction::Noop(if eff_cd > base_cd { "reverse_cooldown" } else { "cooldown" });
            }
            self.need_d_ticks += 1;
            self.need_p_ticks = 0;
            if self.need_d_ticks < self.effective_sustain_for_dir("p_to_d") {
                return TidalAction::Noop("sustain_need_d");
            }
            if let Some((host, port)) = self.pick_lightest_swing(&snap.prefillers) {
                self.draining = Some(DrainingTarget {
                    from_role: "prefill", to_role: "decode", host: host.clone(), port, started_epoch_s: now_s,
                    is_idle_home: false,
                });
                return TidalAction::StartDrain { from_role: "prefill", to_role: "decode", host, port };
            }
            return TidalAction::Noop("no_eligible_p_swing");
        }
        self.need_p_ticks = 0;
        self.need_d_ticks = 0;
        TidalAction::Noop("balanced_or_both_busy")
    }
}

fn snapshot_pool(pool: &BackendPool) -> Vec<SlotSnap> {
    pool.live_nodes()
        .into_iter()
        .map(|n| {
            let m = pool.core.slot_metrics(n.slot_id);
            SlotSnap {
                host: n.host.clone(),
                port: n.port,
                state: SlotLifecycle::from_u8(m.state.load(Ordering::Relaxed)),
                active_reqs: m.active_reqs.load(Ordering::Relaxed),
                active_tokens: m.active_tokens.load(Ordering::Relaxed),
                ewma_tpot_ms: m.ewma_tpot_ms(),
            }
        })
        .collect()
}

pub fn spawn_tidal_controller(st: Arc<AppState>) {
    if !st.cfg.tidal.enabled {
        return;
    }
    let interval = Duration::from_millis(st.cfg.tidal.interval_ms.max(200));
    let mut ctrl = TidalController::new(st.cfg.tidal.clone());
    eprintln!(
        "[RSI_TIDAL] enabled interval_ms={} min_p={} min_d={} d2p={}/{} p2d={}/{} idle_home={:?}/{} d_reqs={} p_tok={}",
        st.cfg.tidal.interval_ms,
        st.cfg.tidal.min_p,
        st.cfg.tidal.min_d,
        st.cfg.tidal.sustain_ticks,
        st.cfg.tidal.cooldown_secs,
        st.cfg.tidal.p2d_sustain_ticks.unwrap_or(st.cfg.tidal.sustain_ticks),
        st.cfg.tidal.p2d_cooldown_secs.unwrap_or(st.cfg.tidal.cooldown_secs),
        st.cfg.tidal.idle_home_p,
        st.cfg.tidal.idle_home_ticks,
        st.cfg.tidal.d_overload_reqs,
        st.cfg.tidal.p_overload_tokens,
    );
    tokio::spawn(async move {
        let mut ticker = tokio::time::interval(interval);
        loop {
            ticker.tick().await;
            let long_in = st.long_lane_inflight.load(Ordering::Relaxed);
            let short_in = st.short_lane_inflight.load(Ordering::Relaxed);
            let sem_in = st
                .long_lane_sem
                .as_ref()
                .map(|s| st.cfg.long_request_max_inflight.saturating_sub(s.available_permits()))
                .unwrap_or(0);
            let snap = PoolSnapshot {
                prefillers: snapshot_pool(&st.p_pool),
                decoders: snapshot_pool(&st.d_pool),
                pending_queue_reqs: long_in.saturating_add(short_in).saturating_add(sem_in),
            };
            let now_s = now_epoch_s();
            match ctrl.evaluate_tick(&snap, now_s) {
                TidalAction::Noop(reason) => {
                    let phase = if ctrl.draining.is_some() { "draining" } else { "idle" };
                    st.tidal.set_status(phase, reason);
                }
                TidalAction::StartDrain { from_role, to_role, host, port } => {
                    let pool = if from_role == "prefill" { &st.p_pool } else { &st.d_pool };
                    if pool.drain_backend(&host, port).is_some() {
                        st.elastic.drain_calls.fetch_add(1, Ordering::Relaxed);
                        st.elastic.touch();
                        st.tidal.set_status("draining", "start_drain");
                        eprintln!("[RSI_TIDAL] drain {}:{} {}->{}", host, port, from_role, to_role);
                    }
                }
                TidalAction::CompleteRebind { from_role, to_role, host, port } => {
                    let req = RebindRoleReq {
                        from_role: from_role.into(), to_role: to_role.into(),
                        host: host.clone(), port, allow_undrained: false,
                    };
                    let (code, _) = rebind_backend_role(&st, &req);
                    if code == StatusCode::OK {
                        if to_role == "decode" {
                            st.tidal.p_to_d_rebinds.fetch_add(1, Ordering::Relaxed);
                        } else {
                            st.tidal.d_to_p_rebinds.fetch_add(1, Ordering::Relaxed);
                        }
                        let is_home = ctrl.last_completed_was_idle_home();
                        if is_home {
                            st.tidal.idle_home_rebinds.fetch_add(1, Ordering::Relaxed);
                        }
                        st.tidal.last_rebind_epoch_s.store(now_s, Ordering::Relaxed);
                        st.tidal.set_status("cooldown", if is_home { "idle_home_rebound_ok" } else { "rebound_ok" });
                        eprintln!(
                            "[RSI_TIDAL] rebound {}:{} {}->{}{}",
                            host,
                            port,
                            from_role,
                            to_role,
                            if is_home { " (idle_home)" } else { "" }
                        );
                    } else {
                        st.tidal.set_status("idle", "rebind_rejected");
                    }
                }
                TidalAction::AbortDrain { role, host, port } => {
                    let pool = if role == "prefill" { &st.p_pool } else { &st.d_pool };
                    let _ = pool.add_backend(host.clone(), port);
                    st.tidal.drain_aborts.fetch_add(1, Ordering::Relaxed);
                    st.tidal.set_status("idle", "drain_aborted");
                    eprintln!("[RSI_TIDAL] abort_drain {}:{} role={}", host, port, role);
                }
            }
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    fn mk_cfg() -> TidalConfig {
        TidalConfig {
            enabled: true,
            allow_all: false,
            swing_endpoints: vec![("127.0.0.1".into(), 22111), ("127.0.0.1".into(), 22211)],
            min_p: 2,
            min_d: 2,
            interval_ms: 1000,
            cooldown_secs: 15,
            sustain_ticks: 2,
            p2d_sustain_ticks: None,
            p2d_cooldown_secs: None,
            drain_timeout_secs: 20,
            drain_cooldown_mult: 0.0,
            p_overload_tokens: 10_000,
            d_overload_reqs: 20,
            d_tpot_slo_ms: 25.0,
            idle_ratio: 0.35,
            tpot_donor_ratio: 0.0,
            idle_home_p: None,
            idle_home_ticks: 6,
        }
    }

    fn slot(port: u16, reqs: i64, toks: i64, tpot: f64) -> SlotSnap {
        SlotSnap {
            host: "127.0.0.1".into(),
            port,
            state: SlotLifecycle::Live,
            active_reqs: reqs,
            active_tokens: toks,
            ewma_tpot_ms: tpot,
        }
    }

    #[test]
    fn test_p_heavy_drains_lightest_swing_d_then_rebinds_and_enters_cooldown() {
        let mut ctrl = TidalController::new(mk_cfg());
        let snap = PoolSnapshot {
            prefillers: vec![slot(22110, 4, 15_000, 0.0), slot(22111, 4, 15_000, 0.0)],
            decoders: vec![slot(22210, 1, 100, 10.0), slot(22211, 2, 200, 10.0), slot(22212, 0, 0, 10.0)],
            ..Default::default()
        };
        assert_eq!(ctrl.evaluate_tick(&snap, 100), TidalAction::Noop("sustain_need_p"));
        // 22212 is lightest but NOT in swing_endpoints -> must pick eligible 22211!
        assert_eq!(
            ctrl.evaluate_tick(&snap, 101),
            TidalAction::StartDrain {
                from_role: "decode", to_role: "prefill", host: "127.0.0.1".into(), port: 22211
            }
        );
        // Still has active_reqs=2 -> wait
        assert_eq!(ctrl.evaluate_tick(&snap, 105), TidalAction::Noop("draining_wait"));
        // Drained to 0 -> CompleteRebind
        let mut drained = snap.clone();
        drained.decoders[1].active_reqs = 0;
        drained.decoders[1].state = SlotLifecycle::Draining;
        assert_eq!(
            ctrl.evaluate_tick(&drained, 106),
            TidalAction::CompleteRebind {
                from_role: "decode", to_role: "prefill", host: "127.0.0.1".into(), port: 22211
            }
        );
        // Inside 15s cooldown -> Noop("cooldown")
        assert_eq!(ctrl.evaluate_tick(&snap, 115), TidalAction::Noop("cooldown"));
    }

    #[test]
    fn test_d_tpot_overload_rebinds_p_to_d_and_respects_floor() {
        let mut ctrl = TidalController::new(mk_cfg());
        let snap = PoolSnapshot {
            prefillers: vec![slot(22110, 0, 1_000, 0.0), slot(22111, 1, 1_000, 0.0), slot(22112, 0, 1_000, 0.0)],
            decoders: vec![slot(22210, 10, 500, 24.0), slot(22211, 10, 500, 24.0)],
            ..Default::default()
        };
        assert_eq!(ctrl.evaluate_tick(&snap, 200), TidalAction::Noop("sustain_need_d"));
        assert_eq!(
            ctrl.evaluate_tick(&snap, 201),
            TidalAction::StartDrain {
                from_role: "prefill", to_role: "decode", host: "127.0.0.1".into(), port: 22111
            }
        );
        // Abort drain after timeout
        assert_eq!(
            ctrl.evaluate_tick(&snap, 222),
            TidalAction::AbortDrain { role: "prefill", host: "127.0.0.1".into(), port: 22111 }
        );
        // Floor check: if P only has 2 live (= min_p), never rebind P->D
        let floor_snap = PoolSnapshot {
            prefillers: vec![slot(22110, 0, 0, 0.0), slot(22111, 0, 0, 0.0)],
            decoders: vec![slot(22210, 30, 500, 30.0), slot(22211, 30, 500, 30.0)],
            ..Default::default()
        };
        assert_eq!(ctrl.evaluate_tick(&floor_snap, 230), TidalAction::Noop("balanced_or_both_busy"));
    }

    #[test]
    fn test_both_pools_busy_never_thrashes() {
        let mut ctrl = TidalController::new(mk_cfg());
        let both_busy = PoolSnapshot {
            prefillers: vec![slot(22110, 5, 18_000, 0.0), slot(22111, 5, 18_000, 0.0), slot(22112, 5, 18_000, 0.0)],
            decoders: vec![slot(22210, 25, 1000, 28.0), slot(22211, 25, 1000, 28.0), slot(22212, 25, 1000, 28.0)],
            ..Default::default()
        };
        assert_eq!(ctrl.evaluate_tick(&both_busy, 300), TidalAction::Noop("balanced_or_both_busy"));
        assert_eq!(ctrl.evaluate_tick(&both_busy, 301), TidalAction::Noop("balanced_or_both_busy"));
    }

    #[test]
    fn test_direction_reversal_backoff_blocks_ping_pong() {
        let mut cfg = mk_cfg();
        cfg.cooldown_secs = 10;
        cfg.sustain_ticks = 1;
        let mut ctrl = TidalController::new(cfg);
        let p_heavy = PoolSnapshot {
            prefillers: vec![slot(22110, 4, 15_000, 0.0), slot(22111, 4, 15_000, 0.0)],
            decoders: vec![slot(22210, 1, 100, 10.0), slot(22211, 0, 0, 10.0), slot(22212, 0, 0, 10.0)],
            ..Default::default()
        };
        let d_heavy = PoolSnapshot {
            prefillers: vec![slot(22110, 0, 100, 0.0), slot(22111, 0, 100, 0.0), slot(22112, 0, 100, 0.0)],
            decoders: vec![slot(22210, 28, 500, 26.0), slot(22211, 28, 500, 26.0)],
            ..Default::default()
        };
        // 1st shift: D->P at t=101 (Phase 1)
        assert!(matches!(ctrl.evaluate_tick(&p_heavy, 100), TidalAction::StartDrain { .. }));
        assert!(matches!(ctrl.evaluate_tick(&p_heavy, 101), TidalAction::CompleteRebind { .. }));
        // 1st reversal (P->D, Phase 2) at t=112 (since_last=11<=15 -> streak=1)
        assert!(matches!(ctrl.evaluate_tick(&d_heavy, 111), TidalAction::StartDrain { .. }));
        assert!(matches!(ctrl.evaluate_tick(&d_heavy, 112), TidalAction::CompleteRebind { .. }));
        // 2nd reversal (D->P, Phase 3) at t=123 (since_last=11<=15 -> streak=2) is allowed so 3-phase tidal waves complete
        assert!(matches!(ctrl.evaluate_tick(&p_heavy, 122), TidalAction::StartDrain { .. }));
        assert!(matches!(ctrl.evaluate_tick(&p_heavy, 123), TidalAction::CompleteRebind { .. }));
        // 3rd rapid bounce-back (P->D) at t=135 (< 123 + 24s) MUST be blocked as ping-pong!
        assert_eq!(ctrl.evaluate_tick(&d_heavy, 135), TidalAction::Noop("reverse_cooldown"));
        // After 24s escalated cooldown (t=148), allowed again.
        assert!(matches!(ctrl.evaluate_tick(&d_heavy, 148), TidalAction::StartDrain { .. }));
    }

    #[test]
    fn test_tpot_headroom_donor_rebinds_safely_without_overloading_decode() {
        let mut cfg = mk_cfg();
        cfg.sustain_ticks = 1;
        cfg.d_overload_reqs = 24;
        cfg.d_tpot_slo_ms = 35.0;
        cfg.tpot_donor_ratio = 0.72;
        let mut ctrl = TidalController::new(cfg);
        // Decode at 10 reqs/die (> idle_ratio 8.4) but TPOT=20ms (<= 25.2ms) -> projected 10*4/3=13.3 <= 20.4 -> donate!
        let snap_ok = PoolSnapshot {
            prefillers: vec![slot(22110, 4, 15_000, 0.0), slot(22111, 4, 15_000, 0.0)],
            decoders: vec![
                slot(22210, 10, 100, 20.0), slot(22211, 10, 100, 20.0),
                slot(22212, 10, 100, 20.0), slot(22213, 10, 100, 20.0),
            ],
            ..Default::default()
        };
        assert!(matches!(ctrl.evaluate_tick(&snap_ok, 100), TidalAction::StartDrain { from_role: "decode", to_role: "prefill", .. }));
        // If TPOT is high (28ms > 25.2ms) OR projected load too high (18*3/2=27 > 20.4), must NOT donate!
        let mut ctrl2 = TidalController::new(TidalConfig { tpot_donor_ratio: 0.72, d_overload_reqs: 24, d_tpot_slo_ms: 35.0, sustain_ticks: 1, ..mk_cfg() });
        let snap_hot_tpot = PoolSnapshot {
            prefillers: vec![slot(22110, 4, 15_000, 0.0), slot(22111, 4, 15_000, 0.0)],
            decoders: vec![slot(22210, 10, 100, 28.0), slot(22211, 10, 100, 28.0), slot(22212, 10, 100, 28.0)],
            ..Default::default()
        };
        assert_eq!(ctrl2.evaluate_tick(&snap_hot_tpot, 100), TidalAction::Noop("balanced_or_both_busy"));
        let snap_proj_over = PoolSnapshot {
            prefillers: vec![slot(22110, 4, 15_000, 0.0), slot(22111, 4, 15_000, 0.0)],
            decoders: vec![slot(22210, 18, 100, 20.0), slot(22211, 18, 100, 20.0), slot(22212, 18, 100, 20.0)],
            ..Default::default()
        };
        assert_eq!(ctrl2.evaluate_tick(&snap_proj_over, 101), TidalAction::Noop("balanced_or_both_busy"));
    }

    #[test]
    fn test_asymmetric_hysteresis_fast_d2p_slow_p2d_and_symmetric_fallback() {
        // 1. Symmetric fallback when p2d_* fields are None
        let mut sym = mk_cfg();
        sym.sustain_ticks = 4;
        sym.cooldown_secs = 4;
        let ctrl_sym = TidalController::new(sym);
        assert_eq!(ctrl_sym.effective_sustain_for_dir("d_to_p"), 4);
        assert_eq!(ctrl_sym.effective_sustain_for_dir("p_to_d"), 4);
        assert_eq!(ctrl_sym.effective_cooldown_for_dir("d_to_p"), 4);
        assert_eq!(ctrl_sym.effective_cooldown_for_dir("p_to_d"), 4);

        // 2. Opt-in asymmetric hysteresis: D->P fast (4/4), P->D slow (6/8)
        let mut asym = mk_cfg();
        asym.sustain_ticks = 4;
        asym.cooldown_secs = 4;
        asym.p2d_sustain_ticks = Some(6);
        asym.p2d_cooldown_secs = Some(8);
        let mut ctrl = TidalController::new(asym);
        let p_heavy = PoolSnapshot {
            prefillers: vec![slot(22110, 4, 15_000, 0.0), slot(22111, 4, 15_000, 0.0)],
            decoders: vec![slot(22210, 1, 100, 10.0), slot(22211, 0, 0, 10.0), slot(22212, 0, 0, 10.0)],
            ..Default::default()
        };
        let d_heavy = PoolSnapshot {
            prefillers: vec![slot(22110, 0, 100, 0.0), slot(22111, 0, 100, 0.0), slot(22112, 0, 100, 0.0)],
            decoders: vec![slot(22210, 28, 500, 26.0), slot(22211, 28, 500, 26.0)],
            ..Default::default()
        };
        // D->P triggers on 4th consecutive tick
        for t in 100..103 {
            assert_eq!(ctrl.evaluate_tick(&p_heavy, t), TidalAction::Noop("sustain_need_p"));
        }
        assert!(matches!(ctrl.evaluate_tick(&p_heavy, 103), TidalAction::StartDrain { from_role: "decode", to_role: "prefill", .. }));
        assert!(matches!(ctrl.evaluate_tick(&p_heavy, 104), TidalAction::CompleteRebind { from_role: "decode", to_role: "prefill", .. }));
        // At t=108 (+4s): D->P is past its 4s cooldown (accumulates sustain), whereas P->D is still blocked by 8s cooldown!
        assert_eq!(ctrl.evaluate_tick(&d_heavy, 108), TidalAction::Noop("cooldown"));
        assert_eq!(ctrl.evaluate_tick(&d_heavy, 111), TidalAction::Noop("cooldown"));
        assert_eq!(ctrl.evaluate_tick(&p_heavy, 108), TidalAction::Noop("sustain_need_p"));
        // At t=112 (+8s): P->D leaves cooldown, then requires 6 consecutive ticks (112..117 -> StartDrain at 117)
        for t in 112..117 {
            assert_eq!(ctrl.evaluate_tick(&d_heavy, t), TidalAction::Noop("sustain_need_d"));
        }
        assert!(matches!(ctrl.evaluate_tick(&d_heavy, 117), TidalAction::StartDrain { from_role: "prefill", to_role: "decode", .. }));
    }

    #[test]
    fn test_idle_home_disabled_by_default_never_triggers() {
        let mut cfg = mk_cfg();
        cfg.min_p = 4;
        cfg.min_d = 2;
        cfg.swing_endpoints = vec![("127.0.0.1".into(), 22113), ("127.0.0.1".into(), 22114), ("127.0.0.1".into(), 22115)];
        assert_eq!(cfg.idle_home_p, None);
        let mut ctrl = TidalController::new(cfg);
        let idle_6p2d = PoolSnapshot {
            prefillers: (22110..22116).map(|p| slot(p, 0, 0, 0.0)).collect(),
            decoders: (22116..22118).map(|p| slot(p, 0, 0, 0.0)).collect(),
            pending_queue_reqs: 0,
        };
        for t in 100..112 {
            assert_eq!(ctrl.evaluate_tick(&idle_6p2d, t), TidalAction::Noop("balanced_or_both_busy"));
        }
    }

    #[test]
    fn test_idle_home_restores_6p_to_5p_and_4p_to_5p_and_guards_bounds() {
        let mut cfg = mk_cfg();
        cfg.min_p = 4;
        cfg.min_d = 2;
        cfg.cooldown_secs = 4;
        cfg.swing_endpoints = vec![("127.0.0.1".into(), 22113), ("127.0.0.1".into(), 22114), ("127.0.0.1".into(), 22115)];
        cfg.idle_home_p = Some(5);
        cfg.idle_home_ticks = 6;
        let mut ctrl = TidalController::new(cfg.clone());
        let idle_6p2d = PoolSnapshot {
            prefillers: (22110..22116).map(|p| slot(p, 0, 0, 0.0)).collect(),
            decoders: (22116..22118).map(|p| slot(p, 0, 0, 0.0)).collect(),
            pending_queue_reqs: 0,
        };
        for t in 100..105 {
            assert_eq!(ctrl.evaluate_tick(&idle_6p2d, t), TidalAction::Noop("idle_home_wait"));
        }
        assert_eq!(
            ctrl.evaluate_tick(&idle_6p2d, 105),
            TidalAction::StartDrain {
                from_role: "prefill", to_role: "decode", host: "127.0.0.1".into(), port: 22113
            }
        );
        let mut drained = idle_6p2d.clone();
        drained.prefillers[3].state = SlotLifecycle::Draining;
        assert_eq!(
            ctrl.evaluate_tick(&drained, 106),
            TidalAction::CompleteRebind {
                from_role: "prefill", to_role: "decode", host: "127.0.0.1".into(), port: 22113
            }
        );
        assert!(ctrl.last_completed_was_idle_home());

        // Already at home 5P+3D after cooldown -> noop
        let idle_5p3d = PoolSnapshot {
            prefillers: (22110..22115).map(|p| slot(p, 0, 0, 0.0)).collect(),
            decoders: (22115..22118).map(|p| slot(p, 0, 0, 0.0)).collect(),
            pending_queue_reqs: 0,
        };
        assert_eq!(ctrl.evaluate_tick(&idle_5p3d, 115), TidalAction::Noop("balanced_or_both_busy"));

        // At 4P+4D (< home_p=5) -> restores D->P after 6 idle ticks
        let idle_4p4d = PoolSnapshot {
            prefillers: (22110..22114).map(|p| slot(p, 0, 0, 0.0)).collect(),
            decoders: (22114..22118).map(|p| slot(p, 0, 0, 0.0)).collect(),
            pending_queue_reqs: 0,
        };
        for t in 120..125 {
            assert_eq!(ctrl.evaluate_tick(&idle_4p4d, t), TidalAction::Noop("idle_home_wait"));
        }
        assert_eq!(
            ctrl.evaluate_tick(&idle_4p4d, 125),
            TidalAction::StartDrain {
                from_role: "decode", to_role: "prefill", host: "127.0.0.1".into(), port: 22114
            }
        );

        // Out-of-bounds home_p (e.g. 7 > total - min_d = 6) safely ignored
        let mut oob = cfg;
        oob.idle_home_p = Some(7);
        let mut ctrl_oob = TidalController::new(oob);
        assert_eq!(ctrl_oob.evaluate_tick(&idle_6p2d, 200), TidalAction::Noop("balanced_or_both_busy"));
    }

    #[test]
    fn test_idle_home_never_triggers_when_inflight_or_queued() {
        let mut cfg = mk_cfg();
        cfg.min_p = 4;
        cfg.min_d = 2;
        cfg.swing_endpoints = vec![("127.0.0.1".into(), 22113), ("127.0.0.1".into(), 22114), ("127.0.0.1".into(), 22115)];
        cfg.idle_home_p = Some(5);
        cfg.idle_home_ticks = 6;
        let mut ctrl = TidalController::new(cfg);
        let idle_6p2d = PoolSnapshot {
            prefillers: (22110..22116).map(|p| slot(p, 0, 0, 0.0)).collect(),
            decoders: (22116..22118).map(|p| slot(p, 0, 0, 0.0)).collect(),
            pending_queue_reqs: 0,
        };
        for t in 100..105 {
            assert_eq!(ctrl.evaluate_tick(&idle_6p2d, t), TidalAction::Noop("idle_home_wait"));
        }
        // Single active decode request on tick 5 resets idle streak to 0!
        let mut busy_d = idle_6p2d.clone();
        busy_d.decoders[0].active_reqs = 1;
        assert_eq!(ctrl.evaluate_tick(&busy_d, 105), TidalAction::Noop("balanced_or_both_busy"));
        // Queued request with 0 slot active_reqs also blocks & resets idle streak
        let mut queued = idle_6p2d.clone();
        queued.pending_queue_reqs = 1;
        assert_eq!(ctrl.evaluate_tick(&queued, 106), TidalAction::Noop("balanced_or_both_busy"));
        // Must wait full 6 fresh consecutive idle ticks again (107..111 wait, 112 triggers)
        for t in 107..112 {
            assert_eq!(ctrl.evaluate_tick(&idle_6p2d, t), TidalAction::Noop("idle_home_wait"));
        }
        assert!(matches!(
            ctrl.evaluate_tick(&idle_6p2d, 112),
            TidalAction::StartDrain { from_role: "prefill", to_role: "decode", .. }
        ));
    }
}
