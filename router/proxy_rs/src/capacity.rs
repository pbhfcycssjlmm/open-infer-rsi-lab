//! Cloud-service elastic capacity control plane (`announced-load-prewarm` + `drain-forecast-elastic-scaling`).
//!
//! Prior-art attribution: concepts distilled from public serving-system patterns cataloged in
//! `lxe/inference-optimization` (CC0-1.0: `announced-load-prewarm`, `drain-forecast-elastic-scaling`).

use parking_lot::RwLock;
use serde::{Deserialize, Serialize};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

pub const MIN_HOLD_TTL_S: u64 = 30;
pub const MAX_HOLD_TTL_S: u64 = 7200;

pub fn now_epoch_s() -> u64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0)
}

#[derive(Debug, Clone, Deserialize)]
pub struct ExpectCapacityReq {
    pub expected_concurrency: u64,
    #[serde(default = "default_within_s")]
    pub within_s: u64,
    #[serde(default = "default_ttl_s")]
    pub ttl_s: u64,
    #[serde(default = "default_label")]
    pub label: String,
}

fn default_within_s() -> u64 { 60 }
fn default_ttl_s() -> u64 { 600 }
fn default_label() -> String { "default".to_owned() }

#[derive(Debug, Clone, Serialize)]
pub struct CapacityHold {
    pub hold_id: u64,
    pub label: String,
    pub expected_concurrency: u64,
    pub within_s: u64,
    pub created_epoch_s: u64,
    pub expires_epoch_s: u64,
}

#[derive(Debug, Clone, Serialize)]
pub struct DrainForecastInput {
    pub active_p_pods: usize,
    pub active_d_pods: usize,
    pub p_active_reqs: i64,
    pub d_active_reqs: i64,
    pub d_ewma_tpot_ms: f64,
    pub max_seqs_per_d: i64,
    pub avg_remaining_tokens: f64,
    pub boot_time_ms: f64,
}

#[derive(Debug, Clone, Serialize)]
pub struct DrainForecast {
    pub scale_decision: &'static str,
    pub reason: String,
    pub active_p_pods: usize,
    pub active_d_pods: usize,
    pub d_active_reqs: i64,
    pub announced_concurrency: u64,
    pub active_holds: usize,
    pub queue_pressure: f64,
    pub est_drain_ms: f64,
    pub boot_time_ms: f64,
    pub recommended_d_pods: usize,
}

pub struct CapacityTracker {
    holds: RwLock<Vec<CapacityHold>>,
    next_id: AtomicU64,
}

impl CapacityTracker {
    pub fn new() -> Self {
        Self { holds: RwLock::new(Vec::new()), next_id: AtomicU64::new(1) }
    }

    pub fn announce_at(&self, req: ExpectCapacityReq, now_s: u64) -> (CapacityHold, u64, usize) {
        let ttl = req.ttl_s.clamp(MIN_HOLD_TTL_S, MAX_HOLD_TTL_S);
        let hold = CapacityHold {
            hold_id: self.next_id.fetch_add(1, Ordering::Relaxed),
            label: if req.label.trim().is_empty() { "default".to_owned() } else { req.label.trim().to_owned() },
            expected_concurrency: req.expected_concurrency,
            within_s: req.within_s.min(MAX_HOLD_TTL_S),
            created_epoch_s: now_s,
            expires_epoch_s: now_s.saturating_add(ttl),
        };
        let mut guard = self.holds.write();
        guard.retain(|h| h.expires_epoch_s > now_s && h.label != hold.label);
        if hold.expected_concurrency > 0 {
            guard.push(hold.clone());
        }
        let total: u64 = guard.iter().map(|h| h.expected_concurrency).sum();
        let count = guard.len();
        (hold, total, count)
    }

    pub fn active_summary_at(&self, now_s: u64) -> (Vec<CapacityHold>, u64) {
        let mut guard = self.holds.write();
        guard.retain(|h| h.expires_epoch_s > now_s);
        let total: u64 = guard.iter().map(|h| h.expected_concurrency).sum();
        (guard.clone(), total)
    }

    pub fn forecast_at(&self, inp: &DrainForecastInput, now_s: u64) -> DrainForecast {
        let (holds, announced) = self.active_summary_at(now_s);
        let d_pods = inp.active_d_pods.max(1);
        let cap_d = (d_pods as i64).saturating_mul(inp.max_seqs_per_d.max(1));
        let queue_pressure = (inp.d_active_reqs.max(0) as f64) / (cap_d as f64);
        let tpot = if inp.d_ewma_tpot_ms > 1.0 { inp.d_ewma_tpot_ms } else { 25.0 };
        let reqs_per_pod = (inp.d_active_reqs.max(0) as f64) / (d_pods as f64);
        let waves = (reqs_per_pod / inp.max_seqs_per_d.max(1) as f64).ceil().max(if inp.d_active_reqs > 0 { 1.0 } else { 0.0 });
        let est_drain_ms = waves * inp.avg_remaining_tokens.max(1.0) * tpot;
        let effective_demand = (inp.d_active_reqs.max(0) as u64).max(announced);
        let needed_d = ((effective_demand as f64) / (inp.max_seqs_per_d.max(1) as f64 * 0.75)).ceil().max(1.0) as usize;

        let (decision, reason, rec_d) = if announced > cap_d as u64 {
            ("PREWARM_ANNOUNCED", format!("announced concurrency {announced} exceeds current decode capacity {cap_d}"), needed_d.max(d_pods + 1))
        } else if queue_pressure >= 0.80 && est_drain_ms > inp.boot_time_ms {
            ("SCALE_OUT", format!("pressure {:.2} and est_drain_ms {:.0} > boot_time_ms {:.0}", queue_pressure, est_drain_ms, inp.boot_time_ms), needed_d.max(d_pods + 1))
        } else if queue_pressure >= 0.80 {
            ("HOLD_BURST_DRAINS_BEFORE_BOOT", format!("burst drains in {:.0}ms <= boot_time_ms {:.0}ms; skip wasted scale-out", est_drain_ms, inp.boot_time_ms), d_pods)
        } else if queue_pressure <= 0.25 && announced == 0 && d_pods > 1 && inp.p_active_reqs <= (inp.active_p_pods as i64) {
            ("SCALE_IN_SAFE", format!("low pressure {:.2} with zero active capacity holds", queue_pressure), (d_pods - 1).max(1))
        } else {
            ("STEADY", format!("pressure {:.2}, announced {announced}", queue_pressure), d_pods)
        };
        DrainForecast {
            scale_decision: decision, reason, active_p_pods: inp.active_p_pods, active_d_pods: inp.active_d_pods,
            d_active_reqs: inp.d_active_reqs, announced_concurrency: announced, active_holds: holds.len(),
            queue_pressure: (queue_pressure * 1000.0).round() / 1000.0,
            est_drain_ms: est_drain_ms.round(), boot_time_ms: inp.boot_time_ms, recommended_d_pods: rec_d,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_hold_ttl_clamp_and_expiry() {
        let tr = CapacityTracker::new();
        let (h, tot, cnt) = tr.announce_at(ExpectCapacityReq { expected_concurrency: 128, within_s: 30, ttl_s: 5, label: "eval".into() }, 1000);
        assert_eq!(h.expires_epoch_s, 1030);
        assert_eq!((tot, cnt), (128, 1));
        let (active, tot2) = tr.active_summary_at(1031);
        assert!(active.is_empty() && tot2 == 0);
    }

    #[test]
    fn test_drain_forecast_blocks_wasted_scaleout_and_prewarms() {
        let tr = CapacityTracker::new();
        let short_burst = DrainForecastInput {
            active_p_pods: 4, active_d_pods: 4, p_active_reqs: 8, d_active_reqs: 240,
            d_ewma_tpot_ms: 20.0, max_seqs_per_d: 64, avg_remaining_tokens: 150.0, boot_time_ms: 300_000.0,
        };
        let f1 = tr.forecast_at(&short_burst, 1000);
        assert_eq!(f1.scale_decision, "HOLD_BURST_DRAINS_BEFORE_BOOT");
        let sustained = DrainForecastInput { avg_remaining_tokens: 20_000.0, ..short_burst.clone() };
        assert_eq!(tr.forecast_at(&sustained, 1000).scale_decision, "SCALE_OUT");
        tr.announce_at(ExpectCapacityReq { expected_concurrency: 512, within_s: 60, ttl_s: 600, label: "batch".into() }, 1000);
        assert_eq!(tr.forecast_at(&short_burst, 1005).scale_decision, "PREWARM_ANNOUNCED");
    }
}
