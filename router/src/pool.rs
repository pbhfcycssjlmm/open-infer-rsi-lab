// SPDX-License-Identifier: Apache-2.0
//! Dynamic backend slot pool, inflight RAII guards, and shared application state.

use crate::capacity::{now_epoch_s, CapacityTracker};
use crate::config::ResolvedConfig;
use crate::prefix_ledger::ChunkPrefixLedger;
use crate::sr_bring::{SelectOptions, SlotLifecycle, SlotMask, SrBringCore, INVALID_SLOT, MAX_SLOTS};
use crate::tidal_controller::TidalTelemetry;
use parking_lot::RwLock;
use serde_json::{json, Value};
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::Arc;
use tokio::sync::Semaphore;

pub struct BackendNode {
    pub host: String,
    pub port: u16,
    pub base_url: String,
    pub slot_id: u16,
    pub epoch: u32,
}

pub struct BackendPool {
    pub core: SrBringCore,
    slots: RwLock<Vec<Option<Arc<BackendNode>>>>,
    backoff_until_s: Vec<AtomicU64>,
    pub link_backoff_events: AtomicU64,
    pub stall_timeouts: AtomicU64,
    pub transient_retries: AtomicU64,
}

pub struct InflightGuard {
    pool: Arc<BackendPool>,
    slot_id: u16,
    est_tokens: i64,
    kv_tokens: i64,
}

impl Drop for InflightGuard {
    fn drop(&mut self) {
        self.pool.core.release_inflight(self.slot_id, self.est_tokens);
        self.pool.core.release_inflight_kv(self.slot_id, self.kv_tokens);
    }
}

impl BackendPool {
    pub fn new(endpoints: &[(String, u16)]) -> Self {
        let pool = Self {
            core: SrBringCore::new(),
            slots: RwLock::new((0..MAX_SLOTS).map(|_| None).collect()),
            backoff_until_s: (0..MAX_SLOTS).map(|_| AtomicU64::new(0)).collect(),
            link_backoff_events: AtomicU64::new(0),
            stall_timeouts: AtomicU64::new(0),
            transient_retries: AtomicU64::new(0),
        };
        for (h, p) in endpoints {
            pool.add_backend(h.clone(), *p);
        }
        pool
    }

    pub fn add_backend(&self, host: String, port: u16) -> Option<(u16, u32)> {
        let mut slots = self.slots.write();
        let mut free_slot: Option<usize> = None;
        for (s, entry) in slots.iter().enumerate() {
            if let Some(node) = entry {
                if node.host == host && node.port == port {
                    let ep = self.core.activate_slot(s as u16);
                    let url = format!("http://{host}:{port}");
                    slots[s] = Some(Arc::new(BackendNode { host, port, base_url: url, slot_id: s as u16, epoch: ep }));
                    return Some((s as u16, ep));
                }
            } else if free_slot.is_none() {
                free_slot = Some(s);
            }
        }
        let sid = free_slot? as u16;
        let ep = self.core.activate_slot(sid);
        let url = format!("http://{host}:{port}");
        slots[sid as usize] = Some(Arc::new(BackendNode { host, port, base_url: url, slot_id: sid, epoch: ep }));
        Some((sid, ep))
    }

    pub fn drain_backend(&self, host: &str, port: u16) -> Option<u16> {
        let slots = self.slots.read();
        for (s, entry) in slots.iter().enumerate() {
            if let Some(node) = entry {
                if node.host == host && node.port == port {
                    self.core.drain_slot(s as u16);
                    return Some(s as u16);
                }
            }
        }
        None
    }

    pub fn remove_backend(&self, host: &str, port: u16) -> Option<(u16, u32)> {
        let mut slots = self.slots.write();
        for (s, entry) in slots.iter_mut().enumerate() {
            if let Some(node) = entry {
                if node.host == host && node.port == port {
                    let new_ep = self.core.remove_slot(s as u16);
                    *entry = None; // existing Arc<BackendNode> guards stay alive -> zero UAF
                    return Some((s as u16, new_ep));
                }
            }
        }
        None
    }

    pub fn invalidate_backend(&self, host: &str, port: u16) -> Option<(u16, u32)> {
        let mut slots = self.slots.write();
        for (s, entry) in slots.iter_mut().enumerate() {
            if let Some(node) = entry {
                if node.host == host && node.port == port {
                    let new_ep = self.core.invalidate_slot_prefix_cache(s as u16);
                    *entry = Some(Arc::new(BackendNode {
                        host: node.host.clone(),
                        port: node.port,
                        base_url: node.base_url.clone(),
                        slot_id: node.slot_id,
                        epoch: new_ep,
                    }));
                    return Some((s as u16, new_ep));
                }
            }
        }
        None
    }

    pub fn invalidate_all_backends(&self) -> usize {
        let mut slots = self.slots.write();
        let mut n = 0usize;
        for (s, entry) in slots.iter_mut().enumerate() {
            if let Some(node) = entry {
                let new_ep = self.core.invalidate_slot_prefix_cache(s as u16);
                *entry = Some(Arc::new(BackendNode {
                    host: node.host.clone(),
                    port: node.port,
                    base_url: node.base_url.clone(),
                    slot_id: node.slot_id,
                    epoch: new_ep,
                }));
                n += 1;
            }
        }
        n
    }

    pub fn primary(&self) -> Option<Arc<BackendNode>> {
        self.slots.read().iter().flatten().next().cloned()
    }

    pub fn live_nodes(&self) -> Vec<Arc<BackendNode>> {
        self.slots.read().iter().flatten().cloned().collect()
    }

    pub fn live_and_draining_counts(&self) -> (usize, usize) {
        let mut live = 0usize;
        let mut draining = 0usize;
        for n in self.slots.read().iter().flatten() {
            match SlotLifecycle::from_u8(self.core.slot_metrics(n.slot_id).state.load(Ordering::Relaxed)) {
                SlotLifecycle::Live => live += 1,
                SlotLifecycle::Draining => draining += 1,
                SlotLifecycle::Empty => {}
            }
        }
        (live, draining)
    }

    pub fn has_capacity_for(&self, host: &str, port: u16) -> bool {
        let slots = self.slots.read();
        slots.iter().any(|entry| match entry {
            Some(n) => n.host == host && n.port == port,
            None => true,
        })
    }

    pub fn slot_state(&self, host: &str, port: u16) -> Option<(u16, SlotLifecycle, i64)> {
        let slots = self.slots.read();
        for n in slots.iter().flatten() {
            if n.host == host && n.port == port {
                let m = self.core.slot_metrics(n.slot_id);
                let st = SlotLifecycle::from_u8(m.state.load(Ordering::Relaxed));
                let inflight = m.active_reqs.load(Ordering::Relaxed);
                return Some((n.slot_id, st, inflight));
            }
        }
        None
    }

    pub fn slot_id_for_endpoint(&self, host: &str, port: u16) -> Option<u16> {
        let slots = self.slots.read();
        for n in slots.iter().flatten() {
            if n.host == host && n.port == port {
                return Some(n.slot_id);
            }
        }
        None
    }

    fn lookup_matching(&self, slot: u16, expected_epoch: u32) -> Option<Arc<BackendNode>> {
        let slots = self.slots.read();
        let node = slots.get(slot as usize)?.as_ref()?;
        (node.epoch == expected_epoch).then(|| Arc::clone(node))
    }

    pub fn select_least_tokens(self: &Arc<Self>, est_tokens: i64, kv_tokens: i64) -> Option<(Arc<BackendNode>, InflightGuard)> {
        self.select_least_tokens_masked(est_tokens, kv_tokens, None)
    }

    pub fn select_least_tokens_masked(
        self: &Arc<Self>,
        est_tokens: i64,
        kv_tokens: i64,
        allowed_mask: Option<SlotMask>,
    ) -> Option<(Arc<BackendNode>, InflightGuard)> {
        for _ in 0..3 {
            let dec = match allowed_mask {
                Some(mask) => self.core.select_least_tokens_in_mask(mask, est_tokens),
                None => self.core.select_least_tokens(est_tokens),
            };
            if dec.slot == INVALID_SLOT {
                return None;
            }
            if let Some(node) = self.lookup_matching(dec.slot, dec.epoch) {
                self.core.add_inflight_kv(dec.slot, kv_tokens);
                let g = InflightGuard { pool: Arc::clone(self), slot_id: dec.slot, est_tokens: dec.admitted_tokens, kv_tokens };
                return Some((node, g));
            }
            self.core.release_inflight(dec.slot, dec.admitted_tokens);
        }
        None
    }

    pub fn select_prefix_affinity(
        self: &Arc<Self>,
        prefix_hash: u64,
        est_tokens: i64,
        kv_tokens: i64,
        opt: &SelectOptions,
    ) -> Option<(Arc<BackendNode>, InflightGuard)> {
        for _ in 0..3 {
            let dec = self.core.select_prefix_affinity(prefix_hash, est_tokens, opt);
            if dec.slot == INVALID_SLOT {
                return None;
            }
            if let Some(node) = self.lookup_matching(dec.slot, dec.epoch) {
                self.core.add_inflight_kv(dec.slot, kv_tokens);
                let g = InflightGuard { pool: Arc::clone(self), slot_id: dec.slot, est_tokens: dec.admitted_tokens, kv_tokens };
                return Some((node, g));
            }
            self.core.release_inflight(dec.slot, dec.admitted_tokens);
        }
        None
    }

    pub fn mark_link_backoff(&self, slot_id: u16, secs: u64) {
        if secs == 0 || (slot_id as usize) >= MAX_SLOTS {
            return;
        }
        self.backoff_until_s[slot_id as usize].store(now_epoch_s().saturating_add(secs), Ordering::Relaxed);
        self.link_backoff_events.fetch_add(1, Ordering::Relaxed);
    }

    /// Return a mask excluding transiently backed-off slots (fail-open if all candidate slots are backed off).
    pub fn healthy_mask(&self, base: Option<SlotMask>, enabled: bool) -> Option<SlotMask> {
        if !enabled {
            return base;
        }
        let now = now_epoch_s();
        let live = self.core.snapshot_live_mask();
        let mut mask = SlotMask::empty();
        let mut any_backed_off = false;
        let mut any_healthy = false;
        for s in 0..MAX_SLOTS {
            if !live.test(s) {
                continue;
            }
            if let Some(b) = base {
                if !b.test(s) {
                    continue;
                }
            }
            if self.backoff_until_s[s].load(Ordering::Relaxed) > now {
                any_backed_off = true;
            } else {
                mask.set(s);
                any_healthy = true;
            }
        }
        if !any_backed_off || !any_healthy { base } else { Some(mask) }
    }

    pub fn stats_value(&self, base_slack: i64, adaptive: bool, max_seqs: i64, tpot_slo_ms: f64) -> Value {
        let items: Vec<Value> = self
            .live_nodes()
            .into_iter()
            .map(|n| {
                let m = self.core.slot_metrics(n.slot_id);
                let st = SlotLifecycle::from_u8(m.state.load(Ordering::Relaxed)).as_str();
                json!({
                    "slot_id": n.slot_id,
                    "slot_epoch": n.epoch,
                    "state": st,
                    "host": n.host,
                    "port": n.port,
                    "active_tokens": m.active_tokens.load(Ordering::Relaxed),
                    "active_kv_tokens": m.active_kv_tokens.load(Ordering::Relaxed),
                    "active_reqs": m.active_reqs.load(Ordering::Relaxed),
                    "total_reqs": m.total_reqs.load(Ordering::Relaxed),
                    "ewma_tpot_ms": m.ewma_tpot_ms(),
                    "eff_slack": SrBringCore::compute_effective_slack(m, base_slack, adaptive, max_seqs, tpot_slo_ms),
                })
            })
            .collect();
        Value::Array(items)
    }
}

#[derive(Default)]
pub struct ElasticTelemetry {
    pub add_calls: AtomicU64,
    pub drain_calls: AtomicU64,
    pub remove_calls: AtomicU64,
    pub rebind_ok: AtomicU64,
    pub rebind_rejected: AtomicU64,
    pub invalidate_calls: AtomicU64,
    pub last_mutation_epoch_s: AtomicU64,
}

impl ElasticTelemetry {
    pub fn touch(&self) {
        self.last_mutation_epoch_s.store(now_epoch_s(), Ordering::Relaxed);
    }
}

pub struct AppState {
    pub cfg: ResolvedConfig,
    pub p_pool: Arc<BackendPool>,
    pub d_pool: Arc<BackendPool>,
    pub p_ledger: Arc<ChunkPrefixLedger>,
    pub capacity: CapacityTracker,
    pub elastic: ElasticTelemetry,
    pub tidal: TidalTelemetry,
    pub long_lane_sem: Option<Arc<Semaphore>>,
    pub long_lane_inflight: Arc<AtomicUsize>,
    pub short_lane_inflight: Arc<AtomicUsize>,
    pub long_lane_routed: AtomicU64,
    pub context_rejected_400: AtomicU64,
    pub admission_bulk_shed_429: AtomicU64,
    pub client: reqwest::Client,
    pub req_seq: AtomicU64,
}
