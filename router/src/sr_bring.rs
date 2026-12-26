// SPDX-License-Identifier: Apache-2.0
//! Zero-unsafe, production-grade State-Asymmetric SR-BRing Router Core (Rust).
//!
//! Portable 1-to-1 into upstream `vllm-project/router` (`src/policies/`):
//! - 256-slot `SlotMask` (`[u64; 4]`) -> 4 bitwise-AND instructions, `O(popcount)` bit walk
//! - Stable `slot_id` + monotonic `slot_epoch` + `Live/Draining/Empty` -> `O(1)` K8s HPA elasticity
//! - `O(1)` atomic `cached_eligible_mask` with `min_req_hint_slot` invariant (zero 0..N hot-path scan)
//! - 64-shard `parking_lot::RwLock` read-parallel Approximate Clock-LRU (`#[repr(align(64))]`)
//! - V2.8 SLO-Anchored Wide-Default adaptive slack + HBM-headroom-aware shadow cap
//! - Phase 2A Fresh-Pod Priority + Phase 2B zero-heap-alloc stack Top-K Rendezvous

use parking_lot::RwLock;
use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, AtomicI64, AtomicU16, AtomicU32, AtomicU64, AtomicU8, AtomicUsize, Ordering};

pub const MASK_WORDS: usize = 4;
pub const MAX_SLOTS: usize = MASK_WORDS * 64; // 256 dies per pool
pub const NUM_SHARDS: usize = 64;
pub const MAX_TRACKED_SHADOWS: usize = 16;
pub const MAX_ENTRIES_PER_SHARD: usize = 128; // 64 * 128 = 8,192 total entries
pub const INVALID_SLOT: u16 = u16::MAX;

#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SlotLifecycle {
    Empty = 0,
    Live = 1,
    Draining = 2,
}

impl SlotLifecycle {
    pub fn from_u8(v: u8) -> Self {
        match v {
            1 => Self::Live,
            2 => Self::Draining,
            _ => Self::Empty,
        }
    }
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Empty => "empty",
            Self::Live => "live",
            Self::Draining => "draining",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RoutePath {
    HomeHit,
    WarmShadowHit,
    FreshPodHit,
    CascadeBackupHit,
    EmergencyLeastLoaded,
    LeastTokens,
    NoLiveSlot,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct SlotMask {
    pub w: [u64; MASK_WORDS],
}

impl SlotMask {
    #[inline]
    pub const fn empty() -> Self {
        Self { w: [0; MASK_WORDS] }
    }
    #[inline]
    pub fn set(&mut self, slot: usize) {
        if slot < MAX_SLOTS {
            self.w[slot >> 6] |= 1u64 << (slot & 63);
        }
    }
    #[inline]
    pub fn clear(&mut self, slot: usize) {
        if slot < MAX_SLOTS {
            self.w[slot >> 6] &= !(1u64 << (slot & 63));
        }
    }
    #[inline]
    pub fn test(&self, slot: usize) -> bool {
        slot < MAX_SLOTS && ((self.w[slot >> 6] >> (slot & 63)) & 1u64) != 0
    }
    #[inline]
    pub fn any(&self) -> bool {
        (self.w[0] | self.w[1] | self.w[2] | self.w[3]) != 0
    }
    #[inline]
    pub fn popcount(&self) -> usize {
        (self.w[0].count_ones() + self.w[1].count_ones() + self.w[2].count_ones() + self.w[3].count_ones()) as usize
    }
    #[inline]
    pub fn bitand(self, rhs: Self) -> Self {
        Self {
            w: [
                self.w[0] & rhs.w[0],
                self.w[1] & rhs.w[1],
                self.w[2] & rhs.w[2],
                self.w[3] & rhs.w[3],
            ],
        }
    }
    #[inline]
    pub fn without(mut self, slot: usize) -> Self {
        self.clear(slot);
        self
    }
    #[inline]
    pub fn for_each_set(&self, mut f: impl FnMut(usize)) {
        for (word_idx, &word) in self.w.iter().enumerate() {
            let mut cur = word;
            while cur != 0 {
                let bit = cur.trailing_zeros() as usize;
                cur &= cur - 1;
                f((word_idx << 6) | bit);
            }
        }
    }
}

#[inline]
pub fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9e37_79b9_7f4a_7c15);
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^ (x >> 31)
}

#[inline]
pub fn fnv1a_splitmix64(bytes: &[u8]) -> u64 {
    let mut h: u64 = 14_695_981_039_346_656_037;
    for &b in bytes {
        h ^= b as u64;
        h = h.wrapping_mul(1_099_511_628_211);
    }
    splitmix64(h)
}
#[repr(align(64))]
pub struct SlotMetrics {
    pub epoch: AtomicU32,
    pub state: AtomicU8,
    pub active_tokens: AtomicI64,    // Compute delta ledger (uncached Prefill work)
    pub active_kv_tokens: AtomicI64, // Total KV memory ledger (full context HBM footprint)
    pub active_reqs: AtomicI64,
    pub total_reqs: AtomicU64,
    pub admitted_tokens: AtomicI64, // monotonic virtual HBM KV-turnover clock
    pub ewma_tpot_us: AtomicU64,    // closed-loop EWMA inter-chunk TPOT (microseconds)
}

impl SlotMetrics {
    fn new() -> Self {
        Self {
            epoch: AtomicU32::new(1),
            state: AtomicU8::new(SlotLifecycle::Empty as u8),
            active_tokens: AtomicI64::new(0),
            active_kv_tokens: AtomicI64::new(0),
            active_reqs: AtomicI64::new(0),
            total_reqs: AtomicU64::new(0),
            admitted_tokens: AtomicI64::new(0),
            ewma_tpot_us: AtomicU64::new(0),
        }
    }

    #[inline]
    pub fn ewma_tpot_ms(&self) -> f64 {
        self.ewma_tpot_us.load(Ordering::Relaxed) as f64 / 1000.0
    }

    #[inline]
    pub fn record_tpot_ms(&self, ms: f64) {
        if ms <= 0.0 || ms > 60_000.0 {
            return;
        }
        let sample_us = (ms * 1000.0) as u64;
        let mut prev = self.ewma_tpot_us.load(Ordering::Relaxed);
        loop {
            let next = if prev == 0 { sample_us } else { (prev * 4 + sample_us) / 5 };
            match self.ewma_tpot_us.compare_exchange_weak(prev, next, Ordering::Relaxed, Ordering::Relaxed) {
                Ok(_) => break,
                Err(cur) => prev = cur,
            }
        }
    }

    fn reset_for_activation(&self, new_epoch: u32) {
        self.active_tokens.store(0, Ordering::Relaxed);
        self.active_kv_tokens.store(0, Ordering::Relaxed);
        self.active_reqs.store(0, Ordering::Relaxed);
        self.total_reqs.store(0, Ordering::Relaxed);
        self.admitted_tokens.store(0, Ordering::Relaxed);
        self.ewma_tpot_us.store(0, Ordering::Relaxed);
        self.epoch.store(new_epoch, Ordering::Release);
        self.state.store(SlotLifecycle::Live as u8, Ordering::Release);
    }
}

#[derive(Debug, Clone, Copy)]
pub struct SelectOptions {
    pub max_slack: i64,
    pub balanced: bool,
    pub adaptive_slack: bool,
    pub max_seqs: i64,
    pub tpot_slo_ms: f64,
    pub backup_depth: usize,
    pub backup_max_slack: i64,
    pub backup_slack_ratio: f64,
    pub shadow_turnover_tokens: i64,
    pub fresh_pod_token_threshold: i64,
    pub cost_anchored_prefill: bool,
    pub cold_est_tokens: i64,
    pub hot_prefix_fanout_reqs: i64,
    pub allowed_mask: Option<SlotMask>,
}

impl Default for SelectOptions {
    fn default() -> Self {
        Self {
            max_slack: 16,
            balanced: false,
            adaptive_slack: false,
            max_seqs: 64,
            tpot_slo_ms: -1.0,
            backup_depth: 0,
            backup_max_slack: -1,
            backup_slack_ratio: -1.0,
            shadow_turnover_tokens: 1_000_000,
            fresh_pod_token_threshold: 0,
            cost_anchored_prefill: false,
            cold_est_tokens: 0,
            hot_prefix_fanout_reqs: 0,
            allowed_mask: None,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RouteDecision {
    pub slot: u16,
    pub epoch: u32,
    pub path: RoutePath,
    pub admitted_tokens: i64,
}

impl Default for RouteDecision {
    fn default() -> Self {
        Self { slot: INVALID_SLOT, epoch: 0, path: RoutePath::NoLiveSlot, admitted_tokens: 0 }
    }
}

struct HomeBinding {
    slot: u16,
    epoch: u32,
    access_tick: AtomicU64,
}

#[repr(align(64))]
struct HomeShard {
    clock: AtomicU64,
    map: RwLock<HashMap<u64, HomeBinding>>,
}

impl HomeShard {
    fn new() -> Self {
        Self { clock: AtomicU64::new(1), map: RwLock::new(HashMap::with_capacity(MAX_ENTRIES_PER_SHARD)) }
    }
}

#[derive(Clone, Copy, Default)]
struct TrackedShadow {
    slot: u16,
    epoch: u32,
    touch_clock: i64,
}

struct ShadowEntry {
    resident_mask: SlotMask,
    count: usize,
    recs: [TrackedShadow; MAX_TRACKED_SHADOWS],
    access_tick: AtomicU64,
}

impl ShadowEntry {
    fn new(tick: u64) -> Self {
        Self {
            resident_mask: SlotMask::default(),
            count: 0,
            recs: [TrackedShadow::default(); MAX_TRACKED_SHADOWS],
            access_tick: AtomicU64::new(tick),
        }
    }
}

#[repr(align(64))]
struct ShadowShard {
    clock: AtomicU64,
    map: RwLock<HashMap<u64, ShadowEntry>>,
}

impl ShadowShard {
    fn new() -> Self {
        Self { clock: AtomicU64::new(1), map: RwLock::new(HashMap::with_capacity(MAX_ENTRIES_PER_SHARD)) }
    }
}
struct ConcentrationGate {
    buf: [u64; 64],
    pos: usize,
    len: usize,
    counts: HashMap<u64, usize>,
    armed: bool,
    hot_key: u64,
}

impl ConcentrationGate {
    fn new() -> Self {
        Self { buf: [0; 64], pos: 0, len: 0, counts: HashMap::with_capacity(64), armed: false, hot_key: 0 }
    }

    fn observe(&mut self, key: u64, arm_share: f64, disarm_share: f64) -> bool {
        if arm_share <= 0.0 {
            return false;
        }
        if self.len == self.buf.len() {
            let old = self.buf[self.pos];
            if let Some(c) = self.counts.get_mut(&old) {
                *c -= 1;
                if *c == 0 {
                    self.counts.remove(&old);
                }
            }
        } else {
            self.len += 1;
        }
        self.buf[self.pos] = key;
        self.pos = (self.pos + 1) % self.buf.len();
        *self.counts.entry(key).or_insert(0) += 1;
        if self.len < 16 {
            return false;
        }
        let (&top_k, &top_c) = self.counts.iter().max_by_key(|(_, &c)| c).unwrap_or((&0, &0));
        let share = top_c as f64 / self.len as f64;
        if !self.armed && share >= arm_share {
            self.armed = true;
            self.hot_key = top_k;
        } else if self.armed {
            if share < disarm_share {
                self.armed = false;
                self.hot_key = 0;
            } else {
                self.hot_key = top_k;
            }
        }
        self.armed && key == self.hot_key
    }
}

pub struct SrBringCore {
    slots: Box<[SlotMetrics; MAX_SLOTS]>,
    live_mask: [AtomicU64; MASK_WORDS],
    cached_eligible_mask: [AtomicU64; MASK_WORDS],
    eligible_dirty: AtomicBool,
    cached_min_req: AtomicI64,
    min_req_hint_slot: AtomicU16,
    cached_policy_sig: AtomicU64,
    cached_base_slack: AtomicI64,
    cached_adaptive: AtomicBool,
    cached_max_seqs: AtomicI64,
    cached_slo_x100: AtomicI64,
    prefix_counts: Box<[AtomicUsize; MAX_SLOTS]>,
    home_shards: Box<[HomeShard; NUM_SHARDS]>,
    shadow_shards: Box<[ShadowShard; NUM_SHARDS]>,
    concentration_gate: parking_lot::Mutex<ConcentrationGate>,
    rr: AtomicUsize,
    affinity_hits: AtomicU64,
    affinity_overflows: AtomicU64,
    warm_shadow_hits: AtomicU64,
    fresh_pod_hits: AtomicU64,
    cascade_hits: AtomicU64,
    emergency_spills: AtomicU64,
    hot_prefix_fanouts: AtomicU64,
    eligible_fastpath_hits: AtomicU64,
    eligible_refreshes: AtomicU64,
}

impl Default for SrBringCore {
    fn default() -> Self {
        Self::new()
    }
}

impl SrBringCore {
    pub fn new() -> Self {
        Self {
            slots: Box::new(std::array::from_fn(|_| SlotMetrics::new())),
            live_mask: std::array::from_fn(|_| AtomicU64::new(0)),
            cached_eligible_mask: std::array::from_fn(|_| AtomicU64::new(0)),
            eligible_dirty: AtomicBool::new(true),
            cached_min_req: AtomicI64::new(0),
            min_req_hint_slot: AtomicU16::new(INVALID_SLOT),
            cached_policy_sig: AtomicU64::new(0),
            cached_base_slack: AtomicI64::new(16),
            cached_adaptive: AtomicBool::new(false),
            cached_max_seqs: AtomicI64::new(64),
            cached_slo_x100: AtomicI64::new(-100),
            prefix_counts: Box::new(std::array::from_fn(|_| AtomicUsize::new(0))),
            home_shards: Box::new(std::array::from_fn(|_| HomeShard::new())),
            shadow_shards: Box::new(std::array::from_fn(|_| ShadowShard::new())),
            concentration_gate: parking_lot::Mutex::new(ConcentrationGate::new()),
            rr: AtomicUsize::new(0),
            affinity_hits: AtomicU64::new(0),
            affinity_overflows: AtomicU64::new(0),
            warm_shadow_hits: AtomicU64::new(0),
            fresh_pod_hits: AtomicU64::new(0),
            cascade_hits: AtomicU64::new(0),
            emergency_spills: AtomicU64::new(0),
            hot_prefix_fanouts: AtomicU64::new(0),
            eligible_fastpath_hits: AtomicU64::new(0),
            eligible_refreshes: AtomicU64::new(0),
        }
    }

    pub fn observe_prefix_concentration(&self, key: u64, arm_share: f64, disarm_share: f64) -> bool {
        if arm_share <= 0.0 {
            return false;
        }
        self.concentration_gate.lock().observe(key, arm_share, disarm_share)
    }

    pub fn activate_slot(&self, slot: u16) -> u32 {
        let s = slot as usize;
        if s >= MAX_SLOTS {
            return 0;
        }
        let mut next_ep = self.slots[s].epoch.fetch_add(1, Ordering::AcqRel).wrapping_add(1);
        if next_ep == 0 {
            next_ep = self.slots[s].epoch.fetch_add(1, Ordering::AcqRel).wrapping_add(1);
        }
        self.slots[s].reset_for_activation(next_ep);
        self.prefix_counts[s].store(0, Ordering::Relaxed);
        self.live_mask[s >> 6].fetch_or(1u64 << (s & 63), Ordering::Release);
        self.eligible_dirty.store(true, Ordering::Release);
        next_ep
    }

    pub fn drain_slot(&self, slot: u16) -> bool {
        let s = slot as usize;
        if s >= MAX_SLOTS {
            return false;
        }
        self.live_mask[s >> 6].fetch_and(!(1u64 << (s & 63)), Ordering::Release);
        self.cached_eligible_mask[s >> 6].fetch_and(!(1u64 << (s & 63)), Ordering::Release);
        self.slots[s].state.store(SlotLifecycle::Draining as u8, Ordering::Release);
        self.eligible_dirty.store(true, Ordering::Release);
        true
    }

    pub fn remove_slot(&self, slot: u16) -> u32 {
        let s = slot as usize;
        if s >= MAX_SLOTS {
            return 0;
        }
        self.live_mask[s >> 6].fetch_and(!(1u64 << (s & 63)), Ordering::Release);
        self.cached_eligible_mask[s >> 6].fetch_and(!(1u64 << (s & 63)), Ordering::Release);
        let mut next_ep = self.slots[s].epoch.fetch_add(1, Ordering::AcqRel).wrapping_add(1);
        if next_ep == 0 {
            next_ep = self.slots[s].epoch.fetch_add(1, Ordering::AcqRel).wrapping_add(1);
        }
        self.slots[s].state.store(SlotLifecycle::Empty as u8, Ordering::Release);
        self.prefix_counts[s].store(0, Ordering::Relaxed);
        self.eligible_dirty.store(true, Ordering::Release);
        next_ep
    }

    /// Bump epoch on a live slot without dropping inflight traffic, instantly invalidating
    /// stale prefix-cache home/shadow bindings after an in-place worker restart or KV reset.
    pub fn invalidate_slot_prefix_cache(&self, slot: u16) -> u32 {
        let s = slot as usize;
        if s >= MAX_SLOTS {
            return 0;
        }
        let mut next_ep = self.slots[s].epoch.fetch_add(1, Ordering::AcqRel).wrapping_add(1);
        if next_ep == 0 {
            next_ep = self.slots[s].epoch.fetch_add(1, Ordering::AcqRel).wrapping_add(1);
        }
        self.prefix_counts[s].store(0, Ordering::Relaxed);
        next_ep
    }

    /// O(1) read-only check whether `prefix_hash` already has a live, epoch-valid Home binding.
    pub fn peek_warm_home(&self, prefix_hash: u64) -> Option<(u16, u32)> {
        let live = self.snapshot_live_mask();
        let sh = &self.home_shards[Self::shard_index(prefix_hash)];
        let map = sh.map.read();
        if let Some(hb) = map.get(&prefix_hash) {
            if (hb.slot as usize) < MAX_SLOTS
                && live.test(hb.slot as usize)
                && self.slots[hb.slot as usize].epoch.load(Ordering::Acquire) == hb.epoch
            {
                return Some((hb.slot, hb.epoch));
            }
        }
        None
    }

    pub fn has_warm_home(&self, prefix_hash: u64) -> bool {
        self.peek_warm_home(prefix_hash).is_some()
    }

    #[inline]
    pub fn add_inflight_kv(&self, slot: u16, kv_tokens: i64) {
        if (slot as usize) < MAX_SLOTS {
            self.slots[slot as usize].active_kv_tokens.fetch_add(kv_tokens, Ordering::Relaxed);
        }
    }

    #[inline]
    pub fn release_inflight_kv(&self, slot: u16, kv_tokens: i64) {
        if (slot as usize) < MAX_SLOTS {
            let m = &self.slots[slot as usize];
            let prev = m.active_kv_tokens.fetch_sub(kv_tokens, Ordering::Relaxed);
            if prev < kv_tokens {
                m.active_kv_tokens.store(0, Ordering::Relaxed);
            }
        }
    }

    #[inline]
    pub fn snapshot_live_mask(&self) -> SlotMask {
        SlotMask {
            w: [
                self.live_mask[0].load(Ordering::Acquire),
                self.live_mask[1].load(Ordering::Acquire),
                self.live_mask[2].load(Ordering::Acquire),
                self.live_mask[3].load(Ordering::Acquire),
            ],
        }
    }

    #[inline]
    pub fn slot_metrics(&self, slot: u16) -> &SlotMetrics {
        &self.slots[slot as usize]
    }

    #[inline]
    pub fn release_inflight(&self, slot: u16, est_tokens: i64) {
        let s = slot as usize;
        if s >= MAX_SLOTS {
            return;
        }
        self.slots[s].active_tokens.fetch_sub(est_tokens, Ordering::Relaxed);
        let new_r = self.slots[s].active_reqs.fetch_sub(1, Ordering::Relaxed) - 1;
        let cur_min = self.cached_min_req.load(Ordering::Relaxed);
        if new_r < cur_min {
            self.eligible_dirty.store(true, Ordering::Release);
        } else {
            self.update_single_slot_eligible_bit(slot, new_r, cur_min);
        }
    }

    /// V2.8 SLO-Anchored Wide-Default adaptive Decode slack.
    pub fn compute_effective_slack(
        m: &SlotMetrics,
        base_slack: i64,
        adaptive: bool,
        max_seqs: i64,
        tpot_slo_ms: f64,
    ) -> i64 {
        if base_slack < 0 || !adaptive {
            return base_slack;
        }
        let util = m.active_reqs.load(Ordering::Relaxed) as f64 / max_seqs.max(1) as f64;
        let util_mult = if util >= 0.92 {
            0.25
        } else if util > 0.78 {
            1.0 - 0.75 * (util - 0.78) / 0.14
        } else {
            1.0
        };
        let ewma = m.ewma_tpot_ms();
        let slo_mult = if tpot_slo_ms > 0.0 && ewma > 0.85 * tpot_slo_ms {
            if ewma >= 1.10 * tpot_slo_ms {
                0.25
            } else {
                1.0 - 0.75 * (ewma - 0.85 * tpot_slo_ms) / (0.25 * tpot_slo_ms)
            }
        } else {
            1.0
        };
        let d_min = base_slack.min(4);
        let raw = ((base_slack as f64) * util_mult.min(slo_mult)).round() as i64;
        raw.clamp(d_min, base_slack)
    }

    /// V2.9 Asymmetric Shadow/Backup Slack: overflow targets use a tighter slack
    /// cap than Home so hot backups never build a secondary TTFT queue.
    #[inline]
    pub fn compute_backup_slack(m: &SlotMetrics, opt: &SelectOptions) -> i64 {
        let base_eff = Self::compute_effective_slack(
            m, opt.max_slack, opt.adaptive_slack, opt.max_seqs, opt.tpot_slo_ms,
        );
        if base_eff < 0 {
            return if opt.backup_max_slack >= 0 { opt.backup_max_slack } else { base_eff };
        }
        let mut cap = base_eff;
        if opt.backup_slack_ratio > 0.0 {
            let scaled = ((base_eff as f64) * opt.backup_slack_ratio).round() as i64;
            cap = cap.min(scaled.max(2));
        }
        if opt.backup_max_slack >= 0 {
            cap = cap.min(opt.backup_max_slack);
        }
        cap
    }
    pub fn select_least_tokens_in_mask(&self, live: SlotMask, est_tokens: i64) -> RouteDecision {
        let mut live_ids = [0u16; MAX_SLOTS];
        let n_live = Self::collect_live_ids(live, &mut live_ids);
        if n_live == 0 {
            return RouteDecision::default();
        }
        let start = self.rr.fetch_add(1, Ordering::Relaxed) % n_live;
        let mut best_slot = live_ids[start];
        let mut best_tok = i64::MAX;
        let mut best_req = i64::MAX;
        for k in 0..n_live {
            let s = live_ids[(start + k) % n_live];
            let m = &self.slots[s as usize];
            let tok = m.active_tokens.load(Ordering::Relaxed);
            let req = m.active_reqs.load(Ordering::Relaxed);
            if tok < best_tok || (tok == best_tok && req < best_req) {
                best_tok = tok;
                best_req = req;
                best_slot = s;
            }
        }
        self.admit_slot(best_slot, est_tokens, RoutePath::LeastTokens, false)
    }

    pub fn select_least_tokens(&self, est_tokens: i64) -> RouteDecision {
        self.select_least_tokens_in_mask(self.snapshot_live_mask(), est_tokens)
    }

    pub fn select_prefix_affinity(&self, prefix_hash: u64, est_tokens: i64, opt: &SelectOptions) -> RouteDecision {
        let mut live = self.snapshot_live_mask();
        if !live.any() {
            return RouteDecision::default();
        }
        if let Some(mask) = opt.allowed_mask {
            let restricted = live.bitand(mask);
            if restricted.any() {
                live = restricted;
            }
        }
        let mut eligible = self.get_or_refresh_eligible_mask(live, opt);
        let home = if opt.balanced {
            self.resolve_balanced_home(prefix_hash, live)
        } else {
            Self::pick_rendezvous_home(prefix_hash, live)
        };
        if home == INVALID_SLOT {
            return RouteDecision::default();
        }

        // V2.14 Cost-Anchored Adaptive Prefill Gate + V2.15 Hot-Prefix Multi-Replica Auto-Fanout:
        // Compare expected uncached Prefill work across Home + Warm Shadows, and when
        // `hot_prefix_fanout_reqs > 0` proactively replicate saturated global prefixes (e.g.
        // shared 4K cockpit system/tools schemas) across ALL live P ranks so single-P hotspots vanish!
        if (opt.cost_anchored_prefill || opt.hot_prefix_fanout_reqs > 0) && opt.cold_est_tokens > 0 {
            let warm_delta = est_tokens.max(1);
            let cold_delta = opt.cold_est_tokens.max(warm_delta);
            let home_tok = self.slots[home as usize].active_tokens.load(Ordering::Relaxed).max(0);
            let home_req = self.slots[home as usize].active_reqs.load(Ordering::Relaxed);
            let home_cost = home_tok.saturating_add(warm_delta);
            let n_live_pop = live.popcount();
            let pool_shadow_cap = if opt.hot_prefix_fanout_reqs > 0 {
                n_live_pop.saturating_sub(1).max(1)
            } else if n_live_pop <= 4 {
                1
            } else {
                ((n_live_pop - 1) / 2).max(1)
            };
            let depth = if opt.hot_prefix_fanout_reqs > 0 {
                pool_shadow_cap.min(MAX_TRACKED_SHADOWS)
            } else {
                opt.backup_depth.max(1).min(MAX_TRACKED_SHADOWS).min(pool_shadow_cap)
            };

            let (warm_slot, _, warm_mask) = self.pick_warm_shadow_with_mask(
                prefix_hash, home, live, live, opt.shadow_turnover_tokens,
            );
            let (best_warm, _best_warm_cost, best_warm_req, best_is_shadow) = if warm_slot != INVALID_SLOT {
                let w_tok = self.slots[warm_slot as usize].active_tokens.load(Ordering::Relaxed).max(0);
                let w_req = self.slots[warm_slot as usize].active_reqs.load(Ordering::Relaxed);
                let w_cost = w_tok.saturating_add(warm_delta);
                if w_cost < home_cost || (w_cost == home_cost && w_req < home_req) {
                    (warm_slot, w_cost, w_req, true)
                } else {
                    (home, home_cost, home_req, false)
                }
            } else {
                (home, home_cost, home_req, false)
            };

            // V2.15 Hot-Prefix Auto-Fanout: if EVERY warm replica has >= hot_prefix_fanout_reqs
            // active requests and a strictly lighter non-replica live P slot exists, replicate once!
            if opt.hot_prefix_fanout_reqs > 0 && best_warm_req >= opt.hot_prefix_fanout_reqs {
                let mut best_cold = INVALID_SLOT;
                let mut min_cold_req = best_warm_req;
                let mut min_cold_tok = i64::MAX;
                live.without(home as usize).for_each_set(|s| {
                    if warm_mask.test(s) {
                        return;
                    }
                    let m = &self.slots[s];
                    let r = m.active_reqs.load(Ordering::Relaxed);
                    let t = m.active_tokens.load(Ordering::Relaxed).max(0);
                    if r < min_cold_req || (r == min_cold_req && r < best_warm_req && t < min_cold_tok) {
                        min_cold_req = r;
                        min_cold_tok = t;
                        best_cold = s as u16;
                    }
                });
                if best_cold != INVALID_SLOT {
                    self.affinity_overflows.fetch_add(1, Ordering::Relaxed);
                    self.hot_prefix_fanouts.fetch_add(1, Ordering::Relaxed);
                    self.record_shadow(prefix_hash, best_cold, depth);
                    self.cascade_hits.fetch_add(1, Ordering::Relaxed);
                    return self.admit_slot(best_cold, cold_delta, RoutePath::CascadeBackupHit, true);
                }
            }

            // Compute lightest non-warm alternative slot so both cost-anchored AND max_slack
            // queue-depth overflow prevent secondary Zipf/agent tenants from piling > max_slack
            // requests onto a single warm P-die while other P-dies sit idle.
            let mut best_alt = INVALID_SLOT;
            let mut min_alt_tok = i64::MAX;
            let mut min_alt_req = i64::MAX;
            live.without(home as usize).for_each_set(|s| {
                if warm_mask.test(s) {
                    return;
                }
                let m = &self.slots[s];
                let t = m.active_tokens.load(Ordering::Relaxed).max(0);
                let r = m.active_reqs.load(Ordering::Relaxed);
                if t < min_alt_tok || (t == min_alt_tok && r < min_alt_req) {
                    min_alt_tok = t;
                    min_alt_req = r;
                    best_alt = s as u16;
                }
            });
            let queue_overflow = opt.max_slack > 0
                && best_alt != INVALID_SLOT
                && best_warm_req.saturating_sub(min_alt_req) >= opt.max_slack;

            if !queue_overflow && best_is_shadow {
                self.affinity_overflows.fetch_add(1, Ordering::Relaxed);
                self.warm_shadow_hits.fetch_add(1, Ordering::Relaxed);
                return self.admit_slot(best_warm, warm_delta, RoutePath::WarmShadowHit, true);
            }
            if !queue_overflow && (best_alt == INVALID_SLOT || home_cost <= min_alt_tok.saturating_add(cold_delta)) {
                self.affinity_hits.fetch_add(1, Ordering::Relaxed);
                return self.admit_slot(home, warm_delta, RoutePath::HomeHit, true);
            }
            // Genuine cost or queue-depth overflow: if cold under balanced mode, realign Home so
            // R2 hits the exact slot that actually materialized KV/L2; otherwise pin a warm shadow.
            self.affinity_overflows.fetch_add(1, Ordering::Relaxed);
            if opt.balanced && warm_delta >= cold_delta {
                self.rebind_balanced_home(prefix_hash, home, best_alt);
            } else {
                self.record_shadow(prefix_hash, best_alt, depth);
            }
            self.cascade_hits.fetch_add(1, Ordering::Relaxed);
            return self.admit_slot(best_alt, cold_delta, RoutePath::CascadeBackupHit, true);
        }

        // Phase 0: O(1) single-bit Home check (zero 0..N scan!).
        let cur_min = self.cached_min_req.load(Ordering::Relaxed);
        let home_req = self.slots[home as usize].active_reqs.load(Ordering::Relaxed);
        let home_eff = Self::compute_effective_slack(
            &self.slots[home as usize], opt.max_slack, opt.adaptive_slack, opt.max_seqs, opt.tpot_slo_ms,
        );
        if home_eff < 0 || home_req <= cur_min + home_eff {
            if !eligible.test(home as usize) {
                self.update_single_slot_eligible_bit(home, home_req, cur_min);
            }
            self.affinity_hits.fetch_add(1, Ordering::Relaxed);
            return self.admit_slot(home, est_tokens, RoutePath::HomeHit, true);
        }
        if eligible.test(home as usize) {
            self.update_single_slot_eligible_bit(home, home_req, cur_min);
            eligible.clear(home as usize);
        }
        self.affinity_overflows.fetch_add(1, Ordering::Relaxed);

        let n_live_pop = live.popcount();
        let pool_shadow_cap = if n_live_pop <= 4 { 1 } else { ((n_live_pop - 1) / 2).max(1) };
        let depth = opt.backup_depth.min(MAX_TRACKED_SHADOWS).min(pool_shadow_cap);
        if depth > 0 {
            // Phase 1: O(1) 256-bit warm-shadow bitwise AND under read-parallel shared lock.
            // V2.9: guard warm shadows with tighter asymmetric backup slack to prevent double-hotspots.
            let mut warm_elig = eligible;
            let (mut warm, valid_shadow_cnt) =
                self.pick_warm_shadow_with_count(prefix_hash, home, warm_elig, live, opt.shadow_turnover_tokens);
            let mut chosen_warm = INVALID_SLOT;
            while warm != INVALID_SLOT {
                let wr = self.slots[warm as usize].active_reqs.load(Ordering::Relaxed);
                let we = Self::compute_backup_slack(&self.slots[warm as usize], opt);
                if we < 0 || wr <= cur_min + we {
                    chosen_warm = warm;
                    break;
                }
                warm_elig.clear(warm as usize);
                warm = self.pick_warm_shadow(prefix_hash, home, warm_elig, live, opt.shadow_turnover_tokens);
            }

            let mut live_ids = [0u16; MAX_SLOTS];
            let mut n_live = 0usize;
            // Phase 2A (HPA Scale-Out Seeding): when a freshly scaled-out pod exists and this
            // hot prefix has spare shadow capacity (valid_shadow_cnt < depth, e.g. 4D->8D raised
            // pool_shadow_cap from 1 to 3) OR no warm shadow is within backup slack, seed the
            // strictly lighter fresh pod first so new replicas absorb hot traffic immediately.
            if opt.fresh_pod_token_threshold > 0 && (chosen_warm == INVALID_SLOT || valid_shadow_cnt < depth) {
                n_live = Self::collect_live_ids(live, &mut live_ids);
                let fresh = self.pick_fresh_pod(
                    prefix_hash, home, warm_elig, &live_ids[..n_live], opt.fresh_pod_token_threshold,
                );
                if fresh != INVALID_SLOT {
                    let fresh_req = self.slots[fresh as usize].active_reqs.load(Ordering::Relaxed);
                    let warm_req = if chosen_warm != INVALID_SLOT {
                        self.slots[chosen_warm as usize].active_reqs.load(Ordering::Relaxed)
                    } else {
                        i64::MAX
                    };
                    if chosen_warm == INVALID_SLOT || fresh_req < warm_req {
                        self.record_shadow(prefix_hash, fresh, depth);
                        self.fresh_pod_hits.fetch_add(1, Ordering::Relaxed);
                        self.cascade_hits.fetch_add(1, Ordering::Relaxed);
                        return self.admit_slot(fresh, est_tokens, RoutePath::FreshPodHit, true);
                    }
                }
            }
            if chosen_warm != INVALID_SLOT {
                self.warm_shadow_hits.fetch_add(1, Ordering::Relaxed);
                return self.admit_slot(chosen_warm, est_tokens, RoutePath::WarmShadowHit, true);
            }
            if n_live == 0 {
                n_live = Self::collect_live_ids(live, &mut live_ids);
            }
            // Phase 2B: Zero-heap-alloc stack Top-K Rendezvous Backup_1..k.
            // V2.9: filter Top-K backups by tighter asymmetric backup slack and pick the lightest!
            let casc = self.pick_rendezvous_backup(prefix_hash, home, warm_elig, &live_ids[..n_live], depth, cur_min, opt);
            if casc != INVALID_SLOT {
                self.record_shadow(prefix_hash, casc, depth);
                self.cascade_hits.fetch_add(1, Ordering::Relaxed);
                return self.admit_slot(casc, est_tokens, RoutePath::CascadeBackupHit, true);
            }
            // Phase 3: Global least-loaded safety net.
            self.emergency_spills.fetch_add(1, Ordering::Relaxed);
            let mut dec = self.select_least_tokens(est_tokens);
            dec.path = RoutePath::EmergencyLeastLoaded;
            if dec.slot != INVALID_SLOT && dec.slot != home {
                self.record_shadow(prefix_hash, dec.slot, depth);
            }
            return dec;
        }
        self.select_least_tokens(est_tokens)
    }

    pub fn affinity_hits(&self) -> u64 { self.affinity_hits.load(Ordering::Relaxed) }
    pub fn affinity_overflows(&self) -> u64 { self.affinity_overflows.load(Ordering::Relaxed) }
    pub fn warm_shadow_hits(&self) -> u64 { self.warm_shadow_hits.load(Ordering::Relaxed) }
    pub fn fresh_pod_hits(&self) -> u64 { self.fresh_pod_hits.load(Ordering::Relaxed) }
    pub fn cascade_hits(&self) -> u64 { self.cascade_hits.load(Ordering::Relaxed) }
    pub fn emergency_spills(&self) -> u64 { self.emergency_spills.load(Ordering::Relaxed) }
    pub fn hot_prefix_fanouts(&self) -> u64 { self.hot_prefix_fanouts.load(Ordering::Relaxed) }
    pub fn eligible_fastpath_hits(&self) -> u64 { self.eligible_fastpath_hits.load(Ordering::Relaxed) }
    pub fn eligible_refreshes(&self) -> u64 { self.eligible_refreshes.load(Ordering::Relaxed) }
    #[inline]
    fn shard_index(prefix_hash: u64) -> usize {
        (splitmix64(prefix_hash) as usize) & (NUM_SHARDS - 1)
    }

    #[inline]
    fn collect_live_ids(live: SlotMask, out: &mut [u16; MAX_SLOTS]) -> usize {
        let mut cnt = 0usize;
        live.for_each_set(|s| {
            out[cnt] = s as u16;
            cnt += 1;
        });
        cnt
    }

    #[inline]
    fn policy_signature(opt: &SelectOptions) -> u64 {
        let mut h = (opt.max_slack as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15);
        h ^= u64::from(opt.adaptive_slack) << 1;
        h ^= (opt.max_seqs as u64).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        h ^= ((opt.tpot_slo_ms * 100.0).round() as i64 as u64).wrapping_mul(0x94d0_49bb_1331_11eb);
        splitmix64(h)
    }

    fn refresh_eligible_mask(&self, live: SlotMask, opt: &SelectOptions) -> SlotMask {
        self.eligible_refreshes.fetch_add(1, Ordering::Relaxed);
        let mut min_req = i64::MAX;
        let mut min_slot = INVALID_SLOT;
        let mut req_snap = [0i64; MAX_SLOTS];
        live.for_each_set(|s| {
            let r = self.slots[s].active_reqs.load(Ordering::Relaxed);
            req_snap[s] = r;
            if r < min_req {
                min_req = r;
                min_slot = s as u16;
            }
        });
        if min_slot == INVALID_SLOT {
            return SlotMask::default();
        }
        let mut elig = SlotMask::default();
        live.for_each_set(|s| {
            let eff = Self::compute_effective_slack(
                &self.slots[s], opt.max_slack, opt.adaptive_slack, opt.max_seqs, opt.tpot_slo_ms,
            );
            if eff < 0 || req_snap[s] <= min_req + eff {
                elig.set(s);
            }
        });
        self.cached_min_req.store(min_req, Ordering::Relaxed);
        self.min_req_hint_slot.store(min_slot, Ordering::Relaxed);
        self.cached_policy_sig.store(Self::policy_signature(opt), Ordering::Relaxed);
        self.cached_base_slack.store(opt.max_slack, Ordering::Relaxed);
        self.cached_adaptive.store(opt.adaptive_slack, Ordering::Relaxed);
        self.cached_max_seqs.store(opt.max_seqs, Ordering::Relaxed);
        self.cached_slo_x100.store((opt.tpot_slo_ms * 100.0).round() as i64, Ordering::Relaxed);
        for i in 0..MASK_WORDS {
            self.cached_eligible_mask[i].store(elig.w[i], Ordering::Release);
        }
        self.eligible_dirty.store(false, Ordering::Release);
        elig
    }

    fn get_or_refresh_eligible_mask(&self, live: SlotMask, opt: &SelectOptions) -> SlotMask {
        let sig = Self::policy_signature(opt);
        if !self.eligible_dirty.load(Ordering::Acquire) && self.cached_policy_sig.load(Ordering::Relaxed) == sig {
            self.eligible_fastpath_hits.fetch_add(1, Ordering::Relaxed);
            let elig = SlotMask {
                w: [
                    self.cached_eligible_mask[0].load(Ordering::Acquire),
                    self.cached_eligible_mask[1].load(Ordering::Acquire),
                    self.cached_eligible_mask[2].load(Ordering::Acquire),
                    self.cached_eligible_mask[3].load(Ordering::Acquire),
                ],
            };
            return elig.bitand(live);
        }
        self.refresh_eligible_mask(live, opt)
    }

    #[inline]
    fn update_single_slot_eligible_bit(&self, slot: u16, new_r: i64, cur_min: i64) {
        let s = slot as usize;
        let base_slack = self.cached_base_slack.load(Ordering::Relaxed);
        let adaptive = self.cached_adaptive.load(Ordering::Relaxed);
        let max_seqs = self.cached_max_seqs.load(Ordering::Relaxed);
        let slo_ms = self.cached_slo_x100.load(Ordering::Relaxed) as f64 / 100.0;
        let eff = Self::compute_effective_slack(&self.slots[s], base_slack, adaptive, max_seqs, slo_ms);
        let ok = eff < 0 || new_r <= cur_min + eff;
        let bit = 1u64 << (s & 63);
        if ok {
            self.cached_eligible_mask[s >> 6].fetch_or(bit, Ordering::Release);
        } else {
            self.cached_eligible_mask[s >> 6].fetch_and(!bit, Ordering::Release);
        }
    }

    fn admit_slot(&self, slot: u16, est_tokens: i64, path: RoutePath, maintain_elig: bool) -> RouteDecision {
        let m = &self.slots[slot as usize];
        let ep = m.epoch.load(Ordering::Acquire);
        m.active_tokens.fetch_add(est_tokens, Ordering::Relaxed);
        let new_r = m.active_reqs.fetch_add(1, Ordering::Relaxed) + 1;
        m.total_reqs.fetch_add(1, Ordering::Relaxed);
        m.admitted_tokens.fetch_add(est_tokens.max(1), Ordering::Relaxed);
        if maintain_elig {
            if slot == self.min_req_hint_slot.load(Ordering::Relaxed) {
                self.eligible_dirty.store(true, Ordering::Release);
            } else {
                self.update_single_slot_eligible_bit(slot, new_r, self.cached_min_req.load(Ordering::Relaxed));
            }
        }
        RouteDecision { slot, epoch: ep, path, admitted_tokens: est_tokens }
    }

    fn pick_rendezvous_home(prefix_hash: u64, live: SlotMask) -> u16 {
        let mut best = INVALID_SLOT;
        let mut best_score = 0u64;
        live.for_each_set(|s| {
            let sc = splitmix64(prefix_hash ^ ((s as u64 + 1).wrapping_mul(0x9e37_79b9_7f4a_7c15)));
            if best == INVALID_SLOT || sc > best_score || (sc == best_score && (s as u16) < best) {
                best_score = sc;
                best = s as u16;
            }
        });
        best
    }

    fn dec_prefix_count(&self, slot: u16) {
        let c = &self.prefix_counts[slot as usize];
        let mut prev = c.load(Ordering::Relaxed);
        while prev > 0 {
            match c.compare_exchange_weak(prev, prev - 1, Ordering::Relaxed, Ordering::Relaxed) {
                Ok(_) => break,
                Err(cur) => prev = cur,
            }
        }
    }
    fn resolve_balanced_home(&self, prefix_hash: u64, live: SlotMask) -> u16 {
        let sh = &self.home_shards[Self::shard_index(prefix_hash)];
        {
            let map = sh.map.read();
            if let Some(hb) = map.get(&prefix_hash) {
                if (hb.slot as usize) < MAX_SLOTS
                    && live.test(hb.slot as usize)
                    && self.slots[hb.slot as usize].epoch.load(Ordering::Acquire) == hb.epoch
                {
                    hb.access_tick.store(sh.clock.fetch_add(1, Ordering::Relaxed), Ordering::Relaxed);
                    return hb.slot;
                }
            }
        }
        let mut map = sh.map.write();
        if let Some(hb) = map.get(&prefix_hash) {
            if (hb.slot as usize) < MAX_SLOTS
                && live.test(hb.slot as usize)
                && self.slots[hb.slot as usize].epoch.load(Ordering::Acquire) == hb.epoch
            {
                hb.access_tick.store(sh.clock.fetch_add(1, Ordering::Relaxed), Ordering::Relaxed);
                return hb.slot;
            }
            let stale_slot = hb.slot;
            if (stale_slot as usize) < MAX_SLOTS {
                self.dec_prefix_count(stale_slot);
            }
            map.remove(&prefix_hash);
        }
        let mut live_ids = [0u16; MAX_SLOTS];
        let n_live = Self::collect_live_ids(live, &mut live_ids);
        if n_live == 0 {
            return INVALID_SLOT;
        }
        let start = (prefix_hash as usize) % n_live;
        let mut best = live_ids[start];
        let mut best_cnt = self.prefix_counts[best as usize].load(Ordering::Relaxed);
        let mut best_req = self.slots[best as usize].active_reqs.load(Ordering::Relaxed);
        for k in 1..n_live {
            let s = live_ids[(start + k) % n_live];
            let cnt = self.prefix_counts[s as usize].load(Ordering::Relaxed);
            let req = self.slots[s as usize].active_reqs.load(Ordering::Relaxed);
            if cnt < best_cnt || (cnt == best_cnt && req < best_req) {
                best = s;
                best_cnt = cnt;
                best_req = req;
            }
        }
        if map.len() >= MAX_ENTRIES_PER_SHARD {
            if let Some((&evict_key, evict_slot)) = map
                .iter()
                .min_by_key(|(_, v)| v.access_tick.load(Ordering::Relaxed))
                .map(|(k, v)| (k, v.slot))
            {
                if (evict_slot as usize) < MAX_SLOTS {
                    self.dec_prefix_count(evict_slot);
                }
                map.remove(&evict_key);
            }
        }
        let tick = sh.clock.fetch_add(1, Ordering::Relaxed);
        let ep = self.slots[best as usize].epoch.load(Ordering::Acquire);
        map.insert(prefix_hash, HomeBinding { slot: best, epoch: ep, access_tick: AtomicU64::new(tick) });
        self.prefix_counts[best as usize].fetch_add(1, Ordering::Relaxed);
        best
    }

    fn rebind_balanced_home(&self, prefix_hash: u64, old_home: u16, new_home: u16) {
        if old_home == new_home || (new_home as usize) >= MAX_SLOTS {
            return;
        }
        let sh = &self.home_shards[Self::shard_index(prefix_hash)];
        let mut map = sh.map.write();
        if let Some(hb) = map.get_mut(&prefix_hash) {
            if hb.slot == old_home {
                hb.slot = new_home;
                hb.epoch = self.slots[new_home as usize].epoch.load(Ordering::Acquire);
                hb.access_tick.store(sh.clock.fetch_add(1, Ordering::Relaxed), Ordering::Relaxed);
                self.dec_prefix_count(old_home);
                self.prefix_counts[new_home as usize].fetch_add(1, Ordering::Relaxed);
            }
        }
    }

    fn pick_warm_shadow(&self, prefix_hash: u64, home: u16, eligible: SlotMask, live: SlotMask, turnover: i64) -> u16 {
        self.pick_warm_shadow_with_count(prefix_hash, home, eligible, live, turnover).0
    }

    fn pick_warm_shadow_with_count(
        &self,
        prefix_hash: u64,
        home: u16,
        eligible: SlotMask,
        live: SlotMask,
        turnover: i64,
    ) -> (u16, usize) {
        let (slot, cnt, _) = self.pick_warm_shadow_with_mask(prefix_hash, home, eligible, live, turnover);
        (slot, cnt)
    }

    fn pick_warm_shadow_with_mask(
        &self,
        prefix_hash: u64,
        home: u16,
        eligible: SlotMask,
        live: SlotMask,
        turnover: i64,
    ) -> (u16, usize, SlotMask) {
        let sh = &self.shadow_shards[Self::shard_index(prefix_hash)];
        let mut needs_prune = false;
        {
            let map = sh.map.read();
            let Some(entry) = map.get(&prefix_hash) else {
                return (INVALID_SLOT, 0, SlotMask::empty());
            };
            let mut valid_mask = SlotMask::default();
            for rec in &entry.recs[..entry.count] {
                let s = rec.slot as usize;
                let valid = s < MAX_SLOTS
                    && live.test(s)
                    && self.slots[s].epoch.load(Ordering::Acquire) == rec.epoch
                    && (self.slots[s].admitted_tokens.load(Ordering::Relaxed) - rec.touch_clock <= turnover);
                if valid {
                    valid_mask.set(s);
                } else {
                    needs_prune = true;
                }
            }
            if !needs_prune {
                let non_home = valid_mask.without(home as usize);
                let valid_cnt = non_home.popcount();
                let warm_elig = non_home.bitand(eligible);
                if !warm_elig.any() {
                    return (INVALID_SLOT, valid_cnt, non_home);
                }
                let best = self.select_lightest_slot(warm_elig);
                if best != INVALID_SLOT {
                    entry.access_tick.store(sh.clock.fetch_add(1, Ordering::Relaxed), Ordering::Relaxed);
                }
                return (best, valid_cnt, non_home);
            }
        }
        let mut map = sh.map.write();
        let Some(entry) = map.get_mut(&prefix_hash) else {
            return (INVALID_SLOT, 0, SlotMask::empty());
        };
        let mut kept = 0usize;
        for i in 0..entry.count {
            let rec = entry.recs[i];
            let s = rec.slot as usize;
            let valid = s < MAX_SLOTS
                && live.test(s)
                && self.slots[s].epoch.load(Ordering::Acquire) == rec.epoch
                && (self.slots[s].admitted_tokens.load(Ordering::Relaxed) - rec.touch_clock <= turnover);
            if valid {
                entry.recs[kept] = rec;
                kept += 1;
            } else {
                entry.resident_mask.clear(s);
            }
        }
        entry.count = kept;
        let non_home = entry.resident_mask.without(home as usize);
        let valid_cnt = non_home.popcount();
        let warm_elig = non_home.bitand(eligible);
        if !warm_elig.any() {
            return (INVALID_SLOT, valid_cnt, non_home);
        }
        let best = self.select_lightest_slot(warm_elig);
        if best != INVALID_SLOT {
            let now_clk = self.slots[best as usize].admitted_tokens.load(Ordering::Relaxed);
            for rec in &mut entry.recs[..entry.count] {
                if rec.slot == best {
                    rec.touch_clock = now_clk;
                    break;
                }
            }
            entry.access_tick.store(sh.clock.fetch_add(1, Ordering::Relaxed), Ordering::Relaxed);
        }
        (best, valid_cnt, non_home)
    }

    fn select_lightest_slot(&self, mask: SlotMask) -> u16 {
        let mut best = INVALID_SLOT;
        let mut best_req = i64::MAX;
        let mut best_tok = i64::MAX;
        mask.for_each_set(|s| {
            let r = self.slots[s].active_reqs.load(Ordering::Relaxed);
            let t = self.slots[s].active_tokens.load(Ordering::Relaxed);
            if r < best_req || (r == best_req && t < best_tok) {
                best_req = r;
                best_tok = t;
                best = s as u16;
            }
        });
        best
    }
    fn pick_fresh_pod(
        &self,
        prefix_hash: u64,
        home: u16,
        eligible: SlotMask,
        live_ids: &[u16],
        fresh_threshold: i64,
    ) -> u16 {
        let mut best = INVALID_SLOT;
        let mut best_req = i64::MAX;
        let mut best_tie = 0u64;
        for &s in live_ids {
            if s == home || !eligible.test(s as usize) {
                continue;
            }
            if self.slots[s as usize].admitted_tokens.load(Ordering::Relaxed) >= fresh_threshold {
                continue;
            }
            let r = self.slots[s as usize].active_reqs.load(Ordering::Relaxed);
            let tie = splitmix64(prefix_hash ^ ((s as u64 + 1).wrapping_mul(0x9e37_79b9_7f4a_7c15)));
            if best == INVALID_SLOT || r < best_req || (r == best_req && tie > best_tie) {
                best = s;
                best_req = r;
                best_tie = tie;
            }
        }
        best
    }

    fn pick_rendezvous_backup(
        &self,
        prefix_hash: u64,
        home: u16,
        eligible: SlotMask,
        live_ids: &[u16],
        backup_depth: usize,
        cur_min: i64,
        opt: &SelectOptions,
    ) -> u16 {
        let cap = backup_depth.min(MAX_TRACKED_SHADOWS);
        if cap == 0 {
            return INVALID_SLOT;
        }
        let mut top_score = [0u64; MAX_TRACKED_SHADOWS];
        let mut top_slot = [INVALID_SLOT; MAX_TRACKED_SHADOWS];
        let mut top_n = 0usize;
        for &s in live_ids {
            if s == home {
                continue;
            }
            let sc = splitmix64(prefix_hash ^ ((s as u64 + 1).wrapping_mul(0x9e37_79b9_7f4a_7c15)));
            if top_n < cap || sc > top_score[top_n - 1] || (sc == top_score[top_n - 1] && s < top_slot[top_n - 1]) {
                let mut pos = if top_n < cap {
                    let p = top_n;
                    top_n += 1;
                    p
                } else {
                    cap - 1
                };
                top_score[pos] = sc;
                top_slot[pos] = s;
                while pos > 0
                    && (top_score[pos] > top_score[pos - 1]
                        || (top_score[pos] == top_score[pos - 1] && top_slot[pos] < top_slot[pos - 1]))
                {
                    top_score.swap(pos, pos - 1);
                    top_slot.swap(pos, pos - 1);
                    pos -= 1;
                }
            }
        }
        let asymmetric = opt.backup_max_slack >= 0 || opt.backup_slack_ratio > 0.0;
        let mut best = INVALID_SLOT;
        let mut best_req = i64::MAX;
        let mut best_tok = i64::MAX;
        for &cand in &top_slot[..top_n] {
            if !eligible.test(cand as usize) {
                continue;
            }
            let m = &self.slots[cand as usize];
            let r = m.active_reqs.load(Ordering::Relaxed);
            let be = Self::compute_backup_slack(m, opt);
            if be >= 0 && r > cur_min + be {
                continue;
            }
            if !asymmetric {
                return cand;
            }
            let t = m.active_tokens.load(Ordering::Relaxed);
            if r < best_req || (r == best_req && t < best_tok) {
                best_req = r;
                best_tok = t;
                best = cand;
            }
        }
        best
    }

    fn record_shadow(&self, prefix_hash: u64, slot: u16, max_shadows: usize) {
        let s = slot as usize;
        if s >= MAX_SLOTS || max_shadows == 0 {
            return;
        }
        let cap = max_shadows.min(MAX_TRACKED_SHADOWS);
        let cur_ep = self.slots[s].epoch.load(Ordering::Acquire);
        let now_clk = self.slots[s].admitted_tokens.load(Ordering::Relaxed);
        let sh = &self.shadow_shards[Self::shard_index(prefix_hash)];
        let mut map = sh.map.write();
        if !map.contains_key(&prefix_hash) && map.len() >= MAX_ENTRIES_PER_SHARD {
            if let Some(&evict_key) = map
                .iter()
                .min_by_key(|(_, v)| v.access_tick.load(Ordering::Relaxed))
                .map(|(k, _)| k)
            {
                map.remove(&evict_key);
            }
        }
        let tick = sh.clock.fetch_add(1, Ordering::Relaxed);
        let entry = map.entry(prefix_hash).or_insert_with(|| ShadowEntry::new(tick));
        entry.access_tick.store(tick, Ordering::Relaxed);
        for rec in &mut entry.recs[..entry.count] {
            if rec.slot == slot {
                rec.epoch = cur_ep;
                rec.touch_clock = now_clk;
                entry.resident_mask.set(s);
                return;
            }
        }
        if entry.count >= cap {
            let mut victim = 0usize;
            for i in 1..entry.count {
                if entry.recs[i].touch_clock < entry.recs[victim].touch_clock {
                    victim = i;
                }
            }
            entry.resident_mask.clear(entry.recs[victim].slot as usize);
            entry.recs[victim] = TrackedShadow { slot, epoch: cur_ep, touch_clock: now_clk };
            entry.resident_mask.set(s);
            return;
        }
        entry.recs[entry.count] = TrackedShadow { slot, epoch: cur_ep, touch_clock: now_clk };
        entry.count += 1;
        entry.resident_mask.set(s);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;
    use std::time::Instant;

    #[test]
    fn test_slotmask_256_and_hpa_epoch_fresh_pod() {
        let mut a = SlotMask::default();
        let mut b = SlotMask::default();
        for s in [0, 63, 64, 127, 128, 191, 255] {
            a.set(s);
        }
        for s in [63, 128, 255, 200] {
            b.set(s);
        }
        let inter = a.bitand(b);
        assert_eq!(inter.popcount(), 3);
        assert!(inter.test(63) && inter.test(128) && inter.test(255) && !inter.test(200));

        let core = SrBringCore::new();
        for s in 0..16u16 {
            assert!(core.activate_slot(s) > 0);
            core.slot_metrics(s).admitted_tokens.store(500_000, Ordering::Relaxed);
        }
        let opt = SelectOptions {
            max_slack: 8,
            balanced: true,
            adaptive_slack: true,
            max_seqs: 64,
            tpot_slo_ms: 35.0,
            backup_depth: 2,
            backup_max_slack: -1,
            backup_slack_ratio: -1.0,
            shadow_turnover_tokens: 1_000_000,
            fresh_pod_token_threshold: 200_000,
            ..Default::default()
        };
        let hot = 0xCAFE_BABE_1234_5678u64;
        let d0 = core.select_prefix_affinity(hot, 16_000, &opt);
        assert_eq!(d0.path, RoutePath::HomeHit);
        let home = d0.slot;
        core.slot_metrics(home).active_reqs.store(48, Ordering::Relaxed);
        core.slot_metrics(home).record_tpot_ms(45.0);
        core.slot_metrics(home).record_tpot_ms(45.0);

        let d1 = core.select_prefix_affinity(hot, 16_000, &opt);
        assert_eq!(d1.path, RoutePath::CascadeBackupHit);
        let b1 = d1.slot;
        assert_ne!(b1, home);

        let d2 = core.select_prefix_affinity(hot, 16_000, &opt);
        assert_eq!(d2.path, RoutePath::WarmShadowHit);
        assert_eq!(d2.slot, b1);

        // K8s HPA scale-out to slot 200 (beyond 64-bit boundary) -> Fresh-Pod Priority
        let ep200 = core.activate_slot(200);
        assert!(ep200 > 0);
        core.slot_metrics(b1).active_reqs.store(48, Ordering::Relaxed);
        let d3 = core.select_prefix_affinity(hot, 16_000, &opt);
        assert_eq!(d3.path, RoutePath::FreshPodHit);
        assert_eq!(d3.slot, 200);
        assert_eq!(d3.epoch, ep200);

        core.slot_metrics(200).admitted_tokens.store(500_000, Ordering::Relaxed);
        let d4 = core.select_prefix_affinity(hot, 16_000, &opt);
        assert_eq!(d4.path, RoutePath::WarmShadowHit);
        assert_eq!(d4.slot, 200);

        // Drain (taint) -> zero new admissions
        assert!(core.drain_slot(200));
        let d5 = core.select_prefix_affinity(hot, 16_000, &opt);
        assert_ne!(d5.slot, 200);

        // O(1) scale-in + slot reuse -> epoch bumped, stale shadow MUST NOT resurrect
        let ep_rm = core.remove_slot(200);
        assert!(ep_rm > ep200);
        let ep_reborn = core.activate_slot(200);
        assert!(ep_reborn > ep_rm);
        core.slot_metrics(200).admitted_tokens.store(500_000, Ordering::Relaxed);
        let d6 = core.select_prefix_affinity(hot, 16_000, &opt);
        assert!(!(d6.path == RoutePath::WarmShadowHit && d6.slot == 200));
    }

    #[test]
    fn test_256die_o1_fastpath_and_32thread_stress() {
        let core = Arc::new(SrBringCore::new());
        for s in 0..256u16 {
            core.activate_slot(s);
            core.slot_metrics(s).active_reqs.store(12, Ordering::Relaxed);
            core.slot_metrics(s).admitted_tokens.store(500_000, Ordering::Relaxed);
        }
        let opt = SelectOptions {
            max_slack: 24,
            balanced: true,
            adaptive_slack: true,
            max_seqs: 64,
            tpot_slo_ms: 35.0,
            backup_depth: 2,
            backup_max_slack: -1,
            backup_slack_ratio: -1.0,
            shadow_turnover_tokens: 2_000_000,
            fresh_pod_token_threshold: 0,
            ..Default::default()
        };
        for t in 1..=120u64 {
            let d = core.select_prefix_affinity(splitmix64(t), 16_000, &opt);
            core.release_inflight(d.slot, 16_000);
        }
        let hot = splitmix64(1);
        let h0 = core.select_prefix_affinity(hot, 16_000, &opt);
        core.slot_metrics(h0.slot).active_reqs.store(56, Ordering::Relaxed);
        core.slot_metrics(h0.slot).record_tpot_ms(44.0);
        core.slot_metrics(h0.slot).record_tpot_ms(44.0);

        let t0 = Instant::now();
        let n_ops = 50_000usize;
        for i in 0..n_ops {
            let h = if i % 3 == 0 { hot } else { splitmix64((i % 120) as u64 + 1) };
            let d = core.select_prefix_affinity(h, 16_000, &opt);
            assert!((d.slot as usize) < 256);
            core.release_inflight(d.slot, 16_000);
        }
        let ns_per_op = t0.elapsed().as_nanos() as f64 / n_ops as f64;
        let fast_pct = 100.0 * core.eligible_fastpath_hits() as f64
            / (core.eligible_fastpath_hits() + core.eligible_refreshes()).max(1) as f64;
        assert!(core.warm_shadow_hits() > 10_000);
        assert!(fast_pct > 95.0, "fast_pct={fast_pct}");
        eprintln!(
            "RUST_SR_BRING_256D_PASS: {:.1} ns/op ({:.2} M routes/s) | O(1)_fast={:.1}% | warm={}/{}",
            ns_per_op, 1000.0 / ns_per_op, fast_pct, core.warm_shadow_hits(), core.affinity_overflows()
        );

        // 32-thread concurrent stress
        let mut handles = Vec::with_capacity(32);
        for tid in 0..32u64 {
            let c = Arc::clone(&core);
            handles.push(std::thread::spawn(move || {
                for i in 0..10_000u64 {
                    let h = splitmix64(((tid * 97 + i) % 120) + 1);
                    let d = c.select_prefix_affinity(h, 16_000, &opt);
                    assert!((d.slot as usize) < 256);
                    if i % 64 == 0 {
                        c.slot_metrics(d.slot).record_tpot_ms(24.0 + (i % 15) as f64);
                    }
                    c.release_inflight(d.slot, 16_000);
                }
            }));
        }
        for h in handles {
            h.join().unwrap();
        }
    }

    #[test]
    fn test_v29_asymmetric_backup_slack_prevents_double_hotspot() {
        let core = SrBringCore::new();
        for s in 0..8u16 {
            core.activate_slot(s);
            core.slot_metrics(s).active_reqs.store(12, Ordering::Relaxed);
            core.slot_metrics(s).admitted_tokens.store(500_000, Ordering::Relaxed);
        }
        let v28 = SelectOptions {
            max_slack: 24,
            balanced: true,
            adaptive_slack: true,
            max_seqs: 64,
            tpot_slo_ms: 35.0,
            backup_depth: 2,
            backup_max_slack: -1,
            backup_slack_ratio: -1.0,
            shadow_turnover_tokens: 1_000_000,
            fresh_pod_token_threshold: 0,
            ..Default::default()
        };
        let hot = splitmix64(42);
        let d0 = core.select_prefix_affinity(hot, 16_000, &v28);
        let home = d0.slot;
        core.slot_metrics(home).active_reqs.store(50, Ordering::Relaxed);

        // Identify Backup_1 via V2.8 overflow, then heat Backup_1 to min+18 (within 24, above 6!)
        let d_b1 = core.select_prefix_affinity(hot, 16_000, &v28);
        assert_eq!(d_b1.path, RoutePath::CascadeBackupHit);
        let b1 = d_b1.slot;
        core.slot_metrics(b1).active_reqs.store(30, Ordering::Relaxed); // min=12 -> +18 > backup_max_slack(6)

        // V2.8 still piles onto hot Backup_1 (+18 <= 24)
        let d_v28 = core.select_prefix_affinity(hot, 16_000, &v28);
        assert_eq!(d_v28.slot, b1);
        assert_eq!(d_v28.path, RoutePath::WarmShadowHit);
        core.release_inflight(b1, 16_000);

        // V2.9 asymmetric backup_max_slack=6 skips hot Backup_1 and picks cool Backup_2 (12 <= 12+6)!
        let v29 = SelectOptions { backup_max_slack: 6, ..v28 };
        let d_v29 = core.select_prefix_affinity(hot, 16_000, &v29);
        assert_ne!(d_v29.slot, home);
        assert_ne!(d_v29.slot, b1);
        assert_eq!(d_v29.path, RoutePath::CascadeBackupHit);

        // Once Backup_1 cools down to min+4 (16 <= 12+6), V2.9 immediately reuses warm shadow!
        core.slot_metrics(d_v29.slot).active_reqs.store(30, Ordering::Relaxed);
        core.slot_metrics(b1).active_reqs.store(16, Ordering::Relaxed);
        let d_warm = core.select_prefix_affinity(hot, 16_000, &v29);
        assert_eq!(d_warm.slot, b1);
        assert_eq!(d_warm.path, RoutePath::WarmShadowHit);
    }

    #[test]
    fn test_v29_scaleout_4to8_seeds_fresh_pods_before_old_warm_shadow() {
        let core = SrBringCore::new();
        // Phase A: 4D cluster (slots 0..4), pool_shadow_cap = 1
        for s in 0..4u16 {
            core.activate_slot(s);
            core.slot_metrics(s).active_reqs.store(6, Ordering::Relaxed);
            core.slot_metrics(s).admitted_tokens.store(1_200_000, Ordering::Relaxed);
        }
        let opt = SelectOptions {
            max_slack: 16,
            balanced: true,
            adaptive_slack: true,
            max_seqs: 64,
            tpot_slo_ms: 35.0,
            backup_depth: 2,
            backup_max_slack: 8,
            backup_slack_ratio: -1.0,
            shadow_turnover_tokens: 1_000_000,
            fresh_pod_token_threshold: 1_000_000,
            ..Default::default()
        };
        let hot = splitmix64(777);
        let d0 = core.select_prefix_affinity(hot, 24_000, &opt);
        let home = d0.slot;
        core.slot_metrics(home).active_reqs.store(30, Ordering::Relaxed);

        // Overflow creates 1 warm shadow on old pool (slots 0..4)
        let d1 = core.select_prefix_affinity(hot, 24_000, &opt);
        assert_eq!(d1.path, RoutePath::CascadeBackupHit);
        let old_shadow = d1.slot;
        assert!(old_shadow < 4 && old_shadow != home);

        // Phase B: HPA scale-out adds slots 4..8 (active_reqs=0, admitted_tokens=0);
        // pool_shadow_cap expands 1 -> 3 so depth expands 1 -> 2 (valid_shadow_cnt=1 < depth=2).
        // Old warm shadow has active_reqs=7 (still <= 0+8 backup_max_slack), yet fresh slot 4..7
        // MUST be seeded first to absorb hot traffic immediately!
        for s in 4..8u16 {
            core.activate_slot(s);
        }
        let d2 = core.select_prefix_affinity(hot, 24_000, &opt);
        assert_eq!(d2.path, RoutePath::FreshPodHit);
        assert!(d2.slot >= 4 && d2.slot < 8);
        assert_eq!(core.fresh_pod_hits(), 1);

        // Once 2 shadows exist (valid_shadow_cnt == depth == 2), subsequent overflow immediately
        // reuses the newly seeded warm shadow on 4..7 as WarmShadowHit!
        let seeded = d2.slot;
        let d3 = core.select_prefix_affinity(hot, 24_000, &opt);
        assert_eq!(d3.path, RoutePath::WarmShadowHit);
        assert_eq!(d3.slot, seeded);
    }

    #[test]
    fn test_v214_cost_anchored_prefill_short_long_and_burst() {
        let core = SrBringCore::new();
        for s in 0..4u16 {
            core.activate_slot(s);
        }
        // Regime 1: Short chat (cold=512, delta_home=384) -> spreads automatically after 1 req
        let short_opt = SelectOptions {
            balanced: true,
            cost_anchored_prefill: true,
            cold_est_tokens: 512,
            backup_depth: 1,
            ..Default::default()
        };
        let p_short = splitmix64(101);
        let s0 = core.select_prefix_affinity(p_short, 384, &short_opt);
        assert_eq!(s0.path, RoutePath::HomeHit);
        assert_eq!(s0.admitted_tokens, 384);
        // 2nd concurrent short req: home_cost = 384+384 = 768 > cold_cost = 512 -> spreads!
        let s1 = core.select_prefix_affinity(p_short, 384, &short_opt);
        assert_ne!(s1.slot, s0.slot);
        assert_eq!(s1.path, RoutePath::CascadeBackupHit);

        // Regime 2: Secondary Zipf/Agent hotspot with high KV hit (warm=400 << cold=8000)
        // must STILL overflow once home_reqs - min_alt_reqs >= max_slack instead of piling 20 reqs!
        let core2 = SrBringCore::new();
        for s in 0..4u16 {
            core2.activate_slot(s);
        }
        let cap_opt = SelectOptions {
            balanced: true,
            cost_anchored_prefill: true,
            cold_est_tokens: 8000,
            max_slack: 3,
            backup_depth: 2,
            ..Default::default()
        };
        let p_hot2 = splitmix64(202);
        let h0 = core2.select_prefix_affinity(p_hot2, 400, &cap_opt);
        let h1 = core2.select_prefix_affinity(p_hot2, 400, &cap_opt);
        let h2 = core2.select_prefix_affinity(p_hot2, 400, &cap_opt);
        assert_eq!(h0.slot, h1.slot);
        assert_eq!(h1.slot, h2.slot);
        // 4th concurrent req sees home_req(3) - min_alt_req(0) >= max_slack(3) -> overflows to idle slot!
        let h3 = core2.select_prefix_affinity(p_hot2, 400, &cap_opt);
        assert_ne!(h3.slot, h0.slot);
        assert_eq!(h3.path, RoutePath::CascadeBackupHit);
        assert_eq!(s1.admitted_tokens, 512);
        core.release_inflight(s0.slot, s0.admitted_tokens);
        core.release_inflight(s1.slot, s1.admitted_tokens);

        // Regime 2: Long RAG (cold=25_000, delta_home=1_500) -> sticks to Home for 16 queued warm reqs!
        let rag_opt = SelectOptions {
            balanced: true,
            cost_anchored_prefill: true,
            cold_est_tokens: 25_000,
            backup_depth: 1,
            ..Default::default()
        };
        let p_rag = splitmix64(202);
        let r0 = core.select_prefix_affinity(p_rag, 1_500, &rag_opt);
        let rag_home = r0.slot;
        for _ in 1..16 {
            let r = core.select_prefix_affinity(p_rag, 1_500, &rag_opt);
            assert_eq!(r.slot, rag_home);
            assert_eq!(r.path, RoutePath::HomeHit);
        }
        // Regime 3: Burst (17th concurrent 25K req: home_cost = 16*1500+1500 = 25_500 > 25_000) ->
        // spills ONCE to a fixed Sticky-2C shadow with full cold_est_tokens=25_000!
        let burst = core.select_prefix_affinity(p_rag, 1_500, &rag_opt);
        assert_ne!(burst.slot, rag_home);
        assert_eq!(burst.path, RoutePath::CascadeBackupHit);
        assert_eq!(burst.admitted_tokens, 25_000);
        let shadow = burst.slot;
        // Once shadow finishes initial cold prefill (active_tokens=0), next req reuses shadow as WarmShadowHit!
        core.release_inflight(shadow, burst.admitted_tokens);
        let balanced = core.select_prefix_affinity(p_rag, 1_500, &rag_opt);
        assert_eq!(balanced.slot, shadow);
        assert_eq!(balanced.path, RoutePath::WarmShadowHit);
        assert_eq!(balanced.admitted_tokens, 1_500);
    }

    #[test]
    fn test_v214_lane_mask_isolates_short_and_long_slots() {
        let core = SrBringCore::new();
        for s in 0..4u16 {
            core.activate_slot(s);
        }
        let mut short_mask = SlotMask::empty();
        short_mask.set(0);
        short_mask.set(1);
        short_mask.set(2);
        let mut long_mask = SlotMask::empty();
        long_mask.set(3);

        let short_opt = SelectOptions { balanced: true, allowed_mask: Some(short_mask), ..Default::default() };
        let long_opt = SelectOptions { balanced: true, allowed_mask: Some(long_mask), ..Default::default() };
        for i in 0..16u64 {
            let ds = core.select_prefix_affinity(splitmix64(i + 1), 256, &short_opt);
            assert!(ds.slot < 3, "short lane must never touch reserved long slot 3");
            core.release_inflight(ds.slot, ds.admitted_tokens);
        }
        for i in 0..4u64 {
            let dl = core.select_prefix_affinity(splitmix64(i + 100), 65_536, &long_opt);
            assert_eq!(dl.slot, 3, "long lane must stay pinned to tail slot 3");
            core.release_inflight(dl.slot, dl.admitted_tokens);
        }
    }

    #[test]
    fn test_v214_1_480_uniform_tenants_balanced_and_cold_rebind_r2_hit() {
        let core = SrBringCore::new();
        for s in 0..8u16 {
            core.activate_slot(s);
        }
        let cold_opt = SelectOptions {
            balanced: true,
            cost_anchored_prefill: true,
            cold_est_tokens: 26_000,
            backup_depth: 2,
            ..Default::default()
        };
        let mut r1_slots = [0u16; 480];
        let mut counts = [0usize; 8];
        // Simulate c=32 concurrent wave across 480 unique 26K tenants
        let mut inflight: Vec<(u16, i64)> = Vec::new();
        for i in 0..480usize {
            let h = splitmix64((i as u64 + 1).wrapping_mul(0x9e37_79b9_7f4a_7c15));
            let d = core.select_prefix_affinity(h, 26_000, &cold_opt);
            r1_slots[i] = d.slot;
            counts[d.slot as usize] += 1;
            inflight.push((d.slot, d.admitted_tokens));
            if inflight.len() >= 32 {
                let (s, tok) = inflight.remove(0);
                core.release_inflight(s, tok);
            }
        }
        for (s, tok) in inflight.drain(..) {
            core.release_inflight(s, tok);
        }
        let min_c = *counts.iter().min().unwrap();
        let max_c = *counts.iter().max().unwrap();
        assert!(min_c >= 50 && max_c <= 70, "480 uniform tenants must balance ~60/slot across 8P, got {counts:?}");

        // R2 warm replay: every tenant must hit the EXACT slot that materialized its R1 KV/L2!
        let warm_opt = SelectOptions {
            balanced: true,
            cost_anchored_prefill: true,
            cold_est_tokens: 26_000,
            backup_depth: 2,
            ..Default::default()
        };
        let mut exact_r2_hits = 0usize;
        for i in 0..480usize {
            let h = splitmix64((i as u64 + 1).wrapping_mul(0x9e37_79b9_7f4a_7c15));
            let d = core.select_prefix_affinity(h, 256, &warm_opt);
            if d.slot == r1_slots[i] && d.path == RoutePath::HomeHit {
                exact_r2_hits += 1;
            }
            core.release_inflight(d.slot, d.admitted_tokens);
        }
        assert_eq!(exact_r2_hits, 480, "all 480 tenants must hit their R1 home slot on R2");
    }

    #[test]
    fn test_v215_hot_prefix_fanout_spreads_global_cockpit_prefix_across_all_p() {
        let core = SrBringCore::new();
        for s in 0..5u16 {
            core.activate_slot(s);
        }
        let cockpit_prefix = splitmix64(9_999);
        let opt = SelectOptions {
            balanced: true,
            cost_anchored_prefill: true,
            cold_est_tokens: 4_096,
            hot_prefix_fanout_reqs: 1,
            ..Default::default()
        };
        // Wave 1: 5 concurrent identical 4K cockpit requests -> fan out across ALL 5/5 P cards!
        let mut wave1 = Vec::new();
        let mut seen_slots = std::collections::HashSet::new();
        for _ in 0..5 {
            let d = core.select_prefix_affinity(cockpit_prefix, 48, &opt);
            seen_slots.insert(d.slot);
            wave1.push(d);
        }
        assert_eq!(seen_slots.len(), 5, "all 5 P slots must warm up the global 4K cockpit prefix");
        assert_eq!(core.hot_prefix_fanouts(), 4, "4 non-home P slots should fan out once each");
        for d in wave1 {
            core.release_inflight(d.slot, d.admitted_tokens);
        }

        // Wave 2: 10 concurrent identical cockpit requests -> balanced 2/slot across ALL 5 warm replicas, 0 extra fanouts!
        let mut counts = [0usize; 5];
        let mut wave2 = Vec::new();
        for _ in 0..10 {
            let d = core.select_prefix_affinity(cockpit_prefix, 48, &opt);
            assert!(
                matches!(d.path, RoutePath::HomeHit | RoutePath::WarmShadowHit),
                "once all 5 P slots are warm replicas, every request must be a warm hit, got {:?}",
                d.path
            );
            counts[d.slot as usize] += 1;
            wave2.push(d);
        }
        assert_eq!(counts, [2, 2, 2, 2, 2], "10 concurrent warm cockpit reqs must spread 2/slot across 5P");
        assert_eq!(core.hot_prefix_fanouts(), 4, "no extra cold fanouts once all 5 P slots are warm");
        for d in wave2 {
            core.release_inflight(d.slot, d.admitted_tokens);
        }

        // Single-stream low load (conc=1) stays pinned to Home with zero extra fanout!
        for _ in 0..5 {
            let d = core.select_prefix_affinity(cockpit_prefix, 48, &opt);
            assert!(matches!(d.path, RoutePath::HomeHit | RoutePath::WarmShadowHit));
            core.release_inflight(d.slot, d.admitted_tokens);
        }
        assert_eq!(core.hot_prefix_fanouts(), 4);
    }

    #[test]
    fn test_v216_decode_hot_prefix_fanout_breaks_single_d_pinning() {
        let core = SrBringCore::new();
        for s in 0..6u16 {
            core.activate_slot(s);
        }
        let cockpit_prefix = splitmix64(42_424);
        // Exact D-side SelectOptions (cost_anchored_prefill=false, hot_prefix_fanout_reqs=1)
        let d_opt = SelectOptions {
            max_slack: 16,
            balanced: true,
            cost_anchored_prefill: false,
            cold_est_tokens: 4_096,
            hot_prefix_fanout_reqs: 1,
            ..Default::default()
        };
        let mut counts = [0usize; 6];
        let mut inflight = Vec::new();
        for _ in 0..12 {
            let d = core.select_prefix_affinity(cockpit_prefix, 4_096, &d_opt);
            counts[d.slot as usize] += 1;
            inflight.push(d);
        }
        assert_eq!(counts, [2, 2, 2, 2, 2, 2], "12 concurrent shared-prefix reqs must spread 2/slot across 6D");
        assert_eq!(core.hot_prefix_fanouts(), 5, "5 non-home D slots must fan out once each");
        for d in inflight {
            core.release_inflight(d.slot, d.admitted_tokens);
        }
    }

    #[test]
    fn test_online_concentration_gate_arms_and_disarms() {
        let core = SrBringCore::new();
        // Diverse 16-prefix traffic (6.25% each) must never arm at 0.40.
        for i in 0..32u64 {
            assert!(!core.observe_prefix_concentration(splitmix64(i % 16), 0.40, 0.25));
        }
        // Single dominant hot prefix (>40% of 64-req window) must arm and return true for hot key only.
        let hot = splitmix64(99_999);
        let mut armed = false;
        for _ in 0..30 {
            if core.observe_prefix_concentration(hot, 0.40, 0.25) {
                armed = true;
            }
        }
        assert!(armed, "dominant prefix >40% must arm online concentration auto-fanout");
        assert!(!core.observe_prefix_concentration(splitmix64(12_345), 0.40, 0.25));
        // Return to diverse traffic -> must disarm below 0.25.
        for i in 0..64u64 {
            let _ = core.observe_prefix_concentration(splitmix64(100 + i), 0.40, 0.25);
        }
        assert!(!core.observe_prefix_concentration(hot, 0.40, 0.25));
    }
}
