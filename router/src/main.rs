// SPDX-License-Identifier: Apache-2.0
#![forbid(unsafe_code)]
#![recursion_limit = "256"]
//! High-performance async Rust State-Asymmetric PD Disaggregation Router (`rsi-pd-router`).
//!
//! Powered by `tokio` + `axum` + `reqwest` + `parking_lot` + `sr_bring::SrBringCore`:
//! - 10,000+ concurrent SSE streams with zero thread-per-connection explosion
//! - 100% compile-time memory & race safety (`#![forbid(unsafe_code)]`, `Arc<BackendNode>`)
//! - Drop-in CLI & HTTP compatibility with `repro_sr_bring_matrix.py`, `warmup-gate`, and K8s HPA

mod capacity;
mod prefix_ledger;
mod sr_bring;

use axum::body::Body;
use axum::extract::{DefaultBodyLimit, Query, State};
use axum::http::{header, HeaderMap, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use bytes::Bytes;
use capacity::{now_epoch_s, CapacityTracker, DrainForecastInput, ExpectCapacityReq};
use clap::Parser;
use futures_util::StreamExt;
use parking_lot::RwLock;
use prefix_ledger::{
    compute_chunk_hashes, encode_weighted_prefix_bytes, ChunkPrefixLedger, DEFAULT_MEDIA_URL_WEIGHT_BYTES,
};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use sr_bring::{fnv1a_splitmix64, SelectOptions, SlotLifecycle, SlotMask, SrBringCore, INVALID_SLOT, MAX_SLOTS, NUM_SHARDS};
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};
use tokio::sync::{mpsc, Semaphore};
use tokio_stream::wrappers::ReceiverStream;

#[derive(Parser, Debug, Clone)]
#[command(name = "rsi-pd-router", about = "Async Rust State-Asymmetric SR-BRing PD Router")]
struct Args {
    #[arg(long, default_value = "127.0.0.1")]
    host: String,
    #[arg(long, default_value_t = 18510)]
    port: u16,
    #[arg(long, num_args = 1..)]
    prefiller_hosts: Vec<String>,
    #[arg(long, num_args = 1..)]
    prefiller_ports: Vec<String>,
    #[arg(long, num_args = 1..)]
    decoder_hosts: Vec<String>,
    #[arg(long, num_args = 1..)]
    decoder_ports: Vec<String>,
    #[arg(long, default_value = "")]
    prefillers: String,
    #[arg(long, default_value = "")]
    decoders: String,
    #[arg(long, default_value = "least_tokens")]
    routing_policy: String,
    #[arg(long, default_value_t = 4096)]
    prefix_hash_bytes: usize,
    #[arg(long, default_value_t = 16, allow_hyphen_values = true)]
    affinity_max_slack: i64,
    #[arg(long, allow_hyphen_values = true)]
    prefill_affinity_max_slack: Option<i64>,
    #[arg(long, allow_hyphen_values = true)]
    decode_affinity_max_slack: Option<i64>,
    #[arg(long, default_value_t = -1.0, allow_hyphen_values = true)]
    decode_slack_ratio: f64,
    #[arg(long, default_value_t = 64)]
    decode_max_num_seqs: i64,
    #[arg(long, default_value_t = false)]
    enable_adaptive_decode_slack: bool,
    #[arg(long, default_value_t = -1.0, allow_hyphen_values = true)]
    decode_tpot_slo_ms: f64,
    #[arg(long, default_value_t = 0)]
    prefill_backup_depth: usize,
    #[arg(long, default_value_t = -1, allow_hyphen_values = true)]
    prefill_backup_max_slack: i64,
    #[arg(long, default_value_t = 1_000_000)]
    prefill_shadow_turnover_tokens: i64,
    #[arg(long, default_value_t = 0)]
    prefill_fresh_pod_tokens: i64,
    #[arg(long, default_value_t = 1.0)]
    p_warm_token_discount: f64,
    #[arg(long, default_value_t = false)]
    enable_dual_ledger_prefix: bool,
    #[arg(long, default_value_t = false)]
    enable_adaptive_prefill_cost: bool,
    #[arg(long, default_value_t = 2048)]
    p_chunk_prefix_bytes: usize,
    #[arg(long, default_value_t = 0)]
    max_model_len: usize,
    #[arg(long, default_value_t = 64)]
    max_body_mb: usize,
    #[arg(long, default_value_t = 0)]
    long_request_token_threshold: i64,
    #[arg(long, default_value_t = 0)]
    long_request_max_inflight: usize,
    #[arg(long, default_value_t = 0)]
    long_request_p_slots: usize,
    #[arg(long, default_value_t = 0)]
    decode_backup_depth: usize,
    #[arg(long, default_value_t = -1, allow_hyphen_values = true)]
    decode_backup_max_slack: i64,
    #[arg(long, default_value_t = -1.0, allow_hyphen_values = true)]
    decode_backup_slack_ratio: f64,
    #[arg(long, default_value_t = 1_000_000)]
    decode_shadow_turnover_tokens: i64,
    #[arg(long, default_value_t = 0)]
    decode_fresh_pod_tokens: i64,
    #[arg(long, default_value_t = false)]
    strip_d_messages: bool,
    #[arg(long, default_value_t = false)]
    emit_p_first_token: bool,
    #[arg(long, default_value_t = false)]
    reuse_prefilled_tokens: bool,
    #[arg(long, default_value_t = false)]
    no_timing_log: bool,
}

#[derive(Clone)]
struct ResolvedConfig {
    routing_policy: String,
    prefix_hash_bytes: usize,
    affinity_max_slack: i64,
    p_affinity_max_slack: i64,
    p_backup_depth: usize,
    p_backup_max_slack: i64,
    p_shadow_turnover_tokens: i64,
    p_fresh_pod_tokens: i64,
    p_warm_token_discount: f64,
    p_dual_ledger_prefix: bool,
    p_cost_anchored: bool,
    p_chunk_prefix_bytes: usize,
    max_model_len: usize,
    max_body_bytes: usize,
    long_request_token_threshold: i64,
    long_request_max_inflight: usize,
    long_request_p_slots: usize,
    d_affinity_max_slack: i64,
    d_slack_ratio: f64,
    d_max_num_seqs: i64,
    d_adaptive_slack: bool,
    d_tpot_slo_ms: f64,
    d_backup_depth: usize,
    d_backup_max_slack: i64,
    d_backup_slack_ratio: f64,
    d_shadow_turnover_tokens: i64,
    d_fresh_pod_tokens: i64,
    strip_d_messages: bool,
    emit_p_first_token: bool,
    reuse_prefilled_tokens: bool,
    timing_log: bool,
}

struct BackendNode {
    host: String,
    port: u16,
    base_url: String,
    slot_id: u16,
    epoch: u32,
}

struct BackendPool {
    core: SrBringCore,
    slots: RwLock<Vec<Option<Arc<BackendNode>>>>,
}

struct InflightGuard {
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
    fn new(endpoints: &[(String, u16)]) -> Self {
        let pool = Self {
            core: SrBringCore::new(),
            slots: RwLock::new((0..MAX_SLOTS).map(|_| None).collect()),
        };
        for (h, p) in endpoints {
            pool.add_backend(h.clone(), *p);
        }
        pool
    }

    fn add_backend(&self, host: String, port: u16) -> Option<(u16, u32)> {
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

    fn drain_backend(&self, host: &str, port: u16) -> Option<u16> {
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

    fn remove_backend(&self, host: &str, port: u16) -> Option<(u16, u32)> {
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

    fn invalidate_backend(&self, host: &str, port: u16) -> Option<(u16, u32)> {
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

    fn invalidate_all_backends(&self) -> usize {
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

    fn primary(&self) -> Option<Arc<BackendNode>> {
        self.slots.read().iter().flatten().next().cloned()
    }

    fn live_nodes(&self) -> Vec<Arc<BackendNode>> {
        self.slots.read().iter().flatten().cloned().collect()
    }

    fn live_and_draining_counts(&self) -> (usize, usize) {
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

    fn has_capacity_for(&self, host: &str, port: u16) -> bool {
        let slots = self.slots.read();
        slots.iter().any(|entry| match entry {
            Some(n) => n.host == host && n.port == port,
            None => true,
        })
    }

    fn slot_state(&self, host: &str, port: u16) -> Option<(u16, SlotLifecycle, i64)> {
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

    fn lookup_matching(&self, slot: u16, expected_epoch: u32) -> Option<Arc<BackendNode>> {
        let slots = self.slots.read();
        let node = slots.get(slot as usize)?.as_ref()?;
        (node.epoch == expected_epoch).then(|| Arc::clone(node))
    }

    fn select_least_tokens(self: &Arc<Self>, est_tokens: i64, kv_tokens: i64) -> Option<(Arc<BackendNode>, InflightGuard)> {
        for _ in 0..3 {
            let dec = self.core.select_least_tokens(est_tokens);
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

    fn select_prefix_affinity(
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

    fn stats_value(&self, base_slack: i64, adaptive: bool, max_seqs: i64, tpot_slo_ms: f64) -> Value {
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
struct ElasticTelemetry {
    add_calls: AtomicU64,
    drain_calls: AtomicU64,
    remove_calls: AtomicU64,
    rebind_ok: AtomicU64,
    rebind_rejected: AtomicU64,
    invalidate_calls: AtomicU64,
    last_mutation_epoch_s: AtomicU64,
}

impl ElasticTelemetry {
    fn touch(&self) {
        self.last_mutation_epoch_s.store(now_epoch_s(), Ordering::Relaxed);
    }
}

struct AppState {
    cfg: ResolvedConfig,
    p_pool: Arc<BackendPool>,
    d_pool: Arc<BackendPool>,
    p_ledger: Arc<ChunkPrefixLedger>,
    capacity: CapacityTracker,
    elastic: ElasticTelemetry,
    long_lane_sem: Option<Arc<Semaphore>>,
    long_lane_inflight: Arc<AtomicUsize>,
    long_lane_routed: AtomicU64,
    context_rejected_400: AtomicU64,
    client: reqwest::Client,
    req_seq: AtomicU64,
}

#[derive(Deserialize)]
struct DrainForecastQuery {
    #[serde(default = "default_boot_time_ms")]
    boot_time_ms: f64,
    #[serde(default = "default_avg_rem_tok")]
    avg_remaining_tokens: f64,
}
fn default_boot_time_ms() -> f64 { 300_000.0 }
fn default_avg_rem_tok() -> f64 { 256.0 }

#[derive(Deserialize)]
struct InstanceReq {
    role: String,
    host: String,
    port: u16,
}

#[derive(Deserialize)]
struct RebindRoleReq {
    from_role: String,
    to_role: String,
    host: String,
    port: u16,
    #[serde(default)]
    allow_undrained: bool,
}

#[derive(Serialize)]
struct HealthResp {
    status: &'static str,
    engine: &'static str,
}

async fn healthcheck() -> Json<HealthResp> {
    Json(HealthResp { status: "ok", engine: "rust-tokio-sr-bring" })
}

async fn get_stats(State(st): State<Arc<AppState>>) -> Json<Value> {
    let c = &st.cfg;
    let (holds, announced_concurrency) = st.capacity.active_summary_at(now_epoch_s());
    let (p_live, p_draining) = st.p_pool.live_and_draining_counts();
    let (d_live, d_draining) = st.d_pool.live_and_draining_counts();
    Json(json!({
        "engine": "rust-tokio-sr-bring",
        "router_version": "v2.14.2",
        "scheduler": c.routing_policy,
        "p_cost_anchored": c.p_cost_anchored,
        "max_model_len": c.max_model_len,
        "max_body_bytes": c.max_body_bytes,
        "long_lane": {
            "token_threshold": c.long_request_token_threshold,
            "max_inflight": c.long_request_max_inflight,
            "reserved_p_slots": c.long_request_p_slots,
            "active_inflight": st.long_lane_inflight.load(Ordering::Relaxed),
            "routed_total": st.long_lane_routed.load(Ordering::Relaxed),
            "context_rejected_400": st.context_rejected_400.load(Ordering::Relaxed),
        },
        "p_dual_ledger": {
            "enabled": c.p_dual_ledger_prefix,
            "chunk_bytes": c.p_chunk_prefix_bytes,
            "est_total_tokens": st.p_ledger.est_total_tokens_sum.load(Ordering::Relaxed),
            "est_matched_tokens": st.p_ledger.est_matched_tokens_sum.load(Ordering::Relaxed),
            "engine_prompt_tokens": st.p_ledger.engine_prompt_tokens_sum.load(Ordering::Relaxed),
            "engine_cached_tokens": st.p_ledger.engine_cached_tokens_sum.load(Ordering::Relaxed),
            "phantom_hit_corrections": st.p_ledger.phantom_hit_corrections.load(Ordering::Relaxed),
        },
        "active_capacity_holds": holds.len(),
        "announced_concurrency": announced_concurrency,
        "elastic_lifecycle": {
            "router_version": "v2.13",
            "add_calls": st.elastic.add_calls.load(Ordering::Relaxed),
            "drain_calls": st.elastic.drain_calls.load(Ordering::Relaxed),
            "remove_calls": st.elastic.remove_calls.load(Ordering::Relaxed),
            "rebind_ok": st.elastic.rebind_ok.load(Ordering::Relaxed),
            "rebind_rejected": st.elastic.rebind_rejected.load(Ordering::Relaxed),
            "invalidate_calls": st.elastic.invalidate_calls.load(Ordering::Relaxed),
            "last_mutation_epoch_s": st.elastic.last_mutation_epoch_s.load(Ordering::Relaxed),
            "active_p_live": p_live,
            "active_p_draining": p_draining,
            "active_d_live": d_live,
            "active_d_draining": d_draining,
        },
        "prefix_hash_bytes": c.prefix_hash_bytes,
        "affinity_max_slack": c.affinity_max_slack,
        "p_affinity_max_slack": c.p_affinity_max_slack,
        "d_affinity_max_slack": c.d_affinity_max_slack,
        "d_slack_ratio": c.d_slack_ratio,
        "d_max_num_seqs": c.d_max_num_seqs,
        "d_adaptive_slack": c.d_adaptive_slack,
        "d_tpot_slo_ms": c.d_tpot_slo_ms,
        "d_backup_depth": c.d_backup_depth,
        "d_backup_max_slack": c.d_backup_max_slack,
        "d_backup_slack_ratio": c.d_backup_slack_ratio,
        "max_slots": MAX_SLOTS,
        "shards": NUM_SHARDS,
        "p_affinity_hits": st.p_pool.core.affinity_hits(),
        "p_affinity_overflows": st.p_pool.core.affinity_overflows(),
        "p_warm_shadow_hits": st.p_pool.core.warm_shadow_hits(),
        "p_fresh_pod_hits": st.p_pool.core.fresh_pod_hits(),
        "p_cascade_hits": st.p_pool.core.cascade_hits(),
        "p_emergency_spills": st.p_pool.core.emergency_spills(),
        "p_backup_depth": c.p_backup_depth,
        "p_backup_max_slack": c.p_backup_max_slack,
        "p_fresh_pod_tokens": c.p_fresh_pod_tokens,
        "d_affinity_hits": st.d_pool.core.affinity_hits(),
        "d_affinity_overflows": st.d_pool.core.affinity_overflows(),
        "d_warm_shadow_hits": st.d_pool.core.warm_shadow_hits(),
        "d_fresh_pod_hits": st.d_pool.core.fresh_pod_hits(),
        "d_cascade_hits": st.d_pool.core.cascade_hits(),
        "d_emergency_spills": st.d_pool.core.emergency_spills(),
        "d_eligible_fastpath_hits": st.d_pool.core.eligible_fastpath_hits(),
        "d_eligible_refreshes": st.d_pool.core.eligible_refreshes(),
        "prefillers": st.p_pool.stats_value(c.p_affinity_max_slack, false, 64, -1.0),
        "decoders": st.d_pool.stats_value(c.d_affinity_max_slack, c.d_adaptive_slack, c.d_max_num_seqs, c.d_tpot_slo_ms),
    }))
}
async fn capacity_expect(
    State(st): State<Arc<AppState>>,
    Json(req): Json<ExpectCapacityReq>,
) -> impl IntoResponse {
    let (hold, total_announced, active_holds) = st.capacity.announce_at(req, now_epoch_s());
    (
        StatusCode::OK,
        Json(json!({
            "status": "accepted",
            "hold": hold,
            "announced_concurrency": total_announced,
            "active_holds": active_holds,
        })),
    )
}

async fn capacity_drain_forecast(
    State(st): State<Arc<AppState>>,
    Query(q): Query<DrainForecastQuery>,
) -> Json<Value> {
    let p_all = st.p_pool.live_nodes();
    let d_all = st.d_pool.live_nodes();
    let (p_live, _) = st.p_pool.live_and_draining_counts();
    let (d_live, _) = st.d_pool.live_and_draining_counts();
    let p_active_reqs: i64 = p_all
        .iter()
        .map(|n| st.p_pool.core.slot_metrics(n.slot_id).active_reqs.load(Ordering::Relaxed))
        .sum();
    let mut d_active_reqs: i64 = 0;
    let mut tpot_sum = 0.0;
    let mut tpot_cnt = 0usize;
    for n in &d_all {
        let m = st.d_pool.core.slot_metrics(n.slot_id);
        d_active_reqs += m.active_reqs.load(Ordering::Relaxed);
        let tp = m.ewma_tpot_ms();
        if tp > 0.0 {
            tpot_sum += tp;
            tpot_cnt += 1;
        }
    }
    let inp = DrainForecastInput {
        active_p_pods: p_live,
        active_d_pods: d_live,
        p_active_reqs,
        d_active_reqs,
        d_ewma_tpot_ms: if tpot_cnt > 0 { tpot_sum / tpot_cnt as f64 } else { 25.0 },
        max_seqs_per_d: st.cfg.d_max_num_seqs,
        avg_remaining_tokens: q.avg_remaining_tokens,
        boot_time_ms: q.boot_time_ms,
    };
    Json(json!(st.capacity.forecast_at(&inp, now_epoch_s())))
}

fn pool_for_role<'a>(st: &'a AppState, role: &str) -> Option<&'a Arc<BackendPool>> {
    match role {
        "prefill" => Some(&st.p_pool),
        "decode" => Some(&st.d_pool),
        _ => None,
    }
}

fn rebind_backend_role(st: &AppState, req: &RebindRoleReq) -> (StatusCode, Value) {
    if req.from_role == req.to_role {
        return (StatusCode::BAD_REQUEST, json!({"error": "from_role_equals_to_role"}));
    }
    let (Some(from_pool), Some(to_pool)) = (pool_for_role(st, &req.from_role), pool_for_role(st, &req.to_role)) else {
        return (StatusCode::BAD_REQUEST, json!({"error": "invalid role"}));
    };
    let Some((_, state, active_reqs)) = from_pool.slot_state(&req.host, req.port) else {
        return (StatusCode::NOT_FOUND, json!({"error": "instance_not_found"}));
    };
    if !req.allow_undrained && (state != SlotLifecycle::Draining || active_reqs > 0) {
        st.elastic.rebind_rejected.fetch_add(1, Ordering::Relaxed);
        return (
            StatusCode::CONFLICT,
            json!({
                "error": "instance_not_drained",
                "from_role": req.from_role,
                "state": state.as_str(),
                "active_reqs": active_reqs,
            }),
        );
    }
    if !to_pool.has_capacity_for(&req.host, req.port) {
        st.elastic.rebind_rejected.fetch_add(1, Ordering::Relaxed);
        return (StatusCode::INSUFFICIENT_STORAGE, json!({"error": "target_slot_table_full"}));
    }
    let Some((old_sid, old_ep)) = from_pool.remove_backend(&req.host, req.port) else {
        return (StatusCode::NOT_FOUND, json!({"error": "instance_not_found"}));
    };
    let Some((new_sid, new_ep)) = to_pool.add_backend(req.host.clone(), req.port) else {
        let _ = from_pool.add_backend(req.host.clone(), req.port);
        return (StatusCode::INSUFFICIENT_STORAGE, json!({"error": "target_slot_table_full"}));
    };
    st.elastic.rebind_ok.fetch_add(1, Ordering::Relaxed);
    st.elastic.touch();
    (
        StatusCode::OK,
        json!({
            "status": "rebound",
            "from_role": req.from_role,
            "to_role": req.to_role,
            "host": req.host,
            "port": req.port,
            "old_slot_id": old_sid,
            "old_slot_epoch": old_ep,
            "new_slot_id": new_sid,
            "new_slot_epoch": new_ep,
        }),
    )
}

async fn instance_add(State(st): State<Arc<AppState>>, Json(req): Json<InstanceReq>) -> impl IntoResponse {
    let Some(pool) = pool_for_role(&st, &req.role) else {
        return (StatusCode::BAD_REQUEST, Json(json!({"error": "invalid role"})));
    };
    match pool.add_backend(req.host, req.port) {
        Some((sid, ep)) => {
            st.elastic.add_calls.fetch_add(1, Ordering::Relaxed);
            st.elastic.touch();
            (StatusCode::OK, Json(json!({"status": "added", "role": req.role, "slot_id": sid, "slot_epoch": ep})))
        }
        None => (StatusCode::INSUFFICIENT_STORAGE, Json(json!({"error": "slot_table_full"}))),
    }
}

async fn instance_drain(State(st): State<Arc<AppState>>, Json(req): Json<InstanceReq>) -> impl IntoResponse {
    let Some(pool) = pool_for_role(&st, &req.role) else {
        return (StatusCode::BAD_REQUEST, Json(json!({"error": "invalid role"})));
    };
    match pool.drain_backend(&req.host, req.port) {
        Some(sid) => {
            st.elastic.drain_calls.fetch_add(1, Ordering::Relaxed);
            st.elastic.touch();
            (StatusCode::OK, Json(json!({"status": "draining", "role": req.role, "slot_id": sid})))
        }
        None => (StatusCode::NOT_FOUND, Json(json!({"error": "instance_not_found"}))),
    }
}

async fn instance_remove(State(st): State<Arc<AppState>>, Json(req): Json<InstanceReq>) -> impl IntoResponse {
    let Some(pool) = pool_for_role(&st, &req.role) else {
        return (StatusCode::BAD_REQUEST, Json(json!({"error": "invalid role"})));
    };
    match pool.remove_backend(&req.host, req.port) {
        Some((sid, ep)) => {
            st.elastic.remove_calls.fetch_add(1, Ordering::Relaxed);
            st.elastic.touch();
            (
                StatusCode::OK,
                Json(json!({"status": "removed", "role": req.role, "slot_id": sid, "new_slot_epoch": ep})),
            )
        }
        None => (StatusCode::NOT_FOUND, Json(json!({"error": "instance_not_found"}))),
    }
}

async fn instance_rebind_role(State(st): State<Arc<AppState>>, Json(req): Json<RebindRoleReq>) -> impl IntoResponse {
    let (status, body) = rebind_backend_role(&st, &req);
    (status, Json(body))
}

async fn instance_invalidate(State(st): State<Arc<AppState>>, Json(req): Json<InstanceReq>) -> impl IntoResponse {
    let Some(pool) = pool_for_role(&st, &req.role) else {
        return (StatusCode::BAD_REQUEST, Json(json!({"error": "invalid role"})));
    };
    match pool.invalidate_backend(&req.host, req.port) {
        Some((sid, ep)) => {
            st.elastic.invalidate_calls.fetch_add(1, Ordering::Relaxed);
            st.elastic.touch();
            (
                StatusCode::OK,
                Json(json!({"status": "invalidated", "role": req.role, "slot_id": sid, "new_slot_epoch": ep})),
            )
        }
        None => (StatusCode::NOT_FOUND, Json(json!({"error": "instance_not_found"}))),
    }
}

async fn get_models(State(st): State<Arc<AppState>>) -> Response {
    let Some(p) = st.p_pool.primary() else {
        return (StatusCode::SERVICE_UNAVAILABLE, Json(json!({"error": "prefill_unavailable"}))).into_response();
    };
    match st.client.get(format!("{}/v1/models", p.base_url)).send().await {
        Ok(resp) => {
            let status = StatusCode::from_u16(resp.status().as_u16()).unwrap_or(StatusCode::OK);
            let bytes = resp.bytes().await.unwrap_or_default();
            (status, [(header::CONTENT_TYPE, "application/json")], bytes).into_response()
        }
        Err(_) => (StatusCode::BAD_GATEWAY, Json(json!({"error": "prefill_unreachable"}))).into_response(),
    }
}

async fn reset_prefix_cache(State(st): State<Arc<AppState>>) -> impl IntoResponse {
    let mut all_ok = true;
    for node in st.p_pool.live_nodes().into_iter().chain(st.d_pool.live_nodes()) {
        match st.client.post(format!("{}/reset_prefix_cache", node.base_url)).send().await {
            Ok(r) if r.status().is_success() => {}
            _ => all_ok = false,
        }
    }
    if all_ok {
        let p_inv = st.p_pool.invalidate_all_backends();
        let d_inv = st.d_pool.invalidate_all_backends();
        st.elastic.invalidate_calls.fetch_add((p_inv + d_inv) as u64, Ordering::Relaxed);
        st.elastic.touch();
        (StatusCode::OK, Json(json!({"invalidated_p": p_inv, "invalidated_d": d_inv})))
    } else {
        (StatusCode::INTERNAL_SERVER_ERROR, Json(json!({"error": "reset_failed"})))
    }
}

fn extract_prefix_hash_from_bytes(weighted: &[u8], max_bytes: usize) -> Option<u64> {
    if weighted.is_empty() {
        return None;
    }
    let slice = &weighted[..weighted.len().min(max_bytes)];
    Some(fnv1a_splitmix64(slice))
}

fn build_sse_chunk_from_prefill(p_json: &Value) -> Option<Bytes> {
    let choice0 = p_json.get("choices")?.get(0)?;
    let msg = choice0.get("message")?;
    let mut delta = serde_json::Map::new();
    delta.insert("role".into(), Value::String("assistant".into()));
    let mut has_any = false;
    for k in ["content", "reasoning_content", "reasoning"] {
        if let Some(v) = msg.get(k).and_then(|x| x.as_str()) {
            if !v.is_empty() {
                delta.insert(k.into(), Value::String(v.to_owned()));
                has_any = true;
            }
        }
    }
    if let Some(tc_arr) = msg.get("tool_calls").and_then(|x| x.as_array()) {
        if !tc_arr.is_empty() {
            let indexed: Vec<Value> = tc_arr
                .iter()
                .enumerate()
                .map(|(idx, item)| {
                    let mut m = item.as_object().cloned().unwrap_or_default();
                    m.entry("index".to_string()).or_insert_with(|| json!(idx));
                    Value::Object(m)
                })
                .collect();
            delta.insert("tool_calls".into(), Value::Array(indexed));
            has_any = true;
        }
    }
    if !has_any {
        return None;
    }
    let chunk = json!({
        "id": p_json.get("id").cloned().unwrap_or_else(|| json!("chatcmpl-p0")),
        "object": "chat.completion.chunk",
        "created": p_json.get("created").cloned().unwrap_or_else(|| json!(0)),
        "model": p_json.get("model").cloned().unwrap_or_else(|| json!("")),
        "choices": [{"index": 0, "delta": Value::Object(delta), "finish_reason": Value::Null}],
    });
    let s = format!("data: {}\n\n", serde_json::to_string(&chunk).ok()?);
    Some(Bytes::from(s))
}
fn count_text_tokens_conservative(s: &str) -> i64 {
    // Calibrated against Qwen3/Qwen4 BPE (~1.5 CJK chars/tok, ~4.5 ASCII bytes/tok)
    // so 26K multi-tenant prompts are never misclassified as >=32K long-lane giants.
    let mut cjk = 0i64;
    let mut ascii_bytes = 0i64;
    for ch in s.chars() {
        if ('\u{4E00}'..='\u{9FFF}').contains(&ch) || ('\u{3400}'..='\u{4DBF}').contains(&ch) {
            cjk += 1;
        } else {
            ascii_bytes += ch.len_utf8() as i64;
        }
    }
    ((cjk * 2) / 3) + ((ascii_bytes * 2) / 9)
}

fn estimate_prompt_tokens_excluding_media(obj: &serde_json::Map<String, Value>) -> i64 {
    let mut total = 0i64;
    if let Some(p) = obj.get("prompt").and_then(|v| v.as_str()) {
        total += count_text_tokens_conservative(p);
    }
    if let Some(msgs) = obj.get("messages").and_then(|v| v.as_array()) {
        for m in msgs {
            match m.get("content") {
                Some(Value::String(s)) => total += count_text_tokens_conservative(s),
                Some(Value::Array(parts)) => {
                    for part in parts {
                        if let Some(t) = part.get("text").and_then(|v| v.as_str()) {
                            total += count_text_tokens_conservative(t);
                        } else if part.get("image_url").is_some() {
                            // Conservative visual token allowance per image (avoids counting raw base64 bytes).
                            total += 1024;
                        }
                    }
                }
                _ => {}
            }
        }
    }
    if let Some(tools) = obj.get("tools") {
        if let Ok(s) = serde_json::to_string(tools) {
            total += ((s.len() as i64) * 2) / 9;
        }
    }
    total.max(1)
}

struct LongLaneInflightGuard {
    counter: Arc<AtomicUsize>,
}

impl Drop for LongLaneInflightGuard {
    fn drop(&mut self) {
        self.counter.fetch_sub(1, Ordering::Relaxed);
    }
}

fn compute_p_lane_mask(
    live: SlotMask,
    reserved_long_slots: usize,
    is_long: bool,
    long_lane_active: usize,
) -> Option<SlotMask> {
    if reserved_long_slots == 0 {
        return None;
    }
    // Zero-strand dynamic lane: when NO giant request is active on the long lane,
    // normal/short requests utilize 100% of live P cards instead of stranding reserved slots.
    if !is_long && long_lane_active == 0 {
        return None;
    }
    let mut live_ids = Vec::new();
    live.for_each_set(|s| live_ids.push(s));
    if live_ids.len() <= reserved_long_slots {
        return None;
    }
    let split = live_ids.len() - reserved_long_slots;
    let slice = if is_long { &live_ids[split..] } else { &live_ids[..split] };
    let mut mask = SlotMask::empty();
    for &s in slice {
        mask.set(s);
    }
    Some(mask)
}

async fn handle_chat(State(st): State<Arc<AppState>>, headers: HeaderMap, body: Bytes) -> Response {
    handle_pd_inference(st, "/v1/chat/completions", headers, body).await
}

async fn handle_completions(State(st): State<Arc<AppState>>, headers: HeaderMap, body: Bytes) -> Response {
    handle_pd_inference(st, "/v1/completions", headers, body).await
}

async fn handle_pd_inference(st: Arc<AppState>, route: &'static str, headers: HeaderMap, raw_body: Bytes) -> Response {
    let t_total = Instant::now();
    let req_id = headers
        .get("x-request-id")
        .and_then(|v| v.to_str().ok())
        .map(|s| s.to_owned())
        .unwrap_or_else(|| format!("rsirs-{}", st.req_seq.fetch_add(1, Ordering::Relaxed)));

    let mut orig: Value = match serde_json::from_slice(&raw_body) {
        Ok(v) => v,
        Err(_) => return (StatusCode::BAD_REQUEST, Json(json!({"error": "invalid_json"}))).into_response(),
    };
    let Some(obj) = orig.as_object_mut() else {
        return (StatusCode::BAD_REQUEST, Json(json!({"error": "body_must_be_object"}))).into_response();
    };

    let is_stream = obj.get("stream").and_then(|v| v.as_bool()).unwrap_or(false);
    let est_tokens = estimate_prompt_tokens_excluding_media(obj);
    if st.cfg.max_model_len > 0 && (est_tokens as usize) > st.cfg.max_model_len {
        st.context_rejected_400.fetch_add(1, Ordering::Relaxed);
        return (
            StatusCode::BAD_REQUEST,
            Json(json!({
                "error": {
                    "message": format!(
                        "Estimated prompt tokens ({}) exceeds configured max_model_len ({}). Please compact context.",
                        est_tokens, st.cfg.max_model_len
                    ),
                    "type": "invalid_request_error",
                    "code": "context_length_exceeded"
                }
            })),
        )
            .into_response();
    }
    let is_long_lane = st.cfg.long_request_token_threshold > 0 && est_tokens >= st.cfg.long_request_token_threshold;
    let _long_lane_permit = if is_long_lane {
        st.long_lane_routed.fetch_add(1, Ordering::Relaxed);
        match st.long_lane_sem.as_ref() {
            Some(sem) => match sem.clone().acquire_owned().await {
                Ok(p) => Some(p),
                Err(_) => return (StatusCode::SERVICE_UNAVAILABLE, Json(json!({"error": "long_lane_closed"}))).into_response(),
            },
            None => None,
        }
    } else {
        None
    };
    let _long_lane_guard = if is_long_lane {
        st.long_lane_inflight.fetch_add(1, Ordering::Relaxed);
        Some(LongLaneInflightGuard { counter: Arc::clone(&st.long_lane_inflight) })
    } else {
        None
    };
    let p_lane_mask = if st.cfg.long_request_token_threshold > 0 && st.cfg.long_request_p_slots > 0 {
        compute_p_lane_mask(
            st.p_pool.core.snapshot_live_mask(),
            st.cfg.long_request_p_slots,
            is_long_lane,
            st.long_lane_inflight.load(Ordering::Relaxed),
        )
    } else {
        None
    };
    let policy = st.cfg.routing_policy.as_str();
    let use_p_aff = matches!(policy, "p_affinity" | "dual_affinity" | "p_balanced" | "dual_balanced");
    let use_d_aff = matches!(policy, "dual_affinity" | "dual_balanced");
    let use_balanced = matches!(policy, "p_balanced" | "dual_balanced");
    let weighted_prefix_bytes = if use_p_aff || use_d_aff {
        obj.get("messages")
            .or_else(|| obj.get("prompt"))
            .map(|v| encode_weighted_prefix_bytes(v, DEFAULT_MEDIA_URL_WEIGHT_BYTES))
            .unwrap_or_default()
    } else {
        Vec::new()
    };
    let prefix_hash = extract_prefix_hash_from_bytes(&weighted_prefix_bytes, st.cfg.prefix_hash_bytes);

    // 1. Prefill stage (max_tokens=1 + Mooncake kv_transfer_params)
    let mut p_obj = obj.clone();
    p_obj.remove("max_completion_tokens");
    p_obj.remove("stream_options");
    p_obj.insert("max_tokens".into(), json!(1));
    p_obj.insert("stream".into(), json!(false));
    let mut kvp_req = json!({
        "do_remote_decode": true,
        "do_remote_prefill": false,
        "remote_engine_id": Value::Null,
        "remote_block_ids": Value::Null,
        "remote_host": Value::Null,
        "remote_port": Value::Null
    });
    if st.cfg.reuse_prefilled_tokens {
        kvp_req["reuse_prefilled_tokens"] = json!(true);
    }
    p_obj.insert("kv_transfer_params".into(), kvp_req);

    let (p_chunk_hashes, p_payload_len) = if st.cfg.p_dual_ledger_prefix && use_p_aff {
        let n = weighted_prefix_bytes.len();
        (compute_chunk_hashes(&weighted_prefix_bytes, st.cfg.p_chunk_prefix_bytes), n)
    } else {
        (Vec::new(), 0)
    };
    let (p_est_tokens, p_est_matched_chunks) = if st.cfg.p_dual_ledger_prefix && use_p_aff {
        if let Some((slot, ep)) = prefix_hash.and_then(|h| st.p_pool.core.peek_warm_home(h)) {
            let est = st.p_ledger.estimate_dual_ledger(
                slot,
                ep,
                &p_chunk_hashes,
                st.cfg.p_chunk_prefix_bytes,
                p_payload_len,
                est_tokens,
            );
            (est.delta_compute_tokens, est.matched_chunks)
        } else {
            (est_tokens, 0)
        }
    } else if let (true, Some(h)) = (use_p_aff && st.cfg.p_warm_token_discount < 0.999, prefix_hash) {
        if st.p_pool.core.has_warm_home(h) {
            (((est_tokens as f64) * st.cfg.p_warm_token_discount.clamp(0.1, 1.0)).round().max(1.0) as i64, 0)
        } else {
            (est_tokens, 0)
        }
    } else {
        (est_tokens, 0)
    };
    let p_sel = if let (true, Some(h)) = (use_p_aff, prefix_hash) {
        let p_opt = SelectOptions {
            max_slack: st.cfg.p_affinity_max_slack,
            balanced: use_balanced,
            backup_depth: st.cfg.p_backup_depth,
            backup_max_slack: st.cfg.p_backup_max_slack,
            shadow_turnover_tokens: st.cfg.p_shadow_turnover_tokens,
            fresh_pod_token_threshold: st.cfg.p_fresh_pod_tokens,
            cost_anchored_prefill: st.cfg.p_cost_anchored,
            cold_est_tokens: est_tokens,
            allowed_mask: p_lane_mask,
            ..Default::default()
        };
        st.p_pool.select_prefix_affinity(h, p_est_tokens, est_tokens, &p_opt)
    } else {
        st.p_pool.select_least_tokens(p_est_tokens, est_tokens)
    };
    let Some((p_node, _p_guard)) = p_sel else {
        return (StatusCode::SERVICE_UNAVAILABLE, Json(json!({"error": "no_live_prefill"}))).into_response();
    };

    let p_port = p_node.port;
    let lane_tag = if is_long_lane { "long" } else { "short" };
    let t_p = Instant::now();
    let p_resp = match st
        .client
        .post(format!("{}{}", p_node.base_url, route))
        .header("X-Request-Id", &req_id)
        .json(&Value::Object(p_obj))
        .send()
        .await
    {
        Ok(r) => r,
        Err(_) => {
            if st.cfg.timing_log {
                eprintln!("[RSI_RS_PROXY] id={req_id} p_port={p_port} d_port=0 p_status=502 d_status=0 p_ms={:.2} d_ttft_ms=0.00 total_ms={:.2} strip=false lane={lane_tag} slot={}", t_p.elapsed().as_secs_f64() * 1000.0, t_total.elapsed().as_secs_f64() * 1000.0, p_node.slot_id);
            }
            return (StatusCode::BAD_GATEWAY, Json(json!({"error": "prefill_failed"}))).into_response();
        }
    };
    let p_status = StatusCode::from_u16(p_resp.status().as_u16()).unwrap_or(StatusCode::BAD_GATEWAY);
    let p_bytes = match p_resp.bytes().await {
        Ok(b) => b,
        Err(_) => return (StatusCode::BAD_GATEWAY, Json(json!({"error": "prefill_read_failed"}))).into_response(),
    };
    let p_ms = t_p.elapsed().as_secs_f64() * 1000.0;
    drop(_p_guard);
    drop(_long_lane_guard);
    drop(_long_lane_permit);
    if !p_status.is_success() {
        if st.cfg.timing_log {
            eprintln!("[RSI_RS_PROXY] id={req_id} p_port={p_port} d_port=0 p_status={} d_status=0 p_ms={p_ms:.2} d_ttft_ms=0.00 total_ms={:.2} strip=false lane={lane_tag} slot={}", p_status.as_u16(), t_total.elapsed().as_secs_f64() * 1000.0, p_node.slot_id);
        }
        return (p_status, [(header::CONTENT_TYPE, "application/json")], p_bytes).into_response();
    }

    // 2. Splice kv_transfer_params into Decode payload
    let p_json: Value = serde_json::from_slice(&p_bytes).unwrap_or(Value::Null);
    if st.cfg.p_dual_ledger_prefix {
        if let Some(usage) = p_json.get("usage") {
            let pt = usage.get("prompt_tokens").and_then(|v| v.as_u64()).unwrap_or(0);
            let ct = usage
                .get("prompt_tokens_details")
                .and_then(|d| d.get("cached_tokens"))
                .and_then(|v| v.as_u64())
                .unwrap_or(0);
            st.p_ledger.reconcile_engine_usage(
                p_node.slot_id,
                p_node.epoch,
                &p_chunk_hashes,
                p_est_matched_chunks,
                pt,
                ct,
            );
        }
        if !p_chunk_hashes.is_empty() {
            st.p_ledger.record_resident_chunks(p_node.slot_id, p_node.epoch, &p_chunk_hashes);
        }
    }
    if !is_stream {
        obj.remove("stream_options");
    }
    let mut stripped_d = false;
    if let Some(kvp) = p_json.get("kv_transfer_params").filter(|v| !v.is_null()) {
        if st.cfg.strip_d_messages && kvp.get("prompt_token_ids").is_some() {
            obj.insert("messages".into(), json!([{"role": "user", "content": "x"}]));
            stripped_d = true;
        }
        obj.insert("kv_transfer_params".into(), kvp.clone());
    }
    if st.cfg.reuse_prefilled_tokens {
        if let Some(mt) = obj.get("max_tokens").and_then(|v| v.as_u64()).filter(|&m| m > 1) {
            if p_json.get("kv_transfer_params").and_then(|k| k.get("prefilled_token_id")).is_some() {
                obj.insert("max_tokens".into(), json!(mt - 1));
            }
        }
    }
    let p_first_sse = if (st.cfg.emit_p_first_token || st.cfg.reuse_prefilled_tokens) && is_stream && route == "/v1/chat/completions" {
        build_sse_chunk_from_prefill(&p_json)
    } else {
        None
    };

    // 3. Select Decode node via State-Asymmetric SR-BRing + stream response with live EWMA TPOT feedback
    let d_sel = if let (true, Some(h)) = (use_d_aff, prefix_hash) {
        let d_opt = SelectOptions {
            max_slack: st.cfg.d_affinity_max_slack,
            balanced: use_balanced,
            adaptive_slack: st.cfg.d_adaptive_slack,
            max_seqs: st.cfg.d_max_num_seqs,
            tpot_slo_ms: st.cfg.d_tpot_slo_ms,
            backup_depth: st.cfg.d_backup_depth,
            backup_max_slack: st.cfg.d_backup_max_slack,
            backup_slack_ratio: st.cfg.d_backup_slack_ratio,
            shadow_turnover_tokens: st.cfg.d_shadow_turnover_tokens,
            fresh_pod_token_threshold: st.cfg.d_fresh_pod_tokens,
            ..Default::default()
        };
        st.d_pool.select_prefix_affinity(h, est_tokens, est_tokens, &d_opt)
    } else {
        st.d_pool.select_least_tokens(est_tokens, est_tokens)
    };
    let Some((d_node, d_guard)) = d_sel else {
        return (StatusCode::SERVICE_UNAVAILABLE, Json(json!({"error": "no_live_decode"}))).into_response();
    };

    let d_port = d_node.port;
    let t_d = Instant::now();
    let d_resp = match st
        .client
        .post(format!("{}{}", d_node.base_url, route))
        .header("X-Request-Id", &req_id)
        .json(&Value::Object(obj.clone()))
        .send()
        .await
    {
        Ok(r) => r,
        Err(_) => {
            if st.cfg.timing_log {
                eprintln!("[RSI_RS_PROXY] id={req_id} p_port={p_port} d_port={d_port} p_status={} d_status=502 p_ms={p_ms:.2} d_ttft_ms={:.2} total_ms={:.2} strip={stripped_d} lane={lane_tag} slot={}", p_status.as_u16(), t_d.elapsed().as_secs_f64() * 1000.0, t_total.elapsed().as_secs_f64() * 1000.0, d_node.slot_id);
            }
            return (StatusCode::BAD_GATEWAY, Json(json!({"error": "decode_failed"}))).into_response();
        }
    };
    let d_status = StatusCode::from_u16(d_resp.status().as_u16()).unwrap_or(StatusCode::OK);
    let d_hdr_ms = t_d.elapsed().as_secs_f64() * 1000.0;
    let content_type = d_resp
        .headers()
        .get(header::CONTENT_TYPE)
        .and_then(|v| v.to_str().ok())
        .unwrap_or(if is_stream { "text/event-stream; charset=utf-8" } else { "application/json" })
        .to_owned();

    let (tx, rx) = mpsc::channel::<Result<Bytes, std::io::Error>>(32);
    let d_pool = Arc::clone(&st.d_pool);
    let slot_id = d_node.slot_id;
    let timing_log = st.cfg.timing_log;
    let p_status_code = p_status.as_u16();
    let d_status_code = d_status.as_u16();
    tokio::spawn(async move {
        let _guard = d_guard; // held until stream closes -> exact inflight accounting
        if let Some(first_chunk) = p_first_sse {
            let _ = tx.send(Ok(first_chunk)).await;
        }
        let mut stream = d_resp.bytes_stream();
        let mut t_first: Option<Instant> = None;
        let mut d_ttft_ms: f64 = d_hdr_ms;
        let mut sse_chunks: u64 = 0;
        while let Some(item) = stream.next().await {
            match item {
                Ok(chunk) => {
                    if is_stream {
                        let events = chunk.windows(6).filter(|w| *w == b"data: ").count() as u64;
                        if events > 0 {
                            if t_first.is_none() {
                                let now = Instant::now();
                                t_first = Some(now);
                                d_ttft_ms = now.duration_since(t_d).as_secs_f64() * 1000.0;
                            }
                            sse_chunks += events;
                        }
                    } else if t_first.is_none() && !chunk.is_empty() {
                        let now = Instant::now();
                        t_first = Some(now);
                        d_ttft_ms = now.duration_since(t_d).as_secs_f64() * 1000.0;
                    }
                    if tx.send(Ok(chunk)).await.is_err() {
                        break;
                    }
                }
                Err(e) => {
                    let _ = tx.send(Err(std::io::Error::other(e.to_string()))).await;
                    break;
                }
            }
        }
        if let Some(t0) = t_first {
            if sse_chunks > 2 {
                let tpot_ms = t0.elapsed().as_secs_f64() * 1000.0 / (sse_chunks - 1) as f64;
                d_pool.core.slot_metrics(slot_id).record_tpot_ms(tpot_ms);
            }
        }
        if timing_log {
            eprintln!(
                "[RSI_RS_PROXY] id={req_id} p_port={p_port} d_port={d_port} p_status={p_status_code} d_status={d_status_code} p_ms={p_ms:.2} d_ttft_ms={d_ttft_ms:.2} total_ms={:.2} strip={stripped_d} lane={lane_tag} slot={slot_id}",
                t_total.elapsed().as_secs_f64() * 1000.0
            );
        }
    });

    Response::builder()
        .status(d_status)
        .header(header::CONTENT_TYPE, content_type)
        .header(header::CACHE_CONTROL, "no-cache")
        .body(Body::from_stream(ReceiverStream::new(rx)))
        .unwrap_or_else(|_| StatusCode::INTERNAL_SERVER_ERROR.into_response())
}

fn parse_endpoints(hp_list: &str, hosts: &[String], ports: &[String], fallback_port: u16) -> Vec<(String, u16)> {
    let mut out = Vec::new();
    if !hp_list.trim().is_empty() {
        for item in hp_list.split(',').map(str::trim).filter(|s| !s.is_empty()) {
            if let Some((h, p)) = item.rsplit_once(':') {
                if let Ok(port) = p.parse::<u16>() {
                    out.push((h.to_owned(), port));
                }
            }
        }
    } else {
        let flat_hosts: Vec<String> = hosts
            .iter()
            .flat_map(|s| s.split(','))
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_owned)
            .collect();
        let flat_ports: Vec<u16> = ports
            .iter()
            .flat_map(|s| s.split(','))
            .map(str::trim)
            .filter_map(|s| s.parse::<u16>().ok())
            .collect();
        for (idx, port) in flat_ports.into_iter().enumerate() {
            let h = flat_hosts
                .get(idx)
                .or_else(|| flat_hosts.first())
                .cloned()
                .unwrap_or_else(|| "127.0.0.1".to_owned());
            out.push((h, port));
        }
    }
    if out.is_empty() {
        out.push(("127.0.0.1".to_owned(), fallback_port));
    }
    out
}

#[tokio::main]
async fn main() {
    let args = Args::parse();
    let p_slack = args.prefill_affinity_max_slack.unwrap_or(args.affinity_max_slack);
    let d_slack = if let Some(v) = args.decode_affinity_max_slack {
        v
    } else if args.decode_slack_ratio > 0.0 {
        ((args.decode_slack_ratio * args.decode_max_num_seqs as f64).round() as i64).max(2)
    } else if args.enable_adaptive_decode_slack {
        ((0.375 * args.decode_max_num_seqs as f64).round() as i64).max(4)
    } else {
        args.affinity_max_slack
    };
    let p_eps = parse_endpoints(&args.prefillers, &args.prefiller_hosts, &args.prefiller_ports, 18511);
    let d_eps = parse_endpoints(&args.decoders, &args.decoder_hosts, &args.decoder_ports, 18512);
    let cfg = ResolvedConfig {
        routing_policy: args.routing_policy,
        prefix_hash_bytes: args.prefix_hash_bytes,
        affinity_max_slack: args.affinity_max_slack,
        p_affinity_max_slack: p_slack,
        p_backup_depth: args.prefill_backup_depth,
        p_backup_max_slack: args.prefill_backup_max_slack,
        p_shadow_turnover_tokens: args.prefill_shadow_turnover_tokens.max(1),
        p_fresh_pod_tokens: args.prefill_fresh_pod_tokens.max(0),
        p_warm_token_discount: args.p_warm_token_discount.clamp(0.1, 1.0),
        p_dual_ledger_prefix: args.enable_dual_ledger_prefix,
        p_cost_anchored: args.enable_adaptive_prefill_cost,
        p_chunk_prefix_bytes: args.p_chunk_prefix_bytes.max(256),
        max_model_len: args.max_model_len,
        max_body_bytes: args.max_body_mb.max(2).saturating_mul(1024 * 1024),
        long_request_token_threshold: args.long_request_token_threshold.max(0),
        long_request_max_inflight: args.long_request_max_inflight,
        long_request_p_slots: args.long_request_p_slots,
        d_affinity_max_slack: d_slack,
        d_slack_ratio: args.decode_slack_ratio,
        d_max_num_seqs: args.decode_max_num_seqs.max(1),
        d_adaptive_slack: args.enable_adaptive_decode_slack,
        d_tpot_slo_ms: args.decode_tpot_slo_ms,
        d_backup_depth: args.decode_backup_depth,
        d_backup_max_slack: args.decode_backup_max_slack,
        d_backup_slack_ratio: args.decode_backup_slack_ratio,
        d_shadow_turnover_tokens: args.decode_shadow_turnover_tokens.max(1),
        d_fresh_pod_tokens: args.decode_fresh_pod_tokens.max(0),
        strip_d_messages: args.strip_d_messages,
        emit_p_first_token: args.emit_p_first_token,
        reuse_prefilled_tokens: args.reuse_prefilled_tokens,
        timing_log: !args.no_timing_log,
    };
    let client = reqwest::Client::builder()
        .pool_max_idle_per_host(256)
        .tcp_nodelay(true)
        .timeout(Duration::from_secs(600))
        .build()
        .expect("reqwest client");
    let policy_str = cfg.routing_policy.clone();
    let long_lane_sem = if cfg.long_request_max_inflight > 0 {
        Some(Arc::new(Semaphore::new(cfg.long_request_max_inflight)))
    } else {
        None
    };
    let max_body_bytes = cfg.max_body_bytes;
    let st = Arc::new(AppState {
        p_pool: Arc::new(BackendPool::new(&p_eps)),
        d_pool: Arc::new(BackendPool::new(&d_eps)),
        p_ledger: Arc::new(ChunkPrefixLedger::new()),
        capacity: CapacityTracker::new(),
        elastic: ElasticTelemetry::default(),
        long_lane_sem,
        long_lane_inflight: Arc::new(AtomicUsize::new(0)),
        long_lane_routed: AtomicU64::new(0),
        context_rejected_400: AtomicU64::new(0),
        cfg,
        client,
        req_seq: AtomicU64::new(1),
    });
    let app = Router::new()
        .route("/healthcheck", get(healthcheck))
        .route("/health", get(healthcheck))
        .route("/stats", get(get_stats))
        .route("/v1/models", get(get_models))
        .route("/v1/capacity/expect", post(capacity_expect))
        .route("/v1/capacity/drain-forecast", get(capacity_drain_forecast))
        .route("/reset_prefix_cache", post(reset_prefix_cache))
        .route("/instances/add", post(instance_add))
        .route("/instances/drain", post(instance_drain))
        .route("/instances/remove", post(instance_remove))
        .route("/instances/rebind-role", post(instance_rebind_role))
        .route("/instances/invalidate", post(instance_invalidate))
        .route("/v1/chat/completions", post(handle_chat))
        .route("/v1/completions", post(handle_completions))
        .layer(DefaultBodyLimit::max(max_body_bytes))
        .with_state(st);
    let addr = format!("{}:{}", args.host, args.port);
    eprintln!(
        "[RSI_RS_PROXY] Listening on {} -> P={} D={} (policy={} max_slots={} shards={})",
        addr, p_eps.len(), d_eps.len(), policy_str, MAX_SLOTS, NUM_SHARDS
    );
    let sock_addr: std::net::SocketAddr = addr.parse().expect("valid bind SocketAddr");
    let socket = if sock_addr.is_ipv6() {
        tokio::net::TcpSocket::new_v6().expect("tcp v6 socket")
    } else {
        tokio::net::TcpSocket::new_v4().expect("tcp v4 socket")
    };
    let _ = socket.set_reuseaddr(true);
    socket.bind(sock_addr).expect("bind");
    let listener = socket.listen(4096).expect("listen");
    axum::serve(listener, app).await.expect("serve");
}

#[cfg(test)]
mod cli_tests {
    use super::*;

    #[test]
    fn test_negative_slack_cli_flags_parse() {
        let a = Args::try_parse_from([
            "rsi-pd-router",
            "--prefiller-ports", "22110,22111",
            "--decoder-ports", "22210,22211",
            "--routing-policy", "dual_balanced",
            "--prefill-affinity-max-slack", "-1",
            "--decode-affinity-max-slack", "-1",
            "--decode-tpot-slo-ms", "-1.0",
        ])
        .expect("must parse negative slack values");
        assert_eq!(a.prefill_affinity_max_slack, Some(-1));
        assert_eq!(a.decode_affinity_max_slack, Some(-1));
    }

    fn make_test_state() -> AppState {
        let cfg = ResolvedConfig {
            routing_policy: "dual_balanced".into(), prefix_hash_bytes: 4096, affinity_max_slack: 16,
            p_affinity_max_slack: 16, p_backup_depth: 0, p_backup_max_slack: -1,
            p_shadow_turnover_tokens: 1_000_000, p_fresh_pod_tokens: 0, p_warm_token_discount: 1.0,
            p_dual_ledger_prefix: true, p_cost_anchored: false, p_chunk_prefix_bytes: 2048,
            max_model_len: 0, max_body_bytes: 64 * 1024 * 1024, long_request_token_threshold: 0, long_request_max_inflight: 0, long_request_p_slots: 0,
            d_affinity_max_slack: 16, d_slack_ratio: -1.0, d_max_num_seqs: 64,
            d_adaptive_slack: false, d_tpot_slo_ms: -1.0, d_backup_depth: 0,
            d_backup_max_slack: -1, d_backup_slack_ratio: -1.0,
            d_shadow_turnover_tokens: 1_000_000, d_fresh_pod_tokens: 0,
            strip_d_messages: false, emit_p_first_token: false, reuse_prefilled_tokens: false, timing_log: false,
        };
        AppState {
            p_pool: Arc::new(BackendPool::new(&[("127.0.0.1".into(), 22110), ("127.0.0.1".into(), 22111)])),
            d_pool: Arc::new(BackendPool::new(&[("127.0.0.1".into(), 22210), ("127.0.0.1".into(), 22211)])),
            p_ledger: Arc::new(ChunkPrefixLedger::new()),
            capacity: CapacityTracker::new(),
            elastic: ElasticTelemetry::default(),
            long_lane_sem: None,
            long_lane_inflight: Arc::new(AtomicUsize::new(0)),
            long_lane_routed: AtomicU64::new(0),
            context_rejected_400: AtomicU64::new(0),
            cfg,
            client: reqwest::Client::new(),
            req_seq: AtomicU64::new(1),
        }
    }

    #[test]
    fn test_rebind_role_rejects_undrained_and_succeeds_after_drain() {
        let st = make_test_state();
        let req = RebindRoleReq {
            from_role: "decode".into(), to_role: "prefill".into(),
            host: "127.0.0.1".into(), port: 22211, allow_undrained: false,
        };
        let (code, body) = rebind_backend_role(&st, &req);
        assert_eq!(code, StatusCode::CONFLICT);
        assert_eq!(body["error"], "instance_not_drained");
        assert_eq!(st.elastic.rebind_rejected.load(Ordering::Relaxed), 1);
        assert_eq!(st.d_pool.live_and_draining_counts(), (2, 0));

        assert!(st.d_pool.drain_backend("127.0.0.1", 22211).is_some());
        assert_eq!(st.d_pool.live_and_draining_counts(), (1, 1));

        let (code2, body2) = rebind_backend_role(&st, &req);
        assert_eq!(code2, StatusCode::OK);
        assert_eq!(body2["status"], "rebound");
        assert_eq!(st.elastic.rebind_ok.load(Ordering::Relaxed), 1);
        assert_eq!(st.d_pool.live_and_draining_counts(), (1, 0));
        assert_eq!(st.p_pool.live_and_draining_counts(), (3, 0));
        assert!(st.d_pool.slot_state("127.0.0.1", 22211).is_none());
        assert!(st.p_pool.slot_state("127.0.0.1", 22211).is_some());
    }

    #[test]
    fn test_rebind_role_blocks_when_inflight_nonzero_even_while_draining() {
        let st = make_test_state();
        let (sid, _, _) = st.d_pool.slot_state("127.0.0.1", 22211).unwrap();
        st.d_pool.drain_backend("127.0.0.1", 22211);
        st.d_pool.core.slot_metrics(sid).active_reqs.fetch_add(1, Ordering::Relaxed);
        let req = RebindRoleReq {
            from_role: "decode".into(), to_role: "prefill".into(),
            host: "127.0.0.1".into(), port: 22211, allow_undrained: false,
        };
        let (code, body) = rebind_backend_role(&st, &req);
        assert_eq!(code, StatusCode::CONFLICT);
        assert_eq!(body["active_reqs"], 1);
        assert_eq!(st.p_pool.live_and_draining_counts(), (2, 0));
    }

    #[test]
    fn test_v212_streaming_tool_calls_first_token_and_prefix_invalidation() {
        let p_json = json!({
            "id": "chatcmpl-fc",
            "model": "qwen4",
            "choices": [{
                "index": 0,
                "message": {
                    "role": "assistant",
                    "content": null,
                    "tool_calls": [{"id": "call_1", "type": "function", "function": {"name": "search", "arguments": "{\"q\":"}}]
                }
            }]
        });
        let chunk = build_sse_chunk_from_prefill(&p_json).expect("must preserve tool_calls first chunk");
        let text = std::str::from_utf8(&chunk).unwrap();
        assert!(text.contains("\"tool_calls\""));
        assert!(text.contains("\"index\":0"));
        assert!(text.contains("\"name\":\"search\""));

        let st = make_test_state();
        let h = fnv1a_splitmix64(b"multi-turn-40k-prefix");
        let opt = SelectOptions { balanced: true, ..Default::default() };
        assert!(!st.p_pool.core.has_warm_home(h));
        let (node, g) = st.p_pool.select_prefix_affinity(h, 1_500, 40_000, &opt).unwrap();
        assert!(st.p_pool.core.has_warm_home(h));
        let m = st.p_pool.core.slot_metrics(node.slot_id);
        assert_eq!(m.active_tokens.load(Ordering::Relaxed), 1_500, "compute ledger must track delta tokens");
        assert_eq!(m.active_kv_tokens.load(Ordering::Relaxed), 40_000, "KV ledger must track full context tokens");
        drop(g);
        assert_eq!(m.active_tokens.load(Ordering::Relaxed), 0);
        assert_eq!(m.active_kv_tokens.load(Ordering::Relaxed), 0);
        let old_ep = node.epoch;
        let (_sid, new_ep) = st.p_pool.invalidate_backend(&node.host, node.port).unwrap();
        assert_ne!(new_ep, old_ep);
        assert!(!st.p_pool.core.has_warm_home(h), "epoch bump must invalidate stale prefix home");
    }

    #[test]
    fn test_v214_cli_flags_token_estimator_and_lane_split() {
        let a = Args::try_parse_from([
            "rsi-pd-router",
            "--prefiller-ports", "22110,22111,22112,22113",
            "--decoder-ports", "22210,22211",
            "--routing-policy", "dual_balanced",
            "--enable-dual-ledger-prefix",
            "--enable-adaptive-prefill-cost",
            "--max-model-len", "1048576",
            "--long-request-token-threshold", "32768",
            "--long-request-max-inflight", "2",
            "--long-request-p-slots", "1",
        ])
        .expect("must parse V2.14 adaptive/1M/lane flags");
        assert!(a.enable_adaptive_prefill_cost);
        assert_eq!(a.max_model_len, 1_048_576);
        assert_eq!(a.max_body_mb, 64);
        assert_eq!(a.long_request_token_threshold, 32_768);
        assert_eq!(a.long_request_max_inflight, 2);
        assert_eq!(a.long_request_p_slots, 1);

        // Multimodal base64 image must NOT inflate text token estimate!
        let big_b64 = format!("data:image/jpeg;base64,{}", "A".repeat(400_000));
        let req = json!({
            "messages": [{"role": "user", "content": [
                {"type": "image_url", "image_url": {"url": big_b64}},
                {"type": "text", "text": "打开主驾空调调到22度"}
            ]}]
        });
        let est = estimate_prompt_tokens_excluding_media(req.as_object().unwrap());
        assert!(est < 2_000 && est >= 1_024, "base64 must not count as 100k text tokens, got {est}");

        // 26K English (~118KB) or CJK (~40K chars) must NOT misclassify as >=32K giant!
        let eng_26k = json!({"prompt": "word ".repeat(23_600)}); // 118,000 ASCII bytes -> ~26,222 est
        let est_eng = estimate_prompt_tokens_excluding_media(eng_26k.as_object().unwrap());
        assert!(est_eng < 32_768 && est_eng > 20_000, "26K English should stay < 32K, got {est_eng}");
        let cjk_26k = json!({"prompt": "座".repeat(40_000)});
        let est_cjk = estimate_prompt_tokens_excluding_media(cjk_26k.as_object().unwrap());
        assert!(est_cjk < 32_768 && est_cjk > 20_000, "26K CJK should stay < 32K, got {est_cjk}");

        // 4 live P slots with 1 reserved long slot:
        // - When NO long request is inflight, short requests use ALL 4 slots (None mask, zero stranded card)
        // - When a long request IS inflight, short=[0,1,2], long=[3]
        let mut live = SlotMask::empty();
        for s in 0..4 { live.set(s); }
        assert!(compute_p_lane_mask(live, 1, false, 0).is_none());
        let m_short = compute_p_lane_mask(live, 1, false, 1).unwrap();
        let m_long = compute_p_lane_mask(live, 1, true, 1).unwrap();
        assert!(m_short.test(0) && m_short.test(1) && m_short.test(2) && !m_short.test(3));
        assert!(!m_long.test(0) && m_long.test(3));
    }
}
