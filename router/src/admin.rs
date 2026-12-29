// SPDX-License-Identifier: Apache-2.0
//! Admin, telemetry, capacity forecast, and zero-downtime elastic pool HTTP endpoints.

use crate::capacity::{now_epoch_s, DrainForecastInput, ExpectCapacityReq};
use crate::pool::{AppState, BackendPool};
use crate::sr_bring::{SlotLifecycle, MAX_SLOTS, NUM_SHARDS};
use axum::extract::{Query, State};
use axum::http::{header, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::Json;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::sync::atomic::Ordering;
use std::sync::Arc;

#[derive(Deserialize)]
pub struct DrainForecastQuery {
    #[serde(default = "default_boot_time_ms")]
    pub boot_time_ms: f64,
    #[serde(default = "default_avg_rem_tok")]
    pub avg_remaining_tokens: f64,
}
fn default_boot_time_ms() -> f64 { 300_000.0 }
fn default_avg_rem_tok() -> f64 { 256.0 }

#[derive(Deserialize)]
pub struct InstanceReq {
    pub role: String,
    pub host: String,
    pub port: u16,
}

#[derive(Deserialize)]
pub struct RebindRoleReq {
    pub from_role: String,
    pub to_role: String,
    pub host: String,
    pub port: u16,
    #[serde(default)]
    pub allow_undrained: bool,
}

#[derive(Serialize)]
pub struct HealthResp {
    pub status: &'static str,
    pub engine: &'static str,
}

pub async fn healthcheck() -> Json<HealthResp> {
    Json(HealthResp { status: "ok", engine: "rust-tokio-sr-bring" })
}

pub async fn get_stats(State(st): State<Arc<AppState>>) -> Json<Value> {
    let c = &st.cfg;
    let (holds, announced_concurrency) = st.capacity.active_summary_at(now_epoch_s());
    let (p_live, p_draining) = st.p_pool.live_and_draining_counts();
    let (d_live, d_draining) = st.d_pool.live_and_draining_counts();
    Json(json!({
        "engine": "rust-tokio-sr-bring",
        "router_version": "v2.17.0",
        "scheduler": c.routing_policy,
        "p_cost_anchored": c.p_cost_anchored,
        "p_hot_prefix_fanout_reqs": c.p_hot_prefix_fanout_reqs,
        "p_hot_prefix_fanouts": st.p_pool.core.hot_prefix_fanouts(),
        "d_hot_prefix_fanout_reqs": c.d_hot_prefix_fanout_reqs,
        "d_hot_prefix_fanouts": st.d_pool.core.hot_prefix_fanouts(),
        "lean_guardrails": {
            "decode_token_stall_timeout_secs": c.decode_token_stall_timeout_secs,
            "link_backoff_secs": c.link_backoff_secs,
            "l2_hit_credit_weight": c.l2_hit_credit_weight,
            "p_link_backoffs": st.p_pool.link_backoff_events.load(Ordering::Relaxed),
            "d_link_backoffs": st.d_pool.link_backoff_events.load(Ordering::Relaxed),
            "d_stall_timeouts": st.d_pool.stall_timeouts.load(Ordering::Relaxed),
            "p_transient_retries": st.p_pool.transient_retries.load(Ordering::Relaxed),
            "d_transient_retries": st.d_pool.transient_retries.load(Ordering::Relaxed),
        },
        "max_model_len": c.max_model_len,
        "max_body_bytes": c.max_body_bytes,
        "long_lane": {
            "token_threshold": c.long_request_token_threshold,
            "max_inflight": c.long_request_max_inflight,
            "reserved_p_slots": c.long_request_p_slots,
            "active_inflight": st.long_lane_inflight.load(Ordering::Relaxed),
            "short_active_inflight": st.short_lane_inflight.load(Ordering::Relaxed),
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
            "router_version": "v2.17.0",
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
        "tidal_controller": st.tidal.stats_value(&c.tidal),
        "admission_control": {
            "bulk_max_p_tokens": c.admission_bulk_max_p_tokens,
            "bulk_max_d_reqs": c.admission_bulk_max_d_reqs,
            "bulk_max_tpot_ms": c.admission_bulk_max_tpot_ms,
            "bulk_shed_429": st.admission_bulk_shed_429.load(Ordering::Relaxed),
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

pub async fn capacity_expect(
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

pub async fn capacity_drain_forecast(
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

pub fn rebind_backend_role(st: &AppState, req: &RebindRoleReq) -> (StatusCode, Value) {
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

pub async fn instance_add(State(st): State<Arc<AppState>>, Json(req): Json<InstanceReq>) -> impl IntoResponse {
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

pub async fn instance_drain(State(st): State<Arc<AppState>>, Json(req): Json<InstanceReq>) -> impl IntoResponse {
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

pub async fn instance_remove(State(st): State<Arc<AppState>>, Json(req): Json<InstanceReq>) -> impl IntoResponse {
    let Some(pool) = pool_for_role(&st, &req.role) else {
        return (StatusCode::BAD_REQUEST, Json(json!({"error": "invalid role"})));
    };
    match pool.remove_backend(&req.host, req.port) {
        Some((sid, ep)) => {
            st.elastic.remove_calls.fetch_add(1, Ordering::Relaxed);
            st.elastic.touch();
            (StatusCode::OK, Json(json!({"status": "removed", "role": req.role, "slot_id": sid, "new_slot_epoch": ep})))
        }
        None => (StatusCode::NOT_FOUND, Json(json!({"error": "instance_not_found"}))),
    }
}

pub async fn instance_rebind_role(State(st): State<Arc<AppState>>, Json(req): Json<RebindRoleReq>) -> impl IntoResponse {
    let (status, body) = rebind_backend_role(&st, &req);
    (status, Json(body))
}

pub async fn instance_invalidate(State(st): State<Arc<AppState>>, Json(req): Json<InstanceReq>) -> impl IntoResponse {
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

pub async fn get_models(State(st): State<Arc<AppState>>) -> Response {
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

pub async fn reset_prefix_cache(State(st): State<Arc<AppState>>) -> impl IntoResponse {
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

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::capacity::CapacityTracker;
    use crate::config::{Args, ResolvedConfig};
    use crate::pool::ElasticTelemetry;
    use crate::prefix_ledger::ChunkPrefixLedger;
    use crate::tidal_controller::TidalTelemetry;
    use clap::Parser;
    use std::sync::atomic::{AtomicU64, AtomicUsize};

    pub(crate) fn make_test_state() -> AppState {
        let args = Args::try_parse_from([
            "rsi-pd-router", "--routing-policy", "dual_balanced", "--enable-dual-ledger-prefix",
        ])
        .unwrap();
        AppState {
            p_pool: Arc::new(BackendPool::new(&[("127.0.0.1".into(), 22110), ("127.0.0.1".into(), 22111)])),
            d_pool: Arc::new(BackendPool::new(&[("127.0.0.1".into(), 22210), ("127.0.0.1".into(), 22211)])),
            p_ledger: Arc::new(ChunkPrefixLedger::new()),
            capacity: CapacityTracker::new(),
            elastic: ElasticTelemetry::default(),
            tidal: TidalTelemetry::default(),
            long_lane_sem: None,
            long_lane_inflight: Arc::new(AtomicUsize::new(0)),
            short_lane_inflight: Arc::new(AtomicUsize::new(0)),
            long_lane_routed: AtomicU64::new(0),
            context_rejected_400: AtomicU64::new(0),
            admission_bulk_shed_429: AtomicU64::new(0),
            cfg: ResolvedConfig::from_args(&args),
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

        assert!(st.d_pool.drain_backend("127.0.0.1", 22211).is_some());
        let (code2, body2) = rebind_backend_role(&st, &req);
        assert_eq!(code2, StatusCode::OK);
        assert_eq!(body2["status"], "rebound");
        assert_eq!(st.elastic.rebind_ok.load(Ordering::Relaxed), 1);
        assert_eq!(st.d_pool.live_and_draining_counts(), (1, 0));
        assert_eq!(st.p_pool.live_and_draining_counts(), (3, 0));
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
    }
}
