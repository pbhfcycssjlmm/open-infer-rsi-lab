// SPDX-License-Identifier: Apache-2.0
#![forbid(unsafe_code)]
#![recursion_limit = "256"]
//! High-performance async Rust State-Asymmetric PD Disaggregation Router (`rsi-pd-router`).
//!
//! Powered by `tokio` + `axum` + `reqwest` + `parking_lot` + `sr_bring::SrBringCore`:
//! - 10,000+ concurrent SSE streams with zero thread-per-connection explosion
//! - 100% compile-time memory & race safety (`#![forbid(unsafe_code)]`, `Arc<BackendNode>`)
//! - V2.16 Symmetric P+D Hot-Prefix Multi-Replica Auto-Fanout + V2.14 Cost-Anchored 1M/Lane Isolation

mod admin;
mod capacity;
mod config;
mod pool;
mod prefix_ledger;
mod proxy;
mod sr_bring;
mod tidal_controller;

use axum::extract::DefaultBodyLimit;
use axum::routing::{get, post};
use axum::Router;
use capacity::CapacityTracker;
use clap::Parser;
use config::{parse_endpoints, Args, ResolvedConfig};
use pool::{AppState, BackendPool, ElasticTelemetry};
use prefix_ledger::ChunkPrefixLedger;
use sr_bring::{MAX_SLOTS, NUM_SHARDS};
use tidal_controller::{spawn_tidal_controller, TidalTelemetry};
use std::sync::atomic::{AtomicU64, AtomicUsize};
use std::sync::Arc;
use std::time::Duration;
use tokio::sync::Semaphore;

#[tokio::main]
async fn main() {
    let args = Args::parse();
    let p_eps = parse_endpoints(&args.prefillers, &args.prefiller_hosts, &args.prefiller_ports, 18511);
    let d_eps = parse_endpoints(&args.decoders, &args.decoder_hosts, &args.decoder_ports, 18512);
    let cfg = ResolvedConfig::from_args(&args);
    let client = reqwest::Client::builder()
        .pool_max_idle_per_host(256)
        .pool_idle_timeout(Duration::from_secs(3))
        .tcp_nodelay(true)
        .timeout(Duration::from_secs(600))
        .build()
        .expect("reqwest client");
    let policy_str = cfg.routing_policy.clone();
    let fanout_p_reqs = cfg.p_hot_prefix_fanout_reqs;
    let fanout_d_reqs = cfg.d_hot_prefix_fanout_reqs;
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
        tidal: TidalTelemetry::default(),
        long_lane_sem,
        long_lane_inflight: Arc::new(AtomicUsize::new(0)),
        short_lane_inflight: Arc::new(AtomicUsize::new(0)),
        long_lane_routed: AtomicU64::new(0),
        context_rejected_400: AtomicU64::new(0),
        admission_bulk_shed_429: AtomicU64::new(0),
        cfg,
        client,
        req_seq: AtomicU64::new(1),
    });
    let app = Router::new()
        .route("/healthcheck", get(admin::healthcheck))
        .route("/health", get(admin::healthcheck))
        .route("/stats", get(admin::get_stats))
        .route("/v1/models", get(admin::get_models))
        .route("/v1/capacity/expect", post(admin::capacity_expect))
        .route("/v1/capacity/drain-forecast", get(admin::capacity_drain_forecast))
        .route("/reset_prefix_cache", post(admin::reset_prefix_cache))
        .route("/instances/add", post(admin::instance_add))
        .route("/instances/drain", post(admin::instance_drain))
        .route("/instances/remove", post(admin::instance_remove))
        .route("/instances/rebind-role", post(admin::instance_rebind_role))
        .route("/instances/invalidate", post(admin::instance_invalidate))
        .route("/v1/chat/completions", post(proxy::handle_chat))
        .route("/v1/completions", post(proxy::handle_completions))
        .layer(DefaultBodyLimit::max(max_body_bytes))
        .with_state(Arc::clone(&st));
    spawn_tidal_controller(Arc::clone(&st));
    let addr = format!("{}:{}", args.host, args.port);
    eprintln!(
        "[RSI_RS_PROXY] Listening on {} -> P={} D={} (policy={} fanout_p={} fanout_d={} max_slots={} shards={})",
        addr, p_eps.len(), d_eps.len(), policy_str, fanout_p_reqs, fanout_d_reqs, MAX_SLOTS, NUM_SHARDS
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
