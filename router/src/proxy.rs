// SPDX-License-Identifier: Apache-2.0
//! OpenAI-compatible P->D request routing, prefix hashing, long/short lane split, and SSE streaming.

use crate::pool::AppState;
use crate::prefix_ledger::{compute_chunk_hashes, encode_weighted_prefix_bytes, DEFAULT_MEDIA_URL_WEIGHT_BYTES};
use crate::sr_bring::{fnv1a_splitmix64, SelectOptions, SlotMask};
use axum::body::Body;
use axum::extract::State;
use axum::http::{header, HeaderMap, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::Json;
use bytes::Bytes;
use futures_util::StreamExt;
use serde_json::{json, Value};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};
use tokio::sync::mpsc;
use tokio_stream::wrappers::ReceiverStream;

pub fn extract_prefix_hash_from_bytes_min(
    weighted: &[u8],
    max_bytes: usize,
    min_bytes: usize,
) -> Option<u64> {
    if weighted.is_empty() || weighted.len() < min_bytes {
        return None;
    }
    let slice = &weighted[..weighted.len().min(max_bytes)];
    Some(fnv1a_splitmix64(slice))
}

pub fn build_sse_chunk_from_prefill(p_json: &Value) -> Option<Bytes> {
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

/// Build a complete OpenAI SSE response body when Prefill already finished the request
/// (e.g. `finish_reason == "stop"` on token 1 -> `kv_transfer_params: null`), preventing
/// bare non-KV requests from hitting decode-only `kv_consumer` workers.
pub fn build_sse_short_circuit_from_prefill(p_json: &Value) -> Bytes {
    let mut out = String::new();
    if let Some(delta_bytes) = build_sse_chunk_from_prefill(p_json) {
        if let Ok(s) = std::str::from_utf8(&delta_bytes) {
            out.push_str(s);
        }
    }
    let finish_reason = p_json
        .get("choices")
        .and_then(|c| c.get(0))
        .and_then(|c0| c0.get("finish_reason"))
        .cloned()
        .unwrap_or_else(|| json!("stop"));
    let mut final_chunk = json!({
        "id": p_json.get("id").cloned().unwrap_or_else(|| json!("chatcmpl-p0")),
        "object": "chat.completion.chunk",
        "created": p_json.get("created").cloned().unwrap_or_else(|| json!(0)),
        "model": p_json.get("model").cloned().unwrap_or_else(|| json!("")),
        "choices": [{"index": 0, "delta": {}, "finish_reason": finish_reason}],
    });
    if let Some(usage) = p_json.get("usage").filter(|u| !u.is_null()) {
        final_chunk["usage"] = usage.clone();
    }
    if let Ok(s) = serde_json::to_string(&final_chunk) {
        out.push_str(&format!("data: {s}\n\n"));
    }
    out.push_str("data: [DONE]\n\n");
    Bytes::from(out)
}

fn count_text_tokens_conservative(s: &str) -> i64 {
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

pub fn estimate_prompt_tokens_excluding_media(obj: &serde_json::Map<String, Value>) -> i64 {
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

pub fn compute_p_lane_mask(
    live: SlotMask,
    reserved_long_slots: usize,
    is_long: bool,
    long_lane_active: usize,
    short_lane_active: usize,
) -> Option<SlotMask> {
    // Bidirectional presence-gated lane isolation: only partition Prefill pools when
    // BOTH short and long requests are concurrently in-flight (true mixed interference).
    // Pure-short AND pure-long waves retain 100% of Prefill dies with zero starvation.
    if reserved_long_slots == 0 || long_lane_active == 0 || short_lane_active == 0 {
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

/// Serialize a Prefill request JSON body in-place without deep-cloning `messages` / `tools` / Base64 images.
/// Temporarily overrides only the 5 small control keys and restores `obj` identically before returning.
pub fn serialize_prefill_payload_in_place(
    obj: &mut serde_json::Map<String, Value>,
    reuse_prefilled_tokens: bool,
) -> Result<Vec<u8>, serde_json::Error> {
    let orig_max_comp = obj.remove("max_completion_tokens");
    let orig_stream_opts = obj.remove("stream_options");
    let orig_max_tokens = obj.insert("max_tokens".into(), json!(1));
    let orig_min_tokens = obj.insert("min_tokens".into(), json!(1));
    let orig_stream = obj.insert("stream".into(), json!(false));
    let mut kvp_req = json!({
        "do_remote_decode": true,
        "do_remote_prefill": false,
        "remote_engine_id": Value::Null,
        "remote_block_ids": Value::Null,
        "remote_host": Value::Null,
        "remote_port": Value::Null
    });
    if reuse_prefilled_tokens {
        kvp_req["reuse_prefilled_tokens"] = json!(true);
    }
    let orig_kvp = obj.insert("kv_transfer_params".into(), kvp_req);

    let res = serde_json::to_vec(&*obj);

    match orig_kvp {
        Some(v) => { obj.insert("kv_transfer_params".into(), v); }
        None => { obj.remove("kv_transfer_params"); }
    }
    match orig_stream {
        Some(v) => { obj.insert("stream".into(), v); }
        None => { obj.remove("stream"); }
    }
    match orig_min_tokens {
        Some(v) => { obj.insert("min_tokens".into(), v); }
        None => { obj.remove("min_tokens"); }
    }
    match orig_max_tokens {
        Some(v) => { obj.insert("max_tokens".into(), v); }
        None => { obj.remove("max_tokens"); }
    }
    if let Some(v) = orig_stream_opts {
        obj.insert("stream_options".into(), v);
    }
    if let Some(v) = orig_max_comp {
        obj.insert("max_completion_tokens".into(), v);
    }
    res
}

/// Compute vLLM `--scheduling-policy priority` tier (lower integer = higher priority) for SJF anti-HoL.
pub fn compute_auto_sjf_priority(est_tokens: i64) -> i64 {
    if est_tokens <= 512 {
        -20
    } else if est_tokens <= 2048 {
        -10
    } else {
        0
    }
}

/// Reject parameters incompatible with PD KV handoff before wasting Prefill compute (prior art: ai-dynamo/dynamo#18914).
pub fn validate_pd_request_constraints(obj: &serde_json::Map<String, Value>) -> Result<(), (&'static str, String)> {
    if let Some(n) = obj.get("n").and_then(|v| v.as_u64()) {
        if n > 1 {
            return Err((
                "unsupported_n_parameter",
                format!("Parameter n={n} is not supported in PD disaggregated mode (requires n=1)."),
            ));
        }
    }
    Ok(())
}

/// Opt-in QoS admission shedding: protect high-priority online SLA during overload by returning
/// HTTP 429 + Retry-After to `X-Priority: bulk|low` requests when P/D queue or live Decode TPOT exceeds cap.
pub fn should_shed_bulk_request(
    headers: &HeaderMap,
    p_mean_tokens: f64,
    d_mean_reqs: f64,
    d_mean_tpot_ms: f64,
    max_p_tokens: i64,
    max_d_reqs: i64,
    max_tpot_ms: f64,
) -> bool {
    if max_p_tokens <= 0 && max_d_reqs <= 0 && max_tpot_ms <= 0.0 {
        return false;
    }
    let prio = headers
        .get("x-priority")
        .and_then(|v| v.to_str().ok())
        .map(|s| s.trim().to_ascii_lowercase());
    if !matches!(prio.as_deref(), Some("bulk") | Some("low")) {
        return false;
    }
    (max_p_tokens > 0 && p_mean_tokens >= max_p_tokens as f64)
        || (max_d_reqs > 0 && d_mean_reqs >= max_d_reqs as f64)
        || (max_tpot_ms > 0.0 && d_mean_tpot_ms >= max_tpot_ms)
}

/// Build an exclusion mask removing a failed Prefill slot for one-shot connect-error failover.
pub fn mask_excluding_slot(live: SlotMask, failed_slot: usize) -> Option<SlotMask> {
    let mut m = live;
    m.clear(failed_slot);
    if m.any() { Some(m) } else { None }
}

/// Transient transport errors safe for one-shot failover before any response headers are sent.
/// Real timeouts (`err.is_timeout()`) are NEVER retried so hangs are never masked.
pub fn is_retryable_upstream_error(err: &reqwest::Error) -> bool {
    !err.is_timeout() && (err.is_connect() || err.is_request() || err.is_body())
}

/// Only transient gateway/unavailable statuses (502/503) before client headers are sent may retry.
/// Never retries 4xx client errors or 500 engine exceptions.
pub fn is_retryable_upstream_status(status: StatusCode) -> bool {
    matches!(status, StatusCode::BAD_GATEWAY | StatusCode::SERVICE_UNAVAILABLE)
}

pub async fn handle_chat(State(st): State<Arc<AppState>>, headers: HeaderMap, body: Bytes) -> Response {
    handle_pd_inference(st, "/v1/chat/completions", headers, body).await
}

pub async fn handle_completions(State(st): State<Arc<AppState>>, headers: HeaderMap, body: Bytes) -> Response {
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
    if let Err((code, msg)) = validate_pd_request_constraints(obj) {
        return (
            StatusCode::BAD_REQUEST,
            Json(json!({"error": {"message": msg, "type": "invalid_request_error", "code": code}})),
        )
            .into_response();
    }
    if st.cfg.admission_bulk_max_p_tokens > 0
        || st.cfg.admission_bulk_max_d_reqs > 0
        || st.cfg.admission_bulk_max_tpot_ms > 0.0
    {
        let mut p_cnt = 0usize;
        let mut p_tok = 0i64;
        st.p_pool.core.snapshot_live_mask().for_each_set(|s| {
            p_cnt += 1;
            p_tok += st.p_pool.core.slot_metrics(s as u16).active_tokens.load(Ordering::Relaxed).max(0);
        });
        let mut d_cnt = 0usize;
        let mut d_req = 0i64;
        let mut tpot_sum = 0.0;
        let mut tpot_cnt = 0usize;
        st.d_pool.core.snapshot_live_mask().for_each_set(|s| {
            let m = st.d_pool.core.slot_metrics(s as u16);
            d_cnt += 1;
            d_req += m.active_reqs.load(Ordering::Relaxed).max(0);
            let tp = m.ewma_tpot_ms();
            if tp > 0.0 {
                tpot_sum += tp;
                tpot_cnt += 1;
            }
        });
        let p_mean = if p_cnt == 0 { 0.0 } else { p_tok as f64 / p_cnt as f64 };
        let d_mean = if d_cnt == 0 { 0.0 } else { d_req as f64 / d_cnt as f64 };
        let d_tpot = if tpot_cnt == 0 { 0.0 } else { tpot_sum / tpot_cnt as f64 };
        if should_shed_bulk_request(
            &headers,
            p_mean,
            d_mean,
            d_tpot,
            st.cfg.admission_bulk_max_p_tokens,
            st.cfg.admission_bulk_max_d_reqs,
            st.cfg.admission_bulk_max_tpot_ms,
        ) {
            st.admission_bulk_shed_429.fetch_add(1, Ordering::Relaxed);
            return (
                StatusCode::TOO_MANY_REQUESTS,
                [(header::RETRY_AFTER, "2")],
                Json(json!({"error": {"message": "Cluster overloaded; bulk request shed to protect online SLA.", "type": "rate_limit_error", "code": "admission_bulk_shed"}})),
            )
                .into_response();
        }
    }

    let is_stream = obj.get("stream").and_then(|v| v.as_bool()).unwrap_or(false);
    let est_tokens = estimate_prompt_tokens_excluding_media(obj);
    if st.cfg.auto_sjf_priority && !obj.contains_key("priority") {
        obj.insert("priority".into(), json!(compute_auto_sjf_priority(est_tokens)));
    }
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
        st.short_lane_inflight.fetch_add(1, Ordering::Relaxed);
        Some(LongLaneInflightGuard { counter: Arc::clone(&st.short_lane_inflight) })
    };
    let p_lane_mask = if st.cfg.long_request_token_threshold > 0 && st.cfg.long_request_p_slots > 0 {
        compute_p_lane_mask(
            st.p_pool.core.snapshot_live_mask(),
            st.cfg.long_request_p_slots,
            is_long_lane,
            st.long_lane_inflight.load(Ordering::Relaxed),
            st.short_lane_inflight.load(Ordering::Relaxed),
        )
    } else {
        None
    };
    let policy = st.cfg.routing_policy.as_str();
    let use_p_aff = matches!(policy, "p_affinity" | "dual_affinity" | "p_balanced" | "dual_balanced");
    let use_d_aff = matches!(policy, "dual_affinity" | "dual_balanced");
    let use_balanced = matches!(policy, "p_balanced" | "dual_balanced");
    let mut weighted_prefix_bytes = Vec::new();
    if use_p_aff || use_d_aff {
        if let Some(tools) = obj.get("tools") {
            if let Ok(raw) = serde_json::to_vec(tools) {
                weighted_prefix_bytes.extend_from_slice(b"tools:");
                weighted_prefix_bytes.extend_from_slice(&raw);
                weighted_prefix_bytes.push(b'\n');
            }
        }
        if let Some(v) = obj.get("messages").or_else(|| obj.get("prompt")) {
            weighted_prefix_bytes.extend_from_slice(&encode_weighted_prefix_bytes(v, DEFAULT_MEDIA_URL_WEIGHT_BYTES));
        }
    }
    let prefix_hash = extract_prefix_hash_from_bytes_min(
        &weighted_prefix_bytes,
        st.cfg.prefix_hash_bytes,
        st.cfg.min_prefix_hash_bytes,
    );

    let p_body_bytes = match serialize_prefill_payload_in_place(obj, st.cfg.reuse_prefilled_tokens) {
        Ok(b) => Bytes::from(b),
        Err(_) => return (StatusCode::INTERNAL_SERVER_ERROR, Json(json!({"error": "prefill_serialize_failed"}))).into_response(),
    };

    let (p_chunk_hashes, p_payload_len) = if st.cfg.p_dual_ledger_prefix && use_p_aff {
        let n = weighted_prefix_bytes.len();
        (compute_chunk_hashes(&weighted_prefix_bytes, st.cfg.p_chunk_prefix_bytes), n)
    } else {
        (Vec::new(), 0)
    };
    let (p_est_tokens, p_est_matched_chunks) = if st.cfg.p_dual_ledger_prefix && use_p_aff {
        if let Some((slot, ep)) = prefix_hash.and_then(|h| st.p_pool.core.peek_warm_home(h)) {
            let est = st.p_ledger.estimate_dual_ledger_tiered(
                slot, ep, &p_chunk_hashes, st.cfg.p_chunk_prefix_bytes, p_payload_len, est_tokens,
                st.cfg.l2_hit_credit_weight,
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
        let eff_fanout = if st.cfg.p_hot_prefix_fanout_reqs > 0 {
            st.cfg.p_hot_prefix_fanout_reqs
        } else if st.p_pool.core.observe_prefix_concentration(
            h,
            st.cfg.auto_fanout_concentration,
            st.cfg.auto_fanout_disarm,
        ) {
            1
        } else {
            0
        };
        let p_opt = SelectOptions {
            max_slack: st.cfg.p_affinity_max_slack,
            balanced: use_balanced,
            backup_depth: st.cfg.p_backup_depth,
            backup_max_slack: st.cfg.p_backup_max_slack,
            shadow_turnover_tokens: st.cfg.p_shadow_turnover_tokens,
            fresh_pod_token_threshold: st.cfg.p_fresh_pod_tokens,
            cost_anchored_prefill: st.cfg.p_cost_anchored,
            cold_est_tokens: est_tokens,
            hot_prefix_fanout_reqs: eff_fanout,
            allowed_mask: st.p_pool.healthy_mask(p_lane_mask, st.cfg.link_backoff_secs > 0),
            ..Default::default()
        };
        st.p_pool.select_prefix_affinity(h, p_est_tokens, est_tokens, &p_opt)
    } else {
        let p_mask = st.p_pool.healthy_mask(p_lane_mask, st.cfg.link_backoff_secs > 0);
        st.p_pool.select_least_tokens_masked(p_est_tokens, est_tokens, p_mask)
    };
    let (mut p_node, mut _p_guard) = match p_sel {
        Some(x) => x,
        None => return (StatusCode::SERVICE_UNAVAILABLE, Json(json!({"error": "no_live_prefill"}))).into_response(),
    };

    let lane_tag = if is_long_lane { "long" } else { "short" };
    let t_p = Instant::now();
    let p_first_attempt = async {
        match st
            .client
            .post(format!("{}{}", p_node.base_url, route))
            .header("X-Request-Id", &req_id)
            .header(header::CONTENT_TYPE, "application/json")
            .body(p_body_bytes.clone())
            .send()
            .await
        {
            Ok(r) => {
                let status = StatusCode::from_u16(r.status().as_u16()).unwrap_or(StatusCode::BAD_GATEWAY);
                if is_retryable_upstream_status(status) {
                    Err((true, true, format!("http_{}", status.as_u16())))
                } else {
                    match r.bytes().await {
                        Ok(b) => Ok((status, b)),
                        Err(e) => Err((is_retryable_upstream_error(&e), e.is_connect(), format!("read_err:{e}"))),
                    }
                }
            }
            Err(e) => Err((is_retryable_upstream_error(&e), e.is_connect(), format!("send_err:{e}"))),
        }
    }
    .await;
    let (p_status, p_bytes) = match p_first_attempt {
        Ok(ok) => ok,
        Err((can_retry, is_connect_or_5xx, reason)) => {
            let failed_slot = p_node.slot_id;
            let failed_port = p_node.port;
            if is_connect_or_5xx {
                st.p_pool.mark_link_backoff(failed_slot, st.cfg.link_backoff_secs.max(5));
            }
            if !can_retry {
                eprintln!("[RSI_RS_PROXY] prefill_failed id={req_id} p_port={failed_port} retryable=false reason={reason}");
                return (StatusCode::BAD_GATEWAY, Json(json!({"error": "prefill_failed"}))).into_response();
            }
            drop(_p_guard);
            let live_base = st.p_pool.healthy_mask(p_lane_mask, true).unwrap_or_else(|| st.p_pool.core.snapshot_live_mask());
            let retry_sel = mask_excluding_slot(live_base, failed_slot as usize)
                .and_then(|m| st.p_pool.select_least_tokens_masked(est_tokens, est_tokens, Some(m)))
                .or_else(|| {
                    if !is_connect_or_5xx {
                        st.p_pool.select_least_tokens_masked(est_tokens, est_tokens, Some(live_base))
                    } else {
                        None
                    }
                });
            let Some((retry_node, retry_guard)) = retry_sel else {
                eprintln!("[RSI_RS_PROXY] prefill_failed id={req_id} p_port={failed_port} no_fallback=true reason={reason}");
                return (StatusCode::BAD_GATEWAY, Json(json!({"error": "prefill_failed"}))).into_response();
            };
            st.p_pool.transient_retries.fetch_add(1, Ordering::Relaxed);
            eprintln!("[RSI_RS_PROXY] prefill_retry id={req_id} from_port={failed_port} to_port={} reason={reason}", retry_node.port);
            p_node = retry_node;
            _p_guard = retry_guard;
            match st
                .client
                .post(format!("{}{}", p_node.base_url, route))
                .header("X-Request-Id", &req_id)
                .header(header::CONTENT_TYPE, "application/json")
                .body(p_body_bytes)
                .send()
                .await
            {
                Ok(r) => {
                    let st_code = StatusCode::from_u16(r.status().as_u16()).unwrap_or(StatusCode::BAD_GATEWAY);
                    match r.bytes().await {
                        Ok(b) => (st_code, b),
                        Err(e) => {
                            st.p_pool.mark_link_backoff(p_node.slot_id, st.cfg.link_backoff_secs.max(5));
                            eprintln!("[RSI_RS_PROXY] prefill_failed id={req_id} p_port={} retry_read_err={e}", p_node.port);
                            return (StatusCode::BAD_GATEWAY, Json(json!({"error": "prefill_read_failed"}))).into_response();
                        }
                    }
                }
                Err(e) => {
                    st.p_pool.mark_link_backoff(p_node.slot_id, st.cfg.link_backoff_secs.max(5));
                    eprintln!("[RSI_RS_PROXY] prefill_failed id={req_id} p_port={} retry_failed=true err={e}", p_node.port);
                    return (StatusCode::BAD_GATEWAY, Json(json!({"error": "prefill_failed"}))).into_response();
                }
            }
        }
    };
    let p_port = p_node.port;
    let p_ms = t_p.elapsed().as_secs_f64() * 1000.0;
    drop(_p_guard);
    drop(_long_lane_guard);
    drop(_long_lane_permit);
    if !p_status.is_success() {
        if p_status.is_server_error() {
            st.p_pool.mark_link_backoff(p_node.slot_id, st.cfg.link_backoff_secs);
        }
        if st.cfg.timing_log {
            eprintln!("[RSI_RS_PROXY] id={req_id} p_port={p_port} d_port=0 p_status={} d_status=0 p_ms={p_ms:.2} d_ttft_ms=0.00 total_ms={:.2} strip=false lane={lane_tag} slot={}", p_status.as_u16(), t_total.elapsed().as_secs_f64() * 1000.0, p_node.slot_id);
        }
        return (p_status, [(header::CONTENT_TYPE, "application/json")], p_bytes).into_response();
    }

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
                p_node.slot_id, p_node.epoch, &p_chunk_hashes, p_est_matched_chunks, pt, ct,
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
    let Some(kvp) = p_json.get("kv_transfer_params").filter(|v| !v.is_null()) else {
        // Prefill completed without exporting KV blocks (e.g. EOS / stop on token 1 with
        // MooncakeConnectorV2 where status != FINISHED_LENGTH_CAPPED). Never forward a bare
        // request without kv_transfer_params to a decode-only kv_consumer worker.
        if is_stream && route == "/v1/chat/completions" {
            let sse = build_sse_short_circuit_from_prefill(&p_json);
            return (
                StatusCode::OK,
                [(header::CONTENT_TYPE, "text/event-stream")],
                Body::from(sse),
            )
                .into_response();
        }
        return (p_status, [(header::CONTENT_TYPE, "application/json")], p_bytes).into_response();
    };
    if st.cfg.strip_d_messages && kvp.get("prompt_token_ids").is_some() {
        obj.insert("messages".into(), json!([{"role": "user", "content": "x"}]));
        stripped_d = true;
    }
    obj.insert("kv_transfer_params".into(), kvp.clone());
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

    let d_body_bytes = match serde_json::to_vec(&orig) {
        Ok(b) => Bytes::from(b),
        Err(_) => return (StatusCode::INTERNAL_SERVER_ERROR, Json(json!({"error": "decode_serialize_failed"}))).into_response(),
    };
    // Avoid self-KV-pull if p_node just finished draining and rebound into d_pool mid-request.
    let d_non_self_mask = st
        .d_pool
        .slot_id_for_endpoint(&p_node.host, p_node.port)
        .and_then(|sid| mask_excluding_slot(st.d_pool.core.snapshot_live_mask(), sid as usize));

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
            cold_est_tokens: est_tokens,
            hot_prefix_fanout_reqs: st.cfg.d_hot_prefix_fanout_reqs,
            allowed_mask: st.d_pool.healthy_mask(d_non_self_mask, st.cfg.link_backoff_secs > 0),
            ..Default::default()
        };
        st.d_pool.select_prefix_affinity(h, est_tokens, est_tokens, &d_opt)
    } else {
        let d_mask = st.d_pool.healthy_mask(d_non_self_mask, st.cfg.link_backoff_secs > 0);
        st.d_pool.select_least_tokens_masked(est_tokens, est_tokens, d_mask)
    };
    let Some((mut d_node, mut d_guard)) = d_sel else {
        return (StatusCode::SERVICE_UNAVAILABLE, Json(json!({"error": "no_live_decode"}))).into_response();
    };

    let t_d = Instant::now();
    let d_first_attempt = match st
        .client
        .post(format!("{}{}", d_node.base_url, route))
        .header("X-Request-Id", &req_id)
        .header(header::CONTENT_TYPE, "application/json")
        .body(d_body_bytes.clone())
        .send()
        .await
    {
        Ok(r) => {
            let st_code = StatusCode::from_u16(r.status().as_u16()).unwrap_or(StatusCode::BAD_GATEWAY);
            if is_retryable_upstream_status(st_code) {
                Err((true, true, format!("http_{}", st_code.as_u16())))
            } else {
                Ok(r)
            }
        }
        Err(e) => Err((is_retryable_upstream_error(&e), e.is_connect(), format!("send_err:{e}"))),
    };
    let d_resp = match d_first_attempt {
        Ok(r) => r,
        Err((can_retry, is_connect_or_5xx, reason)) => {
            let failed_slot = d_node.slot_id;
            let failed_port = d_node.port;
            if is_connect_or_5xx {
                st.d_pool.mark_link_backoff(failed_slot, st.cfg.link_backoff_secs.max(5));
            }
            if !can_retry {
                eprintln!("[RSI_RS_PROXY] decode_failed id={req_id} p_port={p_port} d_port={failed_port} retryable=false reason={reason}");
                return (StatusCode::BAD_GATEWAY, Json(json!({"error": "decode_failed"}))).into_response();
            }
            drop(d_guard);
            let live_base = st.d_pool.healthy_mask(d_non_self_mask, true).unwrap_or_else(|| st.d_pool.core.snapshot_live_mask());
            let retry_sel = mask_excluding_slot(live_base, failed_slot as usize)
                .and_then(|m| st.d_pool.select_least_tokens_masked(est_tokens, est_tokens, Some(m)))
                .or_else(|| {
                    if !is_connect_or_5xx {
                        st.d_pool.select_least_tokens_masked(est_tokens, est_tokens, Some(live_base))
                    } else {
                        None
                    }
                });
            let Some((retry_node, retry_guard)) = retry_sel else {
                eprintln!("[RSI_RS_PROXY] decode_failed id={req_id} p_port={p_port} d_port={failed_port} no_fallback=true reason={reason}");
                return (StatusCode::BAD_GATEWAY, Json(json!({"error": "decode_failed"}))).into_response();
            };
            st.d_pool.transient_retries.fetch_add(1, Ordering::Relaxed);
            eprintln!("[RSI_RS_PROXY] decode_retry id={req_id} p_port={p_port} from_port={failed_port} to_port={} reason={reason}", retry_node.port);
            d_node = retry_node;
            d_guard = retry_guard;
            match st
                .client
                .post(format!("{}{}", d_node.base_url, route))
                .header("X-Request-Id", &req_id)
                .header(header::CONTENT_TYPE, "application/json")
                .body(d_body_bytes)
                .send()
                .await
            {
                Ok(r) => r,
                Err(e) => {
                    st.d_pool.mark_link_backoff(d_node.slot_id, st.cfg.link_backoff_secs.max(5));
                    eprintln!("[RSI_RS_PROXY] decode_failed id={req_id} p_port={p_port} d_port={} retry_failed=true err={e}", d_node.port);
                    return (StatusCode::BAD_GATEWAY, Json(json!({"error": "decode_failed"}))).into_response();
                }
            }
        }
    };
    let d_port = d_node.port;
    let d_status = StatusCode::from_u16(d_resp.status().as_u16()).unwrap_or(StatusCode::OK);
    if d_status.is_server_error() {
        st.d_pool.mark_link_backoff(d_node.slot_id, st.cfg.link_backoff_secs);
    }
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
    let stall_secs = st.cfg.decode_token_stall_timeout_secs;
    let backoff_secs = st.cfg.link_backoff_secs;
    let p_status_code = p_status.as_u16();
    let d_status_code = d_status.as_u16();
    tokio::spawn(async move {
        let _guard = d_guard;
        if let Some(first_chunk) = p_first_sse {
            let _ = tx.send(Ok(first_chunk)).await;
        }
        let mut stream = d_resp.bytes_stream();
        let mut t_first: Option<Instant> = None;
        let mut d_ttft_ms: f64 = d_hdr_ms;
        let mut sse_chunks: u64 = 0;
        loop {
            let next_item = if stall_secs > 0 {
                match tokio::time::timeout(Duration::from_secs(stall_secs), stream.next()).await {
                    Ok(v) => v,
                    Err(_) => {
                        d_pool.stall_timeouts.fetch_add(1, Ordering::Relaxed);
                        d_pool.mark_link_backoff(slot_id, backoff_secs);
                        let _ = tx.send(Err(std::io::Error::new(std::io::ErrorKind::TimedOut, "decode_token_stall"))).await;
                        break;
                    }
                }
            } else {
                stream.next().await
            };
            let Some(item) = next_item else { break };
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::admin::tests::make_test_state;

    #[test]
    fn test_streaming_tool_calls_first_token_and_prefix_invalidation() {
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
        assert!(text.contains("\"tool_calls\"") && text.contains("\"index\":0") && text.contains("\"name\":\"search\""));

        let st = make_test_state();
        let h = fnv1a_splitmix64(b"multi-turn-40k-prefix");
        let opt = SelectOptions { balanced: true, ..Default::default() };
        assert!(!st.p_pool.core.has_warm_home(h));
        let (node, g) = st.p_pool.select_prefix_affinity(h, 1_500, 40_000, &opt).unwrap();
        assert!(st.p_pool.core.has_warm_home(h));
        let m = st.p_pool.core.slot_metrics(node.slot_id);
        assert_eq!(m.active_tokens.load(Ordering::Relaxed), 1_500);
        assert_eq!(m.active_kv_tokens.load(Ordering::Relaxed), 40_000);
        drop(g);
        let old_ep = node.epoch;
        let (_sid, new_ep) = st.p_pool.invalidate_backend(&node.host, node.port).unwrap();
        assert_ne!(new_ep, old_ep);
        assert!(!st.p_pool.core.has_warm_home(h));
    }

    #[test]
    fn test_token_estimator_and_lane_split() {
        let big_b64 = format!("data:image/jpeg;base64,{}", "A".repeat(400_000));
        let req = json!({
            "messages": [{"role": "user", "content": [
                {"type": "image_url", "image_url": {"url": big_b64}},
                {"type": "text", "text": "打开主驾空调调到22度"}
            ]}]
        });
        let est = estimate_prompt_tokens_excluding_media(req.as_object().unwrap());
        assert!(est < 2_000 && est >= 1_024, "base64 must not count as 100k text tokens, got {est}");
        let eng_26k = json!({"prompt": "word ".repeat(23_600)});
        let est_eng = estimate_prompt_tokens_excluding_media(eng_26k.as_object().unwrap());
        assert!(est_eng < 32_768 && est_eng > 20_000);
        let cjk_26k = json!({"prompt": "座".repeat(40_000)});
        let est_cjk = estimate_prompt_tokens_excluding_media(cjk_26k.as_object().unwrap());
        assert!(est_cjk < 32_768 && est_cjk > 20_000);

        let mut live = SlotMask::empty();
        for s in 0..4 { live.set(s); }
        // Pure-short (long=0) AND pure-long (short=0) both retain full pool (None).
        assert!(compute_p_lane_mask(live, 1, false, 0, 4).is_none());
        assert!(compute_p_lane_mask(live, 1, true, 4, 0).is_none());
        // True mixed interference (both > 0) engages lane isolation cleanly.
        let m_short = compute_p_lane_mask(live, 1, false, 1, 3).unwrap();
        let m_long = compute_p_lane_mask(live, 1, true, 1, 3).unwrap();
        assert!(m_short.test(0) && m_short.test(1) && m_short.test(2) && !m_short.test(3));
        assert!(!m_long.test(0) && m_long.test(3));
    }

    #[test]
    fn test_v217_link_backoff_and_l1_l2_exclusive_credit() {
        let st = make_test_state();
        // Back off slot 0 -> healthy_mask excludes slot 0 and keeps slot 1.
        st.d_pool.mark_link_backoff(0, 30);
        let m1 = st.d_pool.healthy_mask(None, true).expect("must mask out slot 0");
        assert!(!m1.test(0) && m1.test(1));
        assert_eq!(st.d_pool.link_backoff_events.load(Ordering::Relaxed), 1);
        // Masked least_tokens must route around backed-off 0-token slot 0 to healthy slot 1.
        let (picked, _g) = st.d_pool.select_least_tokens_masked(100, 100, Some(m1)).unwrap();
        assert_eq!(picked.slot_id, 1);
        // Back off slot 1 too -> fail-open (returns None so router never deadlocks).
        st.d_pool.mark_link_backoff(1, 30);
        assert!(st.d_pool.healthy_mask(None, true).is_none());

        // Exclusive L1 + L2 credit: chunks 0..2 fresh (L1, 1.0x), chunks 2..4 aged past TTL (L2, 0.5x).
        let raw = vec![b'a'; 4096];
        let hs = compute_chunk_hashes(&raw, 1024);
        assert_eq!(hs.len(), 4);
        st.p_ledger.record_resident_chunks_at(0, 1, &hs[2..4], 100);
        st.p_ledger.record_resident_chunks_at(0, 1, &hs[0..2], 900);
        let l1_only = st.p_ledger.estimate_dual_ledger_at_tiered(0, 1, &hs, 1024, raw.len(), 4000, 1000, 0.0);
        let tiered = st.p_ledger.estimate_dual_ledger_at_tiered(0, 1, &hs, 1024, raw.len(), 4000, 1000, 0.5);
        assert_eq!(l1_only.matched_prefix_tokens, 2000);
        assert_eq!(tiered.matched_prefix_tokens, 3000);
        assert_eq!(tiered.delta_compute_tokens, 1000);
    }

    #[test]
    fn test_zero_clone_prefill_payload_preserves_original_map() {
        let mut val = json!({
            "model": "qwen4",
            "stream": true,
            "max_tokens": 512,
            "max_completion_tokens": 256,
            "stream_options": {"include_usage": true},
            "messages": [{"role": "user", "content": "hello multimodal"}]
        });
        let snapshot_before = val.clone();
        let bytes = serialize_prefill_payload_in_place(val.as_object_mut().unwrap(), true).unwrap();
        // Original map restored bit-for-bit identically without cloning `messages`
        assert_eq!(val, snapshot_before);
        // Serialized prefill payload has max_tokens=1, stream=false, kv_transfer_params, and stripped stream_options
        let p_parsed: Value = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(p_parsed["max_tokens"], 1);
        assert_eq!(p_parsed["min_tokens"], 1);
        assert_eq!(p_parsed["stream"], false);
        assert!(p_parsed.get("max_completion_tokens").is_none());
        assert!(p_parsed.get("stream_options").is_none());
        assert_eq!(p_parsed["kv_transfer_params"]["do_remote_decode"], true);
        assert_eq!(p_parsed["kv_transfer_params"]["reuse_prefilled_tokens"], true);
        assert_eq!(p_parsed["messages"], snapshot_before["messages"]);
    }

    #[test]
    fn test_pd_n_gt_1_rejection_and_retry_slot_mask() {
        let ok_req = json!({"model": "qwen4", "n": 1});
        assert!(validate_pd_request_constraints(ok_req.as_object().unwrap()).is_ok());
        let ok_default = json!({"model": "qwen4"});
        assert!(validate_pd_request_constraints(ok_default.as_object().unwrap()).is_ok());
        let bad_req = json!({"model": "qwen4", "n": 4});
        let err = validate_pd_request_constraints(bad_req.as_object().unwrap()).unwrap_err();
        assert_eq!(err.0, "unsupported_n_parameter");

        let mut live = SlotMask::empty();
        live.set(0);
        live.set(2);
        let fallback = mask_excluding_slot(live, 0).expect("slot 2 must remain");
        assert!(!fallback.test(0) && fallback.test(2));
        assert!(mask_excluding_slot(fallback, 2).is_none());

        // QoS bulk admission shedding protects high-priority traffic while shedding bulk under overload
        let mut h_bulk = HeaderMap::new();
        h_bulk.insert("x-priority", "bulk".parse().unwrap());
        let mut h_high = HeaderMap::new();
        h_high.insert("x-priority", "high".parse().unwrap());
        assert!(should_shed_bulk_request(&h_bulk, 9000.0, 10.0, 15.0, 8000, 32, 28.0));
        assert!(should_shed_bulk_request(&h_bulk, 1000.0, 10.0, 29.0, 8000, 32, 28.0));
        assert!(!should_shed_bulk_request(&h_high, 9000.0, 40.0, 34.0, 8000, 32, 28.0));
        assert!(!should_shed_bulk_request(&h_bulk, 4000.0, 10.0, 20.0, 8000, 32, 28.0));
        assert_eq!(compute_auto_sjf_priority(128), -20);
        assert_eq!(compute_auto_sjf_priority(512), -20);
        assert_eq!(compute_auto_sjf_priority(1024), -10);
        assert_eq!(compute_auto_sjf_priority(2048), -10);
        assert_eq!(compute_auto_sjf_priority(12288), 0);

        let p_eos = json!({
            "id": "chatcmpl-eos",
            "created": 123,
            "model": "dsv41",
            "choices": [{"index": 0, "message": {"role": "assistant", "content": "OK"}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 486, "completion_tokens": 1, "total_tokens": 487},
            "kv_transfer_params": null
        });
        let sse = String::from_utf8(build_sse_short_circuit_from_prefill(&p_eos).to_vec()).unwrap();
        assert!(sse.contains("\"content\":\"OK\""));
        assert!(sse.contains("\"finish_reason\":\"stop\""));
        assert!(sse.contains("\"prompt_tokens\":486"));
        assert!(sse.ends_with("data: [DONE]\n\n"));
        assert!(is_retryable_upstream_status(StatusCode::BAD_GATEWAY));
        assert!(is_retryable_upstream_status(StatusCode::SERVICE_UNAVAILABLE));
        assert!(!is_retryable_upstream_status(StatusCode::INTERNAL_SERVER_ERROR));
        assert!(!is_retryable_upstream_status(StatusCode::BAD_REQUEST));
    }

    async fn spawn_mock_http(status_line: &'static str, body: &'static str, close_immediately: bool) -> u16 {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let port = listener.local_addr().unwrap().port();
        tokio::spawn(async move {
            loop {
                let Ok((mut sock, _)) = listener.accept().await else { break };
                tokio::spawn(async move {
                    let mut buf = [0u8; 4096];
                    let _ = sock.read(&mut buf).await;
                    if !close_immediately {
                        let resp = format!(
                            "HTTP/1.1 {status_line}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                            body.len()
                        );
                        let _ = sock.write_all(resp.as_bytes()).await;
                    }
                    let _ = sock.shutdown().await;
                });
            }
        });
        port
    }

    #[tokio::test]
    async fn test_decode_transient_502_and_reset_failover_without_masking_500() {
        use crate::pool::BackendPool;
        use http_body_util::BodyExt;

        let p_ok_body = r#"{"id":"p1","choices":[{"index":0,"message":{"role":"assistant","content":"hi"},"finish_reason":"length"}],"kv_transfer_params":{"remote_engine_id":"e0","remote_block_ids":[1]}}"#;
        let d_ok_body = r#"{"id":"d1","choices":[{"index":0,"message":{"role":"assistant","content":"hello world"},"finish_reason":"stop"}]}"#;
        let p_port = spawn_mock_http("200 OK", p_ok_body, false).await;
        let d_reset_port = spawn_mock_http("502 Bad Gateway", "", true).await;
        let d_ok_port = spawn_mock_http("200 OK", d_ok_body, false).await;

        let mut st = make_test_state();
        st.p_pool = Arc::new(BackendPool::new(&[("127.0.0.1".into(), p_port)]));
        st.d_pool = Arc::new(BackendPool::new(&[("127.0.0.1".into(), d_reset_port), ("127.0.0.1".into(), d_ok_port)]));
        let st = Arc::new(st);

        // First slot (d_reset_port) drops TCP connection (stale keep-alive / drain window) -> retries onto d_ok_port!
        let req_body = Bytes::from_static(br#"{"model":"qwen4","stream":false,"messages":[{"role":"user","content":"ping"}]}"#);
        let resp = handle_pd_inference(Arc::clone(&st), "/v1/chat/completions", HeaderMap::new(), req_body.clone()).await;
        assert_eq!(resp.status(), StatusCode::OK);
        let body = resp.into_body().collect().await.unwrap().to_bytes();
        assert!(std::str::from_utf8(&body).unwrap().contains("hello world"));
        assert_eq!(st.d_pool.transient_retries.load(Ordering::Relaxed), 1);

        // Real 500 engine crash must NOT be retried or masked!
        let d_500_port = spawn_mock_http("500 Internal Server Error", r#"{"error":"engine_oom"}"#, false).await;
        let mut st500 = make_test_state();
        st500.p_pool = Arc::new(BackendPool::new(&[("127.0.0.1".into(), p_port)]));
        st500.d_pool = Arc::new(BackendPool::new(&[("127.0.0.1".into(), d_500_port), ("127.0.0.1".into(), d_ok_port)]));
        let st500 = Arc::new(st500);
        let resp500 = handle_pd_inference(Arc::clone(&st500), "/v1/chat/completions", HeaderMap::new(), req_body).await;
        assert_eq!(resp500.status(), StatusCode::INTERNAL_SERVER_ERROR);
        assert_eq!(st500.d_pool.transient_retries.load(Ordering::Relaxed), 0);
    }
}
