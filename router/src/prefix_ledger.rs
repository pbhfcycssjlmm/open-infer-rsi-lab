// SPDX-License-Identifier: Apache-2.0
//! V2.13 Microsecond Chunked Prefix Dual-Ledger Accounting (zero-unsafe).
//!
//! Replaces crude fixed `--p-warm-token-discount` ratios with exact contiguous
//! chunk-prefix matching per `(slot_id, slot_epoch)`, splitting every request
//! into TWO separate resource ledgers:
//!   1. `total_kv_tokens`     -> HBM KV memory & KV-transfer bandwidth ledger
//!   2. `delta_compute_tokens` -> True uncached Prefill compute work (TTFT)
//!
//! Also tracks closed-loop engine-returned `usage.prompt_tokens_details.cached_tokens`
//! so `/stats` reports both prefix-ledger estimates and real engine hit ratios.

use parking_lot::RwLock;
use serde_json::Value;
use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use crate::sr_bring::{splitmix64, MAX_SLOTS};

const CHUNK_SHARDS: usize = 64;
const MAX_CHUNKS_PER_REQ: usize = 64;
const MAX_CHUNKS_PER_SHARD: usize = 256;
const DEFAULT_SLOT_TTL_SECS: u64 = 600;
const MIN_SLOT_TTL_SECS: u64 = 15;
/// Visual/audio/video URL weight in equivalent prefix bytes (~1,024-1,500 visual tokens).
/// Prior-art attribution: media-URL prefix weighting concept inspired by
/// `vllm-project/aibrix#3914` (Apache-2.0), adapted to byte-exact chunked dual-ledger hashing.
pub const DEFAULT_MEDIA_URL_WEIGHT_BYTES: usize = 4096;

#[inline]
fn now_secs() -> u64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DualLedgerEstimate {
    pub total_kv_tokens: i64,
    pub matched_prefix_tokens: i64,
    pub delta_compute_tokens: i64,
    pub matched_chunks: usize,
    pub total_chunks: usize,
}

/// Encode chat `messages` / `prompt` into a deterministic prefix byte stream where
/// multimodal media references (`image_url`, `video_url`, `audio_url`) are expanded to
/// `media_weight_bytes` weighted tokens without downloading media, preventing 50-byte
/// URLs from being under-weighted relative to their ~1K-2K ViT/KV compute footprint.
pub fn encode_weighted_prefix_bytes(val: &Value, media_weight_bytes: usize) -> Vec<u8> {
    let mut out = Vec::new();
    fn visit(v: &Value, media_w: usize, out: &mut Vec<u8>) {
        match v {
            Value::Array(arr) => {
                for item in arr {
                    visit(item, media_w, out);
                }
            }
            Value::Object(map) => {
                if let Some(mval) = map.get("image_url").or_else(|| map.get("video_url")).or_else(|| map.get("audio_url")) {
                    let url_str = mval.get("url").and_then(|u| u.as_str()).or_else(|| mval.as_str()).unwrap_or("");
                    let ub = url_str.as_bytes();
                    let mut h: u64 = 14_695_981_039_346_656_037 ^ (ub.len() as u64);
                    if ub.len() <= 8192 {
                        for &b in ub {
                            h ^= b as u64;
                            h = h.wrapping_mul(1_099_511_628_211);
                        }
                    } else {
                        for &b in &ub[..4096] {
                            h ^= b as u64;
                            h = h.wrapping_mul(1_099_511_628_211);
                        }
                        for &b in &ub[ub.len() - 4096..] {
                            h ^= b as u64;
                            h = h.wrapping_mul(1_099_511_628_211);
                        }
                    }
                    let tag = splitmix64(h).to_le_bytes();
                    let w = media_w.max(64);
                    let reps = w.div_ceil(8);
                    out.reserve(reps * 8);
                    for _ in 0..reps {
                        out.extend_from_slice(&tag);
                    }
                    return;
                }
                if let Some(role) = map.get("role").and_then(|r| r.as_str()) {
                    out.extend_from_slice(role.as_bytes());
                    out.push(b':');
                }
                if let Some(content) = map.get("content") {
                    visit(content, media_w, out);
                    out.push(b'\n');
                } else if let Some(txt) = map.get("text").and_then(|t| t.as_str()) {
                    out.extend_from_slice(txt.as_bytes());
                } else if let Ok(raw) = serde_json::to_vec(v) {
                    out.extend_from_slice(&raw);
                }
            }
            Value::String(s) => out.extend_from_slice(s.as_bytes()),
            other => {
                if let Ok(raw) = serde_json::to_vec(other) {
                    out.extend_from_slice(&raw);
                }
            }
        }
    }
    visit(val, media_weight_bytes, &mut out);
    out
}

/// Compute cumulative rolling 64-bit hashes for contiguous `chunk_bytes` slices.
/// Each hash `h[k]` commits to `raw[0 .. min(len, (k+1)*chunk_bytes)]`.
pub fn compute_chunk_hashes(raw: &[u8], chunk_bytes: usize) -> Vec<u64> {
    if raw.is_empty() || chunk_bytes == 0 {
        return Vec::new();
    }
    let step = chunk_bytes.max(256);
    let mut out = Vec::with_capacity((raw.len().div_ceil(step)).min(MAX_CHUNKS_PER_REQ));
    let mut acc: u64 = 14_695_981_039_346_656_037;
    let mut offset = 0usize;
    while offset < raw.len() && out.len() < MAX_CHUNKS_PER_REQ {
        let end = (offset + step).min(raw.len());
        for &b in &raw[offset..end] {
            acc ^= b as u64;
            acc = acc.wrapping_mul(1_099_511_628_211);
        }
        out.push(splitmix64(acc ^ ((end as u64) << 1)));
        offset = end;
    }
    out
}

#[repr(align(64))]
struct ChunkShard {
    clock: AtomicU64,
    // Key = (chunk_hash, slot_id) -> (slot_epoch, last_touch_epoch_s, tick)
    map: RwLock<HashMap<(u64, u16), (u32, u64, u64)>>,
}

impl ChunkShard {
    fn new() -> Self {
        Self {
            clock: AtomicU64::new(1),
            map: RwLock::new(HashMap::with_capacity(MAX_CHUNKS_PER_SHARD)),
        }
    }
}

pub struct ChunkPrefixLedger {
    shards: Box<[ChunkShard]>,
    slot_ttl_secs: Box<[AtomicU64]>,
    pub est_total_tokens_sum: AtomicU64,
    pub est_matched_tokens_sum: AtomicU64,
    pub engine_prompt_tokens_sum: AtomicU64,
    pub engine_cached_tokens_sum: AtomicU64,
    pub phantom_hit_corrections: AtomicU64,
}

impl ChunkPrefixLedger {
    pub fn new() -> Self {
        let shards = (0..CHUNK_SHARDS).map(|_| ChunkShard::new()).collect::<Vec<_>>().into_boxed_slice();
        let slot_ttl_secs = (0..MAX_SLOTS)
            .map(|_| AtomicU64::new(DEFAULT_SLOT_TTL_SECS))
            .collect::<Vec<_>>()
            .into_boxed_slice();
        Self {
            shards,
            slot_ttl_secs,
            est_total_tokens_sum: AtomicU64::new(0),
            est_matched_tokens_sum: AtomicU64::new(0),
            engine_prompt_tokens_sum: AtomicU64::new(0),
            engine_cached_tokens_sum: AtomicU64::new(0),
            phantom_hit_corrections: AtomicU64::new(0),
        }
    }

    pub fn slot_ttl_secs(&self, slot: u16) -> u64 {
        self.slot_ttl_secs
            .get(slot as usize)
            .map(|a| a.load(Ordering::Relaxed))
            .unwrap_or(DEFAULT_SLOT_TTL_SECS)
    }

    #[inline]
    fn shard_for(hash: u64, slot: u16) -> usize {
        ((hash ^ ((slot as u64).wrapping_mul(0x9e37_79b9))) as usize) & (CHUNK_SHARDS - 1)
    }

    /// Estimate exact contiguous matched prefix tokens & true uncached delta compute tokens.
    #[cfg(test)]
    pub fn estimate_dual_ledger(
        &self,
        slot: u16,
        slot_epoch: u32,
        chunk_hashes: &[u64],
        chunk_bytes: usize,
        raw_len: usize,
        total_kv_tokens: i64,
    ) -> DualLedgerEstimate {
        self.estimate_dual_ledger_at_tiered(
            slot, slot_epoch, chunk_hashes, chunk_bytes, raw_len, total_kv_tokens, now_secs(), 0.0,
        )
    }

    /// V2.17 exclusive L1 (HBM) + L2 (Host DRAM) tiered prefix credit estimate.
    /// Prior art: exclusive tiered hit scoring inspired by InferTurbo/RouteServer
    /// `conductor-cache-aware/scorer.go` (Apache-2.0).
    #[allow(clippy::too_many_arguments)]
    pub fn estimate_dual_ledger_tiered(
        &self,
        slot: u16,
        slot_epoch: u32,
        chunk_hashes: &[u64],
        chunk_bytes: usize,
        raw_len: usize,
        total_kv_tokens: i64,
        l2_weight: f64,
    ) -> DualLedgerEstimate {
        self.estimate_dual_ledger_at_tiered(
            slot, slot_epoch, chunk_hashes, chunk_bytes, raw_len, total_kv_tokens, now_secs(), l2_weight,
        )
    }

    #[cfg(test)]
    #[allow(clippy::too_many_arguments)]
    pub fn estimate_dual_ledger_at(
        &self,
        slot: u16,
        slot_epoch: u32,
        chunk_hashes: &[u64],
        chunk_bytes: usize,
        raw_len: usize,
        total_kv_tokens: i64,
        now_s: u64,
    ) -> DualLedgerEstimate {
        self.estimate_dual_ledger_at_tiered(
            slot, slot_epoch, chunk_hashes, chunk_bytes, raw_len, total_kv_tokens, now_s, 0.0,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn estimate_dual_ledger_at_tiered(
        &self,
        slot: u16,
        slot_epoch: u32,
        chunk_hashes: &[u64],
        chunk_bytes: usize,
        raw_len: usize,
        total_kv_tokens: i64,
        now_s: u64,
        l2_weight: f64,
    ) -> DualLedgerEstimate {
        let total_kv = total_kv_tokens.max(1);
        let total_chunks = chunk_hashes.len();
        if total_chunks == 0 || raw_len == 0 || (slot as usize) >= MAX_SLOTS {
            self.est_total_tokens_sum.fetch_add(total_kv as u64, Ordering::Relaxed);
            return DualLedgerEstimate {
                total_kv_tokens: total_kv,
                matched_prefix_tokens: 0,
                delta_compute_tokens: total_kv,
                matched_chunks: 0,
                total_chunks,
            };
        }
        let ttl = self.slot_ttl_secs(slot);
        let l2_w = l2_weight.clamp(0.0, 1.0);
        let l2_ttl = ttl.saturating_mul(4).max(120);
        let mut l1_chunks = 0usize;
        let mut l2_chunks = 0usize;
        for &h in chunk_hashes {
            let sh = &self.shards[Self::shard_for(h, slot)];
            let age = sh
                .map
                .read()
                .get(&(h, slot))
                .and_then(|&(ep, ts, _)| (ep == slot_epoch).then(|| now_s.saturating_sub(ts)));
            match age {
                Some(a) if a <= ttl && l2_chunks == 0 => l1_chunks += 1,
                Some(a) if l2_w > 0.0 && a <= l2_ttl => l2_chunks += 1,
                _ => break,
            }
        }
        let step = chunk_bytes.max(256);
        let l1_bytes = l1_chunks.saturating_mul(step).min(raw_len);
        let total_bytes = (l1_chunks + l2_chunks).saturating_mul(step).min(raw_len);
        let l2_excl_bytes = total_bytes.saturating_sub(l1_bytes);
        let eff_bytes = (l1_bytes as f64) + (l2_excl_bytes as f64) * l2_w;
        let matched_chunks = l1_chunks + l2_chunks;
        let matched_tokens = if matched_chunks == 0 {
            0
        } else {
            (((total_kv as f64) * eff_bytes / (raw_len as f64)).floor() as i64)
                .min(total_kv - 1)
                .max(0)
        };
        let delta = (total_kv - matched_tokens).max(1);
        self.est_total_tokens_sum.fetch_add(total_kv as u64, Ordering::Relaxed);
        self.est_matched_tokens_sum.fetch_add(matched_tokens as u64, Ordering::Relaxed);
        DualLedgerEstimate {
            total_kv_tokens: total_kv,
            matched_prefix_tokens: matched_tokens,
            delta_compute_tokens: delta,
            matched_chunks,
            total_chunks,
        }
    }

    /// Record admitted chunks as resident on `(slot, slot_epoch)` with bounded per-shard eviction.
    pub fn record_resident_chunks(&self, slot: u16, slot_epoch: u32, chunk_hashes: &[u64]) {
        self.record_resident_chunks_at(slot, slot_epoch, chunk_hashes, now_secs());
    }

    pub fn record_resident_chunks_at(&self, slot: u16, slot_epoch: u32, chunk_hashes: &[u64], now_s: u64) {
        if (slot as usize) >= MAX_SLOTS {
            return;
        }
        for &h in chunk_hashes {
            let sh = &self.shards[Self::shard_for(h, slot)];
            let tick = sh.clock.fetch_add(1, Ordering::Relaxed);
            let mut map = sh.map.write();
            if map.len() >= MAX_CHUNKS_PER_SHARD && !map.contains_key(&(h, slot)) {
                if let Some((&victim, _)) = map.iter().min_by_key(|(_, &(_, _, t))| t) {
                    map.remove(&victim);
                }
            }
            map.insert((h, slot), (slot_epoch, now_s, tick));
        }
    }

    /// Closed-loop negative feedback from real engine `prompt_tokens` & `cached_tokens`.
    /// When the gateway overestimated hits (phantom hit due to vLLM LRU eviction),
    /// evicts stale chunks and halves the slot's adaptive TTL (AIMD) so drift stays bounded.
    pub fn reconcile_engine_usage(
        &self,
        slot: u16,
        slot_epoch: u32,
        chunk_hashes: &[u64],
        est_matched_chunks: usize,
        prompt_tokens: u64,
        cached_tokens: u64,
    ) {
        if prompt_tokens == 0 {
            return;
        }
        let clamped_cached = cached_tokens.min(prompt_tokens);
        self.engine_prompt_tokens_sum.fetch_add(prompt_tokens, Ordering::Relaxed);
        self.engine_cached_tokens_sum.fetch_add(clamped_cached, Ordering::Relaxed);
        if (slot as usize) >= MAX_SLOTS || chunk_hashes.is_empty() {
            return;
        }
        let real_hit_chunks = ((chunk_hashes.len() as f64) * (clamped_cached as f64) / (prompt_tokens as f64)).floor() as usize;
        if est_matched_chunks > real_hit_chunks + 1 {
            self.phantom_hit_corrections.fetch_add(1, Ordering::Relaxed);
            let cur_ttl = self.slot_ttl_secs(slot);
            let next_ttl = (cur_ttl / 2).max(MIN_SLOT_TTL_SECS);
            self.slot_ttl_secs[slot as usize].store(next_ttl, Ordering::Relaxed);
            for &h in &chunk_hashes[real_hit_chunks.min(chunk_hashes.len())..est_matched_chunks.min(chunk_hashes.len())] {
                let sh = &self.shards[Self::shard_for(h, slot)];
                let mut map = sh.map.write();
                if map.get(&(h, slot)).map(|&(ep, _, _)| ep == slot_epoch).unwrap_or(false) {
                    map.remove(&(h, slot));
                }
            }
        } else if real_hit_chunks >= est_matched_chunks {
            let cur_ttl = self.slot_ttl_secs(slot);
            let next_ttl = (cur_ttl + 10).min(DEFAULT_SLOT_TTL_SECS);
            self.slot_ttl_secs[slot as usize].store(next_ttl, Ordering::Relaxed);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_dual_ledger_partial_vs_full_and_epoch_invalidation() {
        let ledger = ChunkPrefixLedger::new();
        let sys_prefix = b"SYSTEM_PROMPT_BLOCK_".repeat(120); // ~2400 bytes
        let mut req1 = sys_prefix.clone();
        req1.extend_from_slice(&b"DOC_TURN_ONE_".repeat(1200)); // ~18KB total
        let h1 = compute_chunk_hashes(&req1, 2048);
        assert!(h1.len() >= 8);

        // Cold request: 0 matched, delta == total
        let est_cold = ledger.estimate_dual_ledger(2, 1, &h1, 2048, req1.len(), 16_000);
        assert_eq!(est_cold.matched_chunks, 0);
        assert_eq!(est_cold.delta_compute_tokens, 16_000);
        assert_eq!(est_cold.total_kv_tokens, 16_000);

        ledger.record_resident_chunks(2, 1, &h1);

        // Multi-turn follow-up sharing all of req1 + 1K new suffix
        let mut req2 = req1.clone();
        req2.extend_from_slice(&b"NEW_QUESTION_".repeat(200));
        let h2 = compute_chunk_hashes(&req2, 2048);
        let est_warm = ledger.estimate_dual_ledger(2, 1, &h2, 2048, req2.len(), 17_000);
        assert!(est_warm.matched_chunks >= h1.len() - 1);
        assert!(est_warm.delta_compute_tokens < 4_000);
        assert_eq!(est_warm.total_kv_tokens, 17_000);

        // Different doc sharing ONLY 2.4KB system prompt (~1 chunk) -> must NOT get fake 0.25x discount!
        let mut req3 = sys_prefix.clone();
        req3.extend_from_slice(&b"BRAND_NEW_50K_PDF_".repeat(2000));
        let h3 = compute_chunk_hashes(&req3, 2048);
        let est_shallow = ledger.estimate_dual_ledger(2, 1, &h3, 2048, req3.len(), 50_000);
        assert_eq!(est_shallow.matched_chunks, 1);
        assert!(est_shallow.delta_compute_tokens > 44_000);
        assert_eq!(est_shallow.total_kv_tokens, 50_000);

        // Epoch bump (role rebind / invalidate) immediately invalidates stale chunks on slot 2
        let est_rebound = ledger.estimate_dual_ledger(2, 2, &h2, 2048, req2.len(), 17_000);
        assert_eq!(est_rebound.matched_chunks, 0);
        assert_eq!(est_rebound.delta_compute_tokens, 17_000);
    }

    #[test]
    fn test_closed_loop_phantom_hit_eviction_and_ttl_prevent_drift() {
        let ledger = ChunkPrefixLedger::new();
        let body = b"LONG_AGENT_CONTEXT_CHUNK_".repeat(900); // ~22.5KB -> 11 chunks
        let hashes = compute_chunk_hashes(&body, 2048);
        assert!(hashes.len() >= 10);
        ledger.record_resident_chunks_at(3, 1, &hashes, 1_000);

        // Within TTL: gateway estimates full prefix hit
        let est = ledger.estimate_dual_ledger_at(3, 1, &hashes, 2048, body.len(), 20_000, 1_100);
        assert_eq!(est.matched_chunks, hashes.len());

        // Engine reports LRU eviction (only 2K/20K cached) -> AIMD halves TTL & evicts stale tail
        ledger.reconcile_engine_usage(3, 1, &hashes, est.matched_chunks, 20_000, 2_000);
        assert_eq!(ledger.phantom_hit_corrections.load(Ordering::Relaxed), 1);
        assert_eq!(ledger.slot_ttl_secs(3), DEFAULT_SLOT_TTL_SECS / 2);

        // Next check sees only the surviving prefix chunks, NOT the phantom tail
        let est_after = ledger.estimate_dual_ledger_at(3, 1, &hashes, 2048, body.len(), 20_000, 1_105);
        assert!(est_after.matched_chunks <= 2);

        // Past adaptive TTL (1_000 + 301s > 300s): all aged chunks auto-expire -> zero long-run drift
        let est_expired = ledger.estimate_dual_ledger_at(3, 1, &hashes, 2048, body.len(), 20_000, 1_400);
        assert_eq!(est_expired.matched_chunks, 0);
        assert_eq!(est_expired.delta_compute_tokens, 20_000);
    }

    #[test]
    fn test_multimodal_media_url_weighted_prefix_chunks() {
        let ledger = ChunkPrefixLedger::new();
        let req1 = serde_json::json!([
            {"role": "user", "content": [
                {"type": "image_url", "image_url": {"url": "https://cdn.example/doc_p1.png"}},
                {"type": "text", "text": "Summarize chart A."}
            ]}
        ]);
        let req2 = serde_json::json!([
            {"role": "user", "content": [
                {"type": "image_url", "image_url": {"url": "https://cdn.example/doc_p1.png"}},
                {"type": "text", "text": "Now list every outlier in chart A."}
            ]}
        ]);
        let b1 = encode_weighted_prefix_bytes(&req1, DEFAULT_MEDIA_URL_WEIGHT_BYTES);
        let b2 = encode_weighted_prefix_bytes(&req2, DEFAULT_MEDIA_URL_WEIGHT_BYTES);
        let h1 = compute_chunk_hashes(&b1, 2048);
        let h2 = compute_chunk_hashes(&b2, 2048);
        assert!(h1.len() >= 2, "media URL must span >=2 weighted chunks");
        ledger.record_resident_chunks(1, 1, &h1);
        let est = ledger.estimate_dual_ledger(1, 1, &h2, 2048, b2.len(), 2_000);
        assert!(est.matched_chunks >= 2, "shared image_url must drive strong prefix match");
        assert!(est.matched_prefix_tokens >= 1_800, "shared image should credit >=90% of 2K visual tokens");
        // First 4096 weighted bytes must match identically despite different follow-up text!
        let cap = 4096usize;
        assert_eq!(&b1[..b1.len().min(cap)], &b2[..b2.len().min(cap)]);
    }
}
