# SPDX-License-Identifier: Apache-2.0
# Python SmartRouter (Adaptive Zipf Prefix Affinity + Cold-Leader Stagger + Elastic PD)

This isolated staging module captures the three verified high-leverage scheduling
mechanisms from Arena R2 `SmartRouter v7g` in clean, unit-tested Python without
creating Git conflicts against concurrent edits in `open-infer-rsi-lab/router/`:

1. **Adaptive Multi-Tenant Zipf Prefix Affinity (`policy.py`)**:
   - Single-prefix broadcast (`k_prefixes <= 2`): fans out evenly across all dies
     (`cap = max(6, fair_share)`).
   - Multi-tenant Zipf (`k_prefixes > 2`): dynamically tightens per-die fan-in
     (`cap = 15 / 22 / 24` by unused die count) to protect clean dies from hot-tenant
     spillover while keeping per-die concurrency fast.
2. **Cold-Leader Micro-Stagger (`policy.py` + `server.py`)**:
   - Delays immediate followers of a newly bound warm prefix (`150 ms` multimodal,
     `40 ms` text) so the cold leader populates KV/encoder cache before followers enter,
     avoiding redundant Step-1 partial chunks.
3. **Strict HoL Lane Isolation + Late-Bound Heavy-Cold Queue + Storm-Triggered Elastic PD (`policy.py`)**:
   - Short requests avoid long/prefill-active dies (`prefill_tokens * 8 + long_active * 4000`).
   - Heavy cold requests (`est_tokens >= 6000`) defer to a late-bound queue with
     serialized single-heavy-prefill admission (`heavy_prefill_active < 1`) released
     immediately upon **first SSE token** (not request completion).
   - When `_heavy_waiters >= storm_waiter_thresh` (default `24`), engages Elastic PD
     role-shaping with monotonic-ramp `7P-27T` cohort caps (`0,0,0,0,0,0,0,4,5,6,7,8,10,13,16,27`)
     so decode cohorts drain in staggered waves matching 16-die P3 prefill capacity.

## Rust `rsi-pd-router` Merge Mapping (Post-T-103/T-104)

| Python Mechanism | Rust Target (`open-infer-rsi-lab/router/src/`) |
|---|---|
| Adaptive Zipf `cap(unused_dies)` + `k_prefixes <= 2` fanout | `sr_bring.rs` (`SlotMask` / auto-fanout cap tiering) |
| Cold-leader micro-stagger (`mm_stagger_s` / `text_stagger_s`) | `proxy.rs` (pre-forward `tokio::time::sleep` on cold-leader timestamp) |
| Late-bound heavy-cold gate + first-token SSE release | `proxy.rs` + `pool.rs` (`heavy_prefill_active` atomic + SSE first-delta hook) |
| Storm-triggered Elastic PD monotonic-ramp cohort packing | `tidal_controller.rs` (`TidalConfig::tier_caps` + storm waiter detector) |

## Quick Self-Test

```bash
python3 -m unittest tests/test_smart_router.py
```

## Running Inside a Container (When Host Lacks `aiohttp`)

If the host Python environment does not have `aiohttp` installed, launch the router inside an existing vLLM container (or any container image with `aiohttp`) sharing the host network namespace:

```bash
docker run --rm --network host -v "$PWD":/workspace -w /workspace <vllm-image> \
  python3 -m router.python_smart_router.server --host 127.0.0.1 --port 18000 --backend-base-port 18100 --num-backends 16
```
