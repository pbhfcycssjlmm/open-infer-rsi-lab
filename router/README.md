# `rsi-pd-router` — Async Rust State-Asymmetric SR-BRing PD Router

High-performance, `#![forbid(unsafe_code)]` Rust Prefill/Decode (PD) disaggregation gateway built on `tokio` + `axum` + `reqwest` + `parking_lot`.

## Module Layout

| File | Responsibility |
| :--- | :--- |
| `src/main.rs` | Entrypoint, Axum route table, TCP socket listener |
| `src/config.rs` | CLI flag definitions (`clap`), `ResolvedConfig`, endpoint parser |
| `src/pool.rs` | Dynamic 256-slot `BackendPool`, RAII `InflightGuard`, `AppState` |
| `src/sr_bring.rs` | Lock-free `SlotMask`, 64-shard Clock-LRU, V2.8–V2.16 SR-BRing core |
| `src/prefix_ledger.rs` | Chunked dual-ledger prefix accounting (`compute_tokens` vs `kv_tokens`) |
| `src/capacity.rs` | Pre-announcement capacity holds & elastic drain-forecast model |
| `src/proxy.rs` | OpenAI `/v1/chat/completions` & `/v1/completions` P→D streaming forwarder |
| `src/admin.rs` | `/health`, `/stats`, `/reset_prefix_cache`, `/instances/*`, `/v1/capacity/*` |

## Routing Capabilities (V2.8 → V2.16)

- **State-Asymmetric Dual Affinity (`--routing-policy dual_balanced`)**: Independent P/D slack & shadow policies; adaptive Decode slack anchored to live EWMA TPOT (`--decode-tpot-slo-ms`).
- **Dual-Ledger Prefix Accounting (`--enable-dual-ledger-prefix`)**: Separates uncached Prefill compute delta from full HBM KV footprint, reconciled against engine `cached_tokens`.
- **Cost-Anchored Adaptive Prefill Gate (`--enable-adaptive-prefill-cost`)**: Zero-tuning prefill admission comparing `active_tokens[warm] + delta` vs `active_tokens[cold] + cold_est`.
- **V2.15/V2.16 Symmetric P+D Hot-Prefix Multi-Replica Auto-Fanout (`--hot-prefix-fanout-reqs <N>`, optional `--decode-hot-prefix-fanout-reqs <M>`)**: Eliminates BOTH single-P and single-D hotspot pinning when concurrent users share an identical static system/tool prefix (e.g., smart cockpit 4K COVESA schema). Once all warm P or D replicas reach `>= N` active requests, proactively fans out onto idle replicas up to full pool width, keeping single-user affinity intact at `c=1` while lighting up `100%` of both P and D pools under concurrency.
- **1M Context Fail-Fast & Long/Short Lane Isolation**: `--max-model-len`, `--max-body-mb 64`, `--long-request-token-threshold`, `--long-request-p-slots`, `--long-request-max-inflight` (zero stranded cards when no giant request is active).
- **Zero-Downtime Elastic Lifecycle**: `/instances/{add,drain,remove,rebind-role,invalidate}` with monotonic `slot_epoch` invalidation and fail-closed drain guards.

## V2.17 Lean Evolution & Multi-Cluster Boundary

- **Scope Boundary (No Duplicate Control Plane)**: `rsi-pd-router` is our sole active Rust PD routing implementation for rapid validation, open-source turnkey delivery, and sub-millisecond tail latency (retired Go transition branches have been removed). Heavy multi-cluster HA, Etcd leader election, and EPD/Layerwise orchestration belong to upstream cluster gateways such as [`InferTurbo/RouteServer`](https://gitcode.com/InferTurbo/RouteServer) (Apache-2.0) — proven `rsi-pd-router` scheduling algorithms (`SR-BRing`, online hotspot auto-fanout, dual-ledger, `kv_both` role rebind) are proposed via language-agnostic design RFCs for upstream Rust adoption.
- **Shipped V2.17 Lean Guardrails (`<120` LOC, opt-in default OFF; Apache-2.0 prior art attributed to `InferTurbo/RouteServer`)**:
  1. `--decode-token-stall-timeout-secs <N>`: lightweight SSE inter-token stall timeout (aborts hung streams & releases inflight slots without spawning probe daemons);
  2. `--link-backoff-secs <N>`: transient connect / 5xx / stall short-window slot backoff (fail-open if all candidate slots back off);
  3. `--l2-hit-credit-weight <W>`: lightweight local L1 HBM + L2 Host DRAM exclusive-hit scoring credit in `prefix_ledger.rs`.

## Build & Test

```bash
# Run full unit test suite
cargo test

# Native release build
cargo build --release

# Static Linux ARM64 cross-build (for Ascend A3/A5 hosts)
cargo build --release --target aarch64-unknown-linux-musl
```

## Quick Production Launch Example (5P+3D, 1M Context, Balanced Decode + Prefill Affinity)

```bash
./rsi-pd-router \
  --host 0.0.0.0 --port 22910 \
  --prefillers 127.0.0.1:22110,127.0.0.1:22111,127.0.0.1:22112,127.0.0.1:22113,127.0.0.1:22114 \
  --decoders 127.0.0.1:22210,127.0.0.1:22211,127.0.0.1:22212 \
  --routing-policy p_balanced \
  --min-prefix-hash-bytes 512 \
  --auto-fanout-concentration 0.40 --auto-fanout-disarm 0.25 \
  --enable-dual-ledger-prefix \
  --enable-adaptive-prefill-cost \
  --max-model-len 1048576 --max-body-mb 64 \
  --long-request-token-threshold 131072 --long-request-p-slots 1 --long-request-max-inflight 1 \
  --reuse-prefilled-tokens --strip-d-messages
```
