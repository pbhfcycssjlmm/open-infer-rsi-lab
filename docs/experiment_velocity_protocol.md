# Experiment Velocity Protocol (`EXPERIMENT_VELOCITY_PROTOCOL.md`)

> Empirical telemetry-driven rules for shrinking end-to-end RSI wall-clock time without sacrificing statistical rigor or accuracy gates.

## 1. Empirical Time Distribution (Measured Across 17 Autonomous Subagents, 855.9 Subagent-Min)

| Phase | Observed Share | Typical Per-Arm Cost | Primary Bottleneck & Countermeasure |
|---|---:|---|---|
| **Benchmark Sweeps (Suite 1 + Suite 2)** | **~33%** | `15–25 min` | Full 7-probe + multi-QPS scans ran on losing arms -> insert **`60s` Fail-Fast (`failfast_60s`)** gate (`exit 42`) |
| **Subagent Polling / Fragmented LLM Turns** | **26.1%** | `1,863` micro-calls | `3–5 min` `schedule` loops checking logs/`npu-smi` -> replace with **`run_atomic_arm.sh` single-shot callback** |
| **Cold Boot & Kernel/ACLGraph Compile** | **~20%** | `6.3–15 min` | Ephemeral containers re-compiled Triton/Inductor/ACLGraph -> **Rung 0–4 Hot-Swap (~8.1s)** + **`INFER_RSI_PERSIST_CACHE_ROOT`** |
| **Full `2,374`-Q MME Accuracy Gate** | **~7.5%** | `10–18 min` | Scales with Prefill dies -> run **only** after winning throughput & zero-error gates |
| **Deep Debug / UT / Code** | **8.5%** | Varies | Offload static/syntax/env checks to zero-NPU `CPU UT` containers |
| **Orchestrator Planning (`Plan Mode`)** | **4.5%** | `~1 min/turn` | Not a bottleneck (`32.2m` over `11.8h` campaign); high leverage |
| **Profiling (`msprof`)** | **< 0.5%** | `~4–5 min` | Run on demand only once major bottleneck shifts |

## 2. Hot-Swap vs. Cold Restart Decision Table

| Change Classification | AST Rung (`hotswap_ctl.py`) | Required Action | Expected Latency |
|---|---|---|---|
| Counters / config knobs / live thresholds | Rung `0–1` | Runtime RPC config update | `< 0.2s` |
| Out-of-graph Python methods | Rung `2` | Drain + worker RPC rebind | `< 0.5s` |
| In-graph Python / Triton / CustomOp kernels | Rung `3` | Drain + rebind + `ACLGraphWrapper` pool regen | **`~8–18s`** |
| Derived buffers / weight refresh | Rung `4` | Drain + state refresh + recapture | `~25–35s` |
| Topology (`DP/TP/PP/EP`), `MTP` depth, `AscendC`, env flags | Rung `5–6` | Container/process restart with **`INFER_RSI_PERSIST_CACHE_ROOT`** | `2–6 min` (cached) |

## 3. Atomic Arm Pipeline Contract (`run_atomic_arm.sh`)
- Encapsulates `[boot -> hotswap] -> failfast_60s -> Suite 1 -> Suite 2 -> arm_summary.json + arm.done` in one background server-side run.
- Guarantees atomic termination (`PASS`, `FAILFAST_ABORT` exit `42`, `BOOT_FAILED`, or `ERROR`) and records per-phase seconds (`boot_s`, `hotswap_s`, `failfast_s`, `suite1_s`, `suite2_s`, `total_s`) for continuous bottleneck tracking.

## 4. Automated SQLite Deep-Dive Mining & Microbench Funnel (`audit_npu_trace.py` V2.2)
Every performance campaign wave MUST run the closed-loop 5-stage industrial funnel instead of manual trace inspection or blind full-cluster boots:
1. **Stage 1 — Multi-Rank CANN SQLite Capture**: Collect native `analysis.db` + `ascend_pytorch_profiler_<rank>.db` via `/start_profile` (Mode 1: consume official Ascend DBs directly in O(1) RAM; never load multi-GB `trace_view.json` into memory).
2. **Stage 2 — Automated 4-Miner Deep-Dive (`tools/mm_bench/audit_npu_trace.py --prof-dir <dir>`)**:
   - **Miner 1 (`AICPU_FALLBACK` + NPUGraph ±3 Neighbor Forensics)**: Separates benign CANN hardware-metadata AI_CPU (`GenericBlockSparseAttentionMetadata`, `LightningIndexerV2Metadata`, `ComputeFAMetadataV3`) from actionable fallback AI_CPU (`BitwiseAndAiCpu`, `SortAiCpu`, `allgatherAicpuKernel`), and queries `TASK.globalTaskId ± 3` neighbors to pinpoint the exact Python/operator locus even when `PYTORCH_API` is stripped inside `NPUGraph` replay.
   - **Miner 2 (`UNALIGNED_MATMUL_N` + `SKINNY_BF16_MATMUL`)**: Flags non-16-aligned ND MatMuls (`N > 16, N % 16 != 0`, e.g. `513 -> 528`) and unmerged skinny BF16 GEMMs (`N <= 16`) with exact `us/step` waste.
   - **Miner 3 (`MOE_REDUNDANT_SHARED_ALLREDUCE` + Multi-Rank Straggler)**: Detects dual-collective MoE patterns (`MegaMoe` `AllGather` + TP-sharded shared-expert `AllReduce`) and cross-rank `CommAnalyzerTime.wait_time` straggler skew.
   - **Miner 4 (`family_pareto`)**: Rolls up fragmented multi-kernel families (`MegaMoe_Routing`, `TextGR_HyperConnections`, `GDN_LinearAttn`, `QSA_SparseAttn`, `HCCL_Collectives`, `SharedExpert_MoEEntry`, `Dense_MatMul`) into an exact `ms/step` + `% busy` Pareto budget to select the highest-ROI target.
3. **Stage 3 — `20×`-Unrolled 1-Die NPUGraph Microbench (`<= 30s`, `allow_internal_format=True`)**: Before spending a single 4-die/8-die server boot, measure each mined hypothesis unrolled `20×` inside one `NPUGraph` (eliminating the `~24 us` single-replay floor) and reject negative or neutral hypotheses immediately.
4. **Stage 4 — Solo E2E A/B + Real-Weight `InferParity L1 V2.1`**: Run single-variable solo throughput A/B on the winner and verify zero-drift real-weight logits (`excess_mean_top20_kl <= 0`, `excess_hi_flips <= 0`).
5. **Stage 5 — Re-Audit Delta & Cross-Host Sync**: Re-run `audit_npu_trace.py` on the promoted arm to verify every flagged rule dropped to zero, then sync verified code + tools across hosts via `origin/local-automation`.
