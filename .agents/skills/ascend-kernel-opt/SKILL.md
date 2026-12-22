---
name: ascend-kernel-opt
description: Ascend NPU (Atlas A2/A3 arch22 / DAV_2201) operator profiling, tiling, AscendC & CANNBot-DSL optimization workflow grounded in CANN community resources (cannbot-skills, ops-transformer, cannbot-dsl) and infer-rsi-lab KB routing. Use whenever profiling NPU hotspots, writing/tuning AscendC/Triton/DSL kernels, or evaluating operator-level ROI.
---

# Ascend Kernel Optimization Skill (`ascend-kernel-opt`)

> **Architecture Positioning**: This skill is the **execution entrypoint** for Ascend NPU operator engineering. It stays lean and delegates all external repo URLs, private KB writeback targets, and intelligence polling to `infer-rsi-lab` (`knowledge/KNOWLEDGE_INDEX.json` + `intel_sources/SOURCES_REGISTRY.json`).

## 1. Mandatory Entry Routing (`infer-rsi-lab` -> KBs & CANN Community)

Before designing or coding ANY operator optimization, resolve these 3 references via `infer-rsi-lab`:
1. **KB Index & Dedup (`infer-rsi-lab/knowledge/KNOWLEDGE_INDEX.json`)**:
   - **`K04` (`ascend-cann-recipes-and-skills`)**:
     - `Atlas-Ascend-Fork/cannbot-skills` (`S14`): official `ops/ascendc-perf-optimize` (4-step pipeline: Tiling -> Inter-Card -> Inter-Core -> Intra-Core), `ops/ascendc-performance-best-practices` (`references/matmul/arch22/`, `flash_attention/arch22/`), `ascendc-tiling-design`, `ascendc-sync-audit`.
     - `Atlas-Ascend-Fork/ops-transformer` (`S15`): official `attention/` (`recurrent_gated_delta_rule`, `nsa_*`, `kv_quant_sparse_flash_attention`), `moe/` (`moe_init_routing_v3`, `moe_gating_top_k_softmax_v2`), `mc2/`.
     - `Atlas-Ascend-Fork/cannbot-dsl` (`S16`): DSL kernel samples including Qwen4-family building blocks (`samples/attention/qsa_indexer`, `quant_block_sparse_attn`, `flash_kda_fwd`, `samples/vector/engram_gate`).
     - `Skystellan/ascend-kda-catlass`: MIT-licensed CATLASS linear-attention/GDN reference.
   - **`K05` (`x114-qwen4-1p1d-ttft`)**: prior-art Apache-2.0 AscendC & W8A8/Pre-Forward/V2.15 implementations. External upstream PRs are **APPROVED** by both owner and `@xiaonaiping114` provided we retain Apache-2.0 headers, explicitly credit `https://github.com/xiaonaiping114/qwen4-1p1d-ttft` and `@xiaonaiping114`, and clearly separate prior art from our incremental upstream engineering.
   - **`K01` (`open-op-wiki`, internal-only!)**: check discard ledger first so we never repeat dead ends (`K02` is retired); batch validated new findings into milestone `harvest/*` PRs (320-vCPU main-agent review session may merge to `main` after the `open-op-wiki/README.md` pre-merge checklist; never mention private KB repo names in external repos/PRs).
2. **Upstream Built-In Check (Zero-Duplicate Rule)**:
   - Always inspect the target image's `/vllm-workspace/vllm-ascend/` first (e.g., `AscendGateLinear` Tier-4 `torch.mm(..., out_dtype=torch.float32)` is already built into G0; `hc_fused.py` `prepare_textgr_nz_weights()` has a `% 16` alignment bug on `[260, 8192]`).

## 2. Hard Architecture & SDK Guardrails

- **Strict SoC Boundary**:
  - **Atlas A2 / A3 (910B / 910C) = `arch22` (`dav-2201`)**.
  - **Atlas A5 = `arch35` (`dav-3510`)**.
  - **NEVER** port `arch35`-only `RegBase`, `Reg`, `MicroAPI`, `VF`, `Blaze`, or `MXFP4/MXFP8` implementations to A3 (`dav-2201`).
  - **NEVER** assume A2 (`910B`) speedup numbers transfer unchanged to A3 (`910C`) — always re-calibrate `min_tokens` thresholds and micro-bench on target A3 Dies!
- **Read-Only CANN SDK**: NEVER modify `$ASCEND_HOME_PATH`, `$ASCEND_OPP_PATH`, or `Ascend/cann-*` directories. Build custom `.so` extensions out-of-tree (e.g., `tools/mm_bench/ascendc_*`) using container `bisheng --npu-arch=dav-2201` and load via `torch.ops.load_library(...)`.

## 3. Mandatory 5-Stage `Profile -> Optimize -> Re-Profile -> MME` Loop

1. **Stage 1 · Real-Traffic Profiling**: Capture `torch_npu.profiler` traces on both Prefill and Decode (`/start_profile` -> realistic traffic -> `/stop_profile`) and rank Top-20 NPU device kernels with `tools/mm_bench/summarize_npu_trace.py`. Only attack kernels representing **`>= 3%` of device compute time** (ignoring idle `EVENT WAIT` / `MODEL_WAIT_COMPLETE`).
2. **Stage 2 · 4-Step Tiling & Fail-Closed Equivalence Certification (1-Die Micro-Bench)**:
   - Apply `cannbot-skills` `ascendc-perf-optimize` Step 1 (Tiling) & Step 4 (Single-Core UB/MTE2/Cube Ping-Pong, FRACTAL_NZ 16-alignment padding, double-buffering, `OpCommand::RunOpApiV2` async dispatch) — plus Step 2/3 for MC2/multi-core sync ops.
   - Enforce **Fail-Closed Equivalence Certification** (inspired by `InferGen` `arXiv:2612.18018` & formal verifier frontier `Volta / RESOLVE / SentryWard / TensorRace / TensorLean`): benchmark standalone on 1 idle A3 Die across `M ∈ {1, 16, 32, 64, 128, 512, 2048, 8192}` (both eager & inside `torch.npu.NPUGraph`), verifying `max_abs_diff` and `cosine >= 0.999`. Any kernel failing equivalence or shape alignment MUST fail-closed back to stock. Calibrate exact `MIN_TOKENS` / `MAX_ROWS` dispatch gates so small-M Decode or large-M Prefill is never slowed down.
3. **Stage 3 · Opt-In Integration & Zero-NPU Unit Tests**:
   - Wire behind a **default-OFF (`0`)** env switch in `ascend_vllm/patch/platform/patch_mm_opt/` with an explicit `ARMED` + `HIT` execution witness log.
   - Verify with zero-NPU `pytest` inside `--network none` container before claiming hardware.
4. **Stage 4 · Single-Variable E2E A/B + Re-Profile**:
   - Run isolated A/B vs same-session Control on `Suite 3` (`10K+16-img`) & `Suite 2` (`mixed_prod`), AND compare `p_trace_top20.md` / `d_trace_top20.md` to confirm the target hotspot physically shrank.
5. **Stage 5 · 3-Layer Parity (`L0/L1/L2`) Gate & Milestone KB Batching**:
   - Verify **L1 `InferParity-Bench`** (128 deterministic prompts, Top-20 Logit-KL & high-margin flip rate vs stock self-noise; plus L0 full-sequence PyTorch `forward()` recompute anchor when qualifying new base engines/architectures).
   - Must pass **L2 full `2,374`-Q MME** (`enable_thinking=false`, `max_tokens=2048`) vs frozen `G0` Pure Stock 3-run mean **`2186.23 ± 11.85`**: hard gate `<= 3.0%` (`>= 2120.64`, `errors=0`), lossless band `±2σ` (`[2162.5, 2209.9]`), plus `audit_mme_parity.py` 14-subtask Yes/No distribution, `parsed >= 90%`, and `prefix-3 >= 80%`.
   - Record winners and root-caused discards locally; batch into `K01` milestone PRs rather than frequent micro-PRs.
