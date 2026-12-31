# Benchmark v3 Reproduction & Architecture Guide

> **Audience**: Customers evaluating inference capacity/SLO frontiers and developers reproducing or extending Benchmark v3.
> **Core KPI**: **`Max Goodput / Card @ SLO`** (`max_goodput_per_card_at_slo`) is the single primary capacity KPI; `max_concurrent_users_at_slo` is demoted to auxiliary in-flight concurrency telemetry (`L = QPS × W` under Little's Law, becoming an independent business metric only for think-time multi-turn sessions), and physical power (`tok/MW`) is decoupled as independent telemetry.

## 1. Three-Layer Architecture

| Layer | Modules | Responsibility |
|---|---|---|
| **L1 · Real Workloads & Adapters** | `infer_rsi/bench/real_workloads.py`<br>`infer_rsi/bench/dataset_adapters.py` | Authentic AD/Cockpit corpora (**zero byte-0 salt**): PandaSet real vision, COVESA VSS 200-case FC AST & multi-turn dialogues, NHTSA public-domain recalls/complaints cold long-ctx & hot RAG; plus optional general cloud extensions (`ShareGPT`/`BFCL`). |
| **L2 · Loadgen & SLO Frontier** | `infer_rsi/bench/loadgen_engines.py`<br>`infer_rsi/bench/pareto_sweeper.py` | Best-of-breed engine routing (`--engine auto`), verified APC reset (`apc_reset_failures == 0`), exponential ramp + binary search to pinpoint the SLO cliff + `1.3x` overload probe. |
| **L3 · Scorecard & Anti-Gaming** | `infer_rsi/bench/cc_scorecard.py`<br>`infer_rsi/bench/verify_submission.py` | 3 orthogonal business dimensions (`sla` 60%, `throughput` 25%, `efficiency` 15%), empirical roofline headroom, and 6 hard anti-gaming gates (provenance, uniform cluster, APC reset, `enable_thinking=false`, MME gate). |

## 2. Corpus Separation: AD/Cockpit Primary Exam vs. General Cloud Extensions

### 2.1 AD / Smart-Cockpit Primary Exam (100% Open & Commercially Usable)

| Scenario | Authentic Corpus Source | License / Provenance | Key Invariant |
|---|---|---|---|
| `vision_realtime_1cam` / `vision_surround_4cam` | **PandaSet** real road multi-camera bundles | CC BY 4.0 | Real images pre-encoded before `t0`. |
| `short_fc_online` | **COVESA VSS 200-Case Cockpit FC AST** | Apache-2.0 / COVESA VSS | Inline AST & D-gear safety refusal grading. |
| `multiturn_chat` | **COVESA VSS Cockpit Multi-Turn** (`cockpit-multiturn`) | Apache-2.0 / COVESA VSS | HVAC/nav/supercharge follow-ups + D-gear refusal; zero coding/chit-chat. |
| `cold_longctx_hol` | **NHTSA Real Recalls & Complaints** (`nhtsa-cold`) | US Federal Public Domain (`17 U.S.C. § 105`) | Unique ~16K-token (~70K English chars) dossiers, **0% byte-0 prefix overlap**, zero filler. |
| `hot_manual_rag` | **NHTSA Recall Compendium + Owner Complaints** (`nhtsa-rag`) | US Federal Public Domain (`17 U.S.C. § 105`) | **100% identical byte-0 `shared_prefix`** (~8K tokens / ~35K chars, zero salt) + dynamic complaint tail. |

### 2.2 Optional General Cloud-Inference Extensions (NOT AD/Cockpit Primary Exam)

- `ShareGPT` (`--format sharegpt`) and `BFCL` (`--format bfcl`) are retained strictly as **optional general cloud-inference adapters** for non-automotive workloads and are excluded from the AD/Cockpit primary exam.

## 3. `--engine auto` Selection Matrix

`select_best_engine(workload_kind, preferred="auto")` picks the strongest installed tool and falls back cleanly to the built-in Keep-Alive open-loop runner when absent or when custom SLA/AST grading is required:

| Workload Kind | Scenarios | Priority Order (`--engine auto`) | Why |
|---|---|---|---|
| `multimodal_custom` | `vision_realtime_1cam`, `vision_surround_4cam` | `vllm bench serve` -> `builtin` | Native `custom_image` with client-side base64 pre-encoding before `t0`. |
| `trace_replay` / `multiturn_session` / `ramp_curve` | `multiturn_chat` | `aiperf` -> `vllm` (`timed_trace`) -> `builtin` | Native `mooncake_trace`, `X-Session-Affinity`, smooth ramp. |
| `open_loop_poisson` | `hot_manual_rag` | `vllm bench serve` -> `aiperf` -> `builtin` | Native `--request-rate`, `--burstiness`, and `--goodput`. |
| `tiered_hol` / `tidal_elastic` / `semantic_fc_ast` | `cold_longctx_hol`, `tidal_multi_phase`, `short_fc_online` | `builtin` patch layer | Per-request tiered SLAs, multi-phase tidal windows, inline CJK/Function-Call AST evaluation. |

## 4. `.so`-First Power Telemetry & Topology Calibration

`infer_rsi/bench/power_telemetry.py` samples physical power in strict priority order while honoring `--dev-ids`:

1. **Ascend NPU**: `libdrvdsmi_host.so` (DSMI ioctl) -> `npu-smi info` (layout-safe parser) -> `libdcmi.so` (0.1 W DCMI C-API, with `>12%` mismatch auto-fallback to `npu-smi`).
   - **Dual-Die Dedup Guard**: `_detect_npu_dies_per_chip()` inspects `npu-smi info` (`dies / chip_rows`). Dual-die cards (e.g., Atlas A3 910C, `dies_per_chip == 2`) deduplicate shared card package power across `(even, odd)` die pairs; single-die cards (e.g., Atlas A5 950DT, `dies_per_chip == 1`) **never** halve readings.
2. **NVIDIA GPU**: `nvidia-smi --query-gpu=index,power.draw --format=csv,noheader,nounits`.
   - Legacy `gpu_fair_sweep` delegates directly to `cc_fair_sweep --power-source gpu`.
3. **Decoupled Reporting**: Power telemetry reports `avg_power_w`, `power_backend`, and `tok_per_mw` independently and **never alters SLO pass/fail verdicts**.

## 5. Quickstart CLI Examples

### Step A · Build AD/Cockpit Primary Exam Corpora (Zero External Dependencies)

```bash
# 1. Fetch official NHTSA recalls & complaints (US Federal Public Domain 17 U.S.C. § 105, no API key)
python3 -m infer_rsi.bench.dataset_adapters \
  --format nhtsa-fetch --dst data/nhtsa_raw.json

# 2. Build ~16K-token (~70K English chars) unique automotive cold long-context dossiers (0% byte-0 prefix overlap)
python3 -m infer_rsi.bench.dataset_adapters \
  --format nhtsa-cold --src data/nhtsa_raw.json --dst data/cold_longctx.jsonl --max-items 64 --target-chars 70000

# 3. Build ~8K-token (~35K English chars) byte-0 shared NHTSA recall RAG (100% shared byte-0 prefix, zero salt)
python3 -m infer_rsi.bench.dataset_adapters \
  --format nhtsa-rag --src data/nhtsa_raw.json --dst data/hot_rag.jsonl --shared-prefix-chars 35000 --max-items 64

# 4. Build COVESA VSS authentic cockpit multi-turn dialogues
python3 -m infer_rsi.bench.dataset_adapters \
  --format cockpit-multiturn --dst data/cockpit_multiturn.jsonl --max-items 64
```

> **Optional General Cloud Extensions (Non-Automotive)**: `--format sharegpt` and `--format bfcl` remain available for general cloud-inference evaluation outside the AD/Cockpit primary exam.

### Step B · Run Open-Loop SLO Capacity Frontier Sweep

```bash
infer-rsi bench frontier \
  --url http://127.0.0.1:8000 \
  --model qwen4-35b-a3b \
  --scenario hot_manual_rag \
  --dataset-path data/hot_rag.jsonl \
  --hw-profile atlas_a5_950dt_8die \
  --num-dies 8 \
  --engine auto \
  --power-source auto \
  --reset-url http://127.0.0.1:8000/reset_prefix_cache \
  --qps-low 1.0 --qps-high 64.0 --warmup-s 10 --steady-s 60 \
  --out results/frontier_hot_manual_rag.json
```

### Step C · Audit & Verify Scorecard Submissions

```bash
python3 -m infer_rsi.bench.verify_submission --scorecard results/scorecard.json
```

## 6. Live Hardware Frontier Matrix (`goodput/card @ SLO`, Real AD/Cockpit Corpora)

> **Status**: Verified `v3.0` (`~2.3K / ~6K` tok) and `v3.1` (`~10.3K / ~16.3K` tok, `W0057` + `W0058`) live numbers backfilled from archived `pareto_sweeper` runs (`f1ddef6` / `26479b6` / `3a6c1f1` / `W0056` / `W0057` / `W0058`); true `0%` APC `cold_longctx_hol` `16.3K` PD rerun is queued in `W0059`. Power telemetry is decoupled (`libdrvdsmi_host.so` = `1.000×` vs `npu-smi`, zero mismatches). Note: `VLLM_KV_CACHE_LAYOUT` enum differs across A5 nightly builds (`BLHNC` on older builds vs `LBHNC` on `nightly-main-a5-20261229`).

| Hardware Profile | Topology / Cards | `short_fc_online` | `multiturn_chat` (COVESA) | `vision_surround_4cam` (PandaSet, 2.5s SLA) | `cold_longctx_hol` (NHTSA ~6K / ~16.3K tok) | `hot_manual_rag` (NHTSA ~2.3K / ~10.3K tok) | Power Backend |
|---|---|---|---|---|---|---|---|
| `atlas_a3_910c_16die` | 16 Die / 8 cards | **2.167 QPS** (`0.271`/card; `4P+12D`: **3.87 QPS**, `itl99 23.8ms`) | **5.333 QPS** (`0.667`/card) | **2.167 QPS** (`0.271`/card) | `v3.0 (~6K tok)`: **2.967 QPS** (`0.371`/card)<br>**`v3.1 (~16.3K tok)`**: Coloc **2.90 QPS** (`0.363`/card, ITL-spike limited); `4P+12D` **eff 18.83 QPS** (`ach 19.67 QPS`, `2.354`/card, `0/590 >120ms`, `1:3` HOL mixed, **68.5% block-level APC reuse** — true `0%` APC rerun pending `W0059`) | `v3.0 (~2.3K tok)`: Coloc `0` → `4P+12D` **46.03 QPS** (`5.754`/card, `3.81M tok/MW`)<br>**`v3.1 (~10.3K tok)`**: Coloc `0` (`SLA 9.4%`, `itl99 236.7ms`) → `4P+12D` **eff 43.73 QPS** (`ach 44.00 QPS`, `5.467`/card, `SLA 99.4%`, `itl99 48.1ms`, `0/1,320 >120ms`, `2.30 kW`, `4.06M tok/MW`, `in_flight=256` router `max_slots=256` cap) | `dsmi` (`1.001×`, 2-die dedup; `npu-smi-fallback` ≥32 QPS) |
| `atlas_a5_950dt_4die` | 4 Die / 4 cards (`BLHNC`) | **2.833 QPS** (`0.708`/card) | **2.067 QPS** (`0.517`/card) | **1.500 QPS** (`0.375`/card) | **1.033 QPS** (`0.258`/card) | *Pending `512t` rerun* | `dsmi` (`0.9998×`, 1-die guard) |
| `nvidia_h800_141g_8die` | DP8 / PD | *Pending live backfill* | *Pending live backfill* | *Pending live backfill* | *Pending live backfill* | *Pending live backfill* | `nvidia-smi` |

**Cross-Platform Takeaways & Two Complementary Serving Laws (same corpora & SLO rules)**:
- **Per-card strengths**: A5 leads latency-sensitive / visual tasks (`short_fc` **2.6×**, `vision_4cam` **1.4×**); A3 leads long-context / sustained multi-turn (`cold_longctx` **1.4×**, `multiturn` **1.3×**).
- **Law 1 — Mixed multi-workload (`AD-6`, TTFT-led) → Colocated DP wins**: Keep `MNBT=16384` + `MTP=1`. Shrinking `max_num_batched_tokens 16384 → 4096 → 2048` hits a chunk-invariant `~190ms` ITL floor while cutting `cold_longctx` capacity by **`-30%`** (`2.967 → 2.067 QPS`); disabling MTP lowers `itl99` only `250.4 → 173.7ms` (still `32/32 >120ms`, invariant `176.8/178.9/179.0ms` prefill stall) while slowing decode (`TPOT95 12.8–19 → 27.3–31.5ms`).
- **Law 2 — Strict-ITL (`<=120ms`) + heavy-prefill RAG/vision → PD disaggregation wins decisively**: On the identical A3 16 Dies (`4P+12D`, `MooncakeConnectorV2` + `rsi-pd-router`, MTP=1 on both sides, `max_tokens=512` giving `trunc 0.00`), `hot_manual_rag` jumped **`0 → 46.03 QPS`** (`SLA 3.2% → 100%`, `itl99 250.4 → 23.8–47.5ms`, `0/1,381 >120ms`, `2.40 kW`, `3,806,955 tok/MW`, throughput-saturated rather than SLA-bound); same-cluster `short_fc_online` held **`3.87 QPS` @ `SLA 100%` (`itl99 23.8ms`)**. Mechanism: P-side `APC hit 85.1%` / `KV usage 3.8%`; D-side `external prefix hit 99.7%`, KV transfer `48.5MB / 1.05ms / 193 ranges`, MTP accept `72.5%` (`1.73`).
- **Measurement caveats**: Under PD routing, `usage.cached_prompt_tokens` stays `0` (router does not backfill this field even when server-side APC is `85.1% / 99.7%`); on A3 `>=32 QPS` high load, DSMI cross-check cleanly triggers `npu-smi-fallback` (`2.40 kW` valid).
- **`v3.1` true `10.3K` RAG scaling (`W0058`, correcting `W0057`)**: With 39 recall bulletins (`34.2K` chars shared prefix → `~10.3K` total `prompt_tokens`; P APC `85–93%`, D ext KV `99.9%`, KV transfer `63.3 MB / 1.63–1.72 ms / 314 ranges`), `4P+12D` reaches **`eff 43.73 QPS`** (`ach 44.00 QPS`, `5.467/card`, `SLA 99.4%`, `itl99 48.1ms`, `0/1,320 >120ms`, `2.30 kW`, `4.06M tok/MW`) before `in_flight=256` hits the router `max_slots=256` cap. This **explicitly corrects the `W0057` `1/token` hypothesis**: under high APC hit rates, RAG capacity is nearly length-invariant (`~2.3K → 46.03 QPS`, `~10.3K → 43.73 eff / 44.00 ach QPS`) because APC absorbs the shared prefix.
- **`v3.1` `16.3K` `cold_longctx_hol` (`W0057` colocated vs `W0058` `4P+12D` forensic caveat)**: Colocated DP is ITL-spike limited at **`2.90 QPS`** (`0.363/card`, `ttft95` flat `~1,420ms`). Under `4P+12D`, `W0058` reached **`eff 18.83 QPS`** (`ach 19.67 QPS`, `2.354/card`, `SLA 95.8%`, `itl99 35.5ms`, `0/590 >120ms`) on the `1:3` HOL mixed workload; however, forensic audit confirmed this `W0058` run operated in a **`68.5%` block-level APC reuse state** (caused by 64-dossier/120-spec wrap-around plus cross-point `/reset_prefix_cache` non-eviction on P-side KV blocks — **NOT true `0%` APC**), and its `trunc=0.75` came 100% from short-cmd `max_tokens` caps while `16.3K` long docs had `0%` truncation. True `0%` APC `cold_longctx_hol` ceiling is pending `W0059` after the zero-salt paragraph-permutation & per-probe seed fix.
