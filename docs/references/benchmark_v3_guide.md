# Benchmark v3 Reproduction & Architecture Guide

> **Audience**: Customers evaluating inference capacity/SLO frontiers and developers reproducing or extending Benchmark v3.
> **Core KPI**: `Max Goodput / Card @ SLO` (`max_goodput_per_card_at_slo`) and `Max Concurrent Users @ SLO` (`max_concurrent_users_at_slo`), with physical power (`tok/MW`) decoupled as independent telemetry.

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
| `cold_longctx_hol` | **NHTSA Real Recalls & Complaints** (`nhtsa-cold`) | US Federal Public Domain (`17 U.S.C. § 105`) | Unique 16K–24K dossiers, **0% byte-0 prefix overlap**, zero filler. |
| `hot_manual_rag` | **NHTSA Recall Compendium + Owner Complaints** (`nhtsa-rag`) | US Federal Public Domain (`17 U.S.C. § 105`) | **100% identical byte-0 `shared_prefix`** (zero salt) + dynamic complaint tail. |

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

# 2. Build 16K-24K unique automotive cold long-context dossiers (0% byte-0 prefix overlap)
python3 -m infer_rsi.bench.dataset_adapters \
  --format nhtsa-cold --src data/nhtsa_raw.json --dst data/cold_longctx.jsonl --max-items 64 --target-chars 24000

# 3. Build byte-0 shared NHTSA recall RAG (100% shared byte-0 prefix, zero salt)
python3 -m infer_rsi.bench.dataset_adapters \
  --format nhtsa-rag --src data/nhtsa_raw.json --dst data/hot_rag.jsonl --shared-prefix-chars 10000 --max-items 64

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

## 6. Live Hardware Frontier Matrix (Pending Hardware Backfill)

> **Status**: Live Benchmark v3 frontier sweeps are currently executing on target clusters. No synthetic or estimated numbers are filled here; metrics will be backfilled strictly from archived `pareto_sweeper` Run-Manifests.

| Hardware Profile | Topology | `short_fc_online` | `hot_manual_rag` | `cold_longctx_hol` | `multiturn_chat` | Power Backend |
|---|---|---|---|---|---|---|
| `atlas_a3_910c_8die` | DP8 / PD | *Pending live backfill* | *Pending live backfill* | *Pending live backfill* | *Pending live backfill* | `libdcmi.so` / `libdrvdsmi_host.so` (dual-die dedup) |
| `atlas_a5_950dt_8die` | DP8 (`LBHNC`) | *Pending live backfill* | *Pending live backfill* | *Pending live backfill* | *Pending live backfill* | `libdrvdsmi_host.so` (single-die guard) |
| `nvidia_h800_141g_8die` | DP8 / PD | *Pending live backfill* | *Pending live backfill* | *Pending live backfill* | *Pending live backfill* | `nvidia-smi` |
