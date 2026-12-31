# End-to-End 6-Stage R&D Ecosystem Chain (`rd_ecosystem_chain.md`)

> **Core Contract**: Every active tool in [`SCRIPT_REGISTRY.json`](../../infer_rsi/ops/SCRIPT_REGISTRY.json) MUST belong to one canonical lifecycle stage (`S0–S5`), state **why it exists** (`why_it_exists`), name its **downstream consumers** (`downstream_consumers`), and emit **auto-default `tool_kb_profile_v1` telemetry** (no dead corners, no opt-in blind spots). Unit tests in `tests/test_tool_kb_profiler.py` fail CI if any active tool breaks this contract.

## 0. Top-Level Three-Repository Architecture (Integrator × Knowledge × Control Plane)

```mermaid
flowchart TB
  TT["Task-Tree-For-Agent-And-Human<br/>Control Plane & Human-Agent Bus"]
  LAB["open-infer-rsi-lab (Integrator)<br/>S0-S5 Execution, Bench v3, Gates, Profiler"]
  WIKI["open-op-wiki<br/>Cross-HW Physics, Decision Tree, Negative Registry"]
  FW["Target Frameworks & Hardware<br/>vllm-ascend / vllm / Router / A3 / A5 / H800"]

  TT -- "Focus / Handles / Watchers / Inbox" --> LAB
  LAB -- "tt ext Cards / PreInvocation Alerts / Checklists" --> TT
  WIKI -- "Priors / Playbooks / Retired Flags (S0, S3)" --> LAB
  LAB -- "Verified Findings & KB Hit/Decay Telemetry (S4, S5)" --> WIKI
  LAB -- "Opt-in Patches, Benchmarks, PR Backport Guard" --> FW
  FW -- "Live Metrics, Profiles, Power Telemetry" --> LAB
```

| Repository | Top-Level Role | Why It Exists (Unique Responsibility) | Exact Integration Contract |
|---|---|---|---|
| **`open-infer-rsi-lab`** | **Integrator & Execution Hub** | Unifies `S0–S5` (30 active auto-profiled tools), Benchmark v3, 6 anti-gaming gates, and `tool_kb_profiler` into one reproducible SDK so experiments, audits, and upstream PR sync never fragment into ad-hoc scripts. | Consumes priors from `open-op-wiki` (`S0/S3`) and directives from `Task-Tree`; emits Run-Manifests, opt-in patches, and `pr_backport_guard` checks toward frameworks/hardware; pushes `tt ext` telemetry cards & differential alerts back to `Task-Tree` (`S5`). |
| **`open-op-wiki`** | **Knowledge Base (Physics & Memory)** | Stores reusable cross-hardware/cross-model physics laws, symptom decision trees, playbooks, and negative-result registries so neither humans nor agents repeat dead ends. | Feeds `S0/S3` (`launch_lint`, `rsi_diagnose_and_prescribe`) with priors & retired flags; receives strictly sanitized, verified positive/negative outcomes from `S4/S5` and is monitored by `tool_kb_profiler` for query hits, citations, and zero-hit decay. |
| **`Task-Tree-For-Agent-And-Human`** | **Control Plane & Human-Agent Bus** | Provides a Git-native multi-track task tree, compaction-proof focus/preemption stack, async handle liveness & anti-zombie guards, managed-agent routing, and the live `:8787` UI/annotation bus across humans and concurrent agents. | Schedules `S0–S5` execution via `tt ready`/`claim`/`run` and enforces structured `--check-item` gates before `tt done`; ingests read-only status cards (`tool_kb_profile`, fleet guards) via `tt ext` and triggers zero-token alerts via `preinvoke-alert`. |

---

## 1. Six-Stage Execution Loop Inside `open-infer-rsi-lab`

```mermaid
flowchart LR
  S0["S0 · Fleet & Env<br/>Image, RAM, Overlay, Lint"]
  S1["S1 · Serving & Corpora<br/>RR Proxy, Real AD Datasets"]
  S2["S2 · Bench & Frontier<br/>Pareto, CC v2.1, Trace, Elasticity"]
  S3["S3 · Diagnose & Model<br/>Roofline, Capacity, Profile, Hotspot"]
  S4["S4 · Ablate & Verify<br/>Single-Var A/B, Conf, 6 Gates"]
  S5["S5 · Evolve & Govern<br/>Backport, Adoption, Profiler Loop"]
  S0 --> S1 --> S2 --> S3 --> S4 --> S5 --> S0
```

## 1. Active Tools by Stage (30/30 Auto-Profiled: 26 `.py` + 4 `.sh`)

| Stage | Tool ID | Why It Exists (Pain Solved) | Downstream Consumers |
|---|---|---|---|
| **S0 · Fleet & Env** | `daily_image_lifecycle` | Discovers upstream nightly images, tracks smoke verdicts, and prunes stale tags safely. | `device_boot_guard`, `a3_cc_ladder`, `a5_cc_ladder`, `h800_cc_ladder` |
| **S0 · Fleet & Env** | `device_boot_guard` | Auto-detects GPU/NPU visible-device env vars and verifies host RAM before multi-engine boot. | `launch_lint`, `a3_cc_ladder`, `a5_cc_ladder`, `h800_cc_ladder` |
| **S0 · Fleet & Env** | `overlay_source_tree` | Safe atomic source overlay onto baseline images without rebuilding containers. | `launch_lint`, `fast_ablation_runner` |
| **S0 · Fleet & Env** | `launch_lint` | Static pre-flight blocker catching missing env vars, proxy backlog, and retired flags before NPU boot. | `starter_rr_proxy`, `a3_cc_ladder`, `a5_cc_ladder`, `a5_dsv41_cc_ladder`, `h800_cc_ladder` |
| **S1 · Serving & Corpora** | `starter_rr_proxy` | Zero-dep N-replica Round-Robin HTTP proxy fixing silent SLA killers (pool starvation, SSE buffering). | `pareto_sweeper`, `cc_stage_score`, `cc_fair_sweep`, `trace_replay` |
| **S1 · Serving & Corpora** | `dataset_adapters` | Builds 100% open automotive corpora (NHTSA public-domain recalls/complaints, COVESA multi-turn) with zero byte-0 salt. | `pareto_sweeper`, `cc_stage_score` |
| **S1 · Serving & Corpora** | `ad6_corpus` | Validates and packages PandaSet CC BY 4.0 real multi-camera AD-6 vision bundles before `t0`. | `cc_stage_score`, `pareto_sweeper`, `verify_submission` |
| **S2 · Bench & Frontier** | `pareto_sweeper` | Benchmark v3 open-loop SLO capacity cliff finder (`vllm bench serve` / `aiperf` / builtin + `.so` power). | `verify_submission`, `saturation_probe`, `tool_kb_profiler` |
| **S2 · Bench & Frontier** | `cc_stage_score` | CC-Bench v2.1 commercial composite scorer (SLA 60% / throughput 25% / efficiency 15%) with APC reset & Manifest archive. | `verify_submission`, `confidence_precheck`, `saturation_probe` |
| **S2 · Bench & Frontier** | `cc_fair_sweep` | Unified multi-concurrency & NPU/GPU physical-power sweep driver (`--power-source auto\|npu\|gpu`). | `verify_submission`, `confidence_precheck` |
| **S2 · Bench & Frontier** | `trace_replay` | Replays real public Mooncake FAST'25 traces to validate prefix-cache and scheduling gains under production skew. | `verify_submission`, `saturation_probe` |
| **S2 · Bench & Frontier** | `cc_elasticity_bench` | Measures resilience under sudden bursts, tenant churn, and failover stress beyond steady-state throughput. | `verify_submission`, `rsi_diagnose_and_prescribe` |
| **S2 · Bench & Frontier** | `a3_cc_ladder` | Parameterized Atlas A3 (910C) multi-slot Run-Spec runner with automatic cleanup & `EXIT` telemetry. | `cc_stage_score`, `cc_elasticity_bench`, `verify_submission` |
| **S2 · Bench & Frontier** | `a5_cc_ladder` | Parameterized Atlas A5 (950DT) Run-Spec runner with automatic cleanup & `EXIT` telemetry. | `cc_stage_score`, `cc_elasticity_bench`, `verify_submission` |
| **S2 · Bench & Frontier** | `a5_dsv41_cc_ladder` | Parameterized Atlas A5 DeepSeek-V4.1-Flash DP8 & 1P+1D PD Run-Spec runner with `EXIT` telemetry. | `cc_stage_score`, `verify_submission` |
| **S2 · Bench & Frontier** | `h800_cc_ladder` | Parameterized NVIDIA H800 DP8 / NixlConnector PD Run-Spec runner with `EXIT` telemetry. | `cc_stage_score`, `verify_submission` |
| **S3 · Diagnose & Model** | `empirical_roofline` | Single-die silicon micro-bench measuring achievable GEMM/MoE/HBM bandwidth to calibrate realistic headroom. | `prefill_capacity_model`, `cc_stage_score`, `rsi_diagnose_and_prescribe` |
| **S3 · Diagnose & Model** | `prefill_capacity_model` | Analytical prefill throughput & TTFT capacity estimator preventing wasted blind cluster sweeps. | `saturation_probe`, `pareto_sweeper` |
| **S3 · Diagnose & Model** | `saturation_probe` | Closed-loop AIMD/bisect concurrency probe that locks the knee before full benchmark rounds. | `cc_stage_score`, `pareto_sweeper` |
| **S3 · Diagnose & Model** | `reprofile_4regime` | Apples-to-apples Control vs Candidate 4-regime full-length warmup & hardware pipe profiler. | `online_npu_profile_diagnose`, `rsi_diagnose_and_prescribe` |
| **S3 · Diagnose & Model** | `online_npu_profile_diagnose` | Zero-restart `/start_profile` trigger + delayed-flush retry + Top-K AiCPU/D2H hotspot parser. | `source_hotspot_locator`, `rsi_diagnose_and_prescribe` |
| **S3 · Diagnose & Model** | `rsi_diagnose_and_prescribe` | Maps measured bottlenecks to ranked next optimization hypotheses linked to KB priors. | `fast_ablation_runner`, `parallel_min_unit_ablate` |
| **S3 · Diagnose & Model** | `source_hotspot_locator` | Resolves profiled kernel/op hotspots straight to exact framework source files and lines. | `fast_ablation_runner`, `overlay_source_tree` |
| **S4 · Ablate & Verify** | `fast_ablation_runner` | Single-variable anti-confounding A/B funnel enforcing fail-fast probes and immutable experiment ledgers. | `confidence_precheck`, `pr_backport_guard` |
| **S4 · Ablate & Verify** | `parallel_min_unit_ablate` | Computes minimum viable die slice and runs multiple independent arms in parallel on idle fleet dies. | `confidence_precheck`, `cc_stage_score` |
| **S4 · Ablate & Verify** | `confidence_precheck` | Quantifies run-to-run variance and stops wasteful dice-roll reruns before promoting a candidate. | `verify_submission`, `tool_adoption_audit` |
| **S4 · Ablate & Verify** | `verify_submission` | Six hard anti-gaming gates (provenance, cluster parity, APC reset, `enable_thinking=false`, MME gate). | `pr_backport_guard`, `tool_kb_profiler` |
| **S5 · Evolve & Govern** | `pr_backport_guard` | L1/L2/L3 drift guard verifying upstream PR review fixes stay synced across downstream repos. | `self_audit`, `daily_image_lifecycle` |
| **S5 · Evolve & Govern** | `tool_adoption_audit` | Real-time discipline logger, 6 mechanical anti-cheat traps, and friction feedback reporter. | `tool_kb_profiler`, `self_audit` |
| **S5 · Evolve & Govern** | `tool_kb_profiler` | Auto-default multi-source, deduped telemetry & 4-quadrant evolution engine (`P0/P1/Stale-P2` hard gates). | `self_audit`, `SCRIPT_REGISTRY`, `S0_FLEET_ENV` |

## 2. Internal Libraries & Deprecated Tools (Zero Ambiguity)

- **Internal Libraries (invoked by registered tools/tests, not standalone CLI stages)**:
  - `infer_rsi/ops/rs_config_patch.py`: shared RouteServer YAML preset patcher used by `a3_cc_ladder.sh` and `a5_cc_ladder.sh`.
  - `infer_rsi/bench/pd_router_sim.py` & `infer_rsi/advisor/d_slack_stability.py`: zero-NPU discrete-event PD simulator & stability verifier used in unit tests and offline policy ablations.
- **Deprecated Entries (kept read-only for historical manifest reproduction, blocked from execution by `verify_registered_script`)**:
  - `cc_bench_v1_1` -> use `cc_stage_score` (v2.1) or `pareto_sweeper` (v3).
  - `gpu_fair_sweep` -> use `cc_fair_sweep --power-source gpu`.
  - `a5_2die_reprofile_ab` -> use `a5_cc_ladder` or `pareto_sweeper`.

## 3. Auto-Default Telemetry & Evolution Closure Contract

1. **Zero opt-in blind spots**: All 26 active Python tools auto-record to `.local_private/state/tool_kb_profile.jsonl` outside test runners (`INFER_RSI_PROFILE_LOG=0` disables; unit tests force `0`). All 4 active `.sh` runners emit `tool_kb_profiler record` inside their `EXIT` trap without clobbering container cleanup.
2. **Multi-source dedup**: `discover_profile_logs()` merges `state/` + `results/**/` (excluding `scratch/`) and deduplicates by `trace_id`. Unattributed `actor_model="unknown"` never hijacks strong-model ranking.
3. **Closed-loop escalation**: `self_audit.py` and the `:8787` Task-Tree plugin escalate unconsumed `P0` (`must_fix`), `P1` (`should_fix`), and `>= 100`-call `P2` anti-rot/outgrew actions (`should_fix: STALE_TOOL_ROT_UNCONSUMED`) until deleted, marked `deprecated`, or justified via `tool_kb_profiler consume`.
