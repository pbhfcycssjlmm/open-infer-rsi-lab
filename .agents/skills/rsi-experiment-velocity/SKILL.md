---
name: rsi-experiment-velocity
description: Accelerate inference optimization experiments via AST Rung hot-swap routing, cross-container persistent compile caches, 60s fail-fast probing, and atomic one-shot arm runners. Use whenever planning, modifying, or launching NPU/GPU performance experiments.
---

# RSI Experiment Velocity Loop

Empirical campaign telemetry shows **~79%** of multi-track machine time goes to **(1) full benchmark sweeps (~33%)**, **(2) fragmented subagent polling (~26.1%)**, and **(3) cold container boot & compilation (~20%)** — while `msprof` / `Plan Mode` take `< 0.5%` and `4.5%` wall-clock respectively. Eliminate waste at the source with a strict 5-stage funnel:

## 1. Classify Before Booting (`hotswap_ctl.py classify`)
- Run AST Action Ladder classification on every patch before touching hardware (`0s` CPU cost):
  - **Rung 0–4 (`hot_probe` / `hot_fast` / `hot_graph` / `hot_state`)**: Reuse a resident `--enable-hotswap` (`VLLM_ASCEND_ENABLE_HOTSWAP=1`) server and apply via `hotswap_ctl.py` (**~0.1–8.5s** ACLGraph pool regen instead of 6–15m reboot).
  - **Rung 5–6 (`cached_proc` / `cold_engine`)**: Topology/env/C++/startup edits that must restart — **always** mount host persistent compile caches (`QWEN4_PERSIST_CACHE_ROOT` -> `TRITON_CACHE_DIR`, `VLLM_CACHE_ROOT`, `TORCHINDUCTOR_CACHE_DIR`, `ASCEND_CACHE_PATH`, isolated per topology tag).

## 2. Fail-Fast Funnel (`CPU UT` -> `30s delta_p` -> `60s` Fail-Fast -> Full Suite)
1. **CPU UT** (`TORCH_DEVICE_BACKEND_AUTOLOAD=0` + `--network none`): catch syntax/import/guard bugs off-device.
2. **`30s` `delta_p` screen**: reject silent numeric drift or `early_eos` before spending throughput minutes.
3. **`60s` Fail-Fast Probe** (`qwen4_ablation_bench.py --suite failfast_60s --failfast-ref <baseline.json>`): runs lightweight `ff_c1_4k` + `ff_c16_decode`. If throughput/TPOT regresses `> 3.0%` or errors/`early_eos` appear, **exit code `42` aborts immediately** instead of running 15-min QPS sweeps.
4. **Full Suite 1 + Suite 2 + Final MME Gate**: only executed on arms that survive Stage 3; full `2,374`-Q MME (`<= 3.0%` drop) certifies milestone winners.

## 3. Atomic One-Shot Server Runner (Kill Polling Overhead)
- Drive every arm through a single atomic server-side wrapper (`tools/mm_bench/run_atomic_arm.sh`): `[boot/hotswap] -> failfast_60s -> suite1 -> suite2 -> arm_summary.json + arm.done`.
- Subagents schedule **one coarse callback** (e.g. `8–12 min` for fail-fast + suite, or waiting on the atomic runner) instead of 3-minute `npu-smi`/log polling loops.
- Detailed benchmarks and timing data live in [EXPERIMENT_VELOCITY_PROTOCOL.md](../../governance/EXPERIMENT_VELOCITY_PROTOCOL.md).
