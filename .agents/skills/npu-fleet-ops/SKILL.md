---
name: npu-fleet-ops
description: Safely claim, isolate, verify, and release Ascend Atlas A3 (910C) NPU dies and containers across concurrent agents. Use before touching any hardware die, container, launcher, or CPU unit-test container.
---

# NPU Fleet & Container Operations

## 1. Pre-Flight & Shared-Host Coexistence (Non-Negotiable)
- Never trust stale lease files alone. Before claiming any Die on target hardware, inspect live `npu-smi info` and `docker ps` plus the active lease ledger (`a3_leases.json`).
- **Use Idle Dies Immediately (No 90-Minute Cooldown)**: The legacy 90-minute cooldown window on the 320-vCPU 910C host is **cancelled** (per user directive `2026-12-16`). Whenever live `npu-smi info` shows idle Dies with sufficient free HBM, claim and use them immediately. If all 16 Dies are currently occupied by external jobs, wait without contesting until idle Dies free up.
- **Never Touch or Inspect External Containers/Processes (Strict Privacy)**: Check Die availability strictly via `npu-smi info`. Only manage containers created with our own track prefix (`rsi-r11-*` / `rsi-w2-*`). **Never** inspect, stop, kill, or disturb any external user's containers, processes, scripts, or paths.

## 2. Dynamic On-Demand Die Leases
- Claim **only** the exact Dies actively used by the current step (`active_dies`, ports, workdir, container name, `phase`).
- Respect concurrency caps (keep campaign footprint `<= 8` Dies unless explicitly expanded).
- Release containers, scratch remote dirs (`<remote_workdir>`), and reset lease status to `"idle"` immediately on completion or abort.

## 3. Mandatory Container & Environment Hygiene
- **Every `docker run` (including `--rm` CPU unit-test runs) MUST set `--name <prefix>-<tag>`**. Never spawn anonymous containers.
- **Zero-NPU UT Containers (Including Upstream PR Pre-Flight)**: Run `pytest` inside `--init --rm --name <prefix>-ut --network host -e TORCH_DEVICE_BACKEND_AUTOLOAD=0` (or `--network none` where bridge/isolation is supported) without `--device` flags so CPU verification never occupies or disturbs NPU cards. Leverage upstream images (`nightly-main-a3` / frozen `G0`) via read-only bind mounts to execute upstream `tests/ut/` and `ruff` checks in `<30s` at zero NPU cost before opening external PRs.
- **Qwen4 on Atlas A3 Hard Guards**:
  - **Hardware & Software Stack Fingerprint First**: Always run `preflight_env.sh` (`npu-smi` chip/FW + HDK `version.info` + CANN version + `nproc`/NUMA nodes) on a new host. Same HDK (`25.5.1`) does NOT imply identical host topology (e.g., `192`-vCPU vs `320`-vCPU A3 drops `20 -> 12` vCPU/die): never hardcode 320-core CPU sets (`VLLM_ASCEND_MM_SIDECAR_P6_CPU_SET`), cap `OMP_NUM_THREADS <= 4`, and never copy `910B1` (`dav-2201`) AscendC binaries onto `910C` without re-porting and MME re-verification.
  - **Atlas A3 HDK Upgrade Runbook (`25.5.1 / C23` + matching `7.8` Firmware for Container CANN `9.3.0`)**: When upgrading an Atlas A3 host from older HDK (e.g., `24.1.rc3.7 / C19`), follow `infer-rsi/docs/source/developer_guide/ascend_a3_hdk_25_5_1_upgrade_runbook.md` (also mirrored in `open-op-wiki/playbooks/ascend-a3-hdk-upgrade.md`): CANN `9.3.0` is container-bundled; overwrite install is firmware-first then driver `--full --quiet --nox11 --install-for-all`; accept driver `exit 2` ONLY when all 3 predicates hold (`100%` + `Installation status updated successfully` + `.ko`/`version.info` updated); budget 12 min for reboot (`~8m18s` measured to `npu-smi` ready).
  - Omit `--chat-template` (native Qwen4 chat encoding rejects external Jinja templates with HTTP 400).
  - Keep `--no-enable-prefix-caching` unless verified aligned; set `GBSA_PAGE_SIZE=128` for PD (`HCCL_BUFFSIZE=1024`, `ASCEND_ENABLE_USE_FABRIC_MEM=1`).
  - Set `QWEN4_PERSIST_CACHE_ROOT` (isolated per topology tag) when launching containers so `TRITON_CACHE_DIR`, `VLLM_CACHE_ROOT`, `TORCHINDUCTOR_CACHE_DIR`, and `ASCEND_CACHE_PATH` survive container rebuilds.
  - Use explicit host credentials from the workspace-private infra memory file (`infra_machines.md` outside Git); never embed IPs, hostnames, passwords, or local paths in code or docs.

## 4. New-Host Onboarding: Placeholder vs Real Human Workload Classification
- Whenever boarding a **newly acquired host** (`new1`, `new2`, etc.) whose `npu-smi info` shows occupied dies, run `python3 infer-rsi-lab/scripts/classify_npu_procs.py` before claiming or yielding any die.
- **Asymmetric Fail-Safe 5-Signal Rule** (`cmdline`, `supervisor/cron/systemd`, `container`, `listening ports`, `open weight/dataset FDs` + `interactive TTY`):
  1. **`IDLE`** (no PID, HBM `< 6000 MB`): safe to claim directly.
  2. **`REAL_HUMAN_WORKLOAD`** (ANY real-workload signal: `vllm`/`train`/serving port/open `.safetensors`/interactive TTY/non-placeholder container): **HARD REDLINE — NEVER STOP, KILL, OR DISTURB!**
  3. **`VERIFIED_PLACEHOLDER`** (`>= 2` independent placeholder signals such as `placeholder`/`occupy_task` cmdline + `cron`/`npu-stress-watchdog.service` supervisor AND zero real-workload vetoes): **NEVER disable the host's native occupy daemon/cron**; yield ONLY target experiment dies via its native `reserve.txt` / single-die release on an exclusive host so unused dies stay protected against external preemption.
  4. **`UNKNOWN_DO_NOT_TOUCH`** (ambiguous / `< 2` placeholder signals): treat identically to `REAL_HUMAN_WORKLOAD` and confirm with the host owner before acting.
- **Keep Auto-Occupy Alive**: Never stop an existing native occupy daemon; if an exclusive host has NO native occupy daemon, deploy the safe idle-only guard (`reserve.txt` + `npu-smi` idle check).
