# Agent Engineering Contract (`open-infer-rsi-lab`)

> **Core Mission**: Build high-quality LLM inference cloud services backed by an automated optimization engineering system — hardware-agnostic, evidence-driven, and lossless by default. See [PHILOSOPHY.md](PHILOSOPHY.md) for top-level engineering principles.

## 1. Execution Model (Single Agent, Local or SSH Multi-Host)
- One Agent directly manages the user's 1 or more servers via local shell or SSH.
- Always probe real hardware first (`npu-smi info` / `nvidia-smi`, CPU, Host DRAM, disk space, driver/runtime versions) before choosing an inference stack or optimization plan.
- Persist discovered hardware, target model, scenario, and SLA selections into `workspace_profile.json` (template: `configs/workspace_profile.example.json`) so the adaptive live console (`infer-rsi ops live-dashboard`) and benchmark tooling automatically reflect the real environment.
- Branch naming convention on forked repositories: **`<hardware>/<model>`** (e.g., `a3/qwen4-35b-a3b`, `a5/deepseek-v3`, `h100/qwen3-32b`).

## 2. Core Engineering Guardrails
- **Hardware-Neutral by Default**: Never assume Atlas A3 or Qwen4 unless probed/selected. On Atlas A3 + `Qwen4-35B-A3B`, prioritize the proven stable pure-native stack in [docs/a3_qwen4_reference_guide.md](docs/a3_qwen4_reference_guide.md). On Atlas A5, NVIDIA GPUs, or other models, consult `open-op-wiki/wiki/hardware/` and `infer-rsi hardware-sizing` to generate a tailored optimization plan.
- **Same-Host A/B Isolation**: Never mix baseline and candidate metrics across different host/driver profiles. Always warm up target batch/image shapes and reset prefix caches between arms.
- **Accuracy & Opt-In Safety**: Default-on optimizations must be accuracy-lossless; any lossy quantization or aggressive trade-off must remain explicitly opt-in.
- **Knowledge Loop (`open-op-wiki`)**: Before launching expensive experiments, query `open-op-wiki` (`python3 scripts/query_kb.py`) to avoid repeating known dead ends. After verified breakthroughs or negative boundaries, harvest sanitized Markdown cases back into your `open-op-wiki` fork (and PR upstream if helpful).
- **Sanitization**: Never commit private IPs, hostnames, credentials, tokens, or local absolute home paths into any repository.

## 3. Atomic Skills (Load On Demand)
- `.agents/skills/rsi-experiment-velocity/SKILL.md`: Fast experiment iteration (compile cache persistence, 60s fail-fast probing, atomic arm runners).
- `.agents/skills/intel-and-kb-loop/SKILL.md`: 31-source frontier intelligence sync (`knowledge/sync_intel.py`), deep analysis, and `open-op-wiki` harvest loop.
- `.agents/skills/ascend-kernel-opt/SKILL.md`: Ascend NPU profiling, tiling, and kernel optimization workflow (when running on Ascend hardware).
- `.agents/skills/exec-ppt-report/SKILL.md`: Standalone executive HTML progress reports.
- `.agents/skills/ponytail-audit/SKILL.md`: Read-only codebase anti-bloat and quality audit.
