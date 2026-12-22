---
name: intel-and-kb-loop
description: Synchronize frontier intelligence sources, watch upstream PR reviews, deduplicate hypotheses against indexed knowledge bases, publish validated artifact PRs, and enforce open-source prior-art attribution. Use when auditing PRs, planning next hypotheses, or writing back results.
---

# Frontier Intel, Upstream PRs & KB Write-Back Loop

## 1. Pre-Experiment Intel & Knowledge Deduplication
1. Run `python3 intel_sources/sync_intel.py sync && python3 intel_sources/sync_intel.py prune` (with proxy/token env when accessing external feeds) to update mirrors, PR/issue deltas, and retirement/probation status across curated S/A/B sources. On a fresh session lacking an active `0 */6 * * *` intel/PR/heartbeat cron (`manage_task list`), automatically restore it with `schedule(CronExpression="0 */6 * * *", IsDaemon=true)`.
2. Inspect `## [UPSTREAM PR WATCH]` first in `intel_digest_latest.md`: resolve any `[ACTION REQUIRED]` reviewer comments, CI failures, or DCO issues before starting new speculative sweeps.
3. Consult `knowledge/KNOWLEDGE_INDEX.json` (`K01` `open-op-wiki`, official vLLM/CANN recipes `K03`–`K06`; `K02` is retired) and campaign `TACTICS.md` before launching hardware runs so known discards and covered upstream commits (`cd01a021ee`) are never re-tested blindly.

## 2. Prior Art & Open-Source Attribution Compliance
- Before opening any external RFC, issue, PR, or landing upstream-inspired optimizations (`RedRSI-Serve`, `RSInfer`, `μSmith`, `vllm-ascend` PRs), verify Apache-2.0 / MIT / `NOTICE` compatibility.
- Explicitly cite the upstream repo, mechanism, and original authors in both module docstrings and PR/RFC text, clearly separating prior art from incremental contributions.

## 2.5 Upstream Resource Leverage 3-Step Loop (Mandatory Before/After Every External PR)
1. **Pre-Code Collision Triage (`0` NPU hours)**: Query `is:pr is:open` on the target upstream repo for the target files/keywords before writing code. Classify active upstream PRs into Bucket A (wait for upstream merge rather than duplicating); submit external PRs only for zero-conflict incremental wins or clearly orthogonal paths.
2. **Pre-Submit Zero-NPU Upstream UT + Lint Gate (`0` NPU hours)**: Bind-mount modified files into the matching upstream image (e.g., `nightly-main-a3` with `TORCH_DEVICE_BACKEND_AUTOLOAD=0` and `--init` when process-group tests run) to execute the full upstream `tests/ut/` suite and `ruff check` (line length, style) *before* opening the PR. Catch regressions, planner invariants, and formatting issues locally in `<30s`.
3. **Post-Submit 15-Minute CI & Bot-Review Closure**: Register every newly opened PR in the 15-minute upstream watch loop immediately; resolve CI failures (`ruff`, UT) and address automated reviewer comments (e.g., `gemini-code-assist`, Codex) plus resolve their review threads promptly so human maintainers see 100% green CI and zero unresolved threads.

## 3. Milestone Write-Back & Sanitization
- Do **not** spam fragmented KB PRs per sub-step; batch clean milestone articles and verified discard ledgers into `K01` (`open-op-wiki`, **strictly private — never mention `open-op-wiki` in any external repo, PR, doc, or commit**):
  1. **Harvest Session (`harvest/*` only)**: Based on latest `origin/main` in an isolated temporary worktree (never directly on `main` or inside a business repo), generate sanitized Markdown on `harvest/<YYYY-MM-DD>-<slug>`, run `python3 scripts/check_kb.py` (`0 errors`), verify `git diff` sanitization, and push `harvest/<YYYY-MM-DD>-<slug>` to `lightnateriver/open-op-wiki` (opening a PR on the upstream private repo).
  2. **Review & Direct `main` Merge (320-vCPU main-agent review session only, confirmed 2026-12-17)**: Authorized to merge validated `harvest/*` PRs directly into `lightnateriver/open-op-wiki` `main` after completing the full `open-op-wiki/README.md` pre-merge checklist (isolated worktree, `python3 scripts/check_kb.py` 0 errors, schema/conflict/duplicate/desensitization audit, and a concise review summary). The 192-vCPU assist host remains read-only.
- Sync sanitized orchestration updates into `infer-rsi-lab` and verify `python3 scripts/audit_repo.py` exits `0` before pushing.
- **GitHub Write-Back Scope**: Keep GitHub tokens and pushes (`infer-rsi-lab`, `open-op-wiki`, upstream PRs) strictly on the authorized Mac workstation; test hosts without GitHub access push code/docs only to GitCode (`feat/qwen4-opt`) and wait for explicit GitHub enablement before syncing.
- Maintain git commit redlines everywhere: `<= 2000` changed lines per commit, message matching `^(feat|fix|docs|style|refactor|perf|test|chore|build|ci|revert): .{15,100}$` (no scope), zero IPs/credentials/local paths/UUIDs.
