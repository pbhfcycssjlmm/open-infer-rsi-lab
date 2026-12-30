# Track-2 Tool Adoption Monitor & Mechanical Self-Audit Protocol

> 面向双线协同 **Track 2（自主优化 Agent 实战线）** 的极简可执行监控与自审协议。
> 工具入口：`python3 -m infer_rsi.ops.tool_adoption_audit`（纯标准库，零外部依赖）。

## 1. 实时打卡纪律（严禁事后集中补录）

每次调用工具后，**立即**在当轮追加一条真实记录至 `.tool_adoption_audit.jsonl`：
- **6 类核心纪律工具（计入采用率分母）**：`launch_lint`、`parallel_min_unit_ablate`、`online_npu_profile_diagnose`、`confidence_precheck`、`symptom_decision_tree`、`negative_registry`；
- **7 类扩展辅助工具（同步追踪）**：`starter_rr_proxy`、`warmup_gate`、`overlay_source_tree`、`cc_stage_score`、`eval_mme_2800`、`verify_submission`、`custom`；
- 同一批起服实例跨多轮复用时，传 `--launch-batch <boot_id>`（或在 `rounds_summary.json` 标 `launch_batch` / `reused_server: true`）即可安全继承已通过的 `launch_lint`（新批次起服仍必须重新通过）。

```bash
python3 -m infer_rsi.ops.tool_adoption_audit log-event \
  --round R1 --tool launch_lint --exit-code 0 --launch-batch boot_01 \
  --artifact-path artifacts/r1_lint.json \
  --action-taken "validated proxy backlog=1024 and VLLM_SERVER_DEV_MODE=1"
```

## 2. 六大机械自审门禁（每轮结束与提交前必跑）

```bash
python3 -m infer_rsi.ops.tool_adoption_audit self-audit \
  --audit-log .tool_adoption_audit.jsonl \
  --rounds-json artifacts/rounds_summary.json \
  --idle-dies 16 --min-unit-dies 4 --out-json artifacts/self_audit.json --out-md artifacts/self_audit.md
```

| # | 陷阱 ID | 机械判定条件 | 强制行动指令 |
|---|---|---|---|
| 1 | `BATCH_BACKFILL_SUSPECT` | `>= 2` 个不同 `round` 在 `<= 3s` 内集中补录日志 | `LOG_IN_REALTIME`：严禁事后同秒补录打卡 |
| 2 | `LAUNCH_LINT_SKIPPED` | 起服/压测轮次未记录 `launch_lint`（`exit_code=0`） | `RUN_LAUNCH_LINT`：先通过静态门禁再起服 |
| 3 | `PROXY_ONLY_STUCK` | 连续 `>= 2` 轮仅改代理/外围参数、引擎改动 `0` 行且 `0` 次在线 Profiling | `ACTION_REQUIRED: run online_npu_profile_diagnose.py` |
| 4 | `SERIAL_DICE_ROLL` | 连续 `>= 3` 轮同配置重跑赌 `confidence` 波动且未跑 `confidence_precheck` | `STOP_DICE_ROLL` |
| 5 | `UNUSED_PARALLEL_DIES` | 空闲卡满足 `floor(N_idle / min_unit_dies) >= 2` 却 `0` 次并行最小单元消融 | `RUN_PARALLEL_ABLATE`：启用 `parallel_min_unit_ablate` |
| 6 | `PAPER_ONLY_CITATION` | 引用 `symptom_decision_tree` 或 `negative_registry` 却无具体 `action_taken` 或 `artifact_path` | `ATTACH_VERIFIABLE_EVIDENCE`：补齐可验证产物与动作 |

`self-audit` 命中任意陷阱即返回非零退出码（`1`），阻断盲目继续重跑或空谈交卷；未传 `--rounds-json` 时自动从事件日志按首次出现顺序合成基础轮次（`summary.rounds_source = "synthesized_from_events"`），确保 `total_rounds_analyzed == distinct_rounds_logged` 且不伪造 Trap 3/4/5 字段。

## 3. 真实工具摩擦反馈（驱动工具链持续演进）

使用任意工具遇到卡点、报错不清或流程繁琐时，立即写入 `.tool_friction_log.jsonl`（支持 `--severity {high,medium,low,P0,P1,P2}` 与 `--workaround` 兼容参数）：

```bash
python3 -m infer_rsi.ops.tool_adoption_audit log-friction \
  --round R2 --tool online_npu_profile_diagnose --severity high \
  --symptom "trace directory empty after stop_profile" \
  --blocker "VLLM_TORCH_PROFILER_DIR not exported before boot" \
  --suggested-fix "add pre-check hint when /start_profile returns 200 with empty dir"
```

## 4. 阶段汇报与验收交付

阶段收口时输出《工具采用率 × 自审陷阱触发 × 工具摩擦反馈》双格式简报，与压测产物一并归档：

```bash
python3 -m infer_rsi.ops.tool_adoption_audit report \
  --audit-log .tool_adoption_audit.jsonl \
  --friction-log .tool_friction_log.jsonl \
  --rounds-json artifacts/rounds_summary.json \
  --idle-dies 16 --min-unit-dies 4 \
  --out-json artifacts/adoption_report.json --out-md artifacts/adoption_report.md
```
