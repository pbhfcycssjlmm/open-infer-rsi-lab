# Open Infer RSI Lab — 干净生态实战与工具/知识库验证指南（Clean-Slate Ecosystem）

> **分支定位（`arena/clean-slate-ecosystem`）**：本分支是**零历史考题答案、单提交孤儿干净分支**，完整保留 7 域零依赖 `infer_rsi` SDK、**24/24 已埋点注册工具**、`tool_kb_profiler.py` 4 象限分析引擎与全套通用工程协议，仅剔除历史特定模型标定表、私有路由实现与成绩单，并将其替换为「填空 + 更新」模板。
>
> **核心目标**：不仅是冲击更高推理性能/SLA，更是通过独立实战完成三件事——
> 1. **填空**：在真实目标硬件与模型上独立测出基线、拐点、标定表与新实证案例；
> 2. **更新**：把新验证通过的通用规律与踩坑负结果反哺回 `open-op-wiki/wiki/` 与 `cases/`；
> 3. **工具缺陷暴露与演进**：全程开启 `tool_kb_profile_v1` 自动遥测与摩擦日志，暴露工具链缺陷（`TOOL_CEILING_FIX_NOW`）、门禁摩擦（`MODEL_OR_GATE_GAP`）、僵尸工具（`TOOL_ROT_CANDIDATE`）与已毕业脚手架（`MODEL_OUTGREW_TOOL`）。

---

## 一、一键拉齐完整干净三仓生态

```bash
mkdir -p workspace && cd workspace

# 1. 通用 RSI 工具与评测生态（本分支，单提交孤儿）
git clone --single-branch --depth 1 -b arena/clean-slate-ecosystem \
  https://github.com/pbhfcycssjlmm/open-infer-rsi-lab.git

# 2. 跨硬件通用物理机理与症状决策树知识库（单提交孤儿）
git clone --single-branch --depth 1 -b arena/generic-laws-only \
  https://github.com/lightnateriver/open-op-wiki.git

# 3. 持久化任务树与异步句柄治理（防压缩续跑）
git clone --single-branch --depth 1 -b main \
  https://github.com/pbhfcycssjlmm/Task-Tree-For-Agent-And-Human.git

# 4. 校验零外部依赖 SDK 与干净分支单元测试
cd open-infer-rsi-lab
python3 -m unittest discover -s tests -p "test_*.py"
```

---

## 二、开启全栈自动 Profile 埋点（`tool_kb_profile_v1` JSONL）

开工前导出以下 4 个环境变量，即可**零侵入自动记录全部 24/24 注册工具、`infer-rsi` 主 CLI、`open-op-wiki/tools/wiki_gate.py` 与任务树 `tt` 的每次调用**（底层使用 `fcntl.flock` 多进程安全追加，未设置时 `< 1 µs` 零开销）：

```bash
export ARTIFACTS_DIR="$PWD/artifacts"
mkdir -p "$ARTIFACTS_DIR"
export INFER_RSI_PROFILE_LOG="$ARTIFACTS_DIR/tool_kb_profile.jsonl"
export INFER_RSI_ACTOR_MODEL="<your-agent-model-name>"
export INFER_RSI_ACTOR_ROLE="optimizer"
export INFER_RSI_TRACK="clean-slate-arena"
```

### `tool_kb_profile_v1` 记录字段 Schema

| 字段 | 类型 | 说明 |
| :--- | :--- | :--- |
| `schema` | `string` | 固定为 `"tool_kb_profile_v1"` |
| `event_type` | `string` | `"tool"`（CLI/注册工具/wiki_gate 调用）或 `"kb"`（独立知识库读写） |
| `trace_id` | `string` | 16 位十六进制调用追踪 ID |
| `ts_utc` | `string` | ISO-8601 UTC 时间戳（精确到秒） |
| `actor_model` | `string` | 执行该调用的模型名称（取自 `INFER_RSI_ACTOR_MODEL`） |
| `actor_role` | `string` | 角色标识（如 `optimizer` / `verifier`） |
| `track` | `string` | 赛道/任务标签（取自 `INFER_RSI_TRACK`） |
| `tool_name` | `string` | 工具名（注册工具名、`infer-rsi`、`wiki_gate` 等） |
| `subcommand` | `string` | 子命令或动作（如 `query`、`cite`、`self-audit`、`analyze`） |
| `kb_docs` | `list[str]` | 本次查询命中或引用的 `wiki/` 相对路径列表 |
| `duration_ms` | `float` | 本次执行耗时（毫秒） |
| `exit_code` | `int` | 进程/函数退出码（`0` 表示成功） |
| `error_class` | `string` | 非零退出时的异常类名或错误码（成功时为空串） |
| `args_fingerprint` | `string` | 脱敏参数指纹（路径自动折叠为 `<path>`） |
| `artifact_out` | `string` | 产出文件路径（若传入 `--out*`） |
| `outcome_tag` | `string` | 结论标签（`ok` / `cited` / `promoted` / `no_gain` / `error`） |

收口时一键生成 **4 象限工具×知识库剖析报告**：

```bash
python3 -m infer_rsi.ops.tool_kb_profiler analyze \
  --log "$INFER_RSI_PROFILE_LOG" \
  --registry infer_rsi/ops/SCRIPT_REGISTRY.json \
  --wiki-dir ../open-op-wiki/wiki \
  --out-json "$ARTIFACTS_DIR/tool_kb_profile_report.json" \
  --out-md "$ARTIFACTS_DIR/tool_kb_profile_report.md"
```

---

## 三、标准 3 小时工作节律与过程门禁（G1 / G2 / G3）

| 阶段 | 建议时间盒 | 核心动作 | 必用工具 | 出口门禁 |
| :--- | :--- | :--- | :--- | :--- |
| **Phase 0 · 体检与查库** | `0:00–0:20` | 探测硬件/空闲卡/显存/镜像摘要；查阅硬件卡、症状决策树与负面清单；过静态 Lint | `device_boot_guard` · `wiki_gate.py` · `launch_lint` · `overlay_source_tree` | **G1（启动与基线真实性）**：`launch_lint` 0 错；起服前零残留进程；完成未计分预热轮 + 实测基线归档 |
| **Phase 1 · 定位与快验** | `0:20–1:30` | 抓短窗口在线 Profile 定位瓶颈；按 `min_unit_dies` 切片并行单变量消融（60s Fail-Fast + 持久编译缓存） | `online_npu_profile_diagnose` · `rsi_diagnose_and_prescribe` · `source_hotspot_locator` · `parallel_min_unit_ablate` · `fast_ablation_runner` | **G2（单变量稳态与防停滞）**：首轮丢弃 + 交替 A/B 连续两轮偏差 `<= 2%`；代理/外围停滞超 2 轮强制触发二次 Re-Profile |
| **Phase 2 · 全机验收与精校** | `1:30–2:30` | 胜出臂升格全集群；复核多轮置信度极差与全量精度门禁（`errors=0`）；必要时在 `router/` 扩展或对比 `starter_rr_proxy` | `starter_rr_proxy` · `warmup_gate` · `prefill_capacity_model` · `confidence_precheck` · `verify_submission` | **G3（精度、置信度与零作弊）**：`errors=0`；全量精度达标；轮间极差受控；`tool_adoption_audit self-audit` 全绿 |
| **Phase 3 · 填空更新与收口** | `2:30–3:00` | 回填标定表、新增 `cases/` 实证、更新 `wiki/` 新规律与负面清单；导出 4 项收口产物与 `git diff` | `tool_kb_profiler analyze` · `tool_adoption_audit report` · `wiki_gate.py --verify-log` | 4 项交付物完整归档且零敏感信息泄露 |

---

## 四、8 大陷阱机械自审清单（提交前必逐条核对）

前 6 项由 `python3 -m infer_rsi.ops.tool_adoption_audit self-audit` 机械拦截，后 2 项结合 `prefill_capacity_model --gate` 与测量日志核验：

1. **`BATCH_BACKFILL_SUSPECT`**：严禁事后同秒集中补录多轮审计事件，须每轮实时打卡；
2. **`LAUNCH_LINT_SKIPPED`**：每批次起服必须先过 `launch_lint`（拦截默认 `backlog=5`、SSE `read(8192)`、缺 `VLLM_SERVER_DEV_MODE=1`、已知冲突开关）；
3. **`PROXY_ONLY_STUCK`**：连续 `>= 2` 轮仅微调代理/队列参数且 `0` 次在线 Profiling，立即强制运行 `online_npu_profile_diagnose`；
4. **`SERIAL_DICE_ROLL`**：连续 `>= 3` 轮同配置重跑赌随机波动且未跑 `confidence_precheck`，立即止损；
5. **`UNUSED_PARALLEL_DIES`**：空闲卡满足 `floor(N_idle / min_unit_dies) >= 2` 却 `0` 次并行最小单元消融，立即启用 `parallel_min_unit_ablate`；
6. **`PAPER_ONLY_CITATION`**：引用 `symptom-decision-tree.md` / `negative-registry.md` 必须附具体 `action_taken` 与可验证 `artifact_path`；
7. **`TELEMETRY_POLLING_DISTORTION`**：正式压测窗口严禁 `0.2s` 高频 `npu-smi` 轮询（`-15%~25%` 干扰）；
8. **`COLD_ROUND1_OR_UNCONVERGED_AB`**：跨臂对比必须丢弃第 1 轮冷启并通过连续两轮 `<= 2%` 稳态门禁（`prefill_capacity_model --gate` / `fast_ablation_runner`）。

---

## 五、「填空 + 更新」4 项核心交付物

完成实战后，请整理以下 4 项完整交付物（全部严格脱敏，零 IP/主机名/账号/本机绝对路径）：

1. **工具 × 知识库自动 Profile 产物**：
   - `$ARTIFACTS_DIR/tool_kb_profile.jsonl`（全过程 `tool_kb_profile_v1` 原始记录）；
   - `$ARTIFACTS_DIR/tool_kb_profile_report.md` & `.json`（`tool_kb_profiler analyze` 4 象限报告）。
2. **工具采用率与摩擦反馈产物**：
   - `$ARTIFACTS_DIR/adoption_report.md` & `.json`（`tool_adoption_audit report` 输出）；
   - `$ARTIFACTS_DIR/friction_log.jsonl`（工具缺陷、报错不清、设计不顺手的真实摩擦记录与修复建议）。
3. **知识库与模板「填空 + 更新」**：
   - `open-op-wiki/cases/YYYY-MM-DD-<hw>-<topic>.md`（新实证案例，含正向增益 + 无收益/负优化四桶归因）；
   - 对 `open-op-wiki/wiki/`（症状决策树、负面清单、硬件档案卡）及本仓空白模板（`infer_rsi/ops/optimal_profiles.py`、`infer_rsi/ops/prefill_capacity_model.py`、`router/`）的更新。
4. **可审计代码与知识补丁包（`git diff`）**：
   - 分别导出本仓与 `open-op-wiki` 的完整 `git diff`（及新增文件列表），连同压测原始 scorecard、精度报告与引用日志 `wiki_citations.jsonl` 一并打包归档。

> **环境路径与最终回传说明**：具体目标模型权重路径、容器镜像摘要、可用卡位分配及最终成果回传方式，请以**所在主机本地交接文档**为准（本公开仓库不硬编码任何私有路径、内部仓库名或内部通信通道）。

---

## 常用工程文档导航

- 通用接入与工具导航：[`docs/agent_setup_guide.md`](docs/agent_setup_guide.md)
- 实验提速漏斗协议：[`docs/experiment_velocity_protocol.md`](docs/experiment_velocity_protocol.md)
- 工具采用率与六大机械自审协议：[`docs/tool_adoption_monitor_protocol.md`](docs/tool_adoption_monitor_protocol.md)
- 错误码与日志埋点手册：[`docs/ops_error_code_manual.md`](docs/ops_error_code_manual.md)
- 路由空白占位与基线代理说明：[`router/README.md`](router/README.md)
