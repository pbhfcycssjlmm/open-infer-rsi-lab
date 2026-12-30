# Agent 配置与快速启动指南（Open Infer RSI Lab · Clean-Slate Edition）

> 返回首页：[README.md](../README.md) · 工程哲学：[PHILOSOPHY.md](../PHILOSOPHY.md)

> **⚠️ 重要声明**
> 1. 本体系是面向多硬件（Ascend NPU / NVIDIA GPU / Host CPU）推理云服务的**通用自动优化工程框架与工具集**；
> 2. 所有模型与硬件相关标定参数均须通过本机单变量实测建立，严禁跨硬件/跨模型盲抄经验值。

---

## 一、三仓解耦生态结构

| 公开仓库 | 职责定位 | 推荐分支 |
| :--- | :--- | :--- |
| **`pbhfcycssjlmm/open-infer-rsi-lab`** | 通用 7 域零依赖 `infer_rsi` SDK、24/24 已埋点注册工具、`tool_kb_profiler.py` 4 象限分析引擎与标准实验协议 | `arena/clean-slate-ecosystem` |
| **`lightnateriver/open-op-wiki`** | 跨硬件物理约束档案、症状决策树、负面排雷表、`tools/wiki_gate.py` 与 `cases/` 实证填空区 | `arena/generic-laws-only` |
| **`pbhfcycssjlmm/Task-Tree-For-Agent-And-Human`** | Git 原生任务树、异步句柄租约治理与防压缩续跑底座 | `main` |

---

## 二、标准初始化流程（零假设先探测）

1. **开启自动 Profile 埋点**：导出 `INFER_RSI_PROFILE_LOG`、`INFER_RSI_ACTOR_MODEL`、`INFER_RSI_ACTOR_ROLE`、`INFER_RSI_TRACK`；
2. **环境与硬件体检**：
   - 运行 `python3 -m infer_rsi.ops.device_boot_guard` 校验可见设备与宿主机 RAM；
   - 检查 `npu-smi info` 或 `nvidia-smi` 确认目标卡位完全空闲（严禁杀他人进程）；
   - 查阅 `../open-op-wiki/wiki/hardware/` 对应芯片档案卡、`symptom-decision-tree.md` 与 `negative-registry.md`；
   - 参考 `configs/workspace_profile.example.json` 生成本地 `workspace_profile.json`。
3. **工具链路快速校验**：
   ```bash
   python3 -m unittest discover -s tests -p "test_*.py"
   python3 -m infer_rsi.ops.launch_lint --help
   python3 -m infer_rsi.ops.tool_kb_profiler --help
   ```
4. **实验与反哺闭环**：
   - 起服前必跑 `launch_lint`，每轮实验前必跑 `wiki_gate.py --query` + `--log-round`；
   - 瓶颈定位用 `online_npu_profile_diagnose` + `rsi_diagnose_and_prescribe` + `source_hotspot_locator`；
   - 多臂快验用 `parallel_min_unit_ablate` + `fast_ablation_runner`（丢弃首轮 + 交替 A/B `<= 2%` 稳态）；
   - 收口产出 `tool_kb_profile_report.md`、`adoption_report.md`、`friction_log.jsonl`、新 `cases/` 实证与 `git diff`。

---

## 目录导航

- 通用工程协议：[`experiment_velocity_protocol.md`](experiment_velocity_protocol.md) · [`tool_adoption_monitor_protocol.md`](tool_adoption_monitor_protocol.md) · [`ops_error_code_manual.md`](ops_error_code_manual.md)
- 路由空白占位与基线代理：[`../router/README.md`](../router/README.md) · `infer_rsi/ops/starter_rr_proxy.py`
- 知识与情报配置：[`../knowledge/kb_index.json`](../knowledge/kb_index.json) · [`../knowledge/intel_sources.json`](../knowledge/intel_sources.json)
