# Frontier Intelligence Lifecycle Pipeline & Upstream RSI PR Plan

> 本文件作为 `infer-rsi-lab` 的极薄编排治理层：所有前沿情报按 **5 种标准状态** 闭环流转（数据源：[intel_tracker.json](intel_tracker.json)），避免“只收录不消化”；同时规划向外部开源 RSI 社区反向贡献的通用 PR，确保 `infer-rsi-lab` 保持轻薄。

## 1. 前沿情报五态状态机（当前账本快照 · `2026-12-16`）

| 状态 | 含义 | 当前条目 |
|---|---|---|
| **`verified_merged`**（验证通过已入库） | 实机验证有效且已入库/提上游 PR | `INT-001` ACLGraph 隔离池热重捕获 + Speculator + `/collective_rpc`（`vllm-ascend#26135` TMG 候选，`7f380a6`） |
| **`verifying`**（已实现验证中） | 正在 910C 双机实测或补全指标 | `INT-002` `G1` Hybrid APC（`Suite 4` `-69.5%` TTFT，双机 `v0.34.0rc1` 终裁中）；`INT-003` `vllm-rs` Rust 前端（双机 `v0.34.0rc1` 对照中）；`INT-006` InferenceX V1 看板 + `cc27c2d` P90/功耗采集已落库 |
| **`planned`**（已加入研发计划） | 已评估高价值，按三桶分诊排波次 | **桶 A（等 `v0.35.0` 免费继承）**：`INT-011`（上游已合 QSA HND 解 Mooncake `TP=1`）、`INT-012`（`main` 已消除 eager 回退）、`INT-004` `Mooncake#6478`；**后续波次**：`INT-005` `SGLang` DFlash、`INT-010` `vllm-rs image_url` |
| **`rejected`**（验证无效已拒绝） | 910C 实测证伪或负优化，锁入排雷护栏 | `INT-007` `MTP=3` / `MBT=8192` Hybrid 墙；`INT-008` `TASK_QUEUE_ENABLE=2` / `DECODE_ONLY_MC2` / 小矩阵 `W8A8_NZ` |
| **`unavailable`**（不可用） | 当前硬件/栈不支持，待新代际硬件复议 | `INT-009` 块级 FP8 权重（仅 Ascend 950 支持，910C 无原生 FP8 Matmul） |

## 2. 上游情报「三桶分诊」与 80/20 冻结列车纪律（`2026-12-16` 固化）

- **禁止追逐可变 `nightly` 基线**：80% NPU 算力锁定在单一不可变冻结底座做深 `infer-rsi` 护城河与深水区瓶颈，20% 按官方不可变 Release/RC（如 `v0.34.0rc1-a3` → `v0.34.0-a3`）执行原子换代。
- **三桶分诊门禁（6h 情报雷达自动适用）**：
  1. **桶 A（默认 ~70%，0 卡时）**：非当前 P0 阻塞的上游特性一律标为 `planned`（坐等下班车），不提前上机交早期稳定性税；
  2. **桶 B（~20%）**：直接解卡当前 P0 瓶颈且 `<100` 行可干净解耦的补丁，零卡读 Diff 后 opt-in 移植（带自动退让）；
  3. **桶 C（~10%，<=2h 单 Die）**：仅用于关键路线决策或正式换代体检，必须锁定不可变 RC 镜像，得出 Go/No-Go 立刻收手。

## 3. 极薄 `infer-rsi-lab` 与四层社区协同原则（零重复建设）

- **做薄原则**：`infer-rsi-lab` 仅保留 **Campaign 控制面（GOAL/LOOP/STATUS/TACTICS）+ 5 态情报账本 + 零泄漏校验**；不重造通用引擎或重型编排框架。
- **四层协同优先级（严格遵循开源协议与先驱归属红线）**：
  1. **P0 · `pbhfcycssjlmm/open-infer-rsi-lab`（产品主战场）**：PD 黄金配比（`2P+1D / 3P+1D MTP=2 + SuperKernel`）、C++17 代理、多模态卸载、三线 DFlash 融合与 InferenceX 看板；
  2. **P2 · `vllm-project/vllm-ascend`（上游深水区原生 PR）**：所有深水区攻坚产出的高含金量修复（`#26135` 热重捕获、`#25863` GDN 环缓冲、`#25901` W4A8 `EP=0`、`INT-011` Mooncake `TP=1`）全部原生提交给上游；
  3. **P3 · `InferMatrixLab/InferRSI`（先用后提、只提重磅非重复 PR）**：待 `#26135` 合入后优先试用成熟 `Box` 执行底座，仅基于真实痛点贡献与 `vllm-ascend` 不重叠的轻量级适配；
  4. **P4 · `RSInfer` / `RedRSI-Serve`（只读情报 + 诚实归属）**：仅吸收架构思路并在文档/PR 显式致谢，不投入额外 PR 维护成本。
