# 技术专题：并行块投机解码（`dmtp-cf`）与 Draft-Only INT8 KV（`C8_HeadFold`）在昇腾 A3 上的实证分析

> **定位**：独立技术专题文章（Tier-1 技术博客 · **战略优先级：Tier-3 按需触发窄域技术储备，Default OFF，非云服务默认主线**）  
> **适用边界与 ROI 思辨必读**：[云推理时代的外挂投机模型增训：80% 场景为何是伪需求，以及 20% 窄域真需求的量化边界](speculative_draft_retraining_roi_and_boundary.md)  
> **配套参考**：[C8_HeadFold 详细设计（Human）](../qwen4/qwen4_v2_draft_codesign_and_c8_for_human.md) · [复现手册（Agent）](../qwen4/qwen4_v2_draft_codesign_and_c8_for_agent.md) · 上游 RFC [`vllm-ascend#27226`](https://github.com/vllm-project/vllm-ascend/issues/27226)

---

## 1. 核心原理：为什么探索并行块投机（`dmtp-cf`）与 Draft-Only INT8 KV？

在常规单层 `MTP` 投机解码中，每多猜 1 个 token 就需要串行多跑一次 Draft 前向，步数延迟与误差会随 $K$ 累积。`dmtp-cf`（基于 DFlash2 / DMTP 并行块投机范式）采用**完全冻结主干 Target 权重**的设计：外挂轻量级多步 Draft 模块，接收 Target 多层隐藏态上下文特征，通过**单次非因果并行前向直接吐出 $K$ 个候选 token**。

但在昇腾 Atlas A3 的 PD 分离（Prefill-Decode Disaggregation）部署下，直接挂入多步 BF16 Draft 会撞上 **“三堵墙”**：
1. **KV 池坍缩墙**：5 层 BF16 Draft KV 迫使全局块配额压缩，PD 场景单卡有效 KV 容量从 `1.14M` 塌缩至 `161K`（`6.94×` 缩水）；
2. **向量宽度硬件墙**：Draft 注意力 `head_dim=256` 超出昇腾 INT8 FIA 向量宽度上限（`<=128`）；
3. **跨节点动态缩放不一致墙**：PD 分离下 Prefill 与 Decode 节点各自动态计算 INT8 scale 会触发精度漂移或图执行异常（`0x2a`）。

我们的破局方案建立在 **Precision Asymmetry（精度不对称原理）** 上：在严格拒绝采样（Exact Rejection Sampling）保护下，Draft 端 KV 量化只会轻微影响接受率 $\alpha = \mathbb{E}[\min(1, p(x)/q(x))]$，**在数学上完全不改变 Target 模型的最终输出分布 $p(x)$**。由此设计的 **`C8_HeadFold` + `REAL_PAGE_KV` + 静态缩放锁** 机制将 `head_dim=256` 折叠为 `2×128` 满足硬件对齐，并用 `UpdatableGraph` FULL ACLGraph 消除 Draft 尾部的 Eager 发射开销。

---

## 2. 昇腾 Atlas A3（`320vcpu_a3_910c`）多数据集客观实测与诚实边界

| 评测维度 / 数据集 | 配置方案 | 实机核心指标 | 诚实权衡与适用边界 |
|---|---|---|---|
| **自建多模态长输入基准（`val100`, `11.6K` 入 / `720` 出）** | 单卡 `dmtp-cf`（`c=1..8 K=3`, `c=12 K=2`, `batched2048`） | `88.4 / 203.4 / 265.5 / 309.5 tok/s`（`c=1 +9.3%`, `c=4..12 +1.3%..+3.0%` vs `MTP=1`） | 为算法侧自建贴近场景基准（非生产流量）；BF16 Draft KV 池 `193K–229K`，仍显著小于原生 `MTP=1` 的 `965K` |
| **开源通用 6 域（`SpecBench-120`）** | `c=1` `dmtp-cf K=3` vs `c>=4` 原生 `MTP=1` | `c=1`: `dmtp-cf` **`92.4 tok/s (9.28ms)`** 5/6 域胜出；`c=4/8/12`: 原生 `MTP=1` **`237.0 / 347.5 / 417.3 tok/s`** 胜出 | 中高并发下原生 `MTP=1` 凭零额外 Draft 权重、更低 Verify 开销与 `5×` KV 容量更稳健 |
| **单卡 `C8_HeadFold` INT8 实证（零重训真实 `Piggy12` 权重）** | Draft INT8 KV + `REAL_PAGE_KV` + FULL ACLGraph + `SKIP_CPU_LENGTH_SYNC=1` | KV 池 `+35.2%`（`310,203`），`4/4` 逐字一致；较 Eager 提速 **`+49.7%..+64.5%`**（`c=1 91.8 tok/s / 10.90ms`，`c=12 577.6 tok/s / 20.78ms`，`c=8/12` 反超 BF16 FIA） | 所有特性保持 `opt-in` 默认关闭，对 Stock 基线零入侵 |
| **`3P+1D` PD + `C8_HeadFold` v3（`O2B–O2D`）** | `C8_HeadFold` + 跨节点静态缩放锁（`vLLM 0.34.0`） | **`873K` KV（`5.4×` vs `161K`）**、`0` 次 `0x2a`、`c=1 93.02 (+12.3%)`、`c=24 979.49 tok/s (244.87/die)`；**全量 2,374 题 MME `2184.182 (-0.17σ, parsed 91.11%, 0 错)` 无损 PASS** | 补齐低延迟 PD 档位；16K 高 QPS 吞吐档位仍由原生 `MTP` 主导 |
| **架构推演（`3L All-SWA + C8`，`--load-format dummy`）** | 3 层全滑窗 Draft + INT8 KV | `64K` KV 池可扩至 `478K`，解锁 `128K`（`654K`） | 仅作训前容量账单，需配合真实业务权重验证接受率 |

---

## 3. 面向真实业务数据集的 1 天自动 ROI 评估服务

在缺少客户真实业务分布前，盲目投入训练算力增训专用 Draft 模型的风险极高。我方 `infer_rsi` 工具链提供标准化、零猜测的 **1 天投机收益自动测算流程**：

1. **盈亏线仿真**：`infer-rsi spec breakeven` 基于真实目标模型与候选 Draft 步耗时，精确计算各并发下的接受长度盈亏线 $AL^*$（实机误差 `<3.3%`）；
2. **KV 容量与硬件防呆**：`infer-rsi spec kv-budget` 与 `infer-rsi spec doctor` 在毫秒级校验 RoPE 几何、Driver 版本（`INFER-RSI-E007`）、`REAL_PAGE_KV` 内存预算（`INFER-RSI-E003`）与 `FA3` PD 约束；
3. **同机实测定型**：待客户接入真实业务数据集后，直接同机跑通原生 `MTP` 与 `dmtp-cf` 的吞吐/延迟/精度对照，用硬数据定型最具性价比的训推协同路线。
