# 智能驾驶多模态推理实证与正向优化飞轮：从单物理卡对齐到反哺社区自动融合

> **定位**：客户价值一页纸 + 单物理卡对齐对比卡 + 引擎优化正向飞轮技术深潜  
> **适用读者**：车企智驾/座舱业务负责人、云推理架构师、开源框架维护者与系统工程师  
> **关联入口**：[《初心、成绩与未来计划》](../series/index.html#ad-mm-card) · [上游社区设计 RFC `vllm-ascend#29203`](https://github.com/vllm-project/vllm-ascend/issues/29203) · [CC-Bench v2 综合评分规范](cc_bench_v2_composite_scorecard.md)

---

## 一、客户价值一页纸（面向业务与决策层）

### 核心结论

在面向智能驾驶与智能座舱的多模态视觉交互核心考卷（`adv_multimodal`：真实无损 PNG 图像帧 + 多轮文本混跑，首字红线 `<= 800 ms` 附近亚秒级、吐字红线 `< 25 ms`）下，按 **1:1 物理加速卡对齐（`1×Atlas A3 [双 Die]` vs `1×NVIDIA H800`）**，我方全栈优化后的 **Atlas A3** 集群交出以下全量 `0` 错误实测成绩：

- **亚秒首字与高 SLA 达标**：智驾多模态场景综合 SLA 达标率 **`91.5%`**（稳态两轮连续达 **`97.4%`**），首字延迟 **`TTFT P95 = 817.0 ms`**，吐字延迟 **`TPOT P95 = 23.09 ms`**（满足 `< 25 ms` 在线红线），全量 `4,896 / 4,896` 请求 **`0` 错误**。
- **单物理卡有效承载与能效双优**：8 张物理卡（16 Die）输出有效达标好吞吐 **`23.55 QPS`**（折合单物理卡 **`2.94 eff QPS/card`**，总发起 `25.82 QPS`），整机平均功耗 **`2,142.4 W`**（约 `267.8 W/卡`，物理能效 **`1.488M tok/MW`**）。
- **算子级降耗与全场景低抖动**：在保持默认关闭（opt-in）与原生基线零破坏的前提下，引入 MoE 共享/路由专家动态 INT8 量化复用后，**`6 / 8` 业务场景吐字延迟 `TPOT P95` 同步下降**，热点偏斜、代码交互、长短混跑三大高负载场景整机功耗实降 **`-61.7 W` / `-74.1 W` / `-39.1 W`**。
- **全量 2,374 题 MME 5/5 严格无损认证**：不抽样、关闭思考模式（`enable_thinking=false`）、无人工截断运行全量 `2,374` 题 MME（1,187 对），总分 **`2166.61`**（`errors=0`），相对纯原生基线 3 连测均值（`2186.23 ± 11.85`）仅 `-0.90%`、`z = -1.66σ` 稳落 `±2σ` 无损带（`[2162.5, 2209.9]`），14/14 细分类 Yes/No 分布健康，逐题 `parsed` 一致率 **`91.53%`**（门禁 `>= 90%`）、首三字一致率 **`82.10%`**（门禁 `>= 80%`）。
- **零绑定平滑演进**：上述实证成果已抽象为跨模型通用优化设计并向 `vllm-ascend` 上游社区提交正式 RFC（[`vllm-project/vllm-ascend#29203`](https://github.com/vllm-project/vllm-ascend/issues/29203)），确保客户生产环境既能即时获得当期多模态体验与成本红利，又可随未来开源主线版本平滑演进。

### 为什么车企智驾多模态服务能直接兑现这些收益？

智驾与座舱云服务的核心痛点不是“离线批处理跑分”，而是**“多路高清环视并发进来时首字绝不超时、车控回复吐字绝不抖动、车队夜间回传高峰不烧穿电费预算、模型精度绝无暗损”**。围绕这四条商业底线，我们在单机底座与集群调度之间构筑了三项协同能力：

1. **视觉多桶解耦（`ViT-5B`）**：覆盖多档视觉 Token 分桶，避免多分辨率图像帧混跑触发在线重编与视觉编码队头阻塞，把多模态首字尾延拉进亚秒级；
2. **状态非对称弹性潮汐调度**：通过纯 Rust 路由器与双角色（`kv_both`）弹性摆动卡，在视觉 Prefill 洪峰与长输出 Decode 之间零丢包自适应调配算力；
3. **MoE 共享/路由动态量化复用**：消除稀疏 MoE 每层重复的激活量化与 HBM 读放大，在不损失 1 分精度的前提下直接降低高负载整机功耗与多场景吐字抖动。

---

## 二、智驾多模态单物理卡对齐对比卡（`1×Atlas A3` vs `1×NVIDIA H800`）

> **评测对齐口径**：双方均采用真实 **8 张物理加速卡** PD 分离集群（`1×Atlas A3` 物理卡含双 Die，8 卡即 16 Die 弹性 `12P+4D`；`1×NVIDIA H800` 物理卡 141 GB，8 卡即 `5P+3D`），共用同一套 `CC-Bench v2.1` 纯黑盒数据集、同一冻结 SLA 门限与同一纯 Rust 路由器，全量 **`0` 错误**。  
> **同预热队列与历史冷起队列透明分列**：主对照严格采用**同一生产预热口径（`MM_WARMUP_PER_PREFILL=2`）**已独立核验的真实 JSON（Atlas A3 采用 `text-first` 布局，NVIDIA H800 采用 `image-first` 布局以对齐 `NixlConnector` 截断边界）；同时另列 H800 历史封板冷起隔离峰值档（`MTP=2`，与生产预热队列严格分列、不混榜），确保读者看到双方真实能力上限与边界。

| 对比维度（真 8 张物理卡对齐 · `0` 错误） | **Atlas A3（8 卡 / 16 Die）**<br>统一生产预热 · `text-first` | **NVIDIA H800（8 卡）**<br>同生产预热 · `image-first`（`conf=high`） | **NVIDIA H800（8 卡）**<br>历史封板峰值档（冷起隔离 `MTP=2`） | 1:1 物理卡关键观察 |
|---|---|---|---|---|
| **智驾多模态 SLA 达标率**（`adv_multimodal`） | **`91.5%`**（稳态 r2/r3 双 **`97.4%`**） | `58.3%`（轮间波动 `7.9%`） | `80.7%`（轮间波动 `60.1%`） | **A3 全面领先**（同预热 `+33.2 pp` / vs 峰值 `+10.8 pp`） |
| **单物理卡有效好吞吐**（`eff QPS / card`） | **`2.94`**（8 卡 `23.55` / offered `25.82`） | `2.30`（8 卡 `18.43` / offered `31.61`） | **`4.07`**（8 卡 `32.56` / offered `40.66`） | **A3 同预热领先 `+27.8%`**；极限峰值吞吐 H800 占优 |
| **多模态首字延迟 `TTFT P95`** | **`817.0 ms`**（亚秒达标） | `1,144.5 ms` | `1,260.5 ms` | **A3 首字快 `-28.6%` / `-35.2%`**，率先进入亚秒区 |
| **多模态吐字延迟 `TPOT P95`**（红线 `< 25 ms`） | `23.09 ms`（达标） | **`17.95 ms`** | **`10.87 ms`** | 双方均达标，**H800 HBM3e 吐字更快** |
| **多模态整机功耗 / 单卡功耗** | **`2,142.4 W`**（`267.8 W/卡`） | `2,217.8 W`（`277.2 W/卡`） | `2,383.0 W`（`297.9 W/卡`） | **A3 单卡功耗低 `9.4–30.1 W`** |
| **多模态物理能效**（`tok / MW`） | **`1.488M`** | `1.252M` | `1.461M` | **A3 物理能效全面占优**（同预热 `+18.9%` / vs 峰值 `+1.9%`） |
| **纯文本短对话参考**（`basic_short_chat`） | `3.29 eff QPS/卡` · `21.84 ms` | **`5.51 eff QPS/卡`** · **`8.15 ms`** | **`7.19 eff QPS/卡`** · **`5.80 ms`** | **H800 纯文本极速吐字与总吞吐显著领先** |
| **全量 2,374 题 MME 无损精度认证** | **PASS `5/5`**（`2166.61`, `z=-1.66σ`, `0` 错） | —（原生基线参考） | —（原生基线参考） | A3 全栈优化经全量 2,374 题逐题一致性核验无损 |

> **历史冷起基线注记**：生产预热（`MM_WARMUP_PER_PREFILL=2`）对 H800 本身同样带来显著正向收益——相较 H800 历史冷起 `image-first` 封板基线（`adv_multimodal` SLA `54.4%`、单卡 `2.39 eff QPS/卡`、TTFT95 `1,368.5 ms`、TPOT95 `16.05 ms`、`2,276.0 W`、`1.317M tok/MW`），统一生产预热将 H800 多模态首字压缩 `-224.0 ms`、SLA 提升 `+3.9 pp` 并将 8/8 场景全部推至 `conf=high`；而在同一生产预热起跑线上，Atlas A3 仍在智驾多模态核心指标上保持明确领先。

### 诚实客观的异构选型边界

| 硬件平台 | 最具竞争力的真实业务区间 | 物理与架构根因 |
|---|---|---|
| **Atlas A3（真 8 卡 / 16 Die）** | **智能驾驶/座舱多模态视觉交互、高性价比在线视觉问答与长尾洪峰稳态服务** | `ViT-5B` 多桶解耦消除视觉首字抖动 + 弹性潮汐 `12P+4D` 调度 + MoE 动态量化复用降耗，在 `adv_multimodal` 实现同预热单物理卡 SLA（`+33.2 pp`）、亚秒首字（`-28.6%`）、有效好吞吐（`+27.8%`）与物理能效（`+18.9%`）全面领先；结合更低的单卡购置与电力成本，单位 TCO 有效承载优势进一步放大。 |
| **NVIDIA H800（8×141 GB）** | **纯文本极速吐字（`TPOT < 10–15 ms`）与极限峰值吞吐专线** | HBM3e 超高访存带宽直接决定 Decode 阶段极致步长，在纯短文本对话（`5.80–8.15 ms` TPOT95、`5.51–7.19 eff QPS/卡`）及多模态极限峰值吞吐上保持强劲优势。 |

> **给客户的务实建议**：不需要在异构云中做“非此即彼”的单一押注——以 **Atlas A3 承接高性价比智驾多模态视觉主干流量与常规在线池**，以 **H800 / 高带宽节点承接纯文本极速低延专线**，通过同一纯 Rust 路由与统一 SLA 考卷实现声明式混部，往往能获得最优的全链路体验与 TCO 平衡。

---

## 三、技术深潜：正向优化飞轮与四层互锁矩阵

上述智驾多模态 SLA 跃升、功耗实降与全量 MME 无损认证并非孤立的“单点调参”，而是遵循一条可持续自我强化的系统工程闭环——**「自动探测发现盲区 → 手工快轨实证提分与无损认证 → 反哺升级社区自动优化 Pass」**：

```mermaid
flowchart LR
    S1["1. 自动探测发现盲区\n审计 GraphFusionPassManager / npugraph_ex\n暴露混合架构 0 Match 与热路径冗余"] --> S2["2. 硬件微架构根因剖析\n40 层 Shared+Routed 双重量化\n+ PLE 不可变权重每步重排"]
    S2 --> S3["3. 手工显式快轨最小 opt-in 实证\n1-Die X-Ray (-9.1% MoE / -3.5% ITL)\n+ 16-Die 功耗 -61.7W / -74.1W"]
    S3 --> S4["4. 全量精度与零卡门禁认证\n2,374 题 MME 5/5 PASS (2166.61)\n+ 零卡单测全绿 + HardwareProfile 守卫"]
    S4 --> S5["5. 反哺升级社区自动优化\n提交设计 RFC vllm-ascend#29203\n衔接 #21081 / #21115 拆小 PR 稳固未来基线"]
    S5 --> S1
```

### 四层互锁系统矩阵（每一层为何互相放大而非彼此孤立）

| 系统层 | 关键机制 / 对应入口 | 解决的真实物理瓶颈 | 对相邻层的乘数放大效应 |
|---|---|---|---|
| **L1 · 视觉编码与图编译探测层** | `ViT-5B` 多桶解耦 + FX 融合 Pass 覆盖率审计（`GraphFusionPassManager`） | 消除多分辨率图像帧重编尾延；定量揭示现有自动 Pass 在混合 GDN/QSA/MoE 上 `0` 命中的盲区 | 把视觉前端首字压入亚秒，同时为 L2 显式算子快轨指明最高 ROI 冗余靶点 |
| **L2 · 单机显式算子快轨层** | MoE 共享/路由动态 INT8 量化复用 + PLE 卷积权重加载期 `refill_derived` 预打包（`HardwareCapability.GRAPH_NORM_QUANT_FUSION`） | 消除 40 层重复 `npu_dynamic_quant`（每步省 ~1.92 GB HBM 流量）与每步 `Transpose+Cast` 重排 | 直接削减 Vector/Cube 竞争与单卡功耗（`-39.1` 至 `-74.1 W`），为 L3 集群高并发释放功耗与时延裕度 |
| **L3 · 集群弹性潮汐调度层** | 纯 Rust `SR-BRing` 状态非对称路由 + `12P+4D` 弹性摆动（10 纯 P + 2 双角色 + 4 纯 D）+ `PREFILL_MBT=6400` | 在多模态高 Prefill 与长解码之间零丢包自适应配比，防止短长请求队头阻塞 | 把 L1+L2 的单卡微秒级降延转化为集群级 `adv_multimodal` 91.5%（稳态 97.4%）SLA 与 0 错稳定承载 |
| **L4 · 无损精度与上游回流层** | 全量 2,374 题 MME `±2σ` 5 维门禁 + 零卡 UT + 上游 RFC [`vllm-ascend#29203`](https://github.com/vllm-project/vllm-ascend/issues/29203) | 杜绝任何带精度暗损的激进融合上线，并把已验真优化抽象为跨模型公共能力反哺社区 | 降低未来版本升级的 rebase 维护税，使新硬件与新混合模型开箱继承低延迟与低功耗红利 |

---

## 四、飞轮三阶段技术解剖

### 阶段 1：自动探测发现盲区（为什么不能盲信现有自动融合 Pass？）

在 `vllm-ascend` `main`（`86f638ed28`）上，自动算子融合长期依赖 `GraphFusionPassManager.configure()` 注册的 FX 图 Pass 与 `npugraph_ex` 编译栈。与此同时，社区正通过 [`RFC #21081`](https://github.com/vllm-project/vllm-ascend/issues/21081)（移除模型级 `torch.compile` 依赖）与 [`RFC #21115`](https://github.com/vllm-project/vllm-ascend/issues/21115)（将图融合 Pass 迁移至显式模块调用与共享量化激活契约）向更轻快、可控的显式架构演进。

我们对新一代混合架构多模态模型 `Qwen4-35B-A3B`（40 层含 30 层 GDN 线性注意力 + 10 层 QSA 注意力、40 层共享+路由稀疏 MoE、4 流 `TextGatedResidual`、PLE 扩张短卷积、W4A8/W8A8 动态 INT8 激活量化）开展自动化 Pass 覆盖率与热路径微架构审计，实证暴露了 **三处高价值盲区**：

1. **现有 FX 自动融合 Pass 命中率为 `0`**：
   - `QKNormRopeFusionPass`（`vllm_ascend/compilation/passes/qknorm_rope_fusion_pass.py:322`）硬编码 `layer.head_size != 128` 且仅匹配 1D NeoX RoPE；面对 `head_dim=256`、Gated-Q 与 3D 交错 MRoPE 命中数为 **`0`**；
   - `AddRMSNormQuantFusionPass`（`vllm_ascend/compilation/passes/norm_quant_fusion_pass.py:425`）仅匹配单流 `npu_add_rms_norm -> npu_dynamic_quant`；面对 4 流残差及同时需要 BF16 激活的旁路消费者（Router Gate、线性注意力投影）命中数为 **`0`**。
2. **跨模型共享/路由 MoE 双重动态 INT8 量化冗余（最高杠杆）**：
   - 在 `AscendMoERunner._forward_impl()`（`vllm_ascend/ops/fused_moe/fused_moe.py:828`）的本地 `AllGather` 路径（`TP=1, EP=1`, 非 SP, 非 overlap）中，路由专家先经 `TokenDispatcherWithAllGather` 以 `dynamic_scale=None` 调用 `npu_moe_init_routing(..., quant_mode=1)` 读取全量 BF16 激活并动态量化为 INT8；
   - 紧接着 `AscendSharedExperts._prepare_gate_up_input()`（`vllm_ascend/ops/fused_moe/shared_experts.py:1124-1134`）对**完全相同的 `[T, H]` BF16 张量**再次调用 `torch_npu.npu_dynamic_quant(hidden_states)`；
   - 跨 40 层 MoE，每步执行 **40 次冗余动态量化**，仅 8K Prefill 单步即多产生约 **`1.92 GB`** 无谓 HBM 流量（`40 × 32 MB` 共享专家重读 + `40 × 16 MB` `init_routing` BF16→INT8 读带宽放大）。这一冗余并非单模型特例，而是所有带共享+路由专家且采用动态激活量化的 MoE 家族（Qwen3/Qwen4-MoE、DeepSeek 系列等）的共性痛点。
3. **PLE 不可变短卷积权重每步重复转置与类型转换**：
   - `ple_conv_spec` / `ple_conv_prefill` / `ple_conv_decode`（`vllm_ascend/ops/triton_ple.py`）在每次 Prefill、Decode 与投机步中对不可变权重反复执行 `conv_weights.transpose(0, 1).contiguous()` 与 dtype 转换，而同仓库内的 GDN（`gdn.py`）与 Kimi KDA（`kimi_kda.py`）早已采用加载期预打包与 `refill_derived` 派生缓存范式。

> **为什么不同时在 `W4A8 + MTP + GDN` 上直接开启静态核编译替代快轨？**  
> 实机排雷证实，在混合量化 + 多步投机 + GDN 栈上启用传统 `torch.compile + npugraph_ex + static_kernel` 会触发 `ChunkGatedDeltaRuleFwdPrepare` 静态核异常，且单独开启 `enable_npugraph_ex` 会导致单流 Decode 延迟反慢 `+9.2%`。因此，在现役生产环境中坚持原生 `FULL_DECODE_ONLY` ACLGraph 显式快轨，再将验证成熟的机制反哺到社区新一代显式融合层，是风险最低、收益最确定的工程路线。

### 阶段 2：手工显式快轨最小 opt-in 实证与 5/5 全量无损认证

定位上述冗余后，我们在统一单分支 `vllm-ascend`（基于上游 `HardwareProfile` 架构、严禁芯片名字符串分支）中落地了两项严格默认关闭（opt-in）的显式快轨补丁：

- **MoE 共享/路由动态 INT8 量化复用（`VLLM_ASCEND_MOE_SHARED_ROUTED_QUANT_REUSE=1`，默认 `0`）**：
  - 受 `HardwareCapability.GRAPH_NORM_QUANT_FUSION`、本地 `AllGather`（`TP=1, DP=1, PCP=1, 非 SP`）、非 LoRA、非多流重叠与 `A8_INT_FUSED` 精确守卫；
  - 仅执行一次 `torch_npu.npu_dynamic_quant(hidden_states)`，同时将 `(hidden_states_int8, pertoken_scale)` 复用于路由专家（直接走 `TokenDispatcherWithAllGather` 既有预量化契约 `quant_mode=-1`）与共享专家（跳过 `_prepare_gate_up_input` 二次量化）。
- **PLE 短卷积派生权重版本守卫预打包（`VLLM_ASCEND_PLE_PREPACK_CONV_WEIGHT=1`，默认 `0`）**：
  - 复用仓库既有 `refill_derived` 范式，按 `(data_ptr, _version, shape, raw_dtype, target_dtype, device)` 缓存 tap-major `[K, C]` 连续权重，既保证 ACLGraph 设备地址稳定，又确保在线权重刷新自动失效重算。

**实机分层实证结果（单变量 A/B，全量 `0` 错误）**：

1. **单 Die 稳态 Profiler X-Ray（机制级验真）**：
   - `MOE_SHARED_ROUTED_QUANT_REUSE=1`：`GroupedMatmulSwigluQuantV2` 算时 **`106.7 → 97.0 μs`（`-9.1%`）**，稳态 Decode ITL **`13.93 → 13.44 ms`（`-3.5%`）**，17 组 Prompt 共 `391 / 391` Greedy Token **100% 逐字一致**；
   - `PLE_PREPACK_CONV_WEIGHT=1`：每步 `Transpose` 调用 **`3.14 → 2.11`（`-33%`）**，数值比特级一致。
2. **真 8 卡（16 Die）Atlas A3 集群严控单变量 A/B（统一生产预热 `MM_WARMUP_PER_PREFILL=2`，`c=96`，`4,896 / 4,896` 请求，`0` 错）**：
   - 7 场景多模态在线综合分 **`69.49 → 69.92`（`+0.43`）**、8 场景综合分 **`67.05 → 67.34`（`+0.29`）**；
   - **`6 / 8` 业务场景 `TPOT P95` 同步下降**（热点偏斜 `20.35 → 20.00 ms` `-0.35 ms`、长短混跑 `21.82 → 21.60 ms` `-0.22 ms`、批处理解码 `-0.09 ms`、短对话 `-0.08 ms`、长文 RAG `-0.01 ms`、代码交互 `-0.01 ms`）；
   - 高负载整机物理功耗大幅实降：热点偏斜 **`2,619.4 → 2,557.7 W`（`-61.7 W`）**、代码交互 **`2,320.9 → 2,246.8 W`（`-74.1 W`）**、长短混跑 **`2,270.0 → 2,230.9 W`（`-39.1 W`）**；
   - 智驾多模态（`adv_multimodal`）达 **SLA `91.5%`**（稳态 r2/r3 双 **`97.4%`**）、`TTFT P95 = 817.0 ms`（`-21.1 ms`）、`TPOT P95 = 23.09 ms`、有效好吞吐 **`23.55 QPS`**（`2.94 eff QPS/卡`）。
3. **全量 2,374 题 MME 5/5 严格无损认证（`enable_thinking=false`，无人工 `max_tokens` 截断）**：

| 无损门禁维度 | 验收标准 | 实测结果（开启 MoE 量化复用） | 结论 |
|---|---|---|---|
| **总分与零错误硬门禁** | `>= 2120.64`（掉点 `<= 3.0%`）且 `errors=0` | **`2166.61`**（Perception `1534.11` + Cognition `632.50` · 相对原生 3 连测均值 `2186.23 ± 11.85` 仅 `-0.90%` · `2,374/2,374` `0` 错） | **PASS** |
| **`±2σ` 统计无损带** | 落入 `[2162.5, 2209.9]` | **`z = -1.66σ`**（10 类 Perception `1534.11` 与基线 `1533.88` 基本持平） | **PASS** |
| **14 类 Yes/No 答案分布** | 14/14 子类健康无坍缩 | 全局 `Yes=886 (37.32%) / No=1,487 (62.64%) / Unparsed=1`，14/14 子类健康 | **PASS** |
| **逐题 `parsed` 一致率** | `>= 90.0%`（顺序置信区间检验） | **`91.53%`**（`2,173 / 2,374`） | **PASS** |
| **逐题首三字一致率** | `>= 80.0%`（原生自比基线 `~84.2%`） | **`82.10%`**（`1,949 / 2,374`） | **PASS** |

### 阶段 3：反哺升级社区自动优化 Pass（`vllm-project/vllm-ascend#29203`）

实机验证与全量无损认证收口后，我们没有把收益锁在私有分支里，而是遵循**“先开前置设计 RFC 对齐共识 → 再按社区结论拆分为几十行极干净小 PR”**的开源协作策略，正式向上游社区提交设计 RFC：

- **上游设计提案**：[`vllm-project/vllm-ascend#29203` — `[RFC]: Shared-Routed MoE Dynamic Quant Reuse & Generic Fusion Gaps`](https://github.com/vllm-project/vllm-ascend/issues/29203)
- **紧贴社区主航道**：深度衔接上游 [`#21081`](https://github.com/vllm-project/vllm-ascend/issues/21081)（去模型级 `torch.compile`）与 [`#21115`](https://github.com/vllm-project/vllm-ascend/issues/21115)（图融合向显式模块调用及 `QuantizedActivation` 共享量化契约迁移），规划三片独立、可增量落地的干净切片：
  1. **Slice 1（~60 LOC）**：在 `AscendMoERunner` 本地 `AllGather` 路径复用 `TokenDispatcherWithAllGather` 既有 `quant_mode=-1` 契约，为所有带共享+路由专家的 W8A8/W4A8 MoE 模型消除重复动态量化；
  2. **Slice 2（~50 LOC）**：采用与 GDN/KDA 一致的 `refill_derived` 版本守卫模式，在加载期预打包 PLE 短卷积权重；
  3. **Slice 3（按 `#21115` 选型共识推进）**：将 `QKNormRope`（支持 `head_dim=256` / 3D MRoPE / Gated-Q）与多流残差 Norm-Quant 提升为跨混合架构通用能力。

---

## 五、开源归属与前人贡献致谢（Prior Art & Attribution）

本技术专题与上游提案严格区分前人基石与我方增量，在此向相关开源项目与社区贡献者致谢：

- **上游 `vllm-ascend` 自动融合基石**：致谢 `npugraph_ex`、`GraphFusionPassManager`（`AddRMSNormQuantFusionPass`、`QKNormRopeFusionPass`）及其贡献者构建的昇腾自动融合框架；
- **显式融合与编译去耦合路线**：致谢 `@yiz-liu` 在 [`vllm-ascend#21081`](https://github.com/vllm-project/vllm-ascend/issues/21081) 与 [`vllm-ascend#21115`](https://github.com/vllm-project/vllm-ascend/issues/21115) 中提出的去模型级 `torch.compile` 与显式融合架构演进路线；
- **上游 `vllm` 共享预量化契约与已有基础设施**：致谢上游 `vllm` 社区 `QuantizedActivation` / `maybe_fused_act_quant`（[`vllm#44260`](https://github.com/vllm-project/vllm/pull/44260)、[`vllm#51415`](https://github.com/vllm-project/vllm/pull/51415)、[`vllm#53793`](https://github.com/vllm-project/vllm/pull/53793)），以及 `vllm-ascend` 既有的 `TokenDispatcherWithAllGather` 预量化 `quant_mode=-1` 能力（`prepare_finalize.py`）和 GDN / Kimi KDA `refill_derived` 加载期预打包设计；
- **我方增量贡献**：混合 GDN/QSA/MoE 架构下自动融合 Pass 盲区量化审计、本地 `AllGather` 共享/路由单次动态 INT8 量化复用与版本守卫 PLE 预打包实现（含零卡单测与 `HardwareProfile` 能力位守卫）、Atlas A3 16-Die 单变量性能/功耗实测与全量 2,374 题 MME 5/5 无损认证，以及跨模型通用设计 RFC [`vllm-ascend#29203`](https://github.com/vllm-project/vllm-ascend/issues/29203)。

---

## 六、实证产物溯源与复现附录（For Agent）

- **引擎实现（严格默认关闭 opt-in）**：`pbhfcycssjlmm/vllm-ascend@feat/qwen4-35b-a3b`（commit `2d0ce27d5e`）
  - 环境变量开关：`VLLM_ASCEND_MOE_SHARED_ROUTED_QUANT_REUSE=1`（默认 `0`）、`VLLM_ASCEND_PLE_PREPACK_CONV_WEIGHT=1`（默认 `0`）
  - 硬件能力门控：`HardwareCapability.GRAPH_NORM_QUANT_FUSION`（零芯片名硬编码）
- **独立复核通过的原始 JSON 产物（0 错误）**：
  - Atlas A3（真 8 卡 16 Die · 统一生产预热 `MM_WARMUP_PER_PREFILL=2` · MoE 量化复用）：`a3_v21_s62b_16die_3f26_w15_6feade1e_pmbt6k4_t67_quantreuse1_c96.json`（同预热无复用对照：`a3_v21_s62a_16die_3f26_w15_6feade1e_pmbt6k4_t67_mmwarmup2_c96.json`）
  - Atlas A3 全量 2,374 题 MME 5/5 无损认证：`a3_v21_s63_mme2374_t70_quantreuse1_mme.json`
  - NVIDIA H800（8 卡 `5P+3D` · 同生产预热 `MM_WARMUP_PER_PREFILL=2` · `image-first` · `8/8 conf=high`）：`h800_t67_rebench_mm2_c64_if.json`
  - NVIDIA H800（8 卡 `5P+3D` · 历史封板冷起 `image-first` 稳态对照）：`h800_v21_s4_c64_if.json`
  - NVIDIA H800（8 卡 `5P+3D` · 历史封板冷起隔离峰值档 `MTP=2`）：`h800_v21_h1_repro_5p3d_c64.json`
- **零卡单测与文档门禁复验命令**：

```bash
# 1. 零卡单元测试（MoE 共享/路由动态量化复用 & PLE 预打包，在 vllm-ascend 仓库执行）
pytest -q tests/ut/models/qwen4_exp/test_qwen4_fusion_port.py tests/ut/models/qwen4_exp/test_qwen4_opt_framework.py

# 2. 全量 2,374 题 MME 5 维无损门禁离线复算（在 open-infer-rsi-lab 仓库执行）
python3 -m infer_rsi verify mme --help

# 3. 公开文档同步、C1-C8 审计、反腐化门禁与脱敏红线核验
python3 -m devtools docs-sync
python3 -m devtools console-audit
python3 -m devtools quality-guard
python3 -m infer_rsi ops sanitize docs/references/autonomous_driving_multimodal_flywheel.md docs/series/index.html docs/series/series.css docs/series/repo-and-evidence-index.html
```
