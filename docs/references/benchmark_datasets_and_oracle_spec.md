# 业务场景验证数据集与理论缓存命中率规范（SSOT）

> **文档定位**：本工作区全部核心文档（《For 客户》《For 开发者》《演进路线快照》《For Agent》及技术专题）中所有性能、能效与精度指标的**唯一数据集规格真源**。各文档在陈述任意实测成绩时，均直接以**可读数据集名称超链接**指向本文档对应小节，明示**输入长度、输出长度与理论缓存命中率上限**，杜绝代号黑盒或脱离数据集口径孤立报数。

---

## 0. 双轨 Bench 管理体系：技术型 Bench vs 商务型 Bench（强制登记）

所有评测与优化验证严格划分为**双轨**，通过 `mallm bench catalog --audit`（源码 `ascend_vllm/devtools/bench/catalog.py`）机械管控——**凡新增优化特性，必须同时登记对应的「技术型 Bench」与「商务型 Bench」，缺一不可**：

| 轨道类型 | 目标受众 | 核心职责与设计原则 | 典型示例（对应实机/零卡入口） | 对外引用红线 |
|---|---|---|---|---|
| **技术型 Bench（`technical`）** | 研发工程师 / 架构师 | **快、准、狠地暴露瓶颈、隔离单点变量、验证机制与防回归**（分钟级运行，可放大单一瓶颈） | `tech_fa3_vs_fia_micro`（FA3 拐点）、`tech_w1_24k_kv_wall`（24K 显存墙三臂消融）、`tech_o35_kv_both_rebind_probe`（0.26ms 热切）、`tech_media_url_prefix_weight`（`aibrix#3914` 媒体 URL 权重微基准）、`tech_proxy_dual_ledger_aimd`（双账本防漂移） | **严禁直接拿技术型微基准当商业 SLA 宣传指标** |
| **商务型 Bench（`commercial`）** | 客户 / 售前 / 交付决策者 | **用最贴合真实生产流量的数据集展示综合云服务实力**，全链路端到端无作弊，统一输出 **`最大同时服务用户数 × tokens/s/user` + `tok/s/die` + `tok/MW` + 零错率** | `comm_multitenant_24k_zipf`（16 卡 120/240 租户开源 Agent）、`comm_suite2_mixed_prod_soak`（混合生产 + 3 万请求 `99.99%` 长稳）、`comm_mm_40k_agent_fc`（40K 多图+FC）、`comm_tidal_elastic_4phase`（潮汐 4 阶段实流）、`comm_mooncake_open_agent`（FAST'25 开源多轮轨迹） | **所有对外成绩必须链接本文档具体商务型数据集条款** |

---

## 1. 三大核心指标与防虚高核算口径

评测工具链（`ascend_vllm/devtools/bench/v2.py`、`multitenant.py`）对每份验证集强制核算三项固有属性及防作弊门禁：

- **输入长度（`Input Tokens`）**：
  - 统一按目标模型真实分词器精确统计（严禁按字符数粗估）；
  - 对前缀复用类场景，明确拆分「共享工作区前缀 + 单轮独有追问后缀」及跨租户总工作集规模（与单卡 HBM `988K` KV 上限对比）；
- **输出长度（`Output Tokens`）**：
  - 强制开启流式 `stream_options.include_usage=True`，以引擎精确返回的 `usage.completion_tokens` 核算（避免 MTP 单包多 token 导致 SSE chunk 漏算）；
  - 精度评测集严禁人工短 `max_tokens` 截断（关思考 `2048`、开思考 `8192`）；
- **理论缓存命中率上限 $r_{\text{oracle}}(B)$ 与捕获率 $\eta$**：
  - 定义：在给定 KV 块大小 $B$（`v0.35.0` `BF16` SSM 为 `B=640`，传统 `FP32` 为 `B=1152`）及无限 HBM 假设下，统计请求序列中命中“历史已出现完整前缀块”的 token 占比，即该数据集固有的理论缓存命中天花板 $r_{\text{oracle}}(B)$；
  - **双窗口口径**：严格区分**全周期理论上限**（含每工作区首次冷预热）与**稳态理论上限 `r_oracle_steady`**（不含冷入首轮）；
  - **捕获率 $\eta = r_{\text{实测}} / r_{\text{oracle}}$**：用实测命中率除以理论上限，直接衡量调度与路由系统的真实效率，杜绝拿超高复用数据集虚夸；
- **通用防作弊红线**：
  - 同物理机、同权重、同种子对照，严禁跨 `320-vCPU` 与 `192-vCPU` 混算增益；
  - 单卡吞吐一律按 **`P 端总 Die 数 + D 端总 Die 数`** 归一化（`tok/s/die`、`tok/MW`）。

---

## 2. 全业务场景验证数据集明细

### <a id="ds-multitenant-24k"></a>2.1 16 卡多租户 24K Zipf 洪峰集（`flash_crowd_24k_6d_8d`）
- **适用业务场景**：16 卡（`8P+8D`）大规模多租户 Agent 云集群（Full 6-Pack 基线与 V2.10 弹性扩缩容）
- **数据来源与构造**：5 大开源 Apache-2.0/MIT Agent Harness 官方系统提示词 + 真实代码仓文件 + 工程追问；主力 120 租户 `Zipf s=1.50`（480 稳态请求），另设 240 租户 / 400 租户 `Zipf s=1.30` 扩展集
- **输入长度**：**`~24,000 tokens`**（`~23.6K` 租户工作区前缀 + `~350` 独有追问；总工作集 `2.88M–9.60M` 远超单卡 `988K` HBM）
- **输出长度**：**`256 tokens`**（`include_usage=True` 精确计费）
- **理论缓存命中率上限**：稳态 **`~97.6%`**（$B=640$；含冷入全周期 `~78%`）
- **实测命中与捕获率**：P-APC **`93.2%`**（捕获率 $\eta_P = 95.5\%$）/ D-APC **`77.7%`**

### <a id="ds-multitenant-16k"></a>2.2 8 卡 120 租户 15.4K 集（均质 `uniform_16k` & 洪峰 `Zipf s=1.30`）
- **适用业务场景**：8 卡（`4P+4D`）多租户 Agent Cloud 双池协同路由与突发洪峰防爆单
- **数据来源与构造**：5 大开源 Agent Harness + 真实代码仓上下文，120 租户工作集 `1.84M`（`1.87×` 单卡 HBM）；洪峰档采用国际标准 `Zipf s=1.30`（第 1 大租户占 `35.8%`，前 3 合占 `53.1%`）
- **输入长度**：**`~15,400 tokens`**（`~15.1K` 共享工作区前缀 + `256` 独有追问）
- **输出长度**：**`256 tokens`**
- **理论缓存命中率上限**：稳态 **`98.37%`**（$B=640$；全周期 `~73.8%`）
- **实测命中与捕获率**：均质实测 P **`98.37%`** / D **`98.36%`**（捕获率 **`100% / 99.99%`**）；Zipf 洪峰实测 P **`98.3%`** / D **`85.8%–86.6%`**

### <a id="ds-agent-harness-16k"></a>2.3 开源 Agent 16K 三档定 APC 集（`0%` / `80.1%` / `97.1%`）
- **适用业务场景**：8 卡多轮 Agent / RAG 三态拓扑相变（`6P+2D` vs `5P+3D` vs `4P+4D`）与二维左移定律实证
- **数据来源与构造**：`openai/codex`、`google-gemini/gemini-cli`、`cline/cline`、`Aider-AI/aider`、`SWE-agent/SWE-agent` 五套官方开源提示词与工具配置，按真实分词器精确切齐，配 Prometheus 实测漂移守卫
- **输入长度**：**`15,825 – 15,984 tokens`**（精确切齐 `~16K`）
- **输出长度**：主力 **`256 tokens`**；二维左移长输出对照 **`1,024 tokens`**
- **理论缓存命中率上限**：三档严格受控分层——**`0.0%` 纯冷**（`6P+2D` 胜）、**`80.1%` 稳态**（`5P+3D` 胜）、**`97.1%–98.0%` 热共享**（`4P+4D` 胜）

### <a id="ds-suite2-mixed-prod"></a>2.4 Suite 2 综合混合生产集（`mixed_prod`）
- **适用业务场景**：综合在线混合流量 SLA 压测（`320-vCPU` 4 卡 / 8 卡及 `192-vCPU` 独立扩展曲线）
- **数据来源与构造**：`tools/mm_bench/qwen4_prod_bench.py --profile mixed_prod --seed 42`，确定性 Poisson 到达，按 `45%` 中英文对话 + `30%` Coding Agent + `25%` 长文 RAG 混合
- **输入长度**：对数正态分布混合——对话中位 **`512`**（`128–4K`）、Coding 中位 **`4K`**（`1K–24K`）、RAG 中位 **`12K`**（`4K–32K`）
- **输出长度**：对话中位 **`256`**（`64–1K`）、Coding 中位 **`320`**（`64–1.5K`）、RAG 中位 **`256`**（`64–1K`）
- **理论缓存命中率上限**：子场景前缀复用设定 `25% / 70% / 40%`（`v0.35.0` 高 QPS 实测 **`49%–78%`**；`v0.34.0` 基线按 **`0%`** 关缓存防作弊压测）

### <a id="ds-short-fim"></a>2.5 16 域短文 Decode 集 & IDE 实时补全（FIM）集
- **适用业务场景**：极速短文 Decode 天花板与 IDE 实时代码补全低时延交互
- **数据来源与构造**：`Bench V2` `short_diverse_decode`（16 域多样化技术问答，替换早期 4 模板消除投机偏斜）与 `fim_interactive`（IDE 仓内代码补全）
- **输入长度**：16 域短文 **`~50–100 tokens`**；IDE 补全 FIM **`~3,770 tokens`**
- **输出长度**：16 域短文 **`256 tokens`**；IDE 补全 FIM **`192 tokens`**
- **理论缓存命中率上限**：16 域短文 **`0.0%`**（纯考 Decode 极限）；IDE 补全 FIM **`68%–80%`**（仓内代码高复用）

### <a id="ds-long-context-1m"></a>2.6 128K–1M 超长上下文梯度扫描集
- **适用业务场景**：单卡超长文档 / 全代码仓扫描线性度与 KV 容量上限验证
- **数据来源与构造**：`Bench V2` `long_ctx_scan_128k` 及单卡 `128K / 256K / 512K / 1M` 梯度长文档集
- **输入长度**：**`128K → 256K → 512K → 1M`**（实测达 `838.9K–1,000K tokens`）
- **输出长度**：**`128 – 256 tokens`**
- **理论缓存命中率上限**：**`0.0%`**（强制纯冷，真实考核长序列线性扩展）

### <a id="ds-suite3-mm-10k"></a>2.7 Suite 3 重多模态图文集（`10K + 16 图`）
- **适用业务场景**：高并发重多模态输入 TTFT 与 PD `strip-d` 传输隔离验证
- **数据来源与构造**：`tools/mm_bench/qwen4_mm_ttft_probe.py`，16 张确定性 `512×512` 图像 + 按真实分词器校准提示词
- **输入长度**：**`~10,000 tokens`**（含 16 张图像视觉 token）
- **输出长度**：**`256 tokens`**
- **理论缓存命中率上限**：**`0.0%`**（纯冷）

### <a id="ds-mme-2374-thinking"></a>2.8 全量 MME 2,374 题精度门禁集 & 深度思考集
- **适用业务场景**：全量无损精度验收（含关思考、开思考、单卡算子栈及休眠/唤醒同卡配对）与长思维链吞吐压测
- **数据来源与构造**：公开权威 **MME Benchmark 全部 14 个子任务 `2,374` 题（零抽样）** + `Bench V2` `thinking_reasoning` 吞吐集
- **输入长度**：MME 为原生分辨率单图 + 标准提问；`thinking_reasoning` 吞吐集为 **`~80–256 tokens`**
- **输出长度**：
  - MME 关思考：`max_tokens=2048`（防截断）；
  - MME 开思考：`max_tokens=8192`（实测 2,374 题中位 **`142`** / P95 **`694`** / 最长 **`2,245 tokens`**，`0` 截断）；
  - `thinking_reasoning` 吞吐压测：**`2,048 tokens`**
- **理论缓存命中率上限**：**`0.0%`**（全量纯冷，严禁抽样或人为短截断）

### <a id="ds-open-agent-trace"></a>2.9 开源多租户有状态多轮 Agent 轨迹集（零造轮子复用 `Mooncake FAST'25` & `LMCache`）
- **适用业务场景**：考核真实多轮 Agent 动态特征——上下文逐轮递增、轮间外部工具停顿（Think Time）、子 Agent 前缀树分叉（Fork）以及混合模型（Attention KV + GDN 线性循环态）跨轮恢复/分层卸载调度
- **数据来源与构造（严格复用开源标准，不重复造轮子）**：
  - 主力：`kvcache-ai/Mooncake`（Apache-2.0）`FAST25-release/traces/toolagent_trace.jsonl`（`23,608` 条真实线上多轮工具调用轨迹）与 `conversation_trace.jsonl`（`12,031` 条多轮对话轨迹）；
  - 补充：`LMCache/lmcache-agent-trace`（OpenHands / mini-SWE-agent 真实长轨迹，支持与 NVIDIA `AIPerf --user-centric-rate` 对齐）；
  - 通过 `ascend_vllm.devtools.bench.mooncake_trace_adapter` 零依赖解析 `{timestamp, input_length, output_length, hash_ids}` 并还原前缀树拓扑。
- **输入 / 输出长度**：`toolagent_trace` 均值 **`~8,596 / 182 tokens`**；`conversation_trace` 均值 **`~12,035 / 343 tokens`**（长尾递增至 `20K–150K`）
- **理论缓存命中率上限**：按真实 `hash_ids` 前缀树动态测算（典型多轮 Agent 轨迹达 **`90%–97%`**）

### <a id="ds-longctx-kv-and-tidal"></a>2.10 长上下文 KV 显存墙兑现集 & 潮汐弹性 4 阶段压测集
- **适用业务场景**：为“显存容量轴优化（`O30B v3 / O34 v2 / O31-V2`）”与“弹性/混部轴能力（`level=1` 休眠唤醒 + `kv_both` 1ms 角色切换）”提供贴合真实业务的专属 Bench（绝不为了跑分造假）
- **长上下文 KV 显存墙集**：`24K` 独有长上下文 + 唯一随机前缀（`APC=0%`，`max_tokens=256`，`--gpu-memory-utilization 0.90` 自动 KV 分配，去除固定 `--kv-cache-memory-bytes` 锁死），在单卡 D 上阶梯推高并发（`c=16 → 64`）自然撞上 `97–98%` KV 显存墙。三臂同卡实证（全阶梯 `0` 抢占 `0` 错，`TPOT p50 < 60ms`）：
  - `Arm A（Arm1+O32 基线）`：`KV=1,220,805 tokens`、`max_running=36`、满载 `c=64` **`349.8 tok/s`**（`TPOT p50 56.13ms`）；
  - `Arm B（+O30B v3, -803.7MB）`：`KV=1,277,160 (+4.6%)`、`max_running=38 (+5.6%)`、满载 `c=64` **`356.0 tok/s (+1.8%)`**（`TPOT p50 55.65ms`）；
  - `Arm C（+O30B v3 + O34 v2, -2.08GB）`：`KV=1,318,318 (+8.0%)`、`max_running=39 (+8.3%)`、满载 `c=64` **`387.8 tok/s (+10.9%)`**（`TPOT p50 57.20ms`）— `O30B` 贡献并发头裕主力，`O34 v2` 叠加草稿计算加速贡献 `+9.1pp` 吞吐主力。
- **潮汐弹性 4 阶段集（`mallm ops tidal-bench`）**：`阶段 1 稳态 8P+8D → 阶段 2 低谷 4 卡 level=1 休眠释 212 GiB → 阶段 3 突发洪峰 2.68s 暖唤醒 + 0.8ms kv_both 切 7P+9D → 阶段 4 退峰回归 8P+8D`，全程零报错零断流并直连实时监控看板回放

---

## 3. 客户自有业务数据集 1 天快速接入

- **接入方式**：提供脱敏真实业务回放样本（标准 JSONL，每行含 `prompt` / `messages` 与 `max_tokens`）；
- **自动产出**：通过 `mallm bench v2` 与 `compute_oracle_prefix_ceiling()` 在 **1 天内** 自动测算：
  1. 真实业务的输入/输出长度分位数分布（P50 / P90 / P99）；
  2. 不同 KV 块大小（`640` vs `1152`）下的固有理论缓存命中率上限 $r_{\text{oracle}}$ 与工作集 HBM 压力；
  3. 实测双端缓存捕获率 $\eta_P / \eta_D$、最优 `P:D` 拓扑配比及 `MTP=1/2` 性价比选型。
- **脚本级复现命令**：另见 [qwen4_dataset_generation_spec.md](../qwen4/qwen4_dataset_generation_spec.md)。
