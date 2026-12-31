# 单场景推理云服务优化成果与交付手册

> **适用对象**：云服务交付工程师、方案架构师及评估单场景推理容量与成本的客户团队。
> **核心度量口径**：以 **`Max Goodput / Card @ SLO`**（`max_goodput_per_card_at_slo`）作为唯一主容量 KPI；物理能效（`tok/MW`）作为独立解耦遥测指标并行汇报，不篡改 SLO 达标判定；在途并发（`max_concurrent_users_at_slo`）作为 Little's Law 辅助遥测指标（`L = QPS × W`）。
> **延伸参考**：[Benchmark v3 复现与架构指南](benchmark_v3_guide.md) · [6 阶段端到端研发生态链](rd_ecosystem_chain.md) · [Agent 配置与快速启动指南](../agent_setup_guide.md)

---

## 1. 价值总览：从“盲调数周”到“小时级画像 → 选型 → 寻边 → 交付”

传统单场景大模型推理交付往往陷入三类高成本陷阱：**盲目调参**（靠经验反复改 `max_num_batched_tokens` 或关投机解码，反而撞上物理地板丢吞吐）、**架构错配**（严 ITL 场景硬扛混部、或混合多负载场景盲上静态 PD 导致资源浪费）、以及**口径失真**（用合成假前缀测出虚高吞吐，上线真实业务即触发首字/单字雪崩）。

本交付体系通过跨芯片（Atlas A3 `910C` / Atlas A5 `950DT` / NVIDIA H800）、跨拓扑（混部 DP + 智能路由 vs `4P+12D` PD 分离）、真实公开语料（零合成盐）的系统性实机验证，沉淀出可直接复用的**物理定律、选型决策树、排雷红线与 7 大零依赖代码资产**，将单场景客户交付压缩为标准化的 **4 步小时级闭环**：

1. **场景画像（15 分钟）**：提取客户单场景真实语料的 Prompt 长度分布、前缀共享率（APC 命中潜力）、多模态占比与 SLA 约束（特别是是否要求严 `ITL <= 120ms`）。
2. **芯片与拓扑直选（5 分钟）**：直接套用 §2 决策树锁定目标加速卡（A5 vs A3）与最优拓扑（混部 `v5.9` vs PD 分离），跳过数周架构试错。
3. **开环 SLO 寻边与功耗实测（30 分钟）**：通过 `pareto_sweeper` 指数爬坡 + 二分寻边锁定真实 SLO 悬崖，同步通过 `.so` 底层接口采集拓扑校准后的整机物理功耗（`tok/MW`）。
4. **6 道门禁交付验收（10 分钟）**：通过 `verify_submission` 完成数据溯源、集群一致性、APC 清空验证与精度门禁核验，输出可审计的交付报告。

---

## 2. 单场景快速选型决策树

```mermaid
flowchart TB
  Start["单场景客户业务画像<br/>(Prompt 长度 · APC 命中率 · SLA · 模态)"]
  Q1{"是否要求严 ITL <= 120ms<br/>且存在重预填 RAG / 长上下文?"}
  Q2{"单场景特征以短控/视觉为主<br/>还是长文/多轮为主?"}
  Q3{"Prompt 共享前缀率 (APC)<br/>是否高 (>= 70%)?"}

  PD_RAG["推荐: Atlas A3 4P+12D PD 分离<br/>MooncakeConnectorV2 + rsi-pd-router<br/>MNBT=16384 · MTP=1 · max_tokens=512<br/>(RAG 容量几乎不随共享前缀长度衰减)"]
  PD_COLD["推荐: Atlas A3 4P+12D PD 分离<br/>防队头阻塞 (HOL) + 0 条 >120ms<br/>真 0% APC 仍达混部 2.0x; 关注 P 侧 TTFT"]
  MIX_A5["推荐: Atlas A5 (950DT) 混部 DP<br/>+ starter_rr_proxy v5.9 (lane_affinity_rr)<br/>单卡短控 2.6x / 4路视觉 1.4x 领先"]
  MIX_A3["推荐: Atlas A3 (910C) 混部 DP<br/>+ starter_rr_proxy v5.9 (lane_affinity_rr)<br/>MNBT=16384 · MTP=1 · 单卡多轮 1.3x / 长文 1.4x"]

  Start --> Q1
  Q1 -- "是 (严 ITL + 重预填)" --> Q3
  Q1 -- "否 (多场景混合 / TTFT 主导 / 潮汐)" --> Q2
  Q3 -- "是 (高 APC RAG)" --> PD_RAG
  Q3 -- "否 (冷长文 / HOL 混合)" --> PD_COLD
  Q2 -- "短工具调用 / 4路视觉实时感知" --> MIX_A5
  Q2 -- "多轮对话 / 长文混部 / 潮汐混合流" --> MIX_A3

  classDef entry fill:#dbeafe,stroke:#2563eb,color:#0f172a,stroke-width:1.5px;
  classDef decision fill:#fef3c7,stroke:#d97706,color:#0f172a,stroke-width:1.5px;
  classDef pd fill:#dcfce7,stroke:#16a34a,color:#0f172a,stroke-width:1.5px;
  classDef mix fill:#f3e8ff,stroke:#7c3aed,color:#0f172a,stroke-width:1.5px;

  class Start entry;
  class Q1,Q2,Q3 decision;
  class PD_RAG,PD_COLD pd;
  class MIX_A5,MIX_A3 mix;
```

### 单场景画像与推荐配置速查表

| 业务场景画像 | Prompt / APC 特征 | 核心 SLA 约束 | 推荐芯片与拓扑 | 核心启动与路由参数 |
| :--- | :--- | :--- | :--- | :--- |
| **高共享前缀知识库 / RAG** | `~2.3K–10.3K` tok，字节-0 共享前缀（APC `>= 85%`） | 严 `ITL <= 120ms` + 高吞吐 | **Atlas A3 `4P+12D` PD 分离** | `MooncakeConnectorV2` + `rsi-pd-router`，双侧 `MTP=1`，`MNBT=16384`，`max_tokens=512`，压测显式设 `--max-concurrency 512` |
| **冷长上下文 + 短指令混合（防 HOL）** | `~16.3K` tok 冷文档（`0%` APC）与短指令混合 | 严 `ITL <= 120ms`、零截断 | **Atlas A3 `4P+12D` PD 分离** | 双侧 `MTP=1`，`MNBT=16384`；真 `0%` APC 下由 P 侧 TTFT 定顶，按需评估提高 P 侧配比 |
| **综合多负载混合生产流 / 潮汐流量** | 短控 + 多轮 + 视觉 + 长文并发混跑 | TTFT 主导、综合分与弹性优先 | **Atlas A3 混部 DP + `v5.9` 路由** | `MNBT=16384` + `MTP=1`；`starter_rr_proxy --router-strategy lane_affinity_rr --long-chars 30000 --long-per-die 8` |
| **高频短工具调用 / 4 路视觉实时感知** | 短 Prompt（FC AST）或 4 路实景图像 | 低延迟 + 单卡高密度 | **Atlas A5 (`950DT`) 混部 DP** | 启用前缀亲和与非阻塞 SSE 代理；注意 A5 镜像版本对应的 `VLLM_KV_CACHE_LAYOUT`（`BLHNC` / `LBHNC`） |
| **持续多轮对话 / 长上下文经济承载** | 多轮上下文累积、高显存与 KV 复用需求 | 平稳吞吐与单卡性价比 | **Atlas A3 (`910C`) 混部 DP** | 开启 APC 前缀缓存 + `v5.9` 前缀亲和与短请求过载泄洪（`--short-affinity-max-inflight 6`） |

---

## 3. 实机验证核心战果与高价值排雷清单

> 以下全部数据均基于真实公开车域与智能座舱语料（PandaSet CC BY 4.0、COVESA VSS Apache-2.0、NHTSA 美国联邦公有领域召回/投诉档案，零字节-0 合成盐），在同一开环 SLO 寻边口径下实机测得。

### 3.1 两大互补服务定律实证（Atlas A3 16-Die / 8 卡实测）

#### 定律一：多场景混合流（TTFT 主导）→ 混部 DP + `v5.9` 智能路由胜出
- 保持默认 `MNBT=16384` + `MTP=1`，无需为迎合单类指标硬拆静态 PD 导致闲置。
- 在 16-Die 混部 DP 之上引入 `starter_rr_proxy` `v5.9`（`lane_affinity_rr`）后，AD-6 综合商业得分由 **`39.30` 跃升至 `49.91`**（**`+10.6` 分**，反超静态 PD）。

#### 定律二：严 ITL（`<= 120ms`）+ 重预填 RAG / 冷长文 → PD 分离（`4P+12D`）决定性胜出
同一 Atlas A3 16-Die 集群切至 `4P+12D`（`MooncakeConnectorV2` + `rsi-pd-router`，双侧 `MTP=1`，`max_tokens=512` 实现 `trunc=0.00`）后：

| 场景与输入长度 | 混部 DP（16 Die） | `4P+12D` PD 分离（同 16 Die / 8 卡） | 关键物理机理与边界说明 |
| :--- | :--- | :--- | :--- |
| **高 APC RAG (`hot_manual_rag`, `~2.3K` tok)** | `0 QPS`（`SLA 3.2%`, `itl99 250.4ms`） | **`46.03 QPS`**（`5.754`/卡，`SLA 100%`，`itl99 23.8–47.5ms`，`0/1,381 >120ms`，`2.40 kW`，`3.81M tok/MW`） | P 侧 APC `85.1%` / KV 占用 `3.8%`；D 侧外部前缀命中 `99.7%`（KV 传输 `48.5MB / 1.05ms`），MTP 接受率 `72.5%` |
| **高 APC RAG (`hot_manual_rag`, `~10.3K` tok, 默认 `c=256`)** | `0 QPS`（`SLA 9.4%`, `itl99 236.7ms`） | **`43.73 eff / 44.00 ach QPS`**（`5.467`/卡，`SLA 99.4%`，`itl99 48.1ms`，`0/1,320 >120ms`，`2.30 kW`，`4.06M tok/MW`） | 39 份召回公报共享前缀；P 侧 APC `85–93%`，D 侧外部 KV `99.9%`（`63.3MB / 1.63–1.72ms`）；**高 APC 下 RAG 容量几乎不随共享前缀长度衰减**（修正线性 `1/token` 衰减直觉）；此点受压测默认 `--max-concurrency 256` 限制 |
| **高 APC RAG (`hot_manual_rag`, `~10.3K` tok, 放开 `c=512`)** | `0 QPS` | **`72.03 eff / 73.67 ach QPS`**（**`9.004`/卡**，`SLA 97.78%`，`itl99 69.1ms`，`14/2,210 = 0.6% >120ms`，`ttft95 1015.5ms`，`tpot95 30.7ms`，`2.34 kW`） | 解除压测端 `256` 并发默认钳制后容量再涨 **`+65%`**（`target 104` 点 `72.97 eff / 74.10 ach QPS`、`SLA 98.47%`、`0/2,223 >120ms`，再次触及压测端 `in_flight=512` 护栏） |
| **冷长文 HOL (`cold_longctx_hol`, `~16.3K` tok, 真 `0%` APC)** | **`2.90 QPS`**（`0.363`/卡，ITL 尖峰受限） | **`5.867 QPS`**（`0.733`/卡，`in_flight=20`，混部 **`2.0×`**，`trunc=0.00`，`0` 条 `>120ms`，`itl99 23.5–25.8ms`） | `243/243` 全量核验 `cached_prompt_tokens=0`（真 `0%` APC）；解码侧零尖峰，触顶由 P 侧冷预填 **TTFT** 决定（`8.10 QPS` 时 SLA 跌至 `86.83%`） |
| **冷长文 HOL (`cold_longctx_hol`, `~16.3K` tok, `68.5%` 块级复用态)** | `2.90 QPS` | **`18.83 eff / 19.67 ach QPS`**（`2.354`/卡，`SLA 95.8%`，`itl99 35.5ms`，`0/590 >120ms`） | **诚实口径标注**：此组实测处于 `1:3` HOL 混合 + **`68.5%` 块级 APC 复用态**（非真 `0%` APC），用于衡量存在部分块级复用时的长文收益上限 |
| **短工具调用 (`short_fc_online`, 同 PD 集群验证)** | `2.167 QPS`（`0.271`/卡） | **`3.87 QPS`**（`SLA 100%`，`itl99 23.8ms`） | 验证同一 `4P+12D` 集群兼顾低延迟短控的稳定性 |

### 3.2 跨代芯片选型矩阵（Atlas A3 16-Die vs Atlas A5 4-Die 同语料实测）

| 硬件规格与拓扑 | `short_fc_online` | `multiturn_chat` (COVESA) | `vision_surround_4cam` (PandaSet, 2.5s SLA) | `cold_longctx_hol` (NHTSA ~6K / ~16.3K) | `hot_manual_rag` (NHTSA ~2.3K / ~10.3K) | 功耗后端 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **`atlas_a3_910c_16die`**<br>(16 Die / 8 卡) | **2.167 QPS** (`0.271`/卡)<br>`4P+12D`: **3.87 QPS** | **5.333 QPS** (`0.667`/卡) | **2.167 QPS** (`0.271`/卡) | `~6K`: **2.967 QPS** (`0.371`/卡)<br>`~16.3K`: 混部 **2.90** / `4P+12D` 真 `0%` APC **5.867 QPS** (`0.733`/卡) | `~2.3K`: `4P+12D` **46.03 QPS** (`5.754`/卡)<br>`~10.3K`: `4P+12D` **72.03 eff / 73.67 ach QPS** (`9.004`/卡, `c=512`) | `dsmi` (`1.001×`, 双 Die 去重; 高载自动 `npu-smi-fallback`) |
| **`atlas_a5_950dt_4die`**<br>(4 Die / 4 卡) | **2.833 QPS** (`0.708`/卡) | **2.067 QPS** (`0.517`/卡) | **1.500 QPS** (`0.375`/卡) | `~6K`: **1.033 QPS** (`0.258`/卡) | *待 `512t` 复测* | `dsmi` (`0.9998×`, 单 Die 防折半) |
| **单卡相对优势** | **A5 领先 2.6×** | **A3 领先 1.3×** | **A5 领先 1.4×** | **A3 领先 1.4×**（`~6K` 同口径） | — | 全栈 `.so` 对齐 `1.000×` |

- **选型结论**：低延迟短控与多路视觉实时感知优先 **Atlas A5 (`950DT`)**；冷长上下文预填与持续高并发多轮对话优先 **Atlas A3 (`910C`)**。

### 3.3 `v5.9` 混部入口智能路由（`starter_rr_proxy.py --router-strategy lane_affinity_rr`）

针对多场景混合生产流，`starter_rr_proxy` `v5.9` 在零外部依赖的前提下实现 **4 大入口治理机制**，将 AD-6 综合得分从 `39.30` 推高至 **`49.91`（`+10.6` 分反超静态 PD）**：

| 机制 | 核心 CLI 参数 | 解决的生产痛点 |
| :--- | :--- | :--- |
| **1. 长短请求分道隔离** | `--long-chars 30000` · `--long-per-die 8` | 限制单卡在途长请求上限，避免长预填铺满全集群阻塞短请求 |
| **2. 轻量前缀亲和路由** | 内置快速前缀哈希（多模态大包切片免全量 JSON 解析） | 将相同前缀请求优先导向同一后端卡，显著提升混部 APC 命中率 |
| **3. 冷前缀并流唤醒** | `--prefix-coalesce-ms` · `--coalesce-min-chars 1000` | 同前缀并发冷请求到达时由首请求预热、后续请求短暂合流，消除重复冷预填风暴 |
| **4. 短请求泄洪与接入加固** | `--short-affinity-max-inflight 6` · `--backlog 1024` · `--workers` | 热点卡短请求超阈值自动泄洪；配合 `SO_REUSEPORT` 与 `read1(4096)` 非阻塞 SSE 直推消除 SYN 丢包与流式首字缓冲卡顿 |

### 3.4 四大负结果与高价值排雷红线（交付必读）

1. **红线 1 · 严禁盲目缩减 `max_num_batched_tokens`（`16384 → 4096 → 2048`）**：实测混部场景下硬砍 `MNBT` 会撞上块大小无关的 **`~190ms` ITL 地板**，同时直接损失 **`-30%`** 长上下文容量（`2.967 → 2.067 QPS`）。**正解**：保持 `MNBT=16384`，严 ITL 需求直接采用 PD 分离。
2. **红线 2 · 严禁为压低 ITL 而关闭 MTP 投机解码**：关闭 MTP 仅将混部 `itl99` 从 `250.4ms` 微降至 `173.7ms`（依然 `32/32 >120ms`，无法消除 `~177–179ms` 预填阻塞），却导致单字解码延迟恶化约 **`2×`**（`TPOT95 12.8–19ms → 27.3–31.5ms`）。**正解**：混部与 PD 双侧均保持 `MTP=1`。
3. **红线 3 · 警惕压测端 `256` 隐形并发天花板（`pareto_sweeper --max-concurrency` vs 路由槽位表）**：高 APC RAG 在 `4P+12D` 上实测曾在 `in_flight=256` 处提前触顶（`43.73 QPS`），极易误判为 `rsi-pd-router` 的编译期 `MAX_SLOTS=256`（该常量实为后端节点槽位表，支持每池 256 dies，并非请求并发上限）；真正钳制来自压测端 **`pareto_sweeper.py --max-concurrency` 默认值 `256`**（loadgen 信号量）。调高至 `--max-concurrency 512` 后，同集群实测吞吐立刻释放 **`+65%`** 至 **`72.03 eff / 73.67 ach QPS`**。**正解**：高吞吐 RAG 寻边务必显式核对压测端 `--max-concurrency` 与代理 `--max-inflight-per-backend`。
4. **红线 4 · 昇腾 `.so` 功耗双 Die 去重 / 单 Die 防误折半，及 PD 响应字段口径**：`power_telemetry.py` 优先调用 `libdrvdsmi_host.so`（偏差 `>12%` 自动平滑切换 `npu-smi-fallback`），并通过 `_detect_npu_dies_per_chip()` 对双 Die 卡（如 A3 910C）执行 `(even, odd)` Die 对整卡功耗去重、对单 Die 卡（如 A5 950DT）严格防误折半。另须注意：PD 路由下客户端响应体中的 `usage.cached_prompt_tokens` 会保持为 `0`（路由不回填该字段），核验真实 APC 命中率须以引擎侧指标为准。

---

## 4. 可交付代码资产包 & 客户单场景数据集 4 步接入 CLI

### 4.1 7 大核心零依赖交付代码资产

| 模块路径 | 交付阶段 | 核心职责与交付价值 |
| :--- | :--- | :--- |
| `infer_rsi/ops/starter_rr_proxy.py` | S1 · 入口代理 | 零依赖 N 副本代理；内置 `v5.9` (`lane_affinity_rr`) 长短分道、前缀亲和、冷前缀并流、短请求泄洪与非阻塞 SSE 直推 |
| `infer_rsi/bench/dataset_adapters.py` | S1 · 语料适配 | 零外部依赖构建 100% 开源可商用语料（NHTSA 冷长文/高 APC RAG、COVESA 多轮）与通用云扩展（`sharegpt`/`bfcl`/`manual`），严守零字节-0 盐 |
| `infer_rsi/ops/launch_lint.py` | S0 · 启动体检 | 启动前静态门禁，拦截缺失环境变量、代理 backlog 过小、芯片不匹配参数与已退役开关，避免带病起服 |
| `infer_rsi/bench/pareto_sweeper.py` | S2 · 容量寻边 | 开环 SLO 帕累托悬崖探测器（`--engine auto` 自动路由 `vllm bench serve` / `aiperf` / 内置补丁层），支持自动 APC 清空与过载探测 |
| `infer_rsi/bench/power_telemetry.py` | S2 · 物理能效 | `.so` 优先物理功耗采集器（Ascend `libdrvdsmi_host.so` → `npu-smi` → `libdcmi.so`；NVIDIA `nvidia-smi`），内置双 Die 去重与单 Die 防误折半 |
| `infer_rsi/bench/verify_submission.py` | S4 · 交付门禁 | 6 道防作弊硬门禁（语料溯源、集群一致性、APC 清空零失败、`enable_thinking=false`、全量 MME 精度门禁、时间窗校验） |
| `infer_rsi/ops/tool_kb_profiler.py` | S5 · 效能复盘 | 100% 自动默认埋点与四象限反腐化分析器，追踪交付工具链调用耗时、失败率与知识命中，形成持续演进闭环 |

### 4.2 拿到客户单场景数据集后的 4 步标准接入 CLI

> 若客户暂未提供脱敏语料，Step 1 可直接用内置公开语料构造器生成等价画像集；若客户已提供自有 JSONL（每行含 `messages` 或 `prompt`），可直接传入 Step 3 的 `--dataset-path`。

#### Step 1 · 数据集适配与零盐标准化（`dataset_adapters.py`）

```bash
# 示例 A：无客户语料时，快速构建 100% 开源可商用单场景代表集（如 ~10.3K 高 APC RAG）
python3 -m infer_rsi.bench.dataset_adapters \
  --format nhtsa-fetch --dst data/nhtsa_raw.json
python3 -m infer_rsi.bench.dataset_adapters \
  --format nhtsa-rag --src data/nhtsa_raw.json --dst data/customer_scene.jsonl \
  --shared-prefix-chars 35000 --max-items 64

# 示例 B：客户为通用云对话或工具调用语料时，可选 sharegpt / bfcl / manual 适配器转换
python3 -m infer_rsi.bench.dataset_adapters \
  --format sharegpt --src data/customer_raw.json --dst data/customer_scene.jsonl --max-items 128
```

#### Step 2 · 启动前静态体检与入口代理就绪（`launch_lint.py` + `starter_rr_proxy.py`）

```bash
# 2.1 对部署启动脚本与代理配置执行零卡静态体检（按目标芯片选 a3 / a5 / gpu）
python3 -m infer_rsi.ops.launch_lint \
  --script deploy/launch_cluster.sh \
  --proxy-file infer_rsi/ops/starter_rr_proxy.py \
  --target-chip a3

# 2.2 混部场景拉起 v5.9 智能入口代理（PD 分离场景则启动 router/ 下的 rsi-pd-router）
python3 -m infer_rsi.ops.starter_rr_proxy \
  --host 0.0.0.0 --port 8000 \
  --backend-base-port 8100 --num-backends 16 \
  --router-strategy lane_affinity_rr \
  --long-chars 30000 --long-per-die 8 \
  --short-affinity-max-inflight 6 --backlog 1024
```

#### Step 3 · 开环 SLO 帕累托寻边与 `.so` 物理功耗测算（`pareto_sweeper.py`）

```bash
# 高吞吐 RAG 场景务必显式设 --max-concurrency 512，避免触发默认 256 信号量钳制
python3 -m infer_rsi.bench.pareto_sweeper \
  --url http://127.0.0.1:8000 \
  --model qwen4-35b-a3b \
  --scenario hot_manual_rag \
  --dataset-path data/customer_scene.jsonl \
  --hw-profile atlas_a3_910c_16die \
  --num-dies 16 \
  --engine auto \
  --power-source auto \
  --reset-url http://127.0.0.1:8000/reset_prefix_cache \
  --max-concurrency 512 \
  --qps-low 1.0 --qps-high 96.0 --warmup-s 10 --steady-s 60 \
  --out results/frontier_customer_scene.json
```

#### Step 4 · 6 道防作弊交付验收与工具链效能复盘（`verify_submission.py` + `tool_kb_profiler.py`）

```bash
# 4.1 对商业综合压测结果执行 6 道防作弊门禁验收（附全量 MME 无损精度报告）
python3 -m infer_rsi.bench.verify_submission \
  --result results/cc_scorecard.json \
  --mme-result results/mme_full_2374.json

# 4.2 汇总本次交付全流程工具调用耗时、失败率与优化建议
python3 -m infer_rsi.ops.tool_kb_profiler analyze
```

### 4.3 交付收口核对清单

- [ ] **主 KPI 完整落盘**：`Max Goodput / Card @ SLO`、`SLA 达标率`、`TTFT P95`、`ITL P99`、`>120ms` 违约计数、截断率（`trunc=0.00`）全部可追溯。
- [ ] **功耗口径已校准**：`power_backend`、`avg_power_w` 与 `tok/MW` 独立上报；双 Die 卡已去重、单 Die 卡未折半。
- [ ] **无隐形并发钳制**：确认最高有效 QPS 未被压测端 `--max-concurrency` 或代理 `--max-inflight-per-backend` 提前封顶。
- [ ] **精度与基线无损**：全量 MME（`2,374` 题，`enable_thinking=false`）达标且新优化开关保持默认关闭（opt-in）。
