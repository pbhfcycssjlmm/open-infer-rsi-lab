# 昇腾 Atlas A3 高质量大模型推理云服务：实测性能、数据集透明口径与选型白皮书（`For 客户`）

> **🚀 第一步推荐（交互式多合一体验）：** 直接让您的 Agent 运行 `infer-rsi ops live-dashboard`（或打开本地单文件 [实时监控 × 全景实证 × 交互式白皮书平台](live_console.html)），一屏聚合**实时算力监控与压测预期对照（Tab 1）× Beyond InferenceX 帕累托全景（Tab 2）× 数据集悬浮即查与选型白皮书（Tab 3）**——查看任意性能指标时，**鼠标悬浮在数据集徽章上即可直接查看输入/输出/理论命中率**，点击可直跳完整数据集卡片，无需反复跳转文档。  
> **先亮测试条件，再谈实测成绩。** 脱离输入长度、输出长度与前缀缓存命中率孤立报高吞吐没有商业参考价值。  
> 本文全部指标均在昇腾 Atlas A3（`910C`）实机上按 **P+D 总卡数归一化**（`tok/s/die`、`tok/MW`）严格同机测得，每一行成绩均前置声明验证数据集条件并附直达链接，完整构造与防作弊口径见独立真源 **[《业务场景验证数据集与理论缓存命中率规范》](references/benchmark_datasets_and_oracle_spec.md)**。

---

## 1. 业务场景实测成绩总览（前置声明数据集：入 / 出 / 理论缓存命中率）

> 标杆模型：`Qwen4-35B-A3B`（3B 激活 MoE，W4A8，`320-vCPU` Atlas A3 同机对照；`192-vCPU` 独立测绘见第 2 节）。

| 客户业务场景 | 实测数据集条件（入 / 出 / 理论命中率 $r_{\text{oracle}}$） | 实测核心性能与能效（P+D 总卡归一化） | 客户直接业务价值 |
|---|---|---|---|
| **1. 大规模多租户 Agent 云集群**（16 卡 `8P+8D`） | **[16 卡多租户 24K Zipf 洪峰集](references/benchmark_datasets_and_oracle_spec.md#ds-multitenant-24k)**<br>• 5 大开源 Agent + 真实代码仓，120 租户 `Zipf s=1.50` / 240 租户 `Zipf s=1.30`<br>• 入 **`~24K`** / 出 **`256`** / 稳态上限 **`~97.6%`**<br>• 工作集 `2.9M–9.6M` 远超单卡 `988K` HBM | • **Full 6-Pack 120 租户**：**`393.81 tok/s/die`**（`6,301 tok/s`，**`+54.0%`** vs Stock `255.71` / `+36.1%` vs 5-Pack）<br>• TTFT P50/P95：**`2.98s / 6.81s`（`-29.2% / -45.8%`）**；P 捕获率 **`95.5%`**；`O31` 增容 `+12.08 GiB` KV<br>• **240 租户 Zipf**：**`2,608 tok/s`**（`+24.3%` vs Stock / `+55.7%` vs 严粘性，TTFT P95 `1.3s [-88%]`） | 跨多卡工作集不抖动、大客户爆单不拖垮长尾，16 卡吞吐跃升 `+54%` 且尾延腰斩 |
| **2. 8 卡多租户 Agent Cloud**（均质 & 突发洪峰） | **[8 卡 120 租户 15.4K 集](references/benchmark_datasets_and_oracle_spec.md#ds-multitenant-16k)**<br>• 5 大开源 Agent + 真实代码仓，120 租户工作集 `1.84M = 1.87×` 单卡 HBM<br>• 入 **`~15.4K`** / 出 **`256`** / 稳态上限 **`98.37%`**<br>• 洪峰 `Zipf s=1.30`（第 1 租户占 `35.8%`） | • **均质 `c=192`**：**`560.60/die` · `4.485M tok/MW`（`5.79×` 基线）**，双端捕获率 **`100% / 99.99%`**<br>• **Zipf 洪峰 `c=192`**：**`623.24/die` · `4.730M tok/MW`（`6.11×` 基线）**，`TPOT P99 31.99ms` PASS<br>• 对照前景前缀盲路由：仅 `159.03/die` · `TTFT P95 22.4s` · `0.775M/MW` | 消除多租户 LRU 缓存坍塌，单位算力与能效飙升 `3–6×` |
| **3. 多轮 Agent / RAG 三态拓扑相变**（8 卡同池切换） | **[开源 Agent 16K 三档定 APC 集](references/benchmark_datasets_and_oracle_spec.md#ds-agent-harness-16k)**<br>• 5 大开源 Agent 官方系统提示词原生切齐<br>• 入 **`15.8K–16.0K`** / 出 **`256`**（长输出对照 `1,024`）<br>• 理论命中严格分层：**`0.0%` / `80.1%` / `97.1%`** | • **`0.0%` 纯冷**：`6P+2D` 胜（`139.81/die`, TTFT `-46.9%` vs `4P+4D`）<br>• **`80.1%` 稳态**：`5P+3D` 全胜（`394.17/die`, `2.32M tok/MW`）<br>• **`97.1%` 热共享**：`4P+4D` 胜——`c=128` **`544–591/die`**；Codex `c=192` **`703.13/die`（`5.148M tok/MW`, `34.13ms` PASS）** | 不拿错误配比白烧电费（消除 65% 空转 Prefill 功耗税），按真实命中率精准选型 |
| **4. 综合生产混合在线流量**（Suite 2 SLA） | **[Suite 2 综合混合生产集](references/benchmark_datasets_and_oracle_spec.md#ds-suite2-mixed-prod)**<br>• `45%` 对话（中位 `512/256`）+ `30%` Coding（`4K/320`）+ `25%` RAG（`12K/256`）<br>• `0.35.0` 实测命中 `49%–78%`；`0.34.0` **`0%` 关缓存** | • **`v0.35.0` `4P+4D`**：**`35.0 QPS` 达 `305.35 tok/s/die`**（`TPOT P90 25.26ms` / `39.6 tok/s/user`）<br>• **`v0.34.0` 长稳基线 `3P+1D`**：`6.15 QPS` **`261.44 tok/s/die`**（`1.442M tok/MW`）；`99.99%` 长稳 `30,000` 零错、`TTE 427.69 h` | 8 卡单池稳承 `35 QPS` 混合在线流量，7×24 稳态零毛刺 |
| **5. 极速短文 Decode / IDE 实时补全** | **[16 域短文 & IDE FIM 补全集](references/benchmark_datasets_and_oracle_spec.md#ds-short-fim)**<br>• 短文：入 **`~50–100`** / 出 **`256`** / 命中 **`0.0%` 纯冷**<br>• FIM：入 **`~3.8K`** / 出 **`192`** / 命中 **`68%–80%`** | • **短文 `4P+4D` `MTP=1`**：`c=192` **`867.41/die`（`27.67ms`）**；`c=256` **`999.23 tok/s/die`（`7,994 tok/s`, `7.603M tok/MW`, `32.02ms` PASS）**<br>• **IDE 补全 FIM**：`4P+4D` **`313.00/die`**（`25.56ms`, `2.08M tok/MW`） | 高频路由、实时补全逼近千 tok/s 单卡天花板，能耗压至 `0.132 J/tok` |
| **6. 超长上下文单卡扫描**（`128K – 1M`） | **[128K–1M 超长上下文梯度扫描集](references/benchmark_datasets_and_oracle_spec.md#ds-long-context-1m)**<br>• 入 **`128K → 256K → 512K → 1M`** / 出 **`128–256`**<br>• 理论命中：**`0.0%` 强制纯冷** | • 单卡 `TP=1`（`1.14M` KV/die）严格线性扩展（`128K 15.5s → 1M 121.3–139.0s`）<br>• Decode TPOT 恒定 `19.4–20.5ms`，KV 峰值 `<10.2%` | 单卡直通百万上下文，免多卡张量并行通信税 |
| **7. 弹性秒级热休眠/唤醒 & 精度门禁** | • **[Suite 3 重多模态图文集](references/benchmark_datasets_and_oracle_spec.md#ds-suite3-mm-10k)**（`10K+16图`, `0%`）<br>• **[全量 MME 2,374 题精度与思考集](references/benchmark_datasets_and_oracle_spec.md#ds-mme-2374-thinking)**（`0%` 缓存，零抽样零截断；开思考最长 `2,245` tok） | • **多模态 TTFT**：`C=1 9.34ms`、TTFT P95 `-61.1%`<br>• **关思考无损**：`v0.34.0` **`2169.01`**；`v0.35.0` **`2172.53–2206.88`**（全系 `±2σ` 无损）<br>• **开思考提速**：**`2555.97 / 2800`**（逐题一致 `97.3%`，耗时 `23m34s→3m23s` **`6.98×` 提速**，总耗电 **`-80.3%`**）<br>• **W4A8 `FRACTAL_NZ` 在线弹性容量池与突发暖唤醒（Phase 3B–4B 实证）**：线上承压期优雅摘流（`0.0s`）→ **`3.63s` 单卡释放 `53.7 GiB`（双卡共释 `105.4 GiB`）HBM 容量** → 突发 `c=128` 洪峰 **`2.68s`（跨片并行）/ `4.62–4.90s`（同片双卡）唤醒自动重入**（较 `475s` 冷启提速 **`97×–176×`**），全周期 **`600/600` HTTP `0` 错**、`307.82 tok/s/die`、`0` 重编，同卡全量 2,374 题配对 `parsed` 一致 **`93.81%`**（`+0.88σ` 无损） | 精度零妥协；开启深度思考兼得高精度、7 倍提速与省电 80%；闲时秒级释放百 GiB 显存复用、突发 3–5 秒满血扛峰 |

---

## 1.5 多维价值贡献活矩阵（每一项技术按真实强项兑现商业价值）

并非所有系统优化都只用“短文同并发 TPOT”一把尺子衡量——云服务降本增效来自**延迟/吞吐、显存/KV 容量、弹性/算力分时变现、无损长稳**四轴合力。  
> **SLA 吞吐统一对外口径**：所有带 SLA 约束的最强服务能力统一以 **「最大同时服务用户数 × 单用户吐字速率（`tokens/s/user` = `1000 / TPOT`）」** 成对呈现（例如 `30ms` 在线对话 SLA = `≥ 33.3 tokens/s/user`，`60ms` 长文批量 SLA = `≥ 16.7 tokens/s/user`），既不靠牺牲体验刷总吞吐，也不靠单用户空跑虚标极限速度。

| 价值维度 | 核心落地技术与实机硬指标 | 对应真实业务场景与商业回报 |
|---|---|---|
| **轴 1 · 吞吐与延迟** | • Full 6-Pack + Rust 双池协同路由：16 卡 **`6,301 tok/s`（`393.81/卡`，`+54.0%`）**；`3P+1D` 单人峰值 **`107.1 tokens/s/user`（`9.34ms`）**、`8` 并发 **`93.6 tokens/s/user`（`10.68ms`）**<br>• 原生无 `npugraph_ex` 新栈 + `O32`：`8P+8D` 集群 **`64` 同时服务用户（单 D 约 8 路）@ `68.6 tokens/s/user`（`14.57ms`）**，长窗 **`FA3` 16K 起反超 `1.04–1.12×`**<br>• **38.3K 6 共享高清图视觉 Agent & Mooncake 多轮实测封榜（全目录 `12/12` `live_verified`）**：8 卡 38.3K 6 图三臂实测（`0` 错）将多轮 TTFT P50 暴降 **`-89.3%`（`5.05s→538.5ms`，`9.37×`）**、QPS **`+97.8%`**、整机省电 **`-310 W`**，叠加 `O31-V2` 单 P 卡再释 **`+1.53 GiB`（`+6.1%`）KV** 且全量 TTFT P50/P95 双优（`1.47s / 9.63s`）；16 卡 `w3-http-url` TTFT P95 **`-41.2%`** / QPS **`+32.3%`**；8 卡 64 并发 Mooncake 多轮（`0` 错）Turn-2..5 TTFT P95 **`-55.6%`**、整机功耗直省 **`-955 W`（`-29.6%`）**、能效 **`+65.7% M tok/MW`** | 守住 `≥ 33.3 tokens/s/user`（30ms SLA）流畅体验的同时，最大化同时服务用户数、压低每百万 token 成本与机房电费 |
| **轴 2 · 显存与 KV 容量** | • **`O30B v3`**（全语种无损）：D 卡净省 **`803.7 MB/卡`**（KV `+4.6%`，24K 同时服务用户天花板 **`36 → 38 用户/卡`**，8D **`+6.43 GB`** KV）<br>• **`O30B v3 + O34 v2`**（场景词表校准，净省 **`~2.08 GB/卡`** / 8D **`+16.6 GB`** KV）：[§2.10 长文 KV 墙专测](references/benchmark_datasets_and_oracle_spec.md#ds-longctx-kv-and-tidal)同卡三臂实证 KV **`+8.0%`**、**最大同时服务用户数 `36 → 39 用户/卡（+8.3%）` @ `17.5 tokens/s/user`（TPOT P50 `57.2ms`）**、单卡满载 **`349.8 → 387.8 tok/s（+10.9%）`**、全阶梯 `0` 抢占 `0` 错<br>• **`O31 + O31-V2`**（纯 P 无损剪枝）：P 卡累计净省 **`~1.90 GB/卡`**（8P **`+15.2 GB`** KV）+ `40K` 冷 TTFT **`-2.4%`（`-80.3ms`）**<br>• **二级 `64 GiB/卡` Host DRAM L2 KV 池（Hybrid GDN+QSA 60/60 逐字无损，关联上游 `#24611`/`#24366`）**：60 租户 × 24.6K（`1.48M` tok > `1.12M` 单卡 HBM）超 HBM 洪峰实测 **24K 捞针 `R1=60/60 → R2=60/60` 逐字 bit-exact**、R2 TTFT P50/P95 **`8,162→1,080 ms (-86.8%)` / `9,863→1,287 ms (-87.0%)`**、总耗时 **`7.76×` 加速**、11 层稀疏索引器 Host DRAM 占用压缩 **`32×`** | 在长上下文/多轮 Agent 显存先撞墙区间，直接突破单卡 HBM 物理容量边界，同时提升在池并发 **`+8.3%`** 与超 HBM 回载加速 **`7.76×`**（零精度损失） |
| **轴 3 · 闲时变现与秒级弹性** | • **`TP=1` 独立单卡 × `level=1` 热休眠**：低谷 3 秒释放 **`53 GiB/卡`（双卡实测 `111.76 GiB`、4 卡 `212 GiB`）** 干净显存供其他模型/批处理/微调混部赚钱，突发 **`2.68 秒`（单卡）/ `8.20 秒`（双卡并行）** 暖唤醒归队<br>• **非 Eager 原生图 `O35 kv_both` × `proxy_rs` V2.13 全流程实机封榜（上游 `vllm-ascend#27719`）**：原生 `FULL_DECODE_ONLY` 抓图仅 **`4s`（`0.51 GiB`、`10.25×`）**；16 卡持续流 **`8P+8D ↔ 7P+9D` `0.296ms`**（`515/515` 零错、客串 D `16.32ms / 61.3 tok/s/user`）；8 卡完整 4 阶段潮汐闭环（稳态 `4P+4D` → 波谷休眠 `D2/D3` 释 `111.76 GiB` / 降功耗 `-297W` → 波峰唤醒 `8.20s` + `P3 kv_both` `0.316ms` 变身 `3P+5D` → 复位 `0.285ms`）全程 **`557/557` 零错**、`5/5` 恢复后确定性 | 彻底告别“杀进程冷启等 8 分钟 vs 不杀进程闲置 53 GiB”死结，兼得亚毫秒零断流 P↔D 切换与满速原生图解码 |
| **轴 4 · 透明监控与软硬选型** | • **[客户演示级「推理服务 × 算力池」实时一体化在线监控台](live_console.html)**（高分内嵌 SVG 零模糊组件 + 默认清爽「商务演示」/「工程诊断」双视图隔离 + `M tok/MW` 物理能效 + 并发抓取防卡死自愈轮询 + 16/16 Die **Tier-2 `libdcmi.so` 原生 C-API 遥测** + V2.13 AIMD 双账本；实流 `/api/snapshot` 全亮：`64` 用户 @ `69.5 tok/s/user` / `4,448 tok/s` / `14.39ms`）<br>• **`infer-rsi ops goal-profile`** 一体化业务目标配置包 + **`infer-rsi hardware-sizing`** 软硬选型 + **`infer-rsi ops auto-calibrate`** 闭环自校准 + **`infer-rsi bench catalog`** 双轨评测体系 + **`infer-rsi bench peer-compare`** 黑盒对比 | 客户现场一键看懂服务能效与算力实况（无空盒、无命令行提示），选定业务目标即一体化下发全栈配置并自校准 |

### 1.6 架构代际升级对比（旧 `v0.34.0` → 过渡 `v0.35.0` → 新一代纯原生云栈）

我们已完成向**新一代纯原生推理云栈**（关闭即将退场的 `npugraph_ex`、全面采用原生 `ACLGraph + VllmInductorPass + Triton + FA3`、叠加 `O27E~O35` 无损算子与 `proxy_rs` V2.13 双账本弹性网关）的代际升级。综合实测能力已全面超越上一代 `v0.34.0` 基座：

| 对比维度 | 旧代基座（`v0.34.0`） | 过渡基座（`v0.35.0` 开 `npugraph_ex`） | **新一代纯原生云栈（当前主力演进）** | 客户侧直观红利 |
|---|---|---|---|---|
| **混合前缀缓存（Hybrid APC）** | 不支持（`0%` 关缓存） | 原生支持（双端 APC + `BF16` SSM） | **原生支持 + V2.13 AIMD 双账本无漂移路由** | 真实 Agent/RAG 场景吞吐跃升 **`1.5×–3.8×`**、能效跃升 **`5.2×`** |
| **SLA 稳态吞吐与吐字速度** | `3P+1D` `261.44/卡`（`1.44M tok/MW`） | `8P+8D` `64` 用户 @ `69.3 tok/s/user`（`14.43ms`） | **`8P+8D` `64` 用户 @ `68.6 tok/s/user`（`14.57ms`，仅差 `0.14ms`）；短文峰值 `999/卡`（`7.60M tok/MW`）** | 消除旧编译重债同时几乎无损持平过渡栈极限速度 |
| **图捕获速度与冷启弹性** | 慢（且改配比需杀进程冷启） | 抓图 `41s` / 全节点冷启 `~475s` | **抓图仅 `4s`（快 `10.25×`） / 冷启省 `45–60s`；支持 `53 GiB/卡` 3s 休眠 & `2.68s` 暖唤醒** | 潮汐扩缩容与故障恢复速度快一个数量级 |
| **P↔D 动态角色热切换** | 不支持（改配比必断流重启） | 仅支持静态固定配比 | **实机认证非 Eager 原生图 `0.296 ms` 零断流热切（`8P+8D ↔ 7P+9D`，`515/515` 零错、`5/5` 无损、客串 D `16.32ms / 61.3 tok/s/user`）** | 同一算力池随早晚潮汐秒级调配 P/D 比例，兼得原生图满速解码 |
| **长上下文 KV 显存墙上限** | 固定显存上限 | 单卡 24K `36` 并发 / `349.8 tok/s` | **自动 KV + `O30B v3 + O34 v2`：KV `+8.0%`、24K 并发 `36 → 39 用户/卡`、满载 `387.8 tok/s (+10.9%)`** | 长文高并发场景直接多扛并发、零抢占不抖动 |
| **长稳与架构生命周期** | 已获 `30,000` 请求 `99.99%` 长稳金印 | 绑定退场路径 `npugraph_ex`/FIA（不可延续至新卡） | **已获 `30,000 / 30,000`（`100.00%` 零错）长稳金印（AIMD `0` 幽灵漂移 · 16 Die HBM 平台零泄漏 · RSS 稳态）；100% 面向下一代硬件（A3/A5）原生演进** | 生产长稳与架构前瞻全面超越前代，一套能力平滑迁移至下一代算力 |

### 1.7 跨代平滑演进实证：昇腾 Atlas A5 (`Ascend 950DT`) 8 卡全栈首战成绩

同一套方法论、无损算子思想与前缀亲和路由架构已平滑迁移至新一代 **单机 8× Ascend 950DT（96 GiB HBM/Die）**，完成 `Qwen4-35B-A3B-w4a8-mxfp` 全量 **2,374 题 MME 双轮无损认证**（`2,181.37 / 2,163.05` vs Pure Stock `2,163.47`，逐题 `parsed_match 95.74%`、首三字一致 `86.85%`、`0` 错），并实测确立跨代跃升与 8 卡选型帕累托边界（详见 [`docs/a5_qwen4_reference_guide.md`](a5_qwen4_reference_guide.md)）：

- **单机 8 卡极限吞吐与能效跃升**：单卡峰值 **`9,439.4 tok/s/die`**（相对同模型 A3 峰值 **`10.48×`**）；8 卡 `DP=8` 满载实测 **`71,598.5 tok/s`**（`8,949.8/卡`，`94.8%` 线性扩展，`3,072/3,072` 零错），连续 1s 实测整机功耗 `5,167–5,520 W`，能效峰值达 **`13.18M tok/MW`（`0.0759 J/tok`）**。
- **8 卡场景精准选型（同源 `In-HBM PLE + 前缀亲和 skew=6 + 65K`）**：
  - **在线对话 & 热态代码代理**：**`DP=8` 混合 + 亲和**实现 `online_chat C=768` **`8,322 tok/s`（`1,040.2/卡` PASS，TTFT P95 `1,243ms`，TPOT `12.16ms`）** 与 `coding_agent C=384` **`5,775 tok/s`（`721.9/卡` PASS）**；
  - **16K–34K 长文 RAG & 冷启抖动敏感场景**：**`4P+4D DEVICE_URMA` PD + 亲和**在原始吞吐反超 `DP=8` **`+4.4%`**（`465.3 vs 445.5/卡`）的同时，将解码提速 **`2.41×`**（`TPOT P95 12.12ms`）、**`ITL P99` 尾抖动压低 `16.9×`（`34.3ms vs 580.0ms`）**。
- **单卡弹性休眠与 8 卡 `1.084 TiB` L2 Host DRAM 二级 KV 池**：原生休眠单卡释放 **`82.81 GiB`** HBM（热睡 `0.631s` / 唤醒 `1.409s` / `0 MB` 泄漏）；叠加自研锁页整页拼接（8 卡省 **`238–608 GiB`** 内存）与 Turn-1 Mamba 对齐修复后，8 卡 `1.084 TiB` Host DRAM L2 池在 `520×26.7K = 13.9M` tokens 超 HBM 场景实现 **`95.77%` 外部前缀命中（触达理论极限）**、**`400.6 GB/s` 8 卡聚合回载带宽**、回访墙钟 **`-42.5%`**、TTFT P50 **`-61.2%`**、**TTFT P95 暴降 `-80.4%`（`5.11×` 提速，`519/520` 无损零错）**。

---

## 2. 按业务特征精准选型（不拿错误规格凑数）

`Qwen4-35B-A3B`（3B 激活 MoE）的商业甜点在**高频、极速、极低单价的主力干活场景**（多轮 Agent 子任务、工具调用、RAG、智能客服、IDE 实时补全、`128K–1M` 低成本扫描）；重度复杂架构级长代码推理建议搭配更大激活参数模型（如 `Qwen4-27B` / `Qwen4-Max`）。

| 客户真实流量画像 | 推荐部署拓扑 | 对应验证集与实测参考 |
|---|---|---|
| **大规模多租户云集群（120–240 租户）** | **`8P+8D` Full 6-Pack** + 纯 Rust 协同网关 | [16 卡多租户 24K 集](references/benchmark_datasets_and_oracle_spec.md#ds-multitenant-24k)：120 租户 **`393.81/die`（`+54.0%`）**；240 租户 Zipf **`2,608 tok/s`（`TTFT P95 1.3s`）** |
| **高复用多轮 Agent / RAG（命中 `>= 76%`）** | **`4P+4D`**（双端 APC + `BF16` SSM） | [开源 Agent 16K 集](references/benchmark_datasets_and_oracle_spec.md#ds-agent-harness-16k) `544–703/die`（`5.15M tok/MW`）；[Suite 2 混合生产集](references/benchmark_datasets_and_oracle_spec.md#ds-suite2-mixed-prod) `35 QPS` `305.35/die` |
| **中度多轮 / 混合在线对话（命中 `65%–75%`）** | **`5P+3D`**（双端 APC） | [开源 Agent 16K 集（80% 稳态）](references/benchmark_datasets_and_oracle_spec.md#ds-agent-harness-16k) `394.17/die`；[Suite 2 混合生产集](references/benchmark_datasets_and_oracle_spec.md#ds-suite2-mixed-prod) `31 QPS` `275.88/die` |
| **冷启动长文档问答 / 零复用流量（`< 62%`）** | **`6P+2D`** 或 **`3P+1D`** | [开源 Agent 16K 集（0% 纯冷）](references/benchmark_datasets_and_oracle_spec.md#ds-agent-harness-16k) `6P+2D` 领先 `4P+4D`（TTFT `-46.9%`）；[Suite 2 混合生产集](references/benchmark_datasets_and_oracle_spec.md#ds-suite2-mixed-prod) `3P+1D` `261.44/die` |
| **`192-vCPU` 规格服务器集群** | **多单元 `3P+1D`**（4 卡独立单元扩容） | [Suite 2 混合生产集](references/benchmark_datasets_and_oracle_spec.md#ds-suite2-mixed-prod) 单单元 **`202.8 tok/s/die`（`811.2 tok/s`, `1.183M tok/MW`）**；避免 192 核单池 `6P+2D` 稀释至 `150.97/die` |

> **如何快速知道您真实业务的数据集三指标？** 客户只需提供脱敏真实样本（JSONL），我们可在 **1 天内** 通过 `infer-rsi bench v2` 自动测算出您业务的真实输入/输出分布、固有理论缓存命中率上限 $r_{\text{oracle}}$、实际捕获率 $\eta$ 与最优性价比拓扑，先用实测数据定型再上量。

---

## 3. 生产级保障：防爆单路由、长稳治理与无感预热

- **多租户防爆单双池协同调度（平时吃满缓存 × 爆单自动借床 × 退峰无感回归）**：

```mermaid
flowchart TB
    subgraph S1["分镜 1 · 平时稳态（1:1 固定配对吃满双端缓存）"]
        direction LR
        U1["不同客户 / 工作区\n按开头前缀内容指纹识别"] --> P1["各自 Prefill 主卡\nP-APC 98.4%"]
        P1 -->|"1:1 专属配对\nRDMA 流量降 97.5%"| D1["各自 Decode 主卡\nD-APC 98.4% · 冷启提速 1.99×"]
    end
    subgraph S2["分镜 2 · 大客户突发爆单（P 死守原卡防重算 × D 满员借床防堵死）"]
        direction LR
        B2["大客户突发洪峰\n单租户占 35.8% 流量"] --> P2["Prefill 死守原卡\n命中缓存 ~25ms · 杜绝 48× 冷重算"]
        P2 --> G2{"Decode 槽位检测\n主卡是否超载？"}
        G2 -->|"额度内"| D2A["留守主卡\n吃满本地缓存"]
        G2 -->|"满员借床"| D2B["自动借道空闲 Decode 卡\n一次 RDMA 热备 · 延迟稳压 28.6ms SLA"]
    end
    subgraph S3["分镜 3 · 洪峰退去（零人工介入自动归位）"]
        direction LR
        C3["流量回落稳态"] --> P3["原 Prefill 主卡"] -->|"原归属未篡改\n100% 自动回归"| D3A["回归原 Decode 主卡"]
        D3B["空闲卡上的临时副本\n无人访问后由 LRU 自动释放回收"]
    end
    S1 ==>|"突发爆单"| S2
    S2 ==>|"洪峰过后"| S3
```

- **全链路生产长稳防呆**：
  - **纯 Rust 零 `unsafe` 异步 PD 路由网关**：`31–34 ns/op`、`3.3 MB` 静态单二进制，编译期杜绝内存悬空，16 卡弹性往返零错；
  - **宿主机内存与图生命周期治漏**：`ACLNN_CACHE_LIMIT=2048` 锁定 `TTE 427.69 h`（远超 7 天标准），叠加跨机静态核冻结（`Ascend/torchair#4342`）与 `Track G-LC` 16/16 节点零重编审计；
  - **交付级全链路无感预热门禁**：`/health` 200 后自动启动后台热身（`~32 s` 把冷机首包从 `15.05 s` 压降至 `0.31 s`，提速 `48.36×`），支持开箱默认、5 档场景预设与客户固定 System Prompt 预热，收敛 0 错才放通正式流量。

---

## 4. 全栈自研与上游开源实证矩阵（3 Merged · 5 Official-Tracked · 25 Open · 5 RFCs）

上述实测收益来自**调度语义 × PD 通信路由 × 图编译与算子 × 长稳评测**四层咬合的系统工程，通用底层能力持续回馈 `vLLM`、`vLLM-Ascend`、`vllm-project/router`、`Ascend/torchair` 与 `InferRSI` 上游社区：

| 技术栈层 | 核心能力突破 | 上游开源社区 PR / RFC（四档状态标注） |
|---|---|---|
| **L1 · 调度与前缀语义** | • 根治混合架构默认分块静默截断，冷启动 `+47.0%`、热命中 `-47.9%`（[全量 MME 2,374 集](references/benchmark_datasets_and_oracle_spec.md#ds-mme-2374-thinking) `2190.41` 无损） | • `vllm#75865`, `vllm#75822` (`Open`)<br>• `vllm-ascend#27242`, `#27243` (`Open`) |
| **L2 · PD 通信与双池协同路由** | • 双端 APC + 无损 `BF16` SSM 削减 RDMA `90.1%`（`0.84ms`）；`MooncakePullConnector kv_both` 解锁原生图 `4s` 抓图 + `0.296ms` 零错 P↔D 满速热切<br>• 非对称双池路由 + 纯 Rust `SR-BRing` 使 [8 卡 120 租户 15.4K 集](references/benchmark_datasets_and_oracle_spec.md#ds-multitenant-16k)能效 `5.21×`、[16 卡多租户 24K 集](references/benchmark_datasets_and_oracle_spec.md#ds-multitenant-24k) 240 租户洪峰达 `2,608 tok/s` | • `vllm-ascend#27719`, `#27287`, `#27238`, `#27232` (`Open`)<br>• `vllm-project/router#741`, `vllm-ascend#27226` (`RFC`) |
| **L3 · 图编译与算子执行** | • W4A8 MoE EP=False 修复合入主干；GDN Prefill 边界转置与联合署名 Triton DFlash2 均获上游 Approve；Full 6-Pack 无损算子栈 + 下一代原生 `ACLGraph + Inductor + Triton + FA3` 底座换代 | • **`vllm-ascend#25901` (`Merged`)** · **`#26755`, `#26978` (`Approved`)**<br>• **`vllm-ascend#26978`（与 `#26961` 联合署名）, `#26964`, `#27199`, `#27244`, `#27324`（`5× Official-Tracked` · 官方 RFC `#27219` 收录）**<br>• `#27404`, `#26668`, `#26670`, `Ascend/torchair#4342` (`Open`)<br>• `Ascend/torchair#1148`, `Ascend/pytorch#216` (`RFC`) |
| **L4 · 长稳与可信评测底座** | • `ACLNN=2048` 宿主防漏（`TTE 427.69 h`）、下一代 Sleep/Wakeup 图元数据缓冲释放（`#27575` CI 全绿 + `weakref` 验证）、思考标签防呆（`vllm#75955`）、毫秒级体检（`INFER-RSI-E001..E016`）与实时一体化监控看板 | • **`InferRSI#1507`, `InferRSI#1513` (`Merged`)**<br>• `vllm-ascend#27575`, `#27220`, `vllm#75955`, `Ascend/mstt#1` (`Open` · CI 全绿)<br>• `vllm-ascend#27157` (`RFC`) |

---

## 5. 深度技术专题与离线交互看板

- **验证数据集真源（必读·输入/输出/理论缓存命中率）**：[业务场景验证数据集与理论缓存命中率规范](references/benchmark_datasets_and_oracle_spec.md)
- **离线全栈交互看板（内置按数据集过滤与悬停/点击查三指标）**：[实时监控与全景实证离线看板](live_console.html)
- **全栈核心架构专题**：[State-Asymmetric Serving：面向混合循环-注意力大模型的全栈推理突破](references/state_asymmetric_serving_overview.md)
- **投机模型增训 ROI 边界思辨（避坑指南）**：[云推理时代的外挂投机模型增训：80% 场景为何是伪需求，以及 20% 窄域真需求的量化边界](references/speculative_draft_retraining_roi_and_boundary.md)
- **前沿投机解码技术储备（按需启用）**：[并行块投机（`dmtp-cf`）与 Draft-Only INT8 KV（`C8_HeadFold`）昇腾实证分析](references/dmtp_cf_and_c8_headfold_speculative_serving.md)
- **运维排障手册**：[Qwen4 昇腾运维排障手册](qwen4/qwen4_ops_troubleshoot_manual.md)
