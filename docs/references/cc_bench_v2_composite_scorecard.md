# CC-Bench v2：仿 Artificial Analysis 的综合服务能力指数与多维报告

> 状态：**3 维 SLA 优先评分核心与子集隔离执行器已实现并单测覆盖**（`infer_rsi/bench/cc_scorecard.py` + `infer_rsi/bench/cc_stage_score.py` + `tests/test_cc_scorecard.py` / `tests/test_cc_stage_score.py`）；
> 页面图 4 在三平台实测数据回填前暂以样例数据展示架构，回填后直接切换为 A5 / A3 / H800 各优化阶段实测堆叠条。
> 上一代 CC-Bench v1.1 保持冻结，用于纵向可比。

## 1. 为什么要做 v2

CC-Bench v1.1 回答的是「同一套服务在单一混合流上能扛多少达标吞吐」，对对外选型与分阶段呈现有三个缺口：
1. **单点指标难拆短板**：无法直观看出优化具体拉高了长文、代码轨迹、多模态还是热点防爆单。
2. **难度未分级**：基础短对话与高阶在线自愈混在一起，短板容易被平均掉。
3. **缺文字综述**：除了实测数值，决策者还需要一句话总评和分维度文字结论。

CC-Bench v2 借鉴 Artificial Analysis 的两层呈现范式（总指数 + 多维拆解），**100% 由商业型子数据集由易到难组装成综合考卷**；原有的技术型微基准不混入总分，而是挂在各子集的 `drilldown_tech_bench` 字段用于研发下钻归因。

## 2. 8 个商业子数据集阶梯（总权重 12.5）

| 档位 | 子集 ID | 名称 | 难度 / 总分占比 | 输入 / 输出 & 复用 | SLA (TTFT/TPOT) | 满分吞吐 / 能效刻度 | 下钻技术 Bench |
|---|---|---|---|---|---|---|---|
| 基础 T1 | `basic_short_chat` | 短对话基线 | `1.0` / 8% | 64–512 / 128 · 0% 纯冷 | 800 / 35 ms | 30 QPS / 2.0M | `tech_short_decode_roofline` |
| 基础 T1 | `basic_batch_decode` | 纯解码吞吐基线 | `1.0` / 8% | 256–512 / 512 · 0% 纯冷 | 2000 / 50 ms | 15 QPS / 2.5M | `tech_fa3_vs_fia_micro` |
| 进阶 T2 | `adv_longctx_rag` | 长上下文 RAG | `1.5` / 12% | 12–16K / 256 · 80% 复用 | 3000 / 50 ms | 12 QPS / 1.5M | `tech_w1_24k_kv_wall` |
| 进阶 T2 | `adv_code_agent` | 代码 Agent 真实轨迹 | `1.5` / 12% | 8–16K / 256 · Mooncake/Zipf | 1500 / 50 ms | 25 QPS / 2.0M | `tech_proxy_dual_ledger_aimd` |
| 进阶 T2 | `adv_multimodal` | 多模态视觉交互 | `1.5` / 12% | 3.5–4.6K+PNG / 160 · 90% | 800 / 25 ms | 15 QPS / 1.5M | `tech_media_url_prefix_weight` |
| 高阶 T3 | `high_hotspot_skew` | 热点偏斜洪峰 | `2.0` / 16% | 7–10K / 128 · Zipf α=1.3 | 1500 / 50 ms | 35 QPS / 2.0M | `tech_srbring_fanout_crossover` |
| 高阶 T3 | `high_mixed_interference` | 短长混跑防头阻 | `2.0` / 16% | 75% 512 + 25% 12K / 192 | 1500 / 50 ms | 18 QPS / 1.8M | `tech_lane_isolation_hol` |
| 高阶 T3 | `high_elastic_resilience` | 潮汐弹性与在线自愈 | `2.0` / 16% | 2–8K / 192 · 盘中热切/离场 | 1500 / 50 ms | 15 QPS / 1.5M | `tech_o35_kv_both_rebind_probe` |

## 3. 极简透明的 3 维打分口径（无断崖、不扭曲）

每条请求必须 **成功返回（无报错/无丢包）+ 输出非空非退化 + 满足 TTFT/TPOT SLA** 才算达标，报错与空输出自动拉低 SLA 达标率（不设“一错直接归零”断崖，错误数在明细表原样披露）。

| 维度 | 权重 | 计分方式 |
|---|---|---|
| **SLA 达标率** | **50%** | 达标请求数 ÷ 总请求数 × 100 |
| **达标吞吐** | **30%** | `min(100, 有效 Goodput QPS ÷ 目标刻度 × 100)`（可选 `Anchor` 覆盖） |
| **时延与能效** | **20%** | `60% × 时延余量分 + 40% × 物理能效分`（时延 `≤0.5×` SLA 得 100、`1.0×` 得 50、`≥2.0×` 得 0，平滑过渡；未采功耗则仅用时延余量分） |

- **置信度与分数解耦**：`confidence`（轮次与波动率）作为独立标签展示，绝不人为封顶或等比缩放堆叠彩条。
- **堆叠总条**：每段宽度 = `子集难度 × 子集得分 ÷ 12.5`，8 段之和严格等于综合分。
- **执行隔离规范**：每个子集遵循 **清空 APC 前缀缓存 → 严格不重叠前缀的短预热 → 正式测量 → 落盘 → 清空 APC**，杜绝跨子集缓存污染与顺序依赖。

## 4. 复现入口（For Agent）

```bash
# 查看 8 子集商业阶梯
python3 -m infer_rsi.cli bench scorecard --list-ladder

# 单阶段实测（自动清 APC + 隔离预热 + NPU/GPU 功耗 + Run-Manifest 归档）
python3 -m infer_rsi.bench.cc_stage_score \
  --url http://127.0.0.1:8000 --model qwen4-35b-a3b \
  --stage-id a5_s3_pd_v6 --stage-label "A5 5P+3D SR-BRing V6" \
  --hw-profile atlas_a5_950dt_8die --topology 5P3D_srbring_v6 \
  --power-source npu --chip-tag Ascend950DT \
  --reset-url http://127.0.0.1:8000 \
  --archive-dir runs/ccv2 --out runs/ccv2/a5_s3_pd_v6.json

# 零卡单测
python3 -m unittest tests.test_cc_scorecard tests.test_cc_stage_score
```
