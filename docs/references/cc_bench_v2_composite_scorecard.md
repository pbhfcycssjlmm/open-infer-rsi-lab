# CC-Bench v2：仿 Artificial Analysis 的综合服务能力指数与多维报告

> 状态：**单卡归一化无上限平滑评分核心 + 纯黑盒 8 商业子集隔离执行器已实现并单测覆盖**（`infer_rsi/bench/cc_scorecard.py` + `infer_rsi/bench/cc_stage_score.py`）；
> 页面图 4 在三平台实测数据回填前暂以样例展示，实测完成后直接切换为 Atlas A5 / Atlas A3 / NVIDIA H800 各优化阶段真实堆叠柱状图。

## 1. 评分规则与设计理念

本基准从三个维度评估推理服务的综合表现：
- **SLA 达标率（50%）**：统计全部请求中正常返回、内容完整且满足时延要求的比例。
- **单卡有效吞吐（30%）**：衡量满足 SLA 前提下，每张加速卡每秒承载的有效请求数（$g = \text{Goodput QPS} / N_{\text{die}}$），按无上限平滑曲线 $100 \times \frac{g}{g + g_{\text{ref}}}$ 计分，既避免靠堆叠卡数拉高分数，也保留持续优化的上升空间。
- **时延与能效（20%）**：评估尾延迟相对 SLA 要求的富裕程度（占 60%，$\le 0.5\times$ 得 100、$1.0\times$ 得 50、$\ge 2.0\times$ 得 0，线性平滑过渡），以及单位功耗产生的有效输出（占 40%，$100 \times \frac{e}{e + e_{\text{ref}}}$，未采功耗则仅按时延余量评分）。

8 个商业子数据集由易到难加权汇总为综合总分（0–100 分），堆叠柱状图中的每一段均直接对应单个子集的得分贡献；轮次与波动率作为独立置信度标签展示，不篡改分数。原有技术型微基准不混入总分，而是通过各子集的 `drilldown_tech_bench` 承担下钻归因职责。

## 2. 8 个纯黑盒商业子数据集阶梯（总权重 12.5）

| 档位 | 子集 ID | 名称 | 难度 / 占总分上限 | 输入 / 输出 & 复用 | SLA (TTFT/TPOT) | 单卡参考值 $g_{\text{ref}}$ | 下钻技术 Bench |
|---|---|---|---|---|---|---|---|
| 基础 T1 | `basic_short_chat` | 短对话基线 | `1.0` / 8% | 64–512 / 128 · 0% 纯冷 | 800 / 35 ms | `1.5 QPS/Die` | `tech_short_decode_roofline` |
| 基础 T1 | `basic_batch_decode` | 纯解码吞吐基线 | `1.0` / 8% | 256–512 / 512 · 0% 纯冷 | 2000 / 50 ms | `0.8 QPS/Die` | `tech_fa3_vs_fia_micro` |
| 进阶 T2 | `adv_longctx_rag` | 长上下文 RAG | `1.5` / 12% | 12–16K / 256 · 80% 复用 | 3000 / 50 ms | `0.6 QPS/Die` | `tech_w1_24k_kv_wall` |
| 进阶 T2 | `adv_code_agent` | 代码 Agent 真实轨迹 | `1.5` / 12% | 8–16K / 256 · Mooncake/Zipf | 1500 / 50 ms | `1.2 QPS/Die` | `tech_proxy_dual_ledger_aimd` |
| 进阶 T2 | `adv_multimodal` | 多模态视觉交互 | `1.5` / 12% | 3.5–4.6K+PNG / 160 · 90% | 800 / 25 ms | `0.8 QPS/Die` | `tech_media_url_prefix_weight` |
| 高阶 T3 | `high_hotspot_skew` | 热点偏斜洪峰 | `2.0` / 16% | 7–10K / 128 · Zipf α=1.3 | 1500 / 50 ms | `1.8 QPS/Die` | `tech_srbring_fanout_crossover` |
| 高阶 T3 | `high_mixed_interference` | 短长混跑防头阻 | `2.0` / 16% | 75% 512 + 25% 12K / 192 | 1500 / 50 ms | `1.0 QPS/Die` | `tech_lane_isolation_hol` |
| 高阶 T3 | `high_tidal_phase_shift` | 潮汐相变（P↔D 轮换） | `2.0` / 16% | 阶段 A/C 12–16K→48 · 阶段 B 128→512 | 2500 / 50 ms | `0.8 QPS/Die` | `tech_o35_kv_both_rebind_probe` |

> **公平性原则**：第 8 子集完全通过标准 OpenAI 请求流量在 Prefill 优势战场与 Decode 优势战场之间轮番切换，**不依赖任何私有控制面或故障注入接口**，任何推理框架与优化方案均可零改造公平参与评测。

## 3. 执行隔离与复现入口（For Agent）

每个子集严格按 **清空 APC 前缀缓存 → 独立不重叠短预热 → 正式测量 → 落盘 → 清空 APC** 执行，消除跨子集缓存污染与顺序依赖。

```bash
python3 -m infer_rsi.bench.cc_stage_score \
  --url http://127.0.0.1:8000 --model qwen4-35b-a3b \
  --stage-id a5_s3_pd_v6 --stage-label "A5 S3: 5P+3D SR-BRing V6" \
  --hw-profile atlas_a5_950dt_8die --num-dies 8 --topology 5P3D_srbring_v6 \
  --power-source npu --chip-tag Ascend950DT \
  --reset-url http://127.0.0.1:8000 \
  --archive-dir runs/ccv2 --out runs/ccv2/a5_s3_pd_v6.json
```
