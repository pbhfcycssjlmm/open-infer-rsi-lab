// Auto-generated from docs/series/ + docs/run_manifests_index.json by infer_rsi.graph_lifecycle.for_docs_parser.
// Single Source of Truth: edit docs/series/ or run_manifests_index.json and re-export; never hand-edit.
window.FOR_DOCS_DATA = {
  "schema_version": "2.0",
  "sources": [
    "docs/series/index.html",
    "docs/series/scorecard_data.js",
    "docs/run_manifests_index.json"
  ],
  "cc_v2_leaderboard": {
    "workload_sha": "",
    "entry_count": 3,
    "protocol_summary": ""
  },
  "general": {
    "sla_capacity": [
      {
        "hw": "atlas_a5_950dt_8die · ",
        "scene": "Atlas A5 (8×950DT) · 步 8 峰值吞吐冠军（O31 + FastTidal 4/4 d=24 + EC=0 @ c=120 · 0 错能效新高）",
        "ctx": "32K (CC-Bench v2)",
        "sla": "SLA 达标 75.8% · 0 错",
        "users": "c=96 (12 req/die) · 6120 reqs",
        "utps": "均值 TPOT95 12.2 ms",
        "goodput": "综合 84.2 (A) · 均 3.70 QPS/die"
      },
      {
        "hw": "atlas_a5_950dt_8die · ",
        "scene": "Atlas A5 (8×950DT) · 步 7 稳健冠军（5P+3D + O31 + FastTidal 4/4 d=24 + EC=0 @ c=112 · 单卡吞吐反超 H800）",
        "ctx": "32K (CC-Bench v2)",
        "sla": "SLA 达标 76.9% · 0 错",
        "users": "c=96 (12 req/die) · 5712 reqs",
        "utps": "均值 TPOT95 11.5 ms",
        "goodput": "综合 84.0 (A) · 均 3.67 QPS/die"
      },
      {
        "hw": "atlas_a5_950dt_8die · ",
        "scene": "步 6 · 5P+3D + Opt + Auto-SJF + 关闭 EC CPU 拷贝 + Zipf 0.33（c=112 · 最优）",
        "ctx": "32K (CC-Bench v2)",
        "sla": "SLA 达标 76.9% · 0 错",
        "users": "c=96 (12 req/die) · 5712 reqs",
        "utps": "均值 TPOT95 11.7 ms",
        "goodput": "综合 83.7 (A) · 均 3.58 QPS/die"
      },
      {
        "hw": "atlas_a5_950dt_8die · ",
        "scene": "步 5b · 5P+3D + Opt + Auto-SJF + 关闭 EC CPU 拷贝（c=96 · 潮汐最高分）",
        "ctx": "32K (CC-Bench v2)",
        "sla": "SLA 达标 77.3% · 0 错",
        "users": "c=96 (12 req/die) · 4896 reqs",
        "utps": "均值 TPOT95 11.1 ms",
        "goodput": "综合 80.3 (A) · 均 3.16 QPS/die"
      },
      {
        "hw": "atlas_a5_950dt_8die · ",
        "scene": "步 5 · 纯 Rust SR-BRing + 闭环自动潮汐 + Zipf 0.33（c=96）",
        "ctx": "32K (CC-Bench v2)",
        "sla": "SLA 达标 78.1% · 0 错",
        "users": "c=96 (12 req/die) · 4896 reqs",
        "utps": "均值 TPOT95 12.1 ms",
        "goodput": "综合 79.9 (B) · 均 3.15 QPS/die"
      },
      {
        "hw": "atlas_a5_950dt_8die · ",
        "scene": "步 4 · 全栈纯 Rust SR-BRing 路由（静态 5P+3D）",
        "ctx": "32K (CC-Bench v2)",
        "sla": "SLA 达标 69.5% · 0 错",
        "users": "c=96 (12 req/die) · 4896 reqs",
        "utps": "均值 TPOT95 11.5 ms",
        "goodput": "综合 71.1 (B) · 均 2.97 QPS/die"
      },
      {
        "hw": "atlas_a5_950dt_8die · ",
        "scene": "步 3 · 算子与框架层优化（阶段一底座 × 5P+3D）",
        "ctx": "32K (CC-Bench v2)",
        "sla": "SLA 达标 69.0% · 0 错",
        "users": "c=96 (12 req/die) · 4896 reqs",
        "utps": "均值 TPOT95 11.7 ms",
        "goodput": "综合 70.6 (B) · 均 2.92 QPS/die"
      },
      {
        "hw": "atlas_a5_950dt_8die · ",
        "scene": "步 2 · 纯原生 PD 对照：5P+3D（纯 Rust least_tokens）",
        "ctx": "32K (CC-Bench v2)",
        "sla": "SLA 达标 70.5% · 0 错",
        "users": "c=96 (12 req/die) · 4896 reqs",
        "utps": "均值 TPOT95 12.7 ms",
        "goodput": "综合 69.5 (C) · 均 2.73 QPS/die"
      },
      {
        "hw": "atlas_a5_950dt_8die · ",
        "scene": "步 1 · 原生基线：8 卡共址（DP=8 Stock）",
        "ctx": "32K (CC-Bench v2)",
        "sla": "SLA 达标 35.7% · 0 错",
        "users": "c=96 (12 req/die) · 4896 reqs",
        "utps": "均值 TPOT95 97.4 ms",
        "goodput": "综合 30.5 (D) · 均 0.58 QPS/die"
      },
      {
        "hw": "atlas_a5_950dt_8die · ",
        "scene": "步 0 · 社区官方镜像基线（v0.35.0rc1-a5 DP=8 Stock @ c=96）",
        "ctx": "32K (CC-Bench v2)",
        "sla": "SLA 达标 34.0% · 0 错",
        "users": "c=96 (12 req/die) · 4896 reqs",
        "utps": "均值 TPOT95 107.0 ms",
        "goodput": "综合 29.0 (D) · 均 0.51 QPS/die"
      },
      {
        "hw": "atlas_a3_910c_8die · ",
        "scene": "步 7 · S26r 历史新王（S9 + O31 + #28171 Persistent TextGR 2048/1024 · 3连破A / MME 2191.74 无损）",
        "ctx": "32K (CC-Bench v2)",
        "sla": "SLA 达标 71.6% · 0 错",
        "users": "c=48 (6 req/die) · 2448 reqs",
        "utps": "均值 TPOT95 21.3 ms",
        "goodput": "综合 81.9 (A) · 均 0.90 QPS/die"
      },
      {
        "hw": "atlas_a3_910c_8die · ",
        "scene": "步 6 · Atlas A3 6P+2D + EC + Rust 自动 SJF + TPOT 余量捐赠潮汐（c=48 · 首破 A 级）",
        "ctx": "32K (CC-Bench v2)",
        "sla": "SLA 达标 69.8% · 0 错",
        "users": "c=48 (6 req/die) · 2448 reqs",
        "utps": "均值 TPOT95 21.7 ms",
        "goodput": "综合 79.7 (B) · 均 0.86 QPS/die"
      },
      {
        "hw": "atlas_a3_910c_8die · ",
        "scene": "步 5 · 纯 Rust SR-BRing(0.33 + 队列上限溢出) + 阶梯防乒乓潮汐（推荐默认）",
        "ctx": "32K (CC-Bench v2)",
        "sla": "SLA 达标 66.2% · 0 错",
        "users": "c=48 (6 req/die) · 2448 reqs",
        "utps": "均值 TPOT95 21.5 ms",
        "goodput": "综合 75.3 (B) · 均 0.82 QPS/die"
      },
      {
        "hw": "atlas_a3_910c_8die · ",
        "scene": "步 4 · 全栈纯 Rust SR-BRing 路由（静态 5P+3D）",
        "ctx": "32K (CC-Bench v2)",
        "sla": "SLA 达标 63.2% · 0 错",
        "users": "c=48 (6 req/die) · 2448 reqs",
        "utps": "均值 TPOT95 22.4 ms",
        "goodput": "综合 70.8 (B) · 均 0.75 QPS/die"
      },
      {
        "hw": "atlas_a3_910c_8die · ",
        "scene": "步 3 · 算子与框架层优化（阶段一底座 × 5P+3D）",
        "ctx": "32K (CC-Bench v2)",
        "sla": "SLA 达标 60.2% · 0 错",
        "users": "c=48 (6 req/die) · 2448 reqs",
        "utps": "均值 TPOT95 22.4 ms",
        "goodput": "综合 67.2 (C) · 均 0.74 QPS/die"
      },
      {
        "hw": "atlas_a3_910c_8die · ",
        "scene": "步 2 · 纯原生 PD 对照：5P+3D（纯 Rust least_tokens）",
        "ctx": "32K (CC-Bench v2)",
        "sla": "SLA 达标 61.0% · 0 错",
        "users": "c=48 (6 req/die) · 2448 reqs",
        "utps": "均值 TPOT95 22.6 ms",
        "goodput": "综合 67.1 (C) · 均 0.70 QPS/die"
      },
      {
        "hw": "atlas_a3_910c_8die · ",
        "scene": "步 1 · 原生基线：8 卡共址（DP=8 Stock）",
        "ctx": "32K (CC-Bench v2)",
        "sla": "SLA 达标 40.5% · 0 错",
        "users": "c=48 (6 req/die) · 2448 reqs",
        "utps": "均值 TPOT95 81.7 ms",
        "goodput": "综合 40.8 (D) · 均 0.28 QPS/die"
      },
      {
        "hw": "atlas_a3_910c_8die · ",
        "scene": "步 6 · S29 满载新王（O31 + #28171 Persistent TextGR + MBT=8192 + EC=2GB @ c=64 · medium 置信度）",
        "ctx": "32K (CC-Bench v2)",
        "sla": "SLA 达标 66.5% · 0 错",
        "users": "c=64 (8 req/die) · 3264 reqs",
        "utps": "均值 TPOT95 23.6 ms",
        "goodput": "综合 79.0 (B) · 均 1.00 QPS/die"
      },
      {
        "hw": "atlas_a3_910c_8die · ",
        "scene": "步 6 · Atlas A3 12-26 新镜像 5P+3D + EC + Rust SR-BRing + Auto-SJF（c=64 · medium）",
        "ctx": "32K (CC-Bench v2)",
        "sla": "SLA 达标 64.8% · 0 错",
        "users": "c=64 (8 req/die) · 3264 reqs",
        "utps": "均值 TPOT95 25.4 ms",
        "goodput": "综合 74.6 (B) · 均 0.88 QPS/die"
      },
      {
        "hw": "atlas_a3_910c_8die · ",
        "scene": "步 5 · 纯 Rust SR-BRing(0.33 + max_slack=5) + 4s防抖三相潮汐（推荐默认）",
        "ctx": "32K (CC-Bench v2)",
        "sla": "SLA 达标 60.1% · 0 错",
        "users": "c=64 (8 req/die) · 3264 reqs",
        "utps": "均值 TPOT95 22.6 ms",
        "goodput": "综合 71.8 (B) · 均 0.92 QPS/die"
      },
      {
        "hw": "atlas_a3_910c_8die · ",
        "scene": "步 4 · 全栈纯 Rust SR-BRing 路由（静态 5P+3D）",
        "ctx": "32K (CC-Bench v2)",
        "sla": "SLA 达标 58.5% · 0 错",
        "users": "c=64 (8 req/die) · 3264 reqs",
        "utps": "均值 TPOT95 24.5 ms",
        "goodput": "综合 67.3 (C) · 均 0.83 QPS/die"
      },
      {
        "hw": "atlas_a3_910c_8die · ",
        "scene": "步 3 · 算子与框架层优化（eager 修复版 × 5P+3D）",
        "ctx": "32K (CC-Bench v2)",
        "sla": "SLA 达标 57.6% · 0 错",
        "users": "c=64 (8 req/die) · 3264 reqs",
        "utps": "均值 TPOT95 25.0 ms",
        "goodput": "综合 65.9 (C) · 均 0.81 QPS/die"
      },
      {
        "hw": "atlas_a3_910c_8die · ",
        "scene": "步 2 · 纯原生 PD 对照：5P+3D（纯 Rust least_tokens）",
        "ctx": "32K (CC-Bench v2)",
        "sla": "SLA 达标 56.0% · 0 错",
        "users": "c=64 (8 req/die) · 3264 reqs",
        "utps": "均值 TPOT95 26.0 ms",
        "goodput": "综合 62.6 (C) · 均 0.74 QPS/die"
      },
      {
        "hw": "atlas_a3_910c_8die · ",
        "scene": "步 1 · 原生基线：8 卡共址（DP=8 Stock）",
        "ctx": "32K (CC-Bench v2)",
        "sla": "SLA 达标 38.5% · 0 错",
        "users": "c=64 (8 req/die) · 3264 reqs",
        "utps": "均值 TPOT95 86.8 ms",
        "goodput": "综合 39.8 (D) · 均 0.34 QPS/die"
      },
      {
        "hw": "atlas_a5_950dt_8die · 5P3D_urma_rs_v6_hol",
        "scene": "Atlas A5 · 5P+3D SR-BRing 高峰饱和（CC-Bench v1.1 c=128）",
        "ctx": "32K (CC-Bench v1.1)",
        "sla": "SLA 达标 47.1% · 0 错",
        "users": "c=128 高峰并发",
        "utps": "TPOT95 12.6 ms",
        "goodput": "15.61 QPS · 1.24M tok/MW"
      },
      {
        "hw": "atlas_a3_910c_8die · 5P3D_a3_rs_apc_abc6",
        "scene": "Atlas A3 · 5P+3D Mooncake 8 卡同源（CC-Bench v1.1 c=64）",
        "ctx": "32K (CC-Bench v1.1)",
        "sla": "SLA 达标 52.5% · 0 错",
        "users": "c=64 高峰并发",
        "utps": "TPOT95 25.1 ms",
        "goodput": "5.46 QPS · 1.81M tok/MW"
      }
    ],
    "slo_zero_timeout": [
      {
        "scene": "Atlas A5 8 卡 c=128 高峰饱和混合流（CC-Bench v1.1）",
        "baseline": "Stock apc+abc6: 10.82 QPS · TTFT95 7272ms",
        "ours": "SR-BRing: 15.61 QPS · TTFT95 1957ms",
        "badge": "+44.3% 达标吞吐 · TTFT95 -73.1% · 1.237M tok/MW"
      },
      {
        "scene": "Atlas A3 8 卡 c=64 共址墙突破（CC-Bench v1.1）",
        "baseline": "DP8 Stock: 0.06 QPS · TPOT95 135.0ms",
        "ours": "5P+3D Mooncake: 5.46 QPS · TPOT95 25.1ms",
        "badge": "91× 达标吞吐 · 能效 1.81M tok/MW (3.41×)"
      },
      {
        "scene": "1M 上下文混压 512K 巨请求（短流抗头阻）",
        "baseline": "无泳道隔离：A3 短流 TTFT P95 58,146 ms（大面积超时）",
        "ours": "动态泳道隔离：A5 短流 931.4 ms（亚秒 0 错），A3 改善 5.43×",
        "badge": "统一开满 1M 窗口且零饿死在线短流"
      }
    ],
    "generations": [
      {
        "dim": "单机基座与跨代统一",
        "v34": "分叉私有补丁、无统一硬件契约",
        "v35_tr": "多分支按芯片硬编码",
        "nextgen": "上游标准 HardwareProfile 单分支 + MRV2 原生 ACLGraph（抓图 4s）",
        "gain": "A3/A5 统一单分支，零私改绕路"
      },
      {
        "dim": "PD 分离与跨卡传输",
        "v34": "DP=8 共址混布（TPOT 50–123ms）",
        "v35_tr": "静态 PD + 传统 RPC 传 KV",
        "nextgen": "5P+3D / 6P+2D URMA 零拷贝 + kv_both 预留弹性位",
        "gain": "A3 91× Stock、A5 TPOT 降约 10× 至 7.5–9ms"
      },
      {
        "dim": "分布式网关调度",
        "v34": "轮询 / 纯最小负载（热点坍塌）",
        "v35_tr": "Stock apc+abc6（饱和头阻）",
        "nextgen": "纯 Rust SR-BRing 路由（512B 守卫 + 在线热点扇出）+ 53ms 零丢包热切",
        "gain": "A5 c=128 +44.3% 达标吞吐、A3 热点 +26.3%~42.0% QPS"
      },
      {
        "dim": "多模态与长上下文",
        "v34": "短窗截断、视觉重复编码",
        "v35_tr": "无泳道隔离（512K 拖垮短流）",
        "nextgen": "统一 1M 窗口 + 泳道隔离 + 2 GiB ECCPU 视觉缓存",
        "gain": "座舱 SLA +14pp，短流亚秒 0 错"
      },
      {
        "dim": "评测与防腐化治理",
        "v34": "人工单点脚本、口径漂移",
        "v35_tr": "零散 JSON 与手抄 Markdown",
        "nextgen": "CC-Bench v2 8 子集 3 支柱动态榜 + 10 项 Quality-Guard + 不可变 Manifest",
        "gain": "全链路可溯源、防腐化机械校验"
      }
    ],
    "sizing_guide": [
      {
        "profile": "未知通用混合在线流量（默认推荐）",
        "topo": "Atlas A5 8 卡 · 5P+3D URMA + Opt + SR-BRing + ECCPU",
        "ds": "D4",
        "ref": "CC-Bench v2 c=96 拐点总榜 #1（91.2 S · 0 错）"
      },
      {
        "profile": "重 Prefill 突发 / 潮汐相变业务",
        "topo": "Atlas A5 8 卡 · 6P+2D URMA + Opt + SR-BRing + ECCPU",
        "ds": "D3",
        "ref": "潮汐相变抗压首选，P 侧满载不丢首字"
      },
      {
        "profile": "高性价比主力云推理（Atlas A3 320 核）",
        "topo": "Atlas A3 8 卡 · 5P+3D Mooncake + Opt + SR-BRing",
        "ds": "D2",
        "ref": "CC-Bench v2 c=48 拐点 88.5 A（三维度全第一 · 0 错）"
      },
      {
        "profile": "长文 RAG / 多模态视觉 / 重 Decode 业务",
        "topo": "Atlas A5 8 卡 · 4P+4D / 5P+3D + ECCPU 视觉缓存",
        "ds": "D1",
        "ref": "RAG 100.0 S · 多模态 98.1 S · c=128 多模态 +95.3% QPS"
      },
      {
        "profile": "智能座舱 1M 混跑与零幻觉车控",
        "topo": "双代昇腾 1M 泳道隔离 + 极速直出/降级双轨",
        "ds": "D6",
        "ref": "200/200 FC 零幻觉、A5 短流 931ms 亚秒"
      }
    ]
  },
  "cockpit": {
    "pitfalls": [
      {
        "idx": "1",
        "title": "前缀卫生体检与对称热点扇出",
        "detail": "将动态变化的车速、经纬度与时间戳移出系统提示词头部（多模态严格坚持“共用文本在前、动态图片在后”），避免把 90% 的共享车控工具定义缓存洗成零；双端对称扇出防止全车队共享前缀打爆单卡。"
      },
      {
        "idx": "2",
        "title": "统一百万（1M）上下文窗口与短长泳道隔离",
        "detail": "按模型原生能力放开 1M 上下文，并在网关层引入短长泳道隔离，确保单车发起 512K 整日行车复盘时，同池 32 路短车控仍稳在亚秒内。"
      },
      {
        "idx": "3",
        "title": "车控工具调用“极速档 + 零漏调自动降级”双轨策略",
        "detail": "避免盲目关闭深度思考导致的 36–60 例假执行幻觉，用强约束极速直出配合零漏调自动降级，兼得极速与 100% 零幻觉。"
      },
      {
        "idx": "4",
        "title": "跨三代模型谱系的车队分级选型实证",
        "detail": "在昇腾双代实机同步验证 35B 混合快轨与 552B / 744B 旗舰模型，明确“快轨扛 90% 高频交互、旗舰承接复杂规划”的分级标尺。"
      }
    ],
    "tech_probes": [
      {
        "id": "Auto-T1",
        "subsystem": "前缀卫生与双端 APC 亲和",
        "method": "动态车况置头 vs 置尾 + 对称扇出对照",
        "guides": "根治车队共享工具定义缓存洗零（TTFT95 降 6.76×）"
      },
      {
        "id": "Auto-T2",
        "subsystem": "4–6 路 720P 视觉编码并发",
        "method": "真实无损 PNG 帧 + ECCPU 缓存命中压测",
        "guides": "标定座舱亚秒首字与视觉缓存收益边界"
      },
      {
        "id": "Auto-T3",
        "subsystem": "1M 上下文泳道隔离防头阻",
        "method": "32 路短车控同池注入 512K 整日行车复盘",
        "guides": "验证短流 TTFT95 亚秒零超时与长流零受损"
      },
      {
        "id": "Auto-T4",
        "subsystem": "车控 Function Calling 零幻觉",
        "method": "200 题标准车控规范：盲关思考 vs 极速直出+降级",
        "guides": "杜绝口头承诺未调接口的假执行幻觉"
      },
      {
        "id": "Auto-T5",
        "subsystem": "双代昇腾单卡与 16 卡弹性",
        "method": "35B 快轨 + 552B/744B 旗舰分级选型与热切",
        "guides": "确定 90% 高频快轨 + 10% 复杂规划配比"
      }
    ],
    "commercial_exams": [
      {
        "id": "Auto-B1",
        "scenario": "全真车队高频语音车控",
        "mix": "短指令 + 固定车控工具集高复用并发",
        "sla": "TTFT P95 ≤ 350ms · FC 100% 零漏调"
      },
      {
        "id": "Auto-B2",
        "scenario": "多路环视视觉问答",
        "mix": "真实无损 PNG 帧 + 动态车况置尾混跑",
        "sla": "TTFT P95 ≤ 1.0s · TPOT ≤ 25ms"
      },
      {
        "id": "Auto-B3",
        "scenario": "统一 1M 窗车书/行车复盘混跑",
        "mix": "短车控流 + 512K 巨请求同池并发",
        "sla": "短流亚秒无饿死 · 全程 0 报错"
      }
    ],
    "dual_gen_proofs": [
      {
        "dim": "前缀卫生（动态车况置尾）",
        "a3": "TTFT P95 638 → 220 ms",
        "a5": "TTFT P95 1,753 → 259 ms (6.76×)",
        "insight": "消除动态前缀污染后，双代共享前缀复用瞬间释放"
      },
      {
        "dim": "1M 窗混压 512K 抗头阻",
        "a3": "短流 P95 58.1s → 10.7s (5.43×)",
        "a5": "短流 P95 931.4 ms（亚秒 0 错）",
        "insight": "泳道隔离守住在线短流红线，A5 压进亚秒级"
      },
      {
        "dim": "200 题车控 FC 零幻觉",
        "a3": "200/200 (100.0%, 0 幻觉)",
        "a5": "200/200 (100.0%, 0 幻觉)",
        "insight": "极速直出 + 零漏调降级较纯思考档降延 55%"
      },
      {
        "dim": "全量 MME 无损精度",
        "a3": "2191.74/2800 (+0.46σ · 0错 · S31实测)",
        "a5": "6 臂 14,244 题法医审计无损",
        "insight": "O31 + #28171 持久核经 2,374 题全量 MME 实测稳居 ±2σ 无损带中心"
      },
      {
        "dim": "5P+3D PD 分离商业综合",
        "a3": "5.46 QPS (91× Stock · 1.81M/MW)",
        "a5": "15.61 QPS (+44.3% V6 · 1.24M/MW)",
        "insight": "PD 分离破共址墙，双代单分支 HardwareProfile 统一"
      },
      {
        "dim": "跨机全真车队混合并发",
        "a3": "CC-Bench v2 c=48 88.5 A / c=64 82.3 A (0 错)",
        "a5": "CC-Bench v2 c=96 91.2 S (0 错)",
        "insight": "双代昇腾在拐点档均走出一致 4 步单调递增"
      }
    ]
  }
};
