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
    "workload_sha": "26bc488",
    "entry_count": 6,
    "protocol_summary": "c=32 (4 req/die) · 64 req × 3 rounds · concurrent warmup=24 · per-subset APC reset · 0 errors"
  },
  "general": {
    "sla_capacity": [
      {
        "hw": "atlas_a5_950dt_8die · ",
        "scene": "A5 S3（默认推荐）：5P+3D URMA + SR-BRing V6 + ECCPU",
        "ctx": "32K (CC-Bench v2)",
        "sla": "SLA 达标 95.0% · 0 错",
        "users": "c=32 (4 req/die) · 1536 reqs",
        "utps": "均值 TPOT95 7.8 ms",
        "goodput": "综合 95.8 (S) · 均 1.69 QPS/die"
      },
      {
        "hw": "atlas_a5_950dt_8die · ",
        "scene": "A5 S4a（P 突发/潮汐）：6P+2D URMA + SR-BRing V6 + ECCPU",
        "ctx": "32K (CC-Bench v2)",
        "sla": "SLA 达标 96.2% · 0 错",
        "users": "c=32 (4 req/die) · 1536 reqs",
        "utps": "均值 TPOT95 8.5 ms",
        "goodput": "综合 94.6 (S) · 均 1.54 QPS/die"
      },
      {
        "hw": "atlas_a5_950dt_8die · ",
        "scene": "A5 S2：5P+3D URMA + Stock RouteServer (apc+abc6)",
        "ctx": "32K (CC-Bench v2)",
        "sla": "SLA 达标 93.0% · 0 错",
        "users": "c=32 (4 req/die) · 1536 reqs",
        "utps": "均值 TPOT95 7.8 ms",
        "goodput": "综合 93.0 (S) · 均 1.54 QPS/die"
      },
      {
        "hw": "atlas_a5_950dt_8die · ",
        "scene": "A5 比例对照（D 吞吐）：4P+4D URMA + SR-BRing V6 + ECCPU",
        "ctx": "32K (CC-Bench v2)",
        "sla": "SLA 达标 90.9% · 0 错",
        "users": "c=32 (4 req/die) · 1536 reqs",
        "utps": "均值 TPOT95 7.8 ms",
        "goodput": "综合 91.2 (S) · 均 1.57 QPS/die"
      },
      {
        "hw": "atlas_a5_950dt_8die · ",
        "scene": "A5 S1b：DP=8 共址 + 算子与编译优化",
        "ctx": "32K (CC-Bench v2)",
        "sla": "SLA 达标 52.9% · 0 错",
        "users": "c=32 (4 req/die) · 1536 reqs",
        "utps": "均值 TPOT95 66.5 ms",
        "goodput": "综合 43.4 (D) · 均 0.42 QPS/die"
      },
      {
        "hw": "atlas_a5_950dt_8die · ",
        "scene": "A5 S1：DP=8 共址 Pure Stock 基线",
        "ctx": "32K (CC-Bench v2)",
        "sla": "SLA 达标 51.3% · 0 错",
        "users": "c=32 (4 req/die) · 1536 reqs",
        "utps": "均值 TPOT95 61.6 ms",
        "goodput": "综合 42.7 (D) · 均 0.42 QPS/die"
      }
    ],
    "slo_zero_timeout": [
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
        "nextgen": "RouteServer V6 sr-bring 软快车道 + 两阶段 53ms 零丢包热切",
        "gain": "A5 c=128 +44.3% 达标吞吐、TTFT95 -73.1%"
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
        "topo": "Atlas A5 8 卡 · 5P+3D URMA + SR-BRing V6 + ECCPU",
        "ds": "D4",
        "ref": "CC-Bench v2 总榜 #1（95.8 S · 0 错）"
      },
      {
        "profile": "重 Prefill 突发 / 潮汐相变业务",
        "topo": "Atlas A5 8 卡 · 6P+2D URMA + SR-BRing V6 + ECCPU",
        "ds": "D3",
        "ref": "纯 SLA 第一 96.2%、潮汐 97.6 S"
      },
      {
        "profile": "长文 RAG / 多模态视觉 / 重 Decode 业务",
        "topo": "Atlas A5 8 卡 · 4P+4D URMA + SR-BRing V6 + ECCPU",
        "ds": "D1",
        "ref": "RAG 100.0 / 多模态 100.0 / 纯解码 99.3 S"
      },
      {
        "profile": "高性价比通用云推理（8 卡小池冷流）",
        "topo": "Atlas A3 8 卡 · 5P+3D Mooncake + apc+abc6",
        "ds": "D2",
        "ref": "5.46 QPS（91× Stock · 1.81M tok/MW）"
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
        "detail": "把每秒都在变的车速、经纬度、时间戳移出系统提示词头部，避免把 90% 的共享车控工具定义缓存洗成零；同时把热点多副本自动扇出做到 Prefill 与 Decode 双端对称，防止全车队共享同一套车控前缀时把单张卡打成热点瓶颈。"
      },
      {
        "idx": "2",
        "title": "统一百万（1M）上下文窗口与短长泳道隔离",
        "detail": "服务端直接按模型原生能力放开百万上下文，不再人为截断导致多轮长途会话断链；在网关层引入短长请求泳道隔离，保证单车发起 512K 整日行车复盘时，同池几十路短车控请求依然稳在亚秒内。"
      },
      {
        "idx": "3",
        "title": "车控工具调用“极速档 + 零漏调自动降级”双轨策略",
        "detail": "发现盲目关闭深度思考会让车控调用出现明显假完成幻觉，而全量开思考又拖慢日常高频指令；因此设计了强约束极速直出配合零漏调无感降级思考档的路由策略，兼得极速响应与 100% 零幻觉。"
      },
      {
        "idx": "4",
        "title": "跨三代模型谱系的车队分级选型实证",
        "detail": "在昇腾实机上同步跑通 35B 混合架构快轨与 552B / 744B 旗舰大模型，为车企给出“快轨扛 90% 高频交互、旗舰承接复杂多步规划”的清晰实测标尺。"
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
        "a3": "稳守 2186.2 ± 2σ 无损带",
        "a5": "6 臂 14,244 题法医审计无损",
        "insight": "主动物理删除掉点标量开关，绝不拿精度换速度"
      },
      {
        "dim": "5P+3D PD 分离商业综合",
        "a3": "5.46 QPS (91× Stock · 1.81M/MW)",
        "a5": "15.61 QPS (+44.3% V6 · 1.24M/MW)",
        "insight": "PD 分离破共址墙，双代单分支 HardwareProfile 统一"
      },
      {
        "dim": "跨机全真车队混合并发",
        "a3": "16 卡全真混跑 162.69 QPS (0 错)",
        "a5": "CC-Bench v2 S3 95.8 分 (S 级, 0 错)",
        "insight": "35B 快轨 + 旗舰双档均稳守 ≤350ms 单流红线"
      }
    ]
  }
};
