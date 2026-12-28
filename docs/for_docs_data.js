// Auto-generated from docs/series/ + docs/run_manifests_index.json by infer_rsi.graph_lifecycle.for_docs_parser.
// Single Source of Truth: edit docs/series/ or run_manifests_index.json and re-export; never hand-edit.
window.FOR_DOCS_DATA = {
  "schema_version": "2.0",
  "sources": [],
  "cc_v2_leaderboard": {
    "workload_sha": "",
    "entry_count": 0,
    "protocol_summary": ""
  },
  "general": {
    "sla_capacity": [],
    "slo_zero_timeout": [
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
    "pitfalls": [],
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
        "a3": "CC-Bench v2 c=48 88.5 A / c=64 82.3 A (0 错)",
        "a5": "CC-Bench v2 c=96 91.2 S (0 错)",
        "insight": "双代昇腾在拐点档均走出一致 4 步单调递增"
      }
    ]
  }
};
