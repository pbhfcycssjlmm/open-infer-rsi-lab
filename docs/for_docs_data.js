// Auto-generated from docs/*_for_customers.md by infer_rsi.graph_lifecycle.for_docs_parser.
// Single Source of Truth: edit the Markdown `《For》` docs and re-export; never hand-edit this file.
window.FOR_DOCS_DATA = {
  "schema_version": "1.0",
  "sources": [
    "docs/inference_cloud_for_customers.md",
    "docs/smart_cockpit_for_customers.md"
  ],
  "general": {
    "sla_capacity": [
      {
        "hw": "A5 8×950DT · DP=8 + MTP=2",
        "scene": "在线对话 online_chat · 入 512/1.8K/4K · 出 256/640",
        "ctx": "64K (65536)",
        "sla": "≤1.5s / ≤35ms / ≤150ms",
        "users": "1,024 用户",
        "utps": "P50 ~87 / P95 73.7 · (TPOT95 13.56ms)",
        "goodput": "10,928.6 tok/s (TTFT95 1,410ms PASS)"
      },
      {
        "hw": "A5 8×950DT · DP=8 + MTP=2",
        "scene": "代码代理 coding_agent · 入 5.7K/20.8K/28.8K · 出 312/914",
        "ctx": "64K (65536)",
        "sla": "≤3.0s / ≤30ms / ≤150ms",
        "users": "512 用户",
        "utps": "P50 ~93 / P95 80.3 · (TPOT95 12.45ms)",
        "goodput": "8,832.1 tok/s (TTFT95 1,419ms PASS)"
      },
      {
        "hw": "A5 8×950DT · 5P+3D URMA + MTP=2",
        "scene": "长文 RAG rag_longctx · 入 16K–34K · 出 256/512",
        "ctx": "64K (65536)",
        "sla": "≤4.0s / ≤40ms / ≤200ms",
        "users": "256 用户",
        "utps": "P50 ~87 / P95 75.8 · (TPOT95 13.20ms)",
        "goodput": "3,517.4 tok/s (TTFT95 3,951ms, ITL99 43.1ms PASS)"
      },
      {
        "hw": "A5 8×950DT · DP=8 + MTP=1",
        "scene": "高并发离线/批量洪峰 · 短文 384/卡 · 0 错",
        "ctx": "64K (65536)",
        "sla": "吞吐优先（无在线 SLA）",
        "users": "3,072 并发流",
        "utps": "离线批量总吞吐优先",
        "goodput": "71,598.5 tok/s（13.18M tok/MW @ c=2,560）"
      },
      {
        "hw": "A5 1×950DT · TP=1 + MTP=2",
        "scene": "单卡超长文 246K 捞针 · 入 19K → 246.1K 纯冷",
        "ctx": "256K (262144)",
        "sla": "21/21 捞针无损",
        "users": "单卡多路按 KV 池动态共享（~1.35M KV/卡）",
        "utps": "222.2 tok/s/u · (TPOT 4.50ms, O(1) 恒定)",
        "goodput": "246.1K TTFT 12.66s（19.4K in_tok/s）"
      },
      {
        "hw": "A3 16×910C · 8P+8D Full 6-Pack",
        "scene": "大规模多租户 24K Agent · 120 租户 Zipf, 入 ~24K",
        "ctx": "64K (65536)",
        "sla": "TPOT ≤ 30ms 流畅档",
        "users": "120 活跃租户（64 路同发 68.6/u）",
        "utps": "59.5 tok/s/u · (TPOT 21.4ms)",
        "goodput": "6,301 tok/s（393.8/卡；+L2 扩至 480 租户 9.09× TTFT）"
      },
      {
        "hw": "A3 8×910C · 4P+4D 双端 APC",
        "scene": "多租户 15.4K 洪峰 / 短文极限 · 120 租户 Zipf s=1.3 / 短文",
        "ctx": "64K (65536)",
        "sla": "TPOT ≤ 35ms 流畅档",
        "users": "192 用户（15.4K）/ · 256 用户（短文）",
        "utps": "36.5–39.1 tok/s/u（15.4K）/ · 36.3 tok/s/u（短文）",
        "goodput": "4,986 tok/s（4.73M/MW）/ 7,994 tok/s（7.60M/MW）"
      },
      {
        "hw": "A3 1×910C · TP=1 单卡直通",
        "scene": "超长文档 1M 扫描 · 入 128K → 1M 强制纯冷",
        "ctx": "1M (1048576)",
        "sla": "线性度 + 无损无崩",
        "users": "单卡满 1M 占 ~1.14M KV 池（≈1 满载并发）",
        "utps": "48.8–51.5 tok/s/u · (TPOT 19.4–20.5ms)",
        "goodput": "单卡免 TP 通信税直通百万窗（1M TTFT 121–139s；16 卡 PD 经 V2.14 实测 1M 148.98s / ITL 21.96ms、1.1M 396ms 规范 400）"
      }
    ],
    "slo_zero_timeout": [
      {
        "scene": "A3 16×910C 统一 1M 窗短长混压 · （c=32 并发 2K 短流 + 注入 512K 巨请求）",
        "baseline": "无泳道隔离：短流 TTFT P50 劣化 2.5×（2,976ms）、P95 崩至 58,146ms（6.3× 大面积超时）",
        "ours": "动态泳道隔离 + 成本自适应路由：短流 P50 回落 1,143ms、P95 10,710ms（5.43× 改善）、Max 12,019ms；512K 巨请求 60.8s 零受损、ITL 21.3ms",
        "badge": "统一开满 1M 窗口也不被单条巨请求打爆在线短流 SLA，无巨请求时零空转用满 8/8 卡"
      },
      {
        "scene": "A5 8×950DT 长文 RAG C=256 · （16K–34K 长文在线流，红线 TTFT95≤4s, ITL99≤200ms）",
        "baseline": "DP=8 + MTP=2 混部：TTFT95 5,937ms（超标 FAIL）、TPOT95 34.13ms、ITL99 608.1ms 严重卡顿",
        "ours": "5P+3D DEVICE_URMA + MTP=2：3,517.4 tok/s 全 SLA 通关，TTFT95 3,951ms、TPOT95 13.20ms、ITL99 43.1ms（14.1× 降抖，0 错）",
        "badge": "消除长文预填充对流式解码的抢占抖动，单位算力有效 Goodput 与体验双杀"
      },
      {
        "scene": "A3 16×910C 超 HBM 480 租户 @1M · （480×26K = 12.48M tok，超 HBM 1.36×）",
        "baseline": "纯 HBM 驱逐悬崖：R2 命中近零、全量重算 114s / TTFT P50 7,510ms",
        "ours": "Slab-Packed 400 GiB Host DRAM L2 + V2.15：480/480 零错、R2 12.84s、TTFT P50 827.6ms（9.07× 提速，P95 951.5ms）",
        "badge": "租户数突破显存墙后仍稳守亚秒级首字响应，避免大面积超时退单"
      },
      {
        "scene": "全链路透明审计门禁",
        "baseline": "单点抽样或仅报均值，隐藏冷启毛刺与长尾超时",
        "ours": "随 open-infer-rsi-lab 开源 infer-rsi bench 抗刷榜序贯检验 + 逐请求明细日志 + live_console.html 实时 SLO 看板",
        "badge": "客户可在自有集群一键复验每一条 QPS 爬坡与 SLO 红线数据"
      }
    ],
    "generations": [
      {
        "dim": "混合前缀缓存（Hybrid APC）",
        "v34": "不支持（0% 关缓存）",
        "v35_tr": "原生支持（双端 APC + BF16 SSM）",
        "nextgen": "原生支持 + V2.15 双账本与热点扇出路由",
        "gain": "真实 Agent/RAG 场景吞吐跃升 1.5×–3.8×、能效跃升 5.2×"
      },
      {
        "dim": "SLA 稳态吞吐与吐字速度",
        "v34": "3P+1D 261.44/卡（1.44M tok/MW）",
        "v35_tr": "8P+8D 64 用户 @ 69.3 tok/s/user（14.43ms）",
        "nextgen": "8P+8D 64 用户 @ 68.6 tok/s/user（14.57ms，仅差 0.14ms）；短文峰值 999/卡（7.60M tok/MW）",
        "gain": "消除旧编译重债同时几乎无损持平过渡栈极限速度"
      },
      {
        "dim": "图捕获速度与冷启弹性",
        "v34": "慢（且改配比需杀进程冷启）",
        "v35_tr": "抓图 41s / 全节点冷启 ~475s",
        "nextgen": "抓图仅 4s（快 10.25×） / 冷启省 45–60s；支持 53 GiB/卡 3s 休眠 & 2.68s 暖唤醒",
        "gain": "潮汐扩缩容与故障恢复速度快一个数量级"
      },
      {
        "dim": "P↔D 动态角色热切换",
        "v34": "不支持（改配比必断流重启）",
        "v35_tr": "仅支持静态固定配比",
        "nextgen": "实机认证非 Eager 原生图 0.296 ms 零断流热切（8P+8D ↔ 7P+9D，515/515 零错、5/5 无损、客串 D 16.32ms / 61.3 tok/s/user）",
        "gain": "同一算力池随早晚潮汐秒级调配 P/D 比例，兼得原生图满速解码"
      },
      {
        "dim": "长上下文 KV 显存墙上限",
        "v34": "固定显存上限",
        "v35_tr": "单卡 24K 36 并发 / 349.8 tok/s",
        "nextgen": "自动 KV + W8A8 权重压缩 + 领域词表校准：KV +8.0%、24K 并发 36 → 39 用户/卡、满载 387.8 tok/s (+10.9%)",
        "gain": "长文高并发场景直接多扛并发、零抢占不抖动"
      },
      {
        "dim": "长稳与架构生命周期",
        "v34": "已获 30,000 请求 99.99% 长稳金印",
        "v35_tr": "绑定退场路径 npugraph_ex/FIA（不可延续至新卡）",
        "nextgen": "已获 30,000 / 30,000（100.00% 零错）长稳金印（AIMD 0 幽灵漂移 · 16 Die HBM 平台零泄漏 · RSS 稳态）；100% 面向下一代硬件（A3/A5）原生演进",
        "gain": "生产长稳与架构前瞻全面超越前代，一套能力平滑迁移至下一代算力"
      }
    ],
    "sizing_guide": [
      {
        "profile": "大规模多租户云集群（120–240 租户）",
        "topo": "8P+8D Full 6-Pack + 纯 Rust 协同网关",
        "ds": "D1",
        "ref": "16 卡多租户 24K 集：120 租户 393.81/die（+54.0%）；240 租户 Zipf 2,608 tok/s（TTFT P95 1.3s）"
      },
      {
        "profile": "高复用多轮 Agent / RAG（命中 >= 76%）",
        "topo": "4P+4D（双端 APC + BF16 SSM）",
        "ds": "D3",
        "ref": "开源 Agent 16K 集 544–703/die（5.15M tok/MW）；Suite 2 混合生产集 35 QPS 305.35/die"
      },
      {
        "profile": "中度多轮 / 混合在线对话（命中 65%–75%）",
        "topo": "5P+3D（双端 APC）",
        "ds": "D3",
        "ref": "开源 Agent 16K 集（80% 稳态） 394.17/die；Suite 2 混合生产集 31 QPS 275.88/die"
      },
      {
        "profile": "冷启动长文档问答 / 零复用流量（< 62%）",
        "topo": "6P+2D 或 3P+1D",
        "ds": "D3",
        "ref": "开源 Agent 16K 集（0% 纯冷） 6P+2D 领先 4P+4D（TTFT -46.9%）；Suite 2 混合生产集 3P+1D 261.44/die"
      },
      {
        "profile": "192-vCPU 规格服务器集群",
        "topo": "多单元 3P+1D（4 卡独立单元扩容）",
        "ds": "D4",
        "ref": "Suite 2 混合生产集 单单元 202.8 tok/s/die（811.2 tok/s, 1.183M tok/MW）；避免 192 核单池 6P+2D 稀释至 150.97/die"
      }
    ]
  },
  "cockpit": {
    "pitfalls": [
      {
        "idx": "1",
        "title": "动态车况拼在 System Prompt 最开头，90% 前缀缓存瞬间归零",
        "detail": "许多车机把每秒都在变的时间戳、GPS 经纬度、车速、电量拼在系统提示词开头，导致本可 90%+ 复用的 2K–4K 车控 Tool Schema 每次都被全量重算，首字延迟翻倍且多烧一倍电费。最佳实践：固定人设与 COVESA 车控 Schema 置首，动态车况统一移至 user 消息尾部（本仓已内置 infer-rsi bench cockpit audit-hygiene 一键体检）。"
      },
      {
        "idx": "2",
        "title": "极速车控（≤350ms）与 4–6 图环视 / 超长复盘混跑互相踩踏",
        "detail": "1 台车发起 6 路高清环视图分析或 500K 行车复盘，就能把同卡几百台车的“打开空调”拖成 3 秒。最佳实践：纯 Rust 网关 rsi-pd-router V2.15 原生内置 短长请求泳道隔离（--long-request-token-threshold + --long-request-p-slots + --long-request-max-inflight）、基于真实待算量的零手调自适应路由与 V2.15 热点前缀多副本自动扇出（--hot-prefix-fanout-reqs）。"
      },
      {
        "idx": "3",
        "title": "人为锁死 64K 上下文，多轮长途会话撞墙报 400 断链",
        "detail": "服务端应按模型原生能力统一配置 --max-model-len 1048576（1M），借助 PagedAttention 对日常 2K–16K 实时请求几乎零开销，同时叠加 Chunked Prefill + >1M 网关前置规范 HTTP 400 护栏 + 泳道隔离，彻底杜绝单请求打挂进程。"
      },
      {
        "idx": "4",
        "title": "按早晚高峰买卡、凌晨 8 小时算力白白空烧",
        "detail": "车联网早 8 点/晚 6 点洪峰与凌晨低谷落差超过 3×。通过我方已实证的 Level-1 热休眠（A3 53 GiB/卡 3s 释放 / A5 82.8 GiB/卡 0.63s 热睡）+ 秒级暖唤醒，白天保座舱在线 SLA、夜间自动释放显存转跑智驾数据标注与复盘，单套算力盘活双重价值。"
      }
    ],
    "tech_probes": [
      {
        "id": "Auto-T1",
        "subsystem": "ViT 多图环视阶梯",
        "method": "强制 0% 缓存，扫描 1 → 2 → 4 → 6 张 720P 环视图，拆解图像解码 / ViT / Prefill 三段耗时",
        "guides": "Encoder ACLGraph、多线程解码、strip-d 传输"
      },
      {
        "id": "Auto-T2",
        "subsystem": "车控前缀抗破坏",
        "method": "同批 4K COVESA Tool Schema 对比动态车况置首（0%）vs 置尾（90%+）",
        "guides": "验证 rsi-pd-router V2.15 自适应路由与热点扇出，并一键体检 Prompt"
      },
      {
        "id": "Auto-T3",
        "subsystem": "1M 防打挂与短长混压",
        "method": "跑通 64K→256K→1M + 1.05M 超窗防崩，混入 512K/1M 巨请求测同池短车控是否抖动",
        "guides": "验证统一 1M 窗口 + Chunked Prefill + 短长泳道隔离"
      },
      {
        "id": "Auto-T4",
        "subsystem": "潮汐弹性与 L2 记忆回载",
        "method": "低谷 Sleep / 高峰 Wakeup + 超 HBM 车队记忆从 Slab-Packed L2 DRAM 回载",
        "guides": "休眠变现、L2 容量与 Belady 槽位安全线"
      },
      {
        "id": "Auto-T5",
        "subsystem": "座舱三维全公开精度门禁",
        "method": "全量 MME 2,374 题 + 200 条 COVESA/BFCL 车控 AST 校验 + 100 条 DriveLM/OCRBench",
        "guides": "所有算子/量化/投机/卸载合入前的一票否决守门员"
      }
    ],
    "commercial_exams": [
      {
        "id": "Auto-B1",
        "scenario": "全真座舱混合车队流（主力池）",
        "mix": "60% ASR 转写车控（2K–4K → 64）+ 25% 连续百科 TTS（4K → 256）+ 15% 4–6 图环视问答（8K–16K → 128）",
        "sla": "车控 TTFT95 ≤ 350ms、多图 ≤ 1.5s、TTS ITL99 ≤ 40ms 下的 最大同时在线活跃车数、单车月成本与 tok/MW"
      },
      {
        "id": "Auto-B2",
        "scenario": "早晚高峰 3× 潮汐洪峰考卷",
        "mix": "稳态车队流突增至 3× 峰值 + 凌晨低谷释显存混部智驾标注/复盘",
        "sla": "扛峰 0 报错上限 + 24h 综合算力利用率与 TCO 降幅"
      },
      {
        "id": "Auto-B3",
        "scenario": "1M 长文增值服务考卷",
        "mix": "200K–500K 整本车书免切片直查 + 整日行车复盘（叠加于统一 1M 池）",
        "sla": "L2 多轮回载提速 ≥ 4×，且证明 对 Auto-B1 主链路 SLA 零干扰"
      }
    ],
    "dual_gen_proofs": [
      {
        "dim": "Auto-T1 4–6 路 720P 环视多图阶梯（5 轮中位）",
        "a3": "0 图 411.7ms / 1 图 444.0ms / 4 图 626.6ms / 6 图 831.6ms（亚秒）",
        "a5": "0 图 153.4ms / 1 图 194.7ms / 4 图 204.5ms / 6 图 206.8ms",
        "insight": "6 路 720P 环视快 4.02×，低于 1,500ms 红线 7.25×；ViT ACLGraph 无增益已排除"
      },
      {
        "dim": "Auto-T2 4K COVESA 车控前缀卫生",
        "a3": "置首 638.5ms（10/10 违规）→ 置尾 220.7ms（2.90× 提速，0/10 违规）",
        "a5": "置首 P95 1,753.4ms → 置尾 P95 259.2ms（6.76× 尾延迟压降）",
        "insight": "动态车况放 user 尾可立降 3×–6.8× 尾延迟；全局共享静态前缀建议全 P 副本热预热防单 P 热点"
      },
      {
        "dim": "Auto-T3 1M 防打挂与 512K 短长防头阻",
        "a3": "1M (1,048,425 tok) TTFT 148.98s / ITL 21.96ms；512K 混压 c=32 短流 P95 58,146 → 10,710ms（5.43×）；超限 1.1M 396ms 返回 400",
        "a5": "单卡 In-HBM KV 达 1.57M tok（1.50× 1M），897K PD 端到端 76.0s / ITL 5.12ms（195.3 tok/s/u） & 1.027M (1M) 101.3s 均 100% 捞针 PASS；512K 混压 c=32 短流 P95 931.4ms（0 错）；网关超限 12.4ms 拦截 400",
        "insight": "全 1M 精准捞针比 A3 快 1.47×、900K PD 解码高达 195 tok/s/u；混压 512K 时 A5 短车控 P95 仍压在亚秒内（931ms，比 A3 低 11.5×！）"
      },
      {
        "dim": "Auto-T4 超 HBM 车队记忆 L2 回载",
        "a3": "480×26K（400 GiB L2）：R2 114.0s → 12.84s、TTFT P50 827.6ms（9.07×）",
        "a5": "400×26.7K（5P+3D + 694 GiB Slab L2）：R2 85.5s → 21.17s（4.04×）、P95 4.10×",
        "insight": "均通过 Slab-Packed 锁页拼接 + Mamba 对齐补丁消除 75% 长度零命中"
      },
      {
        "dim": "Auto-T5 200 题车控 FC 与“假执行”红线",
        "a3": "思考档 (mt=1024) 200/200 (100%)（P50 1,540ms）；盲关思考 140/200 (70%, 60 幻觉)；网关“强约束极速档 + 零调用/假完成自动降级思考档”实测 200/200 (100.0%)、0 幻觉、P50 687ms（较纯思考档快 -55%，仅 15% 降级）",
        "a5": "思考档 (mt=1024) 200/200 (100%)（P50 1,423ms）；裸极速档 163/200 (81.5%, 36 幻觉)；配 --reasoning-parser qwen3 后网关“强约束极速档 + 自动降级思考档”实测 200/200 (100.0%)、0 幻觉、0 安全兜底误触（仅 12.5% 降级）",
        "insight": "双代均已实证 200/200 (100%) 黄金生产方案：网关默认强约束极速档，对零 tool_calls 且命中假完成话术/非合法拒答或复合多指令漏调的请求自动无感降级思考档（必须启用 --reasoning-parser qwen3），双代均达 100% 零漏调"
      },
      {
        "dim": "Auto-B1 全真车队混合 QPS 与 V2.16 对称热点扇出",
        "a3": "rsi-pd-router 热点多副本自动扇出（--hot-prefix-fanout-reqs 1）将零超时混合吞吐由 46.5 跃升至 82.88 QPS（+78.2%）、车控 ≤350ms 达标吞吐由 0 突破至 18.84 QPS；4/6 路 720P 并发 c=16 TTFT P50 降 -29.8% / -36.9%（6.32 / 5.87 QPS）",
        "a5": "单机 8 卡 93.85 QPS（c=96, img P95 817.8ms）；双机 16 卡跨节点 10P+6D DEVICE_URMA + V2.16 对称 P+D 扇出：c=64 较 V2.15 再涨 2.38×（38.1→90.8 QPS, hvac TTFT95 -4.56×, img TTFT95 -5.82×）、峰值冲至 162.69 QPS（c=256, 0 错, img TTFT95 1,236ms 达标）、4/6 路 720P c=16 达 22.54 / 22.93 QPS（TTFT P50 488ms）",
        "insight": "V2.16 对称 P+D 热点扇出彻底根治单 P / 单 D 钉死（16 卡 10P 与 6D 均衡度全部 ±5%），同 16 卡多路环视并发吞吐 A5 领先 A3 高达 3.57×–3.91×"
      },
      {
        "dim": "Auto-B2 零旋钮在线相变路由与两阶段优雅排空 P↔D 活迁移",
        "a3": "8P+8D kv_both 原生图 0.296ms 活切（515/515 零错）+ 休眠 3s 释 53 GiB/卡、暖唤醒 2.68s",
        "a5": "生产 Go RouteServer V3/V4 零旋钮集中度门控（4P+4D, 0/2,560 错）：Zipf 62.69 QPS (+33.4%) → 共享座舱 67.97 QPS (+14.5%, 1.02×) → 回跳 Zipf 39.17 QPS (97.04% P-Hit, 1.00×)；DualRoleMemfabricBackend + RouteServer V4 8 卡 3P+2B+3D 不停流潮汐三臂同炉实测（3,345 请求）：两阶段优雅排空（P→D 391–393ms / 96 在途 D→P 1,737–1,839ms 零超时排空）实现 0/1,199 零丢包、聚合吞吐 +13.1%（P1 +18.7% QPS、P2 +7.8% QPS / -9.7% TPOT95、P3 +20.8% QPS / -21.7% TTFT95），较裸即时强切将 P2/P3 瞬时最大 TTFT 压低 70%–75%",
        "insight": "单套默认网关自适应“多租户 vs 共享座舱”相变，叠加两阶段零丢包原地优雅排空热变身（不删容器，比 40s 冷重建快 22×–100×），彻底根治带火切换队头阻塞"
      },
      {
        "dim": "跨三代架构分层实证（35B Qwen4 × 552B DSV4.1 × 744B GLM-5.3）",
        "a3": "35B Qwen4-35B-A3B（GDN 混合）主力快轨承载高频车控与 6 路环视",
        "a5": "8×950DT 双旗舰全 0 错实测：① 552B DeepSeek-V4.1-Flash（DP8/EP8）：Auto-T1 c=1 344.65ms / c=32 15.42 QPS、Auto-T2 4/6 路 720P 649.5/770.5ms、Auto-T5 关思考 40/40 (100%, 0 幻觉)；② 744B GLM-5.3（纯 MLA+DSA TP8/EP8）：Auto-T1 c=1 237.24ms / c=16 12.53 QPS（P95 531ms）、30K 车书热命中提速 62.63×（9,376→149.7ms）、Auto-T5 关思考 40/40 (100%, 0 幻觉)",
        "insight": "给出车企最清晰的 双档分级座舱选型谱系：35B 快轨以 6×+ 吞吐与 3.7× 视觉速度承接 90% 高频交互，552B/744B 旗舰档承接复杂多步规划与零思考高难车控（三架构全达 ≤350ms 单流车控红线）"
      }
    ]
  }
};
