# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""SSOT Bridge fusing Beyond InferenceX 2.0 Overview Data into the Unified Live Console.

Pulls certified series & dataset metadata from `infer_rsi.trace.inferencex_export`
(with a compact offline fallback) alongside the Dual-Track Bench Catalog and 3-generation
architecture cutover summary so Tab 2 ("能力全景 · Beyond InferenceX") stays 100% in sync
with zero manual duplication.
"""
from __future__ import annotations

import importlib
from pathlib import Path
from typing import Any

from infer_rsi.bench.active_workload import BENCH_EXPECTED_EFFECTS
from infer_rsi.bench.catalog import BENCH_CATALOG
from infer_rsi.graph_lifecycle.for_docs_parser import parse_for_docs
from infer_rsi.graph_lifecycle.workspace_profile import load_workspace_profile


def _load_optional_upstream_portfolio() -> dict[str, Any]:
    """Optionally hydrate upstream PR matrix when maintainer `devtools` is present."""
    try:
        mod = importlib.import_module(".".join(("devtools", "upstream_pr_registry")))
        entries = getattr(mod, "FLAGSHIP_UPSTREAM_ENTRIES", ())
        summary = mod.summarize_upstream_portfolio(entries)
        rows = [
            {
                "ref": f"{e.repo}#{e.number}",
                "layer": e.layer,
                "state": e.state.value,
                "title": e.title,
                "url": e.url,
            }
            for e in entries
        ]
        return {"badge": summary["badge"], "counts": summary["counts"], "rows": rows}
    except Exception:
        return {"badge": "Upstream Community Matrix (optional)", "counts": {}, "rows": []}

_DATASET_LABELS: dict[str, tuple[str, str]] = {
    "D1": ("D1 · 16卡多租户24K", "入 ~24K / 出 256 / 理论命中 ~97.6%（120–240 租户 Zipf）"),
    "D2": ("D2 · 8卡多租户15.4K", "入 15.4K / 出 256 / 理论命中 98.37%（120 租户均质+洪峰）"),
    "D3": ("D3 · 三态拓扑相变16K", "入 15.9K / 出 256 / 理论命中 0% · 80.1% · 97.1% 三档定 APC"),
    "D4": ("D4 · Suite 2 混合生产", "入 512–12K 混 / 出 256–320 / 0.35 命中 49–78%（0.34 关缓存）"),
    "D5": ("D5 · 短文 & IDE FIM", "短文 ~80/256 (0%) · FIM 3.8K/192 (68–80%)"),
}

_HERO_CARDS: list[dict[str, str]] = [
    {
        "lbl": "16 卡多租户 24K 集群上限",
        "val": "393.81 /卡",
        "sub": "6,301 tok/s · +54.0% vs Stock · TTFT P95 -45.8%",
        "cls": "hl-ok",
    },
    {
        "lbl": "峰值吞吐与每兆瓦能效",
        "val": "7.60M /MW",
        "sub": "999.23 tok/s/卡 · 0.132 J/tok · TPOT 32.0ms PASS",
        "cls": "hl-eff",
    },
    {
        "lbl": "多租户抗洪峰能效跃升",
        "val": "6.11× 基线",
        "sub": "Zipf s=1.3 洪峰 623.24/卡 · 4.73M/MW · 0 爆单",
        "cls": "hl-ok",
    },
    {
        "lbl": "秒级弹性休眠 × 原生图热切",
        "val": "0.296 ms",
        "sub": "53 GiB/卡 3s 休眠 / 2.68s 唤醒 · 4s 抓图 · 5/5 无损",
        "cls": "hl-slp",
    },
    {
        "lbl": "质量无损 × 生产长稳金印",
        "val": "30,000 零错",
        "sub": "100.00% 零错 · AIMD 0 漂移 · 16卡零泄漏 · MME 2206.88",
        "cls": "hl-ok",
    },
]

_GENERATION_MATRIX: list[dict[str, str]] = [
    {
        "dim": "混合前缀缓存 & 路由",
        "v34": "不支持（0% 关缓存）",
        "v35_tr": "双端 APC + 静态配比",
        "nextgen": "双端 APC + rsi-pd-router V2.15 自适应双账本与热点扇出 + 媒体 URL 权重",
        "gain": "真实 Agent 吞吐 1.5×–3.8×、能效 5.2×",
    },
    {
        "dim": "图捕获与在线弹性",
        "v34": "仅冷重启（~8 分钟）",
        "v35_tr": "抓图 41s · 静态固定 P:D",
        "nextgen": "原生 ACLGraph 抓图 4s（10.25×）+ 53 GiB 休眠/2.68s 唤醒 + 0.296ms 满速 P↔D 热切",
        "gain": "告别冷启等待与算力空烧",
    },
    {
        "dim": "24K 长文 KV 显存墙",
        "v34": "固定 24 GiB 上限",
        "v35_tr": "自动 KV 36 并发 / 349.8 tok/s",
        "nextgen": "gmu=0.90 + W8A8 权重压缩 + 领域词表校准：KV +8.0% · 39 并发 (+8.3%) · 387.8 tok/s (+10.9%)",
        "gain": "长文高并发多扛用户、零抢占",
    },
    {
        "dim": "生产长稳与架构寿命",
        "v34": "30,000 请求 99.99%（已冻结）",
        "v35_tr": "绑定退场路径 npugraph_ex/FIA",
        "nextgen": "🏆 30,000/30,000（100.00% 零错）金印 + 零显存泄漏 · 原生平滑演进 A3/A5",
        "gain": "全维度超越旧代，零过时技术债",
    },
]

_FALLBACK_POINTS: list[dict[str, Any]] = [
    {"series": "8P+8D Full 6-Pack (16卡)", "color": "#10b981", "ds": "D1", "ds_spec": "24K/256/~97.6%", "label": "16卡 120租户 Full 6-Pack", "out_c": 393.81, "mw": 3.50, "tpot": 21.4, "user_tps": 59.5, "ttft": 6809.0, "sla": True},
    {"series": "8P+8D Full 6-Pack (16卡)", "color": "#10b981", "ds": "D1", "ds_spec": "24K/256/~97.6%", "label": "16卡 240租户 Zipf SLA", "out_c": 163.00, "mw": 1.65, "tpot": 23.5, "user_tps": 55.0, "ttft": 1300.0, "sla": True},
    {"series": "4P+4D O21 多租户协同 (8卡)", "color": "#38bdf8", "ds": "D2", "ds_spec": "15.4K/256/98.37%", "label": "120租户均质 c=192", "out_c": 560.60, "mw": 4.48, "tpot": 25.58, "user_tps": 39.1, "ttft": 1739.5, "sla": True},
    {"series": "4P+4D O21 多租户协同 (8卡)", "color": "#38bdf8", "ds": "D2", "ds_spec": "15.4K/256/98.37%", "label": "Zipf洪峰 P严格/D=12 c=192", "out_c": 623.24, "mw": 4.73, "tpot": 31.22, "user_tps": 36.5, "ttft": 2596.9, "sla": True},
    {"series": "4P+4D O20 MTP=1 (8卡)", "color": "#fbbf24", "ds": "D3", "ds_spec": "15.9K/256/97.1%", "label": "Codex 16K c=192", "out_c": 703.13, "mw": 5.15, "tpot": 34.13, "user_tps": 42.6, "ttft": 3366.4, "sla": True},
    {"series": "4P+4D O20 MTP=1 (8卡)", "color": "#fbbf24", "ds": "D5", "ds_spec": "~80/256/0.0%", "label": "短文极限 c=256 (999/卡)", "out_c": 999.23, "mw": 7.60, "tpot": 32.02, "user_tps": 36.3, "ttft": 936.3, "sla": True},
    {"series": "4P+4D 混合生产 (8卡)", "color": "#a78bfa", "ds": "D4", "ds_spec": "512-12K/256/78%", "label": "Suite 2 35 QPS (v0.35)", "out_c": 305.35, "mw": 2.35, "tpot": 25.26, "user_tps": 43.9, "ttft": 2160.3, "sla": True},
    {"series": "3P+1D Crown V22 (旧0.34)", "color": "#94a3b8", "ds": "D4", "ds_spec": "512-12K/256/0%", "label": "Suite 2 6.15 QPS (旧v0.34)", "out_c": 261.44, "mw": 1.44, "tpot": 27.90, "user_tps": 56.0, "ttft": 1540.0, "sla": True},
]


_DATASET_CARDS: list[dict[str, str]] = [
    {
        "id": "D1", "name": "16 卡多租户 24K Zipf 洪峰集", "anchor": "ds-multitenant-24k",
        "in_len": "~24K tok", "out_len": "256 tok", "oracle": "~97.6%",
        "source": "5 大开源 Agent 官方系统提示词 + 真实代码仓，120/240 租户 Zipf(s=1.50/1.30)",
        "highlight": "工作集 2.9M–9.6M 远超单卡 HBM；Full 6-Pack 达 393.81 tok/s/die (+54.0%)",
    },
    {
        "id": "D2", "name": "8 卡 120 租户 15.4K Agent Cloud 集", "anchor": "ds-multitenant-16k",
        "in_len": "~15.4K tok", "out_len": "256 tok", "oracle": "98.37%",
        "source": "120 租户真实 Agent 工作区（1.84M = 1.87× 单卡 HBM），含 Zipf s=1.30 爆单流",
        "highlight": "均质 560.6/卡 · 洪峰 623.24/卡 · 4.73M tok/MW（6.11× 前缀盲路由）",
    },
    {
        "id": "D3", "name": "开源 Agent 16K 三档定 APC 相变集", "anchor": "ds-agent-harness-16k",
        "in_len": "15.8K–16.0K", "out_len": "256 / 1024", "oracle": "0% · 80.1% · 97.1%",
        "source": "Codex / Claude Code 等 5 大开源 Agent 原生系统提示词严格控 APC 三档",
        "highlight": "0% 选 6P+2D · 80% 选 5P+3D · 97% 选 4P+4D（Codex 703.13/卡 · 5.15M/MW）",
    },
    {
        "id": "D4", "name": "Suite 2 综合混合生产在线集", "anchor": "ds-suite2-mixed-prod",
        "in_len": "512–12K 混", "out_len": "256–320", "oracle": "49–78% (0.35) / 0% (0.34)",
        "source": "45% 在线对话 + 30% Coding + 25% RAG 真实混合到达流",
        "highlight": "v0.35 35 QPS 达 305.35/卡；30,000 请求 100.00% 零错长稳金印",
    },
    {
        "id": "D5", "name": "16 域极速短文 & IDE FIM 补全集", "anchor": "ds-short-fim",
        "in_len": "~80 / 3.8K", "out_len": "256 / 192", "oracle": "0% / 68–80%",
        "source": "16 域多样化纯冷短文与真实 IDE 光标补全（Fill-In-the-Middle）",
        "highlight": "短文 c=256 达 999.23 tok/s/卡 · 7.603M tok/MW（0.132 J/tok）",
    },
    {
        "id": "D6", "name": "128K–1M 超长上下文单卡梯度扫描集", "anchor": "ds-long-context-1m",
        "in_len": "128K → 1M", "out_len": "128–256", "oracle": "0.0% 纯冷",
        "source": "严格纯冷长文档单卡扫描，检验 TP=1 百万窗线性扩展与 KV 占用",
        "highlight": "单卡直通 1M 上下文（121–139s），Decode TPOT 恒定 19.4–20.5ms",
    },
    {
        "id": "D7", "name": "Suite 3 / 40K 重多模态图文 Agent 集", "anchor": "ds-suite3-mm-10k",
        "in_len": "10K–40K + 多图", "out_len": "256", "oracle": "0% / 50–54%",
        "source": "高分辨率多图图文理解与 4–8 共享图多轮视觉 Agent + 工具调用",
        "highlight": "38.3K 6共享图8卡三臂(0错)：多轮TTFT P50 -89.3%(5.05→0.54s) · QPS +97.8% · 纯P剪枝单卡增容+1.53GiB",
    },
    {
        "id": "D8", "name": "全量 MME 2,374 题无损精度与深度思考集", "anchor": "ds-mme-2374-thinking",
        "in_len": "2,374 题全量", "out_len": "无截断", "oracle": "0.0%",
        "source": "全量 14 子任务零抽样零截断；锚定 G0 Pure Stock 3 连均值 2186.23 ± 11.85",
        "highlight": "全系落入 ±2σ 无损带（最高 2206.88）；开思考 2555.97/2800 提速 6.98× 省电 80%",
    },
]

_SIZING_GUIDE: list[dict[str, str]] = [
    {"profile": "大规模多租户云集群（120–240 租户）", "topo": "8P+8D 认证无损全栈 + Rust V2.15", "ds": "D1", "ref": "393.81/卡 (+54%) · 240 租户 2,608 tok/s · TTFT P95 1.3s"},
    {"profile": "高复用多轮 Agent / RAG（命中 ≥76%）", "topo": "4P+4D（双端 APC + BF16 SSM）", "ds": "D3", "ref": "544–703/卡 (5.15M/MW) · Suite 2 35 QPS 305.35/卡"},
    {"profile": "中度多轮 / 混合在线对话（65%–75%）", "topo": "5P+3D（双端 APC）", "ds": "D4", "ref": "16K 394.17/卡 · Suite 2 31 QPS 275.88/卡"},
    {"profile": "纯冷长文档问答 / 零复用（<62%）", "topo": "6P+2D 或 3P+1D", "ds": "D3", "ref": "0% 冷启 TTFT -46.9% vs 4P+4D · 消除 Prefill 排队"},
    {"profile": "早晚潮汐业务 / 闲时显存变现", "topo": "8P+8D + 4× kv_both + Sleep L1", "ds": "D1", "ref": "低谷 3s 释 212 GiB 混部 · 2.68s 唤醒 · 0.296ms 热切"},
    {"profile": "192-vCPU 规格服务器集群", "topo": "多单元 3P+1D（4 卡独立单元）", "ds": "D4", "ref": "单单元 202.8/卡 (1.18M/MW) · 避免 192 核大池稀释"},
]


_ROADMAP_STAGES: list[dict[str, str]] = [
    {"stage": "Stage A · v0.34.0 冻结锚点", "status": "已完成冻结", "cls": "b-P", "detail": "3P+1D Crown V22/V23.1：261.44/卡、1.442M/MW、30,000 请求 99.99% 长稳与 ACLNN=2048 治漏"},
    {"stage": "Stage B · v0.35.0 四层跃迁", "status": "主体完成", "cls": "b-P", "detail": "8卡三态相变（703/卡 · 短文 999/卡 · 7.60M/MW）、16卡 Full 6-Pack 393.81/卡 (+54.0%)"},
    {"stage": "Stage C · infer-rsi SDK 底座", "status": "持续演进 V2.7", "cls": "b-D", "detail": "150+ 零卡单测、34/34 红绿自检、Rust rsi-pd-router V2.15、双轨 Bench、防腐自检与四合一控制台"},
    {"stage": "Stage D · Track G-LC 弹性池", "status": "🏆 金印封榜", "cls": "b-P", "detail": "53 GiB/卡 3s休眠/2.68s唤醒、非 Eager 原生图 kv_both 0.296ms 热切、30,000/30,000 100% 零错零泄漏"},
    {"stage": "Stage E · 四座高 ROI 金矿", "status": "🏆 四金矿 60/60 封榜", "cls": "b-P", "detail": "金矿1(kv_both+潮汐557/557零错)、金矿2(38.3K 6图TTFT -89.3%+Mooncake省电955W)、金矿3(64GB Host DRAM L2 KV池24K捞针60/60逐字无损/TTFT -86.8%/7.76x/索引器内存省32x)与金矿4(30K金印)全封榜，推进8P+8D 512GiB集群MultiConnector"},
]

_SLA_CAPACITY_MATRIX: list[dict[str, str]] = [
    {"hw": "A5 8×950DT (DP=8+MTP2)", "scene": "在线对话 online_chat (入 512/1.8K/4K)", "ctx": "64K", "sla": "TTFT≤1.5s · TPOT≤35ms · ITL≤150ms", "users": "1,024 用户", "utps": "P50 ~87 / P95 73.7 tok/s", "goodput": "10,928.6 tok/s PASS"},
    {"hw": "A5 8×950DT (DP=8+MTP2)", "scene": "代码代理 coding_agent (入 5.7K/20.8K/28.8K)", "ctx": "64K", "sla": "TTFT≤3.0s · TPOT≤30ms · ITL≤150ms", "users": "512 用户", "utps": "P50 ~93 / P95 80.3 tok/s", "goodput": "8,832.1 tok/s PASS"},
    {"hw": "A5 8×950DT (5P+3D+MTP2)", "scene": "长文 RAG rag_longctx (入 16K–34K)", "ctx": "64K", "sla": "TTFT≤4.0s · TPOT≤40ms · ITL≤200ms", "users": "256 用户", "utps": "P50 ~87 / P95 75.8 tok/s", "goodput": "3,517.4 tok/s PASS (ITL99 43ms)"},
    {"hw": "A5 8×950DT (DP=8+MTP1)", "scene": "高并发离线/批量洪峰 (短文 384/卡)", "ctx": "64K", "sla": "吞吐优先 (0 错)", "users": "3,072 并发流", "utps": "离线总吞吐优先", "goodput": "71,598.5 tok/s · 13.18M/MW"},
    {"hw": "A5 1×950DT (TP=1+MTP2)", "scene": "单卡超长文 246K 捞针 (19K→246K)", "ctx": "256K", "sla": "21/21 捞针无损", "users": "按 1.35M KV/卡共享", "utps": "222.2 tok/s (O(1) 恒定)", "goodput": "246.1K TTFT 12.66s"},
    {"hw": "A3 16×910C (8P+8D 6-Pack)", "scene": "大规模多租户 24K Agent (Zipf 洪峰)", "ctx": "64K", "sla": "TPOT≤30ms 流畅档", "users": "120 活跃租户", "utps": "59.5 tok/s (64路 68.6/u)", "goodput": "6,301 tok/s (+L2 扩 480 租户)"},
    {"hw": "A3 8×910C (4P+4D 双APC)", "scene": "多租户 15.4K 洪峰 / 短文极限", "ctx": "64K", "sla": "TPOT≤35ms 流畅档", "users": "192 / 256 用户", "utps": "36.5–39.1 / 36.3 tok/s", "goodput": "4,986 / 7,994 tok/s (7.60M/MW)"},
    {"hw": "A3 1×910C (TP=1 直通)", "scene": "超长文档 1M 扫描 (128K→1M 纯冷)", "ctx": "1M", "sla": "线性无损无崩", "users": "满 1M 约 1 并发/卡", "utps": "48.8–51.5 tok/s", "goodput": "单卡免 TP 直通 1M (TTFT 121–139s)"},
]

_SLO_ZERO_TIMEOUT_PROOFS: list[dict[str, Any]] = [
    {
        "scene": "A3 16×910C 统一 1M 短长混压 (c=32 2K短流 + 512K巨请求)",
        "baseline": "无泳道隔离：TTFT P95 58,146ms (6.3× 崩盘超时)",
        "ours": "rsi-pd-router V2.15 动态泳道：P95 10,710ms (5.43× 改善) · P50 1,143ms · 巨请求 60.8s 零损",
        "base_pct": 18,
        "our_pct": 99,
        "badge": "5.43× 降尾延 · 零头阻",
    },
    {
        "scene": "A5 8×950DT 长文 RAG C=256 (16K–34K, 红线 TTFT≤4s/ITL≤200ms)",
        "baseline": "DP=8+MTP=2 混部：TTFT95 5,937ms FAIL · ITL99 608.1ms 严重卡顿",
        "ours": "5P+3D URMA+MTP=2：3,517.4 tok/s PASS · TTFT95 3,951ms · ITL99 43.1ms (14.1× 降抖)",
        "base_pct": 54,
        "our_pct": 100,
        "badge": "100% 零错通关 · 14.1× 降抖",
    },
    {
        "scene": "A3 16×910C 超 HBM 480 租户 @1M (480×26K = 12.48M tok)",
        "baseline": "纯 HBM 驱逐悬崖：R2 全量重算 114s · TTFT P50 7,510ms",
        "ours": "400 GiB Slab L2 + V2.15：480/480 零错 · R2 12.84s · TTFT P50 827.6ms (9.07×)",
        "base_pct": 12,
        "our_pct": 100,
        "badge": "9.07× 亚秒回载 · 0 错",
    },
]

_PUBLIC_INTEL_SOURCES: list[dict[str, str]] = [
    {"group": "推理引擎主干", "sources": "vllm-project/vllm · vllm-project/vllm-ascend (含 RFC 雷达)", "cadence": "每 2h 同步 + 每 1h PR 巡检", "impact": "MRV2 原生 ACLGraph / FA3 / Inductor / Pinned Slab (#27820) / kv_both (#27719)"},
    {"group": "分布式路由与弹性控制面", "sources": "vllm-project/router · aibrix · llm-d (含 RFC 雷达)", "cadence": "每 2h 同步", "impact": "非对称双池路由 (#741) · 动态泳道与自适应 Prefill · D→P 双向 KV (llm-d#5279)"},
    {"group": "存储、分级 KV 与 950DT 参考", "sources": "Mooncake Store · DeepSeek 3FS · LMCache · AutoKernel 950DT", "cadence": "每 2h 同步", "impact": "L1 HBM + L2 Host DRAM 分级池 · 灵衢 UB P2P 与共享 Engram 参考"},
    {"group": "昇腾算子与评测基准", "sources": "Ascend CANN / torchair / mstt · InferRSI · arXiv (cs.DC/CL)", "cadence": "每 2h 同步 + 自动深度研判", "impact": "静态核冻结 (#4342) · 抗刷榜序贯检验 (#1805) · 智能座舱 Auto-Bench 1.0"},
]


def build_console_overview_payload() -> dict[str, Any]:
    """Assemble Tab 2 ('能力全景 · Beyond InferenceX') data cleanly from SSOT."""
    points: list[dict[str, Any]] = []
    try:
        from infer_rsi.trace.inferencex_export import build_dashboard_payload

        raw = build_dashboard_payload()
        for ser in raw.get("series", []):
            if ser.get("host_profile") != "320vcpu_a3_910c":
                continue
            s_lbl = str(ser.get("label", ""))[:42]
            s_col = str(ser.get("color", "#38bdf8"))
            for pt in ser.get("points", []):
                ds = str(pt.get("dataset_id") or "D4")
                if ds not in _DATASET_LABELS:
                    continue
                out_c = float(pt.get("output_tok_s_c") or 0.0)
                if out_c <= 0:
                    continue
                raw_mw = pt.get("output_tok_mw")
                mw = round(float(raw_mw) / 1_000_000.0, 2) if raw_mw else None
                tpot = float(pt.get("tpot_p90") or pt.get("tpot_p50") or 0.0)
                utps = float(pt.get("interactivity_p50") or (1000.0 / tpot if tpot > 0 else 0.0))
                points.append({
                    "series": s_lbl,
                    "color": s_col,
                    "ds": ds,
                    "ds_spec": f"{pt.get('ds_in', '')}/{pt.get('ds_out', '')}/{pt.get('ds_oracle', '')}",
                    "label": str(pt.get("load_label", "")),
                    "out_c": round(out_c, 2),
                    "mw": mw,
                    "tpot": round(tpot, 2),
                    "user_tps": round(utps, 1),
                    "ttft": round(float(pt.get("ttft_p95") or 0.0), 0),
                    "sla": bool(pt.get("sla_passed", False)),
                })
    except Exception:
        points = []
    if not points:
        points = list(_FALLBACK_POINTS)

    benches = []
    for b in BENCH_CATALOG:
        exp = BENCH_EXPECTED_EFFECTS.get(b.bench_id, {})
        benches.append({
            "bench_id": b.bench_id,
            "track": b.track,
            "name_zh": b.name_zh,
            "status": b.status,
            "dataset_spec": exp.get("dataset_spec_zh", b.purpose),
            "expected_effect": exp.get("expected_effect_zh", b.purpose),
        })

    upstream_portfolio = _load_optional_upstream_portfolio()

    profile = load_workspace_profile()
    is_ref = bool(profile.get("is_reference_qwen4_a3", True))
    ref_note = (
        ""
        if is_ref
        else f"当前环境：{profile.get('hardware_name')} × {profile.get('model_name')}（下方 Atlas A3 × Qwen4 数据仅供官方参考样板对照）"
    )
    repo_root = Path(__file__).resolve().parents[2]
    for_docs = parse_for_docs(repo_root)
    g_docs = for_docs.get("general", {})
    sizing_rows = g_docs.get("sizing_guide") or _SIZING_GUIDE
    sla_rows = g_docs.get("sla_capacity") or _SLA_CAPACITY_MATRIX
    slo_rows = g_docs.get("slo_zero_timeout") or _SLO_ZERO_TIMEOUT_PROOFS
    gen_rows = g_docs.get("generations") or _GENERATION_MATRIX
    return {
        "workspace_profile": profile,
        "reference_note": ref_note,
        "dev_notice": "控制台持续迭代开发中，页面布局与交互尚在完善",
        "hero_cards": _HERO_CARDS,
        "datasets": [{"id": k, "label": v[0], "spec": v[1]} for k, v in _DATASET_LABELS.items()],
        "dataset_cards": _DATASET_CARDS,
        "sizing_guide": sizing_rows,
        "points": points,
        "sla_capacity": sla_rows,
        "slo_zero_timeout": slo_rows,
        "generations": gen_rows,
        "for_docs": for_docs,
        "benches": benches,
        "roadmap_stages": _ROADMAP_STAGES,
        "upstream_portfolio": upstream_portfolio,
        "intel_sources": _PUBLIC_INTEL_SOURCES,
    }
