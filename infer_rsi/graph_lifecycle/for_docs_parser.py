# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Single-Source Parser syncing `docs/series/` + `docs/run_manifests_index.json` -> JS & Console.

Reads the live public series (`docs/series/index.html`, `docs/series/scorecard_data.js`)
and audited Run-Manifests (`docs/run_manifests_index.json`) directly into
`docs/for_docs_data.js` and `console_overview_data.py`, retiring the legacy
`docs/*_for_customers.md` files with zero manual duplication.
"""
from __future__ import annotations

import json
from pathlib import Path
import re
from typing import Any

_HTML_TAG_RE = re.compile(r"<[^>]+>")
_STAGE3_LI_RE = re.compile(r"<li><strong>([^<]+)</strong>[：:]\s*(.*?)</li>", re.S)

_AUTO_BENCH_TECH: list[dict[str, str]] = [
    {"id": "Auto-T1", "subsystem": "前缀卫生与双端 APC 亲和", "method": "动态车况置头 vs 置尾 + 对称扇出对照", "guides": "根治车队共享工具定义缓存洗零（TTFT95 降 6.76×）"},
    {"id": "Auto-T2", "subsystem": "4–6 路 720P 视觉编码并发", "method": "真实无损 PNG 帧 + ECCPU 缓存命中压测", "guides": "标定座舱亚秒首字与视觉缓存收益边界"},
    {"id": "Auto-T3", "subsystem": "1M 上下文泳道隔离防头阻", "method": "32 路短车控同池注入 512K 整日行车复盘", "guides": "验证短流 TTFT95 亚秒零超时与长流零受损"},
    {"id": "Auto-T4", "subsystem": "车控 Function Calling 零幻觉", "method": "200 题标准车控规范：盲关思考 vs 极速直出+降级", "guides": "杜绝口头承诺未调接口的假执行幻觉"},
    {"id": "Auto-T5", "subsystem": "双代昇腾单卡与 16 卡弹性", "method": "35B 快轨 + 552B/744B 旗舰分级选型与热切", "guides": "确定 90% 高频快轨 + 10% 复杂规划配比"},
]

_AUTO_BENCH_COMMERCIAL: list[dict[str, str]] = [
    {"id": "Auto-B1", "scenario": "全真车队高频语音车控", "mix": "短指令 + 固定车控工具集高复用并发", "sla": "TTFT P95 ≤ 350ms · FC 100% 零漏调"},
    {"id": "Auto-B2", "scenario": "多路环视视觉问答", "mix": "真实无损 PNG 帧 + 动态车况置尾混跑", "sla": "TTFT P95 ≤ 1.0s · TPOT ≤ 25ms"},
    {"id": "Auto-B3", "scenario": "统一 1M 窗车书/行车复盘混跑", "mix": "短车控流 + 512K 巨请求同池并发", "sla": "短流亚秒无饿死 · 全程 0 报错"},
]

_DUAL_GEN_PROOFS: list[dict[str, str]] = [
    {"dim": "前缀卫生（动态车况置尾）", "a3": "TTFT P95 638 → 220 ms", "a5": "TTFT P95 1,753 → 259 ms (6.76×)", "insight": "消除动态前缀污染后，双代共享前缀复用瞬间释放"},
    {"dim": "1M 窗混压 512K 抗头阻", "a3": "短流 P95 58.1s → 10.7s (5.43×)", "a5": "短流 P95 931.4 ms（亚秒 0 错）", "insight": "泳道隔离守住在线短流红线，A5 压进亚秒级"},
    {"dim": "200 题车控 FC 零幻觉", "a3": "200/200 (100.0%, 0 幻觉)", "a5": "200/200 (100.0%, 0 幻觉)", "insight": "极速直出 + 零漏调降级较纯思考档降延 55%"},
    {"dim": "全量 MME 无损精度", "a3": "稳守 2186.2 ± 2σ 无损带", "a5": "6 臂 14,244 题法医审计无损", "insight": "主动物理删除掉点标量开关，绝不拿精度换速度"},
    {"dim": "5P+3D PD 分离商业综合", "a3": "5.46 QPS (91× Stock · 1.81M/MW)", "a5": "15.61 QPS (+44.3% V6 · 1.24M/MW)", "insight": "PD 分离破共址墙，双代单分支 HardwareProfile 统一"},
    {"dim": "跨机全真车队混合并发", "a3": "CC-Bench v2.1 16-Die 统一预热 S62B 69.92 C (QUANT_REUSE=1, S63 MME 2166.61 无损) / S63B 69.79 C (8s 67.34 并列#1, 7/8 high, 30m 长稳 27,360 题 0 错)", "a5": "CC-Bench v2.1 v0.36.0 统一预热 S56B (#27902 ONLY) 75.26 B 全时新高 / 8s 73.45 B (较 Stock mm2 36.28 D 净胜 +38.98 / 2.07×, 主榜 80.01 A, 30m 长稳 28,512 题 0 错)", "insight": "三机型统一生产多模态预热同口径 0 错封榜，A5 S56B 登顶全时新高，双平台 30m 长稳零泄漏、T-85 三机型物理屋顶线与 T-68 PD 负结果边界全闭环"},
]

_GENERATIONS: list[dict[str, str]] = [
    {"dim": "单机基座与跨代统一", "v34": "分叉私有补丁、无统一硬件契约", "v35_tr": "多分支按芯片硬编码", "nextgen": "上游标准 HardwareProfile 单分支 + MRV2 原生 ACLGraph（抓图 4s）", "gain": "A3/A5 统一单分支，零私改绕路"},
    {"dim": "PD 分离与跨卡传输", "v34": "DP=8 共址混布（TPOT 50–123ms）", "v35_tr": "静态 PD + 传统 RPC 传 KV", "nextgen": "5P+3D / 6P+2D URMA 零拷贝 + kv_both 预留弹性位", "gain": "A3 91× Stock、A5 TPOT 降约 10× 至 7.5–9ms"},
    {"dim": "分布式网关调度", "v34": "轮询 / 纯最小负载（热点坍塌）", "v35_tr": "Stock apc+abc6（饱和头阻）", "nextgen": "纯 Rust SR-BRing 路由（512B 守卫 + 在线热点扇出）+ 53ms 零丢包热切", "gain": "A5 c=128 +44.3% 达标吞吐、A3 热点 +26.3%~42.0% QPS"},
    {"dim": "多模态与长上下文", "v34": "短窗截断、视觉重复编码", "v35_tr": "无泳道隔离（512K 拖垮短流）", "nextgen": "统一 1M 窗口 + 泳道隔离 + A3 2 GiB ECCPU / A5 EC=0 视觉策略", "gain": "座舱 SLA +14pp，A5 EC=0 净胜 +3.85 pts，短流亚秒 0 错"},
    {"dim": "评测与防腐化治理", "v34": "人工单点脚本、口径漂移", "v35_tr": "零散 JSON 与手抄 Markdown", "nextgen": "CC-Bench v2 8 子集 3 支柱动态榜 + 10 项 Quality-Guard + 不可变 Manifest", "gain": "全链路可溯源、防腐化机械校验"},
]

_SIZING_GUIDE: list[dict[str, str]] = [
    {"profile": "未知通用混合在线流量（默认推荐）", "topo": "Atlas A5 8 卡 · 4P+4D 弹性 URMA (SWING=3, MIN_D=2, idle_home=5/1, d_reqs=36) + #27902 ONLY (gdn_ckpt=0) + ViT-5B + 静态 MTP=1 + 纯 AI Core + EC=0", "ds": "D4", "ref": "CC-Bench v2.1 统一预热 S56B 75.26 B 全时新高 / 8s 73.45 B（主榜 80.01 A · 较 Stock mm2 36.28 D 净胜 +38.98 / 2.07× · 30m 长稳 28,512 题 0 错）"},
    {"profile": "重 Prefill 突发 / 潮汐相变业务", "topo": "Atlas A5 8 卡 · 6P+2D URMA + 静态 MTP=1（T-68 证伪 PD 集群 Dynamic MTP）+ 纯 AI Core + SR-BRing + EC=0", "ds": "D3", "ref": "S56B-r3 74.25 B (6/7 high, 双跑均值 74.76±0.51 B) / S54-r3 75.12 B (6/7 high，禁锁 MIN_D=3)"},
    {"profile": "高性价比主力云推理（Atlas A3 真 8 卡 16 Die）", "topo": "Atlas A3 16-Die · 12P+4D 弹性 Mooncake (SWING=2 + idle_home=11 + PREFILL_MBT=6400 + ViT-5B + QUANT_REUSE=1) + 静态 MTP=1 + pure_p gdn_ckpt + 2 GiB ECCPU", "ds": "D2", "ref": "CC-Bench v2.1 统一预热 S62B 69.92 C (S63 MME 2166.61 无损, 主榜 72.77 B) / S63B 69.79 C (7/8 high, 30m 长稳 27,360 题 0 错)"},
    {"profile": "长文 RAG / 多模态视觉 / 重 Decode 业务", "topo": "Atlas A5 8 卡 · 4P+4D / 5P+3D URMA + #27902 + 5 桶 ViT ACLGraph + EC=0（A5 实证关 EC +3.85 pts）", "ds": "D1", "ref": "A5 饱和拐点：adv_mm c=344 (SLA 92.3%) · high_mixed c=104 (SLA 99.04%) · T-85 屋顶线 397.7 TFLOPS / 3.12 TB/s"},
    {"profile": "智能座舱 1M 混跑与零幻觉车控", "topo": "双代昇腾 1M 泳道隔离 + 极速直出/降级双轨（A3 开 2 GiB ECCPU / A5 关 EC=0）", "ds": "D6", "ref": "200/200 FC 零幻觉、A5 短流 931ms 亚秒"},
]


def _clean_html(raw: str) -> str:
    return re.sub(r"\s+", " ", _HTML_TAG_RE.sub("", raw)).strip()


def _load_scorecard_js(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {}
    txt = path.read_text(encoding="utf-8")
    idx = txt.find("window.SCORECARD_DATA")
    if idx < 0:
        return {}
    eq = txt.find("=", idx)
    body = txt[eq + 1 :].strip().rstrip(";").strip()
    return json.loads(body)


def _extract_cockpit_pitfalls(index_html: Path) -> list[dict[str, str]]:
    if not index_html.is_file():
        return []
    txt = index_html.read_text(encoding="utf-8")
    start = txt.find("第三阶段：走向智能驾驶与智能座舱")
    if start < 0:
        return []
    ul_start = txt.find("<ul>", start)
    ul_end = txt.find("</ul>", ul_start)
    if ul_start < 0 or ul_end < 0:
        return []
    items: list[dict[str, str]] = []
    for i, m in enumerate(_STAGE3_LI_RE.finditer(txt[ul_start:ul_end]), 1):
        items.append({"idx": str(i), "title": _clean_html(m.group(1)), "detail": _clean_html(m.group(2))})
    return items


_PREFERRED_LOAD_KEYS: tuple[str, ...] = (
    "all_hw",
    "a5_main036_mm2",
    "a3_16die_mm2",
    "all_hw_cold_legacy",
    "a5_main036",
    "a3_16die",
    "h800_dp8",
    "c96",
    "a3_c48",
    "a3_c64",
)


def _resolve_entry_concurrency(entry: dict[str, Any], load_key: str) -> int | None:
    raw = entry.get("concurrency")
    if isinstance(raw, int) and raw > 0:
        return raw
    if isinstance(raw, str) and raw.isdigit() and int(raw) > 0:
        return int(raw)
    m_eid = re.search(r"(?:^|_)c(\d+)(?:$|_)", str(entry.get("entry_id", "")))
    if m_eid:
        return int(m_eid.group(1))
    m_lk = re.search(r"c(\d+)", load_key)
    if m_lk:
        return int(m_lk.group(1))
    return None


def parse_for_docs(repo_root: Path) -> dict[str, Any]:
    """Build structured JSON payload from `docs/series/` + `docs/run_manifests_index.json`."""
    docs_dir = repo_root / "docs"
    idx_html = docs_dir / "series" / "index.html"
    sc_js = docs_dir / "series" / "scorecard_data.js"
    man_json = docs_dir / "run_manifests_index.json"

    sources: list[str] = []
    for rel, p in (
        ("docs/series/index.html", idx_html),
        ("docs/series/scorecard_data.js", sc_js),
        ("docs/run_manifests_index.json", man_json),
    ):
        if p.is_file():
            sources.append(rel)

    sc_data = _load_scorecard_js(sc_js)
    sla_capacity: list[dict[str, str]] = []
    cohorts: list[tuple[str, list[dict[str, Any]]]] = []
    loads = sc_data.get("loads")
    if isinstance(loads, dict) and loads:
        seen_loads: set[str] = set()
        ordered_keys = list(_PREFERRED_LOAD_KEYS) + [k for k in loads.keys() if k not in _PREFERRED_LOAD_KEYS]
        for lk in ordered_keys:
            if lk in seen_loads:
                continue
            cohort = loads.get(lk)
            if isinstance(cohort, dict) and cohort.get("entries"):
                cohorts.append((lk, cohort["entries"]))
                seen_loads.add(lk)
    if not cohorts and sc_data.get("entries"):
        cohorts.append((str(sc_data.get("default_load") or "all_hw"), sc_data["entries"]))

    for lk, entries in cohorts:
        for e in entries:
            dims = e.get("dimensions", {})
            subs = e.get("subdatasets", [])
            n_dies = max(1, int(subs[0]["measured"].get("num_dies", 8))) if subs else 8
            conc = _resolve_entry_concurrency(e, lk)
            users_str = (
                f"c={conc} ({conc // n_dies} req/die) · {e.get('total_requests', 0)} reqs"
                if conc is not None
                else f"{n_dies} dies · {e.get('total_requests', 0)} reqs"
            )
            avg_tpot = sum(s["measured"]["tpot_p95_ms"] for s in subs) / max(len(subs), 1)
            avg_qps = sum(s["goodput_per_die"] for s in subs) / max(len(subs), 1)
            peak_mfu = float(e.get("pool_prefill_mfu_pct") or 0.0) or max(
                (float((s.get("measured") or {}).get("pool_prefill_mfu_pct") or 0.0) for s in subs),
                default=0.0,
            )
            peak_mbu = float(e.get("decode_mbu_pct") or 0.0) or max(
                (float((s.get("measured") or {}).get("decode_mbu_pct") or 0.0) for s in subs),
                default=0.0,
            )
            sla_capacity.append({
                "load_key": lk,
                "entry_id": str(e.get("entry_id", "")),
                "hw": f"{e.get('hardware_profile', '')} · {e.get('topology', '')}",
                "scene": e.get("service_label", e.get("entry_id", "")),
                "ctx": f"32K (CC-Bench v2 · {lk})",
                "sla": f"SLA 达标 {dims.get('sla', {}).get('score', 0):.1f}% · {e.get('total_errors', 0)} 错",
                "users": users_str,
                "utps": f"均值 TPOT95 {avg_tpot:.1f} ms",
                "pool_mfu": f"{peak_mfu:.1f}%" if peak_mfu > 0.0 else "—",
                "decode_mbu": f"{peak_mbu:.1f}%" if peak_mbu > 0.0 else "—",
                "goodput": f"综合 {e.get('composite_score', 0):.1f} ({e.get('composite_grade', '')}) · 均 {avg_qps:.2f} QPS/die",
            })

    manifests = json.loads(man_json.read_text(encoding="utf-8")).get("runs", {}) if man_json.is_file() else {}
    for rid, scene_lbl in (
        ("a5_s3_pd_v6", "Atlas A5 · 5P+3D SR-BRing 高峰饱和（CC-Bench v1.1 c=128）"),
        ("a3_s2_pd_apc", "Atlas A3 · 5P+3D Mooncake 8 卡同源（CC-Bench v1.1 c=64）"),
    ):
        if rid in manifests and "sweeps" in manifests[rid].get("result_summary", {}):
            sw = manifests[rid]["result_summary"]["sweeps"][-1]
            sla_capacity.append({
                "hw": f"{manifests[rid]['hardware_profile']} · {manifests[rid]['topology']}",
                "scene": scene_lbl,
                "ctx": "32K (CC-Bench v1.1)",
                "sla": f"SLA 达标 {sw['sla_pass_rate']*100:.1f}% · {sw['errors']} 错",
                "users": f"c={sw['concurrency']} 高峰并发",
                "utps": f"TPOT95 {sw['tpot_p95_ms']:.1f} ms",
                "goodput": f"{sw['effective_goodput_qps']:.2f} QPS · {sw['tok_per_mw']/1e6:.2f}M tok/MW",
            })
    slo_rows: list[dict[str, str]] = []
    if "a5_s2_pd_apc" in manifests and "a5_s3_pd_v6" in manifests:
        s2_128 = manifests["a5_s2_pd_apc"]["result_summary"]["sweeps"][-1]
        s3_128 = manifests["a5_s3_pd_v6"]["result_summary"]["sweeps"][-1]
        slo_rows.append({
            "scene": "Atlas A5 8 卡 c=128 高峰饱和混合流（CC-Bench v1.1）",
            "baseline": f"Stock apc+abc6: {s2_128['effective_goodput_qps']:.2f} QPS · TTFT95 {s2_128['ttft_p95_ms']:.0f}ms",
            "ours": f"SR-BRing: {s3_128['effective_goodput_qps']:.2f} QPS · TTFT95 {s3_128['ttft_p95_ms']:.0f}ms",
            "badge": "+44.3% 达标吞吐 · TTFT95 -73.1% · 1.237M tok/MW",
        })
    if "a3_b0_stock" in manifests and "a3_s2_pd_apc" in manifests:
        b0 = manifests["a3_b0_stock"]["result_summary"]["sweeps"][-1]
        s2 = manifests["a3_s2_pd_apc"]["result_summary"]["sweeps"][-1]
        slo_rows.append({
            "scene": "Atlas A3 8 卡 c=64 共址墙突破（CC-Bench v1.1）",
            "baseline": f"DP8 Stock: {b0['effective_goodput_qps']:.2f} QPS · TPOT95 {b0['tpot_p95_ms']:.1f}ms",
            "ours": f"5P+3D Mooncake: {s2['effective_goodput_qps']:.2f} QPS · TPOT95 {s2['tpot_p95_ms']:.1f}ms",
            "badge": "91× 达标吞吐 · 能效 1.81M tok/MW (3.41×)",
        })
    slo_rows.append({
        "scene": "1M 上下文混压 512K 巨请求（短流抗头阻）",
        "baseline": "无泳道隔离：A3 短流 TTFT P95 58,146 ms（大面积超时）",
        "ours": "动态泳道隔离：A5 短流 931.4 ms（亚秒 0 错），A3 改善 5.43×",
        "badge": "统一开满 1M 窗口且零饿死在线短流",
    })

    all_hw_entries = (
        sc_data.get("loads", {}).get("all_hw", {}).get("entries", [])
        if isinstance(sc_data.get("loads"), dict)
        else []
    )
    return {
        "schema_version": "2.0",
        "sources": sources,
        "cc_v2_leaderboard": {
            "workload_sha": sc_data.get("workload_sha", ""),
            "default_load": str(sc_data.get("default_load") or ""),
            "load_keys": [lk for lk, _ in cohorts],
            "entry_count": sc_data.get("entry_count", 0),
            "total_cohort_entries": sum(len(ents) for _, ents in cohorts),
            "all_hw_entry_ids": [str(e.get("entry_id", "")) for e in all_hw_entries if e.get("entry_id")],
            "protocol_summary": sc_data.get("protocol_summary", ""),
        },
        "general": {
            "sla_capacity": sla_capacity,
            "slo_zero_timeout": slo_rows,
            "generations": _GENERATIONS,
            "sizing_guide": _SIZING_GUIDE,
        },
        "cockpit": {
            "pitfalls": _extract_cockpit_pitfalls(idx_html),
            "tech_probes": _AUTO_BENCH_TECH,
            "commercial_exams": _AUTO_BENCH_COMMERCIAL,
            "dual_gen_proofs": _DUAL_GEN_PROOFS,
        },
    }


def export_for_docs_js(repo_root: Path, out_path: Path | None = None) -> Path:
    """Compile `docs/series/` + `docs/run_manifests_index.json` into `docs/for_docs_data.js`."""
    data = parse_for_docs(repo_root)
    target = out_path or (repo_root / "docs" / "for_docs_data.js")
    target.parent.mkdir(parents=True, exist_ok=True)
    js_body = (
        "// Auto-generated from docs/series/ + docs/run_manifests_index.json by infer_rsi.graph_lifecycle.for_docs_parser.\n"
        "// Single Source of Truth: edit docs/series/ or run_manifests_index.json and re-export; never hand-edit.\n"
        "window.FOR_DOCS_DATA = "
        + json.dumps(data, ensure_ascii=False, indent=2)
        + ";\n"
    )
    target.write_text(js_body, encoding="utf-8")
    return target
