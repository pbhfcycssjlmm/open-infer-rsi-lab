# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Active Workload & Expected-Outcome Context Protocol (`infer-rsi` SDK <-> Live Console).

Lets any `infer-rsi bench` command or Agent benchmark run publish what dataset/bench is
currently driving cluster traffic (with its dual-track classification and expected KPI
targets from `BENCH_CATALOG`) so the Customer Live Operations Console displays live
progress alongside expected outcomes.

When no registered benchmark is active (e.g., ad-hoc user queries or real production
traffic), the console cleanly reports `通用在线业务流量（实时自感知）` instead of an
unfriendly raw "unknown" label.
"""
from __future__ import annotations

from contextlib import contextmanager
import json
import os
from pathlib import Path
import time
from typing import Any, Iterator
from urllib.request import Request, urlopen

from infer_rsi.bench.catalog import BENCH_CATALOG

DEFAULT_ACTIVE_WORKLOAD_PATH = Path(
    os.environ.get("INFER_RSI_ACTIVE_WORKLOAD_FILE", "/tmp/infer_rsi_active_workload.json")
)

BENCH_EXPECTED_EFFECTS: dict[str, dict[str, Any]] = {
    "comm_multitenant_24k_zipf": {
        "dataset_spec_zh": "120–240 租户 Zipf · 入 ~24K / 出 256 / 理论命中 ~97.6%",
        "expected_effect_zh": "8P+8D 满载目标 ≥390 tok/s/die（+54% vs Stock），TPOT ≤30ms，P-APC ≥95%，0 错",
        "target_tok_s_per_die": 390.0,
        "target_tpot_ms": 30.0,
        "target_m_tok_per_mw": 3.5,
        "target_apc_pct": 95.0,
    },
    "comm_mm_40k_agent_fc": {
        "dataset_spec_zh": "38.3K 视觉多图 Agent + 流式 FC · 6 张 768×768 共享高清图 + 4 轮变化提问",
        "expected_effect_zh": "8卡三臂实测(0错)：媒体URL路由将多轮TTFT P50砍降 -89.3%(5.05s→538ms)、QPS +97.8%；叠加纯P剪枝单卡增容+1.53 GiB(+6.1%)且全量TTFT P50/P95双优(-77.1%/-20.8%)",
        "target_tok_s_per_die": 22.0,
        "target_tpot_ms": 15.0,
        "target_m_tok_per_mw": 0.07,
        "target_apc_pct": 75.5,
    },
    "comm_tidal_elastic_4phase": {
        "dataset_spec_zh": "早晚潮汐 4 阶段实流（稳态 4P+4D → 低谷休眠 D2/D3 → 洪峰唤醒+切D → 退峰归位）",
        "expected_effect_zh": "8卡实流 557/557 零错：波谷休眠释 111.76 GiB (-297W)、唤醒 8.20s、kv_both P↔D 热切 0.316/0.285ms",
        "target_tok_s_per_die": 390.0,
        "target_tpot_ms": 30.0,
        "target_m_tok_per_mw": 3.5,
        "target_apc_pct": 94.0,
    },
    "comm_mooncake_open_agent": {
        "dataset_spec_zh": "FAST'25 Mooncake 多轮有状态 Agent（32/64 并发 × 5 轮，~7.6K 递增长窗 + Think Time）",
        "expected_effect_zh": "8卡实测 Turn2+ TTFT P95 -55.6%~-57.1%、P命中 75.6% (+40.4pp)、功耗 -955W (+65.7% M tok/MW)、0 错",
        "target_tok_s_per_die": 165.0,
        "target_tpot_ms": 20.0,
        "target_m_tok_per_mw": 0.58,
        "target_apc_pct": 75.0,
    },
    "comm_commercial_composite_v1": {
        "dataset_spec_zh": "CC-Bench v1.1 四分片综合商业基准（座舱 25% + 多模态 PNG 20% + 对话 25% + 9K 代码 30%，支持泊松开环与热切注入）",
        "expected_effect_zh": "Atlas A5 8卡 5P+3D RouteServer V6 + Priority SJF：热态 c=64 有效达标吞吐 22.32 QPS（+61.0% vs FCFS，92.8% SLA，TTFT95 875ms，983.4K tok/MW），泊松 18 QPS 87.5% SLA，0 错",
        "target_tok_s_per_die": 350.0,
        "target_tpot_ms": 15.0,
        "target_m_tok_per_mw": 1.0,
        "target_apc_pct": 65.0,
    },
    "tech_w1_24k_kv_wall": {
        "dataset_spec_zh": "24K 去重纯冷长文（0% APC，专测 HBM KV 容量天花板）",
        "expected_effect_zh": "W8A8 权重瘦身 + 领域词表校准释放 ~2.08 GB/卡权重转 KV（+8% 容量 / 并发 36→39 / +10.9% 吞吐）",
        "target_tok_s_per_die": 385.0,
        "target_tpot_ms": 60.0,
        "target_m_tok_per_mw": 2.0,
        "target_apc_pct": 0.0,
    },
    "tech_kv_both_rebind_probe": {
        "dataset_spec_zh": "持续并发流下 P↔D 原生图原子切角色与跨卡 RDMA Pull 精度探针",
        "expected_effect_zh": "热切耗时 <1ms（实测 0.296ms）、切中/切后 5/5 bit-exact、客串 D 延迟 ≤17ms、0 错",
        "target_tok_s_per_die": 280.0,
        "target_tpot_ms": 20.0,
        "target_m_tok_per_mw": 2.5,
        "target_apc_pct": 90.0,
    },
    "tech_prefill_mtp_prune": {
        "dataset_spec_zh": "40K 纯冷 Prefill 剪枝与 KV 一致性微探针",
        "expected_effect_zh": "纯 P 侧累计省 ~1.90 GB/卡、40K 冷 TTFT 降 2.4%+、KV 5/5 bit-exact",
        "target_tok_s_per_die": 180.0,
        "target_tpot_ms": 30.0,
        "target_m_tok_per_mw": 1.5,
        "target_apc_pct": 0.0,
    },
    "tech_glc_sleep_wake_audit": {
        "dataset_spec_zh": "level=1 热休眠/暖唤醒与 ACLGraph 零重编守恒审计",
        "expected_effect_zh": "单卡 3s 释 53 GiB HBM、2.68s 唤醒、graph-audit 0 重编、0 错",
        "target_tok_s_per_die": 300.0,
        "target_tpot_ms": 30.0,
        "target_m_tok_per_mw": 2.5,
        "target_apc_pct": 80.0,
    },
    "tech_reprofile_4regime": {
        "dataset_spec_zh": "四工况全长预热（16K c=1 / 1K c=16 / 4K c=64 / 1K c=128）连续 Profile-Optimize 诊断循环",
        "expected_effect_zh": "Atlas A5 Loop #2–#8 累计 E2E 设备时间稳步下降，全工况 0 错零漂移",
        "target_tok_s_per_die": 320.0,
        "target_tpot_ms": 15.0,
        "target_m_tok_per_mw": 1.2,
        "target_apc_pct": 0.0,
    },
    "tech_mme_full_2374": {
        "dataset_spec_zh": "全量 2,374 题 MME（enable_thinking=false，无人工 max_tokens 截断）",
        "expected_effect_zh": "相对 Pure Stock 零系统偏移（6 臂实测 1,861/2,374 vs 1,863/2,374，感知 1,549.01 > Stock，0 错）",
        "target_tok_s_per_die": 100.0,
        "target_tpot_ms": 20.0,
        "target_m_tok_per_mw": 0.5,
        "target_apc_pct": 0.0,
    },
    "tech_proxy_dual_ledger_aimd": {
        "dataset_spec_zh": "纯 Rust rsi-pd-router V2.15 双账本分离与 AIMD 幽灵命中驱逐回放",
        "expected_effect_zh": "phantom_hit_corrections 及时收敛、自适应 TTL 收缩、路由耗时 ≤35ns/op",
        "target_tok_s_per_die": 350.0,
        "target_tpot_ms": 25.0,
        "target_m_tok_per_mw": 3.0,
        "target_apc_pct": 95.0,
    },
    "tech_media_url_prefix_weight": {
        "dataset_spec_zh": "6 共享图 URL + 变化文本对抗流（aibrix#3914 媒体加权 vs 原始字节切块）",
        "expected_effect_zh": "16卡实测(199accfa)：TTFT P95 -41.2% (4.51→2.65s)、P50 -28.0%、QPS +32.3%、0 错",
        "target_tok_s_per_die": 240.0,
        "target_tpot_ms": 30.0,
        "target_m_tok_per_mw": 2.0,
        "target_apc_pct": 90.0,
    },
}


def default_general_traffic_workload() -> dict[str, Any]:
    """Graceful descriptor when live traffic is not bound to a registered benchmark suite."""
    return {
        "is_registered": False,
        "bench_id": "",
        "track": "live_general",
        "badge_zh": "实时在线流量",
        "title_zh": "通用在线业务流量（实时自感知）",
        "dataset_spec_zh": "自由形态线上请求 · 自动感知并发规模、前缀复用与每兆瓦能效",
        "expected_effect_zh": "当前未绑定预设基准评测集；系统按 30ms SLA 与 0 错门禁持续守护在线服务质量",
        "status": "live",
        "updated_at_s": round(time.time(), 2),
    }


def build_active_workload_payload(
    *,
    bench_id: str = "",
    custom_label: str = "",
    dataset_spec: str = "",
    expected_effect: str = "",
    status: str = "running",
    goal_profile: str = "",
    command_summary: str = "",
) -> dict[str, Any]:
    """Construct an active-workload payload from `BENCH_CATALOG` or custom traffic metadata."""
    now_s = round(time.time(), 2)
    spec = next((b for b in BENCH_CATALOG if b.bench_id == bench_id), None)
    if spec is not None:
        exp = BENCH_EXPECTED_EFFECTS.get(spec.bench_id, {})
        badge = "商务实景评测" if spec.track == "commercial" else "技术诊断探针"
        return {
            "is_registered": True,
            "bench_id": spec.bench_id,
            "track": spec.track,
            "badge_zh": badge,
            "title_zh": spec.name_zh,
            "dataset_spec_zh": dataset_spec or exp.get("dataset_spec_zh") or spec.purpose,
            "expected_effect_zh": expected_effect or exp.get("expected_effect_zh") or spec.purpose,
            "target_tok_s_per_die": exp.get("target_tok_s_per_die"),
            "target_tpot_ms": exp.get("target_tpot_ms"),
            "target_m_tok_per_mw": exp.get("target_m_tok_per_mw"),
            "target_apc_pct": exp.get("target_apc_pct"),
            "status": status,
            "goal_profile": goal_profile,
            "command_summary": command_summary,
            "updated_at_s": now_s,
        }
    if custom_label:
        return {
            "is_registered": False,
            "bench_id": bench_id or "custom_workload",
            "track": "live_custom",
            "badge_zh": "自定义压测流量",
            "title_zh": custom_label,
            "dataset_spec_zh": dataset_spec or "自定义输入数据集 · 实时追踪吞吐、延迟与能效",
            "expected_effect_zh": expected_effect or "未预设预期基线；请以实时 SLA（TPOT ≤30ms）与 0 错为准",
            "status": status,
            "goal_profile": goal_profile,
            "command_summary": command_summary,
            "updated_at_s": now_s,
        }
    return default_general_traffic_workload()


def write_active_workload(
    payload: dict[str, Any],
    *,
    state_file: Path | str | None = None,
    dashboard_url: str = "",
) -> dict[str, Any]:
    """Atomically persist active workload context (and optionally notify live dashboard)."""
    path = Path(state_file) if state_file else DEFAULT_ACTIVE_WORKLOAD_PATH
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    raw = json.dumps(payload, ensure_ascii=False, indent=2)
    tmp.write_text(raw, encoding="utf-8")
    os.replace(tmp, path)
    if dashboard_url:
        try:
            req = Request(
                f"{dashboard_url.rstrip('/')}/api/workload",
                data=raw.encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urlopen(req, timeout=1.5):
                pass
        except Exception:
            pass
    return payload


def clear_active_workload(
    *,
    state_file: Path | str | None = None,
    dashboard_url: str = "",
) -> dict[str, Any]:
    """Reset active workload back to graceful `通用在线业务流量（实时自感知）`."""
    return write_active_workload(
        default_general_traffic_workload(), state_file=state_file, dashboard_url=dashboard_url
    )


def read_active_workload(
    *,
    state_file: Path | str | None = None,
    stale_after_s: float = 3600.0,
) -> dict[str, Any]:
    """Read current active workload context, falling back cleanly if missing or stale."""
    path = Path(state_file) if state_file else DEFAULT_ACTIVE_WORKLOAD_PATH
    if not path.exists():
        return default_general_traffic_workload()
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            return default_general_traffic_workload()
        if data.get("status") == "idle":
            return default_general_traffic_workload()
        updated = float(data.get("updated_at_s", 0.0) or 0.0)
        if updated > 0 and (time.time() - updated) > stale_after_s:
            return default_general_traffic_workload()
        return data
    except Exception:
        return default_general_traffic_workload()


@contextmanager
def active_workload_scope(
    *,
    bench_id: str = "",
    custom_label: str = "",
    dataset_spec: str = "",
    expected_effect: str = "",
    goal_profile: str = "",
    command_summary: str = "",
    state_file: Path | str | None = None,
    dashboard_url: str = "",
) -> Iterator[dict[str, Any]]:
    """Context manager marking a `infer-rsi` SDK bench active while running and clearing on exit."""
    payload = build_active_workload_payload(
        bench_id=bench_id,
        custom_label=custom_label,
        dataset_spec=dataset_spec,
        expected_effect=expected_effect,
        status="running",
        goal_profile=goal_profile,
        command_summary=command_summary,
    )
    try:
        write_active_workload(payload, state_file=state_file, dashboard_url=dashboard_url)
    except Exception:
        pass
    try:
        yield payload
    finally:
        try:
            clear_active_workload(state_file=state_file, dashboard_url=dashboard_url)
        except Exception:
            pass
