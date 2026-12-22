# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Live Telemetry Collector for Customer-Facing Inference x Hardware Console.

Fuses three live data sources into one 16-die unified operational snapshot:
1. Rust `proxy_rs` `/stats` (live P/D pool roles, inflight reqs/tokens, EWMA TPOT,
   prefix affinity hit rates, elastic lifecycle counters).
2. `npu-smi info` (per-die HBM used/total MiB, power W, temperature C, AICore %).
3. Optional vLLM Prometheus `/metrics` (KV cache usage %, preemptions, APC hit ratio).
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
import re
import subprocess
import time
from typing import Any
from urllib.error import URLError
from urllib.request import urlopen

from ascend_vllm.devtools.advisor.roofline_oracle import classify_live_roofline_regime
from ascend_vllm.devtools.bench.active_workload import (
    default_general_traffic_workload,
    read_active_workload,
)
from ascend_vllm.devtools.graph_lifecycle.dcmi_telemetry import collect_dcmi_live
from ascend_vllm.devtools.graph_lifecycle.elastic_controller import _http_json
from ascend_vllm.devtools.graph_lifecycle.workspace_profile import collect_nvidia_smi_live, load_workspace_profile

_NPU_PROC_LINE_RE = re.compile(
    r"^\|\s*(\d+)\s+(\d+)\s+\|\s*(\d+)\s+\|\s*\S+\s+\|\s*(\d+)\s*\|"
)
_NPU_CARD_STAT_RE = re.compile(
    r"^\|\s*(\d+)\s+[^|]+?\|\s*(\S+)\s+\|\s*([0-9]+(?:\.[0-9]+)?|NA|-)\s+([0-9]+(?:\.[0-9]+)?|NA|-)\s+.*\|"
)
_NPU_CHIP_MEM_RE = re.compile(
    r"^\|\s*(\d+)\s+\S+\s+\|\s*[0-9A-Fa-f]{4}:[0-9A-Fa-f]{2}:[0-9A-Fa-f]{2}\.[0-9A-Fa-f]\s+\|\s*"
    r"(\d+)\s+(?:\d+\s*/\s*\d+|\d+)\s+(\d+)\s*/\s*(\d+)"
)


@dataclass
class DieTelemetry:
    die_id: int
    role: str = "IDLE"  # P | D | DRAINING | SLEEPING | IDLE
    state: str = "idle"
    host: str = ""
    port: int = 0
    slot_id: int = -1
    slot_epoch: int = 0
    hbm_used_mb: float = 0.0
    hbm_total_mb: float = 65536.0
    power_w: float = 0.0
    temp_c: float = 0.0
    aicore_pct: float = 0.0
    active_reqs: int = 0
    active_tokens: int = 0
    active_kv_tokens: int = 0
    total_reqs: int = 0
    ewma_tpot_ms: float = 0.0
    kv_usage_pct: float = 0.0
    preemptions: int = 0
    kv_both_capable: bool = False


@dataclass
class ClusterLiveSnapshot:
    timestamp_s: float
    mode: str  # live | demo | replay
    phase_label: str = "稳态运行"
    router_version: str = "v2.13"
    scheduler: str = "dual_balanced"
    active_p_dies: int = 0
    active_d_dies: int = 0
    draining_dies: int = 0
    sleeping_dies: int = 0
    freed_hbm_gib: float = 0.0
    total_qps: float = 0.0
    agg_tok_s: float = 0.0
    tok_s_per_active_die: float = 0.0
    active_users: int = 0
    tok_s_per_user: float = 0.0
    tpot_p95_ms: float = 0.0
    ttft_p95_ms: float = 0.0
    tpot_slo_ms: float = 30.0
    p_apc_hit_pct: float = 0.0
    d_apc_hit_pct: float = 0.0
    dual_ledger_enabled: bool = False
    dual_ledger_saved_pct: float = 0.0
    p_total_kv_tokens: int = 0
    p_total_compute_tokens: int = 0
    total_errors: int = 0
    rebind_ok: int = 0
    rebind_latency_ms: float = 0.0
    last_wake_s: float = 0.0
    total_power_w: float = 0.0
    dies: list[DieTelemetry] = field(default_factory=list)
    events: list[dict[str, Any]] = field(default_factory=list)
    calibration_trail: list[dict[str, Any]] = field(default_factory=list)
    roofline: dict[str, Any] = field(default_factory=dict)
    active_workload: dict[str, Any] = field(default_factory=default_general_traffic_workload)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


_NPU_EXPORTER_LINE_RE = re.compile(
    r"^(npu_chip_info_(?:hbm_used_memory|hbm_total_memory|power|temperature|utilization))"
    r"\{([^}]*)\}\s+([0-9eE.+\-]+)"
)
_PROM_LABEL_ID_RE = re.compile(r'\b(?:id|phy_id|chip_id)="(\d+)"')


def parse_npu_exporter_metrics(text: str) -> dict[int, dict[str, float]]:
    """Parse official MindCluster `npu-exporter` Prometheus `/metrics` (DCMI-backed structured API)."""
    parsed: dict[int, dict[str, float]] = {}
    field_map = {
        "npu_chip_info_hbm_used_memory": "hbm_used_mb",
        "npu_chip_info_hbm_total_memory": "hbm_total_mb",
        "npu_chip_info_power": "power_w",
        "npu_chip_info_temperature": "temp_c",
        "npu_chip_info_utilization": "aicore_pct",
    }
    for line in text.splitlines():
        if not line or line.startswith("#"):
            continue
        m = _NPU_EXPORTER_LINE_RE.match(line.strip())
        if not m:
            continue
        metric, labels, raw_val = m.group(1), m.group(2), m.group(3)
        m_id = _PROM_LABEL_ID_RE.search(labels)
        if not m_id:
            continue
        try:
            val = float(raw_val)
        except ValueError:
            continue
        die_id = int(m_id.group(1))
        entry = parsed.setdefault(
            die_id,
            {"aicore_pct": 0.0, "hbm_used_mb": 0.0, "hbm_total_mb": 65536.0, "power_w": 0.0, "temp_c": 0.0},
        )
        key = field_map[metric]
        entry[key] = max(val, 1.0) if key == "hbm_total_mb" else round(val, 2)
    return parsed


def collect_npu_exporter_live(url: str, timeout_s: float = 2.0) -> dict[int, dict[str, float]]:
    """Query official MindCluster `npu-exporter` HTTP `/metrics` endpoint (zero ASCII-table parsing)."""
    try:
        target = url if url.rstrip("/").endswith("/metrics") else f"{url.rstrip('/')}/metrics"
        with urlopen(target, timeout=timeout_s) as resp:
            return parse_npu_exporter_metrics(resp.read().decode("utf-8", errors="ignore"))
    except (URLError, TimeoutError, OSError):
        return {}


def parse_npu_smi_output(text: str) -> dict[int, dict[str, float]]:
    """Parse `npu-smi info` fallback text into per-die {hbm_used_mb, hbm_total_mb, power_w, temp_c, aicore_pct}.

    Handles all Atlas A3 dual-die layouts: (a) 26.1.3 per-chip dual-row where Chip 0 carries card Power(W) and
    Chip 1 shows `-` with its own Temp(C), (b) legacy 1-header-row-per-NPU tables, and (c) both `0 / 0` and
    single-integer Memory-Usage columns.
    """
    parsed: dict[int, dict[str, float]] = {}
    npu_power: dict[int, float] = {}
    npu_dies: dict[int, list[int]] = {}
    cur_npu: int | None = None
    cur_temp = 0.0

    for raw in text.splitlines():
        if "Process id" in raw:
            break
        m_chip = _NPU_CHIP_MEM_RE.match(raw)
        if m_chip and cur_npu is not None:
            chip_idx = int(m_chip.group(1))
            die_id = cur_npu * 2 + chip_idx if chip_idx in (0, 1) else len(parsed)
            parsed[die_id] = {
                "aicore_pct": float(m_chip.group(2)),
                "hbm_used_mb": float(m_chip.group(3)),
                "hbm_total_mb": max(float(m_chip.group(4)), 1.0),
                "power_w": 0.0,
                "temp_c": cur_temp,
            }
            dies_list = npu_dies.setdefault(cur_npu, [])
            if die_id not in dies_list:
                dies_list.append(die_id)
            continue
        m_card = _NPU_CARD_STAT_RE.match(raw)
        if m_card:
            cur_npu = int(m_card.group(1))
            raw_p, raw_t = m_card.group(3), m_card.group(4)
            if raw_p not in ("NA", "-"):
                npu_power[cur_npu] = float(raw_p)
            cur_temp = float(raw_t) if raw_t not in ("NA", "-") else 0.0
            continue

    for npu_id, die_ids in npu_dies.items():
        pwr = npu_power.get(npu_id, 0.0)
        if pwr > 0.0 and die_ids:
            per_die = round(pwr / len(die_ids), 1)
            for did in die_ids:
                parsed[did]["power_w"] = per_die
    return parsed


def collect_npu_smi_live(cmd: str = "npu-smi info", timeout_s: float = 4.0) -> dict[int, dict[str, float]]:
    """Run local `npu-smi info` command safely; returns empty dict on host without NPU."""
    try:
        out = subprocess.check_output(cmd.split(), stderr=subprocess.DEVNULL, timeout=timeout_s).decode(
            "utf-8", errors="ignore"
        )
        return parse_npu_smi_output(out)
    except Exception:
        return {}


def parse_prometheus_worker_metrics(text: str) -> dict[str, float]:
    """Extract KV usage %, preemptions, APC hit %, throughput counters, and TPOT/TTFT from vLLM `/metrics`."""
    vals: dict[str, float] = {}
    hits = queries = 0.0
    gen_tok = req_ok = 0.0
    tpot_sum = tpot_cnt = 0.0
    ttft_sum = ttft_cnt = 0.0
    for line in text.splitlines():
        if not line or line.startswith("#"):
            continue
        parts = line.split()
        if len(parts) < 2:
            continue
        key, raw_v = parts[0], parts[-1]
        try:
            v = float(raw_v)
        except ValueError:
            continue
        if "kv_cache_usage_perc" in key or "gpu_cache_usage_perc" in key:
            vals["kv_usage_pct"] = round(v * 100.0, 2)
        elif "num_preemptions_total" in key:
            vals["preemptions"] = vals.get("preemptions", 0.0) + v
        elif "prefix_cache_hits_total" in key:
            hits += v
        elif "prefix_cache_queries_total" in key:
            queries += v
        elif "generation_tokens_total" in key:
            gen_tok += v
        elif "request_success_total" in key:
            req_ok += v
        elif "time_per_output_token_seconds_sum" in key:
            tpot_sum += v
        elif "time_per_output_token_seconds_count" in key:
            tpot_cnt += v
        elif "time_to_first_token_seconds_sum" in key:
            ttft_sum += v
        elif "time_to_first_token_seconds_count" in key:
            ttft_cnt += v
    if queries > 0:
        vals["apc_hit_pct"] = round((hits / queries) * 100.0, 2)
    if gen_tok > 0:
        vals["gen_tokens_total"] = gen_tok
    if req_ok > 0:
        vals["req_success_total"] = req_ok
    if tpot_cnt > 0:
        vals["tpot_sum_s"] = tpot_sum
        vals["tpot_count"] = tpot_cnt
        vals["prom_tpot_ms"] = round(1000.0 * tpot_sum / tpot_cnt, 2)
    if ttft_cnt > 0:
        vals["ttft_sum_s"] = ttft_sum
        vals["ttft_count"] = ttft_cnt
        vals["prom_ttft_ms"] = round(1000.0 * ttft_sum / ttft_cnt, 2)
    return vals


# Rolling counter cache keyed by router_url: (ts, gen_tokens, total_reqs, tpot_sum_s, tpot_cnt, ttft_sum_s, ttft_cnt)
_LIVE_RATE_STATE: dict[str, tuple[float, float, float, float, float, float, float]] = {}


def _fetch_worker_metrics(host: str, port: int, timeout_s: float = 0.8) -> dict[str, float]:
    try:
        with urlopen(f"http://{host}:{port}/metrics", timeout=timeout_s) as resp:
            return parse_prometheus_worker_metrics(resp.read().decode("utf-8", errors="ignore"))
    except (URLError, TimeoutError, OSError):
        return {}


def _fetch_all_worker_metrics(targets: dict[int, tuple[str, int]]) -> dict[int, dict[str, float]]:
    """Poll all active worker `/metrics` endpoints in parallel so `/api/snapshot` stays <100ms."""
    if not targets:
        return {}
    out: dict[int, dict[str, float]] = {}
    with ThreadPoolExecutor(max_workers=min(16, len(targets))) as ex:
        futs = {did: ex.submit(_fetch_worker_metrics, h, p) for did, (h, p) in targets.items()}
        for did, fut in futs.items():
            try:
                out[did] = fut.result(timeout=1.2)
            except Exception:
                out[did] = {}
    return out


_PORT_DIE_CACHE: dict[str, dict[tuple[str, int], int]] = {}


def _assign_physical_die_slots(
    router_url: str,
    prefillers: list[dict[str, Any]],
    decoders: list[dict[str, Any]],
    total_dies: int,
    port_to_die: dict[int, int] | None = None,
) -> dict[int, tuple[str, dict[str, Any]]]:
    """Map router P/D entries onto stable physical die IDs so kv_both rebinds flip in-place."""
    entries: list[tuple[str, dict[str, Any]]] = [("P", e) for e in prefillers] + [("D", e) for e in decoders]
    if not entries:
        return {}
    cache = _PORT_DIE_CACHE.setdefault(router_url.rstrip("/"), {})
    ports = sorted({int(e.get("port", 0)) for _, e in entries if int(e.get("port", 0)) > 0})
    inferred: dict[int, int] = dict(port_to_die or {})
    if not inferred and len(ports) >= 2:
        diffs = [b - a for a, b in zip(ports, ports[1:]) if b > a]
        stride = min(diffs) if diffs else 0
        if stride > 0 and all((p - ports[0]) % stride == 0 for p in ports):
            max_idx = (ports[-1] - ports[0]) // stride
            if max_idx < total_dies:
                for p in ports:
                    inferred[p] = (p - ports[0]) // stride

    slot_map: dict[int, tuple[str, dict[str, Any]]] = {}
    used: set[int] = set()
    pending: list[tuple[str, dict[str, Any]]] = []
    for role, ent in entries:
        key = (str(ent.get("host", "")), int(ent.get("port", 0)))
        port = key[1]
        did = cache.get(key)
        if did is None and port in inferred:
            did = inferred[port]
        if did is not None and 0 <= did < total_dies and did not in used:
            slot_map[did] = (role, ent)
            used.add(did)
            if port > 0:
                cache[key] = did
        else:
            pending.append((role, ent))

    for role, ent in pending:
        did = next((i for i in range(total_dies) if i not in used), None)
        if did is None:
            break
        slot_map[did] = (role, ent)
        used.add(did)
        key = (str(ent.get("host", "")), int(ent.get("port", 0)))
        if key[1] > 0:
            cache[key] = did
    return slot_map


def collect_cluster_snapshot(
    router_url: str,
    *,
    total_dies: int = 16,
    tpot_slo_ms: float = 30.0,
    npu_smi_cmd: str = "npu-smi info",
    npu_exporter_url: str | None = None,
    prefer_dcmi: bool = True,
    poll_worker_metrics: bool = True,
    events: list[dict[str, Any]] | None = None,
    phase_label: str = "实时在线采集",
    total_errors: int = 0,
    last_wake_s: float = 0.0,
    rebind_latency_ms: float = 0.0,
    port_to_die: dict[int, int] | None = None,
) -> ClusterLiveSnapshot:
    """Poll live `proxy_rs` `/stats`, 3-tier hardware telemetry (npu-exporter -> libdcmi.so -> npu-smi), and `/metrics`."""
    now_s = time.time()
    code, stats = _http_json("GET", f"{router_url.rstrip('/')}/stats", timeout_s=3.0)
    if code != 200 or not isinstance(stats, dict):
        stats = {}
    profile = load_workspace_profile()
    vendor = str(profile.get("accelerator_vendor", "ascend")).lower()
    npu_map = collect_npu_exporter_live(npu_exporter_url) if npu_exporter_url else {}
    if not npu_map and vendor == "nvidia":
        npu_map = collect_nvidia_smi_live()
    if not npu_map and prefer_dcmi:
        npu_map = collect_dcmi_live()
    if not npu_map and npu_smi_cmd:
        npu_map = collect_npu_smi_live(npu_smi_cmd)
    if not npu_map and vendor != "nvidia":
        npu_map = collect_nvidia_smi_live()

    prefillers = list(stats.get("prefillers") or [])
    decoders = list(stats.get("decoders") or [])
    elastic = stats.get("elastic_lifecycle") or {}

    slot_map = _assign_physical_die_slots(
        router_url, prefillers, decoders, total_dies, port_to_die=port_to_die,
    )

    dies: list[DieTelemetry] = []
    tpots: list[float] = []
    prom_tpots: list[float] = []
    prom_ttfts: list[float] = []
    p_apcs: list[float] = []
    d_apcs: list[float] = []
    active_p = active_d = draining = sleeping = 0
    freed_mb = 0.0
    total_power = 0.0
    tot_gen_tokens = 0.0
    tot_prom_reqs = 0.0
    tot_tpot_sum = 0.0
    tot_tpot_cnt = 0.0
    tot_ttft_sum = 0.0
    tot_ttft_cnt = 0.0

    worker_targets: dict[int, tuple[str, int]] = {}
    if poll_worker_metrics:
        for die_id, (_pr, ent) in slot_map.items():
            h = str(ent.get("host", ""))
            p = int(ent.get("port", 0))
            if h and p:
                worker_targets[die_id] = (h, p)
    worker_metrics_map = _fetch_all_worker_metrics(worker_targets)

    for die_id in range(total_dies):
        hw = npu_map.get(die_id, {})
        hbm_used = float(hw.get("hbm_used_mb", 0.0))
        hbm_total = float(hw.get("hbm_total_mb", 65536.0))
        pwr = float(hw.get("power_w", 0.0))
        temp_c = float(hw.get("temp_c", 0.0))
        aicore = float(hw.get("aicore_pct", 0.0))
        total_power += pwr

        if die_id in slot_map:
            pool_role, ent = slot_map[die_id]
            st_str = str(ent.get("state", "live")).lower()
            host = str(ent.get("host", ""))
            port = int(ent.get("port", 0))
            wm = worker_metrics_map.get(die_id, {})
            tpot = float(ent.get("ewma_tpot_ms", 0.0))
            if st_str == "draining":
                role = "DRAINING"
                draining += 1
            elif hbm_used > 0 and hbm_used < 12000.0 and int(ent.get("active_reqs", 0)) == 0:
                role = "SLEEPING"
                sleeping += 1
                freed_mb += max(0.0, 58000.0 - hbm_used)
            else:
                role = pool_role
                if pool_role == "P":
                    active_p += 1
                else:
                    active_d += 1
            if pool_role == "D" and tpot > 0:
                tpots.append(tpot)
            if pool_role == "D":
                tot_gen_tokens += float(wm.get("gen_tokens_total", 0.0))
                tot_prom_reqs += float(wm.get("req_success_total", 0.0))
                tot_tpot_sum += float(wm.get("tpot_sum_s", 0.0))
                tot_tpot_cnt += float(wm.get("tpot_count", 0.0))
                if "prom_tpot_ms" in wm:
                    prom_tpots.append(float(wm["prom_tpot_ms"]))
            if "ttft_count" in wm:
                tot_ttft_sum += float(wm.get("ttft_sum_s", 0.0))
                tot_ttft_cnt += float(wm.get("ttft_count", 0.0))
            if "prom_ttft_ms" in wm:
                prom_ttfts.append(float(wm["prom_ttft_ms"]))
            if "apc_hit_pct" in wm:
                (p_apcs if pool_role == "P" else d_apcs).append(wm["apc_hit_pct"])
            dies.append(
                DieTelemetry(
                    die_id=die_id,
                    role=role,
                    state=st_str,
                    host=host,
                    port=port,
                    slot_id=int(ent.get("slot_id", die_id)),
                    slot_epoch=int(ent.get("slot_epoch", 0)),
                    hbm_used_mb=hbm_used,
                    hbm_total_mb=hbm_total,
                    power_w=pwr,
                    temp_c=temp_c,
                    aicore_pct=aicore,
                    active_reqs=int(ent.get("active_reqs", 0)),
                    active_tokens=int(ent.get("active_tokens", 0)),
                    active_kv_tokens=int(ent.get("active_kv_tokens", 0)),
                    total_reqs=int(ent.get("total_reqs", 0)),
                    ewma_tpot_ms=round(tpot, 2),
                    kv_usage_pct=float(wm.get("kv_usage_pct", 0.0)),
                    preemptions=int(wm.get("preemptions", 0)),
                )
            )
        else:
            is_sleep = hbm_used > 500.0 and hbm_used < 12000.0
            role = "SLEEPING" if is_sleep else "IDLE"
            if is_sleep:
                sleeping += 1
                freed_mb += max(0.0, 58000.0 - hbm_used)
            dies.append(
                DieTelemetry(
                    die_id=die_id,
                    role=role,
                    state="sleeping" if is_sleep else "idle",
                    hbm_used_mb=hbm_used,
                    hbm_total_mb=hbm_total,
                    power_w=pwr,
                    temp_c=temp_c,
                    aicore_pct=aicore,
                )
            )

    tpot_p95 = round(sorted(tpots)[int(0.95 * (len(tpots) - 1))], 2) if tpots else 0.0
    ttft_p95 = round(sorted(prom_ttfts)[int(0.95 * (len(prom_ttfts) - 1))], 1) if prom_ttfts else 0.0
    rkey = router_url.rstrip("/")
    router_reqs = float(sum(d.total_reqs for d in dies if d.role == "D") or sum(d.total_reqs for d in dies))
    cur_reqs = tot_prom_reqs if tot_prom_reqs > 0 else router_reqs
    agg_tok_s = 0.0
    total_qps = 0.0
    prev = _LIVE_RATE_STATE.get(rkey)
    if prev is not None and (now_s - prev[0]) >= 0.2:
        dt = now_s - prev[0]
        if tot_gen_tokens >= prev[1] and tot_gen_tokens > 0:
            agg_tok_s = round((tot_gen_tokens - prev[1]) / dt, 1)
        if cur_reqs >= prev[2] and cur_reqs > 0:
            total_qps = round((cur_reqs - prev[2]) / dt, 2)
        if tpot_p95 <= 0.0 and tot_tpot_cnt > prev[4]:
            tpot_p95 = round(1000.0 * max(0.0, tot_tpot_sum - prev[3]) / (tot_tpot_cnt - prev[4]), 2)
        if tot_ttft_cnt > prev[6]:
            ttft_p95 = round(1000.0 * max(0.0, tot_ttft_sum - prev[5]) / (tot_ttft_cnt - prev[6]), 1)
    _LIVE_RATE_STATE[rkey] = (now_s, tot_gen_tokens, cur_reqs, tot_tpot_sum, tot_tpot_cnt, tot_ttft_sum, tot_ttft_cnt)
    if tpot_p95 <= 0.0 and prom_tpots:
        tpot_p95 = round(sorted(prom_tpots)[int(0.95 * (len(prom_tpots) - 1))], 2)
    active_users = sum(d.active_reqs for d in dies if d.role == "D") or sum(d.active_reqs for d in dies)
    tok_s_per_user = round(1000.0 / tpot_p95, 1) if tpot_p95 > 0 else 0.0
    if agg_tok_s <= 0.0 and active_users > 0 and tok_s_per_user > 0.0:
        agg_tok_s = round(active_users * tok_s_per_user, 1)
    active_total = max(active_p + active_d, 1)
    tok_s_per_active_die = round(agg_tok_s / active_total, 2) if agg_tok_s > 0 else 0.0
    p_hits = float(stats.get("p_affinity_hits", 0))
    p_ovf = float(stats.get("p_affinity_overflows", 0))
    d_hits = float(stats.get("d_affinity_hits", 0))
    d_ovf = float(stats.get("d_affinity_overflows", 0))
    p_apc = round(sum(p_apcs) / len(p_apcs), 1) if p_apcs else (round(100.0 * p_hits / max(p_hits + p_ovf, 1.0), 1) if p_hits else 0.0)
    d_apc = round(sum(d_apcs) / len(d_apcs), 1) if d_apcs else (round(100.0 * d_hits / max(d_hits + d_ovf, 1.0), 1) if d_hits else 0.0)

    dl = stats.get("p_dual_ledger") or {}
    dl_enabled = bool(dl.get("enabled", False))
    dl_est_tot = float(dl.get("est_total_tokens", 0))
    dl_est_hit = float(dl.get("est_matched_tokens", 0))
    dl_eng_tot = float(dl.get("engine_prompt_tokens", 0))
    dl_eng_hit = float(dl.get("engine_cached_tokens", 0))
    dl_saved_pct = (
        round(100.0 * dl_eng_hit / dl_eng_tot, 1)
        if dl_eng_tot > 0
        else (round(100.0 * dl_est_hit / dl_est_tot, 1) if dl_est_tot > 0 else 0.0)
    )
    p_tot_kv = sum(d.active_kv_tokens for d in dies if d.role == "P")
    p_tot_cmp = sum(d.active_tokens for d in dies if d.role == "P")
    d_live_dies = [d for d in dies if d.role == "D"]
    avg_d_reqs = (sum(d.active_reqs for d in d_live_dies) / len(d_live_dies)) if d_live_dies else 1.0
    max_d_kv_pct = max((d.kv_usage_pct for d in d_live_dies), default=0.0)
    avg_p_cmp = (p_tot_cmp / max(active_p, 1)) if active_p else 2048.0
    roofline = classify_live_roofline_regime(
        active_d_reqs_per_die=avg_d_reqs,
        tpot_ms=tpot_p95 or 15.0,
        kv_usage_pct=max_d_kv_pct,
        p_active_compute_tokens_per_die=avg_p_cmp,
    )

    return ClusterLiveSnapshot(
        timestamp_s=round(now_s, 2),
        mode="live",
        phase_label=phase_label,
        router_version=str(stats.get("router_version", "v2.13")),
        scheduler=str(stats.get("scheduler", "dual_balanced")),
        active_p_dies=active_p,
        active_d_dies=active_d,
        draining_dies=draining,
        sleeping_dies=sleeping,
        freed_hbm_gib=round(freed_mb / 1024.0, 1),
        total_qps=total_qps,
        agg_tok_s=agg_tok_s,
        tok_s_per_active_die=tok_s_per_active_die,
        active_users=active_users,
        tok_s_per_user=tok_s_per_user,
        tpot_p95_ms=tpot_p95,
        ttft_p95_ms=ttft_p95,
        tpot_slo_ms=tpot_slo_ms,
        p_apc_hit_pct=p_apc,
        d_apc_hit_pct=d_apc,
        dual_ledger_enabled=dl_enabled,
        dual_ledger_saved_pct=dl_saved_pct,
        p_total_kv_tokens=p_tot_kv,
        p_total_compute_tokens=p_tot_cmp,
        total_errors=total_errors,
        rebind_ok=int(elastic.get("rebind_ok", 0)),
        rebind_latency_ms=rebind_latency_ms,
        last_wake_s=last_wake_s,
        total_power_w=round(total_power, 1),
        dies=dies,
        events=list(events or []),
        roofline=roofline,
        active_workload=read_active_workload(),
    )
