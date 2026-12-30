# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Customer-Facing Live Operations & Elasticity Console (`infer-rsi elastic dashboard`).

Zero-CDN, Retina-crisp inline-SVG live monitoring & elasticity console with a
clean **Business Showcase (default)** vs **Engineering Diagnostics** view toggle:
  - Business View: uncluttered executive KPIs aligned with Beyond InferenceX
    (`Max Users @ tok/s/user`, `M tok/MW` & `J/tok`, `TPOT/TTFT`, `P/D APC`,
    `Freed HBM GiB`, `0 Error`), 16-die fleet grid, inline-SVG trend chart, and
    auto-hiding calibration/event cards (never shows empty boxes or CLI prompts).
  - Engineering View: reveals inline-SVG Roofline diagnostic radar (`OI` vs `I*`),
    Prefill-vs-Decode pool wattage split, and per-die KV/compute dual-ledger details.
"""
from __future__ import annotations

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
from typing import Any

from infer_rsi.bench.active_workload import write_active_workload
from infer_rsi.graph_lifecycle.console_overview_data import (
    build_console_overview_payload,
)
from infer_rsi.graph_lifecycle.for_docs_exporter import _JS_EXPORTER
from infer_rsi.graph_lifecycle.for_docs_parser import parse_for_docs
from infer_rsi.graph_lifecycle.live_demo_dashboard_tabs import (
    _TAB2_HTML,
    _TAB3_HTML,
    _TABS_CSS,
    _TABS_JS,
)
from infer_rsi.graph_lifecycle.live_demo_telemetry import (
    collect_cluster_snapshot,
)
from infer_rsi.graph_lifecycle.tidal_elastic_bench import (
    build_demo_tidal_report,
)

_HTML_PART1 = """<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>云推理服务 × 昇腾算力池 · 实时监控与弹性演示台</title>
<style>
:root{
  --bg:#090f1e;--panel:#10192d;--panel2:#15223b;--line:#223354;
  --ink:#f8fafc;--muted:#94a3b8;--dim:#64748b;
  --p:#10b981;--p-bg:rgba(16,185,129,.13);--p-bd:rgba(16,185,129,.42);
  --d:#38bdf8;--d-bg:rgba(56,189,248,.13);--d-bd:rgba(56,189,248,.42);
  --slp:#a78bfa;--slp-bg:rgba(167,139,250,.14);--slp-bd:rgba(167,139,250,.50);
  --drn:#f59e0b;--drn-bg:rgba(245,158,11,.14);--drn-bd:rgba(245,158,11,.48);
  --err:#fb7185;--ok:#34d399;--gold:#fbbf24;
  --font:-apple-system,BlinkMacSystemFont,"SF Pro Display","Segoe UI","PingFang SC","Hiragino Sans GB",sans-serif;
  --mono:ui-monospace,"SF Mono",Menlo,Monaco,Consolas,monospace;
}
*{box-sizing:border-box}
body{margin:0;padding:18px 22px 28px;background:var(--bg);color:var(--ink);font-family:var(--font);-webkit-font-smoothing:antialiased}
.wrap{max-width:1520px;margin:0 auto}
.topbar{display:flex;flex-wrap:wrap;gap:12px;align-items:center;justify-content:space-between;
  background:var(--panel);border:1px solid var(--line);border-radius:14px;padding:13px 18px;margin-bottom:12px}
.brand h1{margin:0;font-size:18.5px;font-weight:700;letter-spacing:-.02em;display:flex;align-items:center;gap:10px}
.brand .sub{margin:4px 0 0;font-size:12.5px;color:var(--muted)}
.live-dot{width:9px;height:9px;border-radius:50%;background:var(--ok);box-shadow:0 0 10px var(--ok);display:inline-block;animation:pulse 2s infinite}
@keyframes pulse{0%,100%{opacity:1;transform:scale(1)}50%{opacity:.5;transform:scale(.88)}}
.ctrl{display:flex;flex-wrap:wrap;gap:8px;align-items:center}
.seg{display:inline-flex;background:#0a1122;border:1px solid var(--line);border-radius:10px;padding:3px;gap:3px}
.seg button{border:0;background:transparent;color:var(--muted);padding:5px 11px;border-radius:7px;font-size:12px;font-weight:600;cursor:pointer;font-family:var(--font);transition:.15s}
.seg button.active{background:#2563eb;color:#fff;box-shadow:0 1px 6px rgba(37,99,235,.4)}
.btn{border:1px solid var(--line);background:var(--panel2);color:var(--ink);border-radius:9px;
  padding:6px 11px;font-size:12px;font-weight:600;cursor:pointer;font-family:var(--font);transition:.15s}
.btn:hover{border-color:#60a5fa;background:#1d2e4f}
.btn.active{background:#2563eb;border-color:#3b82f6;color:#fff}
.pill-tag{padding:4px 10px;border-radius:999px;font-size:12px;font-weight:600;border:1px solid var(--line);background:var(--panel2);font-variant-numeric:tabular-nums}
.phase-banner{background:linear-gradient(90deg,rgba(37,99,235,.20),rgba(16,185,129,.10));
  border:1px solid rgba(96,165,250,.36);border-radius:11px;padding:9px 14px;margin-bottom:12px;
  display:flex;flex-wrap:wrap;justify-content:space-between;align-items:center;gap:8px;font-size:13px;font-weight:600}
.kpi-row{display:grid;grid-template-columns:repeat(6,minmax(0,1fr));gap:11px;margin-bottom:14px}
@media(max-width:1240px){.kpi-row{grid-template-columns:repeat(3,minmax(0,1fr))}}
.kpi{background:var(--panel);border:1px solid var(--line);border-radius:12px;padding:12px 14px}
.kpi .lbl{font-size:11.5px;color:var(--muted);font-weight:600}
.kpi .val{font-size:21px;font-weight:800;margin:5px 0 3px;letter-spacing:-.03em;font-variant-numeric:tabular-nums;line-height:1.15}
.kpi .hint{font-size:11.5px;color:var(--dim);line-height:1.35}
.kpi.hl-slp{border-color:var(--slp-bd);background:linear-gradient(180deg,var(--slp-bg),var(--panel))}
.kpi.hl-ok{border-color:var(--p-bd)}
.kpi.hl-eff{border-color:rgba(251,191,36,.42);background:linear-gradient(180deg,rgba(251,191,36,.10),var(--panel))}
.main-grid{display:grid;grid-template-columns:1.52fr 1fr;gap:14px}
@media(max-width:1180px){.main-grid{grid-template-columns:1fr}}
.box{background:var(--panel);border:1px solid var(--line);border-radius:14px;padding:14px 16px}
.box-head{display:flex;flex-wrap:wrap;gap:8px;align-items:center;justify-content:space-between;margin-bottom:11px}
.box-title{font-size:14px;font-weight:700;letter-spacing:-.01em}
.legend{display:flex;flex-wrap:wrap;gap:8px;font-size:11.5px;color:var(--muted)}
.lg{display:inline-flex;align-items:center;gap:5px}
.sw{width:8px;height:8px;border-radius:2.5px;display:inline-block}
.die-grid{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:10px}
@media(max-width:760px){.die-grid{grid-template-columns:repeat(2,minmax(0,1fr))}}
.die{background:var(--panel2);border:1px solid var(--line);border-radius:11px;padding:10px 11px;transition:border-color .25s,background .25s}
.die.P{border-color:var(--p-bd)}
.die.D{border-color:var(--d-bd)}
.die.SLEEPING{border-color:var(--slp-bd);background:linear-gradient(180deg,var(--slp-bg),var(--panel2))}
.die.DRAINING{border-color:var(--drn-bd);background:linear-gradient(180deg,var(--drn-bg),var(--panel2))}
.die-top{display:flex;align-items:center;justify-content:space-between;margin-bottom:7px}
.die-id{font-size:12.5px;font-weight:700}
.badge{padding:2px 7px;border-radius:999px;font-size:10.5px;font-weight:700}
.b-P{background:var(--p-bg);color:var(--p);border:1px solid var(--p-bd)}
.b-D{background:var(--d-bg);color:var(--d);border:1px solid var(--d-bd)}
.b-SLEEPING{background:var(--slp-bg);color:var(--slp);border:1px solid var(--slp-bd)}
.b-DRAINING{background:var(--drn-bg);color:var(--drn);border:1px solid var(--drn-bd)}
.b-IDLE{background:rgba(148,163,184,.14);color:var(--muted);border:1px solid var(--line)}
.kvboth-tag{font-size:10px;padding:1px 5px;border-radius:5px;background:rgba(250,204,21,.14);color:#fde047;border:1px solid rgba(250,204,21,.35);margin-left:4px}
.bar-lbl{display:flex;justify-content:space-between;font-size:11px;color:var(--muted);margin-bottom:3px;font-variant-numeric:tabular-nums}
.bar{height:6px;background:#0a1020;border-radius:999px;overflow:hidden;margin-bottom:7px}
.bar-fill{height:100%;border-radius:999px;transition:width .4s ease}
.die-meta{display:grid;grid-template-columns:1fr 1fr;gap:3px 8px;font-size:11px;color:var(--muted);font-variant-numeric:tabular-nums}
.die-meta b{color:var(--ink);font-weight:600}
.side-stack{display:flex;flex-direction:column;gap:14px}
.svg-wrap{position:relative;width:100%;background:#0a1122;border:1px solid var(--line);border-radius:10px;overflow:hidden}
.svg-wrap svg{width:100%;height:auto;display:block;font-family:var(--font)}
.svg-tip{position:absolute;pointer-events:none;display:none;background:rgba(15,23,42,.95);border:1px solid #3b82f6;
  color:#f8fafc;padding:6px 9px;border-radius:8px;font-size:11.5px;line-height:1.4;white-space:nowrap;z-index:10;box-shadow:0 4px 16px rgba(0,0,0,.45)}
.ev-list{display:flex;flex-direction:column;gap:8px;max-height:250px;overflow-y:auto}
.ev{background:var(--panel2);border-left:3px solid var(--d);border-radius:8px;padding:8px 10px;font-size:12px;line-height:1.45}
.ev.slp{border-left-color:var(--slp)}
.ev.ok{border-left-color:var(--p)}
.ev .ev-top{display:flex;justify-content:space-between;color:var(--muted);font-size:11px;margin-bottom:3px;font-weight:600}
.tech-only{display:none}
body.view-tech .tech-only{display:block}
body.mode-docs #nt-live,body.mode-docs #tab-live,body.mode-docs #live-dot,body.mode-docs #mode-pill,body.mode-docs #topo-pill,body.mode-docs #ts-pill{display:none!important}
body.mode-ops #nt-overview,body.mode-ops #nt-docs,body.mode-ops #nt-rd,body.mode-ops #tab-overview,body.mode-ops #tab-docs,body.mode-ops #tab-rd,body.mode-ops .nav-tabs{display:none!important}
__TABS_CSS__
</style>
</head>
"""

_HTML_PART2 = """<body>
<div class="wrap">
  <div class="topbar">
    <div class="brand">
      <h1><span class="live-dot" id="live-dot"></span><span id="brand-title">云推理服务 × 昇腾算力池 · 实时监控与弹性演示台</span></h1>
      <div class="sub" id="sub-line">双层联动视图：上层 SLA 与每兆瓦能效产出 × 底层加速卡显存 / 角色 / 功耗实况 · <strong style="color:#fbbf24">控制台持续迭代开发中，页面尚待完善</strong></div>
    </div>
    <div class="ctrl" id="ctrl-bar">
      <div class="seg" role="tablist" aria-label="视图模式">
        <button id="v-biz" class="active" onclick="setView('biz')">商务演示</button>
        <button id="v-tech" onclick="setView('tech')">工程诊断</button>
      </div>
      <span class="pill-tag" id="mode-pill">MODE</span>
      <span class="pill-tag" id="topo-pill">8P + 8D</span>
      <span class="pill-tag" id="ts-pill">--:--:--</span>
    </div>
  </div>
  <div class="nav-tabs" role="tablist" aria-label="平台导航">
    <button id="nt-live" class="active" onclick="switchTab('live')">实时监控与弹性</button>
    <button id="nt-overview" onclick="switchTab('overview')">能力全景 · Beyond InferenceX</button>
    <button id="nt-docs" onclick="switchTab('docs')">用户手册与数据集白皮书</button>
    <button id="nt-rd" class="tech-only" onclick="switchTab('rd')">研发路线与上游情报</button>
  </div>
  <div class="tab-pane active" id="tab-live">
  <div class="wl-bar" id="wl-bar"></div>
  <div class="phase-banner">
    <span id="phase-text">加载中...</span>
    <div class="ctrl" id="demo-btns" style="display:none">
      <button class="btn" id="btn-play" onclick="togglePlay()">暂停演练</button>
      <button class="btn phase-btn" data-p="0" onclick="jumpPhase(0)">1·稳态</button>
      <button class="btn phase-btn" data-p="1" onclick="jumpPhase(1)">2·低谷休眠</button>
      <button class="btn phase-btn" data-p="2" onclick="jumpPhase(2)">3·洪峰唤醒+切D</button>
      <button class="btn phase-btn" data-p="3" onclick="jumpPhase(3)">4·退峰归位</button>
    </div>
  </div>
  <div class="kpi-row" id="kpi-row"></div>
  <div class="main-grid">
    <div class="box">
      <div class="box-head">
        <span class="box-title" id="pool-title">底层算力池实时实况（加速卡实例状态与显存/功耗）</span>
        <div class="legend">
          <span class="lg"><span class="sw" style="background:var(--p)"></span>Prefill (P)</span>
          <span class="lg"><span class="sw" style="background:var(--d)"></span>Decode (D)</span>
          <span class="lg"><span class="sw" style="background:var(--slp)"></span>休眠 · 53 GiB 已归还</span>
          <span class="lg"><span class="sw" style="background:var(--drn)"></span>温和排空</span>
          <span class="lg"><span class="sw" style="background:#fde047"></span>kv_both 机动卡</span>
        </div>
      </div>
      <div class="die-grid" id="die-grid"></div>
    </div>
    <div class="side-stack">
      <div class="box">
        <div class="box-head">
          <span class="box-title">推理服务实时趋势（集群吞吐 tok/s × TPOT vs 30ms SLA）</span>
          <span class="legend"><span class="lg"><span class="sw" style="background:#38bdf8"></span>吞吐</span>
          <span class="lg"><span class="sw" style="background:#34d399"></span>TPOT</span>
          <span class="lg"><span class="sw" style="background:#fb7185"></span>SLA 30ms</span></span>
        </div>
        <div class="svg-wrap" id="trend-wrap">
          <svg id="trend-svg" viewBox="0 0 600 220" preserveAspectRatio="xMidYMid meet"></svg>
          <div class="svg-tip" id="trend-tip"></div>
        </div>
      </div>
      <div class="box tech-only" id="rf-box">
        <div class="box-head">
          <span class="box-title">实时屋顶线诊断仪（Roofline：斜屋顶带宽 vs 平屋顶算力 vs KV 墙）</span>
          <span class="pill-tag" id="rf-badge">--</span>
        </div>
        <div class="svg-wrap" id="rf-wrap">
          <svg id="rf-svg" viewBox="0 0 600 175" preserveAspectRatio="xMidYMid meet"></svg>
        </div>
        <div class="sub" id="rf-advice" style="margin-top:8px;color:#cbd5e1;font-size:12px">实时计算算术强度 OI 与硬件拐点 I*...</div>
      </div>
      <div class="box" id="cal-box" style="display:none">
        <div class="box-head">
          <span class="box-title">自动优化引擎：先验推算 → 线上流量自校准演进</span>
          <span class="legend" id="cal-meta">SDK 一体化托管 · 零人工干预</span>
        </div>
        <div class="ev-list" id="cal-list"></div>
      </div>
      <div class="box" id="ev-box" style="display:none">
        <div class="box-head">
          <span class="box-title">弹性生命周期与零中断切换事件流</span>
          <span class="legend" id="rebind-meta">0 报错 · 0 断流</span>
        </div>
        <div class="ev-list" id="ev-list"></div>
      </div>
    </div>
  </div>
  </div>
__TAB2_HTML__
__TAB3_HTML__
</div>
"""

_HTML_PART3 = """<script src="for_docs_data.js" onerror="void 0"></script>
<script src="for_docs_exporter.js" onerror="void 0"></script>
<script>
const BOOT = __BOOTSTRAP_JSON__;
let frames = BOOT.timeline || [];
let curIdx = 0;
let playing = true;
let viewMode = 'biz';
let historyPts = [];
let lastSnap = null;
let pollTimer = null;
let pollInFlight = false;
let demoPhaseTick = 0;

function esc(v){
  return String(v == null ? '' : v).replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;');
}
function fmtTime(ts){
  const d = new Date((ts || Date.now()/1000) * 1000);
  return d.toTimeString().slice(0,8);
}
function setView(m){
  viewMode = m === 'tech' ? 'tech' : 'biz';
  document.body.classList.toggle('view-tech', viewMode === 'tech');
  document.getElementById('v-biz').classList.toggle('active', viewMode === 'biz');
  document.getElementById('v-tech').classList.toggle('active', viewMode === 'tech');
  if(viewMode === 'biz' && activeTab === 'rd'){ switchTab('live'); }
  if(lastSnap){ render(lastSnap, false); }
  if(activeTab !== 'live'){ renderOverview(); }
}
function roleLabel(r){
  if(r==='P') return 'Prefill';
  if(r==='D') return 'Decode';
  if(r==='SLEEPING') return '休眠·归还显存';
  if(r==='DRAINING') return '温和排空';
  return '空闲';
}
function hbmColor(r, pct){
  if(r==='SLEEPING') return '#a78bfa';
  if(r==='DRAINING') return '#f59e0b';
  if(pct > 92) return '#fb7185';
  return r==='P' ? '#10b981' : '#38bdf8';
}
function render(s, pushHist){
  if(pushHist === undefined) pushHist = true;
  lastSnap = s;
  const dies = s.dies || [];
  const pW = Math.round(dies.filter(d => d.role==='P').reduce((a,d)=>a+(d.power_w||0), 0));
  const dW = Math.round(dies.filter(d => d.role==='D').reduce((a,d)=>a+(d.power_w||0), 0));
  const totW = Math.max(s.total_power_w || (pW + dW), 0);
  const mTokPerMW = (totW > 0 && s.agg_tok_s > 0) ? (s.agg_tok_s / totW) : 0;
  const jPerTok = (totW > 0 && s.agg_tok_s > 0) ? (totW / s.agg_tok_s) : 0;

  document.getElementById('mode-pill').textContent = s.mode==='live' ? 'LIVE 实机直连' : 'DEMO 潮汐演练';
  document.getElementById('topo-pill').textContent = s.active_p_dies+'P + '+s.active_d_dies+'D'+(s.sleeping_dies?(' + '+s.sleeping_dies+'休眠'):'');
  document.getElementById('ts-pill').textContent = fmtTime(s.mode==='live' ? s.timestamp_s : Date.now()/1000);
  document.getElementById('phase-text').textContent = s.phase_label || '运行中';
  renderActiveWorkload(s.active_workload);
  document.getElementById('sub-line').textContent = viewMode === 'tech'
    ? ('网关 '+s.router_version+' ('+s.scheduler+') · P池 '+pW+'W / D池 '+dW+'W（总 '+Math.round(totW)+'W）· 活跃 '+(s.active_p_dies+s.active_d_dies)+'/'+dies.length+' Die')
    : ('昇腾 Atlas A3 16 卡云推理集群 · 活跃算力 '+(s.active_p_dies+s.active_d_dies)+'/'+dies.length+' Die · 整池功耗 '+Math.round(totW)+' W');

  document.querySelectorAll('.phase-btn').forEach(b => {
    b.classList.toggle('active', !BOOT.live && Number(b.getAttribute('data-p')) === curIdx);
  });

  const slaOk = s.tpot_p95_ms <= s.tpot_slo_ms;
  const tokPerUser = s.tok_s_per_user > 0 ? s.tok_s_per_user : (s.tpot_p95_ms > 0 ? (1000.0 / s.tpot_p95_ms) : 0);
  const sloTokPerUser = s.tpot_slo_ms > 0 ? (1000.0 / s.tpot_slo_ms) : 33.3;
  const liveUsers = s.active_users > 0 ? s.active_users : dies.filter(d => d.role==='D').reduce((acc,d)=>acc+(d.active_reqs||0), 0);
  const dlHint = s.dual_ledger_enabled
    ? ('V2.15 双账本精确计费 · 省算 '+(s.dual_ledger_saved_pct||0).toFixed(1)+'%')
    : '双池前缀亲和协同路由';
  const kpis = [
    {lbl:'SLA 下服务能力（用户 × 单人速率）', val:liveUsers+' 用户 @ '+tokPerUser.toFixed(1)+' tok/s/u', hint:'总吞吐 '+Math.round(s.agg_tok_s)+' tok/s（'+s.tok_s_per_active_die+'/活卡）', cls:'hl-ok'},
    {lbl:'物理实测能效（M tok/MW）', val:(mTokPerMW>0?mTokPerMW.toFixed(2)+'M':'—'), hint:jPerTok>0?(jPerTok.toFixed(3)+' J/tok · P '+pW+'W / D '+dW+'W'):('整池功耗 '+Math.round(totW)+' W'), cls:'hl-eff'},
    {lbl:'响应延迟 TPOT / TTFT P95', val:(s.tpot_p95_ms||0).toFixed(2)+' ms', hint:(slaOk?'PASS':'WARN')+' ≤'+s.tpot_slo_ms+'ms · TTFT '+Math.round(s.ttft_p95_ms||0)+'ms · QPS '+(s.total_qps||0), cls:slaOk?'hl-ok':''},
    {lbl:'P / D 缓存命中 (APC)', val:(s.p_apc_hit_pct||0)+'% / '+(s.d_apc_hit_pct||0)+'%', hint:dlHint, cls:s.dual_ledger_enabled?'hl-ok':''},
    {lbl:'已释放可混部显存', val:(s.freed_hbm_gib||0).toFixed(1)+' GiB', hint:s.sleeping_dies?('来自 '+s.sleeping_dies+' 张休眠卡 · 2.68s 秒回'):'全池在线服务中（低谷自动释放）', cls:s.freed_hbm_gib>0?'hl-slp':''},
    {lbl:'零中断可靠性', val:(s.total_errors||0)+' Error', hint:'P↔D 热切 '+(s.rebind_latency_ms?s.rebind_latency_ms+' ms':'<1 ms 待命')+' · 0 抢占', cls:'hl-ok'}
  ];
  document.getElementById('kpi-row').innerHTML = kpis.map(k =>
    '<div class="kpi '+k.cls+'"><div class="lbl">'+k.lbl+'</div><div class="val">'+k.val+'</div><div class="hint">'+k.hint+'</div></div>'
  ).join('');

  document.getElementById('die-grid').innerHTML = dies.map(d => {
    const hbmGb = (d.hbm_used_mb/1024).toFixed(1);
    const totGb = (d.hbm_total_mb/1024).toFixed(0);
    const pct = Math.min(100, Math.round((d.hbm_used_mb/Math.max(d.hbm_total_mb,1))*100));
    const kvTag = d.kv_both_capable ? '<span class="kvboth-tag">kv_both</span>' : '';
    const extra = d.role==='SLEEPING'
      ? '<div>状态 <b>已归还53G</b></div><div>恢复 <b>2.68s</b></div>'
      : (viewMode === 'tech' && d.role==='P' && d.active_kv_tokens > 0
        ? '<div>在途 <b>'+d.active_reqs+' req</b></div><div>KV/算 <b>'+Math.round(d.active_kv_tokens/1000)+'K/'+Math.round(d.active_tokens/1000)+'K</b></div>'
        : '<div>在途 <b>'+d.active_reqs+' req</b></div><div>KV <b>'+d.kv_usage_pct+'%</b></div>');
    return '<div class="die '+d.role+'">'
      +'<div class="die-top"><span class="die-id">Die #'+d.die_id+kvTag+'</span><span class="badge b-'+d.role+'">'+roleLabel(d.role)+'</span></div>'
      +'<div class="bar-lbl"><span>HBM '+hbmGb+'/'+totGb+' GiB</span><span>'+pct+'%</span></div>'
      +'<div class="bar"><div class="bar-fill" style="width:'+pct+'%;background:'+hbmColor(d.role,pct)+'"></div></div>'
      +'<div class="die-meta">'+extra+'<div>功耗 <b>'+d.power_w+'W</b></div><div>温度 <b>'+d.temp_c+'°C</b></div></div></div>';
  }).join('');

  const cals = s.calibration_trail || [];
  const calBox = document.getElementById('cal-box');
  if(calBox){
    calBox.style.display = cals.length ? 'block' : 'none';
    if(cals.length){
      document.getElementById('cal-list').innerHTML = cals.map(c =>
        '<div class="ev ok"><div class="ev-top"><span>'+esc(c.title||c.stage)+'</span><span>'+esc(c.config_badge||'')+'</span></div>'
        +'<div>'+esc(c.detail||'')+'</div>'
        +'<div style="color:#34d399;font-weight:600;margin-top:3px">'+esc(c.metric_badge||'')+'</div></div>'
      ).join('');
    }
  }

  const evs = (s.events || []).slice().reverse();
  const evBox = document.getElementById('ev-box');
  if(evBox){
    evBox.style.display = evs.length ? 'block' : 'none';
    if(evs.length){
      document.getElementById('rebind-meta').textContent = '原子切角色 '+s.rebind_ok+' 次'+(s.rebind_latency_ms?(' ('+s.rebind_latency_ms+'ms)'):'')+' · '+s.total_errors+' 报错';
      document.getElementById('ev-list').innerHTML = evs.map(e => {
        const c = (e.tag||'').indexOf('Sleep')>=0 ? 'slp' : 'ok';
        return '<div class="ev '+c+'"><div class="ev-top"><span>['+esc(e.tag||'EVENT')+']</span><span>'+esc(e.ts||'')+'</span></div><div>'+esc(e.msg||'')+'</div></div>';
      }).join('');
    }
  }

  if(pushHist){
    historyPts.push({ts:fmtTime(s.mode==='live'?s.timestamp_s:Date.now()/1000), agg:s.agg_tok_s||0, tpot:s.tpot_p95_ms||0, mw:mTokPerMW, slo:s.tpot_slo_ms||30});
    if(historyPts.length > 28) historyPts.shift();
  }
  drawTrendSVG();
  if(viewMode === 'tech'){ drawRooflineSVG(s.roofline || {}); }
}
"""

_HTML_PART4 = """
function showTrendTip(evt, idx){
  const p = historyPts[idx];
  const tip = document.getElementById('trend-tip');
  const wrap = document.getElementById('trend-wrap');
  if(!p || !tip || !wrap) return;
  const r = wrap.getBoundingClientRect();
  tip.innerHTML = '<b>'+p.ts+'</b><br>吞吐 '+Math.round(p.agg)+' tok/s · TPOT '+p.tpot.toFixed(2)+' ms<br>能效 '+(p.mw>0?p.mw.toFixed(2)+'M tok/MW':'—');
  tip.style.display = 'block';
  tip.style.left = Math.min(r.width - 175, Math.max(8, evt.clientX - r.left + 12)) + 'px';
  tip.style.top = Math.max(8, evt.clientY - r.top - 52) + 'px';
}
function hideTrendTip(){
  const tip = document.getElementById('trend-tip');
  if(tip) tip.style.display = 'none';
}
function drawTrendSVG(){
  const svg = document.getElementById('trend-svg');
  if(!svg) return;
  const W = 600, H = 220, L = 48, R = 44, T = 26, B = 28;
  const pw = W - L - R, ph = H - T - B;
  const n = historyPts.length;
  const maxAgg = Math.max(5000, ...historyPts.map(p=>p.agg||0)) * 1.08;
  const maxTpot = 36;
  const xAt = i => n <= 1 ? (L + pw/2) : (L + i * pw / (n - 1));
  const yAgg = v => T + ph - (Math.min(v, maxAgg) / maxAgg) * ph;
  const yTpot = v => T + ph - (Math.min(v, maxTpot) / maxTpot) * ph;
  let out = '<defs><linearGradient id="aggFill" x1="0" y1="0" x2="0" y2="1">'
    + '<stop offset="0%" stop-color="#38bdf8" stop-opacity="0.28"/><stop offset="100%" stop-color="#38bdf8" stop-opacity="0.01"/>'
    + '</linearGradient></defs>';
  for(let g=0; g<=3; g++){
    const y = T + g * ph / 3;
    const aggLbl = Math.round(maxAgg * (1 - g/3));
    const tpLbl = Math.round(maxTpot * (1 - g/3));
    out += '<line x1="'+L+'" y1="'+y.toFixed(1)+'" x2="'+(W-R)+'" y2="'+y.toFixed(1)+'" stroke="#1e293b" stroke-width="1"/>';
    out += '<text x="'+(L-6)+'" y="'+(y+4).toFixed(1)+'" text-anchor="end" fill="#64748b" font-size="10.5">'+aggLbl+'</text>';
    out += '<text x="'+(W-R+6)+'" y="'+(y+4).toFixed(1)+'" text-anchor="start" fill="#64748b" font-size="10.5">'+tpLbl+'ms</text>';
  }
  const sloY = yTpot(30);
  out += '<line x1="'+L+'" y1="'+sloY.toFixed(1)+'" x2="'+(W-R)+'" y2="'+sloY.toFixed(1)+'" stroke="#fb7185" stroke-width="1.3" stroke-dasharray="5,4"/>';
  out += '<text x="'+(W-R-4)+'" y="'+(sloY-5).toFixed(1)+'" text-anchor="end" fill="#fb7185" font-size="10.5" font-weight="600">SLA 30ms</text>';
  if(n){
    const aggPts = historyPts.map((p,i)=>xAt(i).toFixed(1)+','+yAgg(p.agg).toFixed(1));
    const tpPts = historyPts.map((p,i)=>xAt(i).toFixed(1)+','+yTpot(p.tpot).toFixed(1));
    if(n > 1){
      const areaD = 'M'+aggPts[0]+' L'+aggPts.slice(1).join(' L')+' L'+xAt(n-1).toFixed(1)+','+(T+ph)+' L'+xAt(0).toFixed(1)+','+(T+ph)+' Z';
      out += '<path d="'+areaD+'" fill="url(#aggFill)"/>';
      out += '<polyline fill="none" stroke="#38bdf8" stroke-width="2.4" stroke-linejoin="round" points="'+aggPts.join(' ')+'"/>';
      out += '<polyline fill="none" stroke="#34d399" stroke-width="2.2" stroke-linejoin="round" points="'+tpPts.join(' ')+'"/>';
    }
    historyPts.forEach((p,i)=>{
      const cx = xAt(i).toFixed(1), cyA = yAgg(p.agg).toFixed(1), cyT = yTpot(p.tpot).toFixed(1);
      const isLast = i === n - 1;
      out += '<circle cx="'+cx+'" cy="'+cyA+'" r="'+(isLast?4.2:2.6)+'" fill="#38bdf8" stroke="#090f1e" stroke-width="1.4" style="cursor:pointer" onmousemove="showTrendTip(event,'+i+')" onmouseleave="hideTrendTip()"/>';
      out += '<circle cx="'+cx+'" cy="'+cyT+'" r="'+(isLast?3.8:2.2)+'" fill="#34d399" stroke="#090f1e" stroke-width="1.2" style="cursor:pointer" onmousemove="showTrendTip(event,'+i+')" onmouseleave="hideTrendTip()"/>';
    });
    const last = historyPts[n-1];
    out += '<text x="'+L+'" y="16" fill="#38bdf8" font-size="11" font-weight="600">吞吐 '+Math.round(last.agg)+' tok/s</text>';
    out += '<text x="'+(W-R)+'" y="16" text-anchor="end" fill="#34d399" font-size="11" font-weight="600">TPOT '+last.tpot.toFixed(2)+' ms</text>';
    out += '<text x="'+L+'" y="'+(H-8)+'" fill="#64748b" font-size="10">'+historyPts[0].ts+'</text>';
    out += '<text x="'+(W-R)+'" y="'+(H-8)+'" text-anchor="end" fill="#64748b" font-size="10">'+last.ts+'</text>';
  }
  svg.innerHTML = out;
}
function drawRooflineSVG(rf){
  const svg = document.getElementById('rf-svg');
  const badge = document.getElementById('rf-badge');
  const adv = document.getElementById('rf-advice');
  if(!svg) return;
  const W = 600, H = 175, L = 36, R = 24, T = 22, B = 28;
  const ridge = rf.ridge_oi || 235;
  const maxX = Math.max(ridge * 2.2, (rf.prefill_oi || 300) * 1.15);
  const xOf = oi => L + Math.min(1, Math.max(0, oi / maxX)) * (W - L - R);
  const yOf = frac => H - B - Math.min(1, Math.max(0, frac)) * (H - T - B);
  const rx = xOf(ridge), ry = yOf(0.92);
  const dOi = rf.decode_oi || 40, pOi = rf.prefill_oi || 320;
  const dFrac = Math.min(0.90, (dOi / ridge) * 0.90 * Math.max(0.35, (rf.decode_bw_util_pct || 65)/100));
  const pFrac = 0.82;
  const dColor = rf.regime === 'KV_MEMORY_WALL' ? '#fb7185' : (rf.regime === 'COMPUTE_ROOF_FLAT' ? '#f59e0b' : '#38bdf8');
  let out = '<line x1="'+L+'" y1="'+(H-B)+'" x2="'+(W-R)+'" y2="'+(H-B)+'" stroke="#1e293b" stroke-width="1"/>';
  out += '<path d="M'+L+','+(H-B)+' L'+rx.toFixed(1)+','+ry.toFixed(1)+' L'+(W-R)+','+ry.toFixed(1)+'" fill="none" stroke="#64748b" stroke-width="2.2"/>';
  out += '<line x1="'+rx.toFixed(1)+'" y1="'+(H-B)+'" x2="'+rx.toFixed(1)+'" y2="'+ry.toFixed(1)+'" stroke="#94a3b8" stroke-width="1.1" stroke-dasharray="4,4"/>';
  out += '<text x="'+(L+8)+'" y="'+(ry+26).toFixed(1)+'" fill="#94a3b8" font-size="11">斜屋顶（HBM 带宽受限）</text>';
  out += '<text x="'+(rx+10).toFixed(1)+'" y="'+(ry-7).toFixed(1)+'" fill="#94a3b8" font-size="11">平屋顶（Cube 算力受限）</text>';
  out += '<text x="'+rx.toFixed(1)+'" y="'+(H-8)+'" text-anchor="middle" fill="#94a3b8" font-size="10.5">硬件拐点 I*='+ridge+' FLOP/B</text>';
  const dx = xOf(dOi).toFixed(1), dy = yOf(dFrac).toFixed(1), px = xOf(pOi).toFixed(1), py = yOf(pFrac).toFixed(1);
  out += '<circle cx="'+dx+'" cy="'+dy+'" r="6.5" fill="'+dColor+'" stroke="#090f1e" stroke-width="2"/><text x="'+(Number(dx)+10)+'" y="'+(Number(dy)+4)+'" fill="'+dColor+'" font-size="11.5" font-weight="700">D池 OI='+dOi+'</text>';
  out += '<circle cx="'+px+'" cy="'+py+'" r="6.5" fill="#34d399" stroke="#090f1e" stroke-width="2"/><text x="'+Math.min(W-105, Number(px)+10)+'" y="'+(Number(py)+4)+'" fill="#34d399" font-size="11.5" font-weight="700">P池 OI='+pOi+'</text>';
  svg.innerHTML = out;
  if(badge){ badge.textContent = rf.regime_cn || '斜屋顶 · 带宽受限'; badge.style.color = dColor; }
  if(adv){ adv.textContent = (rf.advice || '') + ' | HBM带宽 '+(rf.decode_bw_util_pct||0)+'% · Cube算力 '+(rf.decode_cube_util_pct||0)+'%'; }
}
"""

_HTML_PART5 = """
let liveFailCount = 0;
function scheduleNextLive(){
  if(pollTimer) clearTimeout(pollTimer);
  const base = Math.max(800, Number(BOOT.poll_ms) || 1500);
  const delay = liveFailCount === 0 ? base : Math.min(5000, base + liveFailCount * 700);
  pollTimer = setTimeout(pollLive, delay);
}
async function pollLive(){
  if(pollInFlight) return;
  pollInFlight = true;
  const ctrl = typeof AbortController !== 'undefined' ? new AbortController() : null;
  const tid = setTimeout(() => { if(ctrl) ctrl.abort(); }, 4000);
  try{
    const r = await fetch('/api/snapshot?t=' + Date.now(), {
      cache: 'no-store',
      signal: ctrl ? ctrl.signal : undefined
    });
    if(!r.ok) throw new Error('HTTP ' + r.status);
    const s = await r.json();
    liveFailCount = 0;
    const dot = document.getElementById('live-dot');
    if(dot){ dot.style.background = '#34d399'; dot.style.boxShadow = '0 0 10px #34d399'; }
    render(s, true);
  }catch(_e){
    liveFailCount++;
    const dot = document.getElementById('live-dot');
    if(dot){ dot.style.background = '#f59e0b'; dot.style.boxShadow = '0 0 10px #f59e0b'; }
    const tp = document.getElementById('ts-pill');
    if(tp){ tp.textContent = '重连中(' + liveFailCount + ')'; }
  }finally{
    clearTimeout(tid);
    pollInFlight = false;
    scheduleNextLive();
  }
}
document.addEventListener('visibilitychange', () => {
  if(!document.hidden && BOOT.live && !pollInFlight){
    if(pollTimer) clearTimeout(pollTimer);
    pollLive();
  }
});
window.addEventListener('focus', () => {
  if(BOOT.live && !pollInFlight){
    if(pollTimer) clearTimeout(pollTimer);
    pollLive();
  }
});
function jumpPhase(i){
  curIdx = i % Math.max(frames.length, 1);
  demoPhaseTick = 0;
  if(frames[curIdx]) render(frames[curIdx], true);
}
function togglePlay(){
  playing = !playing;
  const b = document.getElementById('btn-play');
  if(b) b.textContent = playing ? '暂停演练' : '继续演练';
}
if(BOOT.mode === 'docs'){
  document.body.classList.add('mode-docs');
  const bt = document.getElementById('brand-title');
  if(bt) bt.textContent = '推理云服务 · 全景实证与《For 客户》唯一真源信息门户';
  const sl = document.getElementById('sub-line');
  if(sl) sl.textContent = '静态只读信息门户（零实机探测依赖）· 唯一真源 docs/for_docs_data.js · 支持一键导出带分钟时间戳 Markdown 压缩包';
  switchTab('docs');
}else if(BOOT.mode === 'ops'){
  document.body.classList.add('mode-ops');
  const bt = document.getElementById('brand-title');
  if(bt) bt.textContent = '内部算力运维控制台 · 实时遥测与弹性调度（仅限指定 H800 / A3 集群）';
  const sl = document.getElementById('sub-line');
  if(sl) sl.textContent = '纯运维遥测视图（与对外信息文档完全分离 · 不部署于共享 A5 集群）';
  if(BOOT.live){
    pollLive();
  }else{
    const db = document.getElementById('demo-btns');
    if(db) db.style.display = 'flex';
    if(frames.length) render(frames[0], true);
  }
}else if(BOOT.live){
  pollLive();
}else{
  const db = document.getElementById('demo-btns');
  if(db) db.style.display = 'flex';
  if(frames.length) render(frames[0], true);
  setInterval(() => {
    if(!playing || !frames.length) return;
    demoPhaseTick++;
    if(demoPhaseTick >= 5){
      demoPhaseTick = 0;
      curIdx = (curIdx + 1) % frames.length;
      render(frames[curIdx], true);
    }else{
      const tp = document.getElementById('ts-pill');
      if(tp) tp.textContent = fmtTime(Date.now()/1000);
    }
  }, 1000);
}
</script>
</body>
</html>
"""


def render_live_dashboard_html(
    *,
    live: bool = False,
    poll_ms: int = 1500,
    timeline: list[dict[str, Any]] | None = None,
    mode: str = "all",
) -> str:
    """Render the zero-CDN inline-SVG Console (`mode`: 'all' | 'docs' | 'ops').

    - 'docs': static read-only Docs & Evidence Portal (no live cluster polling).
    - 'ops': internal cluster telemetry & elasticity console (no external docs tabs;
      restricted to work-accessible H800 / selected A3 hosts, never shared A5 fleet).
    - 'all': unified preview mode (default for backwards compatibility).
    """
    if mode not in ("all", "docs", "ops"):
        raise ValueError(f"Unsupported dashboard mode: {mode!r}")
    effective_live = False if mode == "docs" else bool(live)
    if mode == "docs":
        timeline = []
    elif not effective_live and timeline is None:
        timeline = build_demo_tidal_report().timeline
    boot = {
        "mode": mode,
        "live": effective_live,
        "poll_ms": int(poll_ms),
        "timeline": list(timeline or []),
        "overview": {} if mode == "ops" else build_console_overview_payload(),
    }
    html = (
        _HTML_PART1.replace("__TABS_CSS__", _TABS_CSS)
        + _HTML_PART2.replace("__TAB2_HTML__", _TAB2_HTML).replace("__TAB3_HTML__", _TAB3_HTML)
        + _HTML_PART3
        + _HTML_PART4
        + _TABS_JS
        + _HTML_PART5
    )
    return html.replace("__BOOTSTRAP_JSON__", json.dumps(boot, ensure_ascii=False).replace("</", "<\\/"))


def create_live_dashboard_server(
    host: str = "127.0.0.1",
    port: int = 18610,
    *,
    router_url: str = "",
    trace_file: str = "",
    total_dies: int = 16,
    tpot_slo_ms: float = 30.0,
    npu_smi_cmd: str = "npu-smi info",
    poll_ms: int = 1500,
    mode: str = "ops",
) -> ThreadingHTTPServer:
    """Create a ThreadingHTTPServer serving `/` (HTML) and `/api/snapshot` (JSON)."""
    live_mode = bool(router_url) and mode != "docs"
    timeline: list[dict[str, Any]] | None = None
    if mode == "docs":
        timeline = []
    elif trace_file:
        raw = json.loads(Path(trace_file).read_text(encoding="utf-8"))
        timeline = raw.get("timeline") if isinstance(raw, dict) else list(raw)
        live_mode = False
    elif not live_mode:
        timeline = build_demo_tidal_report().timeline

    page_bytes = render_live_dashboard_html(live=live_mode, poll_ms=poll_ms, timeline=timeline, mode=mode).encode("utf-8")
    idx_box = {"i": 0}

    class _Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:
            return

        def do_GET(self) -> None:
            if self.path in ("/", "/index.html"):
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Cache-Control", "no-store")
                self.send_header("Content-Length", str(len(page_bytes)))
                self.end_headers()
                self.wfile.write(page_bytes)
                return
            if self.path.startswith("/api/snapshot"):
                if live_mode:
                    payload = collect_cluster_snapshot(
                        router_url,
                        total_dies=total_dies,
                        tpot_slo_ms=tpot_slo_ms,
                        npu_smi_cmd=npu_smi_cmd,
                    ).to_dict()
                else:
                    seq = timeline or []
                    payload = seq[idx_box["i"] % len(seq)] if seq else {}
                    idx_box["i"] += 1
                body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Cache-Control", "no-store")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            if self.path.startswith("/for_docs_exporter.js"):
                body = _JS_EXPORTER.encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/javascript; charset=utf-8")
                self.send_header("Cache-Control", "no-store")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            if self.path.startswith("/for_docs_data.js"):
                data = parse_for_docs(Path(__file__).resolve().parents[2])
                body = ("window.FOR_DOCS_DATA = " + json.dumps(data, ensure_ascii=False) + ";\n").encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/javascript; charset=utf-8")
                self.send_header("Cache-Control", "no-store")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            if self.path.startswith("/api/overview"):
                body = json.dumps(build_console_overview_payload(), ensure_ascii=False).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Cache-Control", "no-store")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            self.send_response(404)
            self.end_headers()

        def do_POST(self) -> None:
            if self.path.startswith("/api/workload"):
                try:
                    n = int(self.headers.get("Content-Length", "0") or 0)
                    raw = self.rfile.read(min(n, 65536)).decode("utf-8")
                    payload = json.loads(raw) if raw else {}
                    saved = write_active_workload(payload)
                    body = json.dumps({"ok": True, "active_workload": saved}, ensure_ascii=False).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json; charset=utf-8")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                except Exception as exc:
                    body = json.dumps({"ok": False, "error": str(exc)}).encode("utf-8")
                    self.send_response(400)
                    self.send_header("Content-Type", "application/json; charset=utf-8")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                return
            self.send_response(404)
            self.end_headers()

    return ThreadingHTTPServer((host, port), _Handler)
