# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""All-in-One Multi-Tab Extensions for the Live Operations & Executive Whitepaper Console.

Provides:
  - Top-level 3-Tab Navigation (`实时监控与弹性` | `能力全景 · Beyond InferenceX` | `数据集与选型白皮书`)
  - Tab 1 Active Bench & Expected-Outcome Strip (`infer-rsi` SDK auto-report + graceful
    `通用在线业务流量（实时自感知）` fallback for unregistered live traffic)
  - Hover-to-inspect & Click-to-jump Dataset Popover (`#ds-pop`) eliminating doc tab switching
  - Tab 2 Beyond InferenceX inline-SVG Pareto Frontier + 3-Generation Cutover Matrix
  - Tab 3 Interactive Customer/Developer Whitepaper (`D1..D8` Oracle Cards + Sizing Guide + Dual-Track Catalog)
"""
from __future__ import annotations

_TABS_CSS = """
.nav-tabs{display:flex;flex-wrap:wrap;gap:6px;margin-bottom:12px;background:var(--panel);
  border:1px solid var(--line);border-radius:12px;padding:5px}
.nav-tabs button{border:0;background:transparent;color:var(--muted);padding:8px 15px;border-radius:8px;
  font-size:13px;font-weight:700;cursor:pointer;font-family:var(--font);transition:.15s;display:inline-flex;align-items:center;gap:6px}
.nav-tabs button:hover{color:var(--ink);background:rgba(255,255,255,.04)}
.nav-tabs button.active{background:linear-gradient(90deg,#1d4ed8,#0f766e);color:#fff;box-shadow:0 2px 10px rgba(37,99,235,.32)}
.nav-tabs button.tech-only{display:none}
body.view-tech .nav-tabs button.tech-only{display:inline-flex}
.tab-pane{display:none}
.tab-pane.active{display:block}
.wl-bar{background:var(--panel);border:1px solid var(--line);border-radius:11px;padding:10px 14px;
  margin-bottom:12px;display:flex;flex-wrap:wrap;align-items:center;justify-content:space-between;gap:10px}
.wl-bar.reg-comm{border-color:rgba(56,189,248,.48);background:linear-gradient(90deg,rgba(14,165,233,.12),rgba(16,185,129,.07))}
.wl-bar.reg-tech{border-color:rgba(245,158,11,.50);background:linear-gradient(90deg,rgba(245,158,11,.13),rgba(15,23,42,.3))}
.wl-left{display:flex;flex-wrap:wrap;align-items:center;gap:8px 10px;font-size:12.5px}
.wl-badge{padding:2px 8px;border-radius:999px;font-size:11px;font-weight:700;border:1px solid var(--line);background:var(--panel2);color:var(--muted)}
.wl-bar.reg-comm .wl-badge{background:rgba(56,189,248,.16);color:#7dd3fc;border-color:rgba(56,189,248,.45)}
.wl-bar.reg-tech .wl-badge{background:rgba(245,158,11,.16);color:#fcd34d;border-color:rgba(245,158,11,.45)}
.wl-exp{font-size:12px;color:#cbd5e1;background:#0a1122;border:1px solid var(--line);border-radius:8px;padding:5px 10px;line-height:1.4}
.wl-exp b{color:#34d399}
.hero-row{display:grid;grid-template-columns:repeat(5,minmax(0,1fr));gap:11px;margin-bottom:14px}
@media(max-width:1200px){.hero-row{grid-template-columns:repeat(2,minmax(0,1fr))}}
.pills{display:flex;flex-wrap:wrap;gap:6px}
.pills button{border:1px solid var(--line);background:var(--panel2);color:var(--muted);padding:5px 10px;
  border-radius:7px;font-size:11.5px;font-weight:600;cursor:pointer;font-family:var(--font);transition:.15s}
.pills button:hover{color:var(--ink);border-color:#60a5fa}
.pills button.active{background:#0f766e;color:#fff;border-color:#14b8a6}
.tbl-wrap{overflow-x:auto}
table.tbl{width:100%;border-collapse:collapse;font-size:12px;font-variant-numeric:tabular-nums}
table.tbl th,table.tbl td{padding:8px 9px;border-bottom:1px solid var(--line);text-align:right;vertical-align:middle}
table.tbl th.l,table.tbl td.l{text-align:left}
table.tbl th{color:var(--muted);font-size:11px;font-weight:700;background:#0c1428;white-space:nowrap}
table.tbl tbody tr:hover{background:rgba(56,189,248,.05)}
.ds-pill{display:inline-flex;align-items:center;gap:4px;padding:2px 7px;border-radius:6px;font-size:11px;font-weight:700;
  background:rgba(20,184,166,.13);color:#5eead4;border:1px dashed rgba(45,212,191,.55);cursor:pointer;white-space:nowrap;transition:.15s}
.ds-pill:hover{background:#0f766e;color:#fff;border-style:solid}
.ds-pop{position:fixed;display:none;z-index:200;width:360px;max-width:calc(100vw - 24px);
  background:rgba(10,17,34,.97);color:#f8fafc;border:1px solid #14b8a6;border-radius:11px;padding:12px 14px;
  box-shadow:0 14px 34px rgba(0,0,0,.55);font-size:12px;line-height:1.5;pointer-events:none}
.ds-pop h4{margin:0 0 6px;font-size:13px;color:#5eead4}
.ds-pop .kv{display:grid;grid-template-columns:68px 1fr;gap:4px 8px;border-top:1px solid var(--line);padding-top:6px;margin-top:6px}
.ds-pop .k{color:#94a3b8;font-weight:600}
.ds-grid{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:12px}
@media(max-width:960px){.ds-grid{grid-template-columns:1fr}}
.ds-card{background:var(--panel2);border:1px solid var(--line);border-radius:11px;padding:13px 15px;transition:border-color .25s,box-shadow .25s}
.ds-card.flash{border-color:#14b8a6;box-shadow:0 0 0 2px rgba(20,184,166,.45)}
.ds-card-meta{display:grid;grid-template-columns:repeat(3,1fr);gap:8px;background:#0a1122;border:1px solid var(--line);
  border-radius:8px;padding:8px 10px;margin:8px 0;font-size:11.5px}
.ds-card-meta span{color:var(--muted);display:block;font-size:10.5px}
.ds-card-meta b{color:var(--ink);font-size:12px}
.ov-stack{display:flex;flex-direction:column;gap:14px}
"""

_TAB2_HTML = """
  <div class="tab-pane" id="tab-overview">
    <div class="ov-stack">
      <div class="hero-row" id="ov-hero"></div>
      <div class="box">
        <div class="box-head">
          <span class="box-title">Beyond InferenceX · P+D 总卡折算吞吐与能效帕累托前沿（悬停点/数据集即查口径）</span>
          <div class="ctrl">
            <div class="seg">
              <button id="oy-out" class="active" onclick="setOvY('out_c')">单卡吞吐 (tok/s/卡)</button>
              <button id="oy-mw" onclick="setOvY('mw')">物理能效 (M tok/MW)</button>
            </div>
          </div>
        </div>
        <div class="pills" id="ov-ds-pills" style="margin-bottom:10px"></div>
        <div class="svg-wrap" id="ov-svg-wrap">
          <svg id="ov-pareto-svg" viewBox="0 0 960 310" preserveAspectRatio="xMidYMid meet"></svg>
          <div class="svg-tip" id="ov-tip"></div>
        </div>
      </div>
      <div class="box">
        <div class="box-head">
          <span class="box-title">全场景认证实测明细（鼠标悬浮数据集徽章即看口径，点击直跳白皮书详情）</span>
          <span class="legend" id="ov-cnt"></span>
        </div>
        <div class="tbl-wrap"><table class="tbl"><thead><tr>
          <th class="l">方案 / 拓扑</th><th class="l">验证数据集（悬浮即查）</th><th class="l">负载点</th>
          <th>单卡 Output</th><th>物理能效</th><th>单人速率</th><th>TPOT</th><th>TTFT P95</th><th>SLA</th>
        </tr></thead><tbody id="ov-tbl-body"></tbody></table></div>
      </div>
      <div class="box">
        <div class="box-head">
          <span class="box-title">商业 SLA 并发容量总览（场景 × 最大上下文 × SLA 门禁 × 最大同时服务用户 × 单用户实享速率）</span>
          <span class="pill-tag" style="color:#38bdf8;border-color:var(--d-bd)">A5 950DT &amp; A3 910C 统一商业口径</span>
        </div>
        <div class="tbl-wrap"><table class="tbl"><thead><tr>
          <th class="l">硬件与拓扑</th><th class="l">业务场景（同集 P50/P95/Max）</th><th>最大上下文</th>
          <th class="l">SLA 门禁</th><th>最大并发用户</th><th>单用户实享速率</th><th style="cursor:help" title="P 池物理 MFU (%)：剔除 APC 前缀复用命中（优先实测 cached_tokens，缺省按子集 prefix_reuse 折扣）后按活跃 P Die 数除以理论 BF16 峰值折算。单卡实测屋顶线（empirical_roofline，target = MoE Grouped GEMM / 理论BF16 × 100）：A3 Dense 302.3 / MoE 248.9 TFLOPs (66.2%)；A5 Dense 397.7 / MoE 362.7 TFLOPs (56.7%)；H800 Dense 704.9 / MoE 632.1 TFLOPs (63.9%)">P池MFU ⓘ</th><th style="cursor:help" title="D 池 HBM MBU (%)：按单活跃 D Die 吐字步频 × 激活权重 + KV 访存除以单卡 HBM 带宽折算。三机型分母/实测 STREAM：A3 1.60/1.19 TB/s (74.5%)；A5 实测下界 3.12 TB/s (3.1174)；H800 141G 官方 4.80/实测 4.22 TB/s (88.0%)">D池MBU ⓘ</th><th class="l">节点总 Goodput / 备注</th>
        </tr></thead><tbody id="ov-sla-body"></tbody></table></div>
      </div>
      <div class="box">
        <div class="box-head">
          <span class="box-title">在线 SLO 达标率红线（90% / 99%）与「首字零超时」实机对照</span>
          <span class="pill-tag" style="color:#34d399;border-color:var(--p-bd)">拒绝仅报离线峰值 · 逐请求可复验</span>
        </div>
        <div class="tbl-wrap"><table class="tbl"><thead><tr>
          <th class="l">高压痛点场景</th><th class="l">无隔离 / 错配基线</th><th class="l">我方全栈方案（rsi-pd-router V2.15）</th><th class="l">SLO 护城河收益</th>
        </tr></thead><tbody id="ov-slo-body"></tbody></table></div>
      </div>
      <div class="box">
        <div class="box-head">
          <span class="box-title">三代架构代际跃迁总览（旧 v0.34.0 → 过渡 v0.35.0 → 新一代纯原生云栈）</span>
          <span class="pill-tag" style="color:#34d399;border-color:var(--p-bd)">🏆 新一代纯原生栈已全面超越</span>
        </div>
        <div class="tbl-wrap"><table class="tbl"><thead><tr>
          <th class="l">核心维度</th><th class="l">旧代基座 (v0.34.0)</th><th class="l">过渡态 (npugraph_ex)</th>
          <th class="l">新一代纯原生云栈（主力）</th><th class="l">客户直接红利</th>
        </tr></thead><tbody id="ov-gen-body"></tbody></table></div>
      </div>
    </div>
  </div>
"""

_TAB3_HTML = """
  <div class="tab-pane" id="tab-docs">
    <div class="ov-stack">
      <div class="box" style="padding:10px 14px"><div class="box-head" style="margin-bottom:0">
        <span class="box-title">《For 客户》唯一信息真源（docs/for_docs_data.js · 支持一键导出带分钟时间戳 Markdown 压缩包）</span>
        <div class="ctrl"><div class="seg" role="tablist" aria-label="白皮书专题"><button id="ft-gen" class="active" onclick="setForTopic('general')">通用云推理专题</button><button id="ft-auto" onclick="setForTopic('cockpit')">智能座舱专题 · Auto-Bench 1.0</button></div><button class="btn" onclick="triggerForZipExport()">导出 Markdown 包 (.zip)</button></div>
      </div></div>
      <div id="doc-cockpit-wrap" class="ov-stack" style="display:none"></div><div id="doc-general-wrap" class="ov-stack">
      <div class="box">
        <div class="box-head">
          <span class="box-title">业务场景精准选型指南（《For 客户》核心选型表 · 悬浮或点击数据集徽章定位详情）</span>
          <span class="legend">原则：先亮输入/输出/理论命中率，再谈实测性能与拓扑选型</span>
        </div>
        <div class="tbl-wrap"><table class="tbl"><thead><tr>
          <th class="l">客户真实流量画像</th><th class="l">推荐部署拓扑</th><th class="l">对应验证集</th><th class="l">同机实测参考成绩</th>
        </tr></thead><tbody id="doc-sizing-body"></tbody></table></div>
      </div>
      <div class="box">
        <div class="box-head">
          <span class="box-title">8 类核心业务验证数据集与防作弊理论上限（D1–D8 · 唯一真源口径）</span>
          <span class="legend">输入长度（真实分词） · 输出长度（流式精确计费） · 理论缓存上限 r_oracle</span>
        </div>
        <div class="ds-grid" id="doc-ds-grid"></div>
      </div>
      <div class="box">
        <div class="box-head">
          <span class="box-title">双轨评测基准目录与预期效果清单（Agent 选定基准时监控台自动亮出预期对照）</span>
          <span class="legend" id="doc-bench-note">当前仅展示商务实景基准（切换顶部「工程诊断」可查看全部技术诊断探针）</span>
        </div>
        <div class="tbl-wrap"><table class="tbl"><thead><tr>
          <th class="l">评测轨</th><th class="l">基准 ID / 名称</th><th class="l">数据集与流量口径</th><th class="l">预期效果与达标门禁</th><th>状态</th>
        </tr></thead><tbody id="doc-bench-body"></tbody></table></div>
      </div>
      </div>
    </div>
  </div>
  <div class="tab-pane" id="tab-rd">
    <div class="ov-stack">
      <div class="box">
        <div class="box-head">
          <span class="box-title">研发路线演进实况（Stage A–E 与四座高 ROI 系统金矿）</span>
          <span class="pill-tag" style="color:#38bdf8;border-color:var(--d-bd)">工程视图 · 70% 云服务与自动优化 / 30% 社区与下一代底座</span>
        </div>
        <div class="tbl-wrap"><table class="tbl"><thead><tr>
          <th class="l">演进阶段</th><th>状态</th><th class="l">关键实机里程碑与当前推进</th>
        </tr></thead><tbody id="rd-stage-body"></tbody></table></div>
      </div>
      <div class="box">
        <div class="box-head">
          <span class="box-title">四层互锁上游开源社区共建矩阵（SSOT 直出 · 零人工抄写）</span>
          <span class="pill-tag" id="rd-pr-badge" style="color:#34d399;border-color:var(--p-bd)">--</span>
        </div>
        <div class="tbl-wrap"><table class="tbl"><thead><tr>
          <th class="l">层级</th><th class="l">上游 PR / RFC</th><th>生命周期状态</th><th class="l">核心系统贡献</th>
        </tr></thead><tbody id="rd-pr-body"></tbody></table></div>
      </div>
      <div class="box">
        <div class="box-head">
          <span class="box-title">公开前沿情报源自动追踪雷达（每 6h 同步 + 自动深度研判）</span>
          <span class="legend">仅展示脱敏公开生态信源 · 严守内部机密隔离红线</span>
        </div>
        <div class="tbl-wrap"><table class="tbl"><thead><tr>
          <th class="l">技术域</th><th class="l">公开追踪信源</th><th class="l">同步频次</th><th class="l">对我方演进的实证吸收点</th>
        </tr></thead><tbody id="rd-intel-body"></tbody></table></div>
      </div>
    </div>
  </div>
  <div class="ds-pop" id="ds-pop" role="tooltip"></div>
"""

_TABS_JS = """
const OV = BOOT.overview || {};
const FOR_DOCS = (typeof window !== 'undefined' && window.FOR_DOCS_DATA) || OV.for_docs || {};
const DS_MAP = {};
(OV.dataset_cards || []).forEach(c => { DS_MAP[c.id] = c; });
let activeTab = 'live', forTopic = 'general', ovDs = 'ALL', ovY = 'out_c', ovShown = [];
function triggerForZipExport(){ if(typeof window!=='undefined'&&window.ForDocsExporter) window.ForDocsExporter.exportForDocsZip(FOR_DOCS, OV.dataset_cards||[]); }
function setForTopic(tp){
  forTopic = tp === 'cockpit' ? 'cockpit' : 'general';
  ['gen','auto'].forEach((k,i)=>{ const b=document.getElementById('ft-'+k); if(b) b.classList.toggle('active', (i===0)===(forTopic==='general')); });
  const gw=document.getElementById('doc-general-wrap'), cw=document.getElementById('doc-cockpit-wrap');
  if(gw) gw.style.display = forTopic==='general' ? 'flex' : 'none'; if(cw) cw.style.display = forTopic==='cockpit' ? 'flex' : 'none';
  renderCockpitForDocs();
}
function renderCockpitForDocs(){
  const cw = document.getElementById('doc-cockpit-wrap'), ck = (FOR_DOCS && FOR_DOCS.cockpit) || {}; if(!cw) return;
  const pit = (ck.pitfalls||[]).map(p=>'<div class="ds-card"><b>'+esc(p.idx+'. '+p.title)+'</b><div style="font-size:12px;color:var(--muted);margin-top:4px">'+esc(p.detail)+'</div></div>').join('');
  const dg = (ck.dual_gen_proofs||[]).map(r=>'<tr><td class="l"><b>'+esc(r.dim)+'</b></td><td class="l">'+esc(r.a3)+'</td><td class="l" style="color:#38bdf8"><b>'+esc(r.a5)+'</b></td><td class="l" style="color:#34d399">'+esc(r.insight)+'</td></tr>').join('');
  const tb = (ck.tech_probes||[]).map(r=>'<tr><td class="l"><span class="badge b-DRAINING">'+esc(r.id)+'</span></td><td class="l"><b>'+esc(r.subsystem)+'</b></td><td class="l">'+esc(r.method)+'</td><td class="l" style="color:#34d399">'+esc(r.guides)+'</td></tr>').join('');
  const cb = (ck.commercial_exams||[]).map(r=>'<tr><td class="l"><span class="badge b-P">'+esc(r.id)+'</span></td><td class="l"><b>'+esc(r.scenario)+'</b></td><td class="l">'+esc(r.mix)+'</td><td class="l" style="color:#38bdf8">'+esc(r.sla)+'</td></tr>').join('');
  cw.innerHTML = '<div class="box"><div class="box-head"><span class="box-title">双代昇腾真机实证（Atlas A3 16×910C vs Atlas A5 8/16×950DT · 1M 上下文 · Auto-Bench 1.0）</span><span class="pill-tag" style="color:#34d399">数据源：docs/series/ + docs/run_manifests_index.json</span></div><div class="tbl-wrap"><table class="tbl"><thead><tr><th class="l">验证维度</th><th class="l">Atlas A3 (16×910C)</th><th class="l">Atlas A5 (8/16×950DT)</th><th class="l">代际跃迁与选型洞察</th></tr></thead><tbody>'+dg+'</tbody></table></div></div><div class="box"><div class="box-head"><span class="box-title">Auto-Bench 1.0 正交双轨（5 技术探针 × 3 商业考卷）</span><span class="legend">兼容信通院 / C-ICAP / COVESA VSS / MLPerf Automotive</span></div><div class="tbl-wrap"><table class="tbl"><thead><tr><th class="l">ID</th><th class="l">考核子系统 / 场景</th><th class="l">控变量方法 / 流量配比</th><th class="l">优化导向 / 商业 SLA</th></tr></thead><tbody>'+tb+cb+'</tbody></table></div></div><div class="box"><div class="box-head"><span class="box-title">车企云端大模型 4 大隐形性能与成本坑</span></div><div class="ds-grid">'+pit+'</div></div>';
}

function dsPillHtml(dsId, extra){
  const c = DS_MAP[dsId];
  const lbl = c ? (dsId + ' · ' + (extra || c.in_len)) : esc(dsId);
  return '<span class="ds-pill" onmouseenter="showDsPop(event,\\''+dsId+'\\')" onmousemove="moveDsPop(event)" onmouseleave="hideDsPop()" onclick="jumpToDataset(\\''+dsId+'\\')">'+lbl+'</span>';
}
function showDsPop(evt, dsId){
  const c = DS_MAP[dsId], pop = document.getElementById('ds-pop');
  if(!c || !pop) return;
  pop.innerHTML = '<h4>'+esc(c.id+' · '+c.name)+'</h4>'
    +'<div style="color:#cbd5e1">'+esc(c.source)+'</div>'
    +'<div class="kv"><span class="k">输入长度</span><span>'+esc(c.in_len)+'</span>'
    +'<span class="k">输出长度</span><span>'+esc(c.out_len)+'</span>'
    +'<span class="k">理论命中</span><span style="color:#34d399;font-weight:700">'+esc(c.oracle)+'</span>'
    +'<span class="k">实测锚点</span><span>'+esc(c.highlight)+'</span></div>'
    +'<div style="margin-top:6px;font-size:11px;color:#64748b">点击徽章直接跳转至「数据集与选型白皮书」详情卡片</div>';
  pop.style.display = 'block';
  moveDsPop(evt);
}
function moveDsPop(evt){
  const pop = document.getElementById('ds-pop');
  if(!pop || pop.style.display === 'none') return;
  const x = Math.min(window.innerWidth - 380, Math.max(12, evt.clientX + 14));
  const y = Math.min(window.innerHeight - 230, Math.max(12, evt.clientY + 14));
  pop.style.left = x + 'px';
  pop.style.top = y + 'px';
}
function hideDsPop(){
  const pop = document.getElementById('ds-pop');
  if(pop) pop.style.display = 'none';
}
function jumpToDataset(dsId){
  hideDsPop();
  switchTab('docs');
  setTimeout(() => {
    const el = document.getElementById('ds-card-' + dsId);
    if(el){
      el.scrollIntoView({behavior:'smooth', block:'center'});
      el.classList.add('flash');
      setTimeout(() => el.classList.remove('flash'), 1800);
    }
  }, 40);
}
function switchTab(t){
  activeTab = t;
  ['live','overview','docs','rd'].forEach(k => {
    const nb = document.getElementById('nt-' + k);
    const tp = document.getElementById('tab-' + k);
    if(nb) nb.classList.toggle('active', k === t);
    if(tp) tp.classList.toggle('active', k === t);
  });
  if(t !== 'live') renderOverview();
}
function setOvDs(d){ ovDs = d; renderOverview(); }
function setOvY(y){
  ovY = y;
  const b1 = document.getElementById('oy-out'), b2 = document.getElementById('oy-mw');
  if(b1) b1.classList.toggle('active', y === 'out_c');
  if(b2) b2.classList.toggle('active', y === 'mw');
  renderOverview();
}
function renderActiveWorkload(wl){
  const bar = document.getElementById('wl-bar');
  if(!bar) return;
  const w = wl || {is_registered:false, track:'live_general', badge_zh:'实时在线流量', title_zh:'通用在线业务流量（实时自感知）', dataset_spec_zh:'自由形态线上请求 · 自动感知并发规模与前缀复用', expected_effect_zh:'当前未绑定预设基准评测集；系统按 30ms SLA 与 0 错门禁持续守护在线服务质量'};
  bar.className = 'wl-bar' + (w.track==='commercial' ? ' reg-comm' : (w.track==='technical' ? ' reg-tech' : ''));
  const b2ds = {comm_commercial_composite_v1:'D1', comm_multitenant_24k_zipf:'D1', comm_mm_40k_agent_fc:'D7', comm_tidal_elastic_4phase:'D1', tech_w1_24k_kv_wall:'D1'};
  const dsPill = (w.bench_id && b2ds[w.bench_id]) ? dsPillHtml(b2ds[w.bench_id], '查看数据集') : '';
  bar.innerHTML = '<div class="wl-left"><span class="wl-badge">'+esc(w.badge_zh||'实时在线流量')+'</span>'
    +'<b style="font-size:13px">'+esc(w.title_zh||'')+'</b>'+dsPill
    +'<span style="color:var(--muted);font-size:12px">'+esc(w.dataset_spec_zh||'')+'</span></div>'
    +'<div class="wl-exp"><b>'+(w.is_registered?'预期效果：':'服务守护：')+'</b>'+esc(w.expected_effect_zh||'')+'</div>';
}
function showOvTip(evt, idx){
  const p = ovShown[idx], tip = document.getElementById('ov-tip'), wrap = document.getElementById('ov-svg-wrap');
  if(!p || !tip || !wrap) return;
  const r = wrap.getBoundingClientRect();
  tip.innerHTML = '<b>'+esc(p.label)+'</b><br>'+esc(p.series)+' · '+esc(p.ds+' ('+p.ds_spec+')')
    +'<br>单卡 <b>'+p.out_c+' tok/s</b> · 能效 <b>'+(p.mw?p.mw+'M tok/MW':'—')+'</b>'
    +'<br>单人 '+p.user_tps+' tok/s/u · TPOT '+p.tpot+'ms · TTFT '+p.ttft+'ms';
  tip.style.display = 'block';
  tip.style.left = Math.min(r.width - 240, Math.max(8, evt.clientX - r.left + 12)) + 'px';
  tip.style.top = Math.max(8, evt.clientY - r.top - 72) + 'px';
}
function hideOvTip(){ const t = document.getElementById('ov-tip'); if(t) t.style.display = 'none'; }
function renderOverview(){
  const wp = OV.workspace_profile || {};
  if(wp.hardware_name && wp.model_name && wp.is_reference_qwen4_a3 === false){
    const bt = document.getElementById('brand-title');
    if(bt) bt.textContent = '云推理服务 × ' + wp.hardware_name + ' (' + wp.model_name + ') · 实时监控与控制台';
    const pt = document.getElementById('pool-title');
    if(pt) pt.textContent = '底层算力池实时实况（' + (wp.num_cards || '') + ' × ' + wp.hardware_name + '）';
  }
  const hero = document.getElementById('ov-hero');
  if(hero){
    const note = OV.reference_note ? '<div style="grid-column:1/-1;background:rgba(56,189,248,.10);border:1px solid rgba(56,189,248,.35);border-radius:10px;padding:8px 12px;font-size:12px;color:#bae6fd">'+esc(OV.reference_note)+'</div>' : '';
    hero.innerHTML = note + (OV.hero_cards || []).map(c =>
      '<div class="kpi '+c.cls+'"><div class="lbl">'+esc(c.lbl)+'</div><div class="val">'+esc(c.val)+'</div><div class="hint">'+esc(c.sub)+'</div></div>'
    ).join('');
  }
  const pills = document.getElementById('ov-ds-pills');
  if(pills){
    const dsList = [{id:'ALL', label:'全部场景'}].concat(OV.datasets || []);
    pills.innerHTML = dsList.map(d =>
      '<button class="'+(ovDs===d.id?'active':'')+'" onclick="setOvDs(\\''+d.id+'\\')">'+esc(d.label)+'</button>'
    ).join('');
  }
  const allPts = (OV.points || []).filter(p => (ovDs==='ALL' || p.ds===ovDs) && (viewMode==='tech' || p.sla));
  ovShown = allPts.filter(p => (ovY==='mw' ? (p.mw && p.mw > 0) : p.out_c > 0));
  const svg = document.getElementById('ov-pareto-svg');
  if(svg){
    const W=960, H=310, L=64, R=28, T=24, B=36, pw=W-L-R, ph=H-T-B;
    const maxY = Math.max(ovY==='mw'?6:500, ...ovShown.map(p=>ovY==='mw'?p.mw:p.out_c)) * 1.12;
    const maxX = Math.max(60, ...ovShown.map(p=>p.user_tps||0)) * 1.08;
    const xAt = v => L + (Math.min(v, maxX) / maxX) * pw;
    const yAt = v => T + ph - (Math.min(v, maxY) / maxY) * ph;
    let out = '';
    for(let g=0; g<=4; g++){
      const y = T + g*ph/4, v = maxY*(1-g/4);
      out += '<line x1="'+L+'" y1="'+y.toFixed(1)+'" x2="'+(W-R)+'" y2="'+y.toFixed(1)+'" stroke="#1e293b" stroke-width="1"/>';
      out += '<text x="'+(L-8)+'" y="'+(y+4).toFixed(1)+'" text-anchor="end" fill="#64748b" font-size="11">'+(ovY==='mw'?v.toFixed(1)+'M':Math.round(v))+'</text>';
    }
    const slaX = xAt(33.3);
    out += '<line x1="'+slaX.toFixed(1)+'" y1="'+T+'" x2="'+slaX.toFixed(1)+'" y2="'+(T+ph)+'" stroke="#fb7185" stroke-width="1.3" stroke-dasharray="5,4"/>';
    out += '<text x="'+(slaX+5).toFixed(1)+'" y="'+(T+13)+'" fill="#fb7185" font-size="11" font-weight="600">30ms SLA (33.3 tok/s/u)</text>';
    out += '<text x="'+(L+pw/2)+'" y="'+(H-8)+'" text-anchor="middle" fill="#94a3b8" font-size="11">单用户交互速率 (tok/s/user，越高越流畅 →)</text>';
    ovShown.forEach((p,i) => {
      const cx = xAt(p.user_tps||0).toFixed(1), cy = yAt(ovY==='mw'?p.mw:p.out_c).toFixed(1);
      out += '<circle cx="'+cx+'" cy="'+cy+'" r="'+(p.sla?6.5:4.5)+'" fill="'+p.color+'" fill-opacity="'+(p.sla?0.92:0.45)+'" stroke="#090f1e" stroke-width="1.6" style="cursor:pointer" onmousemove="showOvTip(event,'+i+')" onmouseleave="hideOvTip()" onclick="jumpToDataset(\\''+p.ds+'\\')"/>';
    });
    svg.innerHTML = out;
  }
  const cnt = document.getElementById('ov-cnt');
  if(cnt) cnt.textContent = '共展示 ' + allPts.length + ' 条认证实测点（' + (viewMode==='tech'?'含超 SLA 探针':'仅 SLA PASS 档') + '）';
  const tb = document.getElementById('ov-tbl-body');
  if(tb){
    tb.innerHTML = allPts.map(p =>
      '<tr><td class="l"><b>'+esc(p.series)+'</b></td><td class="l">'+dsPillHtml(p.ds, p.ds_spec)+'</td>'
      +'<td class="l">'+esc(p.label)+'</td><td><b>'+p.out_c+'</b></td><td>'+(p.mw?p.mw+'M':'—')+'</td>'
      +'<td>'+p.user_tps+'</td><td>'+p.tpot+'ms</td><td>'+p.ttft+'ms</td>'
      +'<td><span class="badge '+(p.sla?'b-P':'b-DRAINING')+'">'+(p.sla?'PASS':'RAW')+'</span></td></tr>'
    ).join('');
  }
  const sbSla = document.getElementById('ov-sla-body');
  const genDocs = (FOR_DOCS && FOR_DOCS.general) || {};
  if(sbSla){
    sbSla.innerHTML = (genDocs.sla_capacity && genDocs.sla_capacity.length ? genDocs.sla_capacity : (OV.sla_capacity || [])).map(r =>
      '<tr><td class="l"><b>'+esc(r.hw)+'</b></td><td class="l">'+esc(r.scene)+'</td><td><span class="badge b-D">'+esc(r.ctx)+'</span></td>'
      +'<td class="l" style="color:var(--muted)">'+esc(r.sla)+'</td><td style="color:#34d399;font-weight:700">'+esc(r.users)+'</td>'
      +'<td style="color:#38bdf8;font-weight:700">'+esc(r.utps)+'</td><td>'+esc(r.pool_mfu||'—')+'</td><td>'+esc(r.decode_mbu||'—')+'</td><td class="l">'+esc(r.goodput)+'</td></tr>'
    ).join('');
  }
  const sbSlo = document.getElementById('ov-slo-body');
  if(sbSlo){
    sbSlo.innerHTML = (OV.slo_zero_timeout || []).map(r =>
      '<tr><td class="l"><b>'+esc(r.scene)+'</b></td>'
      +'<td class="l" style="color:#f87171">'+esc(r.baseline)+'</td>'
      +'<td class="l" style="color:#e2e8f0"><b>'+esc(r.ours)+'</b></td>'
      +'<td class="l"><span class="badge b-P">'+esc(r.badge)+'</span></td></tr>'
    ).join('');
  }
  const gb = document.getElementById('ov-gen-body');
  if(gb){
    gb.innerHTML = (OV.generations || []).map(g =>
      '<tr><td class="l"><b>'+esc(g.dim)+'</b></td><td class="l" style="color:var(--muted)">'+esc(g.v34)+'</td>'
      +'<td class="l" style="color:var(--muted)">'+esc(g.v35_tr)+'</td>'
      +'<td class="l" style="color:#e2e8f0"><b>'+esc(g.nextgen)+'</b></td>'
      +'<td class="l" style="color:#34d399;font-weight:600">'+esc(g.gain)+'</td></tr>'
    ).join('');
  }
  const sb = document.getElementById('doc-sizing-body');
  if(sb){
    sb.innerHTML = (genDocs.sizing_guide && genDocs.sizing_guide.length ? genDocs.sizing_guide : (OV.sizing_guide || [])).map(s =>
      '<tr><td class="l"><b>'+esc(s.profile)+'</b></td><td class="l" style="color:#38bdf8;font-weight:600">'+esc(s.topo)+'</td>'
      +'<td class="l">'+dsPillHtml(s.ds)+'</td><td class="l">'+esc(s.ref)+'</td></tr>'
    ).join('');
  }
  const dg = document.getElementById('doc-ds-grid');
  if(dg){
    dg.innerHTML = (OV.dataset_cards || []).map(c =>
      '<div class="ds-card" id="ds-card-'+c.id+'"><div class="box-head" style="margin-bottom:4px">'
      +'<span class="box-title">'+esc(c.id+' · '+c.name)+'</span><span class="pill-tag">#'+esc(c.anchor)+'</span></div>'
      +'<div style="font-size:12px;color:var(--muted)">'+esc(c.source)+'</div>'
      +'<div class="ds-card-meta"><div><span>输入长度</span><b>'+esc(c.in_len)+'</b></div>'
      +'<div><span>输出长度</span><b>'+esc(c.out_len)+'</b></div><div><span>理论上限 r_oracle</span><b style="color:#34d399">'+esc(c.oracle)+'</b></div></div>'
      +'<div style="font-size:12px;color:#e2e8f0"><b>核心实证：</b>'+esc(c.highlight)+'</div></div>'
    ).join('');
  }
  const bb = document.getElementById('doc-bench-body');
  if(bb){
    const list = (OV.benches || []).filter(b => viewMode==='tech' || b.track==='commercial');
    const bn = document.getElementById('doc-bench-note');
    if(bn) bn.textContent = viewMode==='tech' ? ('已展开全部 '+list.length+' 项双轨基准（商务实景 + 技术诊断）') : ('当前仅展示 '+list.length+' 项商务实景基准（切至「工程诊断」可看技术探针）');
    bb.innerHTML = list.map(b =>
      '<tr><td class="l"><span class="badge '+(b.track==='commercial'?'b-D':'b-DRAINING')+'">'+(b.track==='commercial'?'商务实景':'技术诊断')+'</span></td>'
      +'<td class="l"><b>'+esc(b.name_zh)+'</b><div style="font-size:11px;color:var(--dim);font-family:var(--mono)">'+esc(b.bench_id)+'</div></td>'
      +'<td class="l">'+esc(b.dataset_spec)+'</td><td class="l" style="color:#34d399">'+esc(b.expected_effect)+'</td>'
      +'<td><span class="badge '+(b.status==='live_verified'?'b-P':'b-IDLE')+'">'+esc(b.status)+'</span></td></tr>'
    ).join('');
  }
  const rs = document.getElementById('rd-stage-body');
  if(rs){
    rs.innerHTML = (OV.roadmap_stages || []).map(s =>
      '<tr><td class="l"><b>'+esc(s.stage)+'</b></td><td><span class="badge '+esc(s.cls||'b-D')+'">'+esc(s.status)+'</span></td><td class="l">'+esc(s.detail)+'</td></tr>'
    ).join('');
  }
  const up = OV.upstream_portfolio || {};
  const rpb = document.getElementById('rd-pr-badge');
  if(rpb && up.badge) rpb.textContent = up.badge;
  const rp = document.getElementById('rd-pr-body');
  if(rp){
    rp.innerHTML = (up.rows || []).map(r => {
      const cls = r.state==='merged' ? 'b-P' : (r.state==='official_tracked' ? 'b-SLEEPING' : 'b-D');
      return '<tr><td class="l"><b>'+esc(r.layer)+'</b></td><td class="l"><a href="'+esc(r.url)+'" target="_blank" rel="noopener" style="color:#7dd3fc;text-decoration:none;font-family:var(--mono)">'+esc(r.ref)+'</a></td>'
        +'<td><span class="badge '+cls+'">'+esc(r.state)+'</span></td><td class="l">'+esc(r.title)+'</td></tr>';
    }).join('');
  }
  const ri = document.getElementById('rd-intel-body');
  if(ri){
    ri.innerHTML = (OV.intel_sources || []).map(x =>
      '<tr><td class="l"><b>'+esc(x.group)+'</b></td><td class="l" style="color:#7dd3fc">'+esc(x.sources)+'</td>'
      +'<td class="l">'+esc(x.cadence)+'</td><td class="l">'+esc(x.impact)+'</td></tr>'
    ).join('');
  }
}
"""
