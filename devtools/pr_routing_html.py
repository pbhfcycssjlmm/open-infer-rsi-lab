# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Standalone Interactive Capsule-Pill HTML Renderer for `python3 -m devtools pr-route`.

Generates a zero-CDN, single-file interactive HTML dashboard where:
  - Committers render as wrapping capsule pills (`flex-wrap`) inside each bucket.
  - Clicking any committer capsule copies a clean PLAIN-TEXT IM message (zero
    Markdown symbols like `` ` ``, `**`, `###`, `- `) tailored to the exact PRs
    that committer covers, honoring the Green-only / Include-Pending switch and
    strictly excluding any `🚫` editing PRs.
  - Hovering a capsule highlights covered PR rows; users can check off sent
    committers (persisted in `localStorage`) and switch between ACM-ICPC 7-bucket
    view and per-committer global aggregation view.
"""

from __future__ import annotations

import csv
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import re
from typing import Any


def load_private_directory(path: str | Path) -> dict[str, dict[str, str]]:
    """Load an OPTIONAL local-only GitHub->employee mapping (CSV/TSV/JSON).

    Strictly for local offline hydration; callers must NEVER commit, push, or
    transmit the loaded mapping or hydrated HTML over shared channels.
    Supported columns / keys: 姓名/name, 工号/emp_id, github账号/github,
    github邮箱/email, 部门/department.
    """
    p = Path(path)
    raw_bytes = p.read_bytes()
    text = ""
    for enc in ("utf-8-sig", "utf-8", "gb18030"):
        try:
            text = raw_bytes.decode(enc)
            break
        except UnicodeDecodeError:
            continue
    if not text.strip():
        return {}

    def _norm_entry(rec: dict[str, Any]) -> tuple[str, dict[str, str]] | None:
        clean = {str(k).strip().lower(): str(v).strip() for k, v in rec.items() if k is not None and v is not None}
        gh = (
            clean.get("github账号")
            or clean.get("github")
            or clean.get("github_id")
            or clean.get("github_login")
            or clean.get("login")
            or ""
        ).lstrip("@").strip().lower()
        if not gh:
            return None
        name = clean.get("姓名") or clean.get("name") or ""
        emp_id = clean.get("工号") or clean.get("emp_id") or clean.get("employee_id") or clean.get("id") or ""
        dept = clean.get("部门") or clean.get("department") or clean.get("dept") or ""
        if not name and not emp_id:
            return None
        return gh, {"name": name, "emp_id": emp_id, "department": dept}

    mapping: dict[str, dict[str, str]] = {}
    if p.suffix.lower() == ".json":
        obj = json.loads(text)
        if isinstance(obj, dict):
            for k, v in obj.items():
                if isinstance(v, dict):
                    rec = dict(v)
                    rec.setdefault("github", k)
                    res = _norm_entry(rec)
                    if res:
                        mapping[res[0]] = res[1]
        elif isinstance(obj, list):
            for item in obj:
                if isinstance(item, dict):
                    res = _norm_entry(item)
                    if res:
                        mapping[res[0]] = res[1]
        return mapping

    delim = "\t" if "\t" in text.splitlines()[0] else ","
    for row in csv.DictReader(text.splitlines(), delimiter=delim):
        res = _norm_entry(row)
        if res:
            mapping[res[0]] = res[1]
    return mapping


def strip_markdown_for_im(text: str) -> str:
    """Strip Markdown syntax symbols so IM chat messages read cleanly."""
    cleaned = text.replace("`", "")
    cleaned = re.sub(r"\*\*([^*]+)\*\*", r"\1", cleaned)
    cleaned = re.sub(r"__([^_]+)__", r"\1", cleaned)
    cleaned = re.sub(r"^\s*[-*#>]+\s*", "", cleaned)
    return cleaned.strip()


_HTML_HEAD = """<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Committer PR 一键沟通路由台（ACM-ICPC 最优聚合）</title>
<style>
:root{--bg:#f5f7fb;--card:#ffffff;--ink:#0f172a;--muted:#64748b;--line:#e2e8f0;
--brand:#2563eb;--brand-soft:#eff6ff;--green:#059669;--green-soft:#ecfdf5;
--amber:#d97706;--amber-soft:#fffbeb;--red:#dc2626;--red-soft:#fef2f2;--chip:#f1f5f9;}
*{box-sizing:border-box}
body{margin:0;padding:24px 20px 96px;background:var(--bg);color:var(--ink);
font-family:-apple-system,BlinkMacSystemFont,"Segoe UI","PingFang SC","Microsoft YaHei",sans-serif;line-height:1.5}
.wrap{max-width:1180px;margin:0 auto}
header{background:var(--card);border:1px solid var(--line);border-radius:16px;padding:20px 24px;
box-shadow:0 2px 10px rgba(15,23,42,.04);margin-bottom:18px}
h1{margin:0 0 8px;font-size:21px;font-weight:700;letter-spacing:-.2px}
.sub{color:var(--muted);font-size:13px;margin:0 0 12px}
.head-top{display:flex;flex-wrap:wrap;gap:10px;align-items:center;justify-content:space-between;margin-bottom:6px}
.ts-pill{display:inline-flex;align-items:center;gap:6px;padding:4px 12px;border-radius:999px;
background:#eef2ff;border:1px solid #c7d2fe;color:#3730a3;font-size:12px;font-weight:600}
.ts-dot{width:8px;height:8px;border-radius:50%;background:#10b981;display:inline-block}
.toolbar{display:flex;flex-wrap:wrap;gap:10px;align-items:center;justify-content:space-between}
.controls{display:flex;flex-wrap:wrap;gap:8px;align-items:center}
.tab,.toggle-btn{border:1px solid var(--line);background:#fff;color:var(--ink);border-radius:999px;
padding:6px 14px;font-size:13px;cursor:pointer;transition:.15s;font-weight:500}
.tab.active{background:var(--brand);border-color:var(--brand);color:#fff}
.toggle-btn.on{background:var(--green-soft);border-color:#6ee7b7;color:var(--green)}
.legend{display:flex;flex-wrap:wrap;gap:10px;font-size:12px;color:var(--muted);margin-top:12px}
.badge{display:inline-flex;align-items:center;gap:4px;padding:2px 9px;border-radius:999px;font-size:12px;font-weight:600}
.b-ok{background:var(--green-soft);color:var(--green)}
.b-pend{background:var(--amber-soft);color:var(--amber)}
.b-stop{background:var(--red-soft);color:var(--red)}
.b-meta{background:var(--brand-soft);color:var(--brand)}
.b-gray{background:#e2e8f0;color:#64748b;border:1px solid #cbd5e1}
.b-triton{background:#f3e8ff;color:#6d28d9;border:1px solid #d8b4fe}
.triton-ico{display:inline-flex;align-items:center;justify-content:center;width:18px;height:18px;flex-shrink:0;vertical-align:middle}
.cm-badge{display:inline-flex;align-items:center;font-size:13px;line-height:1}
.pr-tag{display:inline-flex;align-items:center;gap:3px;padding:1px 7px;border-radius:999px;
font-size:11px;font-weight:700;white-space:nowrap;flex-shrink:0}
.pr-tag.stage2{background:#ecfdf5;color:#047857;border:1px solid #6ee7b7}
.pr-tag.generic{background:#f1f5f9;color:#475569;border:1px solid #cbd5e1}
.pr-tag.withdrawn{background:#e2e8f0;color:#64748b;border:1px solid #cbd5e1}
.card.archived{background:#f8fafc;border-color:#cbd5e1;opacity:.92}
.grid{display:grid;grid-template-columns:1fr;gap:14px}
.card{background:var(--card);border:1px solid var(--line);border-radius:14px;padding:18px 20px;
box-shadow:0 1px 4px rgba(15,23,42,.03)}
.card-head{display:flex;flex-wrap:wrap;gap:8px;align-items:center;justify-content:space-between;margin-bottom:12px}
.card-title{font-size:16px;font-weight:700}
.pr-list{list-style:none;margin:0 0 14px;padding:0;display:flex;flex-direction:column;gap:6px}
.pr-row{display:flex;align-items:flex-start;gap:8px;padding:7px 10px;border-radius:9px;
border:1px solid transparent;background:#fafcff;font-size:13px;transition:.15s;cursor:pointer}
.pr-row:hover{border-color:#cbd5e1;background:#f8fafc}
.pr-row.hl{background:var(--brand-soft);border-color:#93c5fd}
.pr-row.sel{background:var(--amber-soft);border-color:#f59e0b;box-shadow:0 0 0 2px rgba(245,158,11,.22)}
.pr-row.dim{opacity:.38}
.pr-row.blocked{background:var(--red-soft);border-color:#fecaca}
.pr-row.withdrawn{background:#f1f5f9;border-color:#e2e8f0;color:#64748b;cursor:default}
.pr-row.withdrawn:hover{background:#f1f5f9;border-color:#e2e8f0}
.pr-row.withdrawn .pr-link{color:#64748b;text-decoration:line-through}
.pr-row.withdrawn .pr-sum{color:#64748b}
.pr-link{color:var(--brand);font-weight:600;text-decoration:none;white-space:nowrap}
.pr-link:hover{text-decoration:underline}
.pr-sum{color:#334155;flex:1}
.pills-label{font-size:12px;color:var(--muted);margin:0 0 8px;font-weight:600}
.pills{display:flex;flex-wrap:wrap;gap:8px;align-items:center}
.pill{display:inline-flex;align-items:center;gap:6px;padding:6px 12px;border-radius:999px;
border:1px solid #cbd5e1;background:#fff;color:var(--ink);font-size:13px;cursor:pointer;
transition:all .15s;user-select:none}
.pill:hover{border-color:var(--brand);background:var(--brand-soft);transform:translateY(-1px)}
.pill.all{border-color:#3b82f6;background:var(--brand-soft);color:#1d4ed8;font-weight:600}
.pill.fb{border-style:dashed;color:#475569;background:#f8fafc}
.pill.sent{background:var(--green-soft);border-color:#34d399;color:var(--green)}
.pill.hl{background:#fef3c7;border-color:#d97706;color:#92400e;font-weight:700;
box-shadow:0 0 0 3px rgba(245,158,11,.28);transform:translateY(-1px)}
.pill.dim{opacity:.28}
.pill.copied{background:#16a34a;border-color:#16a34a;color:#fff}
.pill.withdrawn{background:#e2e8f0;border-color:#cbd5e1;color:#64748b;cursor:default;opacity:.85}
.pill.withdrawn:hover{background:#e2e8f0;border-color:#cbd5e1;transform:none}
.pill.withdrawn a{color:#475569;font-weight:600;text-decoration:line-through}
.pill.withdrawn a:hover{text-decoration:underline}
.pill .cnt{font-size:11px;padding:1px 6px;border-radius:999px;background:rgba(15,23,42,.08);font-weight:600}
.pill.copied .cnt{background:rgba(255,255,255,.25);color:#fff}
.pill .chk{font-size:11px;opacity:.65;margin-left:2px}
.pill .find-btn{font-size:11px;padding:1px 7px;border-radius:999px;background:#fef3c7;color:#92400e;
border:1px solid #fcd34d;font-weight:600;cursor:pointer;margin-left:2px}
.pill .find-btn:hover{background:#fde68a}
.pill .find-btn.copied{background:#16a34a;color:#fff;border-color:#16a34a}
.toast{position:fixed;left:50%;bottom:28px;transform:translate(-50%,16px) scale(.94);
background:#0f172a;color:#fff;padding:10px 18px;border-radius:999px;font-size:13px;font-weight:600;
box-shadow:0 10px 28px rgba(15,23,42,.28);opacity:0;pointer-events:none;z-index:99;
transition:opacity .2s ease,transform .24s cubic-bezier(.22,1,.36,1);display:flex;align-items:center;gap:8px}
.toast.show{opacity:1;transform:translate(-50%,0) scale(1)}
.toast-dot{width:8px;height:8px;border-radius:50%;background:#4ade80}
.note-box{margin-top:16px;padding:14px 18px;border-radius:12px;background:#fff;border:1px solid var(--line);
font-size:12.5px;color:var(--muted)}
</style>
</head>
"""


_HTML_BODY_SHELL = """<body>
<svg width="0" height="0" style="position:absolute" aria-hidden="true">
  <defs>
    <mask id="triton-cutout-t">
      <rect width="18" height="18" fill="white"/>
      <text x="9" y="13.4" text-anchor="middle" font-size="12.5" font-weight="900" font-family="-apple-system,BlinkMacSystemFont,Segoe UI,Arial,sans-serif" fill="black">T</text>
    </mask>
  </defs>
</svg>
<div class="wrap">
  <header>
    <div class="head-top">
      <h1>Committer PR 一键沟通路由台（ACM-ICPC 最优聚合）</h1>
      <span class="ts-pill"><span class="ts-dot"></span><span id="refresh-ts"></span></span>
    </div>
    <p class="sub" id="meta-line"></p>
    <div class="toolbar">
      <div class="controls">
        <button class="tab active" id="tab-bucket" onclick="setView('bucket')">按分桶视图</button>
        <button class="tab" id="tab-person" onclick="setView('person')">按 Committer 全局聚合视图</button>
      </div>
      <div class="controls">
        <button class="toggle-btn on" id="btn-green-only" onclick="toggleGreenOnly()">当前：只复制已绿 ✅（点击切含 ⏳）</button>
        <label class="toggle-btn" title="纯浏览器本地内存读取，绝不上传">导入本地人员映射(JSON/CSV)<input type="file" id="dir-file" accept=".json,.csv,.tsv" style="display:none" onchange="loadLocalDirFile(this)"></label>
        <button class="toggle-btn" onclick="clearSent()">清空已发打勾</button>
      </div>
    </div>
    <div class="legend">
      <span class="badge b-ok">✅ 已全绿 · 可直接复制</span>
      <span class="badge b-pend">⏳ 代码已稳 · CI 运行中（可切换包含）</span>
      <span class="badge b-stop">🚫 改代码中 · 一键复制自动跳过</span>
      <span class="badge b-gray">⚪ 已关闭·停止演进（灰药丸 · 不参与筛选与复制）</span>
      <span class="badge b-triton"><span class="triton-ico"><svg width="16" height="16" viewBox="0 0 18 18" aria-hidden="true"><circle cx="9" cy="9" r="8.5" fill="#6d28d9" mask="url(#triton-cutout-t)"/></svg></span> Triton算子（强制走 triton_operators.md 规范）</span>
      <span class="badge b-meta">📋 有专门登记表格（@freyfwt）</span>
      <span class="badge b-meta">💡 点击胶囊 = 复制纯文本话术（零 Markdown）</span>
      <span class="badge b-pend">👆 点击 PR 行 = 金色高亮可找的 Committer</span>
    </div>
  </header>
  <div class="grid" id="content"></div>
  <div class="note-box" id="footnote"></div>
</div>
<div class="toast" id="toast"><span class="toast-dot"></span><span id="toast-msg"></span></div>
<script src="./__SIDECAR_JS__" onerror="void 0"></script>
__APP_SCRIPT_TAG__
</body>
</html>
"""


_APP_JS_TMPL = r"""const DATA = __DATA_JSON__;
let PRIVATE_DIR = Object.assign({}, DATA.private_dir || {}, window.__INFER_RSI_PRIVATE_COMMITTER_DIR__ || {});
let viewMode = 'bucket';
let greenOnly = true;
let toastTimer = null;
const SENT_KEY = 'infer_rsi_pr_route_sent_v1';
let sentMap = {};
try { sentMap = JSON.parse(localStorage.getItem(SENT_KEY) || '{}'); } catch (e) {}

function saveSent() { try { localStorage.setItem(SENT_KEY, JSON.stringify(sentMap)); } catch (e) {} }
function clearSent() { sentMap = {}; saveSent(); render(); }
function lookupPerson(login) {
  return PRIVATE_DIR[(login || '').replace(/^@/, '').toLowerCase()] || null;
}
function showToast(msg) {
  const el = document.getElementById('toast');
  document.getElementById('toast-msg').textContent = msg;
  el.classList.add('show');
  if (toastTimer) clearTimeout(toastTimer);
  toastTimer = setTimeout(() => el.classList.remove('show'), 2200);
}
async function writeClipboard(txt) {
  try { await navigator.clipboard.writeText(txt); } catch (e) {
    const ta = document.createElement('textarea'); ta.value = txt; document.body.appendChild(ta);
    ta.select(); document.execCommand('copy'); document.body.removeChild(ta);
  }
}
function loadLocalDirFile(input) {
  const file = input.files && input.files[0];
  if (!file) return;
  const reader = new FileReader();
  reader.onload = () => {
    const txt = String(reader.result || '');
    const added = {};
    try {
      if (file.name.toLowerCase().endsWith('.json')) {
        const obj = JSON.parse(txt);
        const list = Array.isArray(obj) ? obj : Object.entries(obj).map(([k, v]) => Object.assign({github: k}, v));
        list.forEach(r => {
          const gh = String(r['github账号'] || r.github || r.login || '').replace(/^@/, '').trim().toLowerCase();
          if (gh) added[gh] = { name: r['姓名'] || r.name || '', emp_id: r['工号'] || r.emp_id || '', department: r['部门'] || r.department || '' };
        });
      } else {
        const lines = txt.split(/\r?\n/).filter(Boolean);
        const sep = lines[0].includes('\t') ? '\t' : ',';
        const hdr = lines[0].split(sep).map(s => s.trim().replace(/^"|"$/g, '').toLowerCase());
        lines.slice(1).forEach(line => {
          const cols = line.split(sep).map(s => s.trim().replace(/^"|"$/g, ''));
          const rec = {}; hdr.forEach((h, i) => { rec[h] = cols[i] || ''; });
          const gh = String(rec['github账号'] || rec.github || rec.login || '').replace(/^@/, '').toLowerCase();
          if (gh) added[gh] = { name: rec['姓名'] || rec.name || '', emp_id: rec['工号'] || rec.emp_id || '', department: rec['部门'] || rec.department || '' };
        });
      }
      PRIVATE_DIR = Object.assign({}, PRIVATE_DIR, added);
      render();
      showToast(`已在本地加载 ${Object.keys(added).length} 条人员映射（仅浏览器内存）`);
    } catch (e) { showToast('解析本地映射文件失败，请检查 JSON/CSV 格式'); }
  };
  reader.readAsText(file, 'utf-8');
}
async function copyText(txt, label, pillEl) {
  if (!txt) { showToast('当前筛选下没有可复制的 PR（可切右上角含 ⏳）'); return; }
  await writeClipboard(txt);
  showToast('已复制：' + label);
  if (pillEl) {
    pillEl.classList.add('copied');
    setTimeout(() => pillEl.classList.remove('copied'), 950);
  }
}
function makeCommitterPill(committer, scopeText, sendableCount, key, coveredPRs, repo, extraClass, onAfterClick) {
  const info = lookupPerson(committer);
  const btn = document.createElement('button');
  btn.className = 'pill ' + extraClass + (sentMap[key] ? ' sent' : '');
  btn.dataset.committer = committer;
  btn.dataset.prs = coveredPRs.map(p => String(p.num)).join(',');
  const labelSpan = document.createElement('span');
  labelSpan.textContent = info && (info.name || info.emp_id) ? `${info.name} (@${committer})` : `@${committer}`;
  btn.appendChild(labelSpan);
  const cmBadge = (DATA.committer_badges || {})[String(committer || '').toLowerCase()];
  if (cmBadge && cmBadge.emoji) {
    const bSpan = document.createElement('span');
    bSpan.className = 'cm-badge';
    bSpan.textContent = cmBadge.emoji;
    bSpan.title = cmBadge.title || '';
    btn.appendChild(bSpan);
  }
  const cntSpan = document.createElement('span');
  cntSpan.className = 'cnt';
  cntSpan.textContent = `${scopeText} · 可发${sendableCount}`;
  btn.appendChild(cntSpan);
  if (info && (info.name || info.emp_id)) {
    const findStr = [info.name, info.emp_id].filter(Boolean).join(' ');
    const fb = document.createElement('span');
    fb.className = 'find-btn';
    fb.textContent = `找人 ${info.emp_id || info.name}`;
    fb.title = `点击复制：${findStr}` + (info.department ? `（${info.department}）` : '');
    fb.onclick = (ev) => {
      ev.stopPropagation();
      copyText(findStr, `找人 ${findStr}`, fb);
    };
    btn.appendChild(fb);
  }
  const chk = document.createElement('span');
  chk.className = 'chk';
  chk.textContent = sentMap[key] ? '✓' : '○';
  chk.title = '点击切换已联系打勾';
  chk.onclick = (ev) => { ev.stopPropagation(); sentMap[key] = !sentMap[key]; saveSent(); render(); };
  btn.appendChild(chk);
  const deptTip = info && info.department ? ` | 部门: ${info.department}` : '';
  const badgeTip = cmBadge && cmBadge.title ? ` | ${cmBadge.emoji} ${cmBadge.title}` : '';
  btn.title = coveredPRs.map(p => '#' + p.num).join(' ') + deptTip + badgeTip;
  btn.onclick = () => {
    const msg = buildPlainMessage(repo, coveredPRs);
    const n = filterPRs(coveredPRs).length;
    copyText(msg, `@${committer}（${n} 项纯文本 PR 话术）`, btn);
    if (onAfterClick) onAfterClick();
  };
  return btn;
}
function setView(m) {
  viewMode = m;
  document.getElementById('tab-bucket').classList.toggle('active', m === 'bucket');
  document.getElementById('tab-person').classList.toggle('active', m === 'person');
  render();
}
function toggleGreenOnly() {
  greenOnly = !greenOnly;
  const b = document.getElementById('btn-green-only');
  b.classList.toggle('on', greenOnly);
  b.textContent = greenOnly ? '当前：只复制已绿 ✅（点击切含 ⏳）' : '当前：包含运行中 ⏳（点击切仅 ✅）';
  render();
}
function filterPRs(prs) {
  return prs.filter(p => !p.withdrawn && p.icon !== '🚫' && p.icon !== '⚪' && (!greenOnly || p.icon === '✅'));
}
function buildPlainMessage(repo, prs) {
  const list = filterPRs(prs);
  if (!list.length) return '';
  const allGreen = list.every(p => p.icon === '✅');
  const ciNote = allGreen ? 'ci-basic 已全绿' : '代码已稳并补齐单测和 release note';
  const head = list.length === 1
    ? `你好，这边有 1 个 ${repo} PR 已 rebase 至最新 main（${ciNote}），烦请方便时帮忙 Review，认可的话烦请点个 Approve，非常感谢！`
    : `你好，这边有 ${list.length} 个 ${repo} PR 已 rebase 至最新 main（${ciNote}），烦请方便时帮忙 Review，认可的话烦请点个 Approve，非常感谢！`;
  const items = list.map((p, i) => {
    const tag = p.icon === '⏳' ? '（CI 运行中）' : '';
    return `${i + 1}. https://github.com/${repo}/pull/${p.num}\n   ${p.plain_summary}${tag}`;
  });
  return head + '\n\n' + items.join('\n');
}
function highlightBucket(bid, nums) {
  const set = new Set(nums);
  document.querySelectorAll(`[data-bucket="${bid}"] .pr-row`).forEach(el => {
    const n = Number(el.dataset.pr);
    el.classList.toggle('hl', set.has(n));
    el.classList.toggle('dim', nums.length > 0 && !set.has(n));
  });
}
function selectPR(card, prNum) {
  const target = String(prNum);
  const cur = card.dataset.selectedPr || '';
  const next = cur === target ? '' : target;
  card.dataset.selectedPr = next;
  card.querySelectorAll('.pr-row').forEach(el => {
    el.classList.toggle('sel', next !== '' && String(el.dataset.pr) === next);
  });
  card.querySelectorAll('.pill').forEach(btn => {
    if (!next) {
      btn.classList.remove('hl', 'dim');
      return;
    }
    const nums = (btn.dataset.prs || '').split(',').filter(Boolean);
    const match = nums.includes(next);
    btn.classList.toggle('hl', match);
    btn.classList.toggle('dim', !match);
  });
}
function wirePRRows(card) {
  card.querySelectorAll('.pr-row:not(.withdrawn)').forEach(li => {
    li.title = '点击金色高亮可审核此 PR 的 Committer（再点取消）';
    li.onclick = (ev) => {
      if (ev.target && ev.target.closest('a')) return;
      if (li.dataset.pr) selectPR(card, li.dataset.pr);
    };
  });
}
function appendWithdrawnSection(card, withdrawnList, repo) {
  if (!withdrawnList || !withdrawnList.length) return;
  const lbl = document.createElement('div');
  lbl.className = 'pills-label';
  lbl.style.marginTop = '10px';
  lbl.textContent = '已关闭 · 停止演进（灰药丸 · 已留存本地，不参与 Committer 筛选与复制）：';
  card.appendChild(lbl);
  const pills = document.createElement('div');
  pills.className = 'pills';
  withdrawnList.forEach(wp => {
    const sp = document.createElement('span');
    sp.className = 'pill withdrawn';
    sp.title = wp.close_reason || '已关闭，不参与筛选';
    sp.innerHTML = `<span>⚪</span><a target="_blank" href="https://github.com/${repo}/pull/${wp.num}">#${wp.num}</a>`
      + `<span class="cnt">已关闭·不演进</span>`;
    pills.appendChild(sp);
  });
  card.appendChild(pills);
}
function render() {
  document.getElementById('refresh-ts').textContent = '最后刷新：' + DATA.refreshed_at;
  const tabB = document.getElementById('tab-bucket');
  if (tabB) {
    tabB.textContent = DATA.group_by === 'domain'
      ? `按上游领域 ${DATA.buckets.length} 桶视图`
      : `按最省人 ${DATA.buckets.length} 桶视图`;
  }
  const wCnt = (DATA.withdrawn_prs || []).length;
  const wTxt = wCnt ? ` ｜ ⚪ ${wCnt} 项已关闭不演进（不参与筛选）` : '';
  document.getElementById('meta-line').textContent =
    `${DATA.repo} ｜ 共 ${DATA.total_prs} 项活跃 PR（${DATA.green_prs} 项 ✅ 已绿）${wTxt} ｜ `
    + `ACM-ICPC 精确最小集合覆盖 k* = ${DATA.k_star} 桶，Dinic/MCMF 最优单人最大负载 L* = ${DATA.l_star} ｜ `
    + `严格遵守 Stage 1 仅求 Review & Approve（未 Approve 绝不讨 ready-precise）`;
  const box = document.getElementById('content');
  box.innerHTML = '';
  if (viewMode === 'bucket') renderBuckets(box); else renderByPerson(box);
  renderExtraSections(box);
  document.getElementById('footnote').innerHTML = DATA.footnote_html || '';
}
function renderPRTags(tags) {
  if (!tags || !tags.length) return '';
  return tags.map(t => {
    const low = String(t).toLowerCase();
    if (low.includes('triton')) {
      return '<span class="triton-ico" title="Triton 算子 PR（强制走 triton_operators.md 规范）">'
        + '<svg width="18" height="18" viewBox="0 0 18 18" aria-label="Triton">'
        + '<circle cx="9" cy="9" r="8.5" fill="#6d28d9" mask="url(#triton-cutout-t)"/></svg></span>';
    }
    const cls = (low.includes('approve') || low.includes('ready-precise')) ? 'stage2' : 'generic';
    const prefix = cls === 'stage2' ? '🎉 ' : '';
    return `<span class="pr-tag ${cls}">${prefix}${t}</span>`;
  }).join('');
}
function renderExtraSections(box) {
  (DATA.extra_sections || []).forEach((sec, si) => {
    const card = document.createElement('div'); card.className = 'card';
    card.innerHTML = `<div class="card-head"><div class="card-title">${sec.title}</div>`
      + `<span class="badge b-ok">${sec.prs.length} 项</span></div>`;
    const ul = document.createElement('ul'); ul.className = 'pr-list';
    sec.prs.forEach(p => {
      const li = document.createElement('li'); li.className = 'pr-row' + (p.icon === '🚫' ? ' blocked' : '');
      li.dataset.pr = p.num;
      li.innerHTML = `<span>${p.icon}</span><a class="pr-link" target="_blank" href="https://github.com/${sec.repo}/pull/${p.num}">#${p.num}</a>`
        + renderPRTags(p.tags)
        + `<span class="pr-sum">${p.plain_summary}</span>`;
      ul.appendChild(li);
    });
    card.appendChild(ul);
    const pills = document.createElement('div'); pills.className = 'pills';
    sec.prs.forEach(p => {
      (p.committers || []).forEach(name => {
        const key = `ex${si}:${p.num}:${name}`;
        const sendable = filterPRs([p]).length;
        const btn = makeCommitterPill(name, `#${p.num}`, sendable, key, [p], sec.repo, 'all', null);
        pills.appendChild(btn);
      });
    });
    card.appendChild(pills);
    wirePRRows(card);
    box.appendChild(card);
  });
}
function renderBuckets(box) {
  DATA.buckets.forEach(b => {
    const prMap = Object.fromEntries(b.prs.map(p => [p.num, p]));
    const wList = b.withdrawn_prs || [];
    const allArchived = b.prs.length === 0 && wList.length > 0;
    const card = document.createElement('div');
    card.className = 'card' + (allArchived ? ' archived' : '');
    card.dataset.bucket = b.bucket_id;
    const okCnt = b.prs.filter(p => p.icon === '✅').length;
    const headBadge = allArchived
      ? `<span class="badge b-gray">⚪ 已全部关闭（${wList.length} 项 · 不参与筛选）</span>`
      : `<span class="badge ${okCnt===b.prs.length?'b-ok':'b-meta'}">${okCnt}/${b.prs.length} ✅</span>`
        + (wList.length ? ` <span class="badge b-gray">⚪ ${wList.length} 已关闭</span>` : '');
    card.innerHTML = `<div class="card-head"><div class="card-title">Bucket ${b.bucket_id} · ${b.label}</div>`
      + `<div>${headBadge}</div></div>`;
    const ul = document.createElement('ul'); ul.className = 'pr-list';
    b.prs.forEach(p => {
      const li = document.createElement('li');
      li.className = 'pr-row' + (p.icon === '🚫' ? ' blocked' : '');
      li.dataset.pr = p.num;
      li.innerHTML = `<span>${p.icon}</span><a class="pr-link" target="_blank" href="https://github.com/${DATA.repo}/pull/${p.num}">#${p.num}</a>`
        + renderPRTags(p.tags)
        + `<span class="pr-sum">${p.plain_summary}</span>`;
      ul.appendChild(li);
    });
    wList.forEach(wp => {
      const li = document.createElement('li');
      li.className = 'pr-row withdrawn';
      li.title = wp.close_reason || '已关闭，不参与筛选';
      li.innerHTML = `<span>⚪</span><a class="pr-link" target="_blank" href="https://github.com/${DATA.repo}/pull/${wp.num}">#${wp.num}</a>`
        + `<span class="pr-tag withdrawn">已关闭·不参与筛选</span>`
        + `<span class="pr-sum">${wp.plain_summary}</span>`;
      ul.appendChild(li);
    });
    card.appendChild(ul);
    if (b.candidates && b.candidates.length) {
      const lbl = document.createElement('div'); lbl.className = 'pills-label';
      lbl.textContent = '可沟通候选人（点击胶囊一键复制对应纯文本话术，悬停高亮覆盖 PR）：';
      card.appendChild(lbl);
      const pills = document.createElement('div'); pills.className = 'pills';
      b.candidates.forEach(c => {
        const covered = c.pr_nums.map(n => prMap[n]).filter(Boolean);
        const sendable = filterPRs(covered);
        const key = `b${b.bucket_id}:${c.committer}`;
        const scope = (c.is_all ? 'all' : `${c.pr_nums.length}项`) + (c.is_fallback ? ' 兜底' : '');
        const extraCls = (c.is_all ? 'all ' : '') + (c.is_fallback ? 'fb' : '');
        const btn = makeCommitterPill(c.committer, scope, sendable.length, key, covered, DATA.repo, extraCls, null);
        btn.onmouseenter = () => highlightBucket(b.bucket_id, c.pr_nums);
        btn.onmouseleave = () => highlightBucket(b.bucket_id, []);
        pills.appendChild(btn);
      });
      card.appendChild(pills);
    }
    appendWithdrawnSection(card, wList, DATA.repo);
    wirePRRows(card);
    box.appendChild(card);
  });
  if (DATA.group_by !== 'domain' && (DATA.withdrawn_prs || []).length) {
    const wCard = document.createElement('div');
    wCard.className = 'card archived';
    wCard.innerHTML = `<div class="card-head"><div class="card-title">已关闭 · 停止演进 PR（留存本地）</div>`
      + `<span class="badge b-gray">⚪ ${DATA.withdrawn_prs.length} 项 · 不参与筛选</span></div>`;
    appendWithdrawnSection(wCard, DATA.withdrawn_prs, DATA.repo);
    box.appendChild(wCard);
  }
}
function renderByPerson(box) {
  const allPRs = {};
  const byPerson = {};
  DATA.buckets.forEach(b => {
    b.prs.forEach(p => { allPRs[p.num] = p; });
    b.candidates.forEach(c => {
      if (c.is_fallback) return;
      if (!byPerson[c.committer]) byPerson[c.committer] = new Set();
      c.pr_nums.forEach(n => byPerson[c.committer].add(n));
    });
  });
  const card = document.createElement('div'); card.className = 'card';
  card.innerHTML = '<div class="card-head"><div class="card-title">按单个 Committer 全量覆盖（跨桶一次打包，点击胶囊复制纯文本并展开清单）</div></div>';
  const pills = document.createElement('div'); pills.className = 'pills';
  const detail = document.createElement('ul'); detail.className = 'pr-list'; detail.style.marginTop = '14px';
  Object.entries(byPerson)
    .map(([name, set]) => [name, Array.from(set).sort((a,b)=>a-b)])
    .sort((a,b) => b[1].length - a[1].length || a[0].localeCompare(b[0]))
    .forEach(([name, nums]) => {
      const prs = nums.map(n => allPRs[n]).filter(Boolean);
      const sendable = filterPRs(prs);
      const key = `global:${name}`;
      const btn = makeCommitterPill(name, `共${nums.length}项`, sendable.length, key, prs, DATA.repo, nums.length >= 6 ? 'all' : '', () => {
        detail.innerHTML = '';
        prs.forEach(p => {
          const li = document.createElement('li'); li.className = 'pr-row' + (p.icon === '🚫' ? ' blocked' : '');
          li.dataset.pr = p.num;
          li.innerHTML = `<span>${p.icon}</span><a class="pr-link" target="_blank" href="https://github.com/${DATA.repo}/pull/${p.num}">#${p.num}</a>`
            + `<span class="pr-sum">${p.plain_summary}</span>`;
          detail.appendChild(li);
        });
        wirePRRows(card);
      });
      pills.appendChild(btn);
    });
  card.appendChild(pills);
  card.appendChild(detail);
  appendWithdrawnSection(card, DATA.withdrawn_prs || [], DATA.repo);
  box.appendChild(card);
}
render();
"""


def _build_routing_payload(
    plan: dict[str, Any],
    *,
    repo_slug: str = "vllm-project/vllm-ascend",
    refreshed_at: str | None = None,
    extra_sections: list[dict[str, Any]] | None = None,
    footnote_html: str = "",
    private_directory: dict[str, dict[str, str]] | None = None,
) -> dict[str, Any]:
    if not refreshed_at:
        cst = timezone(timedelta(hours=8))
        refreshed_at = datetime.now(cst).strftime("%Y-%m-%d %H:%M:%S CST (UTC+8)")
    clean_extras: list[dict[str, Any]] = []
    for sec in extra_sections or []:
        clean_extras.append(
            {
                "title": sec["title"],
                "repo": sec["repo"],
                "prs": [
                    {
                        "num": int(p["num"]),
                        "icon": p.get("icon", "✅"),
                        "plain_summary": strip_markdown_for_im(p.get("summary") or p.get("title") or ""),
                        "tags": list(p.get("tags") or []),
                        "committers": list(p.get("committers") or []),
                    }
                    for p in sec.get("prs", [])
                ],
            }
        )
    return {
        "repo": repo_slug,
        "group_by": plan.get("group_by", "algo"),
        "refreshed_at": refreshed_at,
        "total_prs": plan["total_prs"],
        "green_prs": plan["green_prs"],
        "withdrawn_prs": [
            {
                "num": int(wp["num"]),
                "icon": "⚪",
                "withdrawn": True,
                "plain_summary": strip_markdown_for_im(wp.get("summary") or wp.get("title") or ""),
                "close_reason": strip_markdown_for_im(wp.get("close_reason") or ""),
                "tags": list(wp.get("tags") or []),
            }
            for wp in plan.get("withdrawn_prs") or []
        ],
        "k_star": plan["optimal_min_buckets_k_star"],
        "l_star": plan["optimal_min_max_load_l_star"],
        "committer_badges": {
            "freyfwt": {
                "emoji": "📋",
                "title": "有专门的登记表格（发消息/同步前请先填写登记表）",
            },
        },
        "extra_sections": clean_extras,
        "footnote_html": footnote_html,
        "private_dir": private_directory or {},
        "buckets": [
            {
                "bucket_id": b["bucket_id"],
                "label": b.get("label") or f"Bucket {b['bucket_id']}",
                "prs": [
                    {
                        "num": pr["num"],
                        "icon": pr["icon"],
                        "plain_summary": strip_markdown_for_im(pr.get("summary") or pr.get("title") or ""),
                        "tags": list(pr.get("tags") or []),
                    }
                    for pr in b["prs"]
                ],
                "withdrawn_prs": [
                    {
                        "num": int(wp["num"]),
                        "icon": "⚪",
                        "withdrawn": True,
                        "plain_summary": strip_markdown_for_im(wp.get("summary") or wp.get("title") or ""),
                        "close_reason": strip_markdown_for_im(wp.get("close_reason") or ""),
                        "tags": list(wp.get("tags") or []),
                    }
                    for wp in b.get("withdrawn_prs") or []
                ],
                "candidates": b.get("candidates", []),
            }
            for b in plan["buckets"]
        ],
    }


def render_committer_routing_assets(
    plan: dict[str, Any],
    *,
    repo_slug: str = "vllm-project/vllm-ascend",
    refreshed_at: str | None = None,
    extra_sections: list[dict[str, Any]] | None = None,
    footnote_html: str = "",
    private_directory: dict[str, dict[str, str]] | None = None,
    js_filename: str = "committer_pr_contact_list.js",
    sidecar_filename: str = "committer_private_directory.js",
) -> tuple[str, str]:
    """Render split (HTML shell, app JS) assets cleanly separated from optional private sidecar."""
    payload = _build_routing_payload(
        plan,
        repo_slug=repo_slug,
        refreshed_at=refreshed_at,
        extra_sections=extra_sections,
        footnote_html=footnote_html,
        private_directory=private_directory,
    )
    safe_json = json.dumps(payload, ensure_ascii=False).replace("</", "<\\/")
    app_js = _APP_JS_TMPL.replace("__DATA_JSON__", safe_json)
    script_tag = f'<script src="./{js_filename}"></script>'
    html_shell = (
        _HTML_HEAD
        + _HTML_BODY_SHELL.replace("__SIDECAR_JS__", sidecar_filename).replace("__APP_SCRIPT_TAG__", script_tag)
    )
    return html_shell, app_js


def render_committer_routing_html(
    plan: dict[str, Any],
    *,
    repo_slug: str = "vllm-project/vllm-ascend",
    refreshed_at: str | None = None,
    extra_sections: list[dict[str, Any]] | None = None,
    footnote_html: str = "",
    private_directory: dict[str, dict[str, str]] | None = None,
    sidecar_filename: str = "committer_private_directory.js",
) -> str:
    """Render single-file inline interactive capsule-pill HTML page with plain-text IM copy."""
    _, app_js = render_committer_routing_assets(
        plan,
        repo_slug=repo_slug,
        refreshed_at=refreshed_at,
        extra_sections=extra_sections,
        footnote_html=footnote_html,
        private_directory=private_directory,
        sidecar_filename=sidecar_filename,
    )
    inline_tag = f"<script>\n{app_js}</script>"
    return (
        _HTML_HEAD
        + _HTML_BODY_SHELL.replace("__SIDECAR_JS__", sidecar_filename).replace("__APP_SCRIPT_TAG__", inline_tag)
    )
