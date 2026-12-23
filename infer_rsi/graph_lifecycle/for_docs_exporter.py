# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Zero-CDN Browser & CLI Markdown-Series `.zip` Exporter for `《For》` SSOT Data.

Maintains ONE single source of truth (`docs/for_docs_data.js`) powering the Live
Console info pages, and renders/packages downloadable Markdown document series on
demand as `for_docs_export_YYYYMMDD_HHMM.zip` (timestamp accurate to the minute).
"""
from __future__ import annotations

from datetime import datetime
import io
import json
from pathlib import Path
from typing import Any
import zipfile

_JS_EXPORTER = r"""// Auto-generated zero-dependency Markdown series -> .zip exporter (CRC32 + STORE).
// Exports single-source `window.FOR_DOCS_DATA` into `for_docs_export_YYYYMMDD_HHMM.zip`.
(function(root){
  const CRC_TBL = new Uint32Array(256);
  for(let i=0;i<256;i++){
    let c=i; for(let k=0;k<8;k++) c=(c&1)?(0xedb88320^(c>>>1)):(c>>>1);
    CRC_TBL[i]=c>>>0;
  }
  function crc32(u8){
    let c=0xffffffff;
    for(let i=0;i<u8.length;i++) c=CRC_TBL[(c^u8[i])&0xff]^(c>>>8);
    return (c^0xffffffff)>>>0;
  }
  function u16(v){ return [v&0xff, (v>>>8)&0xff]; }
  function u32(v){ return [v&0xff, (v>>>8)&0xff, (v>>>16)&0xff, (v>>>24)&0xff]; }
  function utf8(s){ return (typeof TextEncoder!=='undefined') ? new TextEncoder().encode(s) : Buffer.from(s,'utf8'); }
  function buildZipBytes(files){
    const locals=[], centrals=[]; let off=0;
    for(const f of files){
      const nb=utf8(f.name), db=utf8(f.content), crc=crc32(db), sz=db.length;
      const lh=new Uint8Array([0x50,0x4b,0x03,0x04,20,0,0,0,0,0,0,0,0,0,...u32(crc),...u32(sz),...u32(sz),...u16(nb.length),0,0]);
      locals.push(lh, nb, db);
      const ch=new Uint8Array([0x50,0x4b,0x01,0x02,20,0,20,0,0,0,0,0,0,0,0,0,...u32(crc),...u32(sz),...u32(sz),...u16(nb.length),0,0,0,0,0,0,0,0,0,0,0,0,...u32(off)]);
      centrals.push(ch, nb);
      off += lh.length + nb.length + sz;
    }
    const cdSize = centrals.reduce((a,b)=>a+b.length, 0);
    const eocd = new Uint8Array([0x50,0x4b,0x05,0x06,0,0,0,0,...u16(files.length),...u16(files.length),...u32(cdSize),...u32(off),0,0]);
    const total = off + cdSize + eocd.length;
    const out = new Uint8Array(total); let p=0;
    for(const arr of [...locals, ...centrals, eocd]){ out.set(arr, p); p+=arr.length; }
    return out;
  }
  function pad2(n){ return String(n).padStart(2,'0'); }
  function minuteStamp(d){
    const dt = d || new Date();
    return ''+dt.getFullYear()+pad2(dt.getMonth()+1)+pad2(dt.getDate())+'_'+pad2(dt.getHours())+pad2(dt.getMinutes());
  }
  function mdTable(headers, rows){
    const escCell = s => String(s==null?'':s).replace(/\|/g,'\\|').replace(/\n/g,' ');
    const head = '| ' + headers.join(' | ') + ' |\n| ' + headers.map(()=>'---').join(' | ') + ' |';
    const body = rows.map(r => '| ' + r.map(escCell).join(' | ') + ' |').join('\n');
    return head + (body ? '\n' + body : '');
  }
  function renderForDocsFiles(data, datasetCards, stamp){
    const g = (data && data.general) || {}, c = (data && data.cockpit) || {};
    const genMd = [
      '# 云端大模型推理服务白皮书（For 客户 · 通用云推理专题）',
      '', '> 导出时间戳（精确到分钟）：`' + stamp + '` · 数据真源：`docs/for_docs_data.js`', '',
      '## 1. 商业 SLA 并发容量速查表', '',
      mdTable(['硬件与拓扑','业务场景','最大上下文','SLA 门禁','最大并发用户','单用户实享速率','节点总 Goodput'],
        (g.sla_capacity||[]).map(r=>[r.hw,r.scene,r.ctx,r.sla,r.users,r.utps,r.goodput])),
      '', '## 2. 在线 SLO 达标率与零超时实证', '',
      mdTable(['高压痛点场景','对照基线','我方全栈方案','核心收益'],
        (g.slo_zero_timeout||[]).map(r=>[r.scene,r.baseline,r.ours,r.badge])),
      '', '## 3. 架构代际跃迁对比', '',
      mdTable(['对比维度','旧代基座 (v0.34.0)','过渡基座 (v0.35.0)','新一代纯原生云栈','客户红利'],
        (g.generations||[]).map(r=>[r.dim,r.v34,r.v35_tr,r.nextgen,r.gain])),
      '', '## 4. 业务场景精准选型指南', '',
      mdTable(['客户真实流量画像','推荐部署拓扑','验证集','同机实测参考'],
        (g.sizing_guide||[]).map(r=>[r.profile,r.topo,r.ds,r.ref])), ''
    ].join('\n');
    const ckMd = [
      '# 智能座舱与认知智驾大模型云端推理白皮书（For 客户 · 智能座舱专题）',
      '', '> 导出时间戳（精确到分钟）：`' + stamp + '` · 数据真源：`docs/for_docs_data.js`', '',
      '## 一、车企云端大模型 4 大隐形性能与成本坑', '',
      ...(c.pitfalls||[]).map(p=>p.idx + '. **' + p.title + '**：' + p.detail),
      '', '## 二、Auto-Bench 1.0 正交双轨评测体系（5 技术探针 × 3 商业考卷）', '',
      '### 1. 技术探针（Auto-T1..T5）', '',
      mdTable(['探针 ID','考核子系统','控变量方法','直接指导优化'],
        (c.tech_probes||[]).map(r=>[r.id,r.subsystem,r.method,r.guides])),
      '', '### 2. 商业考卷（Auto-B1..B3）', '',
      mdTable(['考卷 ID','客户买单场景','端到端混合流量','核心商业 SLA'],
        (c.commercial_exams||[]).map(r=>[r.id,r.scenario,r.mix,r.sla])),
      '', '## 三、双代昇腾真机实证（Atlas A3 16×910C vs Atlas A5 8/16×950DT）', '',
      mdTable(['验证维度','Atlas A3 实机成绩','Atlas A5 实机成绩','代际跃迁与选型洞察'],
        (c.dual_gen_proofs||[]).map(r=>[r.dim,r.a3,r.a5,r.insight])), ''
    ].join('\n');
    const dsMd = [
      '# 业务场景验证数据集与理论缓存命中率规范（导出快照）',
      '', '> 导出时间戳（精确到分钟）：`' + stamp + '`', '',
      mdTable(['ID','数据集名称','输入长度','输出长度','理论上限 r_oracle','来源构造','核心实证'],
        (datasetCards||[]).map(d=>[d.id,d.name,d.in_len,d.out_len,d.oracle,d.source,d.highlight])), ''
    ].join('\n');
    const manifest = JSON.stringify({exported_at_minute: stamp, schema_version: (data&&data.schema_version)||'1.0', files:['inference_cloud_for_customers.md','smart_cockpit_for_customers.md','benchmark_datasets_and_oracle_spec.md']}, null, 2);
    return [
      {name: 'inference_cloud_for_customers.md', content: genMd},
      {name: 'smart_cockpit_for_customers.md', content: ckMd},
      {name: 'benchmark_datasets_and_oracle_spec.md', content: dsMd},
      {name: 'MANIFEST.json', content: manifest + '\n'}
    ];
  }
  function exportForDocsZip(data, datasetCards, dateObj){
    const stamp = minuteStamp(dateObj);
    const filename = 'for_docs_export_' + stamp + '.zip';
    const bytes = buildZipBytes(renderForDocsFiles(data, datasetCards, stamp));
    if(typeof document !== 'undefined' && typeof Blob !== 'undefined'){
      const url = URL.createObjectURL(new Blob([bytes], {type:'application/zip'}));
      const a = document.createElement('a'); a.href = url; a.download = filename;
      document.body.appendChild(a); a.click(); a.remove();
      setTimeout(()=>URL.revokeObjectURL(url), 1500);
    }
    return {filename, bytes};
  }
  root.ForDocsExporter = {minuteStamp, buildZipBytes, renderForDocsFiles, exportForDocsZip};
})(typeof window !== 'undefined' ? window : globalThis);
"""


def export_for_docs_exporter_js(out_path: Path) -> Path:
    """Write the standalone zero-CDN browser `.zip` exporter JS module."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(_JS_EXPORTER, encoding="utf-8")
    return out_path


def build_for_docs_zip_archive(
    for_docs_data: dict[str, Any],
    dataset_cards: list[dict[str, Any]],
    *,
    out_dir: Path,
    now: datetime | None = None,
) -> Path:
    """CLI-side equivalent generating `for_docs_export_YYYYMMDD_HHMM.zip`."""
    stamp = (now or datetime.now()).strftime("%Y%m%d_%H%M")
    out_dir.mkdir(parents=True, exist_ok=True)
    zip_path = out_dir / f"for_docs_export_{stamp}.zip"
    g = for_docs_data.get("general", {})
    c = for_docs_data.get("cockpit", {})
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_STORED) as zf:
        zf.writestr("MANIFEST.json", json.dumps({
            "exported_at_minute": stamp,
            "schema_version": for_docs_data.get("schema_version", "1.0"),
            "general_tables": {k: len(v) for k, v in g.items()},
            "cockpit_sections": {k: len(v) for k, v in c.items()},
            "dataset_cards": len(dataset_cards),
        }, ensure_ascii=False, indent=2) + "\n")
    return zip_path
