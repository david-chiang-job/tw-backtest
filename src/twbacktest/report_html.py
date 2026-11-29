"""零相依單檔離線研究報告 HTML＋互動 SVG 模板產生器。

與 viewer_html.py 共用同一套設計 token（配色、字體、.topbar、.card、.btn-group、.badge），
嚴格只依賴通用 ReportSpec JSON 契約，不耦合任何回測引擎或私人策略。
"""

from __future__ import annotations

import csv
import html
import json
import os
from typing import Any

SCHEMA_VERSION = 1

_DEFAULT_PALETTE = [
    "#2563eb",
    "#10b981",
    "#f59e0b",
    "#8b5cf6",
    "#dc2626",
    "#0ea5e9",
    "#64748b",
    "#ec4899",
]

_REPORT_HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="zh-Hant">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>__TITLE__</title>
<style>
:root {
  --bg: #f8fafc;
  --card: #ffffff;
  --border: #e2e8f0;
  --text: #0f172a;
  --muted: #64748b;
  --accent: #2563eb;
  --buy: #dc2626;
  --sell: #16a34a;
  --warn: #d97706;
  --mono: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
  --sans: -apple-system, BlinkMacSystemFont, "Segoe UI", "Noto Sans TC", "PingFang TC", "Microsoft JhengHei", sans-serif;
}
* { box-sizing: border-box; }
body {
  margin: 0;
  font-family: var(--sans);
  background: var(--bg);
  color: var(--text);
  font-size: 14px;
  line-height: 1.5;
}
.topbar {
  position: sticky;
  top: 0;
  z-index: 20;
  background: #ffffff;
  border-bottom: 1px solid var(--border);
  padding: 12px 20px;
  display: flex;
  flex-wrap: wrap;
  gap: 12px;
  align-items: center;
  justify-content: space-between;
}
.brand {
  display: flex;
  flex-wrap: wrap;
  align-items: baseline;
  gap: 10px;
}
.brand h1 {
  margin: 0;
  font-size: 17px;
  font-weight: 700;
  letter-spacing: -0.01em;
}
.brand .meta {
  font-size: 12px;
  color: var(--muted);
  font-family: var(--mono);
}
.badges {
  display: flex;
  flex-wrap: wrap;
  gap: 6px;
  align-items: center;
}
.badge {
  display: inline-block;
  padding: 2px 8px;
  border-radius: 999px;
  font-size: 11px;
  font-weight: 600;
  white-space: nowrap;
}
.badge-blue { background: #dbeafe; color: #1d4ed8; }
.badge-red { background: #fee2e2; color: #b91c1c; }
.badge-green { background: #dcfce7; color: #15803d; }
.badge-amber { background: #fef3c7; color: #b45309; }
.badge-gray { background: #f1f5f9; color: #475569; }
.container {
  max-width: 1520px;
  margin: 0 auto;
  padding: 16px 20px 36px;
  display: flex;
  flex-direction: column;
  gap: 16px;
}
.card {
  background: var(--card);
  border: 1px solid var(--border);
  border-radius: 10px;
  padding: 14px 16px;
}
.callout {
  border-radius: 10px;
  padding: 12px 16px;
  border: 1px solid var(--border);
  background: #eff6ff;
  border-color: #bfdbfe;
  font-size: 13.5px;
}
.callout.tone-success { background: #ecfdf5; border-color: #a7f3d0; }
.callout.tone-warn { background: #fffbeb; border-color: #fde68a; }
.callout-title {
  font-weight: 700;
  margin-bottom: 4px;
  font-size: 14px;
}
.callout.tone-success .callout-title { color: #065f46; }
.callout.tone-warn .callout-title { color: #92400e; }
.callout.tone-info .callout-title { color: #1e40af; }
.section-head {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  justify-content: space-between;
  gap: 10px;
  margin-bottom: 12px;
}
.section-head h2 {
  margin: 0;
  font-size: 15px;
  font-weight: 700;
}
.section-sub {
  font-size: 12px;
  color: var(--muted);
}
button {
  font-family: inherit;
  font-size: 13px;
  border: 1px solid var(--border);
  border-radius: 6px;
  background: #fff;
  color: var(--text);
  padding: 6px 12px;
  cursor: pointer;
  transition: background 0.15s, border-color 0.15s;
}
button:hover { background: #f1f5f9; border-color: #cbd5e1; }
button.active { background: var(--text); color: #fff; border-color: var(--text); }
.btn-group { display: inline-flex; flex-wrap: wrap; }
.btn-group button { border-radius: 0; margin-left: -1px; }
.btn-group button:first-child { border-radius: 6px 0 0 6px; margin-left: 0; }
.btn-group button:last-child { border-radius: 0 6px 6px 0; }
.table-wrap { width: 100%; overflow-x: auto; }
table {
  width: 100%;
  border-collapse: collapse;
  font-size: 13px;
}
th, td {
  padding: 8px 10px;
  border-bottom: 1px solid var(--border);
  text-align: right;
  white-space: nowrap;
}
th:first-child, td:first-child { text-align: left; }
th {
  background: #f8fafc;
  color: #334155;
  font-weight: 700;
  cursor: pointer;
  user-select: none;
}
th:hover { background: #f1f5f9; }
th .sort-ind { margin-left: 4px; font-size: 10px; color: var(--muted); }
tbody tr:hover { background: #f8fafc; }
tbody tr.row-hl { background: #f0fdf4; font-weight: 600; }
tbody tr.row-warn { background: #fffbeb; }
.mono { font-family: var(--mono); }
.series-controls {
  display: flex;
  flex-wrap: wrap;
  gap: 8px;
  align-items: center;
}
.series-chk {
  display: inline-flex;
  align-items: center;
  gap: 6px;
  font-size: 12.5px;
  padding: 4px 9px;
  border: 1px solid var(--border);
  border-radius: 6px;
  background: #fff;
  cursor: pointer;
  user-select: none;
}
.series-swatch {
  display: inline-block;
  width: 10px;
  height: 10px;
  border-radius: 2px;
}
.chart-wrap {
  position: relative;
  width: 100%;
  overflow-x: auto;
}
.tooltip {
  position: absolute;
  pointer-events: none;
  background: rgba(15, 23, 42, 0.94);
  color: #f8fafc;
  border-radius: 8px;
  padding: 8px 10px;
  font-size: 12px;
  font-family: var(--mono);
  box-shadow: 0 4px 12px rgba(0, 0, 0, 0.18);
  display: none;
  z-index: 10;
  min-width: 170px;
}
.tooltip .tt-date {
  font-weight: 700;
  border-bottom: 1px solid rgba(255, 255, 255, 0.18);
  padding-bottom: 4px;
  margin-bottom: 4px;
}
.tooltip .tt-row {
  display: flex;
  justify-content: space-between;
  gap: 12px;
}
.svg-gallery-box {
  width: 100%;
  overflow-x: auto;
  text-align: center;
}
.svg-gallery-box svg {
  max-width: 100%;
  height: auto;
  border: 1px solid var(--border);
  border-radius: 8px;
}
.kpi-grid {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(190px, 1fr));
  gap: 10px;
  margin-top: 10px;
}
.kpi-card {
  background: var(--card);
  border: 1px solid var(--border);
  border-radius: 8px;
  padding: 10px 12px;
}
.kpi-label {
  font-size: 12px;
  color: var(--muted);
  margin-bottom: 2px;
}
.kpi-value {
  font-size: 19px;
  font-weight: 700;
  font-family: var(--mono);
  color: var(--text);
  line-height: 1.25;
}
.kpi-value.tone-green { color: #15803d; }
.kpi-value.tone-blue { color: #1d4ed8; }
.kpi-value.tone-amber { color: #b45309; }
.kpi-value.tone-red { color: #b91c1c; }
.kpi-sub {
  font-size: 11.5px;
  color: var(--muted);
  margin-top: 2px;
}
details.data-appendix {
  padding: 0;
}
details.data-appendix > summary {
  list-style: none;
  cursor: pointer;
  padding: 13px 16px;
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  justify-content: space-between;
  gap: 10px;
  user-select: none;
}
details.data-appendix > summary::-webkit-details-marker { display: none; }
details.data-appendix > summary:hover { background: #f8fafc; border-radius: 10px; }
details.data-appendix[open] > summary {
  border-bottom: 1px solid var(--border);
  border-radius: 10px 10px 0 0;
}
.appendix-title {
  display: flex;
  align-items: center;
  gap: 8px;
  font-size: 14.5px;
  font-weight: 700;
}
.appendix-arrow {
  display: inline-block;
  font-size: 11px;
  color: var(--muted);
  transition: transform 0.15s;
}
details.data-appendix[open] .appendix-arrow { transform: rotate(90deg); }
.appendix-body { padding: 14px 16px; }
.chart-toolbar {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  justify-content: space-between;
  gap: 10px;
  margin-bottom: 10px;
}
.footer {
  text-align: center;
  font-size: 12px;
  color: var(--muted);
  padding-top: 4px;
}
</style>
</head>
<body>
<header class="topbar">
  <div class="brand">
    <h1 id="hdrTitle"></h1>
    <span class="meta" id="hdrMeta"></span>
  </div>
  <div class="badges" id="hdrBadges"></div>
</header>
<main class="container" id="mainContainer">
  <section id="calloutSlot"></section>
  <section id="chartsSlot"></section>
  <section id="svgsSlot"></section>
  <section id="tablesSlot"></section>
  <footer class="footer">tw-backtest 通用研究報告離線預覽模板（零外部請求）</footer>
</main>
<script>
const REPORT = __REPORT_JSON__;

function esc(v) {
  return String(v == null ? "" : v)
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

function renderHeader() {
  const h = REPORT.header || {};
  document.getElementById("hdrTitle").textContent = h.title || "研究報告預覽";
  document.getElementById("hdrMeta").textContent = h.meta || h.subtitle || "";
  const box = document.getElementById("hdrBadges");
  box.innerHTML = "";
  for (const b of (h.badges || [])) {
    const sp = document.createElement("span");
    const tone = b.tone || "gray";
    sp.className = `badge badge-${tone}`;
    sp.textContent = b.text || "";
    box.appendChild(sp);
  }
}

function renderCallout() {
  const c = REPORT.callout;
  const slot = document.getElementById("calloutSlot");
  const kpis = (c && Array.isArray(c.kpis)) ? c.kpis : [];
  if (!c || (!c.title && !c.body && !kpis.length)) { slot.style.display = "none"; return; }
  const tone = c.tone || "info";
  let kpiHtml = "";
  if (kpis.length) {
    kpiHtml = `<div class="kpi-grid">` + kpis.map(k => {
      const kTone = k.tone ? ` tone-${esc(k.tone)}` : "";
      return `<div class="kpi-card">
        <div class="kpi-label">${esc(k.label || "")}</div>
        <div class="kpi-value${kTone}">${esc(k.value || "")}</div>
        ${k.sub ? `<div class="kpi-sub">${esc(k.sub)}</div>` : ""}
      </div>`;
    }).join("") + `</div>`;
  }
  slot.innerHTML = `<div class="callout tone-${esc(tone)}">
    ${c.title ? `<div class="callout-title">${esc(c.title)}</div>` : ""}
    ${c.body ? `<div>${esc(c.body)}</div>` : ""}
    ${kpiHtml}
  </div>`;
}

function renderTables() {
  const tables = REPORT.tables || [];
  const slot = document.getElementById("tablesSlot");
  if (!tables.length) { slot.style.display = "none"; return; }

  let activeIdx = 0;
  let sortState = { col: -1, asc: true };

  const totalRows = tables.reduce((acc, t) => acc + ((t.rows || []).length), 0);
  const openAttr = REPORT.tables_collapsed === false ? " open" : "";
  slot.innerHTML = `<details class="card data-appendix" id="tablesAppendix"${openAttr}>
    <summary>
      <span class="appendix-title"><span class="appendix-arrow">▶</span>詳細數據對照表（附錄，點擊展開查閱）</span>
      <span class="badge badge-gray">${tables.length} 張表 · 共 ${totalRows} 列</span>
    </summary>
    <div class="appendix-body">
      <div class="section-head">
        <div>
          <h2 id="tblTitle"></h2>
          <div class="section-sub" id="tblSub"></div>
        </div>
        <div class="btn-group" id="tblTabs"></div>
      </div>
      <div class="table-wrap" id="tblWrap"></div>
    </div>
  </details>`;

  const tabsEl = document.getElementById("tblTabs");
  function buildTabs() {
    tabsEl.innerHTML = "";
    tables.forEach((t, idx) => {
      const btn = document.createElement("button");
      btn.textContent = t.tab_label || t.title || `表 ${idx + 1}`;
      if (idx === activeIdx) btn.className = "active";
      btn.onclick = () => {
        activeIdx = idx;
        sortState = { col: -1, asc: true };
        buildTabs();
        drawTable();
      };
      tabsEl.appendChild(btn);
    });
  }

  function parseSortable(val) {
    const cleaned = String(val == null ? "" : val).replace(/[,%×pp\s+]/g, "");
    const num = Number(cleaned);
    return Number.isFinite(num) && cleaned !== "" ? num : null;
  }

  function drawTable() {
    const t = tables[activeIdx];
    document.getElementById("tblTitle").textContent = t.title || t.tab_label || "對照表";
    document.getElementById("tblSub").textContent = t.subtitle || "點擊表頭可升降冪排序";
    const headers = t.headers || [];
    const hlSet = new Set((t.highlight_rows || []).map(String));
    const warnSet = new Set((t.warn_rows || []).map(String));

    let rows = (t.rows || []).map((r, i) => ({ cells: r, origIdx: i }));
    if (sortState.col >= 0) {
      const ci = sortState.col;
      rows.sort((a, b) => {
        const va = parseSortable(a.cells[ci]);
        const vb = parseSortable(b.cells[ci]);
        if (va !== null && vb !== null) return sortState.asc ? va - vb : vb - va;
        const sa = String(a.cells[ci] ?? "");
        const sb = String(b.cells[ci] ?? "");
        return sortState.asc ? sa.localeCompare(sb) : sb.localeCompare(sa);
      });
    }

    let html = "<table><thead><tr>";
    headers.forEach((hd, ci) => {
      const ind = sortState.col === ci ? (sortState.asc ? "▲" : "▼") : "";
      html += `<th data-ci="${ci}">${esc(hd)}<span class="sort-ind">${ind}</span></th>`;
    });
    html += "</tr></thead><tbody>";
    for (const item of rows) {
      const firstVal = String(item.cells[0] ?? "");
      const cls = hlSet.has(firstVal) ? "row-hl" : (warnSet.has(firstVal) ? "row-warn" : "");
      html += `<tr class="${cls}">`;
      item.cells.forEach((cell, ci) => {
        const clsTd = ci > 0 ? ' class="mono"' : "";
        html += `<td${clsTd}>${esc(cell)}</td>`;
      });
      html += "</tr>";
    }
    html += "</tbody></table>";
    const wrap = document.getElementById("tblWrap");
    wrap.innerHTML = html;
    wrap.querySelectorAll("th").forEach(th => {
      th.onclick = () => {
        const ci = Number(th.dataset.ci);
        if (sortState.col === ci) sortState.asc = !sortState.asc;
        else sortState = { col: ci, asc: true };
        drawTable();
      };
    });
  }

  buildTabs();
  drawTable();
}

function renderCharts() {
  const charts = (REPORT.charts || []).filter(c => c.type === "timeseries");
  const slot = document.getElementById("chartsSlot");
  if (!charts.length) { slot.style.display = "none"; return; }

  let activeChartIdx = 0;
  const activeSets = charts.map(c => new Set((c.series || []).filter(s => s.visible !== false).map(s => s.id)));

  slot.innerHTML = `<div class="card">
    <div class="section-head">
      <div>
        <h2 id="tsTitle"></h2>
        <div class="section-sub" id="tsSub"></div>
      </div>
      <div class="btn-group" id="tsTabs"></div>
    </div>
    <div class="chart-toolbar">
      <div class="series-controls" id="tsCtrl"></div>
    </div>
    <div class="chart-wrap" id="tsWrap">
      <div class="tooltip" id="tsTt"></div>
    </div>
  </div>`;

  const tabsEl = document.getElementById("tsTabs");
  function buildTabs() {
    tabsEl.innerHTML = "";
    if (charts.length <= 1) { tabsEl.style.display = "none"; return; }
    tabsEl.style.display = "inline-flex";
    charts.forEach((c, idx) => {
      const btn = document.createElement("button");
      btn.textContent = c.tab_label || c.title || `走勢 ${idx + 1}`;
      if (idx === activeChartIdx) btn.className = "active";
      btn.onclick = () => {
        activeChartIdx = idx;
        buildTabs();
        renderActiveChart();
      };
      tabsEl.appendChild(btn);
    });
  }

  function renderActiveChart() {
    const chart = charts[activeChartIdx];
    const seriesMeta = chart.series || [];
    const activeSet = activeSets[activeChartIdx];
    const panels = chart.panels || [];
    const dates = chart.dates || [];

    document.getElementById("tsTitle").textContent = chart.title || "互動走勢圖";
    document.getElementById("tsSub").textContent = chart.subtitle || "";

    const ctrlEl = document.getElementById("tsCtrl");
    ctrlEl.innerHTML = "";
    seriesMeta.forEach(s => {
      const lbl = document.createElement("label");
      lbl.className = "series-chk";
      const cb = document.createElement("input");
      cb.type = "checkbox";
      cb.checked = activeSet.has(s.id);
      cb.onchange = () => {
        if (cb.checked) activeSet.add(s.id); else activeSet.delete(s.id);
        drawTimeseries();
      };
      const sw = document.createElement("span");
      sw.className = "series-swatch";
      sw.style.background = s.color;
      lbl.append(cb, sw, document.createTextNode(s.label || s.id));
      ctrlEl.appendChild(lbl);
    });

    function drawTimeseries() {
      const wrap = document.getElementById("tsWrap");
      const tt = document.getElementById("tsTt");
      const n = dates.length;
      if (n < 2 || !panels.length) return;

      const W = 1240, px0 = 72, pr = 24, pw = W - px0 - pr;
      const panelGap = 38;
      let curY = 18;
      const layout = panels.map(p => {
        const ph = Number(p.height || 210);
        const item = { panel: p, y0: curY, h: ph };
        curY += ph + panelGap;
        return item;
      });
      const H = curY + 8;

      let svg = `<svg viewBox="0 0 ${W} ${H}" width="100%" height="${H}" xmlns="http://www.w3.org/2000/svg">`;

      const seenYears = new Set();
      const yearMarks = [];
      for (let i = 0; i < n; i++) {
        const yr = String(dates[i]).slice(0, 4);
        if (!seenYears.has(yr)) {
          seenYears.add(yr);
          yearMarks.push({ i, yr });
        }
      }
      const stepYr = Math.max(1, Math.ceil(yearMarks.length / 10));

      layout.forEach((ly, pIdx) => {
        const p = ly.panel;
        const y0 = ly.y0, ph = ly.h;
        const useLog = Boolean(p.log_scale);
        const dataMap = p.data || {};
        let valsAll = [];
        for (const s of seriesMeta) {
          if (!activeSet.has(s.id)) continue;
          const arr = dataMap[s.id] || [];
          for (const v of arr) {
            if (v !== null && v !== undefined && Number.isFinite(Number(v))) {
              if (!useLog || Number(v) > 0) valsAll.push(Number(v));
            }
          }
        }
        if (!valsAll.length) valsAll = [0, 1];
        let vmin = p.y_min != null ? Number(p.y_min) : Math.min(...valsAll);
        let vmax = p.y_max != null ? Number(p.y_max) : Math.max(...valsAll);
        if (vmax <= vmin) vmax = vmin + 1;
        const pad = useLog ? 0 : (vmax - vmin) * 0.06;
        if (!useLog && p.y_min == null) vmin -= pad;
        if (!useLog && p.y_max == null) vmax += pad;
        const tMin = useLog ? Math.log10(Math.max(1e-6, vmin)) : vmin;
        const tMax = useLog ? Math.log10(Math.max(1e-6, vmax)) : vmax;
        const yOf = v => {
          const tv = useLog ? Math.log10(Math.max(1e-6, v)) : v;
          return y0 + ph - ((tv - tMin) / Math.max(1e-9, tMax - tMin)) * ph;
        };

        svg += `<rect x="${px0}" y="${y0}" width="${pw}" height="${ph}" fill="#f8fafc" stroke="#e2e8f0"/>`;
        if (p.title) {
          svg += `<text x="${px0 + 8}" y="${y0 + 16}" font-size="12" font-weight="700" fill="#334155">${esc(p.title)}</text>`;
        }

        const nTicks = 4;
        for (let k = 0; k <= nTicks; k++) {
          const frac = k / nTicks;
          const tv = tMin + frac * (tMax - tMin);
          const rawV = useLog ? Math.pow(10, tv) : tv;
          const yy = y0 + ph - frac * ph;
          svg += `<line x1="${px0}" y1="${yy.toFixed(1)}" x2="${px0 + pw}" y2="${yy.toFixed(1)}" stroke="#e2e8f0"/>`;
          const unit = p.unit || "";
          const lblV = rawV >= 100 ? rawV.toFixed(0) : rawV.toFixed(2).replace(/\.00$/, "");
          svg += `<text x="${px0 - 8}" y="${(yy + 4).toFixed(1)}" text-anchor="end" font-size="11" fill="#64748b">${esc(lblV + unit)}</text>`;
        }

        yearMarks.forEach((ym, idx) => {
          if (idx % stepYr !== 0) return;
          const xx = px0 + (ym.i / (n - 1)) * pw;
          svg += `<line x1="${xx.toFixed(1)}" y1="${y0}" x2="${xx.toFixed(1)}" y2="${y0 + ph}" stroke="#e2e8f0" stroke-dasharray="3,3"/>`;
          if (pIdx === layout.length - 1) {
            svg += `<text x="${xx.toFixed(1)}" y="${y0 + ph + 18}" text-anchor="middle" font-size="11.5" fill="#475569">${esc(ym.yr)}</text>`;
          }
        });

        for (const evDate of (p.markers || [])) {
          const mIdx = dates.findIndex(d => d >= evDate);
          if (mIdx >= 0) {
            const xx = px0 + (mIdx / (n - 1)) * pw;
            svg += `<line x1="${xx.toFixed(1)}" y1="${y0}" x2="${xx.toFixed(1)}" y2="${y0 + ph}" stroke="#ef4444" stroke-opacity="0.45" stroke-dasharray="4,3"/>`;
          }
        }

        for (const s of seriesMeta) {
          if (!activeSet.has(s.id)) continue;
          const arr = dataMap[s.id] || [];
          const pts = [];
          for (let i = 0; i < Math.min(n, arr.length); i++) {
            const v = arr[i];
            if (v === null || v === undefined || !Number.isFinite(Number(v))) continue;
            const xx = px0 + (i / (n - 1)) * pw;
            const yy = yOf(Number(v));
            pts.push(`${xx.toFixed(1)},${yy.toFixed(1)}`);
          }
          if (pts.length >= 2) {
            const dash = s.dash ? ` stroke-dasharray="${esc(s.dash)}"` : "";
            const sw = s.width || 2.2;
            svg += `<polyline fill="none" stroke="${esc(s.color)}" stroke-width="${sw}"${dash} points="${pts.join(" ")}"/>`;
          }
        }
      });

      svg += `<line id="xhair_ts" x1="0" y1="18" x2="0" y2="${H - 24}" stroke="#0f172a" stroke-opacity="0.35" stroke-dasharray="3,3" style="display:none"/>`;
      svg += `<rect id="hit_ts" x="${px0}" y="18" width="${pw}" height="${H - 42}" fill="transparent" style="cursor:crosshair"/>`;
      svg += "</svg>";

      const oldSvg = wrap.querySelector("svg");
      if (oldSvg) oldSvg.remove();
      wrap.insertAdjacentHTML("afterbegin", svg);

      const hit = wrap.querySelector("#hit_ts");
      const xh = wrap.querySelector("#xhair_ts");
      hit.addEventListener("mousemove", e => {
        const rect = hit.getBoundingClientRect();
        const frac = Math.max(0, Math.min(1, (e.clientX - rect.left) / Math.max(1, rect.width)));
        const idx = Math.round(frac * (n - 1));
        const sx = px0 + (idx / (n - 1)) * pw;
        xh.setAttribute("x1", sx.toFixed(1));
        xh.setAttribute("x2", sx.toFixed(1));
        xh.style.display = "block";

        let htmlTt = `<div class="tt-date">${esc(dates[idx])}</div>`;
        for (const ly of layout) {
          const p = ly.panel;
          const unit = p.unit || "";
          if (p.title) htmlTt += `<div style="color:#94a3b8;font-size:11px;margin-top:3px;">${esc(p.title)}</div>`;
          for (const s of seriesMeta) {
            if (!activeSet.has(s.id)) continue;
            const arr = (p.data || {})[s.id] || [];
            const val = arr[idx];
            if (val === undefined || val === null) continue;
            htmlTt += `<div class="tt-row"><span style="color:${esc(s.color)}">${esc(s.label || s.id)}</span><span>${esc(val)}${esc(unit)}</span></div>`;
          }
        }
        tt.innerHTML = htmlTt;
        tt.style.display = "block";
        const wrapRect = wrap.getBoundingClientRect();
        const leftPx = Math.min(wrapRect.width - 210, Math.max(8, e.clientX - wrapRect.left + 14));
        const topPx = Math.max(8, e.clientY - wrapRect.top - 10);
        tt.style.left = `${leftPx}px`;
        tt.style.top = `${topPx}px`;
      });
      hit.addEventListener("mouseleave", () => {
        xh.style.display = "none";
        tt.style.display = "none";
      });
    }

    drawTimeseries();
  }

  buildTabs();
  renderActiveChart();
}

function renderSvgs() {
  const svgs = (REPORT.charts || []).filter(c => c.type === "svg" && c.svg_markup);
  const slot = document.getElementById("svgsSlot");
  if (!svgs.length) { slot.style.display = "none"; return; }

  let activeIdx = 0;
  slot.innerHTML = `<div class="card">
    <div class="section-head">
      <div>
        <h2 id="svgTitle"></h2>
        <div class="section-sub" id="svgSub"></div>
      </div>
      <div class="btn-group" id="svgTabs"></div>
    </div>
    <div class="svg-gallery-box" id="svgBox"></div>
  </div>`;

  const tabsEl = document.getElementById("svgTabs");
  function buildTabs() {
    tabsEl.innerHTML = "";
    svgs.forEach((item, idx) => {
      const btn = document.createElement("button");
      btn.textContent = item.tab_label || item.title || `圖 ${idx + 1}`;
      if (idx === activeIdx) btn.className = "active";
      btn.onclick = () => {
        activeIdx = idx;
        buildTabs();
        drawSvg();
      };
      tabsEl.appendChild(btn);
    });
  }
  function drawSvg() {
    const item = svgs[activeIdx];
    document.getElementById("svgTitle").textContent = item.title || item.tab_label || "圖表";
    document.getElementById("svgSub").textContent = item.subtitle || "";
    document.getElementById("svgBox").innerHTML = item.svg_markup;
  }
  buildTabs();
  drawSvg();
}

renderHeader();
renderCallout();
renderTables();
renderCharts();
renderSvgs();
</script>
</body>
</html>
"""


def _resolve_path(path: str, base_dir: str | None) -> str:
    if os.path.isabs(path) or not base_dir:
        return path
    return os.path.normpath(os.path.join(base_dir, path))


def _load_csv_table(tbl: dict[str, Any], base_dir: str | None) -> tuple[list[str], list[list[str]]]:
    csv_path = _resolve_path(str(tbl["csv_path"]), base_dir)
    if not os.path.isfile(csv_path):
        raise OSError(f"找不到表格 CSV 檔案：{csv_path}")
    with open(csv_path, encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        if not reader.fieldnames:
            raise ValueError(f"CSV 檔案沒有表頭：{csv_path}")
        raw_rows = list(reader)

    filters = tbl.get("filter") or {}
    if filters:
        raw_rows = [
            r for r in raw_rows
            if all(str(r.get(k, "")) == str(v) for k, v in filters.items())
        ]

    cols_spec = tbl.get("columns")
    if cols_spec:
        headers: list[str] = []
        keys: list[str] = []
        suffixes: list[str] = []
        for col in cols_spec:
            if isinstance(col, str):
                keys.append(col)
                headers.append(col)
                suffixes.append("")
            elif isinstance(col, dict) and "key" in col:
                keys.append(str(col["key"]))
                headers.append(str(col.get("label", col["key"])))
                suffixes.append(str(col.get("suffix", "")))
            else:
                raise ValueError(f"columns 項目格式無效：{col!r}")
    else:
        keys = list(reader.fieldnames)
        headers = list(keys)
        suffixes = [""] * len(keys)

    label_map = tbl.get("label_map") or {}
    rows: list[list[str]] = []
    for r in raw_rows:
        row_cells: list[str] = []
        for idx, (k, suf) in enumerate(zip(keys, suffixes)):
            val = str(r.get(k, ""))
            if idx == 0 and val in label_map:
                val = str(label_map[val])
            elif suf and val != "" and val != "NA":
                val = f"{val}{suf}"
            row_cells.append(val)
        rows.append(row_cells)
    return headers, rows


def validate_report_spec(spec: dict[str, Any]) -> None:
    """驗證通用研究報告規格字典是否合法。"""
    if not isinstance(spec, dict):
        raise ValueError("ReportSpec 必須為 JSON 物件")
    ver = spec.get("schema_version", SCHEMA_VERSION)
    if ver != SCHEMA_VERSION:
        raise ValueError(f"不支援的 schema_version：{ver!r}（僅支援 {SCHEMA_VERSION}）")
    header = spec.get("header")
    if not isinstance(header, dict) or not str(header.get("title", "")).strip():
        raise ValueError("ReportSpec 必須包含非空 header.title")

    tables = spec.get("tables", [])
    if not isinstance(tables, list):
        raise ValueError("ReportSpec.tables 必須為清單")
    for idx, t in enumerate(tables):
        if not isinstance(t, dict):
            raise ValueError(f"tables[{idx}] 必須為物件")
        has_csv = "csv_path" in t and bool(t["csv_path"])
        has_inline = "headers" in t and "rows" in t
        if not (has_csv or has_inline):
            raise ValueError(f"tables[{idx}] 必須提供 csv_path 或 headers+rows")

    charts = spec.get("charts", [])
    if not isinstance(charts, list):
        raise ValueError("ReportSpec.charts 必須為清單")
    for idx, c in enumerate(charts):
        if not isinstance(c, dict):
            raise ValueError(f"charts[{idx}] 必須為物件")
        ctype = c.get("type")
        if ctype not in ("timeseries", "svg"):
            raise ValueError(f"charts[{idx}].type 無效：{ctype!r}（僅支援 'timeseries' 或 'svg'）")
        if ctype == "timeseries":
            if not c.get("dates") or not c.get("panels"):
                raise ValueError(f"charts[{idx}]（timeseries）必須包含非空 dates 與 panels")
        if ctype == "svg":
            if not c.get("svg_path") and not c.get("svg_markup"):
                raise ValueError(f"charts[{idx}]（svg）必須提供 svg_path 或 svg_markup")


def load_report_spec(spec_path: str) -> dict[str, Any]:
    """讀取 ReportSpec JSON 並解析其中所有相對路徑的 CSV 與 SVG 檔案。"""
    abs_path = os.path.abspath(spec_path)
    if not os.path.isfile(abs_path):
        raise OSError(f"找不到報告規格檔：{abs_path}")
    with open(abs_path, encoding="utf-8") as f:
        spec = json.load(f)
    return _materialize_spec(spec, base_dir=os.path.dirname(abs_path))


def _materialize_spec(spec: dict[str, Any], base_dir: str | None = None) -> dict[str, Any]:
    validate_report_spec(spec)
    out = {
        "schema_version": SCHEMA_VERSION,
        "header": dict(spec["header"]),
        "callout": dict(spec["callout"]) if isinstance(spec.get("callout"), dict) else None,
        "tables_collapsed": bool(spec.get("tables_collapsed", True)),
        "tables": [],
        "charts": [],
    }

    for tbl in spec.get("tables", []):
        item = {
            "title": tbl.get("title", ""),
            "tab_label": tbl.get("tab_label", tbl.get("title", "")),
            "subtitle": tbl.get("subtitle", ""),
            "highlight_rows": list(tbl.get("highlight_rows", [])),
            "warn_rows": list(tbl.get("warn_rows", [])),
        }
        if tbl.get("csv_path"):
            headers, rows = _load_csv_table(tbl, base_dir)
            item["headers"] = headers
            item["rows"] = rows
        else:
            item["headers"] = [str(x) for x in tbl["headers"]]
            item["rows"] = [[str(c) for c in r] for r in tbl["rows"]]
        out["tables"].append(item)

    for ch in spec.get("charts", []):
        if ch["type"] == "svg":
            markup = ch.get("svg_markup")
            if not markup:
                svg_file = _resolve_path(str(ch["svg_path"]), base_dir)
                if not os.path.isfile(svg_file):
                    raise OSError(f"找不到 SVG 檔案：{svg_file}")
                with open(svg_file, encoding="utf-8") as f:
                    markup = f.read()
            out["charts"].append({
                "type": "svg",
                "title": ch.get("title", ""),
                "tab_label": ch.get("tab_label", ch.get("title", "")),
                "subtitle": ch.get("subtitle", ""),
                "svg_markup": markup,
            })
        else:
            series = []
            for idx, s in enumerate(ch.get("series", [])):
                s_copy = dict(s)
                if not s_copy.get("color"):
                    s_copy["color"] = _DEFAULT_PALETTE[idx % len(_DEFAULT_PALETTE)]
                series.append(s_copy)
            out["charts"].append({
                "type": "timeseries",
                "title": ch.get("title", ""),
                "tab_label": ch.get("tab_label", ch.get("title", "")),
                "subtitle": ch.get("subtitle", ""),
                "dates": list(ch["dates"]),
                "series": series,
                "panels": list(ch["panels"]),
            })
    return out


def render_report_html(spec: dict[str, Any], *, base_dir: str | None = None) -> str:
    """將 ReportSpec 字典渲染為單檔離線互動 HTML 字串。"""
    materialized = _materialize_spec(spec, base_dir=base_dir)
    title_escaped = html.escape(str(materialized["header"]["title"]), quote=True)
    payload_json = json.dumps(materialized, ensure_ascii=False).replace("</", "<\\/")
    return (
        _REPORT_HTML_TEMPLATE
        .replace("__TITLE__", title_escaped)
        .replace("__REPORT_JSON__", payload_json)
    )


def write_report_html(spec_or_path: dict[str, Any] | str, output_html: str) -> str:
    """從 ReportSpec 字典或 JSON 檔路徑產出單檔離線互動 HTML。"""
    if isinstance(spec_or_path, str):
        spec = load_report_spec(spec_or_path)
        html_text = render_report_html(spec)
    else:
        html_text = render_report_html(spec_or_path)
    out_path = os.path.abspath(output_html)
    parent = os.path.dirname(out_path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    with open(out_path, "w", encoding="utf-8", newline="\n") as f:
        f.write(html_text)
    return out_path
