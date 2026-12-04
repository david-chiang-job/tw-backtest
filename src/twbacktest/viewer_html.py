"""零相依單檔離線 HTML＋互動 SVG 渲染器。

嚴格只依賴 ViewerBundle JSON 契約，不接觸回測引擎或原始 CSV；
產出純原生 HTML / CSS / JS / SVG（無外部 CDN、無需伺服器、Chrome file:// 直接開啟）。
"""

from __future__ import annotations

import html
import json
import os

from .viewer_bundle import validate_viewer_bundle

_HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="zh-Hant" data-theme="dark">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>__TITLE__</title>
<style>
:root {
  --bg: #f8fafc;
  --card: #ffffff;
  --chart-bg: #ffffff;
  --surface: #fcfdff;
  --surface-alt: #f8fafc;
  --replay-bg: #f8fbff;
  --hover: #f1f5f9;
  --row-hover: #eff6ff;
  --row-sel: #dbeafe;
  --border: #e2e8f0;
  --text: #0f172a;
  --subtext: #334155;
  --muted: #64748b;
  --accent: #2563eb;
  --buy: #dc2626;
  --sell: #16a34a;
  --warn: #d97706;
  --order-bg: #fef3c7;
  --order-fg: #92400e;
  --mono: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
  --sans: -apple-system, BlinkMacSystemFont, "Segoe UI", "Noto Sans TC", "PingFang TC", "Microsoft JhengHei", sans-serif;
}
[data-theme="dark"] {
  --bg: #0b1120;
  --card: #111827;
  --chart-bg: #0d1526;
  --surface: #162032;
  --surface-alt: #1e293b;
  --replay-bg: #121d33;
  --hover: #1e293b;
  --row-hover: #1e293b;
  --row-sel: #1e3a5f;
  --border: #2b384e;
  --text: #f1f5f9;
  --subtext: #cbd5e1;
  --muted: #94a3b8;
  --accent: #60a5fa;
  --buy: #f87171;
  --sell: #4ade80;
  --warn: #fbbf24;
  --order-bg: #451a03;
  --order-fg: #fde68a;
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
  background: var(--card);
  border-bottom: 1px solid var(--border);
  padding: 12px 20px;
  display: flex;
  flex-wrap: wrap;
  gap: 12px;
  align-items: center;
  justify-content: space-between;
}
.stale-banner {
  background: #fef3c7;
  color: #78350f;
  border-bottom: 2px solid var(--warn);
  padding: 10px 20px;
  font-size: 14px;
  font-weight: 600;
}
.stale-banner[hidden] { display: none; }
[data-theme="dark"] .stale-banner { background: #78350f; color: #fef3c7; border-bottom-color: #fbbf24; }
.brand {
  display: flex;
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
.controls {
  display: flex;
  flex-wrap: wrap;
  gap: 8px;
  align-items: center;
}
select, button, input {
  font-family: inherit;
  font-size: 13px;
  border: 1px solid var(--border);
  border-radius: 6px;
  background: var(--card);
  color: var(--text);
  padding: 6px 10px;
}
select { min-width: 240px; font-weight: 600; cursor: pointer; }
button { cursor: pointer; transition: background 0.15s, border-color 0.15s; }
button:hover { background: var(--hover); border-color: var(--muted); }
button.active { background: var(--accent); color: #fff; border-color: var(--accent); }
.btn-group { display: inline-flex; }
.btn-group button { border-radius: 0; margin-left: -1px; }
.btn-group button:first-child { border-radius: 6px 0 0 6px; margin-left: 0; }
.btn-group button:last-child { border-radius: 0 6px 6px 0; }
.container {
  max-width: 1520px;
  margin: 0 auto;
  padding: 16px 20px 32px;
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
.strategy-banner {
  display: flex;
  flex-wrap: wrap;
  justify-content: space-between;
  align-items: center;
  gap: 8px;
  padding: 10px 16px;
}
.strategy-banner .title-row { display: flex; align-items: center; gap: 8px; }
.strategy-banner .desc { color: var(--muted); font-size: 13px; }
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
.intraday-box {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 8px;
  background: #f8fafc;
  border: 1px solid var(--border);
  border-radius: 8px;
  padding: 6px 10px;
  font-size: 12px;
}
.intraday-box label { color: var(--muted); font-weight: 600; }
.intraday-box input {
  width: 100px;
  padding: 4px 8px;
  font-family: var(--mono);
  font-size: 12px;
}
.tomorrow-grid {
  display: grid;
  grid-template-columns: repeat(3, minmax(0, 1fr));
  gap: 12px;
}
@media (max-width: 1024px) { .tomorrow-grid { grid-template-columns: 1fr; } }
.bucket-card {
  border: 1px solid var(--border);
  border-radius: 8px;
  padding: 12px;
  background: var(--surface);
}
.bucket-head {
  display: flex;
  justify-content: space-between;
  align-items: flex-start;
  margin-bottom: 6px;
  gap: 8px;
}
.bucket-name { font-weight: 700; font-size: 14px; display: inline-flex; align-items: flex-start; gap: 7px; min-width: 0; line-height: 1.35; }
.bucket-name .bucket-dot { margin-top: 5px; }
.bucket-title-text { word-break: break-word; }
.bucket-meta-badges { display: flex; flex-wrap: wrap; align-items: center; gap: 5px; margin-bottom: 8px; }
.bucket-dot { display: inline-block; width: 9px; height: 9px; border-radius: 50%; flex-shrink: 0; vertical-align: middle; }
.bucket-cost { font-size: 12px; color: var(--muted); font-family: var(--mono); margin-bottom: 8px; }
.cond-item {
  border-top: 1px dashed var(--border);
  padding-top: 8px;
  margin-top: 8px;
}
.cond-top {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 6px;
  margin-bottom: 4px;
}
.cond-price {
  font-family: var(--mono);
  font-weight: 700;
  font-size: 14px;
}
.cond-live {
  font-family: var(--mono);
  font-size: 12px;
  font-weight: 700;
  padding: 1px 6px;
  border-radius: 4px;
}
.cond-live.hit { background: #fee2e2; color: #b91c1c; }
.cond-live.near { background: #e0f2fe; color: #0369a1; }
.cond-summary { font-size: 12px; color: var(--subtext); }
.cond-note { font-size: 11px; color: var(--muted); margin-top: 2px; }
.kpi-grid {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(190px, 1fr));
  gap: 10px;
}
.kpi {
  border: 1px solid var(--border);
  border-radius: 8px;
  padding: 10px 12px;
  background: var(--card);
}
.kpi .label { font-size: 12px; color: var(--muted); }
.kpi .val {
  font-size: 20px;
  font-weight: 700;
  font-family: var(--mono);
  margin-top: 2px;
}
.kpi .sub {
  font-size: 12px;
  color: var(--muted);
  font-family: var(--mono);
  margin-top: 2px;
}
.pos { color: var(--buy); }
.neg { color: var(--sell); }
.workspace {
  display: grid;
  grid-template-columns: minmax(0, 1fr) 375px;
  gap: 16px;
  align-items: start;
}
@media (max-width: 1100px) {
  .workspace { grid-template-columns: 1fr; }
}
.chart-toolbar {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  justify-content: space-between;
  gap: 8px;
  margin-bottom: 8px;
}
.legend-bar {
  display: flex;
  flex-wrap: wrap;
  gap: 8px;
  align-items: center;
  font-size: 12px;
}
.legend-pill {
  display: inline-flex;
  align-items: center;
  gap: 5px;
  padding: 3px 8px;
  border: 1px solid var(--border);
  border-radius: 999px;
  background: #fff;
  cursor: pointer;
  user-select: none;
}
.legend-pill.off { opacity: 0.45; }
.swatch { width: 12px; height: 3px; border-radius: 2px; display: inline-block; }
.svg-wrap {
  position: relative;
  width: 100%;
  user-select: none;
}
.svg-wrap svg {
  width: 100%;
  height: auto;
  display: block;
  background: var(--chart-bg);
  border: 1px solid var(--border);
  border-radius: 8px;
  cursor: crosshair;
}
.sub-tabs {
  display: flex;
  align-items: center;
  justify-content: space-between;
  margin: 10px 0 6px;
}
.tooltip {
  position: fixed;
  pointer-events: none;
  z-index: 50;
  background: rgba(15, 23, 42, 0.94);
  color: #f8fafc;
  padding: 8px 10px;
  border-radius: 8px;
  font-size: 12px;
  font-family: var(--mono);
  box-shadow: 0 6px 20px rgba(0, 0, 0, 0.18);
  display: none;
  max-width: 300px;
  line-height: 1.45;
}
.trades-card {
  max-height: 660px;
  display: flex;
  flex-direction: column;
}
.trades-scroll {
  overflow-y: auto;
  flex: 1;
  border-top: 1px solid var(--border);
  margin-top: 8px;
}
table.trades {
  width: 100%;
  border-collapse: collapse;
  font-size: 12px;
  font-family: var(--mono);
}
table.trades th {
  position: sticky;
  top: 0;
  background: #f8fafc;
  text-align: left;
  padding: 6px 6px;
  border-bottom: 1px solid var(--border);
  color: var(--muted);
  font-family: var(--sans);
}
table.trades td {
  padding: 6px 6px;
  border-bottom: 1px solid var(--border);
}
table.trades td:nth-child(1), table.trades td:nth-child(2) { white-space: nowrap; }
table.trades tbody tr { cursor: pointer; }
table.trades tbody tr:hover { background: var(--row-hover); }
table.trades tbody tr.selected { background: var(--row-sel); }
.footer-note {
  font-size: 11px;
  color: var(--muted);
  text-align: right;
  font-family: var(--mono);
}
  .replay-card { border-left: 4px solid var(--accent); background: var(--replay-bg); }
  .replay-summary-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(150px, 1fr)); gap: 10px; margin-bottom: 10px; }
  .replay-stat { background: var(--card); border: 1px solid var(--border); border-radius: 8px; padding: 8px 10px; }
  .replay-stat .k { font-size: 11px; color: var(--muted); }
  .replay-stat .v { font-family: var(--mono); font-size: 15px; font-weight: 700; margin-top: 2px; }
  .snapshot-table { width: 100%; border-collapse: collapse; font-size: 12px; background: var(--card); border: 1px solid var(--border); border-radius: 8px; overflow: hidden; }
  .snapshot-table th, .snapshot-table td { padding: 6px 8px; border-bottom: 1px solid var(--border); text-align: left; }
  .snapshot-table th { background: var(--surface-alt); color: var(--muted); font-weight: 600; }
  .snapshot-table td.num, .snapshot-table th.num { text-align: right; font-family: var(--mono); }
  .order-amt { display: inline-block; font-family: var(--mono); font-size: 12px; font-weight: 700; padding: 2px 7px; border-radius: 6px; background: var(--order-bg); color: var(--order-fg); }
  .bucket-holdings { font-family: var(--mono); font-size: 12px; color: var(--subtext); }

[data-theme="dark"] .badge-gray { background: #1e293b; color: #cbd5e1; }
[data-theme="dark"] .badge-blue { background: #1e3a5f; color: #93c5fd; }
[data-theme="dark"] .badge-green { background: #064e3b; color: #6ee7b7; }
[data-theme="dark"] .badge-red { background: #7f1d1d; color: #fca5a5; }
[data-theme="dark"] .badge-amber { background: #78350f; color: #fde68a; }
[data-theme="dark"] .legend-pill { background: var(--surface-alt); border-color: var(--border); color: var(--text); }
[data-theme="dark"] .svg-wrap { background: var(--card); border-color: var(--border); }
[data-theme="dark"] table.trades th { background: var(--surface-alt); }
.desc-lines { display: flex; flex-direction: column; gap: 6px; margin-top: 8px; }
.desc-line { font-size: 13px; color: var(--subtext); line-height: 1.6; padding: 4px 10px; border-radius: 6px; background: var(--surface-alt); }
.desc-line.layered { border-left: 3.5px solid var(--accent); display: flex; align-items: flex-start; gap: 7px; }
.desc-line.layered .bucket-dot { margin-top: 6px; }
.cond-summary { font-size: 12px; color: var(--subtext); line-height: 1.6; }
.cond-note { font-size: 11px; color: var(--muted); margin-top: 4px; line-height: 1.55; }
.perf-compare-wrap { display: flex; flex-direction: column; gap: 10px; }
.perf-compare-grid { display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 12px; }
@media (max-width: 900px) { .perf-compare-grid { grid-template-columns: 1fr; } }
.perf-col { background: var(--card); border: 1px solid var(--border); border-radius: 10px; padding: 12px 14px; display: flex; flex-direction: column; gap: 8px; }
.perf-col.primary { border: 2px solid var(--accent); background: var(--replay-bg); }
.perf-col-head { display: flex; justify-content: space-between; align-items: center; padding-bottom: 6px; border-bottom: 1px solid var(--border); }
.perf-col-title { font-weight: 700; font-size: 14px; color: var(--text); }
.perf-main-val { font-family: var(--mono); font-size: 24px; font-weight: 800; line-height: 1.15; }
.perf-sub-val { font-family: var(--mono); font-size: 12px; color: var(--muted); }
.perf-rows { display: flex; flex-direction: column; gap: 5px; margin-top: 2px; }
.perf-row { display: flex; justify-content: space-between; align-items: baseline; font-size: 12.5px; gap: 8px; }
.perf-row .rk { color: var(--muted); }
.perf-row .rv { font-family: var(--mono); font-weight: 700; color: var(--text); }
.perf-row .rv.pos { color: var(--buy); }
.perf-row .rv.neg { color: var(--sell); }
.perf-stats-strip { background: var(--card); border: 1px solid var(--border); border-radius: 10px; padding: 10px 14px; display: flex; flex-wrap: wrap; gap: 14px 24px; align-items: center; font-size: 12.5px; }
.perf-stat-item { display: flex; align-items: baseline; gap: 6px; }
.perf-stat-item .sk { color: var(--muted); }
.perf-stat-item .sv { font-family: var(--mono); font-weight: 700; color: var(--text); }
.perf-stat-item .sh { font-size: 11.5px; color: var(--muted); }
.no-trigger-box { border-top: 1px dashed var(--border); margin-top: 8px; padding: 10px 10px; border-radius: 6px; background: var(--surface-alt); font-size: 12.5px; color: var(--muted); }
.far-details { margin-top: 12px; border: 1px dashed var(--border); border-radius: 8px; padding: 8px 12px; background: var(--surface-alt); }
.far-details summary { cursor: pointer; font-size: 12.5px; font-weight: 600; color: var(--muted); user-select: none; list-style: none; display: flex; align-items: center; justify-content: space-between; padding: 2px 2px; border-radius: 4px; }
.far-details summary::-webkit-details-marker { display: none; }
.far-details summary:hover { color: var(--text); }
.far-details[open] summary .far-arrow { transform: rotate(90deg); }
.far-arrow { display: inline-block; transition: transform 0.15s; font-size: 11px; }
.far-grid { margin-top: 10px; display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 12px; }
@media (max-width: 1024px) { .far-grid { grid-template-columns: 1fr; } }
.far-col { background: var(--surface); border: 1px solid var(--border); border-radius: 8px; padding: 10px 12px; opacity: 0.85; }
.far-col-title { font-weight: 700; font-size: 13px; display: flex; align-items: center; gap: 6px; margin-bottom: 6px; color: var(--text); }
.far-col .cond-item { border-top: 1px dashed var(--border); padding-top: 6px; margin-top: 6px; }
</style>
</head>
<body>
<div id="stale-banner" class="stale-banner" role="alert" hidden></div>
<header class="topbar">
  <div class="brand">
    <h1 id="page-title">__TITLE__</h1>
    <span class="meta" id="meta-info"></span>
  </div>
  <div class="controls">
    <select id="strategy-select" aria-label="選擇策略"></select>
    <div class="btn-group" id="range-buttons">
      <button data-range="250">1Y</button>
      <button data-range="750">3Y</button>
      <button data-range="1250">5Y</button>
      <button data-range="2500">10Y</button>
      <button data-range="all" class="active">ALL</button>
    </div>
    <div class="btn-group" id="scale-buttons">
      <button data-scale="linear" class="active">線性</button>
      <button data-scale="log">對數</button>
    </div>
    <button id="btn-reset">重設縮放</button>
    <button id="btn-export">匯出 SVG</button>
    <button id="btn-theme" title="切換淺色／深色模式">🌙 深色</button>
  </div>
</header>

<main class="container">
  <section class="card strategy-banner" id="strategy-banner"></section>

  <section class="card replay-card" id="replay-section" style="display:none;">
    <div class="section-head">
      <div>
        <h2 id="replay-heading">自訂基準日現況與重播快照</h2>
        <div id="replay-sub" style="font-size:12px;color:var(--muted);margin-top:2px;"></div>
      </div>
      <div class="btn-group" id="view-mode-buttons">
        <button data-vmode="replay" class="active">基準日重播</button>
        <button data-vmode="full">全期回測</button>
      </div>
    </div>
    <div class="replay-summary-grid" id="replay-summary-grid"></div>
    <div style="overflow-x:auto;">
      <table class="snapshot-table">
        <thead>
          <tr>
            <th>桶別</th>
            <th>狀態</th>
            <th class="num">目標 / 實際佔比</th>
            <th class="num">持股市值</th>
            <th class="num">待命現金</th>
            <th class="num">合計</th>
            <th class="num">未實現</th>
          </tr>
        </thead>
        <tbody id="replay-snapshot-tbody"></tbody>
      </table>
    </div>
  </section>

  <section class="card">
    <div class="section-head">
      <div>
        <h2 id="tomorrow-heading">明日觸發條件</h2>
      </div>
      <div class="intraday-box">
        <label for="intraday-price">盤中輕量比對：</label>
        <input id="intraday-price" type="number" step="any" placeholder="盤中點數">
        <label for="intraday-pct">或漲跌幅 %</label>
        <input id="intraday-pct" type="number" step="0.01" placeholder="例如 -3.5">
        <button id="btn-clear-intraday" type="button">清除</button>
      </div>
    </div>
    <div class="tomorrow-grid" id="tomorrow-grid"></div>
    <div id="tomorrow-far-wrap"></div>
  </section>

  <section class="perf-compare-wrap" id="kpi-grid"></section>

  <section class="workspace">
    <div class="card">
      <div class="chart-toolbar">
        <div class="legend-bar" id="legend-bar"></div>
        <span style="font-size:12px;color:var(--muted);">滾輪縮放・拖曳平移</span>
      </div>
      <div class="svg-wrap">
        <svg id="main-svg" viewBox="0 0 960 390" xmlns="http://www.w3.org/2000/svg"></svg>
      </div>
      <div class="sub-tabs">
        <div class="btn-group" id="sub-tab-buttons">
          <button data-tab="equity" class="active">淨值與超額</button>
          <button data-tab="position">槓桿水位</button>
          <button data-tab="indicator">副圖指標</button>
        </div>
        <span id="sub-legend" style="font-size:12px;color:var(--muted);"></span>
      </div>
      <div class="svg-wrap">
        <svg id="sub-svg" viewBox="0 0 960 180" xmlns="http://www.w3.org/2000/svg"></svg>
      </div>
    </div>

    <aside class="card trades-card">
      <div class="section-head" style="margin-bottom:4px;">
        <h2>歷史成交明細</h2>
        <span id="trades-count" class="badge badge-gray">0 筆</span>
      </div>
      <div style="font-size:12px;color:var(--muted);">點擊任一列即可跳轉放大該交易區間</div>
      <div class="trades-scroll">
        <table class="trades">
          <thead>
            <tr>
              <th>日期</th>
              <th>方向</th>
              <th>桶別</th>
              <th style="text-align:right;">價位</th>
              <th style="text-align:right;">報酬</th>
            </tr>
          </thead>
          <tbody id="trades-tbody"></tbody>
        </table>
      </div>
    </aside>
  </section>

  <div class="footer-note" id="footer-note"></div>
</main>

<div class="tooltip" id="tooltip"></div>
<script id="viewer-bundle" type="application/json">__BUNDLE_JSON__</script>
<script>
(function() {
  "use strict";
  const BUNDLE = JSON.parse(document.getElementById("viewer-bundle").textContent);
  const N = BUNDLE.prices.dates.length;
  const savedTheme = (() => { try { return localStorage.getItem("twbacktest_theme") || "dark"; } catch (_) { return "dark"; } })();
  const state = {
    theme: savedTheme,
    stratIdx: 0,
    viewMode: "replay",
    viewStart: 0,
    viewEnd: Math.max(0, N - 1),
    scale: "linear",
    subTab: "equity",
    hiddenOverlays: new Set(),
    hiddenBuckets: new Set(),
    intradayPrice: null,
    selectedTradeIdx: null,
    dragging: false,
    dragStartX: 0,
    dragStartView: [0, Math.max(0, N - 1)],
  };
  document.documentElement.dataset.theme = state.theme;

  const $ = (id) => document.getElementById(id);
  const fmtNum = (v, d = 2) => (v == null || !isFinite(v)) ? "—" : Number(v).toLocaleString("en-US", { minimumFractionDigits: d, maximumFractionDigits: d });
  const fmtPct = (v, d = 2, sign = true) => {
    if (v == null || !isFinite(v)) return "—";
    const p = v * 100;
    return (sign && p > 0 ? "+" : "") + p.toFixed(d) + "%";
  };
  const fmtPP = (v, d = 2) => {
    if (v == null || !isFinite(v)) return "—";
    return (v > 0 ? "+" : "") + Number(v).toFixed(d) + " pp";
  };
  const esc = (s) => String(s == null ? "" : s).replace(/[&<>"']/g, (m) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[m]));

  const BUCKET_PALETTE_LIGHT = [
    { primary: "#2563eb", sell: "#2563eb", cost: "#93c5fd" },  // 層1 寶藍
    { primary: "#ea580c", sell: "#ea580c", cost: "#fdba74" },  // 層2 鮮橘
    { primary: "#ca8a04", sell: "#ca8a04", cost: "#facc15" },  // 層3 金黃（無綠色）
    { primary: "#e11d48", sell: "#e11d48", cost: "#fda4af" },
    { primary: "#4f46e5", sell: "#4f46e5", cost: "#a5b4fc" },
    { primary: "#0891b2", sell: "#0891b2", cost: "#67e8f9" },
  ];
  const BUCKET_PALETTE_DARK = [
    { primary: "#38bdf8", sell: "#38bdf8", cost: "#7dd3fc" },  // 層1 亮天藍
    { primary: "#fb923c", sell: "#fb923c", cost: "#fdba74" },  // 層2 亮琥珀橘
    { primary: "#fde047", sell: "#fde047", cost: "#fef08a" },  // 層3 亮金黃（黑底超高對比）
    { primary: "#fb7185", sell: "#fb7185", cost: "#fda4af" },
    { primary: "#a5b4fc", sell: "#a5b4fc", cost: "#c7d2fe" },
    { primary: "#22d3ee", sell: "#22d3ee", cost: "#67e8f9" },
  ];
  function isDark() { return state.theme === "dark"; }
  function themeColors() {
    return isDark()
      ? { bg: "#0d1526", grid: "#1e293b", vgrid: "#162032", axis: "#94a3b8", close: "#f8fafc", markerBg: "#0f172a", markerEdge: "#0f172a", shade: "#60a5fa", shadeOp: "0.10", stratLine: "#60a5fa", b1xLine: "#94a3b8", bLevLine: "#fbbf24" }
      : { bg: "#ffffff", grid: "#f1f5f9", vgrid: "#f8fafc", axis: "#64748b", close: "#111827", markerBg: "#ffffff", markerEdge: "#ffffff", shade: "#2563eb", shadeOp: "0.06", stratLine: "#2563eb", b1xLine: "#64748b", bLevLine: "#d97706" };
  }
  function activePalette() { return isDark() ? BUCKET_PALETTE_DARK : BUCKET_PALETTE_LIGHT; }
  function splitClauses(text) {
    if (!text) return [];
    const raw = String(text).replace(/\r\n/g, "\n").split("\n");
    const out = [];
    raw.forEach((line) => {
      const segs = line.split(/(?<=[。；])/);
      segs.forEach((seg) => {
        const s = seg.trim();
        if (s) out.push(s);
      });
    });
    return out;
  }
  function formatLinesHtml(text) {
    return splitClauses(text).map((s) => esc(s)).join("<br>");
  }

  function curStrat() { return BUNDLE.strategies[state.stratIdx]; }
  function bucketNamesOrder() {
    const s = curStrat();
    const names = [];
    const seen = new Set();
    const add = (n) => { if (n && !seen.has(n)) { seen.add(n); names.push(n); } };
    const tm = s && s.tomorrow_signals && s.tomorrow_signals.buckets ? s.tomorrow_signals.buckets : [];
    tm.forEach((b) => add(b.bucket));
    (s && s.trades ? s.trades : []).forEach((t) => add(t.bucket));
    return names;
  }
  function bucketStyle(name) {
    const names = bucketNamesOrder();
    const idx = names.indexOf(name);
    const pal = activePalette();
    return pal[(idx >= 0 ? idx : 0) % pal.length];
  }
  function overlayColor(ol) {
    let pal = null;
    if (ol.bucket) {
      pal = bucketStyle(ol.bucket);
    } else if (ol.id) {
      const m = ol.id.match(/^b(\d+)_/);
      if (m) {
        const p = activePalette();
        pal = p[Number(m[1]) % p.length];
      }
    }
    if (pal) {
      if (ol.id && ol.id.endsWith("_sell")) return pal.sell;
      if (ol.id && ol.id.endsWith("_cost")) return pal.cost;
      return pal.primary;
    }
    return ol.color;
  }
  function overlayStyle(ol) {
    if (ol.id && ol.id.endsWith("_sell")) return "dashdot";
    return ol.style;
  }
  function hasReplay() { const s = curStrat(); return !!(s && s.replay); }
  function isReplayMode() { return hasReplay() && state.viewMode === "replay"; }
  function activeTomorrow() { const s = curStrat(); return isReplayMode() ? s.replay.tomorrow_signals : s.tomorrow_signals; }
  function activeTrades() {
    const s = curStrat();
    if (!isReplayMode()) return s.trades;
    const off = Math.max(0, s.replay.as_of_index);
    return s.replay.trades.map((t) => Object.assign({}, t, { day_index: t.day_index + off }));
  }
  function activeEquityAt(i) {
    const s = curStrat();
    if (!isReplayMode()) return s.equity[i];
    const ri = i - s.replay.as_of_index;
    return (ri >= 0 && ri < s.replay.equity.length) ? s.replay.equity[ri] : null;
  }
  function activePosAt(i) {
    const s = curStrat();
    if (!isReplayMode()) {
      const arr = s.effective_leverage || s.position;
      return arr[i];
    }
    const ri = i - s.replay.as_of_index;
    const arr = s.replay.effective_leverage || s.replay.position;
    return (ri >= 0 && ri < arr.length) ? arr[ri] : null;
  }

  // 行情過期判斷（純函式）：回傳預期最新交易日 "YYYY-MM-DD"；資料夠新或輸入無效回傳 null。
  // 以 Asia/Taipei（UTC+8）計：平日 17:30 後預期為今天，否則往前找最近平日；不處理國定假日。
  function staleExpectedDate(endDate, now) {
    if (!/^\d{4}-\d{2}-\d{2}$/.test(String(endDate || ""))) return null;
    const tp = new Date(now.getTime() + 8 * 3600 * 1000);
    let day = Date.UTC(tp.getUTCFullYear(), tp.getUTCMonth(), tp.getUTCDate());
    const afterClose = tp.getUTCHours() * 60 + tp.getUTCMinutes() >= 17 * 60 + 30;
    const isWeekday = (t) => { const w = new Date(t).getUTCDay(); return w >= 1 && w <= 5; };
    if (!(isWeekday(day) && afterClose)) {
      day -= 86400000;
      while (!isWeekday(day)) day -= 86400000;
    }
    const expected = new Date(day).toISOString().slice(0, 10);
    return String(endDate) < expected ? expected : null;
  }

  function initStaleBanner() {
    const expected = staleExpectedDate(BUNDLE.meta.end_date, new Date());
    const el = $("stale-banner");
    if (!el) return;
    if (expected) {
      el.textContent = `行情資料停在 ${BUNDLE.meta.end_date}，預期應有 ${expected} 的盤後資料（遇國定假日可忽略）`;
      el.hidden = false;
    } else {
      el.hidden = true;
    }
  }

  function initHeader() {
    $("meta-info").textContent = `${BUNDLE.meta.start_date} ~ ${BUNDLE.meta.end_date} (${N} 交易日)`;
    $("footer-note").textContent = `tw-backtest v${BUNDLE.meta.framework_version} | schema v${BUNDLE.schema_version} | 產出時間 ${BUNDLE.meta.generated_at}`;

    const sel = $("strategy-select");
    sel.innerHTML = "";
    const groups = new Map();
    BUNDLE.strategies.forEach((s, idx) => {
      const g = s.group || "預設";
      if (!groups.has(g)) groups.set(g, []);
      groups.get(g).push({ s, idx });
    });
    groups.forEach((items, gName) => {
      const og = document.createElement("optgroup");
      og.label = gName;
      items.forEach(({ s, idx }) => {
        const opt = document.createElement("option");
        opt.value = String(idx);
        opt.textContent = s.name;
        og.appendChild(opt);
      });
      sel.appendChild(og);
    });
    const firstRepIdx = BUNDLE.strategies.findIndex((s) => !!s.replay);
    if (firstRepIdx >= 0) {
      state.stratIdx = firstRepIdx;
      sel.value = String(firstRepIdx);
      state.viewMode = "replay";
      const rep = BUNDLE.strategies[firstRepIdx].replay;
      state.viewStart = Math.max(0, Math.min(N - 1, rep.as_of_index - 20));
      state.viewEnd = N - 1;
    }

    sel.addEventListener("change", () => {
      state.stratIdx = Number(sel.value);
      state.hiddenOverlays.clear();
      state.hiddenBuckets.clear();
      state.selectedTradeIdx = null;
      if (hasReplay() && state.viewMode === "replay") {
        const rep = curStrat().replay;
        state.viewStart = Math.max(0, Math.min(N - 1, rep.as_of_index - 20));
        state.viewEnd = N - 1;
      }
      renderAll();
    });

    const vmBox = $("view-mode-buttons");
    if (vmBox) {
      vmBox.addEventListener("click", (e) => {
        const btn = e.target.closest("button[data-vmode]");
        if (!btn) return;
        state.viewMode = btn.dataset.vmode;
        vmBox.querySelectorAll("button").forEach((b) => b.classList.toggle("active", b.dataset.vmode === state.viewMode));
        if (isReplayMode()) {
          const rep = curStrat().replay;
          state.viewStart = Math.max(0, Math.min(N - 1, rep.as_of_index - 20));
          state.viewEnd = N - 1;
        } else {
          state.viewStart = 0;
          state.viewEnd = N - 1;
        }
        state.selectedTradeIdx = null;
        renderAll();
      });
    }

    $("range-buttons").addEventListener("click", (e) => {
      const btn = e.target.closest("button[data-range]");
      if (!btn) return;
      document.querySelectorAll("#range-buttons button").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      const r = btn.dataset.range;
      if (r === "all") {
        state.viewStart = 0;
        state.viewEnd = N - 1;
      } else {
        const span = Math.min(N, Number(r));
        state.viewEnd = N - 1;
        state.viewStart = Math.max(0, N - span);
      }
      renderCharts();
    });

    $("scale-buttons").addEventListener("click", (e) => {
      const btn = e.target.closest("button[data-scale]");
      if (!btn) return;
      document.querySelectorAll("#scale-buttons button").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      state.scale = btn.dataset.scale;
      renderCharts();
    });

    $("btn-reset").addEventListener("click", () => {
      state.viewStart = 0;
      state.viewEnd = N - 1;
      document.querySelectorAll("#range-buttons button").forEach((b) => b.classList.toggle("active", b.dataset.range === "all"));
      renderCharts();
    });

    $("sub-tab-buttons").addEventListener("click", (e) => {
      const btn = e.target.closest("button[data-tab]");
      if (!btn) return;
      document.querySelectorAll("#sub-tab-buttons button").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      state.subTab = btn.dataset.tab;
      renderSubChart();
    });

    const inpPrice = $("intraday-price");
    const inpPct = $("intraday-pct");
    inpPrice.addEventListener("input", () => {
      const v = parseFloat(inpPrice.value);
      const lastC = activeTomorrow().last_close;
      if (isFinite(v) && v > 0 && lastC > 0) {
        state.intradayPrice = v;
        inpPct.value = ((v / lastC - 1) * 100).toFixed(2);
      } else {
        state.intradayPrice = null;
        if (!inpPrice.value) inpPct.value = "";
      }
      renderTomorrow();
    });
    inpPct.addEventListener("input", () => {
      const p = parseFloat(inpPct.value);
      const lastC = activeTomorrow().last_close;
      if (isFinite(p) && lastC > 0) {
        const est = lastC * (1 + p / 100);
        state.intradayPrice = est;
        inpPrice.value = est.toFixed(2);
      } else {
        state.intradayPrice = null;
        if (!inpPct.value) inpPrice.value = "";
      }
      renderTomorrow();
    });
    $("btn-clear-intraday").addEventListener("click", () => {
      state.intradayPrice = null;
      inpPrice.value = "";
      inpPct.value = "";
      renderTomorrow();
    });

    $("btn-export").addEventListener("click", exportSvg);
    const btnTheme = $("btn-theme");
    const syncThemeBtn = () => { if (btnTheme) btnTheme.textContent = isDark() ? "☀️ 淺色" : "🌙 深色"; };
    syncThemeBtn();
    if (btnTheme) {
      btnTheme.addEventListener("click", () => {
        state.theme = isDark() ? "light" : "dark";
        document.documentElement.dataset.theme = state.theme;
        try { localStorage.setItem("twbacktest_theme", state.theme); } catch (_) {}
        syncThemeBtn();
        renderAll();
      });
    }
  }

  function matchLayerColor(line) {
    const names = bucketNamesOrder();
    const pal = activePalette();
    for (let i = 0; i < names.length; i++) {
      const m = line.match(/^層\s*(\d+)/);
      if (m && Number(m[1]) - 1 === i) return pal[i % pal.length].primary;
      const prefix = names[i].split("(")[0].trim();
      if (prefix && line.startsWith(prefix)) return pal[i % pal.length].primary;
    }
    return null;
  }

  function renderBanner() {
    const s = curStrat();
    const statusCls = s.status === "active" ? "badge-green" : "badge-gray";
    const rawLines = String(s.description || "").replace(/\r\n/g, "\n").split("\n").map((x) => x.trim()).filter(Boolean);
    const descHtml = rawLines.length
      ? rawLines.map((ln) => {
          const col = matchLayerColor(ln);
          const bodyHtml = formatLinesHtml(ln);
          if (col) {
            return `<div class="desc-line layered" style="border-left-color:${col};"><span class="bucket-dot" style="background:${col};"></span><div>${bodyHtml}</div></div>`;
          }
          return `<div class="desc-line">${bodyHtml}</div>`;
        }).join("")
      : `<div class="desc-line">—</div>`;
    $("strategy-banner").innerHTML = `
      <div class="title-row">
        <strong>${esc(s.name)}</strong>
        <span class="badge badge-blue">${esc(s.group)}</span>
        <span class="badge ${statusCls}">${esc(s.status)}</span>
      </div>
      <div class="desc-lines">${descHtml}</div>
    `;
  }

  function renderReplaySnapshot() {
    const sec = $("replay-section");
    if (!hasReplay()) {
      sec.style.display = "none";
      return;
    }
    sec.style.display = "block";
    const rep = curStrat().replay;
    const vmBox = $("view-mode-buttons");
    if (vmBox) {
      vmBox.querySelectorAll("button").forEach((b) => b.classList.toggle("active", b.dataset.vmode === state.viewMode));
    }
    const shiftTxt = rep.as_of_date_shifted
      ? `（輸入 ${rep.as_of_date_requested} 為非交易日，對齊最近前交易日 ${rep.as_of_date_aligned}）`
      : "";
    $("replay-heading").textContent = `基準日現況與重播快照（${rep.as_of_date_aligned} → ${BUNDLE.meta.end_date}）`;
    const modeLabel = rep.mode === "simple" ? "簡易總額自動歸桶" : "進階逐桶指定";
    const cfCount = (rep.cashflow_events || []).length;
    $("replay-sub").innerHTML = `模式：${esc(modeLabel)}${esc(shiftTxt)}<br>重播天數：${rep.dates.length} 交易日 ｜ 期間現金流：${cfCount} 筆（合計 ${fmtNum(rep.total_injected, 0)}）`;

    const tm = rep.tomorrow_signals;
    const stats = [
      { k: "基準日起始資金", v: fmtNum(rep.initial_total, 0) },
      { k: "期間新資金注入", v: fmtNum(rep.total_injected, 0) },
      { k: "最新總資產", v: fmtNum(tm.total_nav, 0) },
      { k: "持股市值 / 現金", v: `${fmtNum(tm.total_market_value, 0)} / ${fmtNum(tm.total_cash, 0)}` },
      { k: "總槓桿水位（正 2 算 2 倍）", v: `${fmtPct(tm.effective_leverage ?? tm.current_position, 1, false)} (${fmtNum(tm.effective_leverage ?? tm.current_position, 2)}×)` },
    ];
    $("replay-summary-grid").innerHTML = stats.map((st) => `
      <div class="replay-stat">
        <div class="k">${st.k}</div>
        <div class="v">${st.v}</div>
      </div>
    `).join("");

    $("replay-snapshot-tbody").innerHTML = (rep.bucket_snapshots || []).map((b) => {
      const symTag = b.symbol ? ` <span class="badge badge-gray">${esc(b.symbol)}</span>` : "";
      const levTag = b.leverage && Math.abs(b.leverage - 1) > 1e-6 ? ` <span class="badge badge-amber">${b.leverage}×</span>` : "";
      const assumeTag = b.cost_assumed ? ` <span class="badge badge-amber" title="未填平均成本，暫以基準日收盤估算">預設成本</span>` : "";
      const urTxt = b.unrealized_return == null ? "—" : fmtPct(b.unrealized_return, 2);
      const urCls = b.unrealized_return == null ? "" : (b.unrealized_return >= 0 ? "pos" : "neg");
      return `
        <tr>
          <td><span class="bucket-dot" style="background:${bucketStyle(b.bucket).primary};margin-right:6px;"></span><strong>${esc(b.bucket)}</strong>${symTag}${levTag}${assumeTag}</td>
          <td>${esc(b.state_label)}</td>
          <td class="num">${(b.target_weight * 100).toFixed(0)}% / ${(b.actual_weight * 100).toFixed(1)}%</td>
          <td class="num">${fmtNum(b.market_value, 0)}</td>
          <td class="num">${fmtNum(b.cash, 0)}</td>
          <td class="num">${fmtNum(b.total_value, 0)}</td>
          <td class="num ${urCls}">${urTxt}</td>
        </tr>
      `;
    }).join("");
  }

  const TWSE_DAILY_LIMIT = 0.10;
  function isTomorrowReachable(c) {
    if (!c) return false;
    if (c.execution_mode === "next_open_confirmed") return true;
    if (c.action === "hold" && c.trigger_price == null) return false;
    if (c.trigger_price != null && c.pct_from_close != null) {
      return Math.abs(c.pct_from_close) <= TWSE_DAILY_LIMIT + 1e-9;
    }
    return c.action !== "hold";
  }

  function renderCondCard(c, mutedStyle) {
    const actCls = mutedStyle
      ? "badge-gray"
      : (c.action === "buy" ? "badge-red" : ((c.action === "sell" || c.action === "rebalance_sell") ? "badge-green" : (c.action === "arm_alert" ? "badge-amber" : "badge-gray")));
    const actLabel = { buy: "買進", sell: "賣出", rebalance_sell: "護欄降檔", arm_alert: "警戒", hold: "持有" }[c.action] || c.action;
    const execCls = mutedStyle
      ? "badge-gray"
      : (c.execution_mode === "intraday_touch" ? "badge-blue" : (c.execution_mode === "next_open_confirmed" ? "badge-red" : "badge-gray"));
    let liveHtml = "";
    if (!mutedStyle && state.intradayPrice != null && c.trigger_price != null && c.action !== "hold") {
      const diff = c.trigger_price / state.intradayPrice - 1;
      const isDropTrigger = (c.action === "buy" && c.pct_from_close <= 0) || (c.action === "sell" && c.pct_from_close <= 0) || c.action === "arm_alert";
      const isHit = isDropTrigger ? (state.intradayPrice <= c.trigger_price) : (state.intradayPrice >= c.trigger_price);
      liveHtml = isHit
        ? `<span class="cond-live hit">已達觸發價！</span>`
        : `<span class="cond-live near">距觸發 ${fmtPct(diff)}</span>`;
    }
    const priceLine = c.trigger_price != null
      ? `<span class="cond-price">${fmtNum(c.trigger_price)}</span> <span style="font-family:var(--mono);font-size:12px;color:var(--muted);">(${fmtPct(c.pct_from_close)})</span>`
      : "";
    let amtHtml = "";
    if (!mutedStyle && c.estimated_order_amount != null && c.estimated_order_amount > 0) {
      const prefix = c.action === "buy" ? "預估買進金額" : (c.action === "rebalance_sell" ? "預估降檔賣出" : "預估賣出金額");
      amtHtml = `<span class="order-amt">${prefix} ${fmtNum(c.estimated_order_amount, 0)}</span>`;
    } else if (!mutedStyle && c.standby_cash != null && c.standby_cash > 0 && c.action === "arm_alert") {
      amtHtml = `<span class="order-amt">待命現金 ${fmtNum(c.standby_cash, 0)}</span>`;
    }
    const noteLine = c.volume_note ? `<div class="cond-note">附加門檻：${formatLinesHtml(c.volume_note)}</div>` : "";
    return `
      <div class="cond-item">
        <div class="cond-top">
          <span class="badge ${actCls}">${actLabel}</span>
          <span class="badge ${execCls}">${esc(c.execution_label)}</span>
          ${priceLine}
          ${amtHtml}
          ${liveHtml}
        </div>
        <div class="cond-summary">${formatLinesHtml(c.summary)}</div>
        ${noteLine}
      </div>
    `;
  }

  function renderTomorrow() {
    const tm = activeTomorrow();
    const modeTag = isReplayMode() ? "【重播現況】" : "";
    const levTxt = tm.effective_leverage != null ? `｜實質曝險 ${fmtNum(tm.effective_leverage, 2)}×` : "";
    let totalReachable = 0;
    let totalFar = 0;
    const farColsHtml = [];
    const cardsHtml = tm.buckets.map((b) => {
      const stCls = b.state === "holding" ? "badge-blue" : (b.state === "armed" ? "badge-amber" : "badge-gray");
      const symTag = b.symbol ? ` <span class="badge badge-gray">${esc(b.symbol)}</span>` : "";
      const levTag = b.leverage && Math.abs(b.leverage - 1) > 1e-6 ? ` <span class="badge badge-amber">${b.leverage}×</span>` : "";
      const holdLine = (b.total_value != null)
        ? `<div class="bucket-holdings">持倉 ${fmtNum(b.market_value, 0)} ｜ 現金 ${fmtNum(b.cash, 0)} ｜ 實際佔比 ${fmtPct(b.actual_weight, 1, false)}</div>`
        : "";
      const assumeNote = b.cost_assumed ? ` <span class="badge badge-amber">成本以基準日估算</span>` : "";
      const anchorStatusMap = {
        inherited: { text: "已接軌歷史買訊", cls: "badge-blue" },
        manual: { text: "手動指定訊號基準", cls: "badge-blue" },
        orphan_fallback_cost: { text: "過渡倉・策略空手（以成本起算）", cls: "badge-amber" },
        orphan_immediate_trailing: { text: "過渡倉・策略空手（已啟動保本移動停利）", cls: "badge-amber" },
      };
      const anchorBadge = (b.signal_anchor_status && anchorStatusMap[b.signal_anchor_status])
        ? ` <span class="badge ${anchorStatusMap[b.signal_anchor_status].cls}">${anchorStatusMap[b.signal_anchor_status].text}</span>`
        : "";
      const hasDistinctAnchor = (b.avg_cost != null && b.signal_entry_price != null && Math.abs(b.signal_entry_price - b.avg_cost) > 1e-4) || Boolean(anchorBadge);
      const peakTxt = b.peak_close != null ? ` ｜ 波段高 ${fmtNum(b.peak_close)}` : "";
      const anchorLine = hasDistinctAnchor && b.signal_entry_price != null
        ? `<div class="bucket-cost">策略基準 ${fmtNum(b.signal_entry_price)}${peakTxt}${anchorBadge}</div>`
        : "";
      const costLine = b.avg_cost != null
        ? `<div class="bucket-cost">帳面均價 ${fmtNum(b.avg_cost)} ｜ 未實現 <span class="${b.unrealized_return >= 0 ? "pos" : "neg"}">${fmtPct(b.unrealized_return)}</span>${assumeNote}</div>${anchorLine}`
        : `<div class="bucket-cost">目前無持倉</div>`;

      const allConds = b.conditions || [];
      const reachable = allConds.filter(isTomorrowReachable);
      const unreachable = allConds.filter((c) => !isTomorrowReachable(c));
      totalReachable += reachable.length;
      totalFar += unreachable.length;

      const bCol = bucketStyle(b.bucket).primary;
      const farBody = unreachable.length
        ? unreachable.map((c) => renderCondCard(c, true)).join("")
        : `<div class="cond-summary" style="color:var(--muted);">無遠端門檻</div>`;
      farColsHtml.push(`
        <div class="far-col" style="border-left:3px solid ${bCol};">
          <div class="far-col-title"><span class="bucket-dot" style="background:${bCol};"></span><span>${esc(b.bucket)}</span></div>
          ${farBody}
        </div>
      `);

      const mainCondsHtml = reachable.length
        ? reachable.map((c) => renderCondCard(c, false)).join("")
        : `<div class="no-trigger-box">明日無可觸發條件（台股 ±10% 漲跌停內無買賣訊號）</div>`;

      return `
        <div class="bucket-card" style="border-left:4px solid ${bCol};">
          <div class="bucket-head">
            <span class="bucket-name"><span class="bucket-dot" style="background:${bCol};"></span><span class="bucket-title-text">${esc(b.bucket)}</span></span>
            <span class="badge ${stCls}" style="flex-shrink:0;">${esc(b.state_label)}</span>
          </div>
          <div class="bucket-meta-badges">
            <span class="badge badge-gray">${(b.weight * 100).toFixed(0)}%</span>${symTag}${levTag}
          </div>
          ${holdLine}
          ${costLine}
          ${mainCondsHtml}
        </div>
      `;
    }).join("");

    const statusBadge = totalReachable > 0
      ? ` <span class="badge badge-red">明日可觸發 ${totalReachable} 筆（±10% 內）</span>`
      : ` <span class="badge badge-gray">明日無須掛單（±10% 內無觸發）</span>`;
    $("tomorrow-heading").innerHTML = `${esc(modeTag)}明日觸發條件與預估下單金額（基準收盤 ${esc(tm.as_of_date)}：${fmtNum(tm.last_close)}｜槓桿水位 ${fmtPct(tm.effective_leverage ?? tm.current_position, 1, false)}${esc(levTxt)}）${statusBadge}`;
    $("tomorrow-grid").innerHTML = cardsHtml;
    $("tomorrow-far-wrap").innerHTML = totalFar > 0
      ? `<details class="far-details">
          <summary><span>展開全部遠端門檻／備查（明日 ±10% 無法觸發，共 ${totalFar} 筆）</span><span class="far-arrow">▶</span></summary>
          <div class="far-grid">${farColsHtml.join("")}</div>
        </details>`
      : "";
  }

  function activeBaseline() {
    const s = curStrat();
    if (isReplayMode() && s.replay && s.replay.baseline) {
      return s.replay.baseline;
    }
    if (s.baseline) {
      return s.baseline;
    }
    return {
      exposure: 1.0,
      label: "1× 不曝險 All-in",
      equity: BUNDLE.baseline.equity,
      metrics: BUNDLE.baseline.metrics,
    };
  }
  function activeBaseline1x() {
    const s = curStrat();
    if (isReplayMode() && s.replay && s.replay.baseline_1x) {
      return s.replay.baseline_1x;
    }
    return {
      exposure: 1.0,
      label: "1× 不曝險 All-in",
      equity: BUNDLE.baseline.equity,
      metrics: BUNDLE.baseline.metrics,
    };
  }
  function activeBaselineEquityAt(viewIdx) {
    const s = curStrat();
    if (isReplayMode() && s.replay && s.replay.baseline) {
      const off = viewIdx - s.replay.as_of_index;
      return (off >= 0 && off < s.replay.baseline.equity.length) ? s.replay.baseline.equity[off] : null;
    }
    const bl = activeBaseline();
    return bl.equity[viewIdx];
  }
  function activeBaseline1xEquityAt(viewIdx) {
    const s = curStrat();
    if (isReplayMode() && s.replay && s.replay.baseline_1x) {
      const off = viewIdx - s.replay.as_of_index;
      return (off >= 0 && off < s.replay.baseline_1x.equity.length) ? s.replay.baseline_1x.equity[off] : null;
    }
    return BUNDLE.baseline.equity[viewIdx];
  }
  function renderKpis() {
    const s = curStrat();
    const m = isReplayMode() ? s.replay.metrics : s.metrics;
    const bl1x = activeBaseline1x();
    const bm1x = bl1x.metrics;
    const blLev = activeBaseline();
    const bmLev = blLev.metrics;
    const hasDistinctLev = Math.abs((blLev.exposure || 1) - 1) > 1e-4;
    const totalDays = isReplayMode() ? s.replay.dates.length : N;
    const flatDays = Math.round((m.flat_ratio || 0) * totalDays);

    const ex1xTot = (m.total_return - bm1x.total_return) * 100;
    const ex1xCagr = (m.cagr - bm1x.cagr) * 100;
    const exLevTot = (m.total_return - bmLev.total_return) * 100;
    const exLevCagr = (m.cagr - bmLev.cagr) * 100;

    const levTitle = hasDistinctLev ? `${Number(blLev.exposure).toFixed(2)}× 同曝險 All-in` : "同曝險 All-in";
    const colCard = (title, badge, met, isPrimary, extraRows) => `
      <div class="perf-col ${isPrimary ? "primary" : ""}">
        <div class="perf-col-head">
          <span class="perf-col-title">${esc(title)}</span>
          <span class="badge ${isPrimary ? "badge-blue" : "badge-gray"}">${esc(badge)}</span>
        </div>
        <div>
          <div class="perf-main-val ${met.total_return >= 0 ? "pos" : "neg"}">${fmtPct(met.total_return)}</div>
          <div class="perf-sub-val">${fmtNum(met.multiple, 3)}× ｜ 期末總值 ${fmtNum(met.final_nav, 0)}</div>
        </div>
        <div class="perf-rows">
          <div class="perf-row"><span class="rk">年化報酬 CAGR</span><span class="rv">${fmtPct(met.cagr)}</span></div>
          <div class="perf-row"><span class="rk">最大回撤 MDD</span><span class="rv">-${(met.max_drawdown * 100).toFixed(2)}%</span></div>
          ${extraRows || ""}
        </div>
      </div>
    `;

    const stratExtra = `
      <div class="perf-row"><span class="rk">相對 1× 超額</span><span class="rv ${ex1xTot >= 0 ? "pos" : "neg"}">${fmtPP(ex1xTot)}（年化 ${fmtPP(ex1xCagr)}）</span></div>
      ${hasDistinctLev ? `<div class="perf-row"><span class="rk">相對 ${Number(blLev.exposure).toFixed(2)}× 超額</span><span class="rv ${exLevTot >= 0 ? "pos" : "neg"}">${fmtPP(exLevTot)}（年化 ${fmtPP(exLevCagr)}）</span></div>` : ""}
    `;
    const b1xExtra = `<div class="perf-row"><span class="rk">與本策略差額</span><span class="rv">${fmtPP(-ex1xTot)}</span></div>`;
    const bLevExtra = `<div class="perf-row"><span class="rk">與本策略差額</span><span class="rv">${fmtPP(-exLevTot)}</span></div>`;

    const colsHtml = hasDistinctLev
      ? colCard("1. 本策略", isReplayMode() ? "重播" : "全期", m, true, stratExtra)
        + colCard("2. 1× 不曝險 All-in", "無槓桿基準", bm1x, false, b1xExtra)
        + colCard(`3. ${levTitle}`, "同曝險基準", bmLev, false, bLevExtra)
      : colCard("1. 本策略", isReplayMode() ? "重播" : "全期", m, true, stratExtra)
        + colCard("2. 1× 不曝險 All-in", "無槓桿基準", bm1x, false, b1xExtra);

    const stripHtml = `
      <div class="perf-stats-strip">
        <div class="perf-stat-item"><span class="sk">總交易筆數</span><span class="sv">${m.trade_count} 筆</span><span class="sh">（買 ${m.buy_count} ／ 賣 ${m.sell_count}）</span></div>
        <div class="perf-stat-item"><span class="sk">已實現勝率</span><span class="sv">${m.win_rate == null ? "—" : fmtPct(m.win_rate, 1, false)}</span></div>
        <div class="perf-stat-item" title="全組合 3 桶同時為 0% 持股、100% 現金的交易日佔比"><span class="sk">全倉 0 持股天數比</span><span class="sv">${fmtPct(m.flat_ratio, 1, false)}</span><span class="sh">（約 ${flatDays} ／ ${totalDays} 交易日完全未持股）</span></div>
      </div>
    `;
    $("kpi-grid").innerHTML = `<div class="perf-compare-grid">${colsHtml}</div>${stripHtml}`;
  }

  function renderTradesTable() {
    const trs = activeTrades();
    $("trades-count").textContent = `${trs.length} 筆`;
    const tbody = $("trades-tbody");
    tbody.innerHTML = trs.map((t, idx) => {
      const bPal = bucketStyle(t.bucket);
      const sideCol = t.side === "buy" ? bPal.primary : bPal.sell;
      const sideText = t.side === "buy" ? "▲ 買" : "▽ 賣";
      const retText = t.trade_return == null ? "—" : fmtPct(t.trade_return, 1);
      const retCls = t.trade_return == null ? "" : (t.trade_return >= 0 ? "pos" : "neg");
      const selCls = state.selectedTradeIdx === idx ? "selected" : "";
      return `
        <tr data-tidx="${idx}" class="${selCls}">
          <td>${esc(t.date)}</td>
          <td style="font-weight:700;color:${sideCol};">${sideText}</td>
          <td style="font-family:var(--sans);"><span class="bucket-dot" style="background:${bPal.primary};margin-right:5px;"></span>${esc(t.bucket)}</td>
          <td style="text-align:right;">${fmtNum(t.price)}</td>
          <td style="text-align:right;" class="${retCls}">${retText}</td>
        </tr>
      `;
    }).join("");
    tbody.onclick = (e) => {
      const tr = e.target.closest("tr[data-tidx]");
      if (!tr) return;
      const idx = Number(tr.dataset.tidx);
      state.selectedTradeIdx = idx;
      const dayIdx = activeTrades()[idx].day_index;
      const pad = 90;
      state.viewStart = Math.max(0, dayIdx - pad);
      state.viewEnd = Math.min(N - 1, dayIdx + pad);
      if (state.viewEnd - state.viewStart < 30) {
        state.viewStart = Math.max(0, state.viewEnd - 30);
      }
      document.querySelectorAll("#range-buttons button").forEach((b) => b.classList.remove("active"));
      renderTradesTable();
      renderCharts();
    };
  }

  function renderLegend() {
    const s = curStrat();
    const bar = $("legend-bar");
    const items = [
      `<span class="legend-pill" style="cursor:default;"><span class="swatch" style="background:${themeColors().close};"></span>還原權值收盤</span>`,
    ];
    bucketNamesOrder().forEach((bName) => {
      const pal = bucketStyle(bName);
      const off = state.hiddenBuckets.has(bName) ? "off" : "";
      const triSvg = `<svg width="22" height="11" viewBox="0 0 22 11" style="vertical-align:middle;"><polygon points="5,1 1,10 9,10" fill="${pal.primary}"/><polygon points="16,10 12,1 20,1" fill="${themeColors().markerBg}" stroke="${pal.sell}" stroke-width="1.8"/></svg>`;
      items.push(`<span class="legend-pill ${off}" data-bname="${esc(bName)}" title="點擊切換顯示/隱藏此桶買賣點（實心▲買／空心▽賣）">${triSvg}${esc(bName)} 買/賣</span>`);
    });
    s.overlay_lines.forEach((ol) => {
      const off = state.hiddenOverlays.has(ol.id) ? "off" : "";
      const st = overlayStyle(ol);
      const dash = st === "dashdot" ? "6,2,2,2" : (st === "dashed" ? "4,3" : (st === "dotted" ? "2,2" : ""));
      const lineSvg = `<svg width="18" height="8" viewBox="0 0 18 8" style="vertical-align:middle;"><line x1="0" y1="4" x2="18" y2="4" stroke="${esc(overlayColor(ol))}" stroke-width="2" ${dash ? `stroke-dasharray="${dash}"` : ""}/></svg>`;
      items.push(`<span class="legend-pill ${off}" data-olid="${esc(ol.id)}">${lineSvg}${esc(ol.name)}</span>`);
    });
    bar.innerHTML = items.join("");
    bar.onclick = (e) => {
      const bPill = e.target.closest("[data-bname]");
      if (bPill) {
        const bn = bPill.dataset.bname;
        if (state.hiddenBuckets.has(bn)) state.hiddenBuckets.delete(bn);
        else state.hiddenBuckets.add(bn);
        renderLegend();
        renderMainChart();
        return;
      }
      const pill = e.target.closest("[data-olid]");
      if (!pill) return;
      const id = pill.dataset.olid;
      if (state.hiddenOverlays.has(id)) state.hiddenOverlays.delete(id);
      else state.hiddenOverlays.add(id);
      renderLegend();
      renderMainChart();
    };
  }

  function buildPolylineSegments(vals, sIdx, eIdx, xOf, yOf) {
    const paths = [];
    let cur = [];
    for (let i = sIdx; i <= eIdx; i++) {
      const v = vals[i];
      if (v != null && isFinite(v)) {
        const y = yOf(v);
        if (isFinite(y)) {
          cur.push(`${xOf(i).toFixed(1)},${y.toFixed(1)}`);
          continue;
        }
      }
      if (cur.length >= 2) paths.push("M" + cur.join("L"));
      cur = [];
    }
    if (cur.length >= 2) paths.push("M" + cur.join("L"));
    return paths.join(" ");
  }

  function niceTicks(minV, maxV, count = 5) {
    if (!isFinite(minV) || !isFinite(maxV) || maxV <= minV) return [minV || 0];
    const span = maxV - minV;
    const rawStep = span / count;
    const mag = Math.pow(10, Math.floor(Math.log10(rawStep)));
    const norm = rawStep / mag;
    const step = (norm <= 1 ? 1 : norm <= 2 ? 2 : norm <= 5 ? 5 : 10) * mag;
    const start = Math.ceil(minV / step) * step;
    const out = [];
    for (let v = start; v <= maxV + step * 1e-6; v += step) out.push(v);
    return out;
  }

  const PAD = { l: 64, r: 40, t: 18, b: 28 };
  const W = 960;
  const H_MAIN = 390;
  const H_SUB = 180;

  function renderMainChart() {
    const svg = $("main-svg");
    const s = curStrat();
    const sIdx = state.viewStart;
    const eIdx = state.viewEnd;
    const span = Math.max(1, eIdx - sIdx);
    const pw = W - PAD.l - PAD.r;
    const ph = H_MAIN - PAD.t - PAD.b;
    const xOf = (i) => PAD.l + ((i - sIdx) / span) * pw;

    const closes = BUNDLE.prices.close;
    let minV = Infinity, maxV = -Infinity;
    for (let i = sIdx; i <= eIdx; i++) {
      const c = closes[i];
      if (c != null && c > 0) {
        if (c < minV) minV = c;
        if (c > maxV) maxV = c;
      }
    }
    s.overlay_lines.forEach((ol) => {
      if (state.hiddenOverlays.has(ol.id)) return;
      for (let i = sIdx; i <= eIdx; i++) {
        const v = ol.values[i];
        if (v != null && v > 0) {
          if (v < minV) minV = v;
          if (v > maxV) maxV = v;
        }
      }
    });
    if (!isFinite(minV)) { minV = 1; maxV = 100; }
    if (maxV <= minV) { minV *= 0.95; maxV *= 1.05; }

    let yOf, yTicks;
    if (state.scale === "log") {
      const lMin = Math.log10(Math.max(1e-6, minV * 0.96));
      const lMax = Math.log10(maxV * 1.04);
      yOf = (v) => PAD.t + (1 - (Math.log10(Math.max(1e-6, v)) - lMin) / (lMax - lMin)) * ph;
      yTicks = [];
      for (let k = 0; k <= 4; k++) yTicks.push(Math.pow(10, lMin + (k / 4) * (lMax - lMin)));
    } else {
      const mPad = (maxV - minV) * 0.06;
      const yMin = Math.max(0, minV - mPad);
      const yMax = maxV + mPad;
      yOf = (v) => PAD.t + (1 - (v - yMin) / (yMax - yMin)) * ph;
      yTicks = niceTicks(yMin, yMax, 5);
    }

    const tc = themeColors();
    const parts = [];
    // Grid & Y labels
    yTicks.forEach((tv) => {
      const y = yOf(tv);
      if (y < PAD.t - 2 || y > H_MAIN - PAD.b + 2) return;
      parts.push(`<line x1="${PAD.l}" y1="${y.toFixed(1)}" x2="${W - PAD.r}" y2="${y.toFixed(1)}" stroke="${tc.grid}" stroke-width="1"/>`);
      parts.push(`<text x="${PAD.l - 6}" y="${(y + 4).toFixed(1)}" text-anchor="end" font-size="11" fill="${tc.axis}" font-family="var(--mono)">${fmtNum(tv, 0)}</text>`);
    });

    // Holding position background shading (subtle)
    let segStart = -1;
    for (let i = sIdx; i <= eIdx + 1; i++) {
      const pv = i <= eIdx ? activePosAt(i) : null;
      const holding = i <= eIdx && pv != null && pv > 0.01;
      if (holding && segStart < 0) segStart = i;
      else if (!holding && segStart >= 0) {
        const x1 = xOf(segStart);
        const x2 = xOf(Math.min(eIdx, i - 1));
        parts.push(`<rect x="${x1.toFixed(1)}" y="${PAD.t}" width="${Math.max(1.5, x2 - x1).toFixed(1)}" height="${ph}" fill="${tc.shade}" fill-opacity="${tc.shadeOp}"/>`);
        segStart = -1;
      }
    }

    // X ticks
    const xCount = 6;
    for (let k = 0; k <= xCount; k++) {
      const idx = Math.round(sIdx + (k / xCount) * span);
      const x = xOf(idx);
      parts.push(`<line x1="${x.toFixed(1)}" y1="${PAD.t}" x2="${x.toFixed(1)}" y2="${H_MAIN - PAD.b}" stroke="${tc.vgrid}" stroke-width="1"/>`);
      parts.push(`<text x="${x.toFixed(1)}" y="${H_MAIN - 8}" text-anchor="middle" font-size="11" fill="${tc.axis}" font-family="var(--mono)">${BUNDLE.prices.dates[idx]}</text>`);
    }

    // Overlay lines
    s.overlay_lines.forEach((ol) => {
      if (state.hiddenOverlays.has(ol.id)) return;
      const d = buildPolylineSegments(ol.values, sIdx, eIdx, xOf, yOf);
      if (!d) return;
      const st = overlayStyle(ol);
      const dash = st === "dashdot" ? 'stroke-dasharray="7,3,2,3"' : (st === "dashed" ? 'stroke-dasharray="5,4"' : (st === "dotted" ? 'stroke-dasharray="2,3"' : ""));
      parts.push(`<path d="${d}" fill="none" stroke="${esc(overlayColor(ol))}" stroke-width="1.6" ${dash} opacity="0.9"/>`);
    });

    // Close price black line
    const closePath = buildPolylineSegments(closes, sIdx, eIdx, xOf, yOf);
    if (closePath) {
      parts.push(`<path d="${closePath}" fill="none" stroke="${tc.close}" stroke-width="1.6"/>`);
    }

    if (isReplayMode()) {
      const aIdx = s.replay.as_of_index;
      if (aIdx >= sIdx && aIdx <= eIdx) {
        const ax = xOf(aIdx);
        parts.push(`<line x1="${ax.toFixed(1)}" y1="${PAD.t}" x2="${ax.toFixed(1)}" y2="${H_MAIN - PAD.b}" stroke="#2563eb" stroke-width="1.5" stroke-dasharray="4,3"/>`);
        parts.push(`<text x="${(ax + 4).toFixed(1)}" y="${PAD.t + 12}" font-size="11" font-weight="700" fill="#2563eb">基準日 ${esc(s.replay.as_of_date_aligned)}</text>`);
      }
    }

    // Trade markers（依桶別上色：實心▲為買進、空心粗邊▽為賣出）
    activeTrades().forEach((t, idx) => {
      if (t.day_index < sIdx || t.day_index > eIdx) return;
      if (state.hiddenBuckets.has(t.bucket)) return;
      const x = xOf(t.day_index);
      const y = yOf(t.price);
      const sel = state.selectedTradeIdx === idx;
      const pal = bucketStyle(t.bucket);
      if (t.side === "buy") {
        const r = sel ? 7.5 : 5.5;
        parts.push(`<polygon points="${x.toFixed(1)},${(y - r).toFixed(1)} ${(x - r).toFixed(1)},${(y + r).toFixed(1)} ${(x + r).toFixed(1)},${(y + r).toFixed(1)}" fill="${pal.primary}" stroke="${tc.markerEdge}" stroke-width="1.2"/>`);
      } else {
        const r = sel ? 7.5 : 5.5;
        parts.push(`<polygon points="${x.toFixed(1)},${(y + r).toFixed(1)} ${(x - r).toFixed(1)},${(y - r).toFixed(1)} ${(x + r).toFixed(1)},${(y - r).toFixed(1)}" fill="${tc.markerBg}" stroke="${pal.sell}" stroke-width="2.2"/>`);
      }
    });

    // Crosshair placeholder
    parts.push(`<line id="main-cross-x" x1="0" y1="${PAD.t}" x2="0" y2="${H_MAIN - PAD.b}" stroke="#94a3b8" stroke-dasharray="3,3" stroke-width="1" visibility="hidden"/>`);
    parts.push(`<circle id="main-cross-dot" cx="0" cy="0" r="3.5" fill="${tc.close}" stroke="${tc.markerEdge}" stroke-width="1.5" visibility="hidden"/>`);
    svg.innerHTML = parts.join("");
  }

  function renderSubChart() {
    const svg = $("sub-svg");
    const s = curStrat();
    const sIdx = state.viewStart;
    const eIdx = state.viewEnd;
    const span = Math.max(1, eIdx - sIdx);
    const pw = W - PAD.l - PAD.r;
    const ph = H_SUB - PAD.t - PAD.b;
    const xOf = (i) => PAD.l + ((i - sIdx) / span) * pw;
    const parts = [];

    const tc = themeColors();
    if (state.subTab === "equity") {
      const modeLbl = isReplayMode() ? "本策略（重播）" : "本策略";
      const blLev = activeBaseline();
      const hasDistinctLev = Math.abs((blLev.exposure || 1) - 1) > 1e-4;
      const levLeg = hasDistinctLev ? ` ｜ <span style="color:${tc.bLevLine};font-weight:600;">··· ${esc(blLev.label)}</span>` : "";
      $("sub-legend").innerHTML = `<span style="color:${tc.stratLine};font-weight:700;">— ${modeLbl}</span> ｜ <span style="color:${tc.b1xLine};">--- 1× 不曝險 All-in</span>${levLeg}（視窗起點 = 1.00×）`;
      const eqArr = Array.from({ length: N }, (_, idx) => activeEquityAt(idx));
      const b1Arr = Array.from({ length: N }, (_, idx) => activeBaseline1xEquityAt(idx));
      const blArr = Array.from({ length: N }, (_, idx) => activeBaselineEquityAt(idx));
      let normIdx = sIdx;
      while (normIdx <= eIdx && (eqArr[normIdx] == null || eqArr[normIdx] <= 0)) normIdx++;
      const s0 = (normIdx <= eIdx && eqArr[normIdx]) ? eqArr[normIdx] : 1;
      const b10 = (normIdx <= eIdx && b1Arr[normIdx] != null && b1Arr[normIdx] > 0) ? b1Arr[normIdx] : 1;
      const b0 = (normIdx <= eIdx && blArr[normIdx] != null && blArr[normIdx] > 0) ? blArr[normIdx] : 1;
      const sNorm = eqArr.map((v) => (v != null ? v / s0 : null));
      const b1Norm = b1Arr.map((v, idx) => (eqArr[idx] != null && v != null ? v / b10 : null));
      const bNorm = blArr.map((v, idx) => (eqArr[idx] != null && v != null ? v / b0 : null));
      let minV = Infinity, maxV = -Infinity;
      for (let i = sIdx; i <= eIdx; i++) {
        [sNorm[i], b1Norm[i], hasDistinctLev ? bNorm[i] : null].forEach((v) => {
          if (v != null && isFinite(v)) { minV = Math.min(minV, v); maxV = Math.max(maxV, v); }
        });
      }
      if (!isFinite(minV)) { minV = 0.95; maxV = 1.05; }
      const mPad = Math.max(0.05, (maxV - minV) * 0.08);
      const yMin = Math.max(0, minV - mPad);
      const yMax = maxV + mPad;
      const yOf = (v) => PAD.t + (1 - (v - yMin) / (yMax - yMin)) * ph;
      niceTicks(yMin, yMax, 4).forEach((tv) => {
        const y = yOf(tv);
        parts.push(`<line x1="${PAD.l}" y1="${y.toFixed(1)}" x2="${W - PAD.r}" y2="${y.toFixed(1)}" stroke="${tc.grid}"/>`);
        parts.push(`<text x="${PAD.l - 6}" y="${(y + 4).toFixed(1)}" text-anchor="end" font-size="11" fill="${tc.axis}" font-family="var(--mono)">${tv.toFixed(2)}×</text>`);
      });
      parts.push(`<path d="${buildPolylineSegments(b1Norm, sIdx, eIdx, xOf, yOf)}" fill="none" stroke="${tc.b1xLine}" stroke-width="1.35" stroke-dasharray="5,3"/>`);
      if (hasDistinctLev) {
        parts.push(`<path d="${buildPolylineSegments(bNorm, sIdx, eIdx, xOf, yOf)}" fill="none" stroke="${tc.bLevLine}" stroke-width="1.45" stroke-dasharray="2,3"/>`);
      }
      parts.push(`<path d="${buildPolylineSegments(sNorm, sIdx, eIdx, xOf, yOf)}" fill="none" stroke="${tc.stratLine}" stroke-width="1.9"/>`);
    } else if (state.subTab === "position") {
      // 空心折線（fill="none"，正 2 持倉以 2 倍曝險計）
      const posSeries = Array.from({ length: N }, (_, idx) => activePosAt(idx));
      let maxObs = 1.0;
      for (let i = sIdx; i <= eIdx; i++) {
        const v = posSeries[i];
        if (v != null && isFinite(v) && v > maxObs) maxObs = v;
      }
      const maxLev = Math.max(1.0, Math.ceil(maxObs * 4) / 4);
      $("sub-legend").innerHTML = `<span style="color:#0f766e;font-weight:700;">— 總槓桿水位（空心折線，正 2 以 2 倍曝險計，0%–${(maxLev * 100).toFixed(0)}%）</span>`;
      const yOf = (v) => PAD.t + (1 - v / maxLev) * ph;
      const tickStep = maxLev <= 1.25 ? 0.25 : 0.5;
      for (let tv = 0; tv <= maxLev + 1e-6; tv += tickStep) {
        const y = yOf(tv);
        const isBase = Math.abs(tv - 1.0) < 1e-6 && maxLev > 1.0;
        parts.push(`<line x1="${PAD.l}" y1="${y.toFixed(1)}" x2="${W - PAD.r}" y2="${y.toFixed(1)}" stroke="${isBase ? tc.axis : tc.grid}"${isBase ? ' stroke-dasharray="4,3" opacity="0.65"' : ""}/>`);
        parts.push(`<text x="${PAD.l - 6}" y="${(y + 4).toFixed(1)}" text-anchor="end" font-size="11" fill="${tc.axis}" font-family="var(--mono)">${(tv * 100).toFixed(0)}%</text>`);
      }
      parts.push(`<path d="${buildPolylineSegments(posSeries, sIdx, eIdx, xOf, yOf)}" fill="none" stroke="#0f766e" stroke-width="1.8"/>`);
    } else {
      const subs = s.sub_indicators || [];
      if (!subs.length) {
        $("sub-legend").textContent = "此策略無額外副圖指標";
        parts.push(`<text x="${W / 2}" y="${H_SUB / 2}" text-anchor="middle" font-size="13" fill="#94a3b8">此策略未宣告量比或波動副圖指標</text>`);
      } else {
        $("sub-legend").innerHTML = subs.map((si) => `<span style="color:${esc(si.color)};font-weight:700;">— ${esc(si.name)}</span>`).join(" ｜ ");
        let minV = Infinity, maxV = -Infinity;
        subs.forEach((si) => {
          for (let i = sIdx; i <= eIdx; i++) {
            const v = si.values[i];
            if (v != null && isFinite(v)) {
              if (v < minV) minV = v;
              if (v > maxV) maxV = v;
            }
          }
          if (si.threshold != null) {
            minV = Math.min(minV, si.threshold);
            maxV = Math.max(maxV, si.threshold);
          }
        });
        if (!isFinite(minV)) { minV = 0; maxV = 2; }
        const mPad = Math.max(0.1, (maxV - minV) * 0.1);
        const yMin = minV - mPad;
        const yMax = maxV + mPad;
        const yOf = (v) => PAD.t + (1 - (v - yMin) / (yMax - yMin)) * ph;
        niceTicks(yMin, yMax, 4).forEach((tv) => {
          const y = yOf(tv);
          parts.push(`<line x1="${PAD.l}" y1="${y.toFixed(1)}" x2="${W - PAD.r}" y2="${y.toFixed(1)}" stroke="#f1f5f9"/>`);
          parts.push(`<text x="${PAD.l - 6}" y="${(y + 4).toFixed(1)}" text-anchor="end" font-size="11" fill="#64748b" font-family="var(--mono)">${tv.toFixed(2)}</text>`);
        });
        subs.forEach((si) => {
          parts.push(`<path d="${buildPolylineSegments(si.values, sIdx, eIdx, xOf, yOf)}" fill="none" stroke="${esc(si.color)}" stroke-width="1.5"/>`);
          if (si.threshold != null) {
            const ty = yOf(si.threshold);
            parts.push(`<line x1="${PAD.l}" y1="${ty.toFixed(1)}" x2="${W - PAD.r}" y2="${ty.toFixed(1)}" stroke="${esc(si.color)}" stroke-dasharray="4,3" stroke-width="1" opacity="0.7"/>`);
          }
        });
      }
    }

    parts.push(`<line id="sub-cross-x" x1="0" y1="${PAD.t}" x2="0" y2="${H_SUB - PAD.b}" stroke="#94a3b8" stroke-dasharray="3,3" stroke-width="1" visibility="hidden"/>`);
    svg.innerHTML = parts.join("");
  }

  function renderCharts() {
    renderMainChart();
    renderSubChart();
  }

  function attachChartInteraction(svgEl) {
    const tip = $("tooltip");
    function idxFromEvent(e) {
      const rect = svgEl.getBoundingClientRect();
      const relX = ((e.clientX - rect.left) / rect.width) * W;
      const frac = Math.max(0, Math.min(1, (relX - PAD.l) / (W - PAD.l - PAD.r)));
      return Math.round(state.viewStart + frac * (state.viewEnd - state.viewStart));
    }

    svgEl.addEventListener("wheel", (e) => {
      e.preventDefault();
      const center = idxFromEvent(e);
      const curSpan = state.viewEnd - state.viewStart;
      const factor = e.deltaY > 0 ? 1.25 : 0.8;
      const nextSpan = Math.max(20, Math.min(N - 1, Math.round(curSpan * factor)));
      const ratio = curSpan > 0 ? (center - state.viewStart) / curSpan : 0.5;
      let ns = Math.round(center - ratio * nextSpan);
      let ne = ns + nextSpan;
      if (ns < 0) { ne -= ns; ns = 0; }
      if (ne > N - 1) { ns = Math.max(0, ns - (ne - (N - 1))); ne = N - 1; }
      state.viewStart = ns;
      state.viewEnd = ne;
      document.querySelectorAll("#range-buttons button").forEach((b) => b.classList.remove("active"));
      renderCharts();
    }, { passive: false });

    svgEl.addEventListener("mousedown", (e) => {
      state.dragging = true;
      state.dragStartX = e.clientX;
      state.dragStartView = [state.viewStart, state.viewEnd];
    });
    window.addEventListener("mouseup", () => { state.dragging = false; });
    window.addEventListener("mousemove", (e) => {
      if (!state.dragging) return;
      const rect = svgEl.getBoundingClientRect();
      const dxPx = e.clientX - state.dragStartX;
      const [vs, ve] = state.dragStartView;
      const span = ve - vs;
      const shift = Math.round((-dxPx / rect.width) * span);
      let ns = vs + shift;
      let ne = ve + shift;
      if (ns < 0) { ne -= ns; ns = 0; }
      if (ne > N - 1) { ns = Math.max(0, ns - (ne - (N - 1))); ne = N - 1; }
      state.viewStart = ns;
      state.viewEnd = ne;
      renderCharts();
    });

    svgEl.addEventListener("mousemove", (e) => {
      if (state.dragging) return;
      const i = idxFromEvent(e);
      const s = curStrat();
      const span = Math.max(1, state.viewEnd - state.viewStart);
      const x = PAD.l + ((i - state.viewStart) / span) * (W - PAD.l - PAD.r);

      const mCross = $("main-cross-x");
      const sCross = $("sub-cross-x");
      if (mCross) { mCross.setAttribute("x1", x.toFixed(1)); mCross.setAttribute("x2", x.toFixed(1)); mCross.setAttribute("visibility", "visible"); }
      if (sCross) { sCross.setAttribute("x1", x.toFixed(1)); sCross.setAttribute("x2", x.toFixed(1)); sCross.setAttribute("visibility", "visible"); }

      const dayTrades = activeTrades().filter((t) => t.day_index === i);
      const lines = [
        `<strong>${BUNDLE.prices.dates[i]}</strong>`,
        `收盤 ${fmtNum(BUNDLE.prices.close[i])} (開 ${fmtNum(BUNDLE.prices.open[i])} / 高 ${fmtNum(BUNDLE.prices.high[i])} / 低 ${fmtNum(BUNDLE.prices.low[i])})`,
        `策略淨值 ${fmtNum(activeEquityAt(i), 0)} ｜ 持股 ${fmtPct(activePosAt(i), 1, false)}`,
        `1× 不曝險淨值 ${activeBaseline1xEquityAt(i) == null ? "—" : fmtNum(activeBaseline1xEquityAt(i), 0)}`,
        `${esc(activeBaseline().label)} 淨值 ${activeBaselineEquityAt(i) == null ? "—" : fmtNum(activeBaselineEquityAt(i), 0)}`,
      ];
      s.overlay_lines.forEach((ol) => {
        if (!state.hiddenOverlays.has(ol.id) && ol.values[i] != null) {
          lines.push(`<span style="display:inline-block;width:8px;height:8px;border-radius:50%;background:${esc(overlayColor(ol))};margin-right:5px;"></span>${esc(ol.name)}：${fmtNum(ol.values[i])}`);
        }
      });
      dayTrades.forEach((t) => {
        const pal = bucketStyle(t.bucket);
        const dotCol = t.side === "buy" ? pal.primary : pal.sell;
        lines.push(`<span style="display:inline-block;width:8px;height:8px;border-radius:50%;background:${dotCol};margin-right:5px;"></span><strong>${t.side === "buy" ? "▲ 買進" : "▽ 賣出"}</strong> [${esc(t.bucket)}] @ ${fmtNum(t.price)}`);
      });

      tip.innerHTML = lines.join("<br>");
      tip.style.display = "block";
      const left = Math.min(window.innerWidth - 315, e.clientX + 14);
      const top = Math.min(window.innerHeight - 160, e.clientY + 14);
      tip.style.left = `${Math.max(8, left)}px`;
      tip.style.top = `${Math.max(8, top)}px`;
    });

    svgEl.addEventListener("mouseleave", () => {
      tip.style.display = "none";
      const mCross = $("main-cross-x");
      const sCross = $("sub-cross-x");
      if (mCross) mCross.setAttribute("visibility", "hidden");
      if (sCross) sCross.setAttribute("visibility", "hidden");
    });
  }

  function exportSvg() {
    const s = curStrat();
    const mainInner = $("main-svg").innerHTML;
    const subInner = $("sub-svg").innerHTML;
    const combined = `<?xml version="1.0" encoding="UTF-8"?>\n<svg xmlns="http://www.w3.org/2000/svg" width="${W}" height="${H_MAIN + H_SUB + 20}" viewBox="0 0 ${W} ${H_MAIN + H_SUB + 20}" style="background:${themeColors().bg};font-family:sans-serif;">\n<g>${mainInner}</g>\n<g transform="translate(0,${H_MAIN + 20})">${subInner}</g>\n</svg>`;
    const blob = new Blob([combined], { type: "image/svg+xml;charset=utf-8" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = `${s.id || "strategy"}-${BUNDLE.meta.end_date}.svg`;
    document.body.appendChild(a);
    a.click();
    a.remove();
    URL.revokeObjectURL(url);
  }

  function renderAll() {
    renderBanner();
    renderReplaySnapshot();
    renderTomorrow();
    renderKpis();
    renderLegend();
    renderTradesTable();
    renderCharts();
  }

  initHeader();
  initStaleBanner();
  attachChartInteraction($("main-svg"));
  attachChartInteraction($("sub-svg"));
  renderAll();
})();
</script>
</body>
</html>
"""


def render_viewer_html(bundle: dict) -> str:
    """從 ViewerBundle JSON 字典渲染出零相依單檔離線 HTML 字串。"""
    validate_viewer_bundle(bundle)
    title = html.escape(str(bundle.get("title") or "tw-backtest Viewer"))
    raw_json = json.dumps(bundle, ensure_ascii=False, separators=(",", ":"))
    safe_json = raw_json.replace("</", "<\\/")
    return (
        _HTML_TEMPLATE.replace("__TITLE__", title).replace("__BUNDLE_JSON__", safe_json)
    )


def write_viewer_html(bundle: dict, output_path: str) -> str:
    """渲染並寫出單檔 HTML。"""
    html_text = render_viewer_html(bundle)
    out = os.path.abspath(output_path)
    parent = os.path.dirname(out)
    if parent:
        os.makedirs(parent, exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        f.write(html_text)
    return out
