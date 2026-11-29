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
  background: #fff;
  color: var(--text);
  padding: 6px 10px;
}
select { min-width: 240px; font-weight: 600; cursor: pointer; }
button { cursor: pointer; transition: background 0.15s, border-color 0.15s; }
button:hover { background: #f1f5f9; border-color: #cbd5e1; }
button.active { background: var(--text); color: #fff; border-color: var(--text); }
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
  grid-template-columns: repeat(auto-fit, minmax(320px, 1fr));
  gap: 12px;
}
.bucket-card {
  border: 1px solid var(--border);
  border-radius: 8px;
  padding: 12px;
  background: #fcfdff;
}
.bucket-head {
  display: flex;
  justify-content: space-between;
  align-items: center;
  margin-bottom: 8px;
  gap: 6px;
}
.bucket-name { font-weight: 700; font-size: 14px; }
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
.cond-summary { font-size: 12px; color: #334155; }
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
  background: #fff;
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
  background: #ffffff;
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
  border-bottom: 1px solid #f1f5f9;
}
table.trades td:nth-child(1), table.trades td:nth-child(2) { white-space: nowrap; }
table.trades tbody tr { cursor: pointer; }
table.trades tbody tr:hover { background: #eff6ff; }
table.trades tbody tr.selected { background: #dbeafe; }
.footer-note {
  font-size: 11px;
  color: var(--muted);
  text-align: right;
  font-family: var(--mono);
}
</style>
</head>
<body>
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
  </div>
</header>

<main class="container">
  <section class="card strategy-banner" id="strategy-banner"></section>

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
  </section>

  <section class="kpi-grid" id="kpi-grid"></section>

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
          <button data-tab="position">持股水位</button>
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
  const state = {
    stratIdx: 0,
    viewStart: 0,
    viewEnd: Math.max(0, N - 1),
    scale: "linear",
    subTab: "equity",
    hiddenOverlays: new Set(),
    intradayPrice: null,
    selectedTradeIdx: null,
    dragging: false,
    dragStartX: 0,
    dragStartView: [0, Math.max(0, N - 1)],
  };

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

  function curStrat() { return BUNDLE.strategies[state.stratIdx]; }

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
    sel.addEventListener("change", () => {
      state.stratIdx = Number(sel.value);
      state.hiddenOverlays.clear();
      state.selectedTradeIdx = null;
      renderAll();
    });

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
      const lastC = curStrat().tomorrow_signals.last_close;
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
      const lastC = curStrat().tomorrow_signals.last_close;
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
  }

  function renderBanner() {
    const s = curStrat();
    const statusCls = s.status === "active" ? "badge-green" : "badge-gray";
    $("strategy-banner").innerHTML = `
      <div class="title-row">
        <strong>${esc(s.name)}</strong>
        <span class="badge badge-blue">${esc(s.group)}</span>
        <span class="badge ${statusCls}">${esc(s.status)}</span>
      </div>
      <div class="desc">${esc(s.description || "—")}</div>
    `;
  }

  function renderTomorrow() {
    const tm = curStrat().tomorrow_signals;
    $("tomorrow-heading").textContent = `明日觸發條件（基準收盤 ${tm.as_of_date}：${fmtNum(tm.last_close)}｜目前持股 ${fmtPct(tm.current_position, 1, false)}）`;
    const grid = $("tomorrow-grid");
    grid.innerHTML = tm.buckets.map((b) => {
      const stCls = b.state === "holding" ? "badge-blue" : (b.state === "armed" ? "badge-amber" : "badge-gray");
      const costLine = b.avg_cost != null
        ? `<div class="bucket-cost">均價 ${fmtNum(b.avg_cost)} ｜ 未實現 <span class="${b.unrealized_return >= 0 ? "pos" : "neg"}">${fmtPct(b.unrealized_return)}</span></div>`
        : `<div class="bucket-cost">目前無持倉</div>`;
      const condsHtml = (b.conditions && b.conditions.length)
        ? b.conditions.map((c) => {
            const actCls = c.action === "buy" ? "badge-red" : (c.action === "sell" ? "badge-green" : (c.action === "arm_alert" ? "badge-amber" : "badge-gray"));
            const actLabel = { buy: "買進", sell: "賣出", arm_alert: "警戒", hold: "持有" }[c.action] || c.action;
            const execCls = c.execution_mode === "intraday_touch" ? "badge-blue" : (c.execution_mode === "next_open_confirmed" ? "badge-red" : "badge-gray");
            let liveHtml = "";
            if (state.intradayPrice != null && c.trigger_price != null && c.action !== "hold") {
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
            const noteLine = c.volume_note ? `<div class="cond-note">附加門檻：${esc(c.volume_note)}</div>` : "";
            return `
              <div class="cond-item">
                <div class="cond-top">
                  <span class="badge ${actCls}">${actLabel}</span>
                  <span class="badge ${execCls}">${esc(c.execution_label)}</span>
                  ${priceLine}
                  ${liveHtml}
                </div>
                <div class="cond-summary">${esc(c.summary)}</div>
                ${noteLine}
              </div>
            `;
          }).join("")
        : `<div class="cond-item cond-summary">目前無待觸發條件。</div>`;

      return `
        <div class="bucket-card">
          <div class="bucket-head">
            <span class="bucket-name">${esc(b.bucket)} <span class="badge badge-gray">${(b.weight * 100).toFixed(0)}%</span></span>
            <span class="badge ${stCls}">${esc(b.state_label)}</span>
          </div>
          ${costLine}
          ${condsHtml}
        </div>
      `;
    }).join("");
  }

  function renderKpis() {
    const m = curStrat().metrics;
    const bm = BUNDLE.baseline.metrics;
    const exCls = m.excess_total_pp >= 0 ? "pos" : "neg";
    const cards = [
      { label: "策略總報酬 / 倍數", val: `${fmtPct(m.total_return)}`, sub: `${fmtNum(m.multiple, 3)}× ｜ 終值 ${fmtNum(m.final_nav, 0)}`, cls: m.total_return >= 0 ? "pos" : "neg" },
      { label: "開場 All-in 基準", val: `${fmtPct(bm.total_return)}`, sub: `${fmtNum(bm.multiple, 3)}× ｜ 終值 ${fmtNum(bm.final_nav, 0)}`, cls: "" },
      { label: "相對 All-in 超額", val: fmtPP(m.excess_total_pp), sub: `年化超額 ${fmtPP(m.excess_cagr_pp)}`, cls: exCls },
      { label: "年化報酬 CAGR", val: fmtPct(m.cagr), sub: `All-in ${fmtPct(bm.cagr)}`, cls: "" },
      { label: "最大回撤 MDD", val: `-${(m.max_drawdown * 100).toFixed(2)}%`, sub: `All-in -${(m.baseline_max_drawdown * 100).toFixed(2)}%`, cls: "" },
      { label: "交易次數與勝率", val: `${m.trade_count} 筆`, sub: `買 ${m.buy_count} / 賣 ${m.sell_count} ｜ 勝率 ${m.win_rate == null ? "—" : fmtPct(m.win_rate, 1, false)} ｜ 空手 ${fmtPct(m.flat_ratio, 1, false)}`, cls: "" },
    ];
    $("kpi-grid").innerHTML = cards.map((c) => `
      <div class="kpi">
        <div class="label">${c.label}</div>
        <div class="val ${c.cls}">${c.val}</div>
        <div class="sub">${c.sub}</div>
      </div>
    `).join("");
  }

  function renderTradesTable() {
    const trs = curStrat().trades;
    $("trades-count").textContent = `${trs.length} 筆`;
    const tbody = $("trades-tbody");
    tbody.innerHTML = trs.map((t, idx) => {
      const sideCls = t.side === "buy" ? "pos" : "neg";
      const sideText = t.side === "buy" ? "▲ 買" : "▼ 賣";
      const retText = t.trade_return == null ? "—" : fmtPct(t.trade_return, 1);
      const retCls = t.trade_return == null ? "" : (t.trade_return >= 0 ? "pos" : "neg");
      const selCls = state.selectedTradeIdx === idx ? "selected" : "";
      return `
        <tr data-tidx="${idx}" class="${selCls}">
          <td>${esc(t.date)}</td>
          <td class="${sideCls}" style="font-weight:700;">${sideText}</td>
          <td style="font-family:var(--sans);">${esc(t.bucket)}</td>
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
      const dayIdx = curStrat().trades[idx].day_index;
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
      `<span class="legend-pill" style="cursor:default;"><span class="swatch" style="background:#111827;"></span>還原權值收盤</span>`,
    ];
    s.overlay_lines.forEach((ol) => {
      const off = state.hiddenOverlays.has(ol.id) ? "off" : "";
      items.push(`<span class="legend-pill ${off}" data-olid="${esc(ol.id)}"><span class="swatch" style="background:${esc(ol.color)};"></span>${esc(ol.name)}</span>`);
    });
    bar.innerHTML = items.join("");
    bar.onclick = (e) => {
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

    const parts = [];
    // Grid & Y labels
    yTicks.forEach((tv) => {
      const y = yOf(tv);
      if (y < PAD.t - 2 || y > H_MAIN - PAD.b + 2) return;
      parts.push(`<line x1="${PAD.l}" y1="${y.toFixed(1)}" x2="${W - PAD.r}" y2="${y.toFixed(1)}" stroke="#f1f5f9" stroke-width="1"/>`);
      parts.push(`<text x="${PAD.l - 6}" y="${(y + 4).toFixed(1)}" text-anchor="end" font-size="11" fill="#64748b" font-family="var(--mono)">${fmtNum(tv, 0)}</text>`);
    });

    // Holding position background shading (subtle)
    const posArr = s.position;
    let segStart = -1;
    for (let i = sIdx; i <= eIdx + 1; i++) {
      const holding = i <= eIdx && posArr[i] > 0.01;
      if (holding && segStart < 0) segStart = i;
      else if (!holding && segStart >= 0) {
        const x1 = xOf(segStart);
        const x2 = xOf(Math.min(eIdx, i - 1));
        parts.push(`<rect x="${x1.toFixed(1)}" y="${PAD.t}" width="${Math.max(1.5, x2 - x1).toFixed(1)}" height="${ph}" fill="#2563eb" fill-opacity="0.06"/>`);
        segStart = -1;
      }
    }

    // X ticks
    const xCount = 6;
    for (let k = 0; k <= xCount; k++) {
      const idx = Math.round(sIdx + (k / xCount) * span);
      const x = xOf(idx);
      parts.push(`<line x1="${x.toFixed(1)}" y1="${PAD.t}" x2="${x.toFixed(1)}" y2="${H_MAIN - PAD.b}" stroke="#f8fafc" stroke-width="1"/>`);
      parts.push(`<text x="${x.toFixed(1)}" y="${H_MAIN - 8}" text-anchor="middle" font-size="11" fill="#64748b" font-family="var(--mono)">${BUNDLE.prices.dates[idx]}</text>`);
    }

    // Overlay lines
    s.overlay_lines.forEach((ol) => {
      if (state.hiddenOverlays.has(ol.id)) return;
      const d = buildPolylineSegments(ol.values, sIdx, eIdx, xOf, yOf);
      if (!d) return;
      const dash = ol.style === "dashed" ? 'stroke-dasharray="5,4"' : (ol.style === "dotted" ? 'stroke-dasharray="2,3"' : "");
      parts.push(`<path d="${d}" fill="none" stroke="${esc(ol.color)}" stroke-width="1.3" ${dash} opacity="0.85"/>`);
    });

    // Close price black line
    const closePath = buildPolylineSegments(closes, sIdx, eIdx, xOf, yOf);
    if (closePath) {
      parts.push(`<path d="${closePath}" fill="none" stroke="#111827" stroke-width="1.6"/>`);
    }

    // Trade markers
    s.trades.forEach((t, idx) => {
      if (t.day_index < sIdx || t.day_index > eIdx) return;
      const x = xOf(t.day_index);
      const y = yOf(t.price);
      const sel = state.selectedTradeIdx === idx;
      if (t.side === "buy") {
        const r = sel ? 7 : 5;
        parts.push(`<polygon points="${x.toFixed(1)},${(y - r).toFixed(1)} ${(x - r).toFixed(1)},${(y + r).toFixed(1)} ${(x + r).toFixed(1)},${(y + r).toFixed(1)}" fill="#dc2626" stroke="#fff" stroke-width="1"/>`);
      } else {
        const r = sel ? 7 : 5;
        parts.push(`<polygon points="${x.toFixed(1)},${(y + r).toFixed(1)} ${(x - r).toFixed(1)},${(y - r).toFixed(1)} ${(x + r).toFixed(1)},${(y - r).toFixed(1)}" fill="#16a34a" stroke="#fff" stroke-width="1"/>`);
      }
    });

    // Crosshair placeholder
    parts.push(`<line id="main-cross-x" x1="0" y1="${PAD.t}" x2="0" y2="${H_MAIN - PAD.b}" stroke="#94a3b8" stroke-dasharray="3,3" stroke-width="1" visibility="hidden"/>`);
    parts.push(`<circle id="main-cross-dot" cx="0" cy="0" r="3.5" fill="#111827" stroke="#fff" stroke-width="1.5" visibility="hidden"/>`);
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

    if (state.subTab === "equity") {
      $("sub-legend").innerHTML = `<span style="color:#2563eb;font-weight:700;">— 策略淨值</span> ｜ <span style="color:#64748b;">--- 開場 All-in 基準</span>（視窗起點歸一 = 1.00×）`;
      const s0 = s.equity[sIdx] || 1;
      const b0 = BUNDLE.baseline.equity[sIdx] || 1;
      const sNorm = s.equity.map((v) => v / s0);
      const bNorm = BUNDLE.baseline.equity.map((v) => v / b0);
      let minV = Infinity, maxV = -Infinity;
      for (let i = sIdx; i <= eIdx; i++) {
        minV = Math.min(minV, sNorm[i], bNorm[i]);
        maxV = Math.max(maxV, sNorm[i], bNorm[i]);
      }
      const mPad = Math.max(0.05, (maxV - minV) * 0.08);
      const yMin = Math.max(0, minV - mPad);
      const yMax = maxV + mPad;
      const yOf = (v) => PAD.t + (1 - (v - yMin) / (yMax - yMin)) * ph;
      niceTicks(yMin, yMax, 4).forEach((tv) => {
        const y = yOf(tv);
        parts.push(`<line x1="${PAD.l}" y1="${y.toFixed(1)}" x2="${W - PAD.r}" y2="${y.toFixed(1)}" stroke="#f1f5f9"/>`);
        parts.push(`<text x="${PAD.l - 6}" y="${(y + 4).toFixed(1)}" text-anchor="end" font-size="11" fill="#64748b" font-family="var(--mono)">${tv.toFixed(2)}×</text>`);
      });
      parts.push(`<path d="${buildPolylineSegments(bNorm, sIdx, eIdx, xOf, yOf)}" fill="none" stroke="#64748b" stroke-width="1.3" stroke-dasharray="4,3"/>`);
      parts.push(`<path d="${buildPolylineSegments(sNorm, sIdx, eIdx, xOf, yOf)}" fill="none" stroke="#2563eb" stroke-width="1.8"/>`);
    } else if (state.subTab === "position") {
      // 空心折線（fill="none"，不填滿色塊）
      $("sub-legend").innerHTML = `<span style="color:#0f766e;font-weight:700;">— 總持股水位（空心折線，0%–100%）</span>`;
      const yOf = (v) => PAD.t + (1 - v) * ph;
      [0, 0.25, 0.5, 0.75, 1.0].forEach((tv) => {
        const y = yOf(tv);
        parts.push(`<line x1="${PAD.l}" y1="${y.toFixed(1)}" x2="${W - PAD.r}" y2="${y.toFixed(1)}" stroke="#f1f5f9"/>`);
        parts.push(`<text x="${PAD.l - 6}" y="${(y + 4).toFixed(1)}" text-anchor="end" font-size="11" fill="#64748b" font-family="var(--mono)">${(tv * 100).toFixed(0)}%</text>`);
      });
      parts.push(`<path d="${buildPolylineSegments(s.position, sIdx, eIdx, xOf, yOf)}" fill="none" stroke="#0f766e" stroke-width="1.8"/>`);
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

      const dayTrades = s.trades.filter((t) => t.day_index === i);
      const lines = [
        `<strong>${BUNDLE.prices.dates[i]}</strong>`,
        `收盤 ${fmtNum(BUNDLE.prices.close[i])} (開 ${fmtNum(BUNDLE.prices.open[i])} / 高 ${fmtNum(BUNDLE.prices.high[i])} / 低 ${fmtNum(BUNDLE.prices.low[i])})`,
        `策略淨值 ${fmtNum(s.equity[i], 0)} ｜ 持股 ${fmtPct(s.position[i], 1, false)}`,
        `All-in 淨值 ${fmtNum(BUNDLE.baseline.equity[i], 0)}`,
      ];
      s.overlay_lines.forEach((ol) => {
        if (!state.hiddenOverlays.has(ol.id) && ol.values[i] != null) {
          lines.push(`${esc(ol.name)}：${fmtNum(ol.values[i])}`);
        }
      });
      dayTrades.forEach((t) => {
        lines.push(`<span style="color:${t.side === "buy" ? "#f87171" : "#4ade80"};">${t.side === "buy" ? "▲ 買進" : "▼ 賣出"} [${esc(t.bucket)}] @ ${fmtNum(t.price)}</span>`);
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
    const combined = `<?xml version="1.0" encoding="UTF-8"?>\n<svg xmlns="http://www.w3.org/2000/svg" width="${W}" height="${H_MAIN + H_SUB + 20}" viewBox="0 0 ${W} ${H_MAIN + H_SUB + 20}" style="background:#fff;font-family:sans-serif;">\n<g>${mainInner}</g>\n<g transform="translate(0,${H_MAIN + 20})">${subInner}</g>\n</svg>`;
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
    renderTomorrow();
    renderKpis();
    renderLegend();
    renderTradesTable();
    renderCharts();
  }

  initHeader();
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
