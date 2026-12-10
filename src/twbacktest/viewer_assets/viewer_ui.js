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

