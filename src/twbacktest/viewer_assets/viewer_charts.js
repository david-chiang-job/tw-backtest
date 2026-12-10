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
