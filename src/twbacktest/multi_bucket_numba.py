"""多桶組合 Numba 批次滾動窗加速核心（與 multi_bucket.run_multi_bucket 帳本規則逐位一致）。"""

from __future__ import annotations

import numba
import numpy as np
from numba import njit, prange

from .kernel import cash_growth
from .multi_bucket import BatchMultiBucketResult, PortfolioSpec, build_leveraged_nav
from .windows import Windows


# ---------------------------------------------------------------------------
# Numba 批次滾動窗加速核心（與 run_multi_bucket 帳本規則逐位一致）
# ---------------------------------------------------------------------------


@njit(cache=True)
def _nb_lev_price(nav_row, close_1x, d, price_1x, lev, drag):
    if abs(lev - 1.0) <= 1e-12 and abs(drag) <= 1e-12:
        return price_1x
    if d <= 0:
        return nav_row[0]
    r1 = price_1x / close_1x[d - 1] - 1.0
    r_lev = lev * r1 - drag / 252.0
    if r_lev < -0.99:
        r_lev = -0.99
    return nav_row[d - 1] * (1.0 + r_lev)


@njit(cache=True)
def _nb_touch_bounds(o, h, lo_p, c, band_lo, band_hi):
    rng = h - lo_p
    a = o if o < c else c
    b = lo_p + band_lo * rng
    lower = a if a < b else b
    a2 = o if o > c else c
    b2 = lo_p + band_hi * rng
    upper = a2 if a2 > b2 else b2
    return lower, upper


@njit(cache=True)
def _nb_route_underweight(amount, cash, mv, target_w, exclude_idx, out):
    m = target_w.shape[0]
    for k in range(m):
        out[k] = 0.0
    if amount <= 0.0:
        return
    tot = amount
    for k in range(m):
        tot += cash[k] + mv[k]
    s_def = 0.0
    for k in range(m):
        if k == exclude_idx or target_w[k] <= 0.0:
            continue
        df = target_w[k] * tot - (cash[k] + mv[k])
        if df > 0.0:
            out[k] = df
            s_def += df
    if s_def > 1e-12:
        scale = amount / s_def
        for k in range(m):
            out[k] *= scale
    else:
        sw = 0.0
        for k in range(m):
            if k != exclude_idx:
                sw += target_w[k]
        if sw > 0.0:
            scale = amount / sw
            for k in range(m):
                if k != exclude_idx:
                    out[k] = target_w[k] * scale


@njit(parallel=True, cache=True)
def _multi_bucket_windows_kernel(
    open_,
    high,
    low,
    close,
    growth,
    nav_mat,
    target_w,
    leverages,
    drags,
    guardrail_target_idx,
    reb_mode,
    guardrail_band,
    check_mask,
    has_reentry,
    ent_type,
    ent_fill,
    ent_band_lo,
    ent_band_hi,
    trig_mat,
    rebound_val,
    atr_ok_mat,
    rung_counts,
    rung_trigs,
    rung_fracs,
    band_target_w,
    band_tol,
    band_min_profit,
    band_check_mask,
    ex_type,
    ex_fill,
    ex_band_lo,
    ex_band_hi,
    ex_has_mp,
    ex_mp,
    ex_ag,
    ex_pb,
    ex_trig_mat,
    ex_rsb_ok,
    starts,
    ends,
    ptr,
    cash0,
    raw_bf,
    raw_sf,
    raw_tax,
    slip,
    nav_out,
    mdd_out,
    low_out,
    first_buy_out,
    trade_cnt_out,
    loss_sells_out,
):
    m = target_w.shape[0]
    r_max = rung_fracs.shape[2]
    bf = raw_bf + slip
    eff_keep = (1.0 - slip) * (1.0 - raw_sf - raw_tax)
    J = starts.shape[0]

    for j in prange(J):
        st = starts[j]
        e = ptr[j]
        e1 = ptr[j + 1]
        if e == e1:
            continue
        last = ends[e1 - 1]

        cash = np.empty(m, dtype=np.float64)
        units = np.zeros(m, dtype=np.float64)
        avg_cost = np.full(m, -1.0, dtype=np.float64)
        peak_close = np.full(m, -1.0, dtype=np.float64)
        trailing_active = np.zeros(m, dtype=np.bool_)
        armed_rebound = np.zeros(m, dtype=np.bool_)
        trough_close = np.full(m, -1.0, dtype=np.float64)
        has_exited_once = np.zeros(m, dtype=np.bool_)
        pending_buy = np.zeros(m, dtype=np.bool_)
        pending_sell = np.zeros(m, dtype=np.bool_)
        pending_guardrail_sell = np.zeros(m, dtype=np.float64)
        ladder_filled = np.zeros((m, r_max), dtype=np.bool_)
        pending_buy_rungs = np.zeros((m, r_max), dtype=np.bool_)
        pending_rebal_side = np.zeros(m, dtype=np.int8)  # 0=none, 1=buy, -1=sell
        pending_rebal_amt = np.zeros(m, dtype=np.float64)
        did_trade = np.zeros(m, dtype=np.bool_)
        mv_buf = np.empty(m, dtype=np.float64)
        alloc_buf = np.empty(m, dtype=np.float64)

        for k in range(m):
            cash[k] = cash0 * target_w[k]

        peak_nav = cash0
        lowest_nav = np.inf
        mdd = 0.0
        first_buy = -1
        t_cnt = 0
        l_sells = 0

        for d in range(st, last + 1):
            if d > st:
                g = growth[d]
                for k in range(m):
                    cash[k] *= g

            o = open_[d]
            h = high[d]
            lo_p = low[d]
            c = close[d]

            for k in range(m):
                did_trade[k] = False

            # 1. 次日開盤出場賣出
            for k in range(m):
                if pending_sell[k] and units[k] > 0.0:
                    px_open = _nb_lev_price(nav_mat[k], close, d, o, leverages[k], drags[k])
                    exec_p = px_open * (1.0 - slip)
                    gross = units[k] * exec_p
                    proceeds = gross - gross * raw_sf - gross * raw_tax
                    ac = avg_cost[k]
                    has_ac = ac > 0.0
                    trade_ret = (proceeds / (units[k] * ac) - 1.0) if has_ac else 0.0
                    pending_sell[k] = False
                    blocked = ex_has_mp[k] and has_ac and (trade_ret < ex_mp[k] - 1e-12)
                    if not blocked:
                        if has_ac and trade_ret < -1e-9:
                            l_sells += 1
                        cash[k] += proceeds
                        units[k] = 0.0
                        avg_cost[k] = -1.0
                        peak_close[k] = -1.0
                        trailing_active[k] = False
                        armed_rebound[k] = False
                        trough_close[k] = -1.0
                        has_exited_once[k] = True
                        for ri in range(r_max):
                            ladder_filled[k, ri] = False
                        did_trade[k] = True
                        t_cnt += 1
                        if reb_mode == 2:
                            tot_now = 0.0
                            for jj in range(m):
                                mv_buf[jj] = units[jj] * _nb_lev_price(nav_mat[jj], close, d, o, leverages[jj], drags[jj])
                                tot_now += cash[jj] + mv_buf[jj]
                            excess = cash[k] - target_w[k] * tot_now
                            if excess > 1.0:
                                cash[k] -= excess
                                _nb_route_underweight(excess, cash, mv_buf, target_w, k, alloc_buf)
                                for jj in range(m):
                                    cash[jj] += alloc_buf[jj]

            # 1b. 槓桿寬護欄降檔
            for k in range(m):
                if pending_guardrail_sell[k] > 1.0 and units[k] > 0.0:
                    sell_amt = pending_guardrail_sell[k]
                    pending_guardrail_sell[k] = 0.0
                    px_open = _nb_lev_price(nav_mat[k], close, d, o, leverages[k], drags[k])
                    net_px = px_open * eff_keep
                    ac = avg_cost[k] if avg_cost[k] > 0.0 else 0.0
                    if net_px >= ac - 1e-12 and px_open > 0.0:
                        sh_sell = sell_amt / px_open
                        if sh_sell > units[k]:
                            sh_sell = units[k]
                        if sh_sell > 1e-9:
                            exec_p = px_open * (1.0 - slip)
                            gross = sh_sell * exec_p
                            proceeds = gross - gross * raw_sf - gross * raw_tax
                            units[k] -= sh_sell
                            if units[k] <= 1e-12:
                                units[k] = 0.0
                                avg_cost[k] = -1.0
                                peak_close[k] = -1.0
                            t_cnt += 1
                            ti = guardrail_target_idx[k]
                            if ti >= 0:
                                cash[ti] += proceeds
                                if proceeds > 1e-6:
                                    px_t = _nb_lev_price(nav_mat[ti], close, d, o, leverages[ti], drags[ti])
                                    if px_t * (1.0 + slip) > 0.0:
                                        qty_t = proceeds / (px_t * (1.0 + bf))
                                        if qty_t > 1e-12:
                                            old_c = units[ti] * (avg_cost[ti] if avg_cost[ti] > 0.0 else 0.0)
                                            units[ti] += qty_t
                                            avg_cost[ti] = (old_c + proceeds) / units[ti]
                                            nd_t = nav_mat[ti, d]
                                            if peak_close[ti] < 0.0 or units[ti] <= qty_t + 1e-9:
                                                peak_close[ti] = nd_t
                                            elif nd_t > peak_close[ti]:
                                                peak_close[ti] = nd_t
                                            cash[ti] = max(0.0, cash[ti] - proceeds)
                                            t_cnt += 1
                                            if first_buy < 0:
                                                first_buy = d
                            else:
                                for jj in range(m):
                                    mv_buf[jj] = units[jj] * _nb_lev_price(nav_mat[jj], close, d, o, leverages[jj], drags[jj])
                                _nb_route_underweight(proceeds, cash, mv_buf, target_w, k, alloc_buf)
                                for jj in range(m):
                                    cash[jj] += alloc_buf[jj]

            # 1c. 單桶區間再平衡（次日開盤加碼或零虧損減碼）
            for k in range(m):
                rs = pending_rebal_side[k]
                if rs != 0:
                    ramt = pending_rebal_amt[k]
                    pending_rebal_side[k] = 0
                    pending_rebal_amt[k] = 0.0
                    rmp = band_min_profit[k]
                    if rs == 1 and cash[k] > 1.0 and ramt > 1.0:
                        spend = ramt if ramt < cash[k] else cash[k]
                        px_raw = _nb_lev_price(nav_mat[k], close, d, o, leverages[k], drags[k])
                        if px_raw * (1.0 + slip) > 0.0:
                            qty = spend / (px_raw * (1.0 + bf))
                            if qty > 1e-12:
                                old_c = units[k] * (avg_cost[k] if avg_cost[k] > 0.0 else 0.0)
                                units[k] += qty
                                avg_cost[k] = (old_c + spend) / units[k]
                                nd = nav_mat[k, d]
                                if peak_close[k] < 0.0 or units[k] <= qty + 1e-9:
                                    peak_close[k] = nd
                                elif nd > peak_close[k]:
                                    peak_close[k] = nd
                                cash[k] = max(0.0, cash[k] - spend)
                                did_trade[k] = True
                                t_cnt += 1
                                if first_buy < 0:
                                    first_buy = d
                    elif rs == -1 and units[k] > 0.0 and ramt > 1.0:
                        px_open = _nb_lev_price(nav_mat[k], close, d, o, leverages[k], drags[k])
                        net_px = px_open * eff_keep
                        ac = avg_cost[k]
                        has_ac = ac > 0.0
                        if (not has_ac or net_px >= ac * (1.0 + rmp) - 1e-12) and px_open > 0.0:
                            sh_sell = ramt / px_open
                            if sh_sell > units[k]:
                                sh_sell = units[k]
                            if sh_sell > 1e-9:
                                exec_p = px_open * (1.0 - slip)
                                gross = sh_sell * exec_p
                                proceeds = gross - gross * raw_sf - gross * raw_tax
                                trade_ret = (proceeds / (sh_sell * ac) - 1.0) if has_ac else 0.0
                                if (not has_ac) or trade_ret >= rmp - 1e-12:
                                    if has_ac and trade_ret < -1e-9:
                                        l_sells += 1
                                    cash[k] += proceeds
                                    units[k] -= sh_sell
                                    if units[k] <= 1e-12:
                                        units[k] = 0.0
                                        avg_cost[k] = -1.0
                                        peak_close[k] = -1.0
                                    did_trade[k] = True
                                    t_cnt += 1

            # 2. 次日開盤買進（rvol_ma_ladder + 一般規則）
            for k in range(m):
                tag = 1 if (has_exited_once[k] and has_reentry[k]) else 0
                rc = rung_counts[k, tag]
                any_pr = False
                for ri in range(rc):
                    if pending_buy_rungs[k, ri]:
                        any_pr = True
                        break
                if any_pr and cash[k] > 1.0:
                    rem_frac = 0.0
                    hit_frac = 0.0
                    for ri in range(rc):
                        if not ladder_filled[k, ri]:
                            rem_frac += rung_fracs[k, tag, ri]
                            if pending_buy_rungs[k, ri]:
                                hit_frac += rung_fracs[k, tag, ri]
                    if hit_frac > 0.0 and rem_frac > 0.0:
                        ratio = hit_frac / rem_frac
                        if ratio > 1.0:
                            ratio = 1.0
                        spend = cash[k] * ratio
                        px_raw = _nb_lev_price(nav_mat[k], close, d, o, leverages[k], drags[k])
                        if spend > 1e-6 and px_raw * (1.0 + slip) > 0.0:
                            qty = spend / (px_raw * (1.0 + bf))
                            if qty > 1e-12:
                                old_c = units[k] * (avg_cost[k] if avg_cost[k] > 0.0 else 0.0)
                                units[k] += qty
                                avg_cost[k] = (old_c + spend) / units[k]
                                nd = nav_mat[k, d]
                                if peak_close[k] < 0.0 or units[k] <= qty + 1e-9:
                                    peak_close[k] = nd
                                elif nd > peak_close[k]:
                                    peak_close[k] = nd
                                cash[k] = max(0.0, cash[k] - spend)
                                for ri in range(rc):
                                    if pending_buy_rungs[k, ri]:
                                        ladder_filled[k, ri] = True
                                trailing_active[k] = False
                                did_trade[k] = True
                                t_cnt += 1
                                if first_buy < 0:
                                    first_buy = d
                for ri in range(r_max):
                    pending_buy_rungs[k, ri] = False

                if pending_buy[k] and cash[k] > 1.0:
                    pending_buy[k] = False
                    spend = cash[k]
                    px_raw = _nb_lev_price(nav_mat[k], close, d, o, leverages[k], drags[k])
                    if spend > 1e-6 and px_raw * (1.0 + slip) > 0.0:
                        qty = spend / (px_raw * (1.0 + bf))
                        if qty > 1e-12:
                            old_c = units[k] * (avg_cost[k] if avg_cost[k] > 0.0 else 0.0)
                            units[k] += qty
                            avg_cost[k] = (old_c + spend) / units[k]
                            nd = nav_mat[k, d]
                            if peak_close[k] < 0.0 or units[k] <= qty + 1e-9:
                                peak_close[k] = nd
                            elif nd > peak_close[k]:
                                peak_close[k] = nd
                            cash[k] = max(0.0, cash[k] - spend)
                            trailing_active[k] = False
                            armed_rebound[k] = False
                            trough_close[k] = -1.0
                            did_trade[k] = True
                            t_cnt += 1
                            if first_buy < 0:
                                first_buy = d
                else:
                    pending_buy[k] = False

            # 2b. band_rebalance 起跑首日建倉
            if d == st:
                for k in range(m):
                    if ent_type[k, 0] == 3 and units[k] == 0.0 and cash[k] > 1.0 and (not did_trade[k]):
                        spend = cash[k] * band_target_w[k]
                        px_raw = _nb_lev_price(nav_mat[k], close, d, o, leverages[k], drags[k])
                        if spend > 1e-6 and px_raw * (1.0 + slip) > 0.0:
                            qty = spend / (px_raw * (1.0 + bf))
                            if qty > 1e-12:
                                units[k] += qty
                                avg_cost[k] = spend / units[k]
                                peak_close[k] = nav_mat[k, d]
                                cash[k] = max(0.0, cash[k] - spend)
                                did_trade[k] = True
                                t_cnt += 1
                                if first_buy < 0:
                                    first_buy = d

            # 4. 盤中觸價進出場與收盤狀態更新
            for k in range(m):
                tag = 1 if (has_exited_once[k] and has_reentry[k]) else 0
                et = ent_type[k, tag]
                ef = ent_fill[k, tag]
                lower_ent, upper_ent = _nb_touch_bounds(o, h, lo_p, c, ent_band_lo[k, tag], ent_band_hi[k, tag])

                # 4a. 進場
                if cash[k] > 1.0 and (not did_trade[k]):
                    if et == 0:  # ma_below / drawdown_below
                        trig = trig_mat[k, tag, d]
                        if not np.isnan(trig):
                            if ef == 0:  # touch
                                if lower_ent <= trig:
                                    fill_p = o if o <= trig else trig
                                    spend = cash[k]
                                    px_raw = _nb_lev_price(nav_mat[k], close, d, fill_p, leverages[k], drags[k])
                                    if spend > 1e-6 and px_raw * (1.0 + slip) > 0.0:
                                        qty = spend / (px_raw * (1.0 + bf))
                                        if qty > 1e-12:
                                            old_c = units[k] * (avg_cost[k] if avg_cost[k] > 0.0 else 0.0)
                                            units[k] += qty
                                            avg_cost[k] = (old_c + spend) / units[k]
                                            nd = nav_mat[k, d]
                                            if peak_close[k] < 0.0 or units[k] <= qty + 1e-9:
                                                peak_close[k] = nd
                                            elif nd > peak_close[k]:
                                                peak_close[k] = nd
                                            cash[k] = max(0.0, cash[k] - spend)
                                            trailing_active[k] = False
                                            did_trade[k] = True
                                            t_cnt += 1
                                            if first_buy < 0:
                                                first_buy = d
                            else:
                                if c <= trig:
                                    pending_buy[k] = True

                    elif et == 1:  # drawdown_rebound
                        arm_trig = trig_mat[k, tag, d]
                        rb = rebound_val[k, tag]
                        atr_ok = atr_ok_mat[k, tag, d]
                        if not armed_rebound[k]:
                            if (not np.isnan(arm_trig)) and c <= arm_trig:
                                armed_rebound[k] = True
                                trough_close[k] = c
                        else:
                            reb_trig = trough_close[k] * (1.0 + rb)
                            if ef == 0:
                                if atr_ok and upper_ent >= reb_trig:
                                    fill_p = o if o >= reb_trig else reb_trig
                                    spend = cash[k]
                                    px_raw = _nb_lev_price(nav_mat[k], close, d, fill_p, leverages[k], drags[k])
                                    if spend > 1e-6 and px_raw * (1.0 + slip) > 0.0:
                                        qty = spend / (px_raw * (1.0 + bf))
                                        if qty > 1e-12:
                                            old_c = units[k] * (avg_cost[k] if avg_cost[k] > 0.0 else 0.0)
                                            units[k] += qty
                                            avg_cost[k] = (old_c + spend) / units[k]
                                            nd = nav_mat[k, d]
                                            if peak_close[k] < 0.0 or units[k] <= qty + 1e-9:
                                                peak_close[k] = nd
                                            elif nd > peak_close[k]:
                                                peak_close[k] = nd
                                            cash[k] = max(0.0, cash[k] - spend)
                                            trailing_active[k] = False
                                            armed_rebound[k] = False
                                            trough_close[k] = -1.0
                                            did_trade[k] = True
                                            t_cnt += 1
                                            if first_buy < 0:
                                                first_buy = d
                                if cash[k] > 1.0 and trough_close[k] > 0.0 and c < trough_close[k]:
                                    trough_close[k] = c
                            else:
                                if atr_ok and c >= reb_trig:
                                    pending_buy[k] = True
                                elif trough_close[k] > 0.0 and c < trough_close[k]:
                                    trough_close[k] = c

                    elif et == 2:  # rvol_ma_ladder
                        rc = rung_counts[k, tag]
                        all_f = True
                        for ri in range(rc):
                            if not ladder_filled[k, ri]:
                                all_f = False
                                break
                        if all_f:
                            for ri in range(rc):
                                ladder_filled[k, ri] = False
                        for ri in range(rc):
                            if ladder_filled[k, ri] or cash[k] <= 1.0:
                                continue
                            trig = rung_trigs[k, tag, ri, d]
                            if np.isnan(trig) or trig <= 0.0:
                                continue
                            if ef == 0:
                                if lower_ent <= trig:
                                    rem_frac = 0.0
                                    for rj in range(rc):
                                        if not ladder_filled[k, rj]:
                                            rem_frac += rung_fracs[k, tag, rj]
                                    ratio = (rung_fracs[k, tag, ri] / rem_frac) if rem_frac > 0.0 else 1.0
                                    if ratio > 1.0:
                                        ratio = 1.0
                                    spend = cash[k] * ratio
                                    fill_p = o if o <= trig else trig
                                    px_raw = _nb_lev_price(nav_mat[k], close, d, fill_p, leverages[k], drags[k])
                                    if spend > 1e-6 and px_raw * (1.0 + slip) > 0.0:
                                        qty = spend / (px_raw * (1.0 + bf))
                                        if qty > 1e-12:
                                            old_c = units[k] * (avg_cost[k] if avg_cost[k] > 0.0 else 0.0)
                                            units[k] += qty
                                            avg_cost[k] = (old_c + spend) / units[k]
                                            nd = nav_mat[k, d]
                                            if peak_close[k] < 0.0 or units[k] <= qty + 1e-9:
                                                peak_close[k] = nd
                                            elif nd > peak_close[k]:
                                                peak_close[k] = nd
                                            cash[k] = max(0.0, cash[k] - spend)
                                            ladder_filled[k, ri] = True
                                            trailing_active[k] = False
                                            did_trade[k] = True
                                            t_cnt += 1
                                            if first_buy < 0:
                                                first_buy = d
                            else:
                                if c <= trig:
                                    pending_buy_rungs[k, ri] = True

                # 4b. 出場
                if units[k] > 0.0 and (not did_trade[k]):
                    ac = avg_cost[k]
                    px_c = nav_mat[k, d]
                    if peak_close[k] < 0.0:
                        peak_close[k] = px_c
                    xt = ex_type[k]
                    if xt == 1:  # trailing_stop
                        lower_ex, _ = _nb_touch_bounds(o, h, lo_p, c, ex_band_lo[k], ex_band_hi[k])
                        ag = ex_ag[k]
                        pb = ex_pb[k]
                        if peak_close[k] >= ac * (1.0 + ag):
                            trailing_active[k] = True
                        if trailing_active[k]:
                            stop_p = peak_close[k] * (1.0 - pb)
                            has_min = ex_has_mp[k] and eff_keep > 0.0
                            min_raw_p = (ac * (1.0 + ex_mp[k]) / eff_keep) * (1.0 + 1e-9) if has_min else -1.0
                            if ex_fill[k] == 0:
                                can_sell = True
                                if has_min and (stop_p < min_raw_p or o < min_raw_p):
                                    can_sell = False
                                if can_sell and lower_ex <= stop_p:
                                    fill_1x = o if o <= stop_p else stop_p
                                    px_sell = _nb_lev_price(nav_mat[k], close, d, fill_1x, leverages[k], drags[k])
                                    exec_p = px_sell * (1.0 - slip)
                                    gross = units[k] * exec_p
                                    proceeds = gross - gross * raw_sf - gross * raw_tax
                                    trade_ret = proceeds / (units[k] * ac) - 1.0
                                    if trade_ret < -1e-9:
                                        l_sells += 1
                                    cash[k] += proceeds
                                    units[k] = 0.0
                                    avg_cost[k] = -1.0
                                    peak_close[k] = -1.0
                                    trailing_active[k] = False
                                    has_exited_once[k] = True
                                    for ri in range(r_max):
                                        ladder_filled[k, ri] = False
                                    t_cnt += 1
                                    if reb_mode == 2:
                                        tot_now = 0.0
                                        for jj in range(m):
                                            mv_buf[jj] = units[jj] * _nb_lev_price(nav_mat[jj], close, d, fill_1x, leverages[jj], drags[jj])
                                            tot_now += cash[jj] + mv_buf[jj]
                                        excess = cash[k] - target_w[k] * tot_now
                                        if excess > 1.0:
                                            cash[k] -= excess
                                            _nb_route_underweight(excess, cash, mv_buf, target_w, k, alloc_buf)
                                            for jj in range(m):
                                                cash[jj] += alloc_buf[jj]
                            else:
                                if c <= stop_p:
                                    pending_sell[k] = True
                        if units[k] > 0.0 and px_c > peak_close[k]:
                            peak_close[k] = px_c
                            if peak_close[k] >= ac * (1.0 + ag):
                                trailing_active[k] = True

                    elif xt == 2:  # ma_above
                        _, upper_ex = _nb_touch_bounds(o, h, lo_p, c, ex_band_lo[k], ex_band_hi[k])
                        trig = ex_trig_mat[k, d]
                        if not np.isnan(trig):
                            if ex_has_mp[k] and abs(leverages[k] - 1.0) <= 1e-12:
                                floor_p = ac * (1.0 + ex_mp[k])
                                if floor_p > trig:
                                    trig = floor_p
                            if ex_fill[k] == 0:
                                if upper_ex >= trig:
                                    fill_1x = o if o >= trig else trig
                                    px_sell = _nb_lev_price(nav_mat[k], close, d, fill_1x, leverages[k], drags[k])
                                    exec_p = px_sell * (1.0 - slip)
                                    gross = units[k] * exec_p
                                    proceeds = gross - gross * raw_sf - gross * raw_tax
                                    trade_ret = proceeds / (units[k] * ac) - 1.0
                                    if (not ex_has_mp[k]) or trade_ret >= ex_mp[k] - 1e-12:
                                        if trade_ret < -1e-9:
                                            l_sells += 1
                                        cash[k] += proceeds
                                        units[k] = 0.0
                                        avg_cost[k] = -1.0
                                        peak_close[k] = -1.0
                                        has_exited_once[k] = True
                                        for ri in range(r_max):
                                            ladder_filled[k, ri] = False
                                        t_cnt += 1
                                        if reb_mode == 2:
                                            tot_now = 0.0
                                            for jj in range(m):
                                                mv_buf[jj] = units[jj] * _nb_lev_price(nav_mat[jj], close, d, fill_1x, leverages[jj], drags[jj])
                                                tot_now += cash[jj] + mv_buf[jj]
                                            excess = cash[k] - target_w[k] * tot_now
                                            if excess > 1.0:
                                                cash[k] -= excess
                                                _nb_route_underweight(excess, cash, mv_buf, target_w, k, alloc_buf)
                                                for jj in range(m):
                                                    cash[jj] += alloc_buf[jj]
                            else:
                                if c >= trig:
                                    pending_sell[k] = True

                    elif xt == 3:  # right_shoulder_breakdown
                        if ex_rsb_ok[k, d]:
                            pending_sell[k] = True

                    if units[k] > 0.0 and peak_close[k] >= 0.0 and px_c > peak_close[k]:
                        peak_close[k] = px_c

            # 5. 收盤估值與低頻再平衡檢核
            tot_nav = 0.0
            for k in range(m):
                mv_buf[k] = units[k] * nav_mat[k, d]
                tot_nav += cash[k] + mv_buf[k]

            if tot_nav > peak_nav:
                peak_nav = tot_nav
            dd = 1.0 - tot_nav / peak_nav
            if dd > mdd:
                mdd = dd
            if tot_nav < lowest_nav:
                lowest_nav = tot_nav

            if reb_mode == 2 and check_mask[d] and tot_nav > 0.0:
                for k in range(m):
                    if leverages[k] > 1.0 and units[k] > 0.0 and avg_cost[k] > 0.0:
                        w_act = mv_buf[k] / tot_nav
                        net_cl = nav_mat[k, d] * eff_keep
                        if w_act > target_w[k] + guardrail_band and net_cl >= avg_cost[k] - 1e-12:
                            pending_guardrail_sell[k] = mv_buf[k] - target_w[k] * tot_nav

            for k in range(m):
                if ent_type[k, 0] == 3 and d > st and band_check_mask[k, d]:
                    b_tot = cash[k] + mv_buf[k]
                    if b_tot > 0.0:
                        w_tgt = band_target_w[k]
                        b_val = band_tol[k]
                        rmp = band_min_profit[k]
                        w_eq = mv_buf[k] / b_tot
                        if w_eq < w_tgt - b_val:
                            delta = w_tgt * b_tot - mv_buf[k]
                            if delta > cash[k]:
                                delta = cash[k]
                            if delta > 1.0:
                                pending_rebal_side[k] = 1
                                pending_rebal_amt[k] = delta
                        elif w_eq > w_tgt + b_val and units[k] > 0.0:
                            delta = mv_buf[k] - w_tgt * b_tot
                            net_cl = nav_mat[k, d] * eff_keep
                            ac = avg_cost[k]
                            if delta > 1.0 and (ac <= 0.0 or net_cl >= ac * (1.0 + rmp) - 1e-12):
                                pending_rebal_side[k] = -1
                                pending_rebal_amt[k] = delta

            while e < e1 and ends[e] == d:
                nav_out[e] = tot_nav
                mdd_out[e] = mdd
                low_out[e] = lowest_nav
                first_buy_out[e] = first_buy
                trade_cnt_out[e] = t_cnt
                loss_sells_out[e] = l_sells
                e += 1


def run_multi_bucket_windows(
    spec: PortfolioSpec,
    market,
    windows: Windows,
    *,
    threads: int | None = None,
) -> BatchMultiBucketResult:
    """以 Numba 平行核心批次評估多桶組合於所有滾動視窗之績效（與 run_multi_bucket 逐筆 0 誤差）。"""
    from .viewer_engine import _precompute_bucket_series
    from .viewer_replay import _build_check_mask

    n = len(market.close)
    open_ = np.ascontiguousarray(market.open, dtype=np.float64)
    high = np.ascontiguousarray(market.high, dtype=np.float64)
    low = np.ascontiguousarray(market.low, dtype=np.float64)
    close = np.ascontiguousarray(market.close, dtype=np.float64)
    growth = np.ascontiguousarray(cash_growth(market.dates, spec.account.cash_rate), dtype=np.float64)

    buckets = spec.buckets
    m = len(buckets)
    target_w = np.array([float(b.weight) for b in buckets], dtype=np.float64)
    leverages = np.array([float(b.leverage) for b in buckets], dtype=np.float64)
    drags = np.array([float(b.annual_drag) for b in buckets], dtype=np.float64)
    bname_to_idx = {b.name: i for i, b in enumerate(buckets)}
    guardrail_target_idx = np.array(
        [bname_to_idx[b.guardrail_target] if (b.guardrail_target in bname_to_idx) else -1 for b in buckets],
        dtype=np.int64,
    )

    nav_mat = np.ascontiguousarray(
        np.vstack([build_leveraged_nav(close, b.leverage, b.annual_drag) for b in buckets]),
        dtype=np.float64,
    )

    reb = spec.rebalance
    reb_mode_map = {"none": 0, "flow_only": 1, "funnel_guardrail": 2}
    reb_mode = int(reb_mode_map[reb.mode])
    dummy_payday = np.zeros(n, dtype=np.bool_)
    check_mask = np.ascontiguousarray(_build_check_mask(market.dates, dummy_payday, reb.check_schedule), dtype=np.bool_)

    # 預先計算並封裝進出場陣列
    r_max = 1
    for b in buckets:
        for rule in (b.entry, b.reentry):
            if rule and rule["type"] == "rvol_ma_ladder":
                r_max = max(r_max, len(rule["rungs"]))

    has_reentry = np.array([b.reentry is not None for b in buckets], dtype=np.bool_)
    ent_type = np.zeros((m, 2), dtype=np.int8)
    ent_fill = np.zeros((m, 2), dtype=np.int8)
    ent_band_lo = np.full((m, 2), 0.10, dtype=np.float64)
    ent_band_hi = np.full((m, 2), 0.90, dtype=np.float64)
    trig_mat = np.full((m, 2, n), np.nan, dtype=np.float64)
    rebound_val = np.zeros((m, 2), dtype=np.float64)
    atr_ok_mat = np.ones((m, 2, n), dtype=np.bool_)
    rung_counts = np.zeros((m, 2), dtype=np.int64)
    rung_trigs = np.full((m, 2, r_max, n), np.nan, dtype=np.float64)
    rung_fracs = np.zeros((m, 2, r_max), dtype=np.float64)

    band_target_w = np.zeros(m, dtype=np.float64)
    band_tol = np.zeros(m, dtype=np.float64)
    band_min_profit = np.zeros(m, dtype=np.float64)
    band_check_mask = np.zeros((m, n), dtype=np.bool_)

    ex_type = np.zeros(m, dtype=np.int8)
    ex_fill = np.zeros(m, dtype=np.int8)
    ex_band_lo = np.full(m, 0.10, dtype=np.float64)
    ex_band_hi = np.full(m, 0.90, dtype=np.float64)
    ex_has_mp = np.zeros(m, dtype=np.bool_)
    ex_mp = np.zeros(m, dtype=np.float64)
    ex_ag = np.zeros(m, dtype=np.float64)
    ex_pb = np.zeros(m, dtype=np.float64)
    ex_trig_mat = np.full((m, n), np.nan, dtype=np.float64)
    ex_rsb_ok = np.zeros((m, n), dtype=np.bool_)

    for k, b in enumerate(buckets):
        ser = _precompute_bucket_series(b, market)
        for t_idx, (tag, rule) in enumerate((("entry", b.entry), ("reentry", b.reentry))):
            if rule is None:
                continue
            rt = rule["type"]
            ent_fill[k, t_idx] = 0 if rule.get("fill", "touch") == "touch" else 1
            rb_raw = rule.get("band", (0.10, 0.90))
            if isinstance(rb_raw, (list, tuple)) and len(rb_raw) == 2:
                ent_band_lo[k, t_idx] = float(rb_raw[0])
                ent_band_hi[k, t_idx] = float(rb_raw[1])
            if rt in ("ma_below", "drawdown_below"):
                ent_type[k, t_idx] = 0
                trig_mat[k, t_idx] = ser[f"{tag}_trig"]
            elif rt == "drawdown_rebound":
                ent_type[k, t_idx] = 1
                trig_mat[k, t_idx] = ser[f"{tag}_arm_trig"]
                rebound_val[k, t_idx] = float(rule["rebound"])
                if f"{tag}_atr_ratio_prev" in ser:
                    av = ser[f"{tag}_atr_ratio_prev"]
                    atr_ok_mat[k, t_idx] = np.isfinite(av) & (av >= float(rule.get("atr_min_ratio", 0.0)))
            elif rt == "rvol_ma_ladder":
                ent_type[k, t_idx] = 2
                rungs = rule["rungs"]
                rung_counts[k, t_idx] = len(rungs)
                rt_arr = ser[f"{tag}_rung_trigs"]
                for ri, rg in enumerate(rungs):
                    rung_trigs[k, t_idx, ri] = rt_arr[ri]
                    rung_fracs[k, t_idx, ri] = float(rg["fraction"])
            elif rt == "band_rebalance":
                ent_type[k, t_idx] = 3
                if t_idx == 0:
                    band_target_w[k] = float(rule["target_equity_weight"])
                    band_tol[k] = float(rule["band"])
                    band_min_profit[k] = float(rule.get("min_profit", 0.0))
                    band_check_mask[k] = _build_check_mask(
                        market.dates, dummy_payday, rule.get("check_schedule", "month_start")
                    )

        ex = b.exit
        xt = ex["type"]
        ex_fill[k] = 0 if ex.get("fill", "touch") == "touch" else 1
        xb_raw = ex.get("band", (0.10, 0.90))
        if isinstance(xb_raw, (list, tuple)) and len(xb_raw) == 2:
            ex_band_lo[k] = float(xb_raw[0])
            ex_band_hi[k] = float(xb_raw[1])
        if "min_profit" in ex:
            ex_has_mp[k] = True
            ex_mp[k] = float(ex["min_profit"])
        if xt == "hold":
            ex_type[k] = 0
        elif xt == "trailing_stop":
            ex_type[k] = 1
            ex_ag[k] = float(ex["activate_gain"])
            ex_pb[k] = float(ex["pullback"])
        elif xt == "ma_above":
            ex_type[k] = 2
            ex_trig_mat[k] = ser["exit_trig"]
        elif xt == "right_shoulder_breakdown":
            ex_type[k] = 3
            ma_c = ser["exit_ma_close"]
            ok = np.isfinite(ma_c) & (close < ma_c)
            if ex.get("require_black_candle", False):
                ok = ok & (close < open_)
            if "exit_shoulder_mask" in ser:
                ok = ok & ser["exit_shoulder_mask"]
            if "exit_peak_close" in ser and "min_drawdown_from_peak" in ex:
                pk = ser["exit_peak_close"]
                ok = ok & np.isfinite(pk) & ((close / pk - 1.0) <= float(ex["min_drawdown_from_peak"]))
            if "exit_dd_close" in ser and "max_drawdown_from_peak" in ex:
                dd_c = ser["exit_dd_close"]
                ok = ok & (~(np.isfinite(dd_c) & (dd_c <= float(ex["max_drawdown_from_peak"]))))
            if "exit_vol_ratio" in ser:
                vr = ser["exit_vol_ratio"]
                ok = ok & np.isfinite(vr) & (vr >= float(ex.get("vol_ratio_min", 1.0)))
            if "exit_drop_sigma" in ser:
                dz = ser["exit_drop_sigma"]
                ok = ok & np.isfinite(dz) & (dz >= float(ex.get("drop_sigma_min", 1.0)))
            ex_rsb_ok[k] = ok

    E = len(windows.ends)
    nav_out = np.empty(E, dtype=np.float64)
    mdd_out = np.empty(E, dtype=np.float64)
    low_out = np.empty(E, dtype=np.float64)
    first_buy_out = np.full(E, -1, dtype=np.int64)
    trade_cnt_out = np.zeros(E, dtype=np.int64)
    loss_sells_out = np.zeros(E, dtype=np.int64)

    prev_threads = numba.get_num_threads()
    if threads is not None and threads >= 1:
        numba.set_num_threads(int(threads))
    try:
        _multi_bucket_windows_kernel(
            open_,
            high,
            low,
            close,
            growth,
            nav_mat,
            target_w,
            leverages,
            drags,
            guardrail_target_idx,
            reb_mode,
            float(reb.guardrail_band),
            check_mask,
            has_reentry,
            ent_type,
            ent_fill,
            ent_band_lo,
            ent_band_hi,
            trig_mat,
            rebound_val,
            atr_ok_mat,
            rung_counts,
            rung_trigs,
            rung_fracs,
            band_target_w,
            band_tol,
            band_min_profit,
            band_check_mask,
            ex_type,
            ex_fill,
            ex_band_lo,
            ex_band_hi,
            ex_has_mp,
            ex_mp,
            ex_ag,
            ex_pb,
            ex_trig_mat,
            ex_rsb_ok,
            np.ascontiguousarray(windows.starts, dtype=np.int64),
            np.ascontiguousarray(windows.ends, dtype=np.int64),
            np.ascontiguousarray(windows.ptr, dtype=np.int64),
            float(spec.account.cash),
            float(spec.costs.buy_fee),
            float(spec.costs.sell_fee),
            float(spec.costs.sell_tax),
            float(spec.costs.slippage),
            nav_out,
            mdd_out,
            low_out,
            first_buy_out,
            trade_cnt_out,
            loss_sells_out,
        )
    finally:
        if threads is not None and threads >= 1:
            numba.set_num_threads(prev_threads)

    return BatchMultiBucketResult(
        nav=nav_out,
        max_drawdown=mdd_out,
        lowest=low_out,
        first_buy=first_buy_out,
        trade_count=trade_cnt_out,
        loss_sells=loss_sells_out,
    )
