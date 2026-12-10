"""多桶組合 Numba 核心之每日階段步驟函式（與 multi_bucket_steps 階段切法對齊）。"""

from __future__ import annotations

import numpy as np
from numba import njit


@njit(cache=True, inline="always")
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


@njit(cache=True, inline="always")
def _nb_touch_bounds(o, h, lo_p, c, band_lo, band_hi):
    rng = h - lo_p
    a = o if o < c else c
    b = lo_p + band_lo * rng
    lower = a if a < b else b
    a2 = o if o > c else c
    b2 = lo_p + band_hi * rng
    upper = a2 if a2 > b2 else b2
    return lower, upper


@njit(cache=True, inline="always")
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


@njit(cache=True, inline="always")
def _nb_exec_buy(
    k, d, spend, px_raw, slip, bf, nav_mat, units, avg_cost, peak_close, cash, t_cnt, first_buy
):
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
            t_cnt += 1
            if first_buy < 0:
                first_buy = d
            return True, t_cnt, first_buy
    return False, t_cnt, first_buy


@njit(cache=True, inline="always")
def _nb_sweep_excess_cash(
    k, d, price_1x, nav_mat, close, leverages, drags, units, cash, target_w, mv_buf, alloc_buf
):
    m = target_w.shape[0]
    tot_now = 0.0
    for jj in range(m):
        mv_buf[jj] = units[jj] * _nb_lev_price(
            nav_mat[jj], close, d, price_1x, leverages[jj], drags[jj]
        )
        tot_now += cash[jj] + mv_buf[jj]
    excess = cash[k] - target_w[k] * tot_now
    if excess > 1.0:
        cash[k] -= excess
        _nb_route_underweight(excess, cash, mv_buf, target_w, k, alloc_buf)
        for jj in range(m):
            cash[jj] += alloc_buf[jj]


@njit(cache=True, inline="always")
def _nb_begin_day(d, st, growth, cash, did_trade):
    """每日開盤前：滾動現金孳息並重設當日交易旗標。"""
    m = cash.shape[0]
    if d > st:
        g = growth[d]
        for k in range(m):
            cash[k] *= g
    for k in range(m):
        did_trade[k] = False


@njit(cache=True, inline="always")
def _nb_open_pending_sells(
    d, o, close, nav_mat, leverages, drags, target_w, reb_mode,
    ex_has_mp, ex_mp, slip, raw_sf, raw_tax,
    cash, units, avg_cost, peak_close, trailing_active, armed_rebound, trough_close,
    has_exited_once, pending_sell, ladder_filled, did_trade, mv_buf, alloc_buf,
    t_cnt, l_sells,
):
    """階段 1：次日開盤出場賣出。"""
    m = target_w.shape[0]
    r_max = ladder_filled.shape[1]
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
                    _nb_sweep_excess_cash(
                        k, d, o, nav_mat, close, leverages, drags,
                        units, cash, target_w, mv_buf, alloc_buf,
                    )
    return t_cnt, l_sells


@njit(cache=True, inline="always")
def _nb_open_guardrail_sells(
    d, o, close, nav_mat, leverages, drags, target_w, guardrail_target_idx,
    slip, bf, raw_sf, raw_tax, eff_keep,
    cash, units, avg_cost, peak_close, pending_guardrail_sell, mv_buf, alloc_buf,
    t_cnt, first_buy,
):
    """階段 1b：槓桿寬護欄降檔。"""
    m = target_w.shape[0]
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
                            _, t_cnt, first_buy = _nb_exec_buy(
                                ti, d, proceeds, px_t, slip, bf, nav_mat,
                                units, avg_cost, peak_close, cash, t_cnt, first_buy,
                            )
                    else:
                        for jj in range(m):
                            mv_buf[jj] = units[jj] * _nb_lev_price(
                                nav_mat[jj], close, d, o, leverages[jj], drags[jj]
                            )
                        _nb_route_underweight(proceeds, cash, mv_buf, target_w, k, alloc_buf)
                        for jj in range(m):
                            cash[jj] += alloc_buf[jj]
    return t_cnt, first_buy


@njit(cache=True, inline="always")
def _nb_open_band_rebalance(
    d, o, close, nav_mat, leverages, drags, band_min_profit,
    slip, bf, raw_sf, raw_tax, eff_keep,
    cash, units, avg_cost, peak_close, pending_rebal_side, pending_rebal_amt, did_trade,
    t_cnt, l_sells, first_buy,
):
    """階段 1c：單桶區間再平衡（次日開盤加碼或零虧損減碼）。"""
    m = cash.shape[0]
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
                bought, t_cnt, first_buy = _nb_exec_buy(
                    k, d, spend, px_raw, slip, bf, nav_mat,
                    units, avg_cost, peak_close, cash, t_cnt, first_buy,
                )
                if bought:
                    did_trade[k] = True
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
    return t_cnt, l_sells, first_buy


@njit(cache=True, inline="always")
def _nb_open_pending_buys(
    d, st, o, close, nav_mat, leverages, drags,
    has_reentry, ent_type, rung_counts, rung_fracs, band_target_w,
    slip, bf,
    cash, units, avg_cost, peak_close, trailing_active, armed_rebound, trough_close,
    has_exited_once, pending_buy, ladder_filled, pending_buy_rungs, did_trade,
    t_cnt, first_buy,
):
    """階段 2 與 2b：次日開盤買進（rvol_ma_ladder + 一般規則）及 band_rebalance 首日建倉。"""
    m = cash.shape[0]
    r_max = ladder_filled.shape[1]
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
                bought, t_cnt, first_buy = _nb_exec_buy(
                    k, d, spend, px_raw, slip, bf, nav_mat,
                    units, avg_cost, peak_close, cash, t_cnt, first_buy,
                )
                if bought:
                    for ri in range(rc):
                        if pending_buy_rungs[k, ri]:
                            ladder_filled[k, ri] = True
                    trailing_active[k] = False
                    did_trade[k] = True
        for ri in range(r_max):
            pending_buy_rungs[k, ri] = False

        if pending_buy[k] and cash[k] > 1.0:
            pending_buy[k] = False
            px_raw = _nb_lev_price(nav_mat[k], close, d, o, leverages[k], drags[k])
            bought, t_cnt, first_buy = _nb_exec_buy(
                k, d, cash[k], px_raw, slip, bf, nav_mat,
                units, avg_cost, peak_close, cash, t_cnt, first_buy,
            )
            if bought:
                trailing_active[k] = False
                armed_rebound[k] = False
                trough_close[k] = -1.0
                did_trade[k] = True
        else:
            pending_buy[k] = False

    if d == st:
        for k in range(m):
            if ent_type[k, 0] == 3 and units[k] == 0.0 and cash[k] > 1.0 and (not did_trade[k]):
                spend = cash[k] * band_target_w[k]
                px_raw = _nb_lev_price(nav_mat[k], close, d, o, leverages[k], drags[k])
                bought, t_cnt, first_buy = _nb_exec_buy(
                    k, d, spend, px_raw, slip, bf, nav_mat,
                    units, avg_cost, peak_close, cash, t_cnt, first_buy,
                )
                if bought:
                    did_trade[k] = True
    return t_cnt, first_buy


@njit(cache=True, inline="always")
def _nb_entry_ma_or_dd(
    k, tag, d, o, c, ef, lower_ent, close, nav_mat, leverages, drags, trig_mat,
    slip, bf, cash, units, avg_cost, peak_close, trailing_active,
    pending_buy, did_trade, t_cnt, first_buy,
):
    """盤中進場子規則：ma_below / drawdown_below。"""
    trig = trig_mat[k, tag, d]
    if not np.isnan(trig):
        if ef == 0:
            if lower_ent <= trig:
                fill_p = o if o <= trig else trig
                px_raw = _nb_lev_price(nav_mat[k], close, d, fill_p, leverages[k], drags[k])
                bought, t_cnt, first_buy = _nb_exec_buy(
                    k, d, cash[k], px_raw, slip, bf, nav_mat,
                    units, avg_cost, peak_close, cash, t_cnt, first_buy,
                )
                if bought:
                    trailing_active[k] = False
                    did_trade[k] = True
        else:
            if c <= trig:
                pending_buy[k] = True
    return t_cnt, first_buy


@njit(cache=True, inline="always")
def _nb_entry_drawdown_rebound(
    k, tag, d, o, c, ef, upper_ent, close, nav_mat, leverages, drags,
    trig_mat, rebound_val, atr_ok_mat, slip, bf,
    cash, units, avg_cost, peak_close, trailing_active, armed_rebound, trough_close,
    pending_buy, did_trade, t_cnt, first_buy,
):
    """盤中進場子規則：drawdown_rebound 回檔反彈。"""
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
                px_raw = _nb_lev_price(nav_mat[k], close, d, fill_p, leverages[k], drags[k])
                bought, t_cnt, first_buy = _nb_exec_buy(
                    k, d, cash[k], px_raw, slip, bf, nav_mat,
                    units, avg_cost, peak_close, cash, t_cnt, first_buy,
                )
                if bought:
                    trailing_active[k] = False
                    armed_rebound[k] = False
                    trough_close[k] = -1.0
                    did_trade[k] = True
            if cash[k] > 1.0 and trough_close[k] > 0.0 and c < trough_close[k]:
                trough_close[k] = c
        else:
            if atr_ok and c >= reb_trig:
                pending_buy[k] = True
            elif trough_close[k] > 0.0 and c < trough_close[k]:
                trough_close[k] = c
    return t_cnt, first_buy


@njit(cache=True, inline="always")
def _nb_entry_rvol_ladder(
    k, tag, d, o, c, ef, lower_ent, close, nav_mat, leverages, drags,
    rung_counts, rung_trigs, rung_fracs, slip, bf,
    cash, units, avg_cost, peak_close, trailing_active,
    ladder_filled, pending_buy_rungs, did_trade, t_cnt, first_buy,
):
    """盤中進場子規則：rvol_ma_ladder 分層掛單。"""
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
                bought, t_cnt, first_buy = _nb_exec_buy(
                    k, d, spend, px_raw, slip, bf, nav_mat,
                    units, avg_cost, peak_close, cash, t_cnt, first_buy,
                )
                if bought:
                    ladder_filled[k, ri] = True
                    trailing_active[k] = False
                    did_trade[k] = True
        else:
            if c <= trig:
                pending_buy_rungs[k, ri] = True
    return t_cnt, first_buy


@njit(cache=True, inline="always")
def _nb_exit_trailing_stop(
    k, d, o, c, lower_ex, close, nav_mat, lev, drag,
    ex_fill_k, ex_has_mp_k, ex_mp_k, ex_ag_k, ex_pb_k,
    slip, raw_sf, raw_tax, eff_keep,
    cash, units, avg_cost, peak_close, trailing_active, has_exited_once,
    pending_sell, ladder_filled, t_cnt, l_sells,
):
    """盤中出場子規則：trailing_stop 移動停利；若成交回傳賣出 1x 觸價否則 -1.0。"""
    ac = avg_cost[k]
    px_c = nav_mat[k, d]
    r_max = ladder_filled.shape[1]
    sold_1x = -1.0
    if peak_close[k] >= ac * (1.0 + ex_ag_k):
        trailing_active[k] = True
    if trailing_active[k]:
        stop_p = peak_close[k] * (1.0 - ex_pb_k)
        has_min = ex_has_mp_k and eff_keep > 0.0
        min_raw_p = (ac * (1.0 + ex_mp_k) / eff_keep) * (1.0 + 1e-9) if has_min else -1.0
        if ex_fill_k == 0:
            can_sell = True
            if has_min and (stop_p < min_raw_p or o < min_raw_p):
                can_sell = False
            if can_sell and lower_ex <= stop_p:
                fill_1x = o if o <= stop_p else stop_p
                px_sell = _nb_lev_price(nav_mat[k], close, d, fill_1x, lev, drag)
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
                sold_1x = fill_1x
        else:
            if c <= stop_p:
                pending_sell[k] = True
    if units[k] > 0.0 and px_c > peak_close[k]:
        peak_close[k] = px_c
        if peak_close[k] >= ac * (1.0 + ex_ag_k):
            trailing_active[k] = True
    return sold_1x, t_cnt, l_sells


@njit(cache=True, inline="always")
def _nb_exit_ma_above(
    k, d, o, c, upper_ex, close, nav_mat, lev, drag,
    ex_fill_k, ex_has_mp_k, ex_mp_k, trig,
    slip, raw_sf, raw_tax,
    cash, units, avg_cost, peak_close, has_exited_once,
    pending_sell, ladder_filled, t_cnt, l_sells,
):
    """盤中出場子規則：ma_above 均線上方出場；若成交回傳賣出 1x 觸價否則 -1.0。"""
    ac = avg_cost[k]
    r_max = ladder_filled.shape[1]
    sold_1x = -1.0
    if not np.isnan(trig):
        if ex_has_mp_k and abs(lev - 1.0) <= 1e-12:
            floor_p = ac * (1.0 + ex_mp_k)
            if floor_p > trig:
                trig = floor_p
        if ex_fill_k == 0:
            if upper_ex >= trig:
                fill_1x = o if o >= trig else trig
                px_sell = _nb_lev_price(nav_mat[k], close, d, fill_1x, lev, drag)
                exec_p = px_sell * (1.0 - slip)
                gross = units[k] * exec_p
                proceeds = gross - gross * raw_sf - gross * raw_tax
                trade_ret = proceeds / (units[k] * ac) - 1.0
                if (not ex_has_mp_k) or trade_ret >= ex_mp_k - 1e-12:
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
                    sold_1x = fill_1x
        else:
            if c >= trig:
                pending_sell[k] = True
    return sold_1x, t_cnt, l_sells


@njit(cache=True, inline="always")
def _nb_close_valuation_and_rebalance(
    d, st, nav_mat, target_w, leverages, reb_mode, guardrail_band, check_mask,
    ent_type, band_target_w, band_tol, band_min_profit, band_check_mask, eff_keep,
    cash, units, avg_cost, pending_guardrail_sell, pending_rebal_side, pending_rebal_amt,
    mv_buf, peak_nav, lowest_nav, mdd,
):
    """階段 5：收盤估值、回撤追蹤與低頻再平衡檢核。"""
    m = target_w.shape[0]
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

    return tot_nav, peak_nav, lowest_nav, mdd
