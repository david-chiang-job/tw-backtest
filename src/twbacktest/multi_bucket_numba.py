"""多桶組合 Numba 批次滾動窗加速核心（與 multi_bucket.run_multi_bucket 帳本規則逐位一致）。"""

from __future__ import annotations

import numba
import numpy as np
from numba import njit, prange

from .kernel import cash_growth
from .multi_bucket import BatchMultiBucketResult, PortfolioSpec, build_leveraged_nav
from .multi_bucket_numba_steps import (
    _nb_begin_day,
    _nb_close_valuation_and_rebalance,
    _nb_entry_drawdown_rebound,
    _nb_entry_ma_or_dd,
    _nb_entry_rvol_ladder,
    _nb_exit_ma_above,
    _nb_exit_trailing_stop,
    _nb_lev_price,
    _nb_open_band_rebalance,
    _nb_open_guardrail_sells,
    _nb_open_pending_buys,
    _nb_open_pending_sells,
    _nb_route_underweight,
    _nb_sweep_excess_cash,
    _nb_touch_bounds,
)
from .windows import Windows


@njit(cache=True, inline="always")
def _nb_init_window_state(m, r_max, cash0, target_w):
    """配置單一起跑日視窗模擬所需的狀態與暫存陣列。"""
    cash = np.empty(m, dtype=np.float64)
    for k in range(m):
        cash[k] = cash0 * target_w[k]
    return (
        cash,
        np.zeros(m, dtype=np.float64),          # units
        np.full(m, -1.0, dtype=np.float64),     # avg_cost
        np.full(m, -1.0, dtype=np.float64),     # peak_close
        np.zeros(m, dtype=np.bool_),            # trailing_active
        np.zeros(m, dtype=np.bool_),            # armed_rebound
        np.full(m, -1.0, dtype=np.float64),     # trough_close
        np.zeros(m, dtype=np.bool_),            # has_exited_once
        np.zeros(m, dtype=np.bool_),            # pending_buy
        np.zeros(m, dtype=np.bool_),            # pending_sell
        np.zeros(m, dtype=np.float64),          # pending_guardrail_sell
        np.zeros((m, r_max), dtype=np.bool_),   # ladder_filled
        np.zeros((m, r_max), dtype=np.bool_),   # pending_buy_rungs
        np.zeros(m, dtype=np.int8),             # pending_rebal_side
        np.zeros(m, dtype=np.float64),          # pending_rebal_amt
        np.zeros(m, dtype=np.bool_),            # did_trade
        np.empty(m, dtype=np.float64),          # mv_buf
        np.empty(m, dtype=np.float64),          # alloc_buf
    )


@njit(parallel=True, cache=True)
def _multi_bucket_windows_kernel(
    open_, high, low, close, growth, nav_mat, target_w, leverages, drags,
    guardrail_target_idx, reb_mode, guardrail_band, check_mask,
    has_reentry, ent_type, ent_fill, ent_band_lo, ent_band_hi, trig_mat,
    rebound_val, atr_ok_mat, rung_counts, rung_trigs, rung_fracs,
    band_target_w, band_tol, band_min_profit, band_check_mask,
    ex_type, ex_fill, ex_band_lo, ex_band_hi, ex_has_mp, ex_mp, ex_ag, ex_pb, ex_trig_mat, ex_rsb_ok,
    starts, ends, ptr, cash0, raw_bf, raw_sf, raw_tax, slip, nav_out, mdd_out, low_out, first_buy_out, trade_cnt_out, loss_sells_out,
):
    m, r_max, J = target_w.shape[0], rung_fracs.shape[2], starts.shape[0]
    bf, eff_keep = raw_bf + slip, (1.0 - slip) * (1.0 - raw_sf - raw_tax)
    for j in prange(J):
        st, e, e1 = starts[j], ptr[j], ptr[j + 1]
        if e == e1:
            continue
        last = ends[e1 - 1]
        (cash, units, avg_cost, peak_close, trailing_active, armed_rebound, trough_close, has_exited_once,
         pending_buy, pending_sell, pending_guardrail_sell, ladder_filled, pending_buy_rungs,
         pending_rebal_side, pending_rebal_amt, did_trade, mv_buf, alloc_buf) = _nb_init_window_state(m, r_max, cash0, target_w)
        peak_nav, lowest_nav, mdd, first_buy, t_cnt, l_sells = cash0, np.inf, 0.0, -1, 0, 0
        for d in range(st, last + 1):
            _nb_begin_day(d, st, growth, cash, did_trade)
            o, h, lo_p, c = open_[d], high[d], low[d], close[d]
            t_cnt, l_sells = _nb_open_pending_sells(
                d, o, close, nav_mat, leverages, drags, target_w, reb_mode, ex_has_mp, ex_mp, slip, raw_sf, raw_tax,
                cash, units, avg_cost, peak_close, trailing_active, armed_rebound, trough_close, has_exited_once,
                pending_sell, ladder_filled, did_trade, mv_buf, alloc_buf, t_cnt, l_sells,
            )
            t_cnt, first_buy = _nb_open_guardrail_sells(
                d, o, close, nav_mat, leverages, drags, target_w, guardrail_target_idx, slip, bf, raw_sf, raw_tax,
                eff_keep, cash, units, avg_cost, peak_close, pending_guardrail_sell, mv_buf, alloc_buf, t_cnt, first_buy,
            )
            t_cnt, l_sells, first_buy = _nb_open_band_rebalance(
                d, o, close, nav_mat, leverages, drags, band_min_profit, slip, bf, raw_sf, raw_tax, eff_keep,
                cash, units, avg_cost, peak_close, pending_rebal_side, pending_rebal_amt, did_trade, t_cnt, l_sells, first_buy,
            )
            t_cnt, first_buy = _nb_open_pending_buys(
                d, st, o, close, nav_mat, leverages, drags, has_reentry, ent_type, rung_counts, rung_fracs, band_target_w,
                slip, bf, cash, units, avg_cost, peak_close, trailing_active, armed_rebound, trough_close, has_exited_once,
                pending_buy, ladder_filled, pending_buy_rungs, did_trade, t_cnt, first_buy,
            )
            for k in range(m):
                tag = 1 if (has_exited_once[k] and has_reentry[k]) else 0
                et, ef = ent_type[k, tag], ent_fill[k, tag]
                lo_e, hi_e = _nb_touch_bounds(o, h, lo_p, c, ent_band_lo[k, tag], ent_band_hi[k, tag])
                if cash[k] > 1.0 and (not did_trade[k]):
                    if et == 0:
                        t_cnt, first_buy = _nb_entry_ma_or_dd(
                            k, tag, d, o, c, ef, lo_e, close, nav_mat, leverages, drags, trig_mat, slip, bf,
                            cash, units, avg_cost, peak_close, trailing_active, pending_buy, did_trade, t_cnt, first_buy,
                        )
                    elif et == 1:
                        t_cnt, first_buy = _nb_entry_drawdown_rebound(
                            k, tag, d, o, c, ef, hi_e, close, nav_mat, leverages, drags, trig_mat, rebound_val, atr_ok_mat,
                            slip, bf, cash, units, avg_cost, peak_close, trailing_active, armed_rebound, trough_close,
                            pending_buy, did_trade, t_cnt, first_buy,
                        )
                    elif et == 2:
                        t_cnt, first_buy = _nb_entry_rvol_ladder(
                            k, tag, d, o, c, ef, lo_e, close, nav_mat, leverages, drags, rung_counts, rung_trigs, rung_fracs,
                            slip, bf, cash, units, avg_cost, peak_close, trailing_active, ladder_filled, pending_buy_rungs,
                            did_trade, t_cnt, first_buy,
                        )
                if units[k] > 0.0 and (not did_trade[k]):
                    px_c = nav_mat[k, d]
                    if peak_close[k] < 0.0:
                        peak_close[k] = px_c
                    xt, sold_1x = ex_type[k], -1.0
                    if xt == 1:
                        lo_x, _ = _nb_touch_bounds(o, h, lo_p, c, ex_band_lo[k], ex_band_hi[k])
                        sold_1x, t_cnt, l_sells = _nb_exit_trailing_stop(
                            k, d, o, c, lo_x, close, nav_mat, leverages[k], drags[k], ex_fill[k], ex_has_mp[k], ex_mp[k],
                            ex_ag[k], ex_pb[k], slip, raw_sf, raw_tax, eff_keep, cash, units, avg_cost, peak_close,
                            trailing_active, has_exited_once, pending_sell, ladder_filled, t_cnt, l_sells,
                        )
                    elif xt == 2:
                        _, hi_x = _nb_touch_bounds(o, h, lo_p, c, ex_band_lo[k], ex_band_hi[k])
                        sold_1x, t_cnt, l_sells = _nb_exit_ma_above(
                            k, d, o, c, hi_x, close, nav_mat, leverages[k], drags[k], ex_fill[k], ex_has_mp[k], ex_mp[k],
                            ex_trig_mat[k, d], slip, raw_sf, raw_tax, cash, units, avg_cost, peak_close,
                            has_exited_once, pending_sell, ladder_filled, t_cnt, l_sells,
                        )
                    elif xt == 3 and ex_rsb_ok[k, d]:
                        pending_sell[k] = True
                    if sold_1x > 0.0 and reb_mode == 2:
                        _nb_sweep_excess_cash(
                            k, d, sold_1x, nav_mat, close, leverages, drags, units, cash, target_w, mv_buf, alloc_buf,
                        )
                    if units[k] > 0.0 and peak_close[k] >= 0.0 and px_c > peak_close[k]:
                        peak_close[k] = px_c
            tot_nav, peak_nav, lowest_nav, mdd = _nb_close_valuation_and_rebalance(
                d, st, nav_mat, target_w, leverages, reb_mode, guardrail_band, check_mask, ent_type, band_target_w,
                band_tol, band_min_profit, band_check_mask, eff_keep, cash, units, avg_cost,
                pending_guardrail_sell, pending_rebal_side, pending_rebal_amt, mv_buf, peak_nav, lowest_nav, mdd,
            )
            while e < e1 and ends[e] == d:
                nav_out[e], mdd_out[e], low_out[e] = tot_nav, mdd, lowest_nav
                first_buy_out[e], trade_cnt_out[e], loss_sells_out[e] = first_buy, t_cnt, l_sells
                e += 1


def _pack_entry_rules(buckets, market, series_list, dummy_payday, build_check_mask):
    """將各桶進場／再進場規則與預計算序列封裝為連續 NumPy 陣列。"""
    m, n = len(buckets), len(market.close)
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

    for k, (b, ser) in enumerate(zip(buckets, series_list)):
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
                    band_check_mask[k] = build_check_mask(
                        market.dates, dummy_payday, rule.get("check_schedule", "month_start")
                    )

    return (
        has_reentry, ent_type, ent_fill, ent_band_lo, ent_band_hi, trig_mat,
        rebound_val, atr_ok_mat, rung_counts, rung_trigs, rung_fracs,
        band_target_w, band_tol, band_min_profit, band_check_mask,
    )


def _pack_exit_rules(buckets, series_list, open_, close):
    """將各桶出場規則與預計算序列封裝為連續 NumPy 陣列。"""
    m, n = len(buckets), len(close)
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

    for k, (b, ser) in enumerate(zip(buckets, series_list)):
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

    return (
        ex_type, ex_fill, ex_band_lo, ex_band_hi,
        ex_has_mp, ex_mp, ex_ag, ex_pb, ex_trig_mat, ex_rsb_ok,
    )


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
    reb_mode = int({"none": 0, "flow_only": 1, "funnel_guardrail": 2}[reb.mode])
    dummy_payday = np.zeros(n, dtype=np.bool_)
    check_mask = np.ascontiguousarray(_build_check_mask(market.dates, dummy_payday, reb.check_schedule), dtype=np.bool_)

    series_list = [_precompute_bucket_series(b, market) for b in buckets]
    entry_args = _pack_entry_rules(buckets, market, series_list, dummy_payday, _build_check_mask)
    exit_args = _pack_exit_rules(buckets, series_list, open_, close)

    e_cnt = len(windows.ends)
    nav_out = np.empty(e_cnt, dtype=np.float64)
    mdd_out = np.empty(e_cnt, dtype=np.float64)
    low_out = np.empty(e_cnt, dtype=np.float64)
    first_buy_out = np.full(e_cnt, -1, dtype=np.int64)
    trade_cnt_out = np.zeros(e_cnt, dtype=np.int64)
    loss_sells_out = np.zeros(e_cnt, dtype=np.int64)

    prev_threads = numba.get_num_threads()
    if threads is not None and threads >= 1:
        numba.set_num_threads(int(threads))
    try:
        _multi_bucket_windows_kernel(
            open_, high, low, close, growth, nav_mat, target_w, leverages, drags,
            guardrail_target_idx, reb_mode, float(reb.guardrail_band), check_mask,
            *entry_args, *exit_args,
            np.ascontiguousarray(windows.starts, dtype=np.int64),
            np.ascontiguousarray(windows.ends, dtype=np.int64),
            np.ascontiguousarray(windows.ptr, dtype=np.int64),
            float(spec.account.cash), float(spec.costs.buy_fee),
            float(spec.costs.sell_fee), float(spec.costs.sell_tax), float(spec.costs.slippage),
            nav_out, mdd_out, low_out, first_buy_out, trade_cnt_out, loss_sells_out,
        )
    finally:
        if threads is not None and threads >= 1:
            numba.set_num_threads(prev_threads)

    return BatchMultiBucketResult(
        nav=nav_out, max_drawdown=mdd_out, lowest=low_out,
        first_buy=first_buy_out, trade_count=trade_cnt_out, loss_sells=loss_sells_out,
    )
