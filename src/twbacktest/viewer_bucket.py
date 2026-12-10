"""Viewer 單桶通用狀態機模擬模組。"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from .kernel import cash_growth
from .viewer_config import BucketSpec, ViewerCosts


@dataclass
class _BucketCostRates:
    bf: float
    raw_bf: float
    raw_sf: float
    raw_tax: float
    slip: float


@dataclass
class _BucketSimState:
    cash: float
    units: float = 0.0
    avg_cost: float | None = None
    peak_close: float | None = None
    trailing_active: bool = False
    armed_rebound: bool = False
    trough_close: float | None = None
    has_exited_once: bool = False
    pending_buy: bool = False
    pending_buy_reason: str = ""
    pending_sell: bool = False
    pending_sell_reason: str = ""
    pending_buy_rungs: list[int] = field(default_factory=list)
    pending_rebal_side: str | None = None
    pending_rebal_amt: float = 0.0
    ladder_filled: list[bool] = field(default_factory=list)


def _init_band_check_mask(bucket: BucketSpec, dates, n: int) -> np.ndarray:
    mask = np.zeros(n, dtype=bool)
    if bucket.entry["type"] == "band_rebalance":
        sched = bucket.entry.get("check_schedule", "month_start")
        if sched == "daily":
            mask[:] = True
        elif sched == "month_start":
            months = [str(dt)[:7] for dt in dates]
            for i in range(1, n):
                if months[i] != months[i - 1]:
                    mask[i] = True
    return mask


def _record_trade(
    trades: list,
    *,
    date_str: str,
    d: int,
    side: str,
    bucket_name: str,
    reason: str,
    price: float,
    trigger: float,
    qty: float,
    fee: float,
    tax: float,
    trade_ret: float | None,
    pos_after: float,
) -> None:
    from .viewer_engine import TradeRecord

    trades.append(
        TradeRecord(
            date=date_str,
            day_index=d,
            side=side,
            bucket=bucket_name,
            reason=reason,
            price=round(price, 4),
            trigger=round(trigger, 4),
            qty=round(qty, 4),
            fee=round(fee, 2),
            tax=round(tax, 2),
            trade_return=round(trade_ret, 6) if trade_ret is not None else None,
            position_after=round(pos_after, 6),
        )
    )


def _execute_pending_sell(
    st: _BucketSimState,
    bucket: BucketSpec,
    date_str: str,
    d: int,
    o: float,
    ex_min_profit: float | None,
    rates: _BucketCostRates,
    trades: list,
) -> bool:
    exec_p = o * (1.0 - rates.slip)
    gross = st.units * exec_p
    fee = gross * rates.raw_sf
    tax = gross * rates.raw_tax
    proceeds = gross - fee - tax
    trade_ret = (proceeds / (st.units * st.avg_cost) - 1.0) if (st.avg_cost and st.avg_cost > 0) else None
    st.pending_sell = False
    reason_now = st.pending_sell_reason
    st.pending_sell_reason = ""
    if ex_min_profit is not None and trade_ret is not None and trade_ret < ex_min_profit - 1e-12:
        return False
    sold_q = st.units
    st.cash += proceeds
    st.units = 0.0
    _record_trade(trades, date_str=date_str, d=d, side="sell", bucket_name=bucket.name,
                  reason=reason_now, price=exec_p, trigger=o, qty=-sold_q,
                  fee=fee, tax=tax, trade_ret=trade_ret, pos_after=0.0)
    st.avg_cost = None
    st.peak_close = None
    st.trailing_active = False
    st.armed_rebound = False
    st.trough_close = None
    st.has_exited_once = True
    if st.ladder_filled:
        st.ladder_filled = [False] * len(st.ladder_filled)
    return True


def _execute_pending_rebalance(
    st: _BucketSimState,
    bucket: BucketSpec,
    date_str: str,
    d: int,
    o: float,
    c: float,
    ent: dict,
    rates: _BucketCostRates,
    trades: list,
) -> bool:
    r_side = st.pending_rebal_side
    r_amt = st.pending_rebal_amt
    st.pending_rebal_side = None
    st.pending_rebal_amt = 0.0
    r_mp = float(ent.get("min_profit", 0.0))
    if r_side == "buy" and st.cash > 1.0 and r_amt > 1.0:
        spend = min(st.cash, r_amt)
        exec_p = o * (1.0 + rates.slip)
        q = math.floor(spend / (o * (1.0 + rates.bf)))
        if q > 0:
            gross = q * o
            fee = gross * rates.raw_bf
            total_cost = gross + fee + gross * rates.slip
            old_cost_tot = st.units * (st.avg_cost or 0.0)
            st.cash -= total_cost
            st.units += float(q)
            st.avg_cost = (old_cost_tot + total_cost) / st.units
            st.peak_close = max(st.peak_close, c) if st.peak_close is not None else c
            nav_now = st.cash + st.units * o
            _record_trade(trades, date_str=date_str, d=d, side="buy", bucket_name=bucket.name,
                          reason="區間再平衡加碼", price=exec_p, trigger=o, qty=float(q),
                          fee=fee, tax=0.0, trade_ret=None, pos_after=(st.units * o / nav_now) if nav_now > 0 else 1.0)
            return True
    elif r_side == "sell" and st.units > 0.0 and r_amt > 1.0:
        exec_p = o * (1.0 - rates.slip)
        net_op = exec_p * (1.0 - rates.raw_sf - rates.raw_tax)
        if st.avg_cost is None or net_op >= st.avg_cost * (1.0 + r_mp) - 1e-12:
            q_sell = min(st.units, float(math.floor(r_amt / o))) if o > 0 else 0.0
            if q_sell > 0.0:
                gross = q_sell * exec_p
                fee = gross * rates.raw_sf
                tax = gross * rates.raw_tax
                proceeds = gross - fee - tax
                trade_ret = (proceeds / (q_sell * st.avg_cost) - 1.0) if (st.avg_cost and st.avg_cost > 0) else None
                if trade_ret is None or trade_ret >= r_mp - 1e-12:
                    st.cash += proceeds
                    st.units -= q_sell
                    if st.units <= 1e-12:
                        st.units = 0.0
                        st.avg_cost = None
                        st.peak_close = None
                    nav_now = st.cash + st.units * o
                    _record_trade(trades, date_str=date_str, d=d, side="sell", bucket_name=bucket.name,
                                  reason="區間再平衡減碼", price=exec_p, trigger=o, qty=-q_sell,
                                  fee=fee, tax=tax, trade_ret=trade_ret, pos_after=(st.units * o / nav_now) if nav_now > 0 else 0.0)
                    return True
    return False


def _execute_pending_rungs(
    st: _BucketSimState,
    bucket: BucketSpec,
    date_str: str,
    d: int,
    o: float,
    c: float,
    ent: dict,
    rates: _BucketCostRates,
    trades: list,
) -> bool:
    rungs = ent["rungs"]
    rem_frac = sum(float(rg["fraction"]) for ri, rg in enumerate(rungs) if not st.ladder_filled[ri])
    hit_rungs = [ri for ri in st.pending_buy_rungs if not st.ladder_filled[ri]]
    st.pending_buy_rungs = []
    if hit_rungs and rem_frac > 0.0:
        hit_frac = sum(float(rungs[ri]["fraction"]) for ri in hit_rungs)
        spend = st.cash * min(1.0, hit_frac / rem_frac)
        exec_p = o * (1.0 + rates.slip)
        q = math.floor(spend / (o * (1.0 + rates.bf)))
        if q > 0:
            gross = q * o
            fee = gross * rates.raw_bf
            total_cost = gross + fee + gross * rates.slip
            old_cost_tot = st.units * (st.avg_cost or 0.0)
            st.cash -= total_cost
            st.units += float(q)
            st.avg_cost = (old_cost_tot + total_cost) / st.units
            st.peak_close = max(st.peak_close, c) if st.peak_close is not None else c
            for ri in hit_rungs:
                st.ladder_filled[ri] = True
            nav_now = st.cash + st.units * o
            _record_trade(trades, date_str=date_str, d=d, side="buy", bucket_name=bucket.name,
                          reason=f"rvol_ma_ladder 第 {','.join(str(ri + 1) for ri in hit_rungs)} 段收盤確認買進", price=exec_p, trigger=o, qty=float(q),
                          fee=fee, tax=0.0, trade_ret=None, pos_after=(st.units * o / nav_now) if nav_now > 0 else 1.0)
            return True
    return False


def _execute_pending_buy(
    st: _BucketSimState,
    bucket: BucketSpec,
    date_str: str,
    d: int,
    o: float,
    c: float,
    rates: _BucketCostRates,
    trades: list,
) -> bool:
    did_trade = False
    exec_p = o * (1.0 + rates.slip)
    q = math.floor(st.cash / (o * (1.0 + rates.bf)))
    if q > 0:
        gross = q * o
        fee = gross * rates.raw_bf
        slip_cost = gross * rates.slip
        total_cost = gross + fee + slip_cost
        st.cash -= total_cost
        st.units = float(q)
        st.avg_cost = total_cost / st.units
        st.peak_close = c
        st.trailing_active = False
        st.armed_rebound = False
        st.trough_close = None
        nav_now = st.cash + st.units * o
        _record_trade(trades, date_str=date_str, d=d, side="buy", bucket_name=bucket.name,
                      reason=st.pending_buy_reason, price=exec_p, trigger=o, qty=st.units,
                      fee=fee, tax=0.0, trade_ret=None, pos_after=(st.units * o / nav_now) if nav_now > 0 else 1.0)
        did_trade = True
    st.pending_buy = False
    st.pending_buy_reason = ""
    return did_trade


def _process_pending_open_orders(
    st: _BucketSimState,
    bucket: BucketSpec,
    date_str: str,
    d: int,
    o: float,
    c: float,
    ent: dict,
    ex_min_profit: float | None,
    rates: _BucketCostRates,
    trades: list,
) -> bool:
    if st.pending_sell and st.units > 0:
        return _execute_pending_sell(st, bucket, date_str, d, o, ex_min_profit, rates, trades)
    if st.pending_rebal_side is not None:
        return _execute_pending_rebalance(st, bucket, date_str, d, o, c, ent, rates, trades)
    if st.pending_buy_rungs and st.cash > 1.0:
        return _execute_pending_rungs(st, bucket, date_str, d, o, c, ent, rates, trades)
    if st.pending_buy and st.units == 0.0:
        return _execute_pending_buy(st, bucket, date_str, d, o, c, rates, trades)
    return False


def _deploy_band_rebalance_initial(
    st: _BucketSimState,
    bucket: BucketSpec,
    date_str: str,
    d: int,
    o: float,
    c: float,
    ent: dict,
    rates: _BucketCostRates,
    trades: list,
) -> bool:
    w_tgt = float(ent["target_equity_weight"])
    spend = st.cash * w_tgt
    exec_p = o * (1.0 + rates.slip)
    q = math.floor(spend / (o * (1.0 + rates.bf)))
    if q > 0:
        gross = q * o
        fee = gross * rates.raw_bf
        total_cost = gross + fee + gross * rates.slip
        st.cash -= total_cost
        st.units = float(q)
        st.avg_cost = total_cost / st.units
        st.peak_close = c
        nav_now = st.cash + st.units * o
        _record_trade(trades, date_str=date_str, d=d, side="buy", bucket_name=bucket.name,
                      reason="區間再平衡初始建倉", price=exec_p, trigger=o, qty=st.units,
                      fee=fee, tax=0.0, trade_ret=None, pos_after=(st.units * o / nav_now) if nav_now > 0 else w_tgt)
        return True
    return False


def _process_rvol_ladder_entry(
    st: _BucketSimState,
    bucket: BucketSpec,
    date_str: str,
    d: int,
    o: float,
    c: float,
    lower_ent: float,
    ent: dict,
    ent_fill: str,
    series: dict,
    active_tag: str,
    rates: _BucketCostRates,
    buy_line: np.ndarray,
    trades: list,
) -> bool:
    did_trade = False
    rungs = ent["rungs"]
    if len(st.ladder_filled) != len(rungs):
        st.ladder_filled = [False] * len(rungs)
    rung_trigs = series[f"{active_tag}_rung_trigs"]
    for ri in range(len(rungs)):
        if not st.ladder_filled[ri]:
            tv = float(rung_trigs[ri, d])
            if np.isfinite(tv):
                buy_line[d] = tv
            break
    for ri, rg in enumerate(rungs):
        if st.ladder_filled[ri] or st.cash <= 1.0:
            continue
        trig = float(rung_trigs[ri, d])
        if not np.isfinite(trig) or trig <= 0.0:
            continue
        if ent_fill == "touch":
            if lower_ent <= trig:
                rem_frac = sum(float(r["fraction"]) for j, r in enumerate(rungs) if not st.ladder_filled[j])
                spend = st.cash * min(1.0, float(rg["fraction"]) / rem_frac) if rem_frac > 0.0 else st.cash
                fill_p = o if o <= trig else trig
                exec_p = fill_p * (1.0 + rates.slip)
                q = math.floor(spend / (fill_p * (1.0 + rates.bf)))
                if q > 0:
                    gross = q * fill_p
                    fee = gross * rates.raw_bf
                    total_cost = gross + fee + gross * rates.slip
                    old_cost_tot = st.units * (st.avg_cost or 0.0)
                    st.cash -= total_cost
                    st.units += float(q)
                    st.avg_cost = (old_cost_tot + total_cost) / st.units
                    st.peak_close = max(st.peak_close, c) if st.peak_close is not None else c
                    st.trailing_active = False
                    st.ladder_filled[ri] = True
                    nav_now = st.cash + st.units * fill_p
                    _record_trade(trades, date_str=date_str, d=d, side="buy", bucket_name=bucket.name,
                                  reason=f"rvol_ma_ladder 第 {ri + 1} 段觸價買進", price=exec_p, trigger=trig, qty=float(q),
                                  fee=fee, tax=0.0, trade_ret=None, pos_after=(st.units * fill_p / nav_now) if nav_now > 0 else 1.0)
                    did_trade = True
        else:
            if c <= trig and ri not in st.pending_buy_rungs:
                st.pending_buy_rungs.append(ri)
    return did_trade


def _process_drawdown_rebound_entry(
    st: _BucketSimState,
    bucket: BucketSpec,
    date_str: str,
    d: int,
    o: float,
    c: float,
    upper_ent: float,
    ent: dict,
    ent_fill: str,
    series: dict,
    active_tag: str,
    rates: _BucketCostRates,
    buy_line: np.ndarray,
    trades: list,
) -> bool:
    arm_trig = float(series[f"{active_tag}_arm_trig"][d])
    rb = float(ent["rebound"])
    atr_ok = True
    if f"{active_tag}_atr_ratio_prev" in series:
        av = float(series[f"{active_tag}_atr_ratio_prev"][d])
        atr_ok = np.isfinite(av) and av >= float(ent.get("atr_min_ratio", 0.0))

    if not st.armed_rebound:
        if np.isfinite(arm_trig):
            buy_line[d] = arm_trig
            if c <= arm_trig:
                st.armed_rebound = True
                st.trough_close = c
        return False

    assert st.trough_close is not None
    reb_trig = st.trough_close * (1.0 + rb)
    buy_line[d] = reb_trig
    did_trade = False
    if ent_fill == "touch":
        if atr_ok and upper_ent >= reb_trig:
            fill_p = o if o >= reb_trig else reb_trig
            exec_p = fill_p * (1.0 + rates.slip)
            q = math.floor(st.cash / (fill_p * (1.0 + rates.bf)))
            if q > 0:
                gross = q * fill_p
                fee = gross * rates.raw_bf
                total_cost = gross + fee + gross * rates.slip
                st.cash -= total_cost
                st.units = float(q)
                st.avg_cost = total_cost / st.units
                st.peak_close = c
                st.trailing_active = False
                st.armed_rebound = False
                st.trough_close = None
                nav_now = st.cash + st.units * fill_p
                _record_trade(trades, date_str=date_str, d=d, side="buy", bucket_name=bucket.name,
                              reason="右側反彈觸價買進", price=exec_p, trigger=reb_trig, qty=st.units,
                              fee=fee, tax=0.0, trade_ret=None, pos_after=(st.units * fill_p / nav_now) if nav_now > 0 else 1.0)
                did_trade = True
        if st.units == 0.0 and c < st.trough_close:
            st.trough_close = c
    else:
        if atr_ok and c >= reb_trig:
            st.pending_buy = True
            st.pending_buy_reason = "右側反彈收盤確認買進"
        elif c < st.trough_close:
            st.trough_close = c
    return did_trade


def _process_flat_entry(
    st: _BucketSimState,
    bucket: BucketSpec,
    date_str: str,
    d: int,
    o: float,
    c: float,
    lower_ent: float,
    upper_ent: float,
    ent: dict,
    ent_type: str,
    ent_fill: str,
    series: dict,
    active_tag: str,
    rates: _BucketCostRates,
    buy_line: np.ndarray,
    trades: list,
) -> bool:
    if ent_type in ("ma_below", "drawdown_below"):
        trig = float(series[f"{active_tag}_trig"][d])
        if np.isfinite(trig):
            buy_line[d] = trig
            if ent_fill == "touch":
                if lower_ent <= trig:
                    fill_p = o if o <= trig else trig
                    exec_p = fill_p * (1.0 + rates.slip)
                    q = math.floor(st.cash / (fill_p * (1.0 + rates.bf)))
                    if q > 0:
                        gross = q * fill_p
                        fee = gross * rates.raw_bf
                        total_cost = gross + fee + gross * rates.slip
                        st.cash -= total_cost
                        st.units = float(q)
                        st.avg_cost = total_cost / st.units
                        st.peak_close = c
                        st.trailing_active = False
                        nav_now = st.cash + st.units * fill_p
                        _record_trade(trades, date_str=date_str, d=d, side="buy", bucket_name=bucket.name,
                                      reason=f"{ent_type} 觸價買進", price=exec_p, trigger=trig, qty=st.units,
                                      fee=fee, tax=0.0, trade_ret=None, pos_after=(st.units * fill_p / nav_now) if nav_now > 0 else 1.0)
                        return True
            else:
                if c <= trig:
                    st.pending_buy = True
                    st.pending_buy_reason = f"{ent_type} 收盤確認買進"
        return False
    if ent_type == "drawdown_rebound":
        return _process_drawdown_rebound_entry(
            st, bucket, date_str, d, o, c, upper_ent, ent, ent_fill, series, active_tag, rates, buy_line, trades
        )
    return False


def _exit_trailing_stop(
    st: _BucketSimState,
    bucket: BucketSpec,
    date_str: str,
    d: int,
    o: float,
    h: float,
    lo_p: float,
    c: float,
    ex: dict,
    ex_min_profit: float | None,
    rates: _BucketCostRates,
    sell_line: np.ndarray,
    trades: list,
) -> None:
    from .viewer_engine import _touch_bounds

    assert st.avg_cost is not None and st.peak_close is not None
    ex_fill = ex.get("fill", "touch")
    ex_band = tuple(ex.get("band", (0.10, 0.90)))
    lower_ex, _ = _touch_bounds(o, h, lo_p, c, ex_band)
    ag = float(ex["activate_gain"])
    pb = float(ex["pullback"])

    if st.peak_close >= st.avg_cost * (1.0 + ag):
        st.trailing_active = True

    if st.trailing_active:
        stop_p = st.peak_close * (1.0 - pb)
        eff_keep = (1.0 - rates.slip) * (1.0 - rates.raw_sf - rates.raw_tax)
        min_raw_p = (
            (st.avg_cost * (1.0 + ex_min_profit) / eff_keep) * (1.0 + 1e-9)
            if (ex_min_profit is not None and eff_keep > 0)
            else None
        )
        sell_line[d] = max(stop_p, min_raw_p) if min_raw_p is not None else stop_p
        if ex_fill == "touch":
            can_sell = not (min_raw_p is not None and (stop_p < min_raw_p or o < min_raw_p))
            if can_sell and lower_ex <= stop_p:
                fill_p = o if o <= stop_p else stop_p
                exec_p = fill_p * (1.0 - rates.slip)
                gross = st.units * exec_p
                fee = gross * rates.raw_sf
                tax = gross * rates.raw_tax
                proceeds = gross - fee - tax
                trade_ret = proceeds / (st.units * st.avg_cost) - 1.0
                sold_q = st.units
                st.cash += proceeds
                st.units = 0.0
                _record_trade(trades, date_str=date_str, d=d, side="sell", bucket_name=bucket.name,
                              reason="移動停利觸價賣出", price=exec_p, trigger=stop_p, qty=-sold_q,
                              fee=fee, tax=tax, trade_ret=trade_ret, pos_after=0.0)
                st.avg_cost = None
                st.peak_close = None
                st.trailing_active = False
                st.has_exited_once = True
                if st.ladder_filled:
                    st.ladder_filled = [False] * len(st.ladder_filled)
        else:
            if c <= stop_p:
                st.pending_sell = True
                st.pending_sell_reason = "移動停利收盤確認賣出"

    if st.units > 0.0 and c > st.peak_close:
        st.peak_close = c
        if st.peak_close >= st.avg_cost * (1.0 + ag):
            st.trailing_active = True


def _exit_ma_above(
    st: _BucketSimState,
    bucket: BucketSpec,
    date_str: str,
    d: int,
    o: float,
    h: float,
    lo_p: float,
    c: float,
    ex: dict,
    ex_min_profit: float | None,
    series: dict,
    rates: _BucketCostRates,
    sell_line: np.ndarray,
    trades: list,
) -> None:
    from .viewer_engine import _touch_bounds

    assert st.avg_cost is not None
    ex_fill = ex.get("fill", "touch")
    ex_band = tuple(ex.get("band", (0.10, 0.90)))
    _, upper_ex = _touch_bounds(o, h, lo_p, c, ex_band)
    trig = float(series["exit_trig"][d])
    if not np.isfinite(trig):
        return
    if ex_min_profit is not None:
        trig = max(trig, st.avg_cost * (1.0 + ex_min_profit))
    sell_line[d] = trig
    if ex_fill == "touch":
        if upper_ex >= trig:
            fill_p = o if o >= trig else trig
            exec_p = fill_p * (1.0 - rates.slip)
            gross = st.units * fill_p
            fee = gross * rates.raw_sf
            tax = gross * rates.raw_tax
            proceeds = gross - fee - tax - gross * rates.slip
            trade_ret = proceeds / (st.units * st.avg_cost) - 1.0
            sold_q = st.units
            st.cash += proceeds
            st.units = 0.0
            _record_trade(trades, date_str=date_str, d=d, side="sell", bucket_name=bucket.name,
                          reason="均線乖離觸價賣出", price=exec_p, trigger=trig, qty=-sold_q,
                          fee=fee, tax=tax, trade_ret=trade_ret, pos_after=0.0)
            st.avg_cost = None
            st.peak_close = None
            st.has_exited_once = True
            if st.ladder_filled:
                st.ladder_filled = [False] * len(st.ladder_filled)
    else:
        if c >= trig:
            st.pending_sell = True
            st.pending_sell_reason = "均線乖離收盤確認賣出"


def _exit_right_shoulder(
    st: _BucketSimState,
    d: int,
    o: float,
    c: float,
    ex: dict,
    series: dict,
    sell_line: np.ndarray,
) -> None:
    ma_c = float(series["exit_ma_close"][d])
    if not np.isfinite(ma_c):
        return
    sell_line[d] = ma_c
    ok = c < ma_c
    if ok and ex.get("require_black_candle", False):
        ok = c < o
    if ok and "exit_shoulder_mask" in series:
        ok = bool(series["exit_shoulder_mask"][d])
    if ok and "exit_peak_close" in series and "min_drawdown_from_peak" in ex:
        pk = float(series["exit_peak_close"][d])
        ok = np.isfinite(pk) and (c / pk - 1.0) <= float(ex["min_drawdown_from_peak"])
    if ok and "exit_dd_close" in series and "max_drawdown_from_peak" in ex:
        dd_c = float(series["exit_dd_close"][d])
        ok = not (np.isfinite(dd_c) and dd_c <= float(ex["max_drawdown_from_peak"]))
    if ok and "exit_vol_ratio" in series:
        vr = float(series["exit_vol_ratio"][d])
        ok = np.isfinite(vr) and vr >= float(ex.get("vol_ratio_min", 1.0))
    if ok and "exit_drop_sigma" in series:
        dz = float(series["exit_drop_sigma"][d])
        ok = np.isfinite(dz) and dz >= float(ex.get("drop_sigma_min", 1.0))
    if ok:
        st.pending_sell = True
        st.pending_sell_reason = "右肩破線確認賣出"


def _process_holding_exit(
    st: _BucketSimState,
    bucket: BucketSpec,
    date_str: str,
    d: int,
    o: float,
    h: float,
    lo_p: float,
    c: float,
    ex: dict,
    ex_type: str,
    ex_min_profit: float | None,
    series: dict,
    rates: _BucketCostRates,
    cost_line: np.ndarray,
    sell_line: np.ndarray,
    trades: list,
) -> None:
    assert st.avg_cost is not None
    cost_line[d] = st.avg_cost
    if st.peak_close is None:
        st.peak_close = c

    if ex_type == "trailing_stop":
        _exit_trailing_stop(st, bucket, date_str, d, o, h, lo_p, c, ex, ex_min_profit, rates, sell_line, trades)
    elif ex_type == "ma_above":
        _exit_ma_above(st, bucket, date_str, d, o, h, lo_p, c, ex, ex_min_profit, series, rates, sell_line, trades)
    elif ex_type == "right_shoulder_breakdown":
        _exit_right_shoulder(st, d, o, c, ex, series, sell_line)

    if st.units > 0.0 and st.peak_close is not None and c > st.peak_close:
        st.peak_close = c


def _check_band_rebalance_signal(
    st: _BucketSimState,
    eq: float,
    c: float,
    ent: dict,
    rates: _BucketCostRates,
) -> None:
    w_tgt = float(ent["target_equity_weight"])
    b_val = float(ent["band"])
    r_mp = float(ent.get("min_profit", 0.0))
    mv_c = st.units * c
    w_eq = mv_c / eq
    if w_eq < w_tgt - b_val:
        delta = min(st.cash, w_tgt * eq - mv_c)
        if delta > 1.0:
            st.pending_rebal_side = "buy"
            st.pending_rebal_amt = delta
    elif w_eq > w_tgt + b_val and st.units > 0.0:
        delta = mv_c - w_tgt * eq
        net_cl = c * (1.0 - rates.slip) * (1.0 - rates.raw_sf - rates.raw_tax)
        if delta > 1.0 and (st.avg_cost is None or net_cl >= st.avg_cost * (1.0 + r_mp) - 1e-12):
            st.pending_rebal_side = "sell"
            st.pending_rebal_amt = delta


def _build_bucket_chart_series(
    bucket_name: str,
    series: dict,
    ex: dict,
    buy_line: np.ndarray,
    sell_line: np.ndarray,
    cost_line: np.ndarray,
    color_idx: int,
) -> tuple[list[dict], list[dict]]:
    from .viewer_engine import _OVERLAY_PALETTE

    c_buy = _OVERLAY_PALETTE[color_idx % len(_OVERLAY_PALETTE)]
    overlay_lines = []
    if np.any(np.isfinite(buy_line)):
        overlay_lines.append({
            "id": f"b{color_idx}_buy",
            "name": f"{bucket_name} 買進線",
            "style": "dashed",
            "color": c_buy,
            "values": [round(float(v), 2) if np.isfinite(v) else None for v in buy_line],
        })
    if np.any(np.isfinite(sell_line)):
        overlay_lines.append({
            "id": f"b{color_idx}_sell",
            "name": f"{bucket_name} 賣出線",
            "style": "dashed",
            "color": "#16a34a",
            "values": [round(float(v), 2) if np.isfinite(v) else None for v in sell_line],
        })
    if np.any(np.isfinite(cost_line)):
        overlay_lines.append({
            "id": f"b{color_idx}_cost",
            "name": f"{bucket_name} 成本線",
            "style": "dotted",
            "color": "#6b7280",
            "values": [round(float(v), 2) if np.isfinite(v) else None for v in cost_line],
        })

    sub_indicators = []
    if "exit_vol_ratio" in series:
        sub_indicators.append({
            "id": f"b{color_idx}_vol_ratio",
            "name": f"{bucket_name} 量比",
            "unit": "ratio",
            "color": "#0891b2",
            "threshold": float(ex.get("vol_ratio_min", 1.0)),
            "values": [round(float(v), 4) if np.isfinite(v) else None for v in series["exit_vol_ratio"]],
        })
    if "exit_drop_sigma" in series:
        sub_indicators.append({
            "id": f"b{color_idx}_drop_sigma",
            "name": f"{bucket_name} 波動跌幅(σ)",
            "unit": "sigma",
            "color": "#dc2626",
            "threshold": float(ex.get("drop_sigma_min", 1.0)),
            "values": [round(float(v), 4) if np.isfinite(v) else None for v in series["exit_drop_sigma"]],
        })
    return overlay_lines, sub_indicators


def _build_bucket_end_state(st: _BucketSimState, bucket: BucketSpec, position: np.ndarray, n: int):
    from .viewer_engine import BucketEndState

    state_str = "holding" if st.units > 0.0 else ("armed" if st.armed_rebound else "flat")
    eff_pending_side = (
        "sell"
        if st.pending_sell
        else ("buy" if (st.pending_buy or st.pending_buy_rungs) else st.pending_rebal_side)
    )
    eff_pending_reason = (
        st.pending_sell_reason
        if st.pending_sell
        else (
            st.pending_buy_reason
            if st.pending_buy
            else (
                f"rvol_ma_ladder 第 {','.join(str(ri + 1) for ri in st.pending_buy_rungs)} 段收盤確認買進"
                if st.pending_buy_rungs
                else (
                    "區間再平衡加碼"
                    if st.pending_rebal_side == "buy"
                    else ("區間再平衡減碼" if st.pending_rebal_side == "sell" else None)
                )
            )
        )
    )
    return BucketEndState(
        bucket=bucket.name,
        weight=bucket.weight,
        state=state_str,
        avg_cost=st.avg_cost,
        peak_close=st.peak_close,
        trailing_active=st.trailing_active,
        trough_close=st.trough_close,
        has_exited_once=st.has_exited_once,
        pending_next_open_side=eff_pending_side,
        pending_next_open_reason=eff_pending_reason,
        ladder_filled=tuple(st.ladder_filled),
        pending_next_open_amount=round(st.pending_rebal_amt, 2) if st.pending_rebal_side is not None else None,
        bucket_equity_weight=round(float(position[-1]), 6) if n > 0 else None,
    )


def _build_bucket_outputs(
    st: _BucketSimState,
    bucket: BucketSpec,
    market,
    series: dict,
    ex: dict,
    equity: np.ndarray,
    position: np.ndarray,
    trades: list,
    buy_line: np.ndarray,
    sell_line: np.ndarray,
    cost_line: np.ndarray,
    color_idx: int,
    s0: int,
) -> tuple:
    from .viewer_engine import compute_bucket_tomorrow

    overlay_lines, sub_indicators = _build_bucket_chart_series(
        bucket.name, series, ex, buy_line, sell_line, cost_line, color_idx
    )
    end_state = _build_bucket_end_state(st, bucket, position, len(market.close))
    tomorrow_bucket = compute_bucket_tomorrow(bucket, market, end_state)
    if s0 > 0:
        equity = equity[s0:]
        position = position[s0:]
        for tr in trades:
            tr.day_index -= s0
        for ov in overlay_lines:
            ov["values"] = ov["values"][s0:]
        for sub in sub_indicators:
            sub["values"] = sub["values"][s0:]
    return equity, position, trades, overlay_lines, sub_indicators, end_state, tomorrow_bucket


def _simulate_single_bucket(
    bucket: BucketSpec,
    market,
    cash0: float,
    cash_rate: float,
    costs: ViewerCosts,
    color_idx: int = 0,
    start_idx: int = 0,
) -> tuple:
    """模擬單一通用狀態機桶並反推明日條件。"""
    from .viewer_engine import _precompute_bucket_series, _touch_bounds

    n = len(market.close)
    open_, high, low, close, dates = market.open, market.high, market.low, market.close, market.dates
    growth = cash_growth(dates, cash_rate)
    rates = _BucketCostRates(
        bf=float(costs.buy_fee) + float(costs.slippage),
        raw_bf=float(costs.buy_fee),
        raw_sf=float(costs.sell_fee),
        raw_tax=float(costs.sell_tax),
        slip=float(costs.slippage),
    )

    series = _precompute_bucket_series(bucket, market)
    equity = np.empty(n, dtype=np.float64)
    position = np.empty(n, dtype=np.float64)
    trades: list = []
    buy_line = np.full(n, np.nan, dtype=np.float64)
    sell_line = np.full(n, np.nan, dtype=np.float64)
    cost_line = np.full(n, np.nan, dtype=np.float64)

    st = _BucketSimState(
        cash=float(cash0),
        ladder_filled=[False] * len(bucket.entry["rungs"]) if bucket.entry["type"] == "rvol_ma_ladder" else [],
    )
    band_check_mask = _init_band_check_mask(bucket, dates, n)
    ex = bucket.exit
    ex_type = ex["type"]
    ex_min_profit = float(ex.get("min_profit", 0.0)) if "min_profit" in ex else None

    s0 = max(0, min(int(start_idx), n - 1))
    for d in range(s0, n):
        if d > s0:
            st.cash *= float(growth[d])

        o, h, lo_p, c = float(open_[d]), float(high[d]), float(low[d]), float(close[d])
        date_str = str(dates[d])

        active_tag = "reentry" if (st.has_exited_once and bucket.reentry is not None) else "entry"
        ent = bucket.reentry if active_tag == "reentry" else bucket.entry
        ent_type = ent["type"]
        ent_fill = ent.get("fill", "touch")
        raw_ent_band = ent.get("band", (0.10, 0.90))
        ent_band = tuple(raw_ent_band) if isinstance(raw_ent_band, (list, tuple)) else (0.10, 0.90)
        lower_ent, upper_ent = _touch_bounds(o, h, lo_p, c, ent_band)

        did_trade_today = _process_pending_open_orders(
            st, bucket, date_str, d, o, c, ent, ex_min_profit, rates, trades
        )

        if ent_type == "band_rebalance" and d == s0 and st.units == 0.0 and st.cash > 1.0 and not did_trade_today:
            did_trade_today = _deploy_band_rebalance_initial(st, bucket, date_str, d, o, c, ent, rates, trades)

        if ent_type == "rvol_ma_ladder" and st.cash > 1.0 and not did_trade_today:
            did_trade_today = _process_rvol_ladder_entry(
                st, bucket, date_str, d, o, c, lower_ent, ent, ent_fill, series, active_tag, rates, buy_line, trades
            )

        if st.units == 0.0 and not did_trade_today and ent_type not in ("rvol_ma_ladder", "band_rebalance"):
            _process_flat_entry(
                st, bucket, date_str, d, o, c, lower_ent, upper_ent, ent, ent_type, ent_fill,
                series, active_tag, rates, buy_line, trades,
            )
        elif st.units > 0.0 and not did_trade_today:
            _process_holding_exit(
                st, bucket, date_str, d, o, h, lo_p, c, ex, ex_type, ex_min_profit,
                series, rates, cost_line, sell_line, trades,
            )

        eq = st.cash + st.units * c
        equity[d] = eq
        position[d] = (st.units * c / eq) if eq > 0 else 0.0

        if ent_type == "band_rebalance" and d > s0 and band_check_mask[d] and eq > 0.0:
            _check_band_rebalance_signal(st, eq, c, ent, rates)

    return _build_bucket_outputs(
        st, bucket, market, series, ex, equity, position, trades, buy_line, sell_line, cost_line, color_idx, s0
    )
