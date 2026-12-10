"""多桶組合逐日模擬各階段步驟（開盤成交、現金流、盤中進出場、收盤估值與再平衡）。"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from .multi_bucket import leveraged_price_at, route_cash_underweight
from .viewer_series import _touch_bounds
from .viewer_types import TradeRecord

if TYPE_CHECKING:
    from .multi_bucket import _SimState


def _record_sell_trade(
    st: _SimState,
    idx: int,
    d: int,
    reason: str,
    price_1x: float,
    trigger: float,
    sold_q: float,
    fee: float,
    tax: float,
    trade_ret: float | None,
) -> None:
    """寫入單筆賣出交易紀錄。"""
    st.trades.append(
        TradeRecord(
            date=str(st.dates[d]),
            day_index=d,
            side="sell",
            bucket=st.buckets[idx].name,
            reason=reason,
            price=round(price_1x * (1.0 - st.slip), 4),
            trigger=round(trigger, 4),
            qty=round(-sold_q, 4),
            fee=round(fee, 2),
            tax=round(tax, 2),
            trade_return=round(trade_ret, 6) if trade_ret is not None else None,
            position_after=0.0,
        )
    )


def execute_bucket_buy(
    st: _SimState,
    idx: int,
    d: int,
    fill_1x: float,
    trig_1x: float | None,
    amount: float,
    reason: str,
) -> bool:
    """執行單桶買進並更新均價、訊號錨點、最高收盤與交易紀錄。"""
    if amount <= 1e-6:
        return False
    px_raw = leveraged_price_at(
        st.nav_list[idx], st.close, d, fill_1x, st.leverages[idx], st.drags[idx]
    )
    if px_raw * (1.0 + st.slip) <= 0.0:
        return False
    qty = amount / (px_raw * (1.0 + st.bf))
    if qty <= 1e-12:
        return False
    fee = qty * px_raw * st.raw_bf
    was_flat = st.units[idx] <= 1e-12
    old_cost_tot = st.units[idx] * (st.avg_cost[idx] or 0.0)
    st.units[idx] += qty
    st.avg_cost[idx] = (old_cost_tot + amount) / st.units[idx]
    if was_flat:
        st.signal_entry_price[idx] = st.avg_cost[idx]
        st.signal_anchor_status[idx] = None
    elif st.signal_entry_price[idx] is None:
        st.signal_entry_price[idx] = st.avg_cost[idx]
    nav_d = float(st.nav_list[idx][d])
    if st.peak_close[idx] is None or st.units[idx] <= qty + 1e-9:
        st.peak_close[idx] = nav_d
    else:
        st.peak_close[idx] = max(float(st.peak_close[idx]), nav_d)
    st.cash[idx] = max(0.0, st.cash[idx] - amount)
    st.trades.append(
        TradeRecord(
            date=str(st.dates[d]),
            day_index=d,
            side="buy",
            bucket=st.buckets[idx].name,
            reason=reason,
            price=round(fill_1x * (1.0 + st.slip), 4),
            trigger=round(trig_1x, 4) if trig_1x is not None else None,
            qty=round(qty, 4),
            fee=round(fee, 2),
            tax=0.0,
            trade_return=None,
            position_after=0.0,
        )
    )
    return True


def execute_stage2_sweep(st: _SimState, sold_idx: int, d: int, ref_1x: float) -> None:
    """護欄模式下將賣出後超額現金導流至落後目標權重的其他桶。"""
    if st.reb.mode != "funnel_guardrail":
        return
    mv_now = np.array(
        [
            st.units[k]
            * leveraged_price_at(st.nav_list[k], st.close, d, ref_1x, st.leverages[k], st.drags[k])
            for k in range(st.m)
        ],
        dtype=np.float64,
    )
    tot_now = float(np.sum(st.cash) + np.sum(mv_now))
    excess = float(st.cash[sold_idx]) - float(st.target_w[sold_idx]) * tot_now
    if excess > 1.0:
        st.cash[sold_idx] -= excess
        alloc = route_cash_underweight(excess, st.cash, mv_now, st.target_w, exclude_idx=sold_idx)
        st.cash[:] += alloc
        st.stage2_sweeps += 1


def process_open_pending_sells(st: _SimState, d: int, o: float, did_trade: list[bool]) -> None:
    """步驟 1：處理昨日收盤確認之次日開盤賣出（各桶出場訊號）。"""
    for k in range(st.m):
        if not (st.pending_sell[k] and st.units[k] > 0.0):
            continue
        px_open = leveraged_price_at(st.nav_list[k], st.close, d, o, st.leverages[k], st.drags[k])
        gross = st.units[k] * px_open * (1.0 - st.slip)
        fee = gross * st.raw_sf
        tax = gross * st.raw_tax
        proceeds = gross - fee - tax
        ac = st.avg_cost[k]
        trade_ret = (proceeds / (st.units[k] * ac) - 1.0) if (ac and ac > 0.0) else None
        ex_mp = float(st.buckets[k].exit["min_profit"]) if "min_profit" in st.buckets[k].exit else None
        reason_now = st.pending_sell_reason[k]
        st.pending_sell[k] = False
        st.pending_sell_reason[k] = ""
        if ex_mp is not None and trade_ret is not None and trade_ret < ex_mp - 1e-12:
            continue
        if trade_ret is not None and trade_ret < -1e-9:
            st.loss_sells += 1
        sold_q = st.units[k]
        st.cash[k] += proceeds
        st.units[k] = 0.0
        st.avg_cost[k] = None
        st.signal_entry_price[k] = None
        st.signal_anchor_status[k] = None
        st.peak_close[k] = None
        st.trailing_active[k] = False
        st.armed_rebound[k] = False
        st.trough_close[k] = None
        st.has_exited_once[k] = True
        if st.ladder_filled[k]:
            st.ladder_filled[k] = [False] * len(st.ladder_filled[k])
        did_trade[k] = True
        _record_sell_trade(st, k, d, reason_now, o, o, sold_q, fee, tax, trade_ret)
        execute_stage2_sweep(st, k, d, o)


def process_open_guardrail_sells(st: _SimState, d: int, o: float) -> None:
    """步驟 1b：處理槓桿寬護欄降檔賣出與資金導流。"""
    for k in range(st.m):
        if not (st.pending_guardrail_sell[k] > 1.0 and st.units[k] > 0.0):
            continue
        sell_amt = float(st.pending_guardrail_sell[k])
        st.pending_guardrail_sell[k] = 0.0
        px_open = leveraged_price_at(st.nav_list[k], st.close, d, o, st.leverages[k], st.drags[k])
        net_px = px_open * (1.0 - st.slip) * (1.0 - st.raw_sf - st.raw_tax)
        ac = st.avg_cost[k] or 0.0
        if not (net_px >= ac - 1e-12 and px_open > 0.0):
            continue
        sh_sell = min(st.units[k], sell_amt / px_open)
        if sh_sell <= 1e-9:
            continue
        gross = sh_sell * px_open * (1.0 - st.slip)
        fee = gross * st.raw_sf
        tax = gross * st.raw_tax
        proceeds = gross - fee - tax
        trade_ret = (proceeds / (sh_sell * ac) - 1.0) if ac > 0.0 else None
        st.units[k] -= sh_sell
        if st.units[k] <= 1e-12:
            st.units[k] = 0.0
            st.avg_cost[k] = None
            st.peak_close[k] = None
        st.stage3_sells += 1
        _record_sell_trade(st, k, d, "槓桿寬護欄降檔", o, o, sh_sell, fee, tax, trade_ret)
        tgt_name = st.buckets[k].guardrail_target
        if tgt_name is not None and tgt_name in st.bname_to_idx:
            ti = st.bname_to_idx[tgt_name]
            st.cash[ti] += proceeds
            execute_bucket_buy(st, ti, d, o, o, proceeds, f"承接 {st.buckets[k].name} 降檔資金")
        else:
            mv_op = np.array(
                [
                    st.units[j]
                    * leveraged_price_at(st.nav_list[j], st.close, d, o, st.leverages[j], st.drags[j])
                    for j in range(st.m)
                ],
                dtype=np.float64,
            )
            st.cash[:] += route_cash_underweight(proceeds, st.cash, mv_op, st.target_w, exclude_idx=k)


def process_open_band_rebalance(st: _SimState, d: int, o: float, did_trade: list[bool]) -> None:
    """步驟 1c：單桶區間再平衡（次日開盤加碼或零虧損減碼）。"""
    for k in range(st.m):
        r_side = st.pending_band_rebal_side[k]
        if r_side is None:
            continue
        r_amt = float(st.pending_band_rebal_amt[k])
        st.pending_band_rebal_side[k] = None
        st.pending_band_rebal_amt[k] = 0.0
        r_mp = float(st.buckets[k].entry.get("min_profit", 0.0))
        if r_side == "buy" and st.cash[k] > 1.0 and r_amt > 1.0:
            if execute_bucket_buy(st, k, d, o, o, min(float(st.cash[k]), r_amt), "區間再平衡加碼"):
                did_trade[k] = True
        elif r_side == "sell" and st.units[k] > 0.0 and r_amt > 1.0:
            px_open = leveraged_price_at(st.nav_list[k], st.close, d, o, st.leverages[k], st.drags[k])
            net_px = px_open * (1.0 - st.slip) * (1.0 - st.raw_sf - st.raw_tax)
            ac = st.avg_cost[k] or 0.0
            if not ((st.avg_cost[k] is None or net_px >= ac * (1.0 + r_mp) - 1e-12) and px_open > 0.0):
                continue
            sh_sell = min(st.units[k], r_amt / px_open)
            if sh_sell <= 1e-9:
                continue
            gross = sh_sell * px_open * (1.0 - st.slip)
            fee = gross * st.raw_sf
            tax = gross * st.raw_tax
            proceeds = gross - fee - tax
            trade_ret = (proceeds / (sh_sell * ac) - 1.0) if ac > 0.0 else None
            if trade_ret is not None and trade_ret < r_mp - 1e-12:
                continue
            if trade_ret is not None and trade_ret < -1e-9:
                st.loss_sells += 1
            st.cash[k] += proceeds
            st.units[k] -= sh_sell
            if st.units[k] <= 1e-12:
                st.units[k] = 0.0
                st.avg_cost[k] = None
                st.peak_close[k] = None
            did_trade[k] = True
            _record_sell_trade(st, k, d, "區間再平衡減碼", o, o, sh_sell, fee, tax, trade_ret)


def process_open_pending_buys(st: _SimState, d: int, o: float, did_trade: list[bool]) -> None:
    """步驟 2 與 2b：處理昨日收盤確認之次日開盤買進與 band_rebalance 首日建倉。"""
    for k in range(st.m):
        if st.pending_buy_rungs[k] and st.cash[k] > 1.0:
            active_ent = (
                st.buckets[k].reentry
                if (st.has_exited_once[k] and st.buckets[k].reentry is not None)
                else st.buckets[k].entry
            )
            rungs = active_ent["rungs"]
            if len(st.ladder_filled[k]) != len(rungs):
                st.ladder_filled[k] = [False] * len(rungs)
            rem_frac = sum(float(rg["fraction"]) for ri, rg in enumerate(rungs) if not st.ladder_filled[k][ri])
            hit_rungs = [ri for ri in st.pending_buy_rungs[k] if not st.ladder_filled[k][ri]]
            st.pending_buy_rungs[k] = []
            if hit_rungs and rem_frac > 0.0:
                hit_frac = sum(float(rungs[ri]["fraction"]) for ri in hit_rungs)
                spend = float(st.cash[k]) * min(1.0, hit_frac / rem_frac)
                reason = f"rvol_ma_ladder 第 {','.join(str(ri + 1) for ri in hit_rungs)} 段收盤確認買進"
                if execute_bucket_buy(st, k, d, o, o, spend, reason):
                    for ri in hit_rungs:
                        st.ladder_filled[k][ri] = True
                    st.trailing_active[k] = False
                    did_trade[k] = True
        else:
            st.pending_buy_rungs[k] = []

        if st.pending_buy[k] and st.cash[k] > 1.0:
            reason_now = st.pending_buy_reason[k]
            st.pending_buy[k] = False
            st.pending_buy_reason[k] = ""
            if execute_bucket_buy(st, k, d, o, o, float(st.cash[k]), reason_now):
                st.trailing_active[k] = False
                st.armed_rebound[k] = False
                st.trough_close[k] = None
                did_trade[k] = True
        else:
            st.pending_buy[k] = False
            st.pending_buy_reason[k] = ""

    if not st.is_replay and d == st.loop_start:
        for k in range(st.m):
            if (
                st.buckets[k].entry["type"] == "band_rebalance"
                and st.units[k] == 0.0
                and st.cash[k] > 1.0
                and not did_trade[k]
            ):
                w_tgt = float(st.buckets[k].entry["target_equity_weight"])
                if execute_bucket_buy(st, k, d, o, o, float(st.cash[k]) * w_tgt, "區間再平衡初始建倉"):
                    did_trade[k] = True


def process_daily_cashflow(st: _SimState, d: int, o: float) -> None:
    """步驟 3：處理當日新資金注入與落後目標導流。"""
    if not (d in st.daily_cf_amt and st.daily_cf_amt[d] > 0.0):
        return
    cf_amt = float(st.daily_cf_amt[d])
    st.total_injected += cf_amt
    mv_op = np.array(
        [
            st.units[j]
            * leveraged_price_at(st.nav_list[j], st.close, d, o, st.leverages[j], st.drags[j])
            for j in range(st.m)
        ],
        dtype=np.float64,
    )
    if st.reb.mode == "none":
        alloc = cf_amt * st.target_w
    else:
        alloc = route_cash_underweight(cf_amt, st.cash, mv_op, st.target_w)

    hold_indices = [
        j
        for j in range(st.m)
        if st.buckets[j].exit["type"] == "hold" and st.buckets[j].entry["type"] != "band_rebalance"
    ]
    core_active = any(st.units[j] > 0.0 for j in hold_indices)
    alloc_record = {st.buckets[j].name: round(float(alloc[j]), 2) for j in range(st.m) if alloc[j] > 0.01}
    for j in range(st.m):
        if alloc[j] <= 0.0:
            continue
        st.cash[j] += float(alloc[j])
        if st.reb.core_cash_mode == "buy_now" and core_active and j in hold_indices and alloc[j] > 1.0:
            execute_bucket_buy(st, j, d, o, o, float(alloc[j]), "新資金即時投入核心")
    st.cashflow_records.append(
        {
            "date": str(st.dates[d]),
            "amount": round(cf_amt, 2),
            "note": "；".join(st.daily_cf_notes.get(d, [])),
            "allocations": alloc_record,
        }
    )


def _entry_ma_or_dd(
    st: _SimState,
    k: int,
    d: int,
    o: float,
    c: float,
    lower_ent: float,
    active_tag: str,
    ent_type: str,
    ent_fill: str,
    did_trade: list[bool],
) -> None:
    """處理 ma_below 與 drawdown_below 盤中觸價或收盤確認買進。"""
    trig = float(st.series_list[k][f"{active_tag}_trig"][d])
    if not np.isfinite(trig):
        return
    st.buy_lines[k][d] = trig
    if ent_fill == "touch":
        if lower_ent <= trig:
            fill_p = o if o <= trig else trig
            if execute_bucket_buy(st, k, d, fill_p, trig, float(st.cash[k]), f"{ent_type} 觸價買進"):
                st.trailing_active[k] = False
                did_trade[k] = True
    elif c <= trig:
        st.pending_buy[k] = True
        st.pending_buy_reason[k] = f"{ent_type} 收盤確認買進"


def _entry_drawdown_rebound(
    st: _SimState,
    k: int,
    d: int,
    o: float,
    c: float,
    upper_ent: float,
    active_tag: str,
    ent: dict,
    ent_fill: str,
    did_trade: list[bool],
) -> None:
    """處理 drawdown_rebound 警戒武裝、波谷追蹤與右側反彈買進。"""
    ser = st.series_list[k]
    arm_trig = float(ser[f"{active_tag}_arm_trig"][d])
    rb = float(ent["rebound"])
    atr_ok = True
    if f"{active_tag}_atr_ratio_prev" in ser:
        av = float(ser[f"{active_tag}_atr_ratio_prev"][d])
        atr_ok = np.isfinite(av) and av >= float(ent.get("atr_min_ratio", 0.0))

    if not st.armed_rebound[k]:
        if np.isfinite(arm_trig):
            st.buy_lines[k][d] = arm_trig
            if c <= arm_trig:
                st.armed_rebound[k] = True
                st.trough_close[k] = c
        return

    assert st.trough_close[k] is not None
    reb_trig = float(st.trough_close[k]) * (1.0 + rb)
    st.buy_lines[k][d] = reb_trig
    if ent_fill == "touch":
        if atr_ok and upper_ent >= reb_trig:
            fill_p = o if o >= reb_trig else reb_trig
            if execute_bucket_buy(st, k, d, fill_p, reb_trig, float(st.cash[k]), "右側反彈觸價買進"):
                st.trailing_active[k] = False
                st.armed_rebound[k] = False
                st.trough_close[k] = None
                did_trade[k] = True
        if st.cash[k] > 1.0 and st.trough_close[k] is not None and c < float(st.trough_close[k]):
            st.trough_close[k] = c
    else:
        if atr_ok and c >= reb_trig:
            st.pending_buy[k] = True
            st.pending_buy_reason[k] = "右側反彈收盤確認買進"
        elif st.trough_close[k] is not None and c < float(st.trough_close[k]):
            st.trough_close[k] = c


def _entry_rvol_ladder(
    st: _SimState,
    k: int,
    d: int,
    o: float,
    c: float,
    lower_ent: float,
    active_tag: str,
    ent: dict,
    ent_fill: str,
    did_trade: list[bool],
) -> None:
    """處理 rvol_ma_ladder 分段階梯進場。"""
    rungs = ent["rungs"]
    if len(st.ladder_filled[k]) != len(rungs) or all(st.ladder_filled[k]):
        st.ladder_filled[k] = [False] * len(rungs)
    rung_trigs = st.series_list[k][f"{active_tag}_rung_trigs"]
    for ri in range(len(rungs)):
        if not st.ladder_filled[k][ri]:
            tv = float(rung_trigs[ri, d])
            if np.isfinite(tv):
                st.buy_lines[k][d] = tv
            break
    for ri, rg in enumerate(rungs):
        if st.ladder_filled[k][ri] or st.cash[k] <= 1.0:
            continue
        trig = float(rung_trigs[ri, d])
        if not np.isfinite(trig) or trig <= 0.0:
            continue
        if ent_fill == "touch":
            if lower_ent <= trig:
                rem_frac = sum(float(r["fraction"]) for j, r in enumerate(rungs) if not st.ladder_filled[k][j])
                spend = (
                    float(st.cash[k]) * min(1.0, float(rg["fraction"]) / rem_frac)
                    if rem_frac > 0.0
                    else float(st.cash[k])
                )
                fill_p = o if o <= trig else trig
                if execute_bucket_buy(st, k, d, fill_p, trig, spend, f"rvol_ma_ladder 第 {ri + 1} 段觸價買進"):
                    st.ladder_filled[k][ri] = True
                    st.trailing_active[k] = False
                    did_trade[k] = True
        elif c <= trig and ri not in st.pending_buy_rungs[k]:
            st.pending_buy_rungs[k].append(ri)


def process_strict_profit_switch(
    st: _SimState,
    k: int,
    d: int,
    o: float,
    h: float,
    lo_p: float,
    c: float,
    active_tag: str,
    ent: dict,
    did_trade: list[bool],
) -> None:
    """處理 strict_profit 規則由目標桶嚴格保本切回目前空手階梯桶。"""
    b = st.buckets[k]
    if not (
        b.reentry_switch == "strict_profit"
        and ent["type"] == "rvol_ma_ladder"
        and st.units[k] <= 1e-12
        and st.cash[k] <= 1.0
        and not did_trade[k]
    ):
        return
    sw_tgt = b.exit.get("graduate_target") or b.guardrail_target
    if sw_tgt is None or sw_tgt not in st.bname_to_idx:
        return
    ti = st.bname_to_idx[sw_tgt]
    rungs_sw = ent["rungs"]
    trig0 = float(st.series_list[k][f"{active_tag}_rung_trigs"][0, d])
    lower_sw, _ = _touch_bounds(o, h, lo_p, c, tuple(ent.get("band", (0.10, 0.90))))
    if not (
        st.units[ti] > 1e-12
        and st.avg_cost[ti] is not None
        and np.isfinite(trig0)
        and trig0 > 0.0
        and ent.get("fill", "touch") == "touch"
        and lower_sw <= trig0
    ):
        return
    fill_1x = o if o <= trig0 else trig0
    px_ti = leveraged_price_at(st.nav_list[ti], st.close, d, fill_1x, st.leverages[ti], st.drags[ti])
    net_ti = px_ti * (1.0 - st.slip) * (1.0 - st.raw_sf - st.raw_tax)
    if net_ti < float(st.avg_cost[ti]) - 1e-12:
        return
    tot_v = float(np.sum(st.cash)) + sum(
        float(st.units[j]) * leveraged_price_at(st.nav_list[j], st.close, d, fill_1x, st.leverages[j], st.drags[j])
        for j in range(st.m)
    )
    amt = min(float(st.units[ti]) * px_ti, tot_v * float(b.weight))
    if not (amt > 1.0 and px_ti > 0.0):
        return
    sh_ti = min(float(st.units[ti]), amt / px_ti)
    gross = sh_ti * px_ti * (1.0 - st.slip)
    fee = gross * st.raw_sf
    tax = gross * st.raw_tax
    proceeds = gross - fee - tax
    tret = proceeds / (sh_ti * float(st.avg_cost[ti])) - 1.0
    if tret < -1e-9:
        return
    st.units[ti] -= sh_ti
    if st.units[ti] <= 1e-12:
        st.units[ti] = 0.0
        st.avg_cost[ti] = None
    _record_sell_trade(st, ti, d, f"嚴格保本切回 {b.name}（D2 觸發）", fill_1x, trig0, sh_ti, fee, tax, tret)
    st.cash[k] += proceeds
    if execute_bucket_buy(st, k, d, fill_1x, trig0, proceeds, f"自 {st.buckets[ti].name} 嚴格保本切回買進"):
        st.ladder_filled[k] = [True] * len(rungs_sw)
        st.trailing_active[k] = False
        did_trade[k] = True


def _exit_gain_graduate(
    st: _SimState,
    k: int,
    d: int,
    o: float,
    h: float,
    lo_p: float,
    c: float,
    ac: float,
    px_c: float,
    ex_min_profit: float | None,
) -> None:
    """處理 gain_graduate 獲利畢業轉入目標桶出場。"""
    b = st.buckets[k]
    ex = b.exit
    ex_fill = ex.get("fill", "touch")
    ex_band = tuple(ex.get("band", (0.10, 0.90)))
    tg = float(ex["target_gain"])
    tgt_name = str(ex["graduate_target"])
    sig_ac = float(st.signal_entry_price[k]) if st.signal_entry_price[k] is not None else float(ac)
    eff_keep = (1.0 - st.slip) * (1.0 - st.raw_sf - st.raw_tax)
    trig_px = (sig_ac * (1.0 + tg) / eff_keep) if eff_keep > 0.0 else float("inf")
    px_o = leveraged_price_at(st.nav_list[k], st.close, d, o, st.leverages[k], st.drags[k])
    px_h = leveraged_price_at(st.nav_list[k], st.close, d, h, st.leverages[k], st.drags[k])
    px_l = leveraged_price_at(st.nav_list[k], st.close, d, lo_p, st.leverages[k], st.drags[k])
    _, upper_px = _touch_bounds(px_o, px_h, px_l, px_c, ex_band)
    if not (ex_fill == "touch" and upper_px >= trig_px):
        return
    sell_px = px_o if px_o >= trig_px else trig_px
    reinv_1x = o if px_o >= trig_px else c
    gross = st.units[k] * sell_px * (1.0 - st.slip)
    fee = gross * st.raw_sf
    tax = gross * st.raw_tax
    proceeds = gross - fee - tax
    trade_ret = proceeds / (st.units[k] * ac) - 1.0
    if trade_ret < (ex_min_profit if ex_min_profit is not None else 0.0) - 1e-12:
        return
    if trade_ret < -1e-9:
        st.loss_sells += 1
    sold_q = st.units[k]
    st.units[k] = 0.0
    st.avg_cost[k] = None
    st.signal_entry_price[k] = None
    st.signal_anchor_status[k] = None
    st.peak_close[k] = None
    st.trailing_active[k] = False
    st.has_exited_once[k] = True
    if st.ladder_filled[k]:
        st.ladder_filled[k] = [False] * len(st.ladder_filled[k])
    _record_sell_trade(
        st, k, d, f"獲利達 +{tg * 100:.0f}% 畢業轉入 {tgt_name}", reinv_1x, trig_px, sold_q, fee, tax, trade_ret
    )
    if tgt_name in st.bname_to_idx:
        ti = st.bname_to_idx[tgt_name]
        st.cash[ti] += proceeds
        execute_bucket_buy(st, ti, d, reinv_1x, reinv_1x, proceeds, f"承接 {b.name} 畢業資金")
    else:
        st.cash[k] += proceeds


def _exit_trailing_stop(
    st: _SimState,
    k: int,
    d: int,
    o: float,
    h: float,
    lo_p: float,
    c: float,
    ac: float,
    px_c: float,
    ex_min_profit: float | None,
) -> None:
    """處理 trailing_stop 移動停利啟動、觸價／收盤賣出與波峰推進。"""
    ex = st.buckets[k].exit
    ex_fill = ex.get("fill", "touch")
    lower_ex, _ = _touch_bounds(o, h, lo_p, c, tuple(ex.get("band", (0.10, 0.90))))
    ag = float(ex["activate_gain"])
    pb = float(ex["pullback"])
    sig_ac = float(st.signal_entry_price[k]) if st.signal_entry_price[k] is not None else float(ac)
    if float(st.peak_close[k]) >= sig_ac * (1.0 + ag):
        st.trailing_active[k] = True

    if st.trailing_active[k]:
        stop_p = float(st.peak_close[k]) * (1.0 - pb)
        eff_keep = (1.0 - st.slip) * (1.0 - st.raw_sf - st.raw_tax)
        min_raw_p = (
            (ac * (1.0 + ex_min_profit) / eff_keep) * (1.0 + 1e-9)
            if (ex_min_profit is not None and eff_keep > 0.0)
            else None
        )
        if abs(st.leverages[k] - 1.0) <= 1e-12:
            st.sell_lines[k][d] = max(stop_p, min_raw_p) if min_raw_p is not None else stop_p
        if ex_fill == "touch":
            can_sell = not (min_raw_p is not None and (stop_p < min_raw_p or o < min_raw_p))
            if can_sell and lower_ex <= stop_p:
                fill_1x = o if o <= stop_p else stop_p
                px_sell = leveraged_price_at(st.nav_list[k], st.close, d, fill_1x, st.leverages[k], st.drags[k])
                gross = st.units[k] * px_sell * (1.0 - st.slip)
                fee = gross * st.raw_sf
                tax = gross * st.raw_tax
                proceeds = gross - fee - tax
                trade_ret = proceeds / (st.units[k] * ac) - 1.0
                if trade_ret < -1e-9:
                    st.loss_sells += 1
                sold_q = st.units[k]
                st.cash[k] += proceeds
                st.units[k] = 0.0
                st.avg_cost[k] = None
                st.signal_entry_price[k] = None
                st.signal_anchor_status[k] = None
                st.peak_close[k] = None
                st.trailing_active[k] = False
                st.has_exited_once[k] = True
                if st.ladder_filled[k]:
                    st.ladder_filled[k] = [False] * len(st.ladder_filled[k])
                _record_sell_trade(st, k, d, "移動停利觸價賣出", fill_1x, stop_p, sold_q, fee, tax, trade_ret)
                execute_stage2_sweep(st, k, d, fill_1x)
        elif c <= stop_p:
            st.pending_sell[k] = True
            st.pending_sell_reason[k] = "移動停利收盤確認賣出"

    if st.units[k] > 0.0 and px_c > float(st.peak_close[k]):
        st.peak_close[k] = px_c
        if float(st.peak_close[k]) >= sig_ac * (1.0 + ag):
            st.trailing_active[k] = True


def _exit_ma_above(
    st: _SimState,
    k: int,
    d: int,
    o: float,
    h: float,
    lo_p: float,
    c: float,
    ac: float,
    ex_min_profit: float | None,
) -> None:
    """處理 ma_above 均線乖離觸價或收盤確認賣出。"""
    ex = st.buckets[k].exit
    ex_fill = ex.get("fill", "touch")
    _, upper_ex = _touch_bounds(o, h, lo_p, c, tuple(ex.get("band", (0.10, 0.90))))
    trig = float(st.series_list[k]["exit_trig"][d])
    if not np.isfinite(trig):
        return
    if ex_min_profit is not None and abs(st.leverages[k] - 1.0) <= 1e-12:
        trig = max(trig, ac * (1.0 + ex_min_profit))
    st.sell_lines[k][d] = trig
    if ex_fill == "touch":
        if upper_ex < trig:
            return
        fill_1x = o if o >= trig else trig
        px_sell = leveraged_price_at(st.nav_list[k], st.close, d, fill_1x, st.leverages[k], st.drags[k])
        gross = st.units[k] * px_sell * (1.0 - st.slip)
        fee = gross * st.raw_sf
        tax = gross * st.raw_tax
        proceeds = gross - fee - tax
        trade_ret = proceeds / (st.units[k] * ac) - 1.0
        if ex_min_profit is not None and trade_ret < ex_min_profit - 1e-12:
            return
        if trade_ret < -1e-9:
            st.loss_sells += 1
        sold_q = st.units[k]
        st.cash[k] += proceeds
        st.units[k] = 0.0
        st.avg_cost[k] = None
        st.peak_close[k] = None
        st.has_exited_once[k] = True
        if st.ladder_filled[k]:
            st.ladder_filled[k] = [False] * len(st.ladder_filled[k])
        _record_sell_trade(st, k, d, "均線乖離觸價賣出", fill_1x, trig, sold_q, fee, tax, trade_ret)
        execute_stage2_sweep(st, k, d, fill_1x)
    elif c >= trig:
        st.pending_sell[k] = True
        st.pending_sell_reason[k] = "均線乖離收盤確認賣出"


def _exit_right_shoulder_breakdown(st: _SimState, k: int, d: int, o: float, c: float) -> None:
    """處理 right_shoulder_breakdown 右肩破線收盤確認賣出。"""
    ser = st.series_list[k]
    ex = st.buckets[k].exit
    ma_c = float(ser["exit_ma_close"][d])
    if not np.isfinite(ma_c):
        return
    st.sell_lines[k][d] = ma_c
    ok = c < ma_c
    if ok and ex.get("require_black_candle", False):
        ok = c < o
    if ok and "exit_shoulder_mask" in ser:
        ok = bool(ser["exit_shoulder_mask"][d])
    if ok and "exit_peak_close" in ser and "min_drawdown_from_peak" in ex:
        pk = float(ser["exit_peak_close"][d])
        ok = np.isfinite(pk) and (c / pk - 1.0) <= float(ex["min_drawdown_from_peak"])
    if ok and "exit_dd_close" in ser and "max_drawdown_from_peak" in ex:
        dd_c = float(ser["exit_dd_close"][d])
        ok = not (np.isfinite(dd_c) and dd_c <= float(ex["max_drawdown_from_peak"]))
    if ok and "exit_vol_ratio" in ser:
        vr = float(ser["exit_vol_ratio"][d])
        ok = np.isfinite(vr) and vr >= float(ex.get("vol_ratio_min", 1.0))
    if ok and "exit_drop_sigma" in ser:
        dz = float(ser["exit_drop_sigma"][d])
        ok = np.isfinite(dz) and dz >= float(ex.get("drop_sigma_min", 1.0))
    if ok:
        st.pending_sell[k] = True
        st.pending_sell_reason[k] = "右肩破線確認賣出"


def process_intraday_buckets(
    st: _SimState,
    d: int,
    o: float,
    h: float,
    lo_p: float,
    c: float,
    did_trade: list[bool],
) -> None:
    """步驟 4：逐桶執行盤中觸價進場、嚴格保本切回與出場規則。"""
    for k in range(st.m):
        b = st.buckets[k]
        ex = b.exit
        ex_type = ex["type"]
        ex_min_profit = float(ex["min_profit"]) if "min_profit" in ex else None
        active_tag = "reentry" if (st.has_exited_once[k] and b.reentry is not None) else "entry"
        ent = b.reentry if active_tag == "reentry" else b.entry
        ent_type = ent["type"]
        ent_fill = ent.get("fill", "touch")
        raw_ent_band = ent.get("band", (0.10, 0.90))
        ent_band = tuple(raw_ent_band) if isinstance(raw_ent_band, (list, tuple)) else (0.10, 0.90)
        lower_ent, upper_ent = _touch_bounds(o, h, lo_p, c, ent_band)

        if st.cash[k] > 1.0 and not did_trade[k]:
            if ent_type in ("ma_below", "drawdown_below"):
                _entry_ma_or_dd(st, k, d, o, c, lower_ent, active_tag, ent_type, ent_fill, did_trade)
            elif ent_type == "drawdown_rebound":
                _entry_drawdown_rebound(st, k, d, o, c, upper_ent, active_tag, ent, ent_fill, did_trade)
            elif ent_type == "rvol_ma_ladder":
                _entry_rvol_ladder(st, k, d, o, c, lower_ent, active_tag, ent, ent_fill, did_trade)

        process_strict_profit_switch(st, k, d, o, h, lo_p, c, active_tag, ent, did_trade)

        if st.units[k] > 0.0 and not did_trade[k]:
            ac = st.avg_cost[k]
            assert ac is not None
            px_c = float(st.nav_list[k][d])
            if abs(st.leverages[k] - 1.0) <= 1e-12:
                st.cost_lines[k][d] = ac
            if st.peak_close[k] is None:
                st.peak_close[k] = px_c
            if ex_type == "gain_graduate":
                _exit_gain_graduate(st, k, d, o, h, lo_p, c, ac, px_c, ex_min_profit)
            elif ex_type == "trailing_stop":
                _exit_trailing_stop(st, k, d, o, h, lo_p, c, ac, px_c, ex_min_profit)
            elif ex_type == "ma_above":
                _exit_ma_above(st, k, d, o, h, lo_p, c, ac, ex_min_profit)
            elif ex_type == "right_shoulder_breakdown":
                _exit_right_shoulder_breakdown(st, k, d, o, c)
            if st.units[k] > 0.0 and st.peak_close[k] is not None and px_c > float(st.peak_close[k]):
                st.peak_close[k] = px_c


def process_close_valuation_and_rebalance(st: _SimState, d: int) -> None:
    """步驟 5：收盤估值、槓桿寬護欄檢查與單桶區間再平衡排程。"""
    mv_cl = np.array([st.units[k] * float(st.nav_list[k][d]) for k in range(st.m)], dtype=np.float64)
    tot_nav = float(np.sum(st.cash) + np.sum(mv_cl))
    st.total_equity[d] = tot_nav
    st.total_position[d] = (float(np.sum(mv_cl)) / tot_nav) if tot_nav > 0.0 else 0.0
    st.eff_leverage[d] = (float(np.sum(mv_cl * st.leverages)) / tot_nav) if tot_nav > 0.0 else 0.0

    if st.reb.mode == "funnel_guardrail" and st.check_mask[d] and tot_nav > 0.0:
        for k in range(st.m):
            if st.leverages[k] > 1.0 and st.units[k] > 0.0 and st.avg_cost[k] is not None:
                w_act = float(mv_cl[k]) / tot_nav
                net_cl = float(st.nav_list[k][d]) * (1.0 - st.slip) * (1.0 - st.raw_sf - st.raw_tax)
                if w_act > float(st.target_w[k]) + float(st.reb.guardrail_band) and net_cl >= float(st.avg_cost[k]) - 1e-12:
                    st.pending_guardrail_sell[k] = float(mv_cl[k]) - float(st.target_w[k]) * tot_nav

    for k in range(st.m):
        b_mask = st.band_check_masks[k]
        if b_mask is None or not (d > st.as_of_raw_idx and b_mask[d]):
            continue
        b_tot = float(st.cash[k] + mv_cl[k])
        if b_tot <= 0.0:
            continue
        w_tgt = float(st.buckets[k].entry["target_equity_weight"])
        b_val = float(st.buckets[k].entry["band"])
        r_mp = float(st.buckets[k].entry.get("min_profit", 0.0))
        w_eq = float(mv_cl[k]) / b_tot
        if w_eq < w_tgt - b_val:
            delta = min(float(st.cash[k]), w_tgt * b_tot - float(mv_cl[k]))
            if delta > 1.0:
                st.pending_band_rebal_side[k] = "buy"
                st.pending_band_rebal_amt[k] = delta
        elif w_eq > w_tgt + b_val and st.units[k] > 0.0:
            delta = float(mv_cl[k]) - w_tgt * b_tot
            net_cl = float(st.nav_list[k][d]) * (1.0 - st.slip) * (1.0 - st.raw_sf - st.raw_tax)
            if delta > 1.0 and (st.avg_cost[k] is None or net_cl >= float(st.avg_cost[k]) * (1.0 + r_mp) - 1e-12):
                st.pending_band_rebal_side[k] = "sell"
                st.pending_band_rebal_amt[k] = delta


def run_simulation_day(st: _SimState, d: int) -> None:
    """執行單一交易日完整流程（現金計息、開盤掛單、新資金、盤中進出場、收盤再平衡）。"""
    if d > st.as_of_raw_idx:
        st.cash *= float(st.growth[d])

    o = float(st.open_[d])
    h = float(st.high[d])
    lo_p = float(st.low[d])
    c = float(st.close[d])
    did_trade = [False] * st.m

    process_open_pending_sells(st, d, o, did_trade)
    process_open_guardrail_sells(st, d, o)
    process_open_band_rebalance(st, d, o, did_trade)
    process_open_pending_buys(st, d, o, did_trade)
    process_daily_cashflow(st, d, o)
    process_intraday_buckets(st, d, o, h, lo_p, c, did_trade)
    process_close_valuation_and_rebalance(st, d)
