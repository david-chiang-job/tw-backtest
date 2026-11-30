"""通用多桶組合模擬核心（銜接 viewer_replay 單窗重播與 Numba 批次滾動窗）。

只抽象經過多次實戰驗證的通用積木：
- 多桶獨立現金池與目標權重
- 合成槓桿（leverage）與年化費用拖累（annual_drag）
- 低頻再平衡（none / flow_only / funnel_guardrail 與 core_cash_mode）
- 嚴格零停損保本約束（min_profit >= 0）
- 支援全部 5 種進場規則與 4 種出場規則，嚴守零前瞻與零私人資料開源邊界。
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numba
import numpy as np
from numba import njit, prange

from .config import Account
from .kernel import cash_growth
from .viewer_config import (
    BucketSpec,
    PortfolioStateConfig,
    PresetConfig,
    RebalanceSpec,
    ViewerCosts,
)
from .windows import Windows


@dataclass(frozen=True)
class PortfolioSpec:
    """通用多桶組合規格（不含任何私人策略名稱或行情資料）。"""

    buckets: tuple[BucketSpec, ...]
    rebalance: RebalanceSpec = field(default_factory=RebalanceSpec)
    account: Account = field(default_factory=Account)
    costs: ViewerCosts = field(default_factory=ViewerCosts)
    name: str = "portfolio"

    @classmethod
    def from_preset(
        cls,
        preset: PresetConfig,
        *,
        default_account: Account | None = None,
        default_costs: ViewerCosts | None = None,
    ) -> "PortfolioSpec":
        acc = preset.account or default_account or Account()
        cst = preset.costs or default_costs or ViewerCosts()
        return cls(
            buckets=preset.buckets,
            rebalance=preset.rebalance,
            account=acc,
            costs=cst,
            name=preset.meta.name,
        )


@dataclass
class MultiBucketResult:
    """單視窗（含可選自訂基準日重播與現金流）多桶模擬完整結果。"""

    equity: np.ndarray
    position: np.ndarray
    effective_leverage: np.ndarray
    trades: list
    final_cash: np.ndarray
    final_units: np.ndarray
    final_avg_cost: list[float | None]
    rebalance_stats: dict
    overlay_lines: list[dict] = field(default_factory=list)
    sub_indicators: list[dict] = field(default_factory=list)
    end_states: list = field(default_factory=list)
    tomorrow_signals: dict = field(default_factory=dict)
    extra: dict = field(default_factory=dict)


@dataclass(frozen=True)
class BatchMultiBucketResult:
    """多視窗批次滾動窗結果（CSR 索引對齊 twbacktest.windows.Windows）。"""

    nav: np.ndarray  # [E] float64，終點淨值
    max_drawdown: np.ndarray  # [E] float64，窗口最大回撤（0..1）
    lowest: np.ndarray  # [E] float64，窗口最低收盤淨值
    first_buy: np.ndarray  # [E] int64，首筆買進交易日索引（無則 -1）
    trade_count: np.ndarray  # [E] int64，窗口累計交易筆數
    loss_sells: np.ndarray  # [E] int64，窗口累計虧損賣出筆數


def build_leveraged_nav(close: np.ndarray, leverage: float = 1.0, annual_drag: float = 0.0) -> np.ndarray:
    """建立合成槓桿淨值序列（leverage == 1 且 annual_drag == 0 時直接回傳 close 陣列）。"""
    if abs(leverage - 1.0) <= 1e-12 and abs(annual_drag) <= 1e-12:
        return np.asarray(close, dtype=np.float64)
    n = len(close)
    nav = np.empty(n, dtype=np.float64)
    nav[0] = 10.0
    daily_drag = float(annual_drag) / 252.0
    lev = float(leverage)
    for t in range(1, n):
        r1 = float(close[t]) / float(close[t - 1]) - 1.0
        r_lev = max(-0.99, lev * r1 - daily_drag)
        nav[t] = nav[t - 1] * (1.0 + r_lev)
    return nav


def leveraged_price_at(
    nav_series: np.ndarray,
    close_1x: np.ndarray,
    day_idx: int,
    price_1x: float,
    leverage: float = 1.0,
    annual_drag: float = 0.0,
) -> float:
    """由當日 1× 價位換算當日合成槓桿價格（嚴格零前視，僅用 t-1 與當日價位）。"""
    if abs(leverage - 1.0) <= 1e-12 and abs(annual_drag) <= 1e-12:
        return float(price_1x)
    if day_idx <= 0:
        return float(nav_series[0])
    r1 = float(price_1x) / float(close_1x[day_idx - 1]) - 1.0
    r_lev = max(-0.99, float(leverage) * r1 - float(annual_drag) / 252.0)
    return float(nav_series[day_idx - 1]) * (1.0 + r_lev)


def route_cash_underweight(
    amount: float,
    cash: np.ndarray,
    mv: np.ndarray,
    target_w: np.ndarray,
    exclude_idx: int = -1,
) -> np.ndarray:
    """將新現金依各桶落後目標金額比例優先導流（無落後桶時依目標權重分配）。"""
    m = len(target_w)
    out = np.zeros(m, dtype=np.float64)
    if amount <= 0.0:
        return out
    total_after = float(np.sum(cash) + np.sum(mv)) + float(amount)
    deficits = np.zeros(m, dtype=np.float64)
    for k in range(m):
        if k == exclude_idx or target_w[k] <= 0.0:
            continue
        cur = float(cash[k] + mv[k])
        d = float(target_w[k]) * total_after - cur
        if d > 0.0:
            deficits[k] = d
    s_def = float(np.sum(deficits))
    if s_def > 1e-12:
        out = float(amount) * (deficits / s_def)
    else:
        w = target_w.copy()
        if 0 <= exclude_idx < m:
            w[exclude_idx] = 0.0
        sw = float(np.sum(w))
        if sw > 0.0:
            out = float(amount) * (w / sw)
    return out


def run_multi_bucket(
    spec: PortfolioSpec,
    market,
    *,
    start_idx: int = 0,
    portfolio_state: PortfolioStateConfig | None = None,
) -> MultiBucketResult:
    """執行單視窗多桶逐日同步核心（支援槓桿、現金流導流、護欄再平衡與基準日重播）。"""
    from .viewer_engine import (
        BucketEndState,
        TradeRecord,
        _OVERLAY_PALETTE,
        _precompute_bucket_series,
        _touch_bounds,
        compute_bucket_tomorrow,
    )
    from .viewer_replay import (
        _build_cashflow_schedule,
        _build_check_mask,
        align_as_of_date,
        enrich_tomorrow_bucket,
    )

    n = len(market.close)
    open_ = market.open
    high = market.high
    low = market.low
    close = market.close
    dates = market.dates
    account = spec.account
    costs = spec.costs
    growth = cash_growth(dates, account.cash_rate)

    raw_bf = float(costs.buy_fee)
    raw_sf = float(costs.sell_fee)
    raw_tax = float(costs.sell_tax)
    slip = float(costs.slippage)
    bf = raw_bf + slip

    buckets = spec.buckets
    m = len(buckets)
    reb: RebalanceSpec = spec.rebalance
    target_w = np.array([float(b.weight) for b in buckets], dtype=np.float64)
    leverages = np.array([float(b.leverage) for b in buckets], dtype=np.float64)
    drags = np.array([float(b.annual_drag) for b in buckets], dtype=np.float64)
    bname_to_idx = {b.name: i for i, b in enumerate(buckets)}

    series_list = [_precompute_bucket_series(b, market) for b in buckets]
    nav_list = [build_leveraged_nav(close, b.leverage, b.annual_drag) for b in buckets]

    cash = np.zeros(m, dtype=np.float64)
    units = np.zeros(m, dtype=np.float64)
    avg_cost: list[float | None] = [None] * m
    peak_close: list[float | None] = [None] * m
    trailing_active = [False] * m
    armed_rebound = [False] * m
    trough_close: list[float | None] = [None] * m
    has_exited_once = [False] * m
    pending_buy = [False] * m
    pending_buy_reason = [""] * m
    pending_sell = [False] * m
    pending_sell_reason = [""] * m
    pending_guardrail_sell = np.zeros(m, dtype=np.float64)
    pending_buy_rungs: list[list[int]] = [[] for _ in range(m)]
    ladder_filled: list[list[bool]] = [
        [False] * len(b.entry["rungs"]) if b.entry["type"] == "rvol_ma_ladder" else []
        for b in buckets
    ]
    pending_band_rebal_side: list[str | None] = [None] * m
    pending_band_rebal_amt = np.zeros(m, dtype=np.float64)
    cost_assumed = [False] * m

    as_of_raw_idx = max(0, min(int(start_idx), n - 1))
    as_of_requested = str(dates[as_of_raw_idx])
    as_of_aligned = as_of_requested
    as_of_shifted = False
    is_replay = portfolio_state is not None

    if is_replay:
        assert portfolio_state is not None
        as_of_raw_idx, as_of_aligned, as_of_shifted = align_as_of_date(dates, portfolio_state.as_of_date)
        as_of_requested = portfolio_state.as_of_date
        if portfolio_state.mode == "simple":
            tot_inv = float(portfolio_state.total_invested or 0.0)
            tot_cash = float(portfolio_state.total_cash or 0.0)
            tot_cap = tot_inv + tot_cash
            ur_given = portfolio_state.unrealized_return
            ur_eff = float(ur_given) if ur_given is not None else 0.0
            order = sorted(
                range(m),
                key=lambda i: (buckets[i].fill_priority if buckets[i].fill_priority is not None else 10**9, i),
            )
            inv_alloc = np.zeros(m, dtype=np.float64)
            rem_inv = tot_inv
            for i in order:
                cap = tot_cap * target_w[i]
                take = min(rem_inv, cap)
                inv_alloc[i] = take
                rem_inv -= take
            if rem_inv > 1e-9:
                inv_alloc[order[-1]] += rem_inv
            rem_cap = np.maximum(0.0, tot_cap * target_w - inv_alloc)
            sum_rem = float(np.sum(rem_cap))
            if sum_rem > 1e-12:
                cash[:] = tot_cash * (rem_cap / sum_rem)
            else:
                cash[:] = tot_cash * target_w
            for i in range(m):
                px0 = float(nav_list[i][as_of_raw_idx])
                if inv_alloc[i] > 0.0 and px0 > 0.0:
                    units[i] = inv_alloc[i] / px0
                    avg_cost[i] = px0 / (1.0 + ur_eff)
                    cost_assumed[i] = ur_given is None
                    peak_close[i] = px0
                    ex = buckets[i].exit
                    if ex["type"] == "trailing_stop" and peak_close[i] >= avg_cost[i] * (1.0 + float(ex["activate_gain"])):
                        trailing_active[i] = True
        else:
            for bs in portfolio_state.buckets:
                i = bname_to_idx[bs.name]
                px0 = float(nav_list[i][as_of_raw_idx])
                cash[i] = float(bs.cash)
                if bs.units is not None:
                    units[i] = float(bs.units)
                elif bs.invested is not None and px0 > 0.0:
                    units[i] = float(bs.invested) / px0
                if units[i] > 0.0:
                    if bs.avg_cost is not None:
                        avg_cost[i] = float(bs.avg_cost)
                        cost_assumed[i] = False
                    elif bs.unrealized_return is not None:
                        avg_cost[i] = px0 / (1.0 + float(bs.unrealized_return))
                        cost_assumed[i] = False
                    else:
                        avg_cost[i] = px0
                        cost_assumed[i] = True
                    peak_close[i] = max(float(bs.peak_close), px0) if bs.peak_close is not None else px0
                    ex = buckets[i].exit
                    if ex["type"] == "trailing_stop" and peak_close[i] >= avg_cost[i] * (1.0 + float(ex["activate_gain"])):
                        trailing_active[i] = True
                has_exited_once[i] = bool(bs.exited_once)
                armed_rebound[i] = bool(bs.armed)
                if bs.trough_close is not None:
                    trough_close[i] = float(bs.trough_close)
                elif bs.armed:
                    trough_close[i] = float(close[as_of_raw_idx])
    else:
        cash[:] = float(account.cash) * target_w

    if is_replay:
        for i in range(m):
            if ladder_filled[i] and units[i] > 0.0 and cash[i] <= 1.0:
                ladder_filled[i] = [True] * len(ladder_filled[i])

    daily_cf_amt, daily_cf_notes, is_payday = _build_cashflow_schedule(dates, as_of_raw_idx, as_of_aligned, portfolio_state)
    check_mask = _build_check_mask(dates, is_payday, reb.check_schedule)
    band_check_masks = [
        _build_check_mask(dates, is_payday, b.entry.get("check_schedule", "month_start"))
        if b.entry["type"] == "band_rebalance"
        else None
        for b in buckets
    ]

    total_equity = np.full(n, np.nan, dtype=np.float64)
    total_position = np.full(n, np.nan, dtype=np.float64)
    eff_leverage = np.full(n, np.nan, dtype=np.float64)
    buy_lines = [np.full(n, np.nan, dtype=np.float64) for _ in range(m)]
    sell_lines = [np.full(n, np.nan, dtype=np.float64) for _ in range(m)]
    cost_lines = [np.full(n, np.nan, dtype=np.float64) for _ in range(m)]

    trades: list[TradeRecord] = []
    cashflow_records: list[dict] = []
    stage2_sweeps = 0
    stage3_sells = 0
    total_injected = 0.0
    loss_sells = 0

    def _bucket_buy(idx: int, d: int, fill_1x: float, trig_1x: float | None, amount: float, reason: str) -> bool:
        if amount <= 1e-6:
            return False
        px_raw = leveraged_price_at(nav_list[idx], close, d, fill_1x, leverages[idx], drags[idx])
        exec_p = px_raw * (1.0 + slip)
        if exec_p <= 0.0:
            return False
        denom = px_raw * (1.0 + bf)
        qty = amount / denom
        if qty <= 1e-12:
            return False
        gross = qty * px_raw
        fee = gross * raw_bf
        total_cost = amount
        old_cost_tot = units[idx] * (avg_cost[idx] or 0.0)
        units[idx] += qty
        avg_cost[idx] = (old_cost_tot + total_cost) / units[idx]
        if peak_close[idx] is None or units[idx] <= qty + 1e-9:
            peak_close[idx] = float(nav_list[idx][d])
        else:
            peak_close[idx] = max(float(peak_close[idx]), float(nav_list[idx][d]))
        cash[idx] = max(0.0, cash[idx] - amount)
        trades.append(
            TradeRecord(
                date=str(dates[d]),
                day_index=d,
                side="buy",
                bucket=buckets[idx].name,
                reason=reason,
                price=round(fill_1x * (1.0 + slip), 4),
                trigger=round(trig_1x, 4) if trig_1x is not None else None,
                qty=round(qty, 4),
                fee=round(fee, 2),
                tax=0.0,
                trade_return=None,
                position_after=0.0,
            )
        )
        return True

    def _stage2_sweep(sold_idx: int, d: int, ref_1x: float) -> None:
        nonlocal stage2_sweeps
        if reb.mode != "funnel_guardrail":
            return
        mv_now = np.array(
            [
                units[k] * leveraged_price_at(nav_list[k], close, d, ref_1x, leverages[k], drags[k])
                for k in range(m)
            ],
            dtype=np.float64,
        )
        tot_now = float(np.sum(cash) + np.sum(mv_now))
        excess = float(cash[sold_idx]) - float(target_w[sold_idx]) * tot_now
        if excess > 1.0:
            cash[sold_idx] -= excess
            alloc = route_cash_underweight(excess, cash, mv_now, target_w, exclude_idx=sold_idx)
            cash[:] += alloc
            stage2_sweeps += 1

    loop_start = as_of_raw_idx
    if is_replay:
        d0 = as_of_raw_idx
        mv0 = np.array([units[k] * float(nav_list[k][d0]) for k in range(m)], dtype=np.float64)
        tot0 = float(np.sum(cash) + np.sum(mv0))
        total_equity[d0] = tot0
        total_position[d0] = (float(np.sum(mv0)) / tot0) if tot0 > 0.0 else 0.0
        eff_leverage[d0] = (float(np.sum(mv0 * leverages)) / tot0) if tot0 > 0.0 else 0.0
        for k in range(m):
            if units[k] > 0.0 and avg_cost[k] is not None and abs(leverages[k] - 1.0) <= 1e-12:
                cost_lines[k][d0] = float(avg_cost[k])
            ent_k = buckets[k].reentry if (has_exited_once[k] and buckets[k].reentry is not None) else buckets[k].entry
            if units[k] == 0.0 and ent_k["type"] == "drawdown_rebound" and not armed_rebound[k]:
                arm_trig = float(series_list[k][f"{'reentry' if (has_exited_once[k] and buckets[k].reentry is not None) else 'entry'}_arm_trig"][d0])
                if np.isfinite(arm_trig) and float(close[d0]) <= arm_trig:
                    armed_rebound[k] = True
                    trough_close[k] = float(close[d0])
        loop_start = as_of_raw_idx + 1

    initial_total = float(
        np.sum(cash) + sum(units[k] * float(nav_list[k][as_of_raw_idx]) for k in range(m))
    )

    for d in range(loop_start, n):
        if d > as_of_raw_idx:
            cash *= float(growth[d])

        o = float(open_[d])
        h = float(high[d])
        lo_p = float(low[d])
        c = float(close[d])

        did_trade = [False] * m

        # 1. 處理昨日收盤確認之次日開盤賣出（各桶出場訊號）
        for k in range(m):
            if pending_sell[k] and units[k] > 0.0:
                px_open = leveraged_price_at(nav_list[k], close, d, o, leverages[k], drags[k])
                exec_p = px_open * (1.0 - slip)
                gross = units[k] * exec_p
                fee = gross * raw_sf
                tax = gross * raw_tax
                proceeds = gross - fee - tax
                ac = avg_cost[k]
                trade_ret = (proceeds / (units[k] * ac) - 1.0) if (ac and ac > 0.0) else None
                ex_mp = float(buckets[k].exit["min_profit"]) if "min_profit" in buckets[k].exit else None
                reason_now = pending_sell_reason[k]
                pending_sell[k] = False
                pending_sell_reason[k] = ""
                if ex_mp is not None and trade_ret is not None and trade_ret < ex_mp - 1e-12:
                    pass
                else:
                    if trade_ret is not None and trade_ret < -1e-9:
                        loss_sells += 1
                    sold_q = units[k]
                    cash[k] += proceeds
                    units[k] = 0.0
                    avg_cost[k] = None
                    peak_close[k] = None
                    trailing_active[k] = False
                    armed_rebound[k] = False
                    trough_close[k] = None
                    has_exited_once[k] = True
                    if ladder_filled[k]:
                        ladder_filled[k] = [False] * len(ladder_filled[k])
                    did_trade[k] = True
                    trades.append(
                        TradeRecord(
                            date=str(dates[d]),
                            day_index=d,
                            side="sell",
                            bucket=buckets[k].name,
                            reason=reason_now,
                            price=round(o * (1.0 - slip), 4),
                            trigger=round(o, 4),
                            qty=round(-sold_q, 4),
                            fee=round(fee, 2),
                            tax=round(tax, 2),
                            trade_return=round(trade_ret, 6) if trade_ret is not None else None,
                            position_after=0.0,
                        )
                    )
                    _stage2_sweep(k, d, o)

        # 1b. 槓桿寬護欄降檔
        for k in range(m):
            if pending_guardrail_sell[k] > 1.0 and units[k] > 0.0:
                sell_amt = float(pending_guardrail_sell[k])
                pending_guardrail_sell[k] = 0.0
                px_open = leveraged_price_at(nav_list[k], close, d, o, leverages[k], drags[k])
                net_px = px_open * (1.0 - slip) * (1.0 - raw_sf - raw_tax)
                ac = avg_cost[k] or 0.0
                if net_px >= ac - 1e-12 and px_open > 0.0:
                    sh_sell = min(units[k], sell_amt / px_open)
                    if sh_sell > 1e-9:
                        exec_p = px_open * (1.0 - slip)
                        gross = sh_sell * exec_p
                        fee = gross * raw_sf
                        tax = gross * raw_tax
                        proceeds = gross - fee - tax
                        trade_ret = (proceeds / (sh_sell * ac) - 1.0) if ac > 0.0 else None
                        units[k] -= sh_sell
                        if units[k] <= 1e-12:
                            units[k] = 0.0
                            avg_cost[k] = None
                            peak_close[k] = None
                        stage3_sells += 1
                        trades.append(
                            TradeRecord(
                                date=str(dates[d]),
                                day_index=d,
                                side="sell",
                                bucket=buckets[k].name,
                                reason="槓桿寬護欄降檔",
                                price=round(o * (1.0 - slip), 4),
                                trigger=round(o, 4),
                                qty=round(-sh_sell, 4),
                                fee=round(fee, 2),
                                tax=round(tax, 2),
                                trade_return=round(trade_ret, 6) if trade_ret is not None else None,
                                position_after=0.0,
                            )
                        )
                        tgt_name = buckets[k].guardrail_target
                        if tgt_name is not None and tgt_name in bname_to_idx:
                            ti = bname_to_idx[tgt_name]
                            cash[ti] += proceeds
                            _bucket_buy(ti, d, o, o, proceeds, f"承接 {buckets[k].name} 降檔資金")
                        else:
                            mv_op = np.array(
                                [
                                    units[j] * leveraged_price_at(nav_list[j], close, d, o, leverages[j], drags[j])
                                    for j in range(m)
                                ],
                                dtype=np.float64,
                            )
                            alloc = route_cash_underweight(proceeds, cash, mv_op, target_w, exclude_idx=k)
                            cash[:] += alloc

        # 1c. 單桶區間再平衡（次日開盤加碼或零虧損減碼）
        for k in range(m):
            r_side = pending_band_rebal_side[k]
            if r_side is not None:
                r_amt = float(pending_band_rebal_amt[k])
                pending_band_rebal_side[k] = None
                pending_band_rebal_amt[k] = 0.0
                r_mp = float(buckets[k].entry.get("min_profit", 0.0))
                if r_side == "buy" and cash[k] > 1.0 and r_amt > 1.0:
                    spend = min(float(cash[k]), r_amt)
                    if _bucket_buy(k, d, o, o, spend, "區間再平衡加碼"):
                        did_trade[k] = True
                elif r_side == "sell" and units[k] > 0.0 and r_amt > 1.0:
                    px_open = leveraged_price_at(nav_list[k], close, d, o, leverages[k], drags[k])
                    net_px = px_open * (1.0 - slip) * (1.0 - raw_sf - raw_tax)
                    ac = avg_cost[k] or 0.0
                    if (avg_cost[k] is None or net_px >= ac * (1.0 + r_mp) - 1e-12) and px_open > 0.0:
                        sh_sell = min(units[k], r_amt / px_open)
                        if sh_sell > 1e-9:
                            exec_p = px_open * (1.0 - slip)
                            gross = sh_sell * exec_p
                            fee = gross * raw_sf
                            tax = gross * raw_tax
                            proceeds = gross - fee - tax
                            trade_ret = (proceeds / (sh_sell * ac) - 1.0) if ac > 0.0 else None
                            if trade_ret is None or trade_ret >= r_mp - 1e-12:
                                if trade_ret is not None and trade_ret < -1e-9:
                                    loss_sells += 1
                                cash[k] += proceeds
                                units[k] -= sh_sell
                                if units[k] <= 1e-12:
                                    units[k] = 0.0
                                    avg_cost[k] = None
                                    peak_close[k] = None
                                did_trade[k] = True
                                trades.append(
                                    TradeRecord(
                                        date=str(dates[d]),
                                        day_index=d,
                                        side="sell",
                                        bucket=buckets[k].name,
                                        reason="區間再平衡減碼",
                                        price=round(o * (1.0 - slip), 4),
                                        trigger=round(o, 4),
                                        qty=round(-sh_sell, 4),
                                        fee=round(fee, 2),
                                        tax=round(tax, 2),
                                        trade_return=round(trade_ret, 6) if trade_ret is not None else None,
                                        position_after=0.0,
                                    )
                                )

        # 2. 處理昨日收盤確認之次日開盤買進
        for k in range(m):
            if pending_buy_rungs[k] and cash[k] > 1.0:
                active_ent = buckets[k].reentry if (has_exited_once[k] and buckets[k].reentry is not None) else buckets[k].entry
                rungs = active_ent["rungs"]
                if len(ladder_filled[k]) != len(rungs):
                    ladder_filled[k] = [False] * len(rungs)
                rem_frac = sum(float(rg["fraction"]) for ri, rg in enumerate(rungs) if not ladder_filled[k][ri])
                hit_rungs = [ri for ri in pending_buy_rungs[k] if not ladder_filled[k][ri]]
                pending_buy_rungs[k] = []
                if hit_rungs and rem_frac > 0.0:
                    hit_frac = sum(float(rungs[ri]["fraction"]) for ri in hit_rungs)
                    spend = float(cash[k]) * min(1.0, hit_frac / rem_frac)
                    if _bucket_buy(k, d, o, o, spend, f"rvol_ma_ladder 第 {','.join(str(ri + 1) for ri in hit_rungs)} 段收盤確認買進"):
                        for ri in hit_rungs:
                            ladder_filled[k][ri] = True
                        trailing_active[k] = False
                        did_trade[k] = True
            else:
                pending_buy_rungs[k] = []

            if pending_buy[k] and cash[k] > 1.0:
                reason_now = pending_buy_reason[k]
                pending_buy[k] = False
                pending_buy_reason[k] = ""
                if _bucket_buy(k, d, o, o, float(cash[k]), reason_now):
                    trailing_active[k] = False
                    armed_rebound[k] = False
                    trough_close[k] = None
                    did_trade[k] = True
            else:
                pending_buy[k] = False
                pending_buy_reason[k] = ""

        # 2b. band_rebalance 桶於非重播首日立即依目標權重建倉
        if not is_replay and d == loop_start:
            for k in range(m):
                if buckets[k].entry["type"] == "band_rebalance" and units[k] == 0.0 and cash[k] > 1.0 and not did_trade[k]:
                    w_tgt = float(buckets[k].entry["target_equity_weight"])
                    if _bucket_buy(k, d, o, o, float(cash[k]) * w_tgt, "區間再平衡初始建倉"):
                        did_trade[k] = True

        # 3. 當日新資金注入
        if d in daily_cf_amt and daily_cf_amt[d] > 0.0:
            cf_amt = float(daily_cf_amt[d])
            total_injected += cf_amt
            mv_op = np.array(
                [
                    units[j] * leveraged_price_at(nav_list[j], close, d, o, leverages[j], drags[j])
                    for j in range(m)
                ],
                dtype=np.float64,
            )
            if reb.mode == "none":
                alloc = cf_amt * target_w
            else:
                alloc = route_cash_underweight(cf_amt, cash, mv_op, target_w)

            hold_indices = [j for j in range(m) if buckets[j].exit["type"] == "hold" and buckets[j].entry["type"] != "band_rebalance"]
            core_active = any(units[j] > 0.0 for j in hold_indices)
            alloc_record = {buckets[j].name: round(float(alloc[j]), 2) for j in range(m) if alloc[j] > 0.01}
            for j in range(m):
                if alloc[j] <= 0.0:
                    continue
                cash[j] += float(alloc[j])
                if reb.core_cash_mode == "buy_now" and core_active and j in hold_indices and alloc[j] > 1.0:
                    _bucket_buy(j, d, o, o, float(alloc[j]), "新資金即時投入核心")
            cashflow_records.append({
                "date": str(dates[d]),
                "amount": round(cf_amt, 2),
                "note": "；".join(daily_cf_notes.get(d, [])),
                "allocations": alloc_record,
            })

        # 4. 盤中觸價進出場與收盤狀態更新
        for k in range(m):
            b = buckets[k]
            ser = series_list[k]
            ex = b.exit
            ex_type = ex["type"]
            ex_min_profit = float(ex["min_profit"]) if "min_profit" in ex else None
            active_tag = "reentry" if (has_exited_once[k] and b.reentry is not None) else "entry"
            ent = b.reentry if active_tag == "reentry" else b.entry
            ent_type = ent["type"]
            ent_fill = ent.get("fill", "touch")
            raw_ent_band = ent.get("band", (0.10, 0.90))
            ent_band = tuple(raw_ent_band) if isinstance(raw_ent_band, (list, tuple)) else (0.10, 0.90)
            lower_ent, upper_ent = _touch_bounds(o, h, lo_p, c, ent_band)

            if cash[k] > 1.0 and not did_trade[k]:
                if ent_type in ("ma_below", "drawdown_below"):
                    trig = float(ser[f"{active_tag}_trig"][d])
                    if np.isfinite(trig):
                        buy_lines[k][d] = trig
                        if ent_fill == "touch":
                            if lower_ent <= trig:
                                fill_p = o if o <= trig else trig
                                if _bucket_buy(k, d, fill_p, trig, float(cash[k]), f"{ent_type} 觸價買進"):
                                    trailing_active[k] = False
                                    did_trade[k] = True
                        else:
                            if c <= trig:
                                pending_buy[k] = True
                                pending_buy_reason[k] = f"{ent_type} 收盤確認買進"

                elif ent_type == "drawdown_rebound":
                    arm_trig = float(ser[f"{active_tag}_arm_trig"][d])
                    rb = float(ent["rebound"])
                    atr_ok = True
                    if f"{active_tag}_atr_ratio_prev" in ser:
                        av = float(ser[f"{active_tag}_atr_ratio_prev"][d])
                        atr_ok = np.isfinite(av) and av >= float(ent.get("atr_min_ratio", 0.0))

                    if not armed_rebound[k]:
                        if np.isfinite(arm_trig):
                            buy_lines[k][d] = arm_trig
                            if c <= arm_trig:
                                armed_rebound[k] = True
                                trough_close[k] = c
                    else:
                        assert trough_close[k] is not None
                        reb_trig = float(trough_close[k]) * (1.0 + rb)
                        buy_lines[k][d] = reb_trig
                        if ent_fill == "touch":
                            if atr_ok and upper_ent >= reb_trig:
                                fill_p = o if o >= reb_trig else reb_trig
                                if _bucket_buy(k, d, fill_p, reb_trig, float(cash[k]), "右側反彈觸價買進"):
                                    trailing_active[k] = False
                                    armed_rebound[k] = False
                                    trough_close[k] = None
                                    did_trade[k] = True
                            if cash[k] > 1.0 and trough_close[k] is not None and c < float(trough_close[k]):
                                trough_close[k] = c
                        else:
                            if atr_ok and c >= reb_trig:
                                pending_buy[k] = True
                                pending_buy_reason[k] = "右側反彈收盤確認買進"
                            elif trough_close[k] is not None and c < float(trough_close[k]):
                                trough_close[k] = c

                elif ent_type == "rvol_ma_ladder":
                    rungs = ent["rungs"]
                    if len(ladder_filled[k]) != len(rungs) or all(ladder_filled[k]):
                        ladder_filled[k] = [False] * len(rungs)
                    rung_trigs = ser[f"{active_tag}_rung_trigs"]
                    for ri in range(len(rungs)):
                        if not ladder_filled[k][ri]:
                            tv = float(rung_trigs[ri, d])
                            if np.isfinite(tv):
                                buy_lines[k][d] = tv
                            break
                    for ri, rg in enumerate(rungs):
                        if ladder_filled[k][ri] or cash[k] <= 1.0:
                            continue
                        trig = float(rung_trigs[ri, d])
                        if not np.isfinite(trig) or trig <= 0.0:
                            continue
                        if ent_fill == "touch":
                            if lower_ent <= trig:
                                rem_frac = sum(float(r["fraction"]) for j, r in enumerate(rungs) if not ladder_filled[k][j])
                                spend = float(cash[k]) * min(1.0, float(rg["fraction"]) / rem_frac) if rem_frac > 0.0 else float(cash[k])
                                fill_p = o if o <= trig else trig
                                if _bucket_buy(k, d, fill_p, trig, spend, f"rvol_ma_ladder 第 {ri + 1} 段觸價買進"):
                                    ladder_filled[k][ri] = True
                                    trailing_active[k] = False
                                    did_trade[k] = True
                        else:
                            if c <= trig and ri not in pending_buy_rungs[k]:
                                pending_buy_rungs[k].append(ri)


            if (
                b.reentry_switch == "strict_profit"
                and ent_type == "rvol_ma_ladder"
                and units[k] <= 1e-12
                and cash[k] <= 1.0
                and not did_trade[k]
            ):
                sw_tgt = b.exit.get("graduate_target") or b.guardrail_target
                if sw_tgt is not None and sw_tgt in bname_to_idx:
                    ti = bname_to_idx[sw_tgt]
                    rungs_sw = ent["rungs"]
                    rung_trigs_sw = ser[f"{active_tag}_rung_trigs"]
                    ent_fill_sw = ent.get("fill", "touch")
                    ent_band_sw = tuple(ent.get("band", (0.10, 0.90)))
                    lower_sw, _ = _touch_bounds(o, h, lo_p, c, ent_band_sw)
                    trig0 = float(rung_trigs_sw[0, d])
                    if (
                        units[ti] > 1e-12
                        and avg_cost[ti] is not None
                        and np.isfinite(trig0)
                        and trig0 > 0.0
                        and ent_fill_sw == "touch"
                        and lower_sw <= trig0
                    ):
                        fill_1x = o if o <= trig0 else trig0
                        px_ti = leveraged_price_at(nav_list[ti], close, d, fill_1x, leverages[ti], drags[ti])
                        net_ti = px_ti * (1.0 - slip) * (1.0 - raw_sf - raw_tax)
                        if net_ti >= float(avg_cost[ti]) - 1e-12:
                            tot_v = float(np.sum(cash)) + sum(
                                float(units[j]) * leveraged_price_at(nav_list[j], close, d, fill_1x, leverages[j], drags[j])
                                for j in range(m)
                            )
                            amt = min(float(units[ti]) * px_ti, tot_v * float(b.weight))
                            if amt > 1.0 and px_ti > 0.0:
                                sh_ti = min(float(units[ti]), amt / px_ti)
                                gross = sh_ti * px_ti * (1.0 - slip)
                                fee = gross * raw_sf
                                tax = gross * raw_tax
                                proceeds = gross - fee - tax
                                tret = proceeds / (sh_ti * float(avg_cost[ti])) - 1.0
                                if tret >= -1e-9:
                                    units[ti] -= sh_ti
                                    if units[ti] <= 1e-12:
                                        units[ti] = 0.0
                                        avg_cost[ti] = None
                                    trades.append(
                                        TradeRecord(
                                            date=str(dates[d]),
                                            day_index=d,
                                            side="sell",
                                            bucket=buckets[ti].name,
                                            reason=f"嚴格保本切回 {b.name}（D2 觸發）",
                                            price=round(fill_1x * (1.0 - slip), 4),
                                            trigger=round(trig0, 4),
                                            qty=round(-sh_ti, 4),
                                            fee=round(fee, 2),
                                            tax=round(tax, 2),
                                            trade_return=round(tret, 6),
                                            position_after=0.0,
                                        )
                                    )
                                    cash[k] += proceeds
                                    if _bucket_buy(k, d, fill_1x, trig0, proceeds, f"自 {buckets[ti].name} 嚴格保本切回買進"):
                                        ladder_filled[k] = [True] * len(rungs_sw)
                                        trailing_active[k] = False
                                        did_trade[k] = True

            if units[k] > 0.0 and not did_trade[k]:
                ac = avg_cost[k]
                assert ac is not None
                px_c = float(nav_list[k][d])
                if abs(leverages[k] - 1.0) <= 1e-12:
                    cost_lines[k][d] = ac
                if peak_close[k] is None:
                    peak_close[k] = px_c

                if ex_type == "gain_graduate":
                    ex_fill = ex.get("fill", "touch")
                    ex_band = tuple(ex.get("band", (0.10, 0.90)))
                    tg = float(ex["target_gain"])
                    tgt_name = str(ex["graduate_target"])
                    eff_keep = (1.0 - slip) * (1.0 - raw_sf - raw_tax)
                    trig_px = (ac * (1.0 + tg) / eff_keep) if eff_keep > 0.0 else float("inf")
                    px_o = leveraged_price_at(nav_list[k], close, d, o, leverages[k], drags[k])
                    px_h = leveraged_price_at(nav_list[k], close, d, h, leverages[k], drags[k])
                    px_l = leveraged_price_at(nav_list[k], close, d, lo_p, leverages[k], drags[k])
                    _, upper_px = _touch_bounds(px_o, px_h, px_l, px_c, ex_band)
                    if ex_fill == "touch" and upper_px >= trig_px:
                        sell_px = px_o if px_o >= trig_px else trig_px
                        reinv_1x = o if px_o >= trig_px else c
                        exec_p = sell_px * (1.0 - slip)
                        gross = units[k] * exec_p
                        fee = gross * raw_sf
                        tax = gross * raw_tax
                        proceeds = gross - fee - tax
                        trade_ret = proceeds / (units[k] * ac) - 1.0
                        if trade_ret >= (ex_min_profit if ex_min_profit is not None else 0.0) - 1e-12:
                            if trade_ret < -1e-9:
                                loss_sells += 1
                            sold_q = units[k]
                            units[k] = 0.0
                            avg_cost[k] = None
                            peak_close[k] = None
                            trailing_active[k] = False
                            has_exited_once[k] = True
                            if ladder_filled[k]:
                                ladder_filled[k] = [False] * len(ladder_filled[k])
                            trades.append(
                                TradeRecord(
                                    date=str(dates[d]),
                                    day_index=d,
                                    side="sell",
                                    bucket=b.name,
                                    reason=f"獲利達 +{tg * 100:.0f}% 畢業轉入 {tgt_name}",
                                    price=round(reinv_1x * (1.0 - slip), 4),
                                    trigger=round(trig_px, 4),
                                    qty=round(-sold_q, 4),
                                    fee=round(fee, 2),
                                    tax=round(tax, 2),
                                    trade_return=round(trade_ret, 6),
                                    position_after=0.0,
                                )
                            )
                            if tgt_name in bname_to_idx:
                                ti = bname_to_idx[tgt_name]
                                cash[ti] += proceeds
                                _bucket_buy(ti, d, reinv_1x, reinv_1x, proceeds, f"承接 {b.name} 畢業資金")
                            else:
                                cash[k] += proceeds
                elif ex_type == "trailing_stop":
                    ex_fill = ex.get("fill", "touch")
                    ex_band = tuple(ex.get("band", (0.10, 0.90)))
                    lower_ex, _ = _touch_bounds(o, h, lo_p, c, ex_band)
                    ag = float(ex["activate_gain"])
                    pb = float(ex["pullback"])

                    if float(peak_close[k]) >= ac * (1.0 + ag):
                        trailing_active[k] = True

                    if trailing_active[k]:
                        stop_p = float(peak_close[k]) * (1.0 - pb)
                        eff_keep = (1.0 - slip) * (1.0 - raw_sf - raw_tax)
                        min_raw_p = (
                            (ac * (1.0 + ex_min_profit) / eff_keep) * (1.0 + 1e-9)
                            if (ex_min_profit is not None and eff_keep > 0.0)
                            else None
                        )
                        if abs(leverages[k] - 1.0) <= 1e-12:
                            sell_lines[k][d] = max(stop_p, min_raw_p) if min_raw_p is not None else stop_p
                        if ex_fill == "touch":
                            can_sell = True
                            if min_raw_p is not None and (stop_p < min_raw_p or o < min_raw_p):
                                can_sell = False
                            if can_sell and lower_ex <= stop_p:
                                fill_1x = o if o <= stop_p else stop_p
                                px_sell = leveraged_price_at(nav_list[k], close, d, fill_1x, leverages[k], drags[k])
                                exec_p = px_sell * (1.0 - slip)
                                gross = units[k] * exec_p
                                fee = gross * raw_sf
                                tax = gross * raw_tax
                                proceeds = gross - fee - tax
                                trade_ret = proceeds / (units[k] * ac) - 1.0
                                if trade_ret < -1e-9:
                                    loss_sells += 1
                                sold_q = units[k]
                                cash[k] += proceeds
                                units[k] = 0.0
                                avg_cost[k] = None
                                peak_close[k] = None
                                trailing_active[k] = False
                                has_exited_once[k] = True
                                if ladder_filled[k]:
                                    ladder_filled[k] = [False] * len(ladder_filled[k])
                                trades.append(
                                    TradeRecord(
                                        date=str(dates[d]),
                                        day_index=d,
                                        side="sell",
                                        bucket=b.name,
                                        reason="移動停利觸價賣出",
                                        price=round(fill_1x * (1.0 - slip), 4),
                                        trigger=round(stop_p, 4),
                                        qty=round(-sold_q, 4),
                                        fee=round(fee, 2),
                                        tax=round(tax, 2),
                                        trade_return=round(trade_ret, 6),
                                        position_after=0.0,
                                    )
                                )
                                _stage2_sweep(k, d, fill_1x)
                        else:
                            if c <= stop_p:
                                pending_sell[k] = True
                                pending_sell_reason[k] = "移動停利收盤確認賣出"

                    if units[k] > 0.0 and px_c > float(peak_close[k]):
                        peak_close[k] = px_c
                        if float(peak_close[k]) >= ac * (1.0 + ag):
                            trailing_active[k] = True

                elif ex_type == "ma_above":
                    ex_fill = ex.get("fill", "touch")
                    ex_band = tuple(ex.get("band", (0.10, 0.90)))
                    _, upper_ex = _touch_bounds(o, h, lo_p, c, ex_band)
                    trig = float(ser["exit_trig"][d])
                    if np.isfinite(trig):
                        if ex_min_profit is not None and abs(leverages[k] - 1.0) <= 1e-12:
                            trig = max(trig, ac * (1.0 + ex_min_profit))
                        sell_lines[k][d] = trig
                        if ex_fill == "touch":
                            if upper_ex >= trig:
                                fill_1x = o if o >= trig else trig
                                px_sell = leveraged_price_at(nav_list[k], close, d, fill_1x, leverages[k], drags[k])
                                exec_p = px_sell * (1.0 - slip)
                                gross = units[k] * exec_p
                                fee = gross * raw_sf
                                tax = gross * raw_tax
                                proceeds = gross - fee - tax
                                trade_ret = proceeds / (units[k] * ac) - 1.0
                                if ex_min_profit is None or trade_ret >= ex_min_profit - 1e-12:
                                    if trade_ret < -1e-9:
                                        loss_sells += 1
                                    sold_q = units[k]
                                    cash[k] += proceeds
                                    units[k] = 0.0
                                    avg_cost[k] = None
                                    peak_close[k] = None
                                    has_exited_once[k] = True
                                    if ladder_filled[k]:
                                        ladder_filled[k] = [False] * len(ladder_filled[k])
                                    trades.append(
                                        TradeRecord(
                                            date=str(dates[d]),
                                            day_index=d,
                                            side="sell",
                                            bucket=b.name,
                                            reason="均線乖離觸價賣出",
                                            price=round(fill_1x * (1.0 - slip), 4),
                                            trigger=round(trig, 4),
                                            qty=round(-sold_q, 4),
                                            fee=round(fee, 2),
                                            tax=round(tax, 2),
                                            trade_return=round(trade_ret, 6),
                                            position_after=0.0,
                                        )
                                    )
                                    _stage2_sweep(k, d, fill_1x)
                        else:
                            if c >= trig:
                                pending_sell[k] = True
                                pending_sell_reason[k] = "均線乖離收盤確認賣出"

                elif ex_type == "right_shoulder_breakdown":
                    ma_c = float(ser["exit_ma_close"][d])
                    if np.isfinite(ma_c):
                        sell_lines[k][d] = ma_c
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
                            pending_sell[k] = True
                            pending_sell_reason[k] = "右肩破線確認賣出"

                if units[k] > 0.0 and peak_close[k] is not None and px_c > float(peak_close[k]):
                    peak_close[k] = px_c

        # 5. 收盤估值與低頻再平衡檢核
        mv_cl = np.array([units[k] * float(nav_list[k][d]) for k in range(m)], dtype=np.float64)
        tot_nav = float(np.sum(cash) + np.sum(mv_cl))
        total_equity[d] = tot_nav
        total_position[d] = (float(np.sum(mv_cl)) / tot_nav) if tot_nav > 0.0 else 0.0
        eff_leverage[d] = (float(np.sum(mv_cl * leverages)) / tot_nav) if tot_nav > 0.0 else 0.0

        if reb.mode == "funnel_guardrail" and check_mask[d] and tot_nav > 0.0:
            for k in range(m):
                if leverages[k] > 1.0 and units[k] > 0.0 and avg_cost[k] is not None:
                    w_act = float(mv_cl[k]) / tot_nav
                    net_cl = float(nav_list[k][d]) * (1.0 - slip) * (1.0 - raw_sf - raw_tax)
                    if w_act > float(target_w[k]) + float(reb.guardrail_band) and net_cl >= float(avg_cost[k]) - 1e-12:
                        pending_guardrail_sell[k] = float(mv_cl[k]) - float(target_w[k]) * tot_nav

        for k in range(m):
            b_mask = band_check_masks[k]
            if b_mask is not None and d > as_of_raw_idx and b_mask[d]:
                b_tot = float(cash[k] + mv_cl[k])
                if b_tot > 0.0:
                    w_tgt = float(buckets[k].entry["target_equity_weight"])
                    b_val = float(buckets[k].entry["band"])
                    r_mp = float(buckets[k].entry.get("min_profit", 0.0))
                    w_eq = float(mv_cl[k]) / b_tot
                    if w_eq < w_tgt - b_val:
                        delta = min(float(cash[k]), w_tgt * b_tot - float(mv_cl[k]))
                        if delta > 1.0:
                            pending_band_rebal_side[k] = "buy"
                            pending_band_rebal_amt[k] = delta
                    elif w_eq > w_tgt + b_val and units[k] > 0.0:
                        delta = float(mv_cl[k]) - w_tgt * b_tot
                        net_cl = float(nav_list[k][d]) * (1.0 - slip) * (1.0 - raw_sf - raw_tax)
                        if delta > 1.0 and (avg_cost[k] is None or net_cl >= float(avg_cost[k]) * (1.0 + r_mp) - 1e-12):
                            pending_band_rebal_side[k] = "sell"
                            pending_band_rebal_amt[k] = delta

    all_overlays: list[dict] = []
    all_subs: list[dict] = []
    for k in range(m):
        c_buy = _OVERLAY_PALETTE[k % len(_OVERLAY_PALETTE)]
        if np.any(np.isfinite(buy_lines[k][as_of_raw_idx:])):
            all_overlays.append({
                "id": f"b{k}_buy",
                "name": f"{buckets[k].name} 買進線",
                "style": "dashed",
                "color": c_buy,
                "values": [round(float(v), 2) if np.isfinite(v) else None for v in buy_lines[k][as_of_raw_idx:]],
            })
        if np.any(np.isfinite(sell_lines[k][as_of_raw_idx:])):
            all_overlays.append({
                "id": f"b{k}_sell",
                "name": f"{buckets[k].name} 賣出線",
                "style": "dashed",
                "color": "#16a34a",
                "values": [round(float(v), 2) if np.isfinite(v) else None for v in sell_lines[k][as_of_raw_idx:]],
            })
        if np.any(np.isfinite(cost_lines[k][as_of_raw_idx:])):
            all_overlays.append({
                "id": f"b{k}_cost",
                "name": f"{buckets[k].name} 成本線",
                "style": "dotted",
                "color": "#6b7280",
                "values": [round(float(v), 2) if np.isfinite(v) else None for v in cost_lines[k][as_of_raw_idx:]],
            })
        ser = series_list[k]
        ex = buckets[k].exit
        if "exit_vol_ratio" in ser:
            all_subs.append({
                "id": f"b{k}_vol_ratio",
                "name": f"{buckets[k].name} 量比",
                "unit": "ratio",
                "color": "#0891b2",
                "threshold": float(ex.get("vol_ratio_min", 1.0)),
                "values": [round(float(v), 4) if np.isfinite(v) else None for v in ser["exit_vol_ratio"][as_of_raw_idx:]],
            })
        if "exit_drop_sigma" in ser:
            all_subs.append({
                "id": f"b{k}_drop_sigma",
                "name": f"{buckets[k].name} 波動跌幅(σ)",
                "unit": "sigma",
                "color": "#dc2626",
                "threshold": float(ex.get("drop_sigma_min", 1.0)),
                "values": [round(float(v), 4) if np.isfinite(v) else None for v in ser["exit_drop_sigma"][as_of_raw_idx:]],
            })

    final_nav = float(total_equity[-1])
    end_states: list[BucketEndState] = []
    tomorrow_buckets: list[dict] = []
    bucket_snapshots: list[dict] = []

    for k in range(m):
        b = buckets[k]
        st_str = "holding" if units[k] > 0.0 else ("armed" if armed_rebound[k] else "flat")
        eff_side = (
            "sell"
            if pending_sell[k]
            else ("buy" if (pending_buy[k] or pending_buy_rungs[k]) else pending_band_rebal_side[k])
        )
        eff_reason = (
            pending_sell_reason[k]
            if pending_sell[k]
            else (
                pending_buy_reason[k]
                if pending_buy[k]
                else (
                    f"rvol_ma_ladder 第 {','.join(str(ri + 1) for ri in pending_buy_rungs[k])} 段收盤確認買進"
                    if pending_buy_rungs[k]
                    else (
                        "區間再平衡加碼"
                        if pending_band_rebal_side[k] == "buy"
                        else ("區間再平衡減碼" if pending_band_rebal_side[k] == "sell" else None)
                    )
                )
            )
        )
        mv_k_end = float(units[k]) * float(nav_list[k][-1])
        tot_k_end = float(cash[k]) + mv_k_end
        es = BucketEndState(
            bucket=b.name,
            weight=b.weight,
            state=st_str,
            avg_cost=avg_cost[k],
            peak_close=peak_close[k],
            trailing_active=trailing_active[k],
            trough_close=trough_close[k],
            has_exited_once=has_exited_once[k],
            pending_next_open_side=eff_side,
            pending_next_open_reason=eff_reason,
            ladder_filled=tuple(ladder_filled[k]),
            pending_next_open_amount=round(float(pending_band_rebal_amt[k]), 2) if pending_band_rebal_side[k] is not None else None,
            bucket_equity_weight=round(mv_k_end / tot_k_end, 6) if tot_k_end > 0.0 else None,
        )
        end_states.append(es)
        tb_raw = compute_bucket_tomorrow(b, market, es)
        last_px_k = float(nav_list[k][-1])
        if avg_cost[k] is not None and avg_cost[k] > 0.0 and abs(leverages[k] - 1.0) > 1e-12:
            tb_raw["unrealized_return"] = round(last_px_k / float(avg_cost[k]) - 1.0, 6)
        tb = enrich_tomorrow_bucket(
            tb_raw,
            b,
            cash=float(cash[k]),
            units=float(units[k]),
            last_close_px=last_px_k,
            total_nav=final_nav,
            buy_fee=raw_bf,
            cost_assumed=cost_assumed[k],
            pending_guardrail_sell=float(pending_guardrail_sell[k]),
        )
        tomorrow_buckets.append(tb)
        mv_k = float(units[k]) * last_px_k
        bucket_snapshots.append({
            "bucket": b.name,
            "symbol": b.symbol,
            "leverage": b.leverage,
            "target_weight": b.weight,
            "actual_weight": round((float(cash[k]) + mv_k) / final_nav, 6) if final_nav > 0.0 else 0.0,
            "state": st_str,
            "state_label": tb["state_label"],
            "cash": round(float(cash[k]), 2),
            "market_value": round(mv_k, 2),
            "total_value": round(float(cash[k]) + mv_k, 2),
            "units": round(float(units[k]), 4),
            "avg_cost": round(float(avg_cost[k]), 4) if avg_cost[k] is not None else None,
            "unrealized_return": tb["unrealized_return"],
            "cost_assumed": bool(cost_assumed[k]),
        })

    trades.sort(key=lambda t: (t.day_index, 0 if t.side == "buy" else 1, t.bucket))
    for tr in trades:
        tr.position_after = round(float(total_position[tr.day_index]), 6)
        tr.day_index -= as_of_raw_idx

    eq_out = total_equity[as_of_raw_idx:]
    pos_out = total_position[as_of_raw_idx:]
    lev_out = eff_leverage[as_of_raw_idx:]

    tomorrow = {
        "as_of_date": str(dates[-1]),
        "last_close": round(float(close[-1]), 2),
        "current_position": round(float(pos_out[-1]), 6),
        "effective_leverage": round(float(lev_out[-1]), 4),
        "total_nav": round(final_nav, 2),
        "total_cash": round(float(np.sum(cash)), 2),
        "total_market_value": round(final_nav - float(np.sum(cash)), 2),
        "buckets": tomorrow_buckets,
    }

    rebal_stats = {
        "stage2_sweeps": stage2_sweeps,
        "stage3_guardrail_sells": stage3_sells,
        "loss_sells": loss_sells,
        "total_injected": round(total_injected, 2),
    }
    extra = {
        "as_of_date_requested": as_of_requested,
        "as_of_date_aligned": as_of_aligned,
        "as_of_date_shifted": as_of_shifted,
        "as_of_raw_idx": as_of_raw_idx,
        "initial_total": round(initial_total, 2),
        "total_injected": round(total_injected, 2),
        "effective_leverage": lev_out,
        "cashflow_events": cashflow_records,
        "bucket_snapshots": bucket_snapshots,
        "rebalance_stats": rebal_stats,
    }
    return MultiBucketResult(
        equity=eq_out,
        position=pos_out,
        effective_leverage=lev_out,
        trades=trades,
        final_cash=cash.copy(),
        final_units=units.copy(),
        final_avg_cost=list(avg_cost),
        rebalance_stats=rebal_stats,
        overlay_lines=all_overlays,
        sub_indicators=all_subs,
        end_states=end_states,
        tomorrow_signals=tomorrow,
        extra=extra,
    )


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
