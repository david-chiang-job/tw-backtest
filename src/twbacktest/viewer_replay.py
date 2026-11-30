"""多桶逐日同步引擎、槓桿／導流再平衡與自訂基準日現況重播模組。

提供：
1. 合成槓桿淨值序列（支援 leverage 與年化費用拖累 annual_drag，日扣 annual_drag / 252）。
2. 逐日同步多桶模擬（支援 none / flow_only / funnel_guardrail 與 core_cash_mode）。
3. 外部 portfolio_state.toml 基準日初始化（簡易總額模式含 fill_priority 與 unrealized_return、
   進階逐桶模式）、單筆／固定月投現金流重播，以及含預估下單金額之明日訊號試算。
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date

import numpy as np

from .config import Account
from .kernel import cash_growth
from .viewer_config import (
    BucketSpec,
    PortfolioStateConfig,
    PresetConfig,
    RebalanceSpec,
    ViewerCosts,
)


@dataclass
class ReplayResult:
    as_of_date_requested: str
    as_of_date_aligned: str
    as_of_date_shifted: bool
    as_of_index: int  # 相對於 view_dates (start_idx 切完後) 的索引
    mode: str  # "simple" | "buckets"
    initial_total: float
    total_injected: float
    equity: np.ndarray  # 長度 = n - as_of_raw_idx
    position: np.ndarray
    effective_leverage: np.ndarray
    trades: list
    cashflow_events: list[dict]
    bucket_snapshots: list[dict]
    tomorrow_signals: dict
    metrics: dict
    rebalance_stats: dict
    baseline: dict | None = None


def build_leveraged_nav(close: np.ndarray, leverage: float = 1.0, annual_drag: float = 0.0) -> np.ndarray:
    """建立合成槓桿淨值序列（leverage == 1 且 annual_drag == 0 時直接回傳 close 副本）。"""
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


def run_matched_baseline_series(
    preset: PresetConfig,
    market,
    account: Account,
    costs: ViewerCosts,
    *,
    start_idx: int = 0,
) -> tuple[np.ndarray, dict, float]:
    """依 Preset 各桶目標權重與槓桿計算同曝險 All-in 基準淨值曲線與績效。

    - 若 Preset 所有桶皆為 1.0× 且無年化耗損（或為 tiers 策略），直接委派給 run_baseline_series，
      與純 1× All-in 基準完全一致。
    - 若任一桶含槓桿（例如 20% 2× + 80% 1× = 1.20×），起跑日開盤依各桶目標權重一次買滿對應
      1× / 合成槓桿標的並持有至期末，套用相同買入手續費與滑價，讓超額報酬與回撤比較落在同曝險基準。
    """
    from .viewer_engine import DAYS_PER_YEAR, run_baseline_series

    if preset.kind == "tiers" or not preset.buckets:
        eq, m = run_baseline_series(market, account, costs, start_idx=start_idx)
        return eq, m, 1.0

    has_lev = any(
        abs(float(b.leverage) - 1.0) > 1e-12 or abs(float(b.annual_drag)) > 1e-12
        for b in preset.buckets
    )
    target_exposure = sum(float(b.weight) * float(b.leverage) for b in preset.buckets)
    if not has_lev:
        eq, m = run_baseline_series(market, account, costs, start_idx=start_idx)
        return eq, m, round(target_exposure, 4)

    n = len(market.close)
    s0 = max(0, min(int(start_idx), n - 1))
    m_len = n - s0
    equity = np.zeros(m_len, dtype=np.float64)
    init_cash = float(account.cash)
    open_s0 = float(market.open[s0])
    close_arr = np.asarray(market.close, dtype=np.float64)

    for b in preset.buckets:
        w = float(b.weight)
        if w <= 0.0:
            continue
        lev = float(b.leverage)
        drag = float(b.annual_drag)
        nav = build_leveraged_nav(close_arr, leverage=lev, annual_drag=drag)
        entry_px = leveraged_price_at(nav, close_arr, s0, open_s0, leverage=lev, annual_drag=drag)
        fill_px = entry_px * (1.0 + float(costs.slippage))
        alloc_cash = init_cash * w
        units = alloc_cash / (fill_px * (1.0 + float(costs.buy_fee)))
        equity += units * nav[s0:]

    cal_days = max(1, int((market.dates[-1] - market.dates[s0]).astype(np.int64)))
    years = cal_days / DAYS_PER_YEAR
    mult = float(equity[-1]) / init_cash if init_cash > 0.0 else 1.0
    cagr = (mult ** (1.0 / years) - 1.0) if mult > 0.0 else -1.0
    peaks = np.maximum.accumulate(np.maximum(equity, init_cash))
    mdd = float(np.max(1.0 - equity / peaks)) if init_cash > 0.0 else 0.0
    metrics = {
        "final_nav": round(float(equity[-1]), 2),
        "multiple": round(mult, 6),
        "total_return": round(mult - 1.0, 6),
        "cagr": round(cagr, 6),
        "max_drawdown": round(mdd, 6),
        "exposure": round(target_exposure, 4),
    }
    return equity, metrics, round(target_exposure, 4)


def align_as_of_date(dates, requested_date: str) -> tuple[int, str, bool]:
    """將基準日對齊至 <= requested_date 的最近一個交易日。"""
    dates_str = [str(d) for d in dates]
    if not dates_str:
        raise ValueError("行情日期序列為空")
    if requested_date < dates_str[0]:
        raise ValueError(f"as_of_date ({requested_date}) 早於行情起始交易日 ({dates_str[0]})")
    idx = 0
    for i, ds in enumerate(dates_str):
        if ds <= requested_date:
            idx = i
        else:
            break
    aligned = dates_str[idx]
    return idx, aligned, (aligned != requested_date)


def _build_cashflow_schedule(
    dates,
    as_of_idx: int,
    as_of_aligned: str,
    portfolio_state: PortfolioStateConfig | None,
) -> tuple[dict[int, float], dict[int, list[str]], np.ndarray]:
    """建立每日新資金注入排程與固定月投日遮罩（僅涵蓋 as_of_idx 之後的交易日）。"""
    n = len(dates)
    dates_str = [str(d) for d in dates]
    daily_amt: dict[int, float] = {}
    daily_notes: dict[int, list[str]] = {}
    is_payday = np.zeros(n, dtype=bool)
    if portfolio_state is None:
        return daily_amt, daily_notes, is_payday

    for cf in portfolio_state.cashflows:
        if cf.date <= as_of_aligned:
            continue
        target_idx = None
        for i in range(as_of_idx + 1, n):
            if dates_str[i] >= cf.date:
                target_idx = i
                break
        if target_idx is None:
            continue
        daily_amt[target_idx] = daily_amt.get(target_idx, 0.0) + float(cf.amount)
        note = cf.note or f"單筆注入 ({cf.date})"
        daily_notes.setdefault(target_idx, []).append(note)
        is_payday[target_idx] = True

    rc = portfolio_state.recurring_cashflow
    if rc is not None:
        as_of_dt = date.fromisoformat(as_of_aligned)
        injected_ym: set[tuple[int, int]] = set()
        if as_of_dt.day >= rc.day_of_month:
            injected_ym.add((as_of_dt.year, as_of_dt.month))
        for i in range(as_of_idx + 1, n):
            dt = date.fromisoformat(dates_str[i])
            ym = (dt.year, dt.month)
            if ym in injected_ym:
                continue
            if dt.day >= rc.day_of_month:
                injected_ym.add(ym)
                daily_amt[i] = daily_amt.get(i, 0.0) + float(rc.amount)
                daily_notes.setdefault(i, []).append(f"定期月投（每月 {rc.day_of_month} 日）")
                is_payday[i] = True

    return daily_amt, daily_notes, is_payday


def _build_check_mask(dates, is_payday: np.ndarray, schedule: str) -> np.ndarray:
    """建立護欄檢核日遮罩。"""
    n = len(dates)
    if schedule == "daily":
        return np.ones(n, dtype=bool)
    if schedule == "payday":
        return is_payday.copy()
    # default: month_start (first trading day of each calendar month)
    mask = np.zeros(n, dtype=bool)
    months = [str(d)[:7] for d in dates]
    for i in range(1, n):
        if months[i] != months[i - 1]:
            mask[i] = True
    return mask


def enrich_tomorrow_bucket(
    tb: dict,
    bucket: BucketSpec,
    *,
    cash: float,
    units: float,
    last_close_px: float,
    total_nav: float,
    buy_fee: float,
    cost_assumed: bool = False,
    pending_guardrail_sell: float = 0.0,
) -> dict:
    """在單桶明日訊號補上實際持倉市值、現金、佔比與各條件之預估下單金額。"""
    mv = float(units) * float(last_close_px)
    tot_b = float(cash) + mv
    actual_w = (tot_b / total_nav) if total_nav > 0.0 else 0.0
    out = dict(tb)
    out["symbol"] = bucket.symbol
    out["leverage"] = bucket.leverage
    out["cash"] = round(float(cash), 2)
    out["market_value"] = round(mv, 2)
    out["total_value"] = round(tot_b, 2)
    out["actual_weight"] = round(actual_w, 6)
    out["cost_assumed"] = bool(cost_assumed)

    new_conds = []
    for c in tb.get("conditions", []):
        cc = dict(c)
        act = cc.get("action")
        if act == "buy":
            if cc.get("estimated_order_amount") is None:
                cf = float(cc.get("cash_fraction", 1.0))
                est_amt = (float(cash) * cf) / (1.0 + float(buy_fee)) if cash > 0.0 else 0.0
                cc["estimated_order_amount"] = round(est_amt, 2)
            cc["standby_cash"] = round(float(cash), 2)
        elif act == "arm_alert":
            cc["estimated_order_amount"] = None
            cc["standby_cash"] = round(float(cash), 2)
        elif act == "sell":
            if cc.get("estimated_order_amount") is None:
                trig_p = cc.get("trigger_price")
                if trig_p is not None and abs(bucket.leverage - 1.0) <= 1e-12 and units > 0.0:
                    est_amt = float(units) * float(trig_p)
                else:
                    est_amt = mv
                cc["estimated_order_amount"] = round(est_amt, 2)
        else:
            cc["estimated_order_amount"] = None
        new_conds.append(cc)

    if pending_guardrail_sell > 1.0:
        tgt_txt = f"轉回「{bucket.guardrail_target}」" if bucket.guardrail_target else "撥入落後桶現金池"
        new_conds.append({
            "action": "rebalance_sell",
            "label": f"槓桿寬護欄降檔（{tgt_txt}）",
            "execution_mode": "next_open_confirmed",
            "execution_label": "已確認・明日開盤執行",
            "trigger_price": None,
            "pct_from_close": 0.0,
            "volume_note": None,
            "estimated_order_amount": round(float(pending_guardrail_sell), 2),
            "summary": f"此槓桿桶市值佔比超標且具正報酬，明日開盤預估賣出 {pending_guardrail_sell:,.0f} 並{tgt_txt}。",
        })

    out["conditions"] = new_conds
    return out


def run_buckets_lockstep(
    preset: PresetConfig,
    market,
    account: Account,
    costs: ViewerCosts,
    *,
    start_idx: int = 0,
    portfolio_state: PortfolioStateConfig | None = None,
):
    """逐日同步執行多桶組合（支援槓桿、現金流導流、三道低頻再平衡與自訂基準日重播）。"""
    from .viewer_engine import (
        BucketEndState,
        SimulationResult,
        TradeRecord,
        _OVERLAY_PALETTE,
        _precompute_bucket_series,
        _touch_bounds,
        compute_bucket_tomorrow,
    )

    n = len(market.close)
    open_ = market.open
    high = market.high
    low = market.low
    close = market.close
    dates = market.dates
    growth = cash_growth(dates, account.cash_rate)

    raw_bf = float(costs.buy_fee)
    raw_sf = float(costs.sell_fee)
    raw_tax = float(costs.sell_tax)
    slip = float(costs.slippage)
    bf = raw_bf + slip

    buckets = preset.buckets
    m = len(buckets)
    reb: RebalanceSpec = preset.rebalance
    target_w = np.array([float(b.weight) for b in buckets], dtype=np.float64)
    leverages = np.array([float(b.leverage) for b in buckets], dtype=np.float64)
    drags = np.array([float(b.annual_drag) for b in buckets], dtype=np.float64)
    bname_to_idx = {b.name: i for i, b in enumerate(buckets)}

    # 預先計算全歷史指標與合成槓桿淨值（嚴格零前視、基準日前完整預熱）
    series_list = [_precompute_bucket_series(b, market) for b in buckets]
    nav_list = [build_leveraged_nav(close, b.leverage, b.annual_drag) for b in buckets]

    # 初始化各桶狀態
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
                # 理論上不會發生，保底補到最後一桶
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
            # advanced per-bucket mode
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

    # 紀錄序列（長度 = n，最後依 as_of_raw_idx 切片）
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
        # 全額投入（扣除手續費與滑價）
        denom = px_raw * (1.0 + bf)
        qty = amount / denom
        if qty <= 1e-12:
            return False
        gross = qty * px_raw
        fee = gross * raw_bf
        total_cost = amount  # gross * (1 + bf) == amount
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

    # 若為基準日重播：第 as_of_raw_idx 日視為當日收盤後快照，先寫入當日淨值並檢查收盤觸發狀態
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
            # 若基準日收盤即達警戒門檻（且未持股未警戒），同步更新警戒狀態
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

        # 1. 處理昨日收盤確認之次日開盤賣出（各桶出場訊號 + 槓桿寬護欄降檔）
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
                    pass  # 保本攔截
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

        # 1b. 槓桿寬護欄降檔（次日開盤零虧損轉回目標桶或落後桶）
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

        # 2. 處理昨日收盤確認之次日開盤買進（含 rvol_ma_ladder 收盤確認分批買進）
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

        # 3. 當日新資金注入（單筆或固定月投，於開盤撥入）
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

            # core_cash_mode == "buy_now"：若長抱核心群組已有持股，剛撥進核心的新資金直接於開盤買進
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

            # 4a. 進場（空手，或手上有待命現金可加碼）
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

            # 4b. 出場（持股中）
            if units[k] > 0.0 and not did_trade[k]:
                ac = avg_cost[k]
                assert ac is not None
                px_c = float(nav_list[k][d])
                if abs(leverages[k] - 1.0) <= 1e-12:
                    cost_lines[k][d] = ac
                if peak_close[k] is None:
                    peak_close[k] = px_c

                if ex_type == "trailing_stop":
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

        # 5. 收盤估值與槓桿寬護欄檢核（Stage 3）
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

    # 組合覆蓋線與副圖指標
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

    # 計算期末快照與明日觸發條件（含具體預估下單金額）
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
        # 針對槓桿桶修正 unrealized_return 以合成淨值計算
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

    # 交易排序與補算交易後總持股水位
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

    sim_res = SimulationResult(
        equity=eq_out,
        position=pos_out,
        trades=trades,
        overlay_lines=all_overlays,
        sub_indicators=all_subs,
        end_states=end_states,
        tomorrow_signals=tomorrow,
    )

    rebal_stats = {
        "stage2_sweeps": stage2_sweeps,
        "stage3_guardrail_sells": stage3_sells,
        "loss_sells": loss_sells,
        "total_injected": round(total_injected, 2),
    }
    return sim_res, {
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


def simulate_preset_replay(
    preset: PresetConfig,
    market,
    default_account: Account,
    default_costs: ViewerCosts,
    portfolio_state: PortfolioStateConfig,
    *,
    view_start_idx: int = 0,
) -> ReplayResult | None:
    """依外部 portfolio_state.toml 重播單一 Preset；不相容時回傳 None。"""
    from .viewer_engine import _compute_metrics, run_baseline_series

    if preset.kind == "tiers":
        return None
    if portfolio_state.target_presets and preset.meta.id not in portfolio_state.target_presets:
        return None
    if portfolio_state.mode == "buckets":
        preset_bnames = {b.name for b in preset.buckets}
        if not all(bs.name in preset_bnames for bs in portfolio_state.buckets):
            return None

    acc = preset.account or default_account
    cst = preset.costs or default_costs
    sim_res, extra = run_buckets_lockstep(
        preset,
        market,
        acc,
        cst,
        start_idx=0,
        portfolio_state=portfolio_state,
    )
    as_of_raw_idx = int(extra["as_of_raw_idx"])
    replay_dates = market.dates[as_of_raw_idx:]
    init_cap = float(extra["initial_total"])
    base_acc = Account(cash=init_cap if init_cap > 0.0 else acc.cash, cash_rate=acc.cash_rate)
    b_eq, b_metrics, b_exp = run_matched_baseline_series(preset, market, base_acc, cst, start_idx=as_of_raw_idx)
    b_label = f"同曝險 {b_exp:.2f}× All-in" if abs(b_exp - 1.0) > 1e-4 else "開場 All-in"
    metrics = _compute_metrics(
        replay_dates,
        sim_res.equity,
        b_eq,
        sim_res.position,
        sim_res.trades,
        init_cap if init_cap > 0.0 else acc.cash,
    )
    metrics["initial_total"] = extra["initial_total"]
    metrics["total_injected"] = extra["total_injected"]
    metrics["total_invested_with_cf"] = round(extra["initial_total"] + extra["total_injected"], 2)
    metrics["effective_leverage"] = sim_res.tomorrow_signals["effective_leverage"]

    return ReplayResult(
        as_of_date_requested=extra["as_of_date_requested"],
        as_of_date_aligned=extra["as_of_date_aligned"],
        as_of_date_shifted=extra["as_of_date_shifted"],
        as_of_index=as_of_raw_idx - int(view_start_idx),
        mode=portfolio_state.mode,
        initial_total=extra["initial_total"],
        total_injected=extra["total_injected"],
        equity=sim_res.equity,
        position=sim_res.position,
        effective_leverage=extra["effective_leverage"],
        trades=sim_res.trades,
        cashflow_events=extra["cashflow_events"],
        bucket_snapshots=extra["bucket_snapshots"],
        tomorrow_signals=sim_res.tomorrow_signals,
        metrics=metrics,
        rebalance_stats=extra["rebalance_stats"],
        baseline={
            "exposure": round(b_exp, 4),
            "label": b_label,
            "equity": [round(float(v), 2) if np.isfinite(v) else None for v in b_eq],
            "metrics": b_metrics,
        },
    )


def simulate_preset_full(
    preset: PresetConfig,
    market,
    default_account: Account,
    default_costs: ViewerCosts,
    *,
    start_idx: int = 0,
):
    """全期模擬派發：含槓桿或導流再平衡時走逐日同步引擎，其餘沿用核心並補齊明日預估金額。"""
    from .viewer_engine import simulate_preset

    acc = preset.account or default_account
    cst = preset.costs or default_costs
    if preset.kind != "tiers":
        needs_lockstep = (
            preset.rebalance.mode != "none"
            or preset.rebalance.core_cash_mode != "wait_entry"
            or any(abs(b.leverage - 1.0) > 1e-12 or abs(b.annual_drag) > 1e-12 for b in preset.buckets)
        )
        if needs_lockstep:
            sim_res, _ = run_buckets_lockstep(preset, market, acc, cst, start_idx=start_idx)
            return sim_res

    res = simulate_preset(preset, market, default_account, default_costs, start_idx=start_idx)
    if preset.kind != "tiers" and res.tomorrow_signals and "buckets" in res.tomorrow_signals:
        final_nav = float(res.equity[-1])
        last_close = float(market.close[-1])
        tm_buckets = res.tomorrow_signals["buckets"]
        if len(tm_buckets) == len(preset.buckets):
            enriched = []
            tot_cash = 0.0
            for b, tb in zip(preset.buckets, tm_buckets):
                # 估算單桶期末市值與現金（單桶精確、多桶依權重近似，若需精確多桶請用 lockstep）
                if len(preset.buckets) == 1:
                    end_mv = final_nav * float(res.position[-1])
                    end_cash = max(0.0, final_nav - end_mv)
                else:
                    est_b_eq = final_nav * float(b.weight)
                    end_mv = est_b_eq if tb.get("state") == "holding" else 0.0
                    end_cash = max(0.0, est_b_eq - end_mv)
                tot_cash += end_cash
                end_units = (end_mv / last_close) if last_close > 0.0 else 0.0
                enriched.append(
                    enrich_tomorrow_bucket(
                        tb,
                        b,
                        cash=end_cash,
                        units=end_units,
                        last_close_px=last_close,
                        total_nav=final_nav,
                        buy_fee=float(cst.buy_fee),
                    )
                )
            res.tomorrow_signals["buckets"] = enriched
            res.tomorrow_signals.setdefault("effective_leverage", round(float(res.position[-1]), 4))
            res.tomorrow_signals.setdefault("total_nav", round(final_nav, 2))
            res.tomorrow_signals.setdefault("total_cash", round(tot_cash, 2))
            res.tomorrow_signals.setdefault("total_market_value", round(max(0.0, final_nav - tot_cash), 2))
    return res
