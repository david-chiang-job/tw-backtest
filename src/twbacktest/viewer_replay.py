"""多桶逐日同步引擎、槓桿／導流再平衡與自訂基準日現況重播模組。

核心多桶帳本與狀態轉換已收斂至 twbacktest.multi_bucket（PortfolioSpec / run_multi_bucket），
本模組保留既有公開介面（build_leveraged_nav、leveraged_price_at、route_cash_underweight、
run_buckets_lockstep、simulate_preset_replay、simulate_preset_full）以維持 100% 向後相容。
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date

import numpy as np

from .config import Account
from .multi_bucket import (
    PortfolioSpec,
    build_leveraged_nav,
    leveraged_price_at,
    route_cash_underweight,
    run_multi_bucket,
)
from .viewer_config import (
    BucketSpec,
    PortfolioStateConfig,
    PresetConfig,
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
    baseline_1x: dict | None = None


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
    """委派給 twbacktest.multi_bucket.run_multi_bucket 執行逐日同步多桶組合。"""
    from .viewer_engine import SimulationResult

    spec = PortfolioSpec(
        buckets=preset.buckets,
        rebalance=preset.rebalance,
        account=account,
        costs=costs,
        name=preset.meta.name,
    )
    res = run_multi_bucket(spec, market, start_idx=start_idx, portfolio_state=portfolio_state)
    sim_res = SimulationResult(
        equity=res.equity,
        position=res.position,
        trades=res.trades,
        overlay_lines=res.overlay_lines,
        sub_indicators=res.sub_indicators,
        end_states=res.end_states,
        tomorrow_signals=res.tomorrow_signals,
        effective_leverage=res.effective_leverage,
    )
    return sim_res, res.extra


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
    from .viewer_engine import _compute_metrics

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
    from .viewer_engine import run_baseline_series
    b_eq, b_metrics, b_exp = run_matched_baseline_series(preset, market, base_acc, cst, start_idx=as_of_raw_idx)
    b_label = f"同曝險 {b_exp:.2f}× All-in" if abs(b_exp - 1.0) > 1e-4 else "1× 不曝險 All-in"
    b1_eq, b1_metrics = run_baseline_series(market, base_acc, cst, start_idx=as_of_raw_idx)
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
        baseline_1x={
            "exposure": 1.0,
            "label": "1× 不曝險 All-in",
            "equity": [round(float(v), 2) if np.isfinite(v) else None for v in b1_eq],
            "metrics": b1_metrics,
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
            or any(
                abs(b.leverage - 1.0) > 1e-12
                or abs(b.annual_drag) > 1e-12
                or b.exit.get("type") == "gain_graduate"
                or b.reentry_switch != "none"
                for b in preset.buckets
            )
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
