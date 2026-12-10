"""Viewer 通用策略執行總流程、暖機期與績效計算模組。

支援三類策略：
1. tiers：直接呼叫 twbacktest 核心（build_signals + run_accounts_with_fills），逐筆與核心 100% 吻合。
2. state_machine：通用單桶狀態機積木（ma_below、drawdown_below、drawdown_rebound、rvol_ma_ladder、
   band_rebalance、hold、trailing_stop、right_shoulder_breakdown、ma_above），嚴格零前視偏差。
3. portfolio：多桶組合（純獨立池或年度現金優先再平衡），支援首次進場與出場後接回分開宣告。
"""

from __future__ import annotations

import numpy as np

from .baseline import run_baseline_fills
from .config import Account
from .kernel import cash_growth
from .viewer_bucket import _simulate_single_bucket
from .viewer_config import PresetConfig, ViewerCosts
from .viewer_tiers import _simulate_tiers
from .viewer_types import BucketEndState, DAYS_PER_YEAR, SimulationResult, TradeRecord
from .windows import Windows


def _compute_metrics(
    dates: np.ndarray,
    equity: np.ndarray,
    baseline_equity: np.ndarray,
    position: np.ndarray,
    trades: list[TradeRecord],
    cash0: float,
) -> dict:
    cash0 = float(cash0)
    final_nav = float(equity[-1])
    multiple = final_nav / cash0
    total_return = multiple - 1.0

    b_cash0 = cash0
    b_final = float(baseline_equity[-1])
    b_total_return = b_final / b_cash0 - 1.0

    cal_days = max(1, int((dates[-1] - dates[0]).astype(np.int64)))
    years = cal_days / DAYS_PER_YEAR
    cagr = (multiple ** (1.0 / years) - 1.0) if multiple > 0 else -1.0
    b_mult = b_final / b_cash0
    b_cagr = (b_mult ** (1.0 / years) - 1.0) if b_mult > 0 else -1.0

    peaks = np.maximum.accumulate(np.maximum(equity, cash0))
    mdd = float(np.max(1.0 - equity / peaks))
    b_peaks = np.maximum.accumulate(np.maximum(baseline_equity, b_cash0))
    b_mdd = float(np.max(1.0 - baseline_equity / b_peaks))

    buys = [t for t in trades if t.side == "buy"]
    sells = [t for t in trades if t.side == "sell"]
    realized = [t.trade_return for t in sells if t.trade_return is not None]
    win_rate = (sum(1 for r in realized if r > 0.0) / len(realized)) if realized else None
    flat_ratio = float(np.mean(position <= 1e-9))

    return {
        "final_nav": round(final_nav, 2),
        "multiple": round(multiple, 6),
        "total_return": round(total_return, 6),
        "cagr": round(cagr, 6),
        "excess_total_pp": round((total_return - b_total_return) * 100.0, 4),
        "excess_cagr_pp": round((cagr - b_cagr) * 100.0, 4),
        "max_drawdown": round(mdd, 6),
        "baseline_max_drawdown": round(b_mdd, 6),
        "trade_count": len(trades),
        "buy_count": len(buys),
        "sell_count": len(sells),
        "win_rate": round(win_rate, 6) if win_rate is not None else None,
        "flat_ratio": round(flat_ratio, 6),
    }


def _rule_warmup_days(rule: dict | None) -> int:
    if not rule:
        return 0
    rtype = rule.get("type")
    if rtype in ("ma_below", "ma_above"):
        return int(rule.get("days", 0))
    if rtype == "rvol_ma_ladder":
        return max(int(rule.get("ma_days", 0)), int(rule.get("vol_window", 0)) + 1)
    if rtype == "band_rebalance":
        return 0
    if rtype in ("drawdown_below", "drawdown_rebound"):
        w = int(rule.get("lookback", 0))
        if "atr_window" in rule or "atr_min_ratio" in rule:
            w = max(w, int(rule.get("atr_window", 14)) + 1)
        return w
    if rtype == "right_shoulder_breakdown":
        w = int(rule.get("ma_days", 0))
        lp = int(rule.get("lookback_peak", 60))
        if "shoulder_max_gap" in rule:
            w = max(w, lp + int(rule["shoulder_max_gap"]))
        elif "lookback_peak" in rule or "max_drawdown_from_peak" in rule:
            w = max(w, lp)
        if "vol_window" in rule or "vol_ratio_min" in rule:
            w = max(w, int(rule.get("vol_window", 20)))
        if "drop_sigma_window" in rule or "drop_sigma_min" in rule:
            w = max(w, int(rule.get("drop_sigma_window", 60)) + 1)
        return w
    return 0


def preset_warmup_days(preset: PresetConfig) -> int:
    """回傳該 Preset 所有指標完成暖機所需之交易日索引（0 表示無須暖機）。"""
    if preset.kind == "tiers":
        cfg = preset.core_config
        w = 0
        for t in cfg.tiers:
            params = t.when if isinstance(t.when, dict) else getattr(t.when, "params", {})
            for k in ("days", "lookback", "window"):
                if k in params and isinstance(params[k], int):
                    w = max(w, int(params[k]))
        return w
    w = 0
    for b in preset.buckets:
        w = max(w, _rule_warmup_days(b.entry), _rule_warmup_days(b.reentry), _rule_warmup_days(b.exit))
    return w


def run_baseline_series(
    market, account: Account, costs: ViewerCosts, *, start_idx: int = 0
) -> tuple[np.ndarray, dict]:
    """透過核心 run_baseline_fills 計算開場全倉基準淨值曲線與績效（可指定起算索引）。"""
    n = len(market.close)
    s0 = max(0, min(int(start_idx), n - 1))
    m = n - s0
    win = Windows(
        starts=np.array([s0], dtype=np.int64),
        ends=np.array([n - 1], dtype=np.int64),
        ptr=np.array([0, 1], dtype=np.int64),
        kind=np.array(["full"]),
        key=np.array([-1], dtype=np.int64),
    )
    acc, fills = run_baseline_fills(market, win, account=account, costs=costs.to_core_costs(), threads=1)
    growth = cash_growth(market.dates, account.cash_rate)
    equity = np.empty(m, dtype=np.float64)
    cash = float(account.cash)
    units = 0.0
    fi = 0
    total_fills = len(fills.day)
    for d in range(s0, n):
        if d > s0:
            cash *= float(growth[d])
        while fi < total_fills and int(fills.day[fi]) == d:
            cash = float(fills.cash_after[fi])
            units = float(fills.units_after[fi])
            fi += 1
        equity[d - s0] = cash + units * float(market.close[d])

    # 與核心終點淨值確認一致
    assert abs(equity[-1] - float(acc.nav[0, 0])) <= 1e-6

    cal_days = max(1, int((market.dates[-1] - market.dates[s0]).astype(np.int64)))
    years = cal_days / DAYS_PER_YEAR
    mult = float(equity[-1]) / float(account.cash)
    cagr = (mult ** (1.0 / years) - 1.0) if mult > 0 else -1.0
    peaks = np.maximum.accumulate(np.maximum(equity, float(account.cash)))
    mdd = float(np.max(1.0 - equity / peaks))
    metrics = {
        "final_nav": round(float(equity[-1]), 2),
        "multiple": round(mult, 6),
        "total_return": round(mult - 1.0, 6),
        "cagr": round(cagr, 6),
        "max_drawdown": round(mdd, 6),
    }
    return equity, metrics


def _simulate_portfolio(
    preset: PresetConfig,
    market,
    account: Account,
    costs: ViewerCosts,
    start_idx: int = 0,
) -> SimulationResult:
    """執行單桶狀態機或多桶組合策略。"""
    n = len(market.close)
    s0 = max(0, min(int(start_idx), n - 1))
    m = n - s0
    total_equity = np.zeros(m, dtype=np.float64)
    weighted_stock = np.zeros(m, dtype=np.float64)
    all_trades: list[TradeRecord] = []
    all_overlays: list[dict] = []
    all_subs: list[dict] = []
    all_end_states: list[BucketEndState] = []
    tomorrow_buckets: list[dict] = []

    for idx, b in enumerate(preset.buckets):
        b_cash0 = float(account.cash) * float(b.weight)
        eq, pos, trs, ovs, subs, es, tb = _simulate_single_bucket(
            b, market, b_cash0, account.cash_rate, costs, color_idx=idx, start_idx=s0
        )
        total_equity += eq
        weighted_stock += eq * pos
        all_trades.extend(trs)
        all_overlays.extend(ovs)
        all_subs.extend(subs)
        all_end_states.append(es)
        tomorrow_buckets.append(tb)

    position = np.where(total_equity > 0, weighted_stock / total_equity, 0.0)
    all_trades.sort(key=lambda t: (t.day_index, 0 if t.side == "buy" else 1, t.bucket))

    # 重新計算組合層級之交易後總持股水位
    for t in all_trades:
        t.position_after = round(float(position[t.day_index]), 6)

    tomorrow = {
        "as_of_date": str(market.dates[-1]),
        "last_close": round(float(market.close[-1]), 2),
        "current_position": round(float(position[-1]), 6),
        "buckets": tomorrow_buckets,
    }

    return SimulationResult(
        equity=total_equity,
        position=position,
        trades=all_trades,
        overlay_lines=all_overlays,
        sub_indicators=all_subs,
        end_states=all_end_states,
        tomorrow_signals=tomorrow,
    )


def simulate_preset(
    preset: PresetConfig,
    market,
    default_account: Account,
    default_costs: ViewerCosts,
    *,
    start_idx: int = 0,
) -> SimulationResult:
    """依 Preset 類型派發執行並回傳完整 SimulationResult。"""
    acc = preset.account or default_account
    cst = preset.costs or default_costs
    if preset.kind == "tiers":
        return _simulate_tiers(preset, market, acc, cst, start_idx=start_idx)
    return _simulate_portfolio(preset, market, acc, cst, start_idx=start_idx)
