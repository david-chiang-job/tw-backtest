"""Viewer 通用策略執行核心與明日訊號條件反推模組。

支援三類策略：
1. tiers：直接呼叫 twbacktest 核心（build_signals + run_accounts_with_fills），逐筆與核心 100% 吻合。
2. state_machine：通用單桶狀態機積木（ma_below、drawdown_below、drawdown_rebound、rvol_ma_ladder、
   band_rebalance、hold、trailing_stop、right_shoulder_breakdown、ma_above），嚴格零前視偏差。
3. portfolio：多桶組合（純獨立池或年度現金優先再平衡），支援首次進場與出場後接回分開宣告。

明日條件反推依最後交易日 T 的狀態機快照，反推 T+1 觸發價位與相對昨收漲跌幅，
並明確標示「盤中觸價（可盤前預掛）」與「收盤確認＋量能門檻（次日開盤成交）」。
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from . import ta
from .baseline import run_baseline_fills
from .config import Account
from .fills import FILLS
from .grid import IndicatorCache, Strategy, tier_trigger
from .indicators import INDICATORS
from .kernel import cash_growth, run_accounts_with_fills
from .signals import build_signals
from .tiers import RESETS
from .viewer_config import BucketSpec, PresetConfig, ViewerCosts
from .windows import Windows

DAYS_PER_YEAR = 365.2425
_OVERLAY_PALETTE = [
    "#2563eb",  # 藍
    "#d97706",  # 琥珀
    "#7c3aed",  # 紫
    "#0891b2",  # 青
    "#db2777",  # 粉紅
    "#4f46e5",  # 靛
]


@dataclass
class TradeRecord:
    date: str
    day_index: int
    side: str  # "buy" | "sell"
    bucket: str
    reason: str
    price: float
    trigger: float | None
    qty: float
    fee: float
    tax: float
    trade_return: float | None
    position_after: float


@dataclass
class BucketEndState:
    bucket: str
    weight: float
    state: str  # "flat" | "armed" | "holding"
    avg_cost: float | None = None
    peak_close: float | None = None
    trailing_active: bool = False
    trough_close: float | None = None
    has_exited_once: bool = False
    pending_next_open_side: str | None = None  # "buy" | "sell" | None
    pending_next_open_reason: str | None = None
    ladder_filled: tuple[bool, ...] = ()
    pending_next_open_amount: float | None = None
    bucket_equity_weight: float | None = None
    signal_entry_price: float | None = None
    signal_anchor_status: str | None = None


@dataclass
class SimulationResult:
    equity: np.ndarray
    position: np.ndarray
    trades: list[TradeRecord]
    overlay_lines: list[dict]
    sub_indicators: list[dict]
    end_states: list[BucketEndState]
    tomorrow_signals: dict
    effective_leverage: np.ndarray | None = None


def _touch_bounds(open_, high, low, close, band=(0.10, 0.90)):
    lo, hi = float(band[0]), float(band[1])
    rng = high - low
    lower = np.minimum(np.minimum(open_, close), low + lo * rng)
    upper = np.maximum(np.maximum(open_, close), low + hi * rng)
    return lower, upper


def _rolling_high_prev(close: np.ndarray, lookback: int) -> np.ndarray:
    """第 d 天取 close[d-lookback..d-1] 的最高價（不含當天）；d < lookback 為 NaN。"""
    n = len(close)
    out = np.full(n, np.nan, dtype=np.float64)
    if n <= lookback:
        return out
    for d in range(lookback, n):
        out[d] = float(np.max(close[d - lookback : d]))
    return out


def _sma_prev(close: np.ndarray, days: int) -> np.ndarray:
    """第 d 天取 close[d-days..d-1] 的均線（不含當天）；d < days 為 NaN。"""
    return INDICATORS.get("ma_deviation").base(close, days=days)


def _vol_median_prev(vol: np.ndarray, window: int) -> np.ndarray:
    """第 d 天取 vol[d-window..d-1] 的中位數（不含當天）；d < window 為 NaN。"""
    n = len(vol)
    out = np.full(n, np.nan, dtype=np.float64)
    if n <= window:
        return out
    for d in range(window, n):
        out[d] = float(np.median(vol[d - window : d]))
    return out


def _ret_std_prev(close: np.ndarray, window: int) -> np.ndarray:
    """第 d 天取前 window 個日報酬率的標準差（截至 d-1 收盤，不含當天）。"""
    n = len(close)
    out = np.full(n, np.nan, dtype=np.float64)
    if n <= window + 1:
        return out
    rets = np.empty(n, dtype=np.float64)
    rets[0] = np.nan
    rets[1:] = close[1:] / close[:-1] - 1.0
    for d in range(window + 1, n):
        out[d] = float(np.std(rets[d - window : d], ddof=1))
    return out


def _right_shoulder_mask(
    close: np.ndarray,
    ma: np.ndarray,
    lookback_hi: int = 60,
    min_gap: int = 8,
    max_gap: int = 45,
    rebound_min: float = 0.015,
) -> np.ndarray:
    """兩段式右肩破底結構遮罩（嚴格零前視，只使用 <= t 收盤資料）。"""
    n = len(close)
    out = np.zeros(n, dtype=bool)
    valid_ma = np.isfinite(ma)
    for t in range(lookback_hi + max_gap, n):
        if not valid_ma[t] or close[t] >= ma[t]:
            continue
        s0 = t - max_gap
        s1 = t - min_gap
        seg_c = close[s0 : s1 + 1]
        seg_below = valid_ma[s0 : s1 + 1] & (seg_c < ma[s0 : s1 + 1])
        if not np.any(seg_below):
            continue
        masked_c = np.where(seg_below, seg_c, np.inf)
        i_low = s0 + int(np.argmin(masked_c))
        l1 = float(close[i_low])
        if close[t] >= l1 or i_low + 2 > t:
            continue
        reb = close[i_low + 1 : t]
        h2 = float(np.max(reb))
        if not ((h2 >= l1 * (1.0 + rebound_min)) or bool(np.any(reb > ma[i_low + 1 : t]))):
            continue
        p0 = max(0, i_low - lookback_hi)
        h1 = float(np.max(close[p0 : i_low + 1]))
        if h2 <= h1:
            out[t] = True
    return out


def _tomorrow_right_shoulder_low(
    close: np.ndarray,
    ma: np.ndarray,
    lookback_hi: int = 60,
    min_gap: int = 8,
    max_gap: int = 45,
    rebound_min: float = 0.015,
) -> float | None:
    """檢查明日（索引 t = len(close)）是否已具備有效右肩前低結構；若有則回傳須跌破之前低 L1。"""
    t = len(close)
    if t < lookback_hi + max_gap:
        return None
    valid_ma = np.isfinite(ma)
    s0 = t - max_gap
    s1 = t - min_gap
    seg_c = close[s0 : s1 + 1]
    seg_below = valid_ma[s0 : s1 + 1] & (seg_c < ma[s0 : s1 + 1])
    if not np.any(seg_below):
        return None
    masked_c = np.where(seg_below, seg_c, np.inf)
    i_low = s0 + int(np.argmin(masked_c))
    if i_low + 2 > t:
        return None
    l1 = float(close[i_low])
    reb = close[i_low + 1 : t]
    h2 = float(np.max(reb))
    if not ((h2 >= l1 * (1.0 + rebound_min)) or bool(np.any(reb > ma[i_low + 1 : t]))):
        return None
    p0 = max(0, i_low - lookback_hi)
    h1 = float(np.max(close[p0 : i_low + 1]))
    if h2 > h1:
        return None
    return l1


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


def _simulate_tiers(
    preset: PresetConfig,
    market,
    account: Account,
    costs: ViewerCosts,
    start_idx: int = 0,
) -> SimulationResult:
    """以 tw-backtest 核心執行 [[tiers]] 策略，並反推明日觸發價位。"""
    cfg = preset.core_config
    strat = Strategy(cfg, {})
    n = len(market.close)
    cache = IndicatorCache(market.close)
    sig = build_signals([strat], market, cache=cache)

    s0 = max(0, min(int(start_idx), n - 1))
    win = Windows(
        starts=np.array([s0], dtype=np.int64),
        ends=np.array([n - 1], dtype=np.int64),
        ptr=np.array([0, 1], dtype=np.int64),
        kind=np.array(["full"]),
        key=np.array([-1], dtype=np.int64),
    )
    acc, fills = run_accounts_with_fills(
        sig, market, win.starts, win.ends, win.ptr,
        account=account, costs=costs.to_core_costs(), threads=1,
    )

    # 依核心成交紀錄重建逐日淨值、持股水位、待命狀態與平均成本
    growth = cash_growth(market.dates, account.cash_rate)
    equity = np.empty(n, dtype=np.float64)
    position = np.empty(n, dtype=np.float64)
    cash = float(account.cash)
    units = 0.0
    cost_basis = 0.0
    fi = 0
    total_fills = len(fills.day)
    trades: list[TradeRecord] = []

    k_count = len(cfg.tiers)
    armed = [True] * k_count
    tier_triggers = [tier_trigger(t, cache) for t in cfg.tiers]
    lag = 1 if cfg.fill.model == "close_next_open" else 0

    for d in range(s0, n):
        if d > s0:
            cash *= float(growth[d])
        while fi < total_fills and int(fills.day[fi]) == d:
            t_idx = int(fills.tier[fi])
            qty = float(fills.qty[fi])
            price = float(fills.price[fi])
            fee = float(fills.fee[fi])
            tax = float(fills.tax[fi])
            cash = float(fills.cash_after[fi])
            new_units = float(fills.units_after[fi])
            side = "buy" if qty > 0 else "sell"
            trade_ret = None
            if qty > 0:
                cost_basis += qty * price + fee
            else:
                sold = -qty
                avg_c = (cost_basis / units) if units > 0 else price
                proceeds = sold * price - fee - tax
                trade_ret = (proceeds / (sold * avg_c) - 1.0) if avg_c > 0 else None
                cost_basis = max(0.0, cost_basis - sold * avg_c)
            units = new_units
            armed[t_idx] = False
            trig_d = d - lag
            trig_v = float(tier_triggers[t_idx][trig_d]) if 0 <= trig_d < n and np.isfinite(tier_triggers[t_idx][trig_d]) else None
            nav_now = cash + units * price
            pos_after = (units * price / nav_now) if nav_now > 0 else 0.0
            trades.append(
                TradeRecord(
                    date=str(market.dates[d]),
                    day_index=d,
                    side=side,
                    bucket=cfg.tiers[t_idx].name,
                    reason=f"檔位 {cfg.tiers[t_idx].name}",
                    price=round(price, 4),
                    trigger=round(trig_v, 4) if trig_v is not None else None,
                    qty=round(qty, 4),
                    fee=round(fee, 2),
                    tax=round(tax, 2),
                    trade_return=round(trade_ret, 6) if trade_ret is not None else None,
                    position_after=round(pos_after, 6),
                )
            )
            fi += 1
        for j in range(k_count):
            if not armed[j] and bool(sig.rearm[0, d, j]):
                armed[j] = True
        eq = cash + units * float(market.close[d])
        equity[d] = eq
        position[d] = (units * float(market.close[d]) / eq) if eq > 0 else 0.0

    assert abs(equity[-1] - float(acc.nav[0, 0])) <= 1e-6

    # Overlay lines：每個檔位的觸發價序列
    overlay_lines = []
    for j, t in enumerate(cfg.tiers):
        color = "#dc2626" if t.side == 1 else "#16a34a"
        overlay_lines.append({
            "id": f"tier_{j}",
            "name": f"{t.name} 觸發價",
            "style": "dashed",
            "color": color,
            "values": [round(float(v), 2) if np.isfinite(v) else None for v in tier_triggers[j]],
        })

    # 明日觸發反推：將 close 往後延 1 天虛擬點，算各檔位 T+1 的觸發價
    ext_close = np.append(market.close, float(market.close[-1]))
    ext_cache = IndicatorCache(ext_close)
    last_close = float(market.close[-1])
    last_date = str(market.dates[-1])
    avg_cost = (cost_basis / units) if units > 0 else None
    cur_pos = float(position[-1])
    conditions = []

    for j, t in enumerate(cfg.tiers):
        if not armed[j]:
            conditions.append({
                "action": "hold",
                "label": f"{t.name}（等待重置 {t.reset}）",
                "execution_mode": "none",
                "execution_label": "尚未待命",
                "trigger_price": None,
                "pct_from_close": None,
                "volume_note": None,
                "summary": f"檔位「{t.name}」已成交，等待 {t.reset} 重置後才重新待命。",
            })
            continue

        # 目標倉位檢查
        if t.side == 1 and cur_pos >= t.target_stock - 1e-4:
            continue
        if t.side == -1 and cur_pos <= t.target_stock + 1e-4:
            continue

        action = "buy" if t.side == 1 else "sell"
        side_zh = "買進" if t.side == 1 else "賣出"

        if cfg.fill.model == "close_next_open":
            # 先檢查今日 T 收盤是否已觸發明日開盤
            today_trig = float(tier_triggers[j][-1]) if np.isfinite(tier_triggers[j][-1]) else np.nan
            already_hit = (
                np.isfinite(today_trig)
                and ((t.side == 1 and last_close <= today_trig) or (t.side == -1 and last_close >= today_trig))
            )
            if already_hit:
                conditions.append({
                    "action": action,
                    "label": f"{t.name}（目標持股 {t.target_stock * 100:.0f}%）",
                    "execution_mode": "next_open_confirmed",
                    "execution_label": "已確認・明日開盤成交",
                    "trigger_price": round(today_trig, 2),
                    "pct_from_close": 0.0,
                    "volume_note": None,
                    "summary": f"最新收盤已越過門檻 {today_trig:,.2f}，明日開盤執行{side_zh}至 {t.target_stock * 100:.0f}%。",
                })
                continue

        next_trig = float(tier_trigger(t, ext_cache)[-1])
        if not np.isfinite(next_trig):
            continue
        pct = next_trig / last_close - 1.0
        if cfg.fill.model == "touch":
            exec_mode = "intraday_touch"
            exec_label = "盤中觸價（可盤前預掛）"
            cmp_zh = "跌至" if t.side == 1 else "漲至"
            summary = f"明日盤中{cmp_zh} {next_trig:,.2f}（{pct * 100:+.2f}%）觸發{side_zh}至 {t.target_stock * 100:.0f}%。"
        else:
            exec_mode = "close_confirm"
            exec_label = "收盤確認（次日開盤成交）"
            cmp_zh = "收盤 ≤" if t.side == 1 else "收盤 ≥"
            summary = f"明日{cmp_zh} {next_trig:,.2f}（{pct * 100:+.2f}%）確認，次日開盤{side_zh}至 {t.target_stock * 100:.0f}%。"

        conditions.append({
            "action": action,
            "label": f"{t.name}（目標持股 {t.target_stock * 100:.0f}%）",
            "execution_mode": exec_mode,
            "execution_label": exec_label,
            "trigger_price": round(next_trig, 2),
            "pct_from_close": round(pct, 6),
            "volume_note": None,
            "summary": summary,
        })

    state_str = "holding" if cur_pos > 1e-4 else "flat"
    end_state = BucketEndState(
        bucket=preset.meta.name,
        weight=1.0,
        state=state_str,
        avg_cost=avg_cost,
    )
    tomorrow = {
        "as_of_date": last_date,
        "last_close": round(last_close, 2),
        "current_position": round(cur_pos, 6),
        "buckets": [
            {
                "bucket": preset.meta.name,
                "weight": 1.0,
                "state": state_str,
                "state_label": "持股中" if state_str == "holding" else "空手",
                "avg_cost": round(avg_cost, 2) if avg_cost is not None else None,
                "unrealized_return": round(last_close / avg_cost - 1.0, 6) if avg_cost else None,
                "conditions": conditions,
            }
        ],
    }

    if s0 > 0:
        equity = equity[s0:]
        position = position[s0:]
        for tr in trades:
            tr.day_index -= s0
        for ov in overlay_lines:
            ov["values"] = ov["values"][s0:]
    return SimulationResult(
        equity=equity,
        position=position,
        trades=trades,
        overlay_lines=overlay_lines,
        sub_indicators=[],
        end_states=[end_state],
        tomorrow_signals=tomorrow,
    )


def _precompute_bucket_series(bucket: BucketSpec, market) -> dict:
    """預先計算單桶所需之嚴格因果指標序列（所有序列第 d 天僅用 0..d-1 或 0..d 收盤）。"""
    close = market.close
    open_ = market.open
    high = market.high
    low = market.low
    n = len(close)
    series: dict = {}

    for tag, rule in (("entry", bucket.entry), ("reentry", bucket.reentry)):
        if rule is None:
            continue
        rtype = rule["type"]
        if rtype == "ma_below":
            ma = _sma_prev(close, int(rule["days"]))
            series[f"{tag}_ma"] = ma
            series[f"{tag}_trig"] = ma * (1.0 + float(rule["threshold"]))
        elif rtype == "drawdown_below":
            rh = _rolling_high_prev(close, int(rule["lookback"]))
            series[f"{tag}_rh"] = rh
            series[f"{tag}_trig"] = rh * (1.0 + float(rule["drawdown"]))
        elif rtype == "drawdown_rebound":
            rh = _rolling_high_prev(close, int(rule["lookback"]))
            series[f"{tag}_rh"] = rh
            series[f"{tag}_arm_trig"] = rh * (1.0 + float(rule["drawdown"]))
            if "atr_window" in rule or "atr_min_ratio" in rule:
                aw = int(rule.get("atr_window", 14))
                atr_arr = ta.atr(high, low, close, aw)
                atr_ratio = np.full(n, np.nan, dtype=np.float64)
                atr_ratio[1:] = atr_arr[:-1] / close[:-1]
                series[f"{tag}_atr_ratio_prev"] = atr_ratio
        elif rtype == "rvol_ma_ladder":
            ma = _sma_prev(close, int(rule["ma_days"]))
            rvol = _ret_std_prev(close, int(rule["vol_window"]))
            rungs = rule["rungs"]
            rung_trigs = np.full((len(rungs), n), np.nan, dtype=np.float64)
            for ri, rg in enumerate(rungs):
                t_arr = ma * (1.0 + float(rg["k_sigma"]) * rvol)
                rung_trigs[ri] = np.where(np.isfinite(t_arr) & (t_arr > 0.0), t_arr, np.nan)
            series[f"{tag}_ma"] = ma
            series[f"{tag}_rvol"] = rvol
            series[f"{tag}_rung_trigs"] = rung_trigs

    ex = bucket.exit
    ex_type = ex["type"]
    if ex_type == "ma_above":
        ma = _sma_prev(close, int(ex["days"]))
        series["exit_ma"] = ma
        series["exit_trig"] = ma * (1.0 + float(ex["threshold"]))
    elif ex_type == "right_shoulder_breakdown":
        ma_days = int(ex["ma_days"])
        series["exit_ma_close"] = ta.sma(close, ma_days)  # 截至當天 d 收盤之均線
        if "lookback_peak" in ex:
            lp = int(ex["lookback_peak"])
            # 截至當天 d 收盤近 lp 日高點
            rh_close = np.full(n, np.nan, dtype=np.float64)
            for d in range(n):
                rh_close[d] = float(np.max(close[max(0, d - lp + 1) : d + 1]))
            series["exit_peak_close"] = rh_close
        if "max_drawdown_from_peak" in ex:
            lp = int(ex.get("lookback_peak", 60))
            series["exit_dd_close"] = ta.rolling_drawdown(close, lp)
        if "shoulder_min_gap" in ex:
            series["exit_shoulder_mask"] = _right_shoulder_mask(
                close,
                series["exit_ma_close"],
                lookback_hi=int(ex.get("lookback_peak", 60)),
                min_gap=int(ex["shoulder_min_gap"]),
                max_gap=int(ex["shoulder_max_gap"]),
                rebound_min=float(ex.get("shoulder_rebound_min", 0.015)),
            )
        if ("vol_window" in ex or "vol_ratio_min" in ex) and market.turnover is not None:
            vw = int(ex.get("vol_window", 20))
            vmed = _vol_median_prev(market.turnover, vw)
            vrat = np.full(n, np.nan, dtype=np.float64)
            valid = np.isfinite(vmed) & (vmed > 0)
            vrat[valid] = market.turnover[valid] / vmed[valid]
            series["exit_vol_ratio"] = vrat
        if "drop_sigma_window" in ex or "drop_sigma_min" in ex:
            sw = int(ex.get("drop_sigma_window", 60))
            std_prev = _ret_std_prev(close, sw)
            daily_ret = np.full(n, np.nan, dtype=np.float64)
            daily_ret[1:] = close[1:] / close[:-1] - 1.0
            drop_z = np.full(n, np.nan, dtype=np.float64)
            valid = np.isfinite(std_prev) & (std_prev > 0) & np.isfinite(daily_ret)
            drop_z[valid] = -daily_ret[valid] / std_prev[valid]
            series["exit_drop_sigma"] = drop_z
            series["exit_ret_std_prev"] = std_prev

    return series


def _simulate_single_bucket(
    bucket: BucketSpec,
    market,
    cash0: float,
    cash_rate: float,
    costs: ViewerCosts,
    color_idx: int = 0,
    start_idx: int = 0,
) -> tuple[np.ndarray, np.ndarray, list[TradeRecord], list[dict], list[dict], BucketEndState, dict]:
    """模擬單一通用狀態機桶並反推明日條件。"""
    n = len(market.close)
    open_ = market.open
    high = market.high
    low = market.low
    close = market.close
    dates = market.dates
    growth = cash_growth(dates, cash_rate)

    bf = float(costs.buy_fee) + float(costs.slippage)
    sf_tax = float(costs.sell_fee) + float(costs.sell_tax) + float(costs.slippage)
    raw_bf = float(costs.buy_fee)
    raw_sf = float(costs.sell_fee)
    raw_tax = float(costs.sell_tax)
    slip = float(costs.slippage)

    series = _precompute_bucket_series(bucket, market)
    equity = np.empty(n, dtype=np.float64)
    position = np.empty(n, dtype=np.float64)
    trades: list[TradeRecord] = []

    # 動態覆蓋線（追蹤每日有效進出場門檻）
    buy_line = np.full(n, np.nan, dtype=np.float64)
    sell_line = np.full(n, np.nan, dtype=np.float64)
    cost_line = np.full(n, np.nan, dtype=np.float64)

    cash = float(cash0)
    units = 0.0
    avg_cost: float | None = None
    peak_close: float | None = None
    trailing_active = False
    armed_rebound = False
    trough_close: float | None = None
    has_exited_once = False
    pending_buy = False
    pending_buy_reason = ""
    pending_sell = False
    pending_sell_reason = ""
    pending_buy_rungs: list[int] = []
    pending_rebal_side: str | None = None
    pending_rebal_amt = 0.0
    ladder_filled: list[bool] = (
        [False] * len(bucket.entry["rungs"]) if bucket.entry["type"] == "rvol_ma_ladder" else []
    )
    band_check_mask = np.zeros(n, dtype=bool)
    if bucket.entry["type"] == "band_rebalance":
        sched = bucket.entry.get("check_schedule", "month_start")
        if sched == "daily":
            band_check_mask[:] = True
        elif sched == "month_start":
            months = [str(dt)[:7] for dt in dates]
            for i in range(1, n):
                if months[i] != months[i - 1]:
                    band_check_mask[i] = True

    ex = bucket.exit
    ex_type = ex["type"]
    ex_min_profit = float(ex.get("min_profit", 0.0)) if "min_profit" in ex else None

    s0 = max(0, min(int(start_idx), n - 1))
    for d in range(s0, n):
        if d > s0:
            cash *= float(growth[d])

        o = float(open_[d])
        h = float(high[d])
        lo_p = float(low[d])
        c = float(close[d])

        # 決定目前適用哪一組進場規則（首次 vs. 出場後接回）
        active_tag = "reentry" if (has_exited_once and bucket.reentry is not None) else "entry"
        ent = bucket.reentry if active_tag == "reentry" else bucket.entry
        ent_type = ent["type"]
        ent_fill = ent.get("fill", "touch")
        raw_ent_band = ent.get("band", (0.10, 0.90))
        ent_band = tuple(raw_ent_band) if isinstance(raw_ent_band, (list, tuple)) else (0.10, 0.90)
        lower_ent, upper_ent = _touch_bounds(o, h, lo_p, c, ent_band)

        # 1. 處理昨日收盤已確認之次日開盤單
        did_trade_today = False
        if pending_sell and units > 0:
            exec_p = o * (1.0 - slip)
            gross = units * exec_p
            fee = gross * raw_sf
            tax = gross * raw_tax
            proceeds = gross - fee - tax
            trade_ret = (proceeds / (units * avg_cost) - 1.0) if (avg_cost and avg_cost > 0) else None
            pending_sell = False
            reason_now = pending_sell_reason
            pending_sell_reason = ""
            if ex_min_profit is not None and trade_ret is not None and trade_ret < ex_min_profit - 1e-12:
                pass  # 次日開盤未達最低獲利／保本門檻，取消本次賣出
            else:
                sold_q = units
                cash += proceeds
                units = 0.0
                trades.append(
                    TradeRecord(
                        date=str(dates[d]),
                        day_index=d,
                        side="sell",
                        bucket=bucket.name,
                        reason=reason_now,
                        price=round(exec_p, 4),
                        trigger=round(o, 4),
                        qty=round(-sold_q, 4),
                        fee=round(fee, 2),
                        tax=round(tax, 2),
                        trade_return=round(trade_ret, 6) if trade_ret is not None else None,
                        position_after=0.0,
                    )
                )
                avg_cost = None
                peak_close = None
                trailing_active = False
                armed_rebound = False
                trough_close = None
                has_exited_once = True
                if ladder_filled:
                    ladder_filled = [False] * len(ladder_filled)
                did_trade_today = True

        elif pending_rebal_side is not None:
            r_side = pending_rebal_side
            r_amt = pending_rebal_amt
            pending_rebal_side = None
            pending_rebal_amt = 0.0
            r_mp = float(ent.get("min_profit", 0.0))
            if r_side == "buy" and cash > 1.0 and r_amt > 1.0:
                spend = min(cash, r_amt)
                exec_p = o * (1.0 + slip)
                q = math.floor(spend / (o * (1.0 + bf)))
                if q > 0:
                    gross = q * o
                    fee = gross * raw_bf
                    total_cost = gross + fee + gross * slip
                    old_cost_tot = units * (avg_cost or 0.0)
                    cash -= total_cost
                    units += float(q)
                    avg_cost = (old_cost_tot + total_cost) / units
                    peak_close = max(peak_close, c) if peak_close is not None else c
                    nav_now = cash + units * o
                    trades.append(
                        TradeRecord(
                            date=str(dates[d]),
                            day_index=d,
                            side="buy",
                            bucket=bucket.name,
                            reason="區間再平衡加碼",
                            price=round(exec_p, 4),
                            trigger=round(o, 4),
                            qty=round(float(q), 4),
                            fee=round(fee, 2),
                            tax=0.0,
                            trade_return=None,
                            position_after=round((units * o / nav_now) if nav_now > 0 else 1.0, 6),
                        )
                    )
                    did_trade_today = True
            elif r_side == "sell" and units > 0.0 and r_amt > 1.0:
                exec_p = o * (1.0 - slip)
                net_op = exec_p * (1.0 - raw_sf - raw_tax)
                if avg_cost is None or net_op >= avg_cost * (1.0 + r_mp) - 1e-12:
                    q_sell = min(units, float(math.floor(r_amt / o))) if o > 0 else 0.0
                    if q_sell > 0.0:
                        gross = q_sell * exec_p
                        fee = gross * raw_sf
                        tax = gross * raw_tax
                        proceeds = gross - fee - tax
                        trade_ret = (proceeds / (q_sell * avg_cost) - 1.0) if (avg_cost and avg_cost > 0) else None
                        if trade_ret is None or trade_ret >= r_mp - 1e-12:
                            cash += proceeds
                            units -= q_sell
                            if units <= 1e-12:
                                units = 0.0
                                avg_cost = None
                                peak_close = None
                            nav_now = cash + units * o
                            trades.append(
                                TradeRecord(
                                    date=str(dates[d]),
                                    day_index=d,
                                    side="sell",
                                    bucket=bucket.name,
                                    reason="區間再平衡減碼",
                                    price=round(exec_p, 4),
                                    trigger=round(o, 4),
                                    qty=round(-q_sell, 4),
                                    fee=round(fee, 2),
                                    tax=round(tax, 2),
                                    trade_return=round(trade_ret, 6) if trade_ret is not None else None,
                                    position_after=round((units * o / nav_now) if nav_now > 0 else 0.0, 6),
                                )
                            )
                            did_trade_today = True

        elif pending_buy_rungs and cash > 1.0:
            rungs = ent["rungs"]
            rem_frac = sum(float(rg["fraction"]) for ri, rg in enumerate(rungs) if not ladder_filled[ri])
            hit_rungs = [ri for ri in pending_buy_rungs if not ladder_filled[ri]]
            pending_buy_rungs = []
            if hit_rungs and rem_frac > 0.0:
                hit_frac = sum(float(rungs[ri]["fraction"]) for ri in hit_rungs)
                spend = cash * min(1.0, hit_frac / rem_frac)
                exec_p = o * (1.0 + slip)
                q = math.floor(spend / (o * (1.0 + bf)))
                if q > 0:
                    gross = q * o
                    fee = gross * raw_bf
                    total_cost = gross + fee + gross * slip
                    old_cost_tot = units * (avg_cost or 0.0)
                    cash -= total_cost
                    units += float(q)
                    avg_cost = (old_cost_tot + total_cost) / units
                    peak_close = max(peak_close, c) if peak_close is not None else c
                    for ri in hit_rungs:
                        ladder_filled[ri] = True
                    nav_now = cash + units * o
                    trades.append(
                        TradeRecord(
                            date=str(dates[d]),
                            day_index=d,
                            side="buy",
                            bucket=bucket.name,
                            reason=f"rvol_ma_ladder 第 {','.join(str(ri + 1) for ri in hit_rungs)} 段收盤確認買進",
                            price=round(exec_p, 4),
                            trigger=round(o, 4),
                            qty=round(float(q), 4),
                            fee=round(fee, 2),
                            tax=0.0,
                            trade_return=None,
                            position_after=round((units * o / nav_now) if nav_now > 0 else 1.0, 6),
                        )
                    )
                    did_trade_today = True

        elif pending_buy and units == 0.0:
            exec_p = o * (1.0 + slip)
            q = math.floor(cash / (o * (1.0 + bf)))
            if q > 0:
                gross = q * o
                fee = gross * raw_bf
                slip_cost = gross * slip
                total_cost = gross + fee + slip_cost
                cash -= total_cost
                units = float(q)
                avg_cost = total_cost / units
                peak_close = c
                trailing_active = False
                armed_rebound = False
                trough_close = None
                nav_now = cash + units * o
                trades.append(
                    TradeRecord(
                        date=str(dates[d]),
                        day_index=d,
                        side="buy",
                        bucket=bucket.name,
                        reason=pending_buy_reason,
                        price=round(exec_p, 4),
                        trigger=round(o, 4),
                        qty=round(units, 4),
                        fee=round(fee, 2),
                        tax=0.0,
                        trade_return=None,
                        position_after=round((units * o / nav_now) if nav_now > 0 else 1.0, 6),
                    )
                )
                did_trade_today = True
            pending_buy = False
            pending_buy_reason = ""

        # 2a. band_rebalance 開場立即依目標權重建倉
        if ent_type == "band_rebalance" and d == s0 and units == 0.0 and cash > 1.0 and not did_trade_today:
            w_tgt = float(ent["target_equity_weight"])
            spend = cash * w_tgt
            exec_p = o * (1.0 + slip)
            q = math.floor(spend / (o * (1.0 + bf)))
            if q > 0:
                gross = q * o
                fee = gross * raw_bf
                total_cost = gross + fee + gross * slip
                cash -= total_cost
                units = float(q)
                avg_cost = total_cost / units
                peak_close = c
                nav_now = cash + units * o
                trades.append(
                    TradeRecord(
                        date=str(dates[d]),
                        day_index=d,
                        side="buy",
                        bucket=bucket.name,
                        reason="區間再平衡初始建倉",
                        price=round(exec_p, 4),
                        trigger=round(o, 4),
                        qty=round(units, 4),
                        fee=round(fee, 2),
                        tax=0.0,
                        trade_return=None,
                        position_after=round((units * o / nav_now) if nav_now > 0 else w_tgt, 6),
                    )
                )
                did_trade_today = True

        # 2b. rvol_ma_ladder 多段階梯進場（允許已進第 1 段後繼續掛第 2 段）
        if ent_type == "rvol_ma_ladder" and cash > 1.0 and not did_trade_today:
            rungs = ent["rungs"]
            if len(ladder_filled) != len(rungs):
                ladder_filled = [False] * len(rungs)
            rung_trigs = series[f"{active_tag}_rung_trigs"]
            # 繪圖買進線取最淺之尚未成交階梯
            for ri in range(len(rungs)):
                if not ladder_filled[ri]:
                    tv = float(rung_trigs[ri, d])
                    if np.isfinite(tv):
                        buy_line[d] = tv
                    break
            for ri, rg in enumerate(rungs):
                if ladder_filled[ri] or cash <= 1.0:
                    continue
                trig = float(rung_trigs[ri, d])
                if not np.isfinite(trig) or trig <= 0.0:
                    continue
                if ent_fill == "touch":
                    if lower_ent <= trig:
                        rem_frac = sum(float(r["fraction"]) for j, r in enumerate(rungs) if not ladder_filled[j])
                        spend = cash * min(1.0, float(rg["fraction"]) / rem_frac) if rem_frac > 0.0 else cash
                        fill_p = o if o <= trig else trig
                        exec_p = fill_p * (1.0 + slip)
                        q = math.floor(spend / (fill_p * (1.0 + bf)))
                        if q > 0:
                            gross = q * fill_p
                            fee = gross * raw_bf
                            total_cost = gross + fee + gross * slip
                            old_cost_tot = units * (avg_cost or 0.0)
                            cash -= total_cost
                            units += float(q)
                            avg_cost = (old_cost_tot + total_cost) / units
                            peak_close = max(peak_close, c) if peak_close is not None else c
                            trailing_active = False
                            ladder_filled[ri] = True
                            nav_now = cash + units * fill_p
                            trades.append(
                                TradeRecord(
                                    date=str(dates[d]),
                                    day_index=d,
                                    side="buy",
                                    bucket=bucket.name,
                                    reason=f"rvol_ma_ladder 第 {ri + 1} 段觸價買進",
                                    price=round(exec_p, 4),
                                    trigger=round(trig, 4),
                                    qty=round(float(q), 4),
                                    fee=round(fee, 2),
                                    tax=0.0,
                                    trade_return=None,
                                    position_after=round((units * fill_p / nav_now) if nav_now > 0 else 1.0, 6),
                                )
                            )
                            did_trade_today = True
                else:
                    if c <= trig and ri not in pending_buy_rungs:
                        pending_buy_rungs.append(ri)

        # 2. 空手狀態：檢查進場規則
        if units == 0.0 and not did_trade_today and ent_type not in ("rvol_ma_ladder", "band_rebalance"):
            if ent_type in ("ma_below", "drawdown_below"):
                trig = float(series[f"{active_tag}_trig"][d])
                if np.isfinite(trig):
                    buy_line[d] = trig
                    if ent_fill == "touch":
                        if lower_ent <= trig:
                            fill_p = o if o <= trig else trig
                            exec_p = fill_p * (1.0 + slip)
                            q = math.floor(cash / (fill_p * (1.0 + bf)))
                            if q > 0:
                                gross = q * fill_p
                                fee = gross * raw_bf
                                total_cost = gross + fee + gross * slip
                                cash -= total_cost
                                units = float(q)
                                avg_cost = total_cost / units
                                peak_close = c
                                trailing_active = False
                                nav_now = cash + units * fill_p
                                trades.append(
                                    TradeRecord(
                                        date=str(dates[d]),
                                        day_index=d,
                                        side="buy",
                                        bucket=bucket.name,
                                        reason=f"{ent_type} 觸價買進",
                                        price=round(exec_p, 4),
                                        trigger=round(trig, 4),
                                        qty=round(units, 4),
                                        fee=round(fee, 2),
                                        tax=0.0,
                                        trade_return=None,
                                        position_after=round((units * fill_p / nav_now) if nav_now > 0 else 1.0, 6),
                                    )
                                )
                                did_trade_today = True
                    else:  # close_next_open
                        if c <= trig:
                            pending_buy = True
                            pending_buy_reason = f"{ent_type} 收盤確認買進"

            elif ent_type == "drawdown_rebound":
                arm_trig = float(series[f"{active_tag}_arm_trig"][d])
                rb = float(ent["rebound"])
                atr_ok = True
                if f"{active_tag}_atr_ratio_prev" in series:
                    av = float(series[f"{active_tag}_atr_ratio_prev"][d])
                    atr_ok = np.isfinite(av) and av >= float(ent.get("atr_min_ratio", 0.0))

                if not armed_rebound:
                    if np.isfinite(arm_trig):
                        buy_line[d] = arm_trig
                        if c <= arm_trig:
                            armed_rebound = True
                            trough_close = c
                else:
                    assert trough_close is not None
                    reb_trig = trough_close * (1.0 + rb)
                    buy_line[d] = reb_trig
                    if ent_fill == "touch":
                        if atr_ok and upper_ent >= reb_trig:
                            fill_p = o if o >= reb_trig else reb_trig
                            exec_p = fill_p * (1.0 + slip)
                            q = math.floor(cash / (fill_p * (1.0 + bf)))
                            if q > 0:
                                gross = q * fill_p
                                fee = gross * raw_bf
                                total_cost = gross + fee + gross * slip
                                cash -= total_cost
                                units = float(q)
                                avg_cost = total_cost / units
                                peak_close = c
                                trailing_active = False
                                armed_rebound = False
                                trough_close = None
                                nav_now = cash + units * fill_p
                                trades.append(
                                    TradeRecord(
                                        date=str(dates[d]),
                                        day_index=d,
                                        side="buy",
                                        bucket=bucket.name,
                                        reason="右側反彈觸價買進",
                                        price=round(exec_p, 4),
                                        trigger=round(reb_trig, 4),
                                        qty=round(units, 4),
                                        fee=round(fee, 2),
                                        tax=0.0,
                                        trade_return=None,
                                        position_after=round((units * fill_p / nav_now) if nav_now > 0 else 1.0, 6),
                                    )
                                )
                                did_trade_today = True
                        if units == 0.0 and c < trough_close:
                            trough_close = c
                    else:  # close_next_open
                        if atr_ok and c >= reb_trig:
                            pending_buy = True
                            pending_buy_reason = "右側反彈收盤確認買進"
                        elif c < trough_close:
                            trough_close = c

        # 3. 持股狀態：檢查出場規則
        elif units > 0.0 and not did_trade_today:
            assert avg_cost is not None
            cost_line[d] = avg_cost
            if peak_close is None:
                peak_close = c

            if ex_type == "trailing_stop":
                ex_fill = ex.get("fill", "touch")
                ex_band = tuple(ex.get("band", (0.10, 0.90)))
                lower_ex, _ = _touch_bounds(o, h, lo_p, c, ex_band)
                ag = float(ex["activate_gain"])
                pb = float(ex["pullback"])

                # 檢查昨日收盤前是否已啟動移動停利（嚴格因果：用昨日為止的 peak_close）
                if peak_close >= avg_cost * (1.0 + ag):
                    trailing_active = True

                if trailing_active:
                    stop_p = peak_close * (1.0 - pb)
                    eff_keep = (1.0 - slip) * (1.0 - raw_sf - raw_tax)
                    min_raw_p = (
                        (avg_cost * (1.0 + ex_min_profit) / eff_keep) * (1.0 + 1e-9)
                        if (ex_min_profit is not None and eff_keep > 0)
                        else None
                    )
                    if min_raw_p is not None:
                        sell_line[d] = max(stop_p, min_raw_p)
                    else:
                        sell_line[d] = stop_p
                    if ex_fill == "touch":
                        can_sell = True
                        if min_raw_p is not None and (stop_p < min_raw_p or o < min_raw_p):
                            can_sell = False
                        if can_sell and lower_ex <= stop_p:
                            fill_p = o if o <= stop_p else stop_p
                            exec_p = fill_p * (1.0 - slip)
                            gross = units * exec_p
                            fee = gross * raw_sf
                            tax = gross * raw_tax
                            proceeds = gross - fee - tax
                            trade_ret = proceeds / (units * avg_cost) - 1.0
                            sold_q = units
                            cash += proceeds
                            units = 0.0
                            trades.append(
                                TradeRecord(
                                    date=str(dates[d]),
                                    day_index=d,
                                    side="sell",
                                    bucket=bucket.name,
                                    reason="移動停利觸價賣出",
                                    price=round(exec_p, 4),
                                    trigger=round(stop_p, 4),
                                    qty=round(-sold_q, 4),
                                    fee=round(fee, 2),
                                    tax=round(tax, 2),
                                    trade_return=round(trade_ret, 6),
                                    position_after=0.0,
                                )
                            )
                            avg_cost = None
                            peak_close = None
                            trailing_active = False
                            has_exited_once = True
                            if ladder_filled:
                                ladder_filled = [False] * len(ladder_filled)
                    else:  # close_next_open
                        if c <= stop_p:
                            pending_sell = True
                            pending_sell_reason = "移動停利收盤確認賣出"

                if units > 0.0 and c > peak_close:
                    peak_close = c
                    if peak_close >= avg_cost * (1.0 + ag):
                        trailing_active = True

            elif ex_type == "ma_above":
                ex_fill = ex.get("fill", "touch")
                ex_band = tuple(ex.get("band", (0.10, 0.90)))
                _, upper_ex = _touch_bounds(o, h, lo_p, c, ex_band)
                trig = float(series["exit_trig"][d])
                if np.isfinite(trig):
                    if ex_min_profit is not None:
                        trig = max(trig, avg_cost * (1.0 + ex_min_profit))
                    sell_line[d] = trig
                    if ex_fill == "touch":
                        if upper_ex >= trig:
                            fill_p = o if o >= trig else trig
                            exec_p = fill_p * (1.0 - slip)
                            gross = units * fill_p
                            fee = gross * raw_sf
                            tax = gross * raw_tax
                            proceeds = gross - fee - tax - gross * slip
                            trade_ret = proceeds / (units * avg_cost) - 1.0
                            sold_q = units
                            cash += proceeds
                            units = 0.0
                            trades.append(
                                TradeRecord(
                                    date=str(dates[d]),
                                    day_index=d,
                                    side="sell",
                                    bucket=bucket.name,
                                    reason="均線乖離觸價賣出",
                                    price=round(exec_p, 4),
                                    trigger=round(trig, 4),
                                    qty=round(-sold_q, 4),
                                    fee=round(fee, 2),
                                    tax=round(tax, 2),
                                    trade_return=round(trade_ret, 6),
                                    position_after=0.0,
                                )
                            )
                            avg_cost = None
                            peak_close = None
                            has_exited_once = True
                            if ladder_filled:
                                ladder_filled = [False] * len(ladder_filled)
                    else:
                        if c >= trig:
                            pending_sell = True
                            pending_sell_reason = "均線乖離收盤確認賣出"

            elif ex_type == "right_shoulder_breakdown":
                ma_c = float(series["exit_ma_close"][d])
                if np.isfinite(ma_c):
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
                        pending_sell = True
                        pending_sell_reason = "右肩破線確認賣出"

            if units > 0.0 and peak_close is not None and c > peak_close:
                peak_close = c

        eq = cash + units * c
        equity[d] = eq
        position[d] = (units * c / eq) if eq > 0 else 0.0

        if ent_type == "band_rebalance" and d > s0 and band_check_mask[d] and eq > 0.0:
            w_tgt = float(ent["target_equity_weight"])
            b_val = float(ent["band"])
            r_mp = float(ent.get("min_profit", 0.0))
            mv_c = units * c
            w_eq = mv_c / eq
            if w_eq < w_tgt - b_val:
                delta = min(cash, w_tgt * eq - mv_c)
                if delta > 1.0:
                    pending_rebal_side = "buy"
                    pending_rebal_amt = delta
            elif w_eq > w_tgt + b_val and units > 0.0:
                delta = mv_c - w_tgt * eq
                net_cl = c * (1.0 - slip) * (1.0 - raw_sf - raw_tax)
                if delta > 1.0 and (avg_cost is None or net_cl >= avg_cost * (1.0 + r_mp) - 1e-12):
                    pending_rebal_side = "sell"
                    pending_rebal_amt = delta

    # 組合覆蓋線與副圖指標
    c_buy = _OVERLAY_PALETTE[color_idx % len(_OVERLAY_PALETTE)]
    c_sell = "#16a34a"
    overlay_lines = []
    if np.any(np.isfinite(buy_line)):
        overlay_lines.append({
            "id": f"b{color_idx}_buy",
            "name": f"{bucket.name} 買進線",
            "style": "dashed",
            "color": c_buy,
            "values": [round(float(v), 2) if np.isfinite(v) else None for v in buy_line],
        })
    if np.any(np.isfinite(sell_line)):
        overlay_lines.append({
            "id": f"b{color_idx}_sell",
            "name": f"{bucket.name} 賣出線",
            "style": "dashed",
            "color": c_sell,
            "values": [round(float(v), 2) if np.isfinite(v) else None for v in sell_line],
        })
    if np.any(np.isfinite(cost_line)):
        overlay_lines.append({
            "id": f"b{color_idx}_cost",
            "name": f"{bucket.name} 成本線",
            "style": "dotted",
            "color": "#6b7280",
            "values": [round(float(v), 2) if np.isfinite(v) else None for v in cost_line],
        })

    sub_indicators = []
    if "exit_vol_ratio" in series:
        sub_indicators.append({
            "id": f"b{color_idx}_vol_ratio",
            "name": f"{bucket.name} 量比",
            "unit": "ratio",
            "color": "#0891b2",
            "threshold": float(ex.get("vol_ratio_min", 1.0)),
            "values": [round(float(v), 4) if np.isfinite(v) else None for v in series["exit_vol_ratio"]],
        })
    if "exit_drop_sigma" in series:
        sub_indicators.append({
            "id": f"b{color_idx}_drop_sigma",
            "name": f"{bucket.name} 波動跌幅(σ)",
            "unit": "sigma",
            "color": "#dc2626",
            "threshold": float(ex.get("drop_sigma_min", 1.0)),
            "values": [round(float(v), 4) if np.isfinite(v) else None for v in series["exit_drop_sigma"]],
        })

    state_str = "holding" if units > 0.0 else ("armed" if armed_rebound else "flat")
    eff_pending_side = (
        "sell"
        if pending_sell
        else ("buy" if (pending_buy or pending_buy_rungs) else pending_rebal_side)
    )
    eff_pending_reason = (
        pending_sell_reason
        if pending_sell
        else (
            pending_buy_reason
            if pending_buy
            else (
                f"rvol_ma_ladder 第 {','.join(str(ri + 1) for ri in pending_buy_rungs)} 段收盤確認買進"
                if pending_buy_rungs
                else (
                    "區間再平衡加碼"
                    if pending_rebal_side == "buy"
                    else ("區間再平衡減碼" if pending_rebal_side == "sell" else None)
                )
            )
        )
    )
    end_state = BucketEndState(
        bucket=bucket.name,
        weight=bucket.weight,
        state=state_str,
        avg_cost=avg_cost,
        peak_close=peak_close,
        trailing_active=trailing_active,
        trough_close=trough_close,
        has_exited_once=has_exited_once,
        pending_next_open_side=eff_pending_side,
        pending_next_open_reason=eff_pending_reason,
        ladder_filled=tuple(ladder_filled),
        pending_next_open_amount=round(pending_rebal_amt, 2) if pending_rebal_side is not None else None,
        bucket_equity_weight=round(float(position[-1]), 6) if n > 0 else None,
    )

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


def compute_bucket_tomorrow(bucket: BucketSpec, market, state: BucketEndState) -> dict:
    """依最後交易日 T 狀態反推單桶 T+1 明日觸發條件。"""
    close = market.close
    last_close = float(close[-1])
    n = len(close)
    conditions: list[dict] = []

    state_label_map = {"holding": "持股中", "armed": "警戒中", "flat": "空手"}

    # 優先處理：昨日收盤已確認、明日開盤直接成交
    if state.pending_next_open_side is not None:
        side = state.pending_next_open_side
        side_zh = "買進" if side == "buy" else "賣出"
        cond_obj = {
            "action": side,
            "label": state.pending_next_open_reason or f"明日開盤{side_zh}",
            "execution_mode": "next_open_confirmed",
            "execution_label": "已確認・明日開盤成交",
            "trigger_price": round(last_close, 2),
            "pct_from_close": 0.0,
            "volume_note": None,
            "summary": f"最新收盤已滿足條件（{state.pending_next_open_reason}），明日開盤直接執行{side_zh}。",
        }
        if state.pending_next_open_amount is not None:
            cond_obj["estimated_order_amount"] = round(float(state.pending_next_open_amount), 2)
        conditions.append(cond_obj)
        return {
            "bucket": bucket.name,
            "weight": bucket.weight,
            "state": state.state,
            "state_label": state_label_map[state.state],
            "avg_cost": round(state.avg_cost, 2) if state.avg_cost is not None else None,
            "unrealized_return": round(last_close / state.avg_cost - 1.0, 6) if state.avg_cost else None,
            "conditions": conditions,
        }

    if state.state in ("flat", "armed"):
        ent = bucket.reentry if (state.has_exited_once and bucket.reentry is not None) else bucket.entry
        rtype = ent["type"]
        fill_mode = ent.get("fill", "touch")
        exec_mode = "intraday_touch" if fill_mode == "touch" else "close_confirm"
        exec_label = "盤中觸價（可盤前預掛）" if fill_mode == "touch" else "收盤確認（次日開盤成交）"

        if rtype == "ma_below":
            days = int(ent["days"])
            if n >= days:
                ma_next = float(np.mean(close[n - days : n]))
                trig = ma_next * (1.0 + float(ent["threshold"]))
                pct = trig / last_close - 1.0
                conditions.append({
                    "action": "buy",
                    "label": f"{days}MA 乖離買進",
                    "execution_mode": exec_mode,
                    "execution_label": exec_label,
                    "trigger_price": round(trig, 2),
                    "pct_from_close": round(pct, 6),
                    "volume_note": None,
                    "summary": f"明日觸及 {trig:,.2f}（{pct * 100:+.2f}%）買進（{days}MA={ma_next:,.2f}）。",
                })
        elif rtype == "drawdown_below":
            lb = int(ent["lookback"])
            rh = float(np.max(close[max(0, n - lb) : n]))
            trig = rh * (1.0 + float(ent["drawdown"]))
            pct = trig / last_close - 1.0
            conditions.append({
                "action": "buy",
                "label": f"{lb}日高點回落買進",
                "execution_mode": exec_mode,
                "execution_label": exec_label,
                "trigger_price": round(trig, 2),
                "pct_from_close": round(pct, 6),
                "volume_note": None,
                "summary": f"明日觸及 {trig:,.2f}（{pct * 100:+.2f}%）買進（近{lb}日高={rh:,.2f}）。",
            })
        elif rtype == "drawdown_rebound":
            lb = int(ent["lookback"])
            if state.state == "flat":
                rh = float(np.max(close[max(0, n - lb) : n]))
                arm_p = rh * (1.0 + float(ent["drawdown"]))
                pct = arm_p / last_close - 1.0
                conditions.append({
                    "action": "arm_alert",
                    "label": f"進入警戒（近{lb}日高回落 {float(ent['drawdown']) * 100:.1f}%）",
                    "execution_mode": "close_confirm",
                    "execution_label": "收盤確認（進入警戒）",
                    "trigger_price": round(arm_p, 2),
                    "pct_from_close": round(pct, 6),
                    "volume_note": None,
                    "summary": f"明日收盤 ≤ {arm_p:,.2f}（{pct * 100:+.2f}%）進入右側反彈警戒狀態。",
                })
            else:
                trough = state.trough_close if state.trough_close is not None else last_close
                trig = trough * (1.0 + float(ent["rebound"]))
                pct = trig / last_close - 1.0
                vol_note = None
                if "atr_window" in ent or "atr_min_ratio" in ent:
                    aw = int(ent.get("atr_window", 14))
                    atr_arr = ta.atr(market.high, market.low, market.close, aw)
                    cur_atr = float(atr_arr[-1] / last_close) if np.isfinite(atr_arr[-1]) else np.nan
                    req = float(ent.get("atr_min_ratio", 0.0))
                    if np.isfinite(cur_atr):
                        vol_note = f"ATR({aw})/收盤={cur_atr * 100:.2f}%（門檻 ≥ {req * 100:.2f}%）"
                conditions.append({
                    "action": "buy",
                    "label": f"右側反彈買進（距低點 +{float(ent['rebound']) * 100:.1f}%）",
                    "execution_mode": exec_mode,
                    "execution_label": exec_label,
                    "trigger_price": round(trig, 2),
                    "pct_from_close": round(pct, 6),
                    "volume_note": vol_note,
                    "summary": f"目前警戒中（低點 {trough:,.2f}），明日反彈至 {trig:,.2f}（{pct * 100:+.2f}%）買進。",
                })
        elif rtype == "rvol_ma_ladder":
            ma_days = int(ent["ma_days"])
            vol_win = int(ent["vol_window"])
            rungs = ent["rungs"]
            filled = list(state.ladder_filled) if len(state.ladder_filled) == len(rungs) else [False] * len(rungs)
            if n >= ma_days and n > vol_win:
                ma_next = float(np.mean(close[n - ma_days : n]))
                rets = close[n - vol_win : n] / close[n - vol_win - 1 : n - 1] - 1.0
                rvol_next = float(np.std(rets, ddof=1))
                rem_frac = sum(float(rg["fraction"]) for ri, rg in enumerate(rungs) if not filled[ri])
                for ri, rg in enumerate(rungs):
                    if filled[ri]:
                        continue
                    ks = float(rg["k_sigma"])
                    fr = float(rg["fraction"])
                    trig = ma_next * (1.0 + ks * rvol_next)
                    if not np.isfinite(trig) or trig <= 0.0:
                        continue
                    pct = trig / last_close - 1.0
                    cf = (fr / rem_frac) if rem_frac > 0.0 else fr
                    conditions.append({
                        "action": "buy",
                        "label": f"波動階梯第 {ri + 1} 段（{ma_days}MA {ks:+.1f}σ，{fr * 100:.0f}%）",
                        "execution_mode": exec_mode,
                        "execution_label": exec_label,
                        "trigger_price": round(trig, 2),
                        "pct_from_close": round(pct, 6),
                        "cash_fraction": round(cf, 6),
                        "volume_note": f"σ_ret({vol_win})={rvol_next * 100:.2f}%",
                        "summary": f"明日觸及 {trig:,.2f}（{pct * 100:+.2f}%）投入第 {ri + 1} 段 {fr * 100:.0f}%（{ma_days}MA={ma_next:,.2f}）。",
                    })
        elif rtype == "band_rebalance":
            w_tgt = float(ent["target_equity_weight"])
            b_val = float(ent["band"])
            sched = ent.get("check_schedule", "month_start")
            conditions.append({
                "action": "buy",
                "label": f"區間再平衡初始建倉（目標 {w_tgt * 100:.0f}% ± {b_val * 100:.0f}%）",
                "execution_mode": "close_confirm",
                "execution_label": "下次開盤建倉",
                "trigger_price": round(last_close, 2),
                "pct_from_close": 0.0,
                "cash_fraction": round(w_tgt, 6),
                "volume_note": f"檢核頻率：{sched}",
                "summary": f"尚未建倉，依目標持股比例 {w_tgt * 100:.0f}% 建倉，並保留 {(1.0 - w_tgt) * 100:.0f}% 現金緩衝。",
            })

    else:  # holding
        ex = bucket.exit
        ex_type = ex["type"]
        avg_cost = state.avg_cost if state.avg_cost is not None else last_close
        min_profit = float(ex["min_profit"]) if "min_profit" in ex else None

        ent_cur = bucket.reentry if (state.has_exited_once and bucket.reentry is not None) else bucket.entry
        if ent_cur["type"] == "rvol_ma_ladder":
            ma_days = int(ent_cur["ma_days"])
            vol_win = int(ent_cur["vol_window"])
            rungs = ent_cur["rungs"]
            filled = list(state.ladder_filled) if len(state.ladder_filled) == len(rungs) else [False] * len(rungs)
            unfilled = [ri for ri in range(len(rungs)) if not filled[ri]]
            if unfilled and n >= ma_days and n > vol_win:
                fill_mode = ent_cur.get("fill", "touch")
                exec_mode = "intraday_touch" if fill_mode == "touch" else "close_confirm"
                exec_label = "盤中觸價（可盤前預掛）" if fill_mode == "touch" else "收盤確認（次日開盤成交）"
                ma_next = float(np.mean(close[n - ma_days : n]))
                rets = close[n - vol_win : n] / close[n - vol_win - 1 : n - 1] - 1.0
                rvol_next = float(np.std(rets, ddof=1))
                rem_frac = sum(float(rungs[ri]["fraction"]) for ri in unfilled)
                for ri in unfilled:
                    rg = rungs[ri]
                    ks = float(rg["k_sigma"])
                    fr = float(rg["fraction"])
                    trig = ma_next * (1.0 + ks * rvol_next)
                    if not np.isfinite(trig) or trig <= 0.0:
                        continue
                    pct = trig / last_close - 1.0
                    cf = (fr / rem_frac) if rem_frac > 0.0 else fr
                    conditions.append({
                        "action": "buy",
                        "label": f"波動階梯第 {ri + 1} 段（{ma_days}MA {ks:+.1f}σ，{fr * 100:.0f}%）",
                        "execution_mode": exec_mode,
                        "execution_label": exec_label,
                        "trigger_price": round(trig, 2),
                        "pct_from_close": round(pct, 6),
                        "cash_fraction": round(cf, 6),
                        "volume_note": f"σ_ret({vol_win})={rvol_next * 100:.2f}%",
                        "summary": f"尚有未成交階梯，明日觸及 {trig:,.2f}（{pct * 100:+.2f}%）投入第 {ri + 1} 段（{ma_days}MA={ma_next:,.2f}）。",
                    })

        if ent_cur["type"] == "band_rebalance" and ex_type == "hold":
            w_tgt = float(ent_cur["target_equity_weight"])
            b_val = float(ent_cur["band"])
            lo_w = w_tgt - b_val
            hi_w = w_tgt + b_val
            sched = ent_cur.get("check_schedule", "month_start")
            cur_w_txt = (
                f"目前持股佔比 {state.bucket_equity_weight * 100:.1f}%，"
                if state.bucket_equity_weight is not None
                else ""
            )
            conditions.append({
                "action": "hold",
                "label": f"區間再平衡監控（目標 {w_tgt * 100:.0f}% ± {b_val * 100:.0f}%）",
                "execution_mode": "none",
                "execution_label": f"低於 {lo_w * 100:.0f}% 加碼／高於 {hi_w * 100:.0f}% 減碼",
                "trigger_price": None,
                "pct_from_close": None,
                "volume_note": f"檢核頻率：{sched}；嚴守零停損",
                "summary": f"{cur_w_txt}於下次檢核日（{sched}）若低於 {lo_w * 100:.0f}% 則買進補回至 {w_tgt * 100:.0f}%，高於 {hi_w * 100:.0f}% 且正報酬則減碼。",
            })
        elif ex_type == "hold":
            conditions.append({
                "action": "hold",
                "label": "核心底倉長抱",
                "execution_mode": "none",
                "execution_label": "無賣出條件",
                "trigger_price": None,
                "pct_from_close": None,
                "volume_note": None,
                "summary": "此桶為永不賣出之核心底倉，無明日賣出觸發條件。",
            })
        elif ex_type == "gain_graduate":
            tg = float(ex["target_gain"])
            tgt_name = str(ex["graduate_target"])
            fill_mode = ex.get("fill", "touch")
            exec_mode = "intraday_touch" if fill_mode == "touch" else "close_confirm"
            exec_label = "盤中觸價（可盤前預掛）" if fill_mode == "touch" else "收盤確認（次日開盤成交）"
            sig_ac = state.signal_entry_price if state.signal_entry_price is not None else avg_cost
            if abs(bucket.leverage - 1.0) <= 1e-12 and sig_ac and sig_ac > 0:
                trig_p = sig_ac * (1.0 + tg)
                if min_profit is not None and avg_cost and avg_cost > 0:
                    trig_p = max(trig_p, avg_cost * (1.0 + min_profit))
                pct = trig_p / last_close - 1.0
            else:
                trig_p = None
                pct = None
            conditions.append({
                "action": "sell",
                "label": f"獲利達 +{tg * 100:.0f}% 畢業轉入 {tgt_name}",
                "execution_mode": exec_mode,
                "execution_label": exec_label,
                "trigger_price": round(trig_p, 2) if trig_p is not None else None,
                "pct_from_close": round(pct, 6) if pct is not None else None,
                "volume_note": "嚴守零停損；畢業資金即時轉入目標核心桶，不退現金",
                "summary": f"當本桶扣費稅帳面獲利達 +{tg * 100:.0f}% 時，全額畢業轉入「{tgt_name}」（不退現金）。",
            })
        elif ex_type == "trailing_stop":
            fill_mode = ex.get("fill", "touch")
            exec_mode = "intraday_touch" if fill_mode == "touch" else "close_confirm"
            exec_label = "盤中觸價（可盤前預掛）" if fill_mode == "touch" else "收盤確認（次日開盤成交）"
            ag = float(ex["activate_gain"])
            pb = float(ex["pullback"])
            sig_ac = state.signal_entry_price if state.signal_entry_price is not None else avg_cost
            pk = max(state.peak_close or last_close, last_close)
            is_active = state.trailing_active or (pk >= sig_ac * (1.0 + ag))
            if is_active:
                raw_stop_p = pk * (1.0 - pb)
                floor_p = (avg_cost * (1.0 + min_profit)) if min_profit is not None else None
                stop_p = max(raw_stop_p, floor_p) if floor_p is not None else raw_stop_p
                clamped_by_floor = floor_p is not None and floor_p > raw_stop_p + 1e-9
                pct = stop_p / last_close - 1.0
                floor_note = (
                    f"受零停損保本底線保護（回落線 {raw_stop_p:,.2f} 低於成本保本線 {floor_p:,.2f}）"
                    if clamped_by_floor
                    else None
                )
                conditions.append({
                    "action": "sell",
                    "label": f"移動停利（高點回落 {pb * 100:.1f}%）",
                    "execution_mode": exec_mode,
                    "execution_label": exec_label,
                    "trigger_price": round(stop_p, 2),
                    "pct_from_close": round(pct, 6),
                    "volume_note": floor_note,
                    "summary": f"移動停利已啟動（波段高 {pk:,.2f}），明日跌至 {stop_p:,.2f}（{pct * 100:+.2f}%）賣出。",
                })
            else:
                act_p = sig_ac * (1.0 + ag)
                pct = act_p / last_close - 1.0
                anchor_lbl = f"策略基準 {sig_ac:,.2f}" if abs(sig_ac - avg_cost) > 1e-6 else f"成本 {avg_cost:,.2f}"
                conditions.append({
                    "action": "hold",
                    "label": f"尚未啟動移動停利（需先漲至 +{ag * 100:.1f}%）",
                    "execution_mode": "none",
                    "execution_label": "等待啟動門檻",
                    "trigger_price": round(act_p, 2),
                    "pct_from_close": round(pct, 6),
                    "volume_note": None,
                    "summary": f"{anchor_lbl}，需先收盤漲至 {act_p:,.2f}（{pct * 100:+.2f}%）才啟動移動停利。",
                })
        elif ex_type == "ma_above":
            fill_mode = ex.get("fill", "touch")
            exec_mode = "intraday_touch" if fill_mode == "touch" else "close_confirm"
            exec_label = "盤中觸價（可盤前預掛）" if fill_mode == "touch" else "收盤確認（次日開盤成交）"
            days = int(ex["days"])
            if n >= days:
                ma_next = float(np.mean(close[n - days : n]))
                trig = ma_next * (1.0 + float(ex["threshold"]))
                if min_profit is not None:
                    trig = max(trig, avg_cost * (1.0 + min_profit))
                pct = trig / last_close - 1.0
                conditions.append({
                    "action": "sell",
                    "label": f"{days}MA 乖離停利",
                    "execution_mode": exec_mode,
                    "execution_label": exec_label,
                    "trigger_price": round(trig, 2),
                    "pct_from_close": round(pct, 6),
                    "volume_note": None,
                    "summary": f"明日觸及 {trig:,.2f}（{pct * 100:+.2f}%）賣出。",
                })
        elif ex_type == "right_shoulder_breakdown":
            ma_days = int(ex["ma_days"])
            # 精確反推：P < (sum(close[n-(ma_days-1):n]) + P) / ma_days  <=>  P < sum_prev / (ma_days - 1)
            if n >= ma_days - 1 and ma_days >= 2:
                trig = float(np.mean(close[n - (ma_days - 1) : n]))
            else:
                trig = last_close
            notes = [f"收盤跌破 {ma_days}MA"]
            if ex.get("require_black_candle", False):
                notes.append("收黑 K（收盤 < 開盤）")
            shoulder_ready = True
            if "shoulder_min_gap" in ex:
                ma_series = ta.sma(close, ma_days)
                l1 = _tomorrow_right_shoulder_low(
                    close,
                    ma_series,
                    lookback_hi=int(ex.get("lookback_peak", 60)),
                    min_gap=int(ex["shoulder_min_gap"]),
                    max_gap=int(ex["shoulder_max_gap"]),
                    rebound_min=float(ex.get("shoulder_rebound_min", 0.015)),
                )
                if l1 is not None:
                    trig = min(trig, l1)
                    notes.append(f"跌破右肩前低 {l1:,.2f}")
                else:
                    shoulder_ready = False
                    notes.append("目前尚未形成有效右肩前低結構（明日不觸發）")
            if "max_drawdown_from_peak" in ex:
                lp = int(ex.get("lookback_peak", 60))
                if n >= 1:
                    pk_prev = float(np.max(close[max(0, n - (lp - 1)) : n]))
                    mdd = float(ex["max_drawdown_from_peak"])
                    dd_floor = pk_prev * (1.0 + mdd)
                    notes.append(f"近{lp}日回撤未深於 {mdd * 100:.1f}%（收盤須高於 {dd_floor:,.2f}）")
            if "drop_sigma_window" in ex or "drop_sigma_min" in ex:
                sw = int(ex.get("drop_sigma_window", 60))
                if n > sw:
                    rets = close[n - sw : n] / close[n - sw - 1 : n - 1] - 1.0
                    sigma = float(np.std(rets, ddof=1))
                    drop_req = float(ex.get("drop_sigma_min", 1.0)) * sigma
                    drop_p = last_close * (1.0 - drop_req)
                    trig = min(trig, drop_p)
                    notes.append(f"單日跌幅 ≥ {drop_req * 100:.2f}%（{float(ex.get('drop_sigma_min', 1.0)):.2f}σ）")
            if "vol_window" in ex or "vol_ratio_min" in ex:
                vw = int(ex.get("vol_window", 20))
                vr_min = float(ex.get("vol_ratio_min", 1.0))
                if market.turnover is not None and n >= vw:
                    vmed = float(np.median(market.turnover[n - vw : n]))
                    notes.append(f"成交金額 ≥ {vmed * vr_min:,.0f}（{vr_min:.2f}× 近{vw}日中位量）")
                else:
                    notes.append(f"量比 ≥ {vr_min:.2f}×")
            if min_profit is not None:
                floor_p = avg_cost * (1.0 + min_profit)
                notes.append(f"次日開盤須高於保本價 {floor_p:,.2f}")
            pct = trig / last_close - 1.0
            summary = (
                f"明日收盤 ≤ {trig:,.2f}（{pct * 100:+.2f}%）並符合量能／保本門檻，次日開盤賣出。"
                if shoulder_ready
                else "目前尚未形成有效右肩前低結構，明日不會觸發此減碼規則。"
            )
            conditions.append({
                "action": "sell",
                "label": f"右肩破 {ma_days}MA 減碼",
                "execution_mode": "close_confirm",
                "execution_label": "收盤確認（次日開盤成交）",
                "trigger_price": round(trig, 2) if shoulder_ready else None,
                "pct_from_close": round(pct, 6) if shoulder_ready else None,
                "volume_note": "；".join(notes),
                "summary": summary,
            })

    return {
        "bucket": bucket.name,
        "weight": bucket.weight,
        "state": state.state,
        "state_label": state_label_map[state.state],
        "avg_cost": round(state.avg_cost, 2) if state.avg_cost is not None else None,
        "unrealized_return": round(last_close / state.avg_cost - 1.0, 6) if state.avg_cost else None,
        "signal_entry_price": round(state.signal_entry_price, 2) if state.signal_entry_price is not None else None,
        "peak_close": round(state.peak_close, 2) if state.peak_close is not None else None,
        "signal_anchor_status": state.signal_anchor_status,
        "conditions": conditions,
    }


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
