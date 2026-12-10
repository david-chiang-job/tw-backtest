"""Viewer [[tiers]] 策略模擬與明日觸發價位反推模組。"""

from __future__ import annotations

import numpy as np

from .config import Account
from .grid import IndicatorCache, Strategy, tier_trigger
from .kernel import cash_growth, run_accounts_with_fills
from .signals import build_signals
from .viewer_config import PresetConfig, ViewerCosts
from .windows import Windows


def _rebuild_tiers_daily_series(
    cfg,
    market,
    account: Account,
    sig,
    fills,
    tier_triggers: list[np.ndarray],
    s0: int,
) -> tuple[np.ndarray, np.ndarray, list, list[bool], float | None]:
    """依核心成交紀錄重建逐日淨值、持股水位、待命狀態與平均成本。"""
    from .viewer_engine import TradeRecord

    n = len(market.close)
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
            trig_v = (
                float(tier_triggers[t_idx][trig_d])
                if 0 <= trig_d < n and np.isfinite(tier_triggers[t_idx][trig_d])
                else None
            )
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

    avg_cost = (cost_basis / units) if units > 0 else None
    return equity, position, trades, armed, avg_cost


def _build_tiers_overlay_lines(cfg, tier_triggers: list[np.ndarray]) -> list[dict]:
    """組裝各檔位觸發價覆蓋線。"""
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
    return overlay_lines


def _tier_tomorrow_condition(
    t,
    is_armed: bool,
    cur_pos: float,
    today_trig_arr: np.ndarray,
    ext_cache: IndicatorCache,
    fill_model: str,
    last_close: float,
) -> dict | None:
    if not is_armed:
        return {
            "action": "hold",
            "label": f"{t.name}（等待重置 {t.reset}）",
            "execution_mode": "none",
            "execution_label": "尚未待命",
            "trigger_price": None,
            "pct_from_close": None,
            "volume_note": None,
            "summary": f"檔位「{t.name}」已成交，等待 {t.reset} 重置後才重新待命。",
        }
    if t.side == 1 and cur_pos >= t.target_stock - 1e-4:
        return None
    if t.side == -1 and cur_pos <= t.target_stock + 1e-4:
        return None

    action = "buy" if t.side == 1 else "sell"
    side_zh = "買進" if t.side == 1 else "賣出"

    if fill_model == "close_next_open":
        today_trig = float(today_trig_arr[-1]) if np.isfinite(today_trig_arr[-1]) else np.nan
        already_hit = (
            np.isfinite(today_trig)
            and ((t.side == 1 and last_close <= today_trig) or (t.side == -1 and last_close >= today_trig))
        )
        if already_hit:
            return {
                "action": action,
                "label": f"{t.name}（目標持股 {t.target_stock * 100:.0f}%）",
                "execution_mode": "next_open_confirmed",
                "execution_label": "已確認・明日開盤成交",
                "trigger_price": round(today_trig, 2),
                "pct_from_close": 0.0,
                "volume_note": None,
                "summary": f"最新收盤已越過門檻 {today_trig:,.2f}，明日開盤執行{side_zh}至 {t.target_stock * 100:.0f}%。",
            }

    next_trig = float(tier_trigger(t, ext_cache)[-1])
    if not np.isfinite(next_trig):
        return None
    pct = next_trig / last_close - 1.0
    if fill_model == "touch":
        exec_mode = "intraday_touch"
        exec_label = "盤中觸價（可盤前預掛）"
        cmp_zh = "跌至" if t.side == 1 else "漲至"
        summary = f"明日盤中{cmp_zh} {next_trig:,.2f}（{pct * 100:+.2f}%）觸發{side_zh}至 {t.target_stock * 100:.0f}%。"
    else:
        exec_mode = "close_confirm"
        exec_label = "收盤確認（次日開盤成交）"
        cmp_zh = "收盤 ≤" if t.side == 1 else "收盤 ≥"
        summary = f"明日{cmp_zh} {next_trig:,.2f}（{pct * 100:+.2f}%）確認，次日開盤{side_zh}至 {t.target_stock * 100:.0f}%。"

    return {
        "action": action,
        "label": f"{t.name}（目標持股 {t.target_stock * 100:.0f}%）",
        "execution_mode": exec_mode,
        "execution_label": exec_label,
        "trigger_price": round(next_trig, 2),
        "pct_from_close": round(pct, 6),
        "volume_note": None,
        "summary": summary,
    }


def _build_tiers_tomorrow_signals(
    preset: PresetConfig,
    cfg,
    market,
    armed: list[bool],
    tier_triggers: list[np.ndarray],
    cur_pos: float,
    avg_cost: float | None,
) -> tuple:
    """反推各檔位 T+1 明日觸發價位並組裝 BucketEndState 與 tomorrow 字典。"""
    from .viewer_engine import BucketEndState

    ext_close = np.append(market.close, float(market.close[-1]))
    ext_cache = IndicatorCache(ext_close)
    last_close = float(market.close[-1])
    last_date = str(market.dates[-1])
    conditions = []
    for j, t in enumerate(cfg.tiers):
        cond = _tier_tomorrow_condition(
            t, armed[j], cur_pos, tier_triggers[j], ext_cache, cfg.fill.model, last_close
        )
        if cond is not None:
            conditions.append(cond)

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
    return end_state, tomorrow


def _simulate_tiers(
    preset: PresetConfig,
    market,
    account: Account,
    costs: ViewerCosts,
    start_idx: int = 0,
):
    """以 tw-backtest 核心執行 [[tiers]] 策略，並反推明日觸發價位。"""
    from .viewer_engine import SimulationResult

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

    tier_triggers = [tier_trigger(t, cache) for t in cfg.tiers]
    equity, position, trades, armed, avg_cost = _rebuild_tiers_daily_series(
        cfg, market, account, sig, fills, tier_triggers, s0
    )
    assert abs(equity[-1] - float(acc.nav[0, 0])) <= 1e-6

    overlay_lines = _build_tiers_overlay_lines(cfg, tier_triggers)
    end_state, tomorrow = _build_tiers_tomorrow_signals(
        preset, cfg, market, armed, tier_triggers, float(position[-1]), avg_cost
    )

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
