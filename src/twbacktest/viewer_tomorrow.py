"""Viewer 明日訊號條件反推模組。

依最後交易日 T 的狀態機快照，反推 T+1 觸發價位與相對昨收漲跌幅，
並明確標示「盤中觸價（可盤前預掛）」與「收盤確認＋量能門檻（次日開盤成交）」。
"""

from __future__ import annotations

import numpy as np

from . import ta
from .viewer_config import BucketSpec
from .viewer_series import _tomorrow_right_shoulder_low
from .viewer_types import BucketEndState


def _tomorrow_pending_open_result(
    bucket: BucketSpec, state: BucketEndState, last_close: float, state_label_map: dict[str, str]
) -> dict:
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
    return {
        "bucket": bucket.name,
        "weight": bucket.weight,
        "state": state.state,
        "state_label": state_label_map[state.state],
        "avg_cost": round(state.avg_cost, 2) if state.avg_cost is not None else None,
        "unrealized_return": round(last_close / state.avg_cost - 1.0, 6) if state.avg_cost else None,
        "conditions": [cond_obj],
    }


def _tomorrow_rvol_ladder_conditions(
    ent: dict, state: BucketEndState, close: np.ndarray, last_close: float, *, is_holding: bool
) -> list[dict]:
    ma_days = int(ent["ma_days"])
    vol_win = int(ent["vol_window"])
    rungs = ent["rungs"]
    n = len(close)
    filled = list(state.ladder_filled) if len(state.ladder_filled) == len(rungs) else [False] * len(rungs)
    unfilled = [ri for ri in range(len(rungs)) if not filled[ri]]
    if not unfilled or n < ma_days or n <= vol_win:
        return []
    fill_mode = ent.get("fill", "touch")
    exec_mode = "intraday_touch" if fill_mode == "touch" else "close_confirm"
    exec_label = "盤中觸價（可盤前預掛）" if fill_mode == "touch" else "收盤確認（次日開盤成交）"
    ma_next = float(np.mean(close[n - ma_days : n]))
    rets = close[n - vol_win : n] / close[n - vol_win - 1 : n - 1] - 1.0
    rvol_next = float(np.std(rets, ddof=1))
    rem_frac = sum(float(rungs[ri]["fraction"]) for ri in unfilled)
    conditions: list[dict] = []
    for ri in unfilled:
        rg = rungs[ri]
        ks = float(rg["k_sigma"])
        fr = float(rg["fraction"])
        trig = ma_next * (1.0 + ks * rvol_next)
        if not np.isfinite(trig) or trig <= 0.0:
            continue
        pct = trig / last_close - 1.0
        cf = (fr / rem_frac) if rem_frac > 0.0 else fr
        summary = (
            f"尚有未成交階梯，明日觸及 {trig:,.2f}（{pct * 100:+.2f}%）投入第 {ri + 1} 段（{ma_days}MA={ma_next:,.2f}）。"
            if is_holding
            else f"明日觸及 {trig:,.2f}（{pct * 100:+.2f}%）投入第 {ri + 1} 段 {fr * 100:.0f}%（{ma_days}MA={ma_next:,.2f}）。"
        )
        conditions.append({
            "action": "buy",
            "label": f"波動階梯第 {ri + 1} 段（{ma_days}MA {ks:+.1f}σ，{fr * 100:.0f}%）",
            "execution_mode": exec_mode,
            "execution_label": exec_label,
            "trigger_price": round(trig, 2),
            "pct_from_close": round(pct, 6),
            "cash_fraction": round(cf, 6),
            "volume_note": f"σ_ret({vol_win})={rvol_next * 100:.2f}%",
            "summary": summary,
        })
    return conditions


def _tomorrow_flat_conditions(
    bucket: BucketSpec, market, state: BucketEndState, close: np.ndarray, last_close: float
) -> list[dict]:
    ent = bucket.reentry if (state.has_exited_once and bucket.reentry is not None) else bucket.entry
    rtype = ent["type"]
    fill_mode = ent.get("fill", "touch")
    exec_mode = "intraday_touch" if fill_mode == "touch" else "close_confirm"
    exec_label = "盤中觸價（可盤前預掛）" if fill_mode == "touch" else "收盤確認（次日開盤成交）"
    n = len(close)
    conditions: list[dict] = []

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
        conditions.extend(_tomorrow_rvol_ladder_conditions(ent, state, close, last_close, is_holding=False))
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
    return conditions


def _tomorrow_trailing_stop_condition(
    ex: dict, state: BucketEndState, avg_cost: float, last_close: float, min_profit: float | None
) -> dict:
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
        return {
            "action": "sell",
            "label": f"移動停利（高點回落 {pb * 100:.1f}%）",
            "execution_mode": exec_mode,
            "execution_label": exec_label,
            "trigger_price": round(stop_p, 2),
            "pct_from_close": round(pct, 6),
            "volume_note": floor_note,
            "summary": f"移動停利已啟動（波段高 {pk:,.2f}），明日跌至 {stop_p:,.2f}（{pct * 100:+.2f}%）賣出。",
        }
    act_p = sig_ac * (1.0 + ag)
    pct = act_p / last_close - 1.0
    anchor_lbl = f"策略基準 {sig_ac:,.2f}" if abs(sig_ac - avg_cost) > 1e-6 else f"成本 {avg_cost:,.2f}"
    return {
        "action": "hold",
        "label": f"尚未啟動移動停利（需先漲至 +{ag * 100:.1f}%）",
        "execution_mode": "none",
        "execution_label": "等待啟動門檻",
        "trigger_price": round(act_p, 2),
        "pct_from_close": round(pct, 6),
        "volume_note": None,
        "summary": f"{anchor_lbl}，需先收盤漲至 {act_p:,.2f}（{pct * 100:+.2f}%）才啟動移動停利。",
    }


def _tomorrow_right_shoulder_condition(
    ex: dict, market, close: np.ndarray, avg_cost: float, last_close: float, min_profit: float | None
) -> dict:
    n = len(close)
    ma_days = int(ex["ma_days"])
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
    return {
        "action": "sell",
        "label": f"右肩破 {ma_days}MA 減碼",
        "execution_mode": "close_confirm",
        "execution_label": "收盤確認（次日開盤成交）",
        "trigger_price": round(trig, 2) if shoulder_ready else None,
        "pct_from_close": round(pct, 6) if shoulder_ready else None,
        "volume_note": "；".join(notes),
        "summary": summary,
    }


def _tomorrow_holding_conditions(
    bucket: BucketSpec, market, state: BucketEndState, close: np.ndarray, last_close: float
) -> list[dict]:
    ex = bucket.exit
    ex_type = ex["type"]
    avg_cost = state.avg_cost if state.avg_cost is not None else last_close
    min_profit = float(ex["min_profit"]) if "min_profit" in ex else None
    n = len(close)
    conditions: list[dict] = []

    ent_cur = bucket.reentry if (state.has_exited_once and bucket.reentry is not None) else bucket.entry
    if ent_cur["type"] == "rvol_ma_ladder":
        conditions.extend(_tomorrow_rvol_ladder_conditions(ent_cur, state, close, last_close, is_holding=True))

    if ent_cur["type"] == "band_rebalance" and ex_type == "hold":
        w_tgt = float(ent_cur["target_equity_weight"])
        b_val = float(ent_cur["band"])
        lo_w, hi_w = w_tgt - b_val, w_tgt + b_val
        sched = ent_cur.get("check_schedule", "month_start")
        cur_w_txt = f"目前持股佔比 {state.bucket_equity_weight * 100:.1f}%，" if state.bucket_equity_weight is not None else ""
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
        conditions.append(_tomorrow_trailing_stop_condition(ex, state, avg_cost, last_close, min_profit))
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
        conditions.append(_tomorrow_right_shoulder_condition(ex, market, close, avg_cost, last_close, min_profit))
    return conditions


def compute_bucket_tomorrow(bucket: BucketSpec, market, state: BucketEndState) -> dict:
    """依最後交易日 T 狀態反推單桶 T+1 明日觸發條件。"""
    close = market.close
    last_close = float(close[-1])
    state_label_map = {"holding": "持股中", "armed": "警戒中", "flat": "空手"}

    if state.pending_next_open_side is not None:
        return _tomorrow_pending_open_result(bucket, state, last_close, state_label_map)

    if state.state in ("flat", "armed"):
        conditions = _tomorrow_flat_conditions(bucket, market, state, close, last_close)
    else:
        conditions = _tomorrow_holding_conditions(bucket, market, state, close, last_close)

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
