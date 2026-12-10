"""多桶組合模擬結果彙整（疊圖線、副圖指標、期末狀態、明日訊號與 MultiBucketResult）。"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from .multi_bucket import MultiBucketResult
from .viewer_tomorrow import compute_bucket_tomorrow
from .viewer_types import BucketEndState, _OVERLAY_PALETTE
from .viewer_replay import enrich_tomorrow_bucket

if TYPE_CHECKING:
    from .multi_bucket import _SimState


def _build_overlays_and_subs(st: _SimState) -> tuple[list[dict], list[dict]]:
    """彙整各桶買進／賣出／成本疊圖線與量比／波動跌幅副圖序列。"""
    all_overlays: list[dict] = []
    all_subs: list[dict] = []
    start = st.as_of_raw_idx
    for k in range(st.m):
        c_buy = _OVERLAY_PALETTE[k % len(_OVERLAY_PALETTE)]
        if np.any(np.isfinite(st.buy_lines[k][start:])):
            all_overlays.append(
                {
                    "id": f"b{k}_buy",
                    "name": f"{st.buckets[k].name} 買進線",
                    "style": "dashed",
                    "color": c_buy,
                    "values": [round(float(v), 2) if np.isfinite(v) else None for v in st.buy_lines[k][start:]],
                }
            )
        if np.any(np.isfinite(st.sell_lines[k][start:])):
            all_overlays.append(
                {
                    "id": f"b{k}_sell",
                    "name": f"{st.buckets[k].name} 賣出線",
                    "style": "dashed",
                    "color": "#16a34a",
                    "values": [round(float(v), 2) if np.isfinite(v) else None for v in st.sell_lines[k][start:]],
                }
            )
        if np.any(np.isfinite(st.cost_lines[k][start:])):
            all_overlays.append(
                {
                    "id": f"b{k}_cost",
                    "name": f"{st.buckets[k].name} 成本線",
                    "style": "dotted",
                    "color": "#6b7280",
                    "values": [round(float(v), 2) if np.isfinite(v) else None for v in st.cost_lines[k][start:]],
                }
            )
        ser = st.series_list[k]
        ex = st.buckets[k].exit
        if "exit_vol_ratio" in ser:
            all_subs.append(
                {
                    "id": f"b{k}_vol_ratio",
                    "name": f"{st.buckets[k].name} 量比",
                    "unit": "ratio",
                    "color": "#0891b2",
                    "threshold": float(ex.get("vol_ratio_min", 1.0)),
                    "values": [round(float(v), 4) if np.isfinite(v) else None for v in ser["exit_vol_ratio"][start:]],
                }
            )
        if "exit_drop_sigma" in ser:
            all_subs.append(
                {
                    "id": f"b{k}_drop_sigma",
                    "name": f"{st.buckets[k].name} 波動跌幅(σ)",
                    "unit": "sigma",
                    "color": "#dc2626",
                    "threshold": float(ex.get("drop_sigma_min", 1.0)),
                    "values": [round(float(v), 4) if np.isfinite(v) else None for v in ser["exit_drop_sigma"][start:]],
                }
            )
    return all_overlays, all_subs


def _resolve_pending_open_action(st: _SimState, k: int) -> tuple[str | None, str | None]:
    """解析單桶期末掛載於次日開盤的方向與原因。"""
    if st.pending_sell[k]:
        return "sell", st.pending_sell_reason[k]
    if st.pending_buy[k]:
        return "buy", st.pending_buy_reason[k]
    if st.pending_buy_rungs[k]:
        rungs_str = ",".join(str(ri + 1) for ri in st.pending_buy_rungs[k])
        return "buy", f"rvol_ma_ladder 第 {rungs_str} 段收盤確認買進"
    side = st.pending_band_rebal_side[k]
    if side == "buy":
        return "buy", "區間再平衡加碼"
    if side == "sell":
        return "sell", "區間再平衡減碼"
    return None, None


def _build_end_states_and_tomorrow(
    st: _SimState,
    final_nav: float,
) -> tuple[list[BucketEndState], list[dict], list[dict]]:
    """建立各桶期末狀態、明日訊號與持倉快照。"""
    end_states: list[BucketEndState] = []
    tomorrow_buckets: list[dict] = []
    bucket_snapshots: list[dict] = []

    for k in range(st.m):
        b = st.buckets[k]
        st_str = "holding" if st.units[k] > 0.0 else ("armed" if st.armed_rebound[k] else "flat")
        eff_side, eff_reason = _resolve_pending_open_action(st, k)
        last_px_k = float(st.nav_list[k][-1])
        mv_k = float(st.units[k]) * last_px_k
        tot_k = float(st.cash[k]) + mv_k
        es = BucketEndState(
            bucket=b.name,
            weight=b.weight,
            state=st_str,
            avg_cost=st.avg_cost[k],
            peak_close=st.peak_close[k],
            trailing_active=st.trailing_active[k],
            trough_close=st.trough_close[k],
            has_exited_once=st.has_exited_once[k],
            pending_next_open_side=eff_side,
            pending_next_open_reason=eff_reason,
            ladder_filled=tuple(st.ladder_filled[k]),
            pending_next_open_amount=(
                round(float(st.pending_band_rebal_amt[k]), 2)
                if st.pending_band_rebal_side[k] is not None
                else None
            ),
            bucket_equity_weight=round(mv_k / tot_k, 6) if tot_k > 0.0 else None,
            signal_entry_price=st.signal_entry_price[k],
            signal_anchor_status=st.signal_anchor_status[k],
        )
        end_states.append(es)
        tb_raw = compute_bucket_tomorrow(b, st.market, es)
        if st.avg_cost[k] is not None and st.avg_cost[k] > 0.0 and abs(st.leverages[k] - 1.0) > 1e-12:
            tb_raw["unrealized_return"] = round(last_px_k / float(st.avg_cost[k]) - 1.0, 6)
        tb = enrich_tomorrow_bucket(
            tb_raw,
            b,
            cash=float(st.cash[k]),
            units=float(st.units[k]),
            last_close_px=last_px_k,
            total_nav=final_nav,
            buy_fee=st.raw_bf,
            cost_assumed=st.cost_assumed[k],
            pending_guardrail_sell=float(st.pending_guardrail_sell[k]),
        )
        tomorrow_buckets.append(tb)
        bucket_snapshots.append(
            {
                "bucket": b.name,
                "symbol": b.symbol,
                "leverage": b.leverage,
                "target_weight": b.weight,
                "actual_weight": round(tot_k / final_nav, 6) if final_nav > 0.0 else 0.0,
                "state": st_str,
                "state_label": tb["state_label"],
                "cash": round(float(st.cash[k]), 2),
                "market_value": round(mv_k, 2),
                "total_value": round(tot_k, 2),
                "units": round(float(st.units[k]), 4),
                "avg_cost": round(float(st.avg_cost[k]), 4) if st.avg_cost[k] is not None else None,
                "unrealized_return": tb["unrealized_return"],
                "cost_assumed": bool(st.cost_assumed[k]),
                "signal_entry_price": (
                    round(float(st.signal_entry_price[k]), 4) if st.signal_entry_price[k] is not None else None
                ),
                "signal_anchor_status": st.signal_anchor_status[k],
            }
        )
    return end_states, tomorrow_buckets, bucket_snapshots


def assemble_multi_bucket_result(st: _SimState) -> MultiBucketResult:
    """彙整完整單視窗多桶模擬結果。"""
    all_overlays, all_subs = _build_overlays_and_subs(st)
    final_nav = float(st.total_equity[-1])
    end_states, tomorrow_buckets, bucket_snapshots = _build_end_states_and_tomorrow(st, final_nav)

    st.trades.sort(key=lambda t: (t.day_index, 0 if t.side == "buy" else 1, t.bucket))
    for tr in st.trades:
        tr.position_after = round(float(st.total_position[tr.day_index]), 6)
        tr.day_index -= st.as_of_raw_idx

    eq_out = st.total_equity[st.as_of_raw_idx :]
    pos_out = st.total_position[st.as_of_raw_idx :]
    lev_out = st.eff_leverage[st.as_of_raw_idx :]

    tomorrow = {
        "as_of_date": str(st.dates[-1]),
        "last_close": round(float(st.close[-1]), 2),
        "current_position": round(float(pos_out[-1]), 6),
        "effective_leverage": round(float(lev_out[-1]), 4),
        "total_nav": round(final_nav, 2),
        "total_cash": round(float(np.sum(st.cash)), 2),
        "total_market_value": round(final_nav - float(np.sum(st.cash)), 2),
        "buckets": tomorrow_buckets,
    }
    rebal_stats = {
        "stage2_sweeps": st.stage2_sweeps,
        "stage3_guardrail_sells": st.stage3_sells,
        "loss_sells": st.loss_sells,
        "total_injected": round(st.total_injected, 2),
    }
    extra = {
        "as_of_date_requested": st.as_of_requested,
        "as_of_date_aligned": st.as_of_aligned,
        "as_of_date_shifted": st.as_of_shifted,
        "as_of_raw_idx": st.as_of_raw_idx,
        "initial_total": round(st.initial_total, 2),
        "total_injected": round(st.total_injected, 2),
        "effective_leverage": lev_out,
        "cashflow_events": st.cashflow_records,
        "bucket_snapshots": bucket_snapshots,
        "rebalance_stats": rebal_stats,
    }
    return MultiBucketResult(
        equity=eq_out,
        position=pos_out,
        effective_leverage=lev_out,
        trades=st.trades,
        final_cash=st.cash.copy(),
        final_units=st.units.copy(),
        final_avg_cost=list(st.avg_cost),
        rebalance_stats=rebal_stats,
        overlay_lines=all_overlays,
        sub_indicators=all_subs,
        end_states=end_states,
        tomorrow_signals=tomorrow,
        extra=extra,
    )
