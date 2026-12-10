"""Viewer 單桶嚴格因果指標小工具與序列預計算模組。"""

from __future__ import annotations

import numpy as np

from . import ta
from .indicators import INDICATORS
from .viewer_config import BucketSpec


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
