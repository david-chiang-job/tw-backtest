"""ViewerBundle JSON 內部資料契約：徹底解耦回測引擎與前端繪圖。

前端 HTML 渲染層只依賴此模組產出並驗證之 JSON 結構，不直接接觸回測核心；
未來新增策略或指標只需擴充輸出之 overlay_lines / sub_indicators / tomorrow_signals / replay。
"""

from __future__ import annotations

import json
import os
from dataclasses import asdict
from datetime import datetime, timezone
from importlib import metadata

import numpy as np

from .data import Market
from .viewer_config import PortfolioStateConfig, PresetConfig, ViewerConfig
from .viewer_engine import _compute_metrics, preset_warmup_days, run_baseline_series
from .viewer_replay import align_as_of_date, run_matched_baseline_series, simulate_preset_full, simulate_preset_replay

SCHEMA_VERSION = 1
PACKAGE = "tw-backtest"


def _framework_version() -> str:
    try:
        return metadata.version(PACKAGE)
    except metadata.PackageNotFoundError:
        return "dev"


def _round_list(arr: np.ndarray, digits: int = 2) -> list[float | None]:
    return [round(float(v), digits) if np.isfinite(v) else None for v in arr]


def _resolve_start_idx(viewer_config: ViewerConfig, presets: list[PresetConfig], market: Market) -> int:
    if viewer_config.start_date == "auto":
        warmup = max((preset_warmup_days(p) for p in presets), default=0)
        return min(warmup, len(market.dates) - 1)
    if viewer_config.start_date:
        dates_str = [str(d) for d in market.dates]
        for idx_d, ds in enumerate(dates_str):
            if ds >= viewer_config.start_date:
                return idx_d
        raise ValueError(
            f"start_date ({viewer_config.start_date}) 晚於資料最後交易日 ({dates_str[-1]})"
        )
    return 0


def _build_portfolio_state_meta(market: Market, portfolio_state: PortfolioStateConfig | None) -> dict | None:
    if portfolio_state is None:
        return None
    _, aligned_d, shifted = align_as_of_date(market.dates, portfolio_state.as_of_date)
    return {
        "as_of_date_requested": portfolio_state.as_of_date,
        "as_of_date_aligned": aligned_d,
        "as_of_date_shifted": shifted,
        "mode": portfolio_state.mode,
        "has_cashflows": bool(portfolio_state.cashflows or portfolio_state.recurring_cashflow),
    }


def _build_strategy_baseline(
    preset: PresetConfig,
    market: Market,
    viewer_config: ViewerConfig,
    start_idx: int,
    baseline_eq: np.ndarray,
) -> tuple[np.ndarray, dict | None]:
    eff_acc = preset.account or viewer_config.account
    eff_costs = preset.costs or viewer_config.costs
    has_lev_bucket = preset.kind != "tiers" and any(
        abs(float(b.leverage) - 1.0) > 1e-12 or abs(float(b.annual_drag)) > 1e-12
        for b in preset.buckets
    )
    if has_lev_bucket:
        b_eq, b_metrics, b_exp = run_matched_baseline_series(
            preset, market, eff_acc, eff_costs, start_idx=start_idx
        )
        strat_baseline = {
            "exposure": round(b_exp, 4),
            "label": f"同曝險 {b_exp:.2f}× All-in" if abs(b_exp - 1.0) > 1e-4 else "開場 All-in",
            "equity": _round_list(b_eq, 2),
            "metrics": b_metrics,
        }
        return b_eq, strat_baseline
    if eff_acc == viewer_config.account and eff_costs == viewer_config.costs:
        return baseline_eq, None
    b_eq, _ = run_baseline_series(market, eff_acc, eff_costs, start_idx=start_idx)
    return b_eq, None


def _build_replay_dict(
    preset: PresetConfig,
    market: Market,
    viewer_config: ViewerConfig,
    portfolio_state: PortfolioStateConfig | None,
    start_idx: int,
) -> dict | None:
    if portfolio_state is None:
        return None
    rep = simulate_preset_replay(
        preset,
        market,
        viewer_config.account,
        viewer_config.costs,
        portfolio_state,
        view_start_idx=start_idx,
    )
    if rep is None:
        return None
    raw_start = rep.as_of_index + start_idx
    return {
        "as_of_date_requested": rep.as_of_date_requested,
        "as_of_date_aligned": rep.as_of_date_aligned,
        "as_of_date_shifted": rep.as_of_date_shifted,
        "as_of_index": int(rep.as_of_index),
        "mode": rep.mode,
        "initial_total": rep.initial_total,
        "total_injected": rep.total_injected,
        "dates": [str(d) for d in market.dates[raw_start:]],
        "equity": _round_list(rep.equity, 2),
        "position": _round_list(rep.position, 4),
        "effective_leverage": _round_list(rep.effective_leverage, 4),
        "trades": [asdict(t) for t in rep.trades],
        "cashflow_events": rep.cashflow_events,
        "bucket_snapshots": rep.bucket_snapshots,
        "tomorrow_signals": rep.tomorrow_signals,
        "metrics": rep.metrics,
        "rebalance_stats": rep.rebalance_stats,
        "baseline": rep.baseline,
        "baseline_1x": rep.baseline_1x,
    }


def _build_strategy_entry(
    preset: PresetConfig,
    market: Market,
    viewer_config: ViewerConfig,
    view_dates: np.ndarray,
    start_idx: int,
    baseline_eq: np.ndarray,
    portfolio_state: PortfolioStateConfig | None,
) -> dict:
    res = simulate_preset_full(preset, market, viewer_config.account, viewer_config.costs, start_idx=start_idx)
    eff_acc = preset.account or viewer_config.account
    b_eq, strat_baseline = _build_strategy_baseline(preset, market, viewer_config, start_idx, baseline_eq)
    metrics = _compute_metrics(view_dates, res.equity, b_eq, res.position, res.trades, eff_acc.cash)
    replay_dict = _build_replay_dict(preset, market, viewer_config, portfolio_state, start_idx)
    eff_lev = res.effective_leverage if getattr(res, "effective_leverage", None) is not None else res.position
    strat_entry = {
        "id": preset.meta.id,
        "name": preset.meta.name,
        "group": preset.meta.group,
        "description": preset.meta.description,
        "status": preset.meta.status,
        "kind": preset.kind,
        "equity": _round_list(res.equity, 2),
        "position": _round_list(res.position, 4),
        "effective_leverage": _round_list(eff_lev, 4),
        "trades": [asdict(t) for t in res.trades],
        "overlay_lines": res.overlay_lines,
        "sub_indicators": res.sub_indicators,
        "metrics": metrics,
        "tomorrow_signals": res.tomorrow_signals,
    }
    if strat_baseline is not None:
        strat_entry["baseline"] = strat_baseline
    if replay_dict is not None:
        strat_entry["replay"] = replay_dict
    return strat_entry


def build_viewer_bundle(
    viewer_config: ViewerConfig,
    presets: list[PresetConfig],
    market: Market,
    *,
    generated_at: str | None = None,
    portfolio_state: PortfolioStateConfig | None = None,
) -> dict:
    """執行所有 Preset 並組裝標準 ViewerBundle JSON 字典。"""
    ts = generated_at or datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")
    start_idx = _resolve_start_idx(viewer_config, presets, market)
    view_dates = market.dates[start_idx:]
    baseline_eq, baseline_metrics = run_baseline_series(
        market, viewer_config.account, viewer_config.costs, start_idx=start_idx
    )
    ps_meta = _build_portfolio_state_meta(market, portfolio_state)
    strategies_out = [
        _build_strategy_entry(preset, market, viewer_config, view_dates, start_idx, baseline_eq, portfolio_state)
        for preset in presets
    ]

    meta_dict = {
        "generated_at": ts,
        "framework_version": _framework_version(),
        "start_date": str(view_dates[0]),
        "end_date": str(view_dates[-1]),
        "trading_days": int(len(view_dates)),
        "sources": {
            "price_index": asdict(market.price_index),
            "total_return": asdict(market.total_return),
            "volume": asdict(market.volume_source) if market.volume_source is not None else None,
        },
        "account": asdict(viewer_config.account),
        "costs": asdict(viewer_config.costs),
    }
    if ps_meta is not None:
        meta_dict["portfolio_state"] = ps_meta

    bundle = {
        "schema_version": SCHEMA_VERSION,
        "title": viewer_config.title,
        "meta": meta_dict,
        "prices": {
            "dates": [str(d) for d in view_dates],
            "open": _round_list(market.open[start_idx:], 2),
            "high": _round_list(market.high[start_idx:], 2),
            "low": _round_list(market.low[start_idx:], 2),
            "close": _round_list(market.close[start_idx:], 2),
            "turnover": _round_list(market.turnover[start_idx:], 2) if market.turnover is not None else None,
        },
        "baseline": {
            "equity": _round_list(baseline_eq, 2),
            "metrics": baseline_metrics,
        },
        "strategies": strategies_out,
    }
    validate_viewer_bundle(bundle)
    return bundle


def validate_viewer_bundle(bundle: dict) -> None:
    """驗證 ViewerBundle 契約完整性；不符時丟出 ValueError。"""
    if not isinstance(bundle, dict):
        raise ValueError("ViewerBundle 必須是 dict")
    if bundle.get("schema_version") != SCHEMA_VERSION:
        raise ValueError(f"不支援的 schema_version：{bundle.get('schema_version')!r}（預期 {SCHEMA_VERSION}）")
    for key in ("meta", "prices", "baseline", "strategies"):
        if key not in bundle:
            raise ValueError(f"ViewerBundle 缺少頂層欄位：{key}")

    prices = bundle["prices"]
    dates = prices.get("dates")
    if not isinstance(dates, list) or not dates:
        raise ValueError("prices.dates 必須是非空清單")
    n = len(dates)
    for col in ("open", "high", "low", "close"):
        arr = prices.get(col)
        if not isinstance(arr, list) or len(arr) != n:
            raise ValueError(f"prices.{col} 長度須與 dates ({n}) 一致")
    if prices.get("turnover") is not None and len(prices["turnover"]) != n:
        raise ValueError(f"prices.turnover 長度須與 dates ({n}) 一致")

    b_eq = bundle["baseline"].get("equity")
    if not isinstance(b_eq, list) or len(b_eq) != n:
        raise ValueError(f"baseline.equity 長度須與 dates ({n}) 一致")

    strats = bundle["strategies"]
    if not isinstance(strats, list) or not strats:
        raise ValueError("strategies 必須包含至少一套策略")
    seen: set[str] = set()
    for i, s in enumerate(strats):
        for req in ("id", "name", "equity", "position", "trades", "metrics", "tomorrow_signals"):
            if req not in s:
                raise ValueError(f"strategies[{i}] 缺少必要欄位：{req}")
        sid = s["id"]
        if sid in seen:
            raise ValueError(f"strategies 包含重複 id：{sid!r}")
        seen.add(sid)
        if len(s["equity"]) != n or len(s["position"]) != n:
            raise ValueError(f"策略 {sid!r} 的 equity/position 長度須與 dates ({n}) 一致")
        if "replay" in s and s["replay"] is not None:
            rep = s["replay"]
            rdates = rep.get("dates")
            if not isinstance(rdates, list) or not rdates:
                raise ValueError(f"策略 {sid!r} 的 replay.dates 必須是非空清單")
            rn = len(rdates)
            if len(rep.get("equity", [])) != rn or len(rep.get("position", [])) != rn:
                raise ValueError(f"策略 {sid!r} 的 replay equity/position 長度須與 replay.dates ({rn}) 一致")


def write_viewer_bundle(bundle: dict, path: str) -> str:
    """將 ViewerBundle 寫成 UTF-8 JSON 檔。"""
    validate_viewer_bundle(bundle)
    out = os.path.abspath(path)
    parent = os.path.dirname(out)
    if parent:
        os.makedirs(parent, exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        json.dump(bundle, f, ensure_ascii=False, separators=(",", ":"))
    return out
