"""Viewer 輸入契約：解析 viewer.toml、presets 資料夾與選填 portfolio_state.toml。

與大範圍掃參設定（examples/basic.toml）分離，專供定案單策略或多桶組合使用；
不綁定任何私人儲存庫或固定目錄，所有路徑皆由外部 viewer.toml 或命令列覆蓋指定。
"""

from __future__ import annotations

import glob
import os
import tomllib
from dataclasses import dataclass, field
from datetime import date

from . import synthetic
from .config import Account, ConfigError, Costs, _check_account, _check_costs, _is_num, _parse_table, parse_config


@dataclass(frozen=True)
class ViewerCosts:
    buy_fee: float = 0.00049875
    sell_fee: float = 0.00049875
    sell_tax: float = 0.001
    slippage: float = 0.0

    def to_core_costs(self) -> Costs:
        return Costs(buy_fee=self.buy_fee, sell_fee=self.sell_fee, sell_tax=self.sell_tax)


@dataclass(frozen=True)
class ViewerDataConfig:
    dir: str = "."
    price_index: str = synthetic.PRICE_FILE
    total_return: str = synthetic.TOTAL_RETURN_FILE
    volume: str | None = None


@dataclass(frozen=True)
class ViewerConfig:
    data: ViewerDataConfig
    presets_dir: str
    output_html: str
    account: Account = field(default_factory=Account)
    costs: ViewerCosts = field(default_factory=ViewerCosts)
    title: str = "tw-backtest Viewer"
    config_dir: str = "."
    start_date: str | None = None
    portfolio_state: str | None = None


@dataclass(frozen=True)
class PresetMeta:
    id: str
    name: str
    group: str = "預設"
    description: str = ""
    status: str = "active"
    order: int = 100


@dataclass(frozen=True)
class BucketSpec:
    name: str
    weight: float
    entry: dict
    exit: dict = field(default_factory=lambda: {"type": "hold"})
    reentry: dict | None = None
    leverage: float = 1.0
    annual_drag: float = 0.0
    symbol: str | None = None
    fill_priority: int | None = None
    guardrail_target: str | None = None
    reentry_switch: str = "none"


@dataclass(frozen=True)
class RebalanceSpec:
    mode: str = "none"  # "none" | "flow_only" | "funnel_guardrail"
    core_cash_mode: str = "wait_entry"  # "wait_entry" | "buy_now"
    guardrail_band: float = 0.10
    check_schedule: str = "month_start"  # "month_start" | "payday" | "daily"


@dataclass(frozen=True)
class PresetConfig:
    meta: PresetMeta
    kind: str  # "tiers" | "state_machine" | "portfolio"
    source_name: str
    account: Account | None = None
    costs: ViewerCosts | None = None
    core_config: object | None = None  # kind == "tiers" 時為 twbacktest.config.Config
    buckets: tuple[BucketSpec, ...] = ()
    rebalance: RebalanceSpec = field(default_factory=RebalanceSpec)


@dataclass(frozen=True)
class BucketStateInput:
    name: str
    invested: float | None = None
    units: float | None = None
    cash: float = 0.0
    avg_cost: float | None = None
    unrealized_return: float | None = None
    peak_close: float | None = None
    exited_once: bool = False
    armed: bool = False
    trough_close: float | None = None
    signal_anchor: str | None = None
    orphan_position_policy: str | None = None
    signal_entry_price: float | None = None
    signal_entry_date: str | None = None


@dataclass(frozen=True)
class CashflowEvent:
    date: str
    amount: float
    note: str = ""


@dataclass(frozen=True)
class RecurringCashflow:
    amount: float
    day_of_month: int = 1


@dataclass(frozen=True)
class PortfolioStateConfig:
    as_of_date: str
    mode: str  # "simple" | "buckets"
    total_invested: float | None = None
    total_cash: float | None = None
    unrealized_return: float | None = None
    buckets: tuple[BucketStateInput, ...] = ()
    target_presets: tuple[str, ...] = ()
    cashflows: tuple[CashflowEvent, ...] = ()
    recurring_cashflow: RecurringCashflow | None = None
    source_path: str | None = None
    signal_anchor: str = "inherit_strategy"
    orphan_position_policy: str = "fallback_cost_basis"


ENTRY_TYPES = ("ma_below", "drawdown_below", "drawdown_rebound", "rvol_ma_ladder", "band_rebalance")
EXIT_TYPES = ("hold", "trailing_stop", "right_shoulder_breakdown", "ma_above", "gain_graduate")
FILL_MODES = ("touch", "close_next_open")
REBALANCE_MODES = ("none", "flow_only", "funnel_guardrail")
SIGNAL_ANCHOR_MODES = ("inherit_strategy", "cost_basis", "manual")
ORPHAN_POSITION_POLICIES = ("fallback_cost_basis", "immediate_trailing")
CORE_CASH_MODES = ("wait_entry", "buy_now")
CHECK_SCHEDULES = ("month_start", "payday", "daily")


def _check_viewer_costs(v: ViewerCosts) -> str | None:
    base_err = _check_costs(v.to_core_costs())
    if base_err:
        return base_err
    if not 0.0 <= v.slippage < 0.5:
        return f"slippage 必須在 0 到 0.5 之間（目前 {v.slippage!r}）"
    return None


def _parse_viewer_costs(raw: dict) -> ViewerCosts:
    return _parse_table(raw, "costs", ViewerCosts, _check_viewer_costs)


def _resolve_path(base_dir: str, path_value: str) -> str:
    if os.path.isabs(path_value):
        return path_value
    return os.path.normpath(os.path.join(base_dir, path_value))


def _check_iso_date(val, field_name: str, where: str) -> str:
    if not isinstance(val, str) or not val.strip():
        raise ConfigError(f"{where}：{field_name} 必須為 YYYY-MM-DD 格式字串（目前 {val!r}）")
    s = val.strip()
    try:
        date.fromisoformat(s)
    except ValueError as exc:
        raise ConfigError(f"{where}：{field_name} 格式錯誤（須為 YYYY-MM-DD）：{s!r}") from exc
    return s


def load_viewer_config(
    config_path: str,
    *,
    data_dir: str | None = None,
    presets_dir: str | None = None,
    output_html: str | None = None,
    portfolio_state: str | None = None,
) -> ViewerConfig:
    """讀入 viewer.toml，並套用命令列路徑覆蓋。"""
    abs_cfg = os.path.abspath(config_path)
    base_dir = os.path.dirname(abs_cfg)
    with open(abs_cfg, "rb") as f:
        raw = tomllib.load(f)
    if not isinstance(raw, dict):
        raise ConfigError("viewer 設定檔根節點必須是表")

    known_top = {"title", "start_date", "portfolio_state", "data", "presets", "output", "account", "costs"}
    extra_top = set(raw) - known_top
    if extra_top:
        raise ConfigError(f"viewer 設定檔不認得的區段：{sorted(extra_top)}")

    title = raw.get("title", "tw-backtest Viewer")
    if not isinstance(title, str) or not title.strip():
        raise ConfigError("title 必須是非空字串")

    start_date_val: str | None = None
    if "start_date" in raw and raw["start_date"] is not None:
        raw_sd = raw["start_date"]
        if not isinstance(raw_sd, str) or not raw_sd.strip():
            raise ConfigError("start_date 必須為 'auto' 或 YYYY-MM-DD 格式字串")
        sd_clean = raw_sd.strip()
        if sd_clean.lower() == "auto":
            start_date_val = "auto"
        else:
            start_date_val = _check_iso_date(sd_clean, "start_date", "viewer.toml")

    ps_path: str | None = None
    if portfolio_state is not None:
        ps_path = os.path.abspath(portfolio_state)
    elif "portfolio_state" in raw and raw["portfolio_state"] is not None:
        raw_ps = raw["portfolio_state"]
        if not isinstance(raw_ps, str) or not raw_ps.strip():
            raise ConfigError("portfolio_state 必須是非空路徑字串")
        ps_path = _resolve_path(base_dir, raw_ps.strip())

    d_raw = raw.get("data", {})
    if not isinstance(d_raw, dict):
        raise ConfigError("[data] 必須是表")
    extra_d = set(d_raw) - {"dir", "price_index", "total_return", "volume"}
    if extra_d:
        raise ConfigError(f"[data] 不認得的鍵：{sorted(extra_d)}")
    d_dir = os.path.abspath(data_dir) if data_dir else _resolve_path(base_dir, str(d_raw.get("dir", ".")))
    vol_name = d_raw.get("volume")
    if vol_name is not None and not isinstance(vol_name, str):
        raise ConfigError("[data].volume 必須是字串")
    data_cfg = ViewerDataConfig(
        dir=d_dir,
        price_index=str(d_raw.get("price_index", synthetic.PRICE_FILE)),
        total_return=str(d_raw.get("total_return", synthetic.TOTAL_RETURN_FILE)),
        volume=vol_name,
    )

    p_raw = raw.get("presets", {})
    if not isinstance(p_raw, dict):
        raise ConfigError("[presets] 必須是表")
    extra_p = set(p_raw) - {"dir"}
    if extra_p:
        raise ConfigError(f"[presets] 不認得的鍵：{sorted(extra_p)}")
    if presets_dir:
        resolved_presets = os.path.abspath(presets_dir)
    else:
        if "dir" not in p_raw:
            raise ConfigError("缺少 [presets].dir（或請由命令列提供 --presets-dir）")
        resolved_presets = _resolve_path(base_dir, str(p_raw["dir"]))

    o_raw = raw.get("output", {})
    if not isinstance(o_raw, dict):
        raise ConfigError("[output] 必須是表")
    extra_o = set(o_raw) - {"html"}
    if extra_o:
        raise ConfigError(f"[output] 不認得的鍵：{sorted(extra_o)}")
    if output_html:
        resolved_output = os.path.abspath(output_html)
    else:
        if "html" not in o_raw:
            raise ConfigError("缺少 [output].html（或請由命令列提供 --output）")
        resolved_output = _resolve_path(base_dir, str(o_raw["html"]))

    account = _parse_table(raw.get("account", {}), "account", Account, _check_account)
    costs = _parse_viewer_costs(raw.get("costs", {}))

    return ViewerConfig(
        data=data_cfg,
        presets_dir=resolved_presets,
        output_html=resolved_output,
        account=account,
        costs=costs,
        title=title.strip(),
        config_dir=base_dir,
        start_date=start_date_val,
        portfolio_state=ps_path,
    )


def _check_pos_int(val, name: str, where: str, min_val: int = 1) -> int:
    if isinstance(val, bool) or not isinstance(val, int) or val < min_val:
        raise ConfigError(f"{where}：{name} 必須是 >= {min_val} 的整數（目前 {val!r}）")
    return val


def _check_num(val, name: str, where: str) -> float:
    if not _is_num(val):
        raise ConfigError(f"{where}：{name} 必須是數字（目前 {val!r}）")
    return float(val)


def _check_fill_mode(rule: dict, where: str, default: str = "touch") -> str:
    mode = rule.get("fill", default)
    if mode not in FILL_MODES:
        raise ConfigError(f"{where}：fill 只能是 {' 或 '.join(FILL_MODES)}（目前 {mode!r}）")
    if "band" in rule:
        band = rule["band"]
        if (
            not isinstance(band, list)
            or len(band) != 2
            or not all(_is_num(x) for x in band)
            or not (0.0 <= float(band[0]) <= float(band[1]) <= 1.0)
        ):
            raise ConfigError(f"{where}：band 必須是 [下, 上] 且滿足 0 <= 下 <= 上 <= 1（目前 {band!r}）")
    return mode


def _validate_entry_rule(rule: dict, where: str) -> dict:
    if not isinstance(rule, dict):
        raise ConfigError(f"{where} 必須是表")
    rtype = rule.get("type")
    if rtype not in ENTRY_TYPES:
        raise ConfigError(f"{where}：不認得的進場規則 type={rtype!r}（可用：{', '.join(ENTRY_TYPES)}）")
    out = dict(rule)
    if rtype == "band_rebalance":
        allowed = {"type", "target_equity_weight", "band", "check_schedule", "min_profit", "fill"}
        if set(rule) - allowed:
            raise ConfigError(f"{where}：不認得的鍵 {sorted(set(rule) - allowed)}")
        mode = rule.get("fill", "close_next_open")
        if mode != "close_next_open":
            raise ConfigError(f"{where}：band_rebalance 僅支援 fill='close_next_open'（目前 {mode!r}）")
        out["fill"] = mode
        w_tgt = _check_num(rule.get("target_equity_weight"), "target_equity_weight", where)
        if not 0.0 < w_tgt < 1.0:
            raise ConfigError(f"{where}：target_equity_weight 須介於 (0, 1)（目前 {w_tgt!r}）")
        b_val = _check_num(rule.get("band"), "band", where)
        if not 0.0 < b_val < 1.0:
            raise ConfigError(f"{where}：band 須介於 (0, 1)（目前 {b_val!r}）")
        if w_tgt - b_val < -1e-12 or w_tgt + b_val > 1.0 + 1e-12:
            raise ConfigError(
                f"{where}：target_equity_weight ± band 必須落在 [0, 1] 範圍內（目前 {w_tgt!r} ± {b_val!r}）"
            )
        sched = rule.get("check_schedule", "month_start")
        if sched not in CHECK_SCHEDULES:
            raise ConfigError(
                f"{where}：check_schedule 只能是 {'、'.join(CHECK_SCHEDULES)}（目前 {sched!r}）"
            )
        out["check_schedule"] = sched
        mp = _check_num(rule.get("min_profit", 0.0), "min_profit", where)
        if mp < 0.0:
            raise ConfigError(f"{where}：min_profit 不可小於 0（嚴守零停損硬約束，目前 {mp!r}）")
        out["min_profit"] = mp
        return out

    out["fill"] = _check_fill_mode(rule, where, default="touch")

    if rtype == "ma_below":
        allowed = {"type", "days", "threshold", "fill", "band"}
        if set(rule) - allowed:
            raise ConfigError(f"{where}：不認得的鍵 {sorted(set(rule) - allowed)}")
        _check_pos_int(rule.get("days"), "days", where)
        th = _check_num(rule.get("threshold"), "threshold", where)
        if not -0.95 < th < 1.0:
            raise ConfigError(f"{where}：threshold 須介於 -0.95 與 1.0 之間（目前 {th!r}）")
    elif rtype == "drawdown_below":
        allowed = {"type", "lookback", "drawdown", "fill", "band"}
        if set(rule) - allowed:
            raise ConfigError(f"{where}：不認得的鍵 {sorted(set(rule) - allowed)}")
        _check_pos_int(rule.get("lookback"), "lookback", where, min_val=2)
        dd = _check_num(rule.get("drawdown"), "drawdown", where)
        if not -0.95 < dd < 0.0:
            raise ConfigError(f"{where}：drawdown 必須為負數且 > -0.95（目前 {dd!r}）")
    elif rtype == "drawdown_rebound":
        allowed = {"type", "lookback", "drawdown", "rebound", "atr_window", "atr_min_ratio", "fill", "band"}
        if set(rule) - allowed:
            raise ConfigError(f"{where}：不認得的鍵 {sorted(set(rule) - allowed)}")
        _check_pos_int(rule.get("lookback"), "lookback", where, min_val=2)
        dd = _check_num(rule.get("drawdown"), "drawdown", where)
        if not -0.95 < dd < 0.0:
            raise ConfigError(f"{where}：drawdown 必須為負數且 > -0.95（目前 {dd!r}）")
        rb = _check_num(rule.get("rebound"), "rebound", where)
        if not 0.0 < rb < 1.0:
            raise ConfigError(f"{where}：rebound 必須為正數且 < 1.0（目前 {rb!r}）")
        if "atr_window" in rule or "atr_min_ratio" in rule:
            _check_pos_int(rule.get("atr_window", 14), "atr_window", where)
            r_atr = _check_num(rule.get("atr_min_ratio", 0.0), "atr_min_ratio", where)
            if r_atr < 0.0:
                raise ConfigError(f"{where}：atr_min_ratio 不可小於 0")
    elif rtype == "rvol_ma_ladder":
        allowed = {"type", "ma_days", "vol_window", "rungs", "fill", "band"}
        if set(rule) - allowed:
            raise ConfigError(f"{where}：不認得的鍵 {sorted(set(rule) - allowed)}")
        _check_pos_int(rule.get("ma_days"), "ma_days", where, min_val=2)
        _check_pos_int(rule.get("vol_window"), "vol_window", where, min_val=5)
        rungs_raw = rule.get("rungs")
        if not isinstance(rungs_raw, list) or not rungs_raw:
            raise ConfigError(f"{where}：rungs 必須是非空清單")
        parsed_rungs = []
        seen_k = set()
        frac_sum = 0.0
        for ridx, rg in enumerate(rungs_raw):
            rw = f"{where}.rungs[{ridx}]"
            if not isinstance(rg, dict):
                raise ConfigError(f"{rw} 必須是表")
            extra_rg = set(rg) - {"k_sigma", "fraction"}
            if extra_rg:
                raise ConfigError(f"{rw}：不認得的鍵 {sorted(extra_rg)}")
            ks = _check_num(rg.get("k_sigma"), "k_sigma", rw)
            if ks >= 0.0:
                raise ConfigError(f"{rw}：k_sigma 必須為負數（目前 {ks!r}）")
            if ks in seen_k:
                raise ConfigError(f"{rw}：重複的 k_sigma={ks!r}")
            seen_k.add(ks)
            fr = _check_num(rg.get("fraction"), "fraction", rw)
            if not 0.0 < fr <= 1.0:
                raise ConfigError(f"{rw}：fraction 須介於 (0, 1]（目前 {fr!r}）")
            frac_sum += fr
            parsed_rungs.append({"k_sigma": ks, "fraction": fr})
        if abs(frac_sum - 1.0) > 1e-6:
            raise ConfigError(f"{where}：rungs 的 fraction 總和必須為 1.0（目前 {frac_sum:.6f}）")
        # 由淺到深排序（k_sigma 由大到小，例如 -9.0 在 -14.0 之前）
        parsed_rungs.sort(key=lambda x: x["k_sigma"], reverse=True)
        out["rungs"] = parsed_rungs
    return out


def _validate_exit_rule(rule: dict, where: str) -> dict:
    if not isinstance(rule, dict):
        raise ConfigError(f"{where} 必須是表")
    rtype = rule.get("type", "hold")
    if rtype not in EXIT_TYPES:
        raise ConfigError(f"{where}：不認得的出場規則 type={rtype!r}（可用：{', '.join(EXIT_TYPES)}）")
    out = dict(rule)
    out["type"] = rtype

    if rtype == "hold":
        if set(rule) - {"type"}:
            raise ConfigError(f"{where}：hold 不接受額外鍵 {sorted(set(rule) - {'type'})}")
        return out

    if rtype == "gain_graduate":
        allowed = {"type", "target_gain", "graduate_target", "min_profit", "fill", "band"}
        if set(rule) - allowed:
            raise ConfigError(f"{where}：不認得的鍵 {sorted(set(rule) - allowed)}")
        out["fill"] = _check_fill_mode(rule, where, default="touch")
        tg = _check_num(rule.get("target_gain"), "target_gain", where)
        if tg <= 0.0:
            raise ConfigError(f"{where}：target_gain 必須 > 0（目前 {tg!r}）")
        gt_name = rule.get("graduate_target")
        if not isinstance(gt_name, str) or not gt_name.strip():
            raise ConfigError(f"{where}：graduate_target 必須是非空桶名字串")
        out["graduate_target"] = gt_name.strip()
        if "min_profit" in rule:
            _check_num(rule["min_profit"], "min_profit", where)
        else:
            out["min_profit"] = 0.0
        return out

    if rtype == "trailing_stop":
        allowed = {"type", "activate_gain", "pullback", "min_profit", "fill", "band"}
        if set(rule) - allowed:
            raise ConfigError(f"{where}：不認得的鍵 {sorted(set(rule) - allowed)}")
        out["fill"] = _check_fill_mode(rule, where, default="touch")
        ag = _check_num(rule.get("activate_gain"), "activate_gain", where)
        if ag <= 0.0:
            raise ConfigError(f"{where}：activate_gain 必須 > 0（目前 {ag!r}）")
        pb = _check_num(rule.get("pullback"), "pullback", where)
        if not 0.0 < pb < 1.0:
            raise ConfigError(f"{where}：pullback 須介於 0 與 1 之間（目前 {pb!r}）")
        if "min_profit" in rule:
            _check_num(rule["min_profit"], "min_profit", where)
    elif rtype == "right_shoulder_breakdown":
        allowed = {
            "type",
            "ma_days",
            "lookback_peak",
            "min_drawdown_from_peak",
            "max_drawdown_from_peak",
            "require_black_candle",
            "shoulder_min_gap",
            "shoulder_max_gap",
            "shoulder_rebound_min",
            "vol_window",
            "vol_ratio_min",
            "drop_sigma_window",
            "drop_sigma_min",
            "min_profit",
            "fill",
        }
        if set(rule) - allowed:
            raise ConfigError(f"{where}：不認得的鍵 {sorted(set(rule) - allowed)}")
        out["fill"] = _check_fill_mode(rule, where, default="close_next_open")
        if out["fill"] != "close_next_open":
            raise ConfigError(f"{where}：right_shoulder_breakdown 僅支援 fill='close_next_open'")
        _check_pos_int(rule.get("ma_days"), "ma_days", where, min_val=2)
        if "lookback_peak" in rule:
            _check_pos_int(rule["lookback_peak"], "lookback_peak", where, min_val=2)
        if "min_drawdown_from_peak" in rule:
            dd = _check_num(rule["min_drawdown_from_peak"], "min_drawdown_from_peak", where)
            if not -0.95 < dd <= 0.0:
                raise ConfigError(f"{where}：min_drawdown_from_peak 須介於 -0.95 與 0 之間")
        if "max_drawdown_from_peak" in rule:
            mdd = _check_num(rule["max_drawdown_from_peak"], "max_drawdown_from_peak", where)
            if not -0.95 < mdd <= 0.0:
                raise ConfigError(f"{where}：max_drawdown_from_peak 須介於 -0.95 與 0 之間")
        if "require_black_candle" in rule:
            if not isinstance(rule["require_black_candle"], bool):
                raise ConfigError(f"{where}：require_black_candle 必須為布林值")
        has_smin = "shoulder_min_gap" in rule
        has_smax = "shoulder_max_gap" in rule
        if has_smin != has_smax:
            raise ConfigError(f"{where}：shoulder_min_gap 與 shoulder_max_gap 須成對提供")
        if has_smin:
            smin = _check_pos_int(rule["shoulder_min_gap"], "shoulder_min_gap", where, min_val=1)
            smax = _check_pos_int(rule["shoulder_max_gap"], "shoulder_max_gap", where, min_val=2)
            if smin >= smax:
                raise ConfigError(f"{where}：shoulder_min_gap 必須小於 shoulder_max_gap")
        if "shoulder_rebound_min" in rule:
            if not has_smin:
                raise ConfigError(f"{where}：shoulder_rebound_min 須搭配 shoulder_min_gap / shoulder_max_gap 使用")
            srb = _check_num(rule["shoulder_rebound_min"], "shoulder_rebound_min", where)
            if srb < 0.0:
                raise ConfigError(f"{where}：shoulder_rebound_min 不可小於 0")
        if "vol_window" in rule or "vol_ratio_min" in rule:
            _check_pos_int(rule.get("vol_window", 20), "vol_window", where, min_val=2)
            vr = _check_num(rule.get("vol_ratio_min", 1.0), "vol_ratio_min", where)
            if vr <= 0.0:
                raise ConfigError(f"{where}：vol_ratio_min 必須 > 0")
        if "drop_sigma_window" in rule or "drop_sigma_min" in rule:
            _check_pos_int(rule.get("drop_sigma_window", 60), "drop_sigma_window", where, min_val=5)
            ds = _check_num(rule.get("drop_sigma_min", 1.0), "drop_sigma_min", where)
            if ds <= 0.0:
                raise ConfigError(f"{where}：drop_sigma_min 必須 > 0")
        if "min_profit" in rule:
            _check_num(rule["min_profit"], "min_profit", where)
    elif rtype == "ma_above":
        allowed = {"type", "days", "threshold", "min_profit", "fill", "band"}
        if set(rule) - allowed:
            raise ConfigError(f"{where}：不認得的鍵 {sorted(set(rule) - allowed)}")
        out["fill"] = _check_fill_mode(rule, where, default="touch")
        _check_pos_int(rule.get("days"), "days", where)
        _check_num(rule.get("threshold"), "threshold", where)
        if "min_profit" in rule:
            _check_num(rule["min_profit"], "min_profit", where)
    return out


def _parse_bucket_optional_attrs(b: dict, where: str) -> tuple[float, float, str | None, int | None, str | None]:
    lev = _check_num(b.get("leverage", 1.0), "leverage", where)
    if not 0.0 < lev <= 5.0:
        raise ConfigError(f"{where}：leverage 必須介於 (0, 5]（目前 {lev!r}）")
    drag = _check_num(b.get("annual_drag", 0.0), "annual_drag", where)
    if not 0.0 <= drag < 0.5:
        raise ConfigError(f"{where}：annual_drag 必須介於 [0, 0.5)（目前 {drag!r}）")
    sym = b.get("symbol")
    if sym is not None:
        if not isinstance(sym, str) or not sym.strip():
            raise ConfigError(f"{where}：symbol 必須是非空字串")
        sym = sym.strip()
    fp = b.get("fill_priority")
    if fp is not None:
        if isinstance(fp, bool) or not isinstance(fp, int):
            raise ConfigError(f"{where}：fill_priority 必須是整數（目前 {fp!r}）")
    gt = b.get("guardrail_target")
    if gt is not None:
        if not isinstance(gt, str) or not gt.strip():
            raise ConfigError(f"{where}：guardrail_target 必須是非空桶名字串")
        gt = gt.strip()
    return lev, drag, sym, fp, gt


def parse_preset(raw: dict, *, source_name: str) -> PresetConfig:
    """解析單一 Preset TOML 字典。"""
    if not isinstance(raw, dict):
        raise ConfigError(f"Preset {source_name}：內容必須是表")

    stem = os.path.splitext(os.path.basename(source_name))[0]
    m_raw = raw.get("meta", {})
    if not isinstance(m_raw, dict):
        raise ConfigError(f"Preset {source_name}：[meta] 必須是表")
    extra_m = set(m_raw) - {"id", "name", "group", "description", "status", "order"}
    if extra_m:
        raise ConfigError(f"Preset {source_name}：[meta] 不認得的鍵：{sorted(extra_m)}")

    pid = str(m_raw.get("id") or stem).strip()
    pname = str(m_raw.get("name") or pid).strip()
    pgroup = str(m_raw.get("group") or "預設").strip()
    pdesc = str(m_raw.get("description") or "").strip()
    pstatus = str(m_raw.get("status") or "active").strip()
    porder = m_raw.get("order", 100)
    if isinstance(porder, bool) or not isinstance(porder, int):
        raise ConfigError(f"Preset {source_name}：[meta].order 必須是整數")
    meta = PresetMeta(id=pid, name=pname, group=pgroup, description=pdesc, status=pstatus, order=porder)

    account = (
        _parse_table(raw["account"], "account", Account, _check_account)
        if "account" in raw
        else None
    )
    costs = _parse_viewer_costs(raw["costs"]) if "costs" in raw else None

    has_tiers = "tiers" in raw
    has_sm = "entry" in raw
    has_buckets = "buckets" in raw
    modes = sum([has_tiers, has_sm, has_buckets])
    if modes != 1:
        raise ConfigError(
            f"Preset {source_name}：必須恰好使用一種策略定義（[[tiers]]、[entry]/[exit]、或 [[buckets]]）"
        )

    if has_tiers:
        core_dict = {k: v for k, v in raw.items() if k in ("tiers", "fill", "account", "costs")}
        if "costs" in core_dict and isinstance(core_dict["costs"], dict):
            core_dict["costs"] = {k: v for k, v in core_dict["costs"].items() if k != "slippage"}
        core_cfg = parse_config(core_dict)
        return PresetConfig(
            meta=meta,
            kind="tiers",
            source_name=source_name,
            account=account,
            costs=costs,
            core_config=core_cfg,
        )

    if has_sm:
        entry = _validate_entry_rule(raw["entry"], f"{source_name} [entry]")
        exit_rule = _validate_exit_rule(raw.get("exit", {"type": "hold"}), f"{source_name} [exit]")
        reentry = (
            _validate_entry_rule(raw["reentry"], f"{source_name} [reentry]")
            if "reentry" in raw
            else None
        )
        lev, drag, sym, fp, _ = _parse_bucket_optional_attrs(raw, f"{source_name}")
        bucket = BucketSpec(
            name=meta.name,
            weight=1.0,
            entry=entry,
            exit=exit_rule,
            reentry=reentry,
            leverage=lev,
            annual_drag=drag,
            symbol=sym,
            fill_priority=fp,
        )
        return PresetConfig(
            meta=meta,
            kind="state_machine",
            source_name=source_name,
            account=account,
            costs=costs,
            buckets=(bucket,),
        )

    # portfolio (multi-bucket)
    b_raw = raw["buckets"]
    if not isinstance(b_raw, list) or not b_raw:
        raise ConfigError(f"Preset {source_name}：[[buckets]] 必須是非空清單")
    allowed_b_keys = {
        "name",
        "weight",
        "entry",
        "exit",
        "reentry",
        "leverage",
        "annual_drag",
        "symbol",
        "fill_priority",
        "guardrail_target",
        "reentry_switch",
    }
    buckets: list[BucketSpec] = []
    seen_bnames: set[str] = set()
    total_w = 0.0
    for idx, b in enumerate(b_raw):
        where = f"{source_name} [[buckets]][{idx}]"
        if not isinstance(b, dict):
            raise ConfigError(f"{where} 必須是表")
        extra_b = set(b) - allowed_b_keys
        if extra_b:
            raise ConfigError(f"{where}：不認得的鍵 {sorted(extra_b)}")
        b_name = str(b.get("name") or f"桶 {idx + 1}").strip()
        if b_name in seen_bnames:
            raise ConfigError(f"{where}：重複的桶名 {b_name!r}")
        seen_bnames.add(b_name)
        w = _check_num(b.get("weight"), "weight", where)
        if not 0.0 < w <= 1.0:
            raise ConfigError(f"{where}：weight 必須介於 (0, 1]（目前 {w!r}）")
        total_w += w
        if "entry" not in b:
            raise ConfigError(f"{where}：缺少 entry")
        entry = _validate_entry_rule(b["entry"], f"{where}.entry")
        exit_rule = _validate_exit_rule(b.get("exit", {"type": "hold"}), f"{where}.exit")
        reentry = _validate_entry_rule(b["reentry"], f"{where}.reentry") if "reentry" in b else None
        lev, drag, sym, fp, gt = _parse_bucket_optional_attrs(b, where)
        rsw = b.get("reentry_switch", "none")
        if rsw not in ("none", "strict_profit"):
            raise ConfigError(f"{where}：reentry_switch 僅支援 'none' 或 'strict_profit'（目前 {rsw!r}）")
        buckets.append(
            BucketSpec(
                name=b_name,
                weight=w,
                entry=entry,
                exit=exit_rule,
                reentry=reentry,
                leverage=lev,
                annual_drag=drag,
                symbol=sym,
                fill_priority=fp,
                guardrail_target=gt,
                reentry_switch=rsw,
            )
        )
    if abs(total_w - 1.0) > 1e-6:
        raise ConfigError(f"Preset {source_name}：所有 [[buckets]] 的 weight 總和必須為 1.0（目前 {total_w:.6f}）")
    for b in buckets:
        if b.guardrail_target is not None:
            if b.guardrail_target not in seen_bnames:
                raise ConfigError(
                    f"Preset {source_name}：桶 {b.name!r} 的 guardrail_target={b.guardrail_target!r} 不存在於 [[buckets]]"
                )
            if b.guardrail_target == b.name:
                raise ConfigError(f"Preset {source_name}：桶 {b.name!r} 的 guardrail_target 不可指向自己")
        if b.exit.get("type") == "gain_graduate":
            grad_t = b.exit["graduate_target"]
            if grad_t not in seen_bnames:
                raise ConfigError(
                    f"Preset {source_name}：桶 {b.name!r} 的 graduate_target={grad_t!r} 不存在於 [[buckets]]"
                )
            if grad_t == b.name:
                raise ConfigError(f"Preset {source_name}：桶 {b.name!r} 的 graduate_target 不可指向自己")

    reb_raw = raw.get("rebalance", {})
    if not isinstance(reb_raw, dict):
        raise ConfigError(f"Preset {source_name}：[rebalance] 必須是表")
    extra_reb = set(reb_raw) - {"mode", "core_cash_mode", "guardrail_band", "check_schedule"}
    if extra_reb:
        raise ConfigError(f"Preset {source_name}：[rebalance] 不認得的鍵：{sorted(extra_reb)}")
    reb_mode = reb_raw.get("mode", "none")
    if reb_mode not in REBALANCE_MODES:
        raise ConfigError(
            f"Preset {source_name}：[rebalance].mode 只能是 {'、'.join(REBALANCE_MODES)}（目前 {reb_mode!r}）"
        )
    core_cash_mode = reb_raw.get("core_cash_mode", "wait_entry")
    if core_cash_mode not in CORE_CASH_MODES:
        raise ConfigError(
            f"Preset {source_name}：[rebalance].core_cash_mode 只能是 {'、'.join(CORE_CASH_MODES)}（目前 {core_cash_mode!r}）"
        )
    guardrail_band = _check_num(reb_raw.get("guardrail_band", 0.10), "guardrail_band", f"{source_name} [rebalance]")
    if not 0.0 < guardrail_band < 1.0:
        raise ConfigError(f"Preset {source_name}：[rebalance].guardrail_band 須介於 (0, 1)（目前 {guardrail_band!r}）")
    check_schedule = reb_raw.get("check_schedule", "month_start")
    if check_schedule not in CHECK_SCHEDULES:
        raise ConfigError(
            f"Preset {source_name}：[rebalance].check_schedule 只能是 {'、'.join(CHECK_SCHEDULES)}（目前 {check_schedule!r}）"
        )

    return PresetConfig(
        meta=meta,
        kind="portfolio",
        source_name=source_name,
        account=account,
        costs=costs,
        buckets=tuple(buckets),
        rebalance=RebalanceSpec(
            mode=reb_mode,
            core_cash_mode=core_cash_mode,
            guardrail_band=guardrail_band,
            check_schedule=check_schedule,
        ),
    )


def parse_portfolio_state(raw: dict, *, source_path: str | None = None) -> PortfolioStateConfig:
    """解析外部 portfolio_state.toml 字典（支援簡易總額模式與進階逐桶模式）。"""
    where = source_path or "portfolio_state.toml"
    if not isinstance(raw, dict):
        raise ConfigError(f"{where}：根節點必須是表")

    known = {
        "as_of_date",
        "total_invested",
        "total_cash",
        "unrealized_return",
        "buckets",
        "target_presets",
        "cashflows",
        "recurring_cashflow",
        "signal_anchor",
        "orphan_position_policy",
    }
    extra = set(raw) - known
    if extra:
        raise ConfigError(f"{where}：不認得的鍵 {sorted(extra)}")

    as_of = _check_iso_date(raw.get("as_of_date"), "as_of_date", where)

    signal_anchor = raw.get("signal_anchor", "inherit_strategy")
    if signal_anchor not in SIGNAL_ANCHOR_MODES:
        raise ConfigError(f"{where}：signal_anchor 僅支援 {SIGNAL_ANCHOR_MODES}（目前 {signal_anchor!r}）")

    orphan_policy = raw.get("orphan_position_policy", "fallback_cost_basis")
    if orphan_policy not in ORPHAN_POSITION_POLICIES:
        raise ConfigError(f"{where}：orphan_position_policy 僅支援 {ORPHAN_POSITION_POLICIES}（目前 {orphan_policy!r}）")

    has_simple = ("total_invested" in raw) or ("total_cash" in raw)
    has_buckets = "buckets" in raw
    if has_simple and has_buckets:
        raise ConfigError(f"{where}：不可同時指定簡易總額（total_invested/total_cash）與進階逐桶（[[buckets]]）")
    if not has_simple and not has_buckets:
        raise ConfigError(f"{where}：須提供簡易總額（total_invested 與 total_cash）或進階逐桶（[[buckets]]）")

    target_presets: tuple[str, ...] = ()
    if "target_presets" in raw and raw["target_presets"] is not None:
        tp = raw["target_presets"]
        if not isinstance(tp, list) or not all(isinstance(x, str) and x.strip() for x in tp):
            raise ConfigError(f"{where}：target_presets 必須是非空字串清單")
        target_presets = tuple(x.strip() for x in tp)

    cashflows: list[CashflowEvent] = []
    if "cashflows" in raw and raw["cashflows"] is not None:
        cf_raw = raw["cashflows"]
        if not isinstance(cf_raw, list):
            raise ConfigError(f"{where}：[[cashflows]] 必須是清單")
        for idx, cf in enumerate(cf_raw):
            cf_where = f"{where} [[cashflows]][{idx}]"
            if not isinstance(cf, dict):
                raise ConfigError(f"{cf_where} 必須是表")
            extra_cf = set(cf) - {"date", "amount", "note"}
            if extra_cf:
                raise ConfigError(f"{cf_where}：不認得的鍵 {sorted(extra_cf)}")
            cf_date = _check_iso_date(cf.get("date"), "date", cf_where)
            cf_amt = _check_num(cf.get("amount"), "amount", cf_where)
            if cf_amt <= 0.0:
                raise ConfigError(f"{cf_where}：amount 必須 > 0（目前 {cf_amt!r}）")
            cf_note = str(cf.get("note") or "").strip()
            cashflows.append(CashflowEvent(date=cf_date, amount=cf_amt, note=cf_note))
        cashflows.sort(key=lambda x: x.date)

    rec_cf: RecurringCashflow | None = None
    if "recurring_cashflow" in raw and raw["recurring_cashflow"] is not None:
        rc = raw["recurring_cashflow"]
        rc_where = f"{where} [recurring_cashflow]"
        if not isinstance(rc, dict):
            raise ConfigError(f"{rc_where} 必須是表")
        extra_rc = set(rc) - {"amount", "day_of_month"}
        if extra_rc:
            raise ConfigError(f"{rc_where}：不認得的鍵 {sorted(extra_rc)}")
        rc_amt = _check_num(rc.get("amount"), "amount", rc_where)
        if rc_amt <= 0.0:
            raise ConfigError(f"{rc_where}：amount 必須 > 0（目前 {rc_amt!r}）")
        dom = _check_pos_int(rc.get("day_of_month", 1), "day_of_month", rc_where, min_val=1)
        if dom > 28:
            raise ConfigError(f"{rc_where}：day_of_month 須介於 1 與 28 之間（目前 {dom!r}）")
        rec_cf = RecurringCashflow(amount=rc_amt, day_of_month=dom)

    if has_simple:
        if signal_anchor == "manual":
            raise ConfigError(f"{where}：簡易總額模式不可使用 signal_anchor = 'manual'，請改用 [[buckets]] 進階模式")
        if "total_invested" not in raw or "total_cash" not in raw:
            raise ConfigError(f"{where}：簡易總額模式須同時提供 total_invested 與 total_cash")
        tot_inv = _check_num(raw["total_invested"], "total_invested", where)
        tot_cash = _check_num(raw["total_cash"], "total_cash", where)
        if tot_inv < 0.0 or tot_cash < 0.0:
            raise ConfigError(f"{where}：total_invested 與 total_cash 不可為負數")
        if tot_inv + tot_cash <= 0.0:
            raise ConfigError(f"{where}：total_invested + total_cash 必須 > 0")
        ur: float | None = None
        if "unrealized_return" in raw and raw["unrealized_return"] is not None:
            ur = _check_num(raw["unrealized_return"], "unrealized_return", where)
            if ur <= -0.99:
                raise ConfigError(f"{where}：unrealized_return 必須 > -0.99（目前 {ur!r}）")
        return PortfolioStateConfig(
            as_of_date=as_of,
            mode="simple",
            total_invested=tot_inv,
            total_cash=tot_cash,
            unrealized_return=ur,
            target_presets=target_presets,
            cashflows=tuple(cashflows),
            recurring_cashflow=rec_cf,
            source_path=source_path,
            signal_anchor=signal_anchor,
            orphan_position_policy=orphan_policy,
        )

    # advanced buckets mode
    if "unrealized_return" in raw:
        raise ConfigError(f"{where}：進階逐桶模式請在各 [[buckets]] 項目內設定 unrealized_return 或 avg_cost")
    b_list = raw["buckets"]
    if not isinstance(b_list, list) or not b_list:
        raise ConfigError(f"{where}：[[buckets]] 必須是非空清單")
    allowed_bs = {
        "name",
        "invested",
        "units",
        "cash",
        "avg_cost",
        "unrealized_return",
        "peak_close",
        "exited_once",
        "armed",
        "trough_close",
        "signal_anchor",
        "orphan_position_policy",
        "signal_entry_price",
        "signal_entry_date",
    }
    parsed_bs: list[BucketStateInput] = []
    seen_names: set[str] = set()
    for idx, item in enumerate(b_list):
        bw = f"{where} [[buckets]][{idx}]"
        if not isinstance(item, dict):
            raise ConfigError(f"{bw} 必須是表")
        extra_bs = set(item) - allowed_bs
        if extra_bs:
            raise ConfigError(f"{bw}：不認得的鍵 {sorted(extra_bs)}")
        bname = item.get("name")
        if not isinstance(bname, str) or not bname.strip():
            raise ConfigError(f"{bw}：name 必須是非空字串")
        bname = bname.strip()
        if bname in seen_names:
            raise ConfigError(f"{bw}：重複的桶名 {bname!r}")
        seen_names.add(bname)
        has_inv = "invested" in item and item["invested"] is not None
        has_units = "units" in item and item["units"] is not None
        if has_inv and has_units:
            raise ConfigError(f"{bw}：invested 與 units 不可同時指定")
        inv_v = _check_num(item["invested"], "invested", bw) if has_inv else None
        units_v = _check_num(item["units"], "units", bw) if has_units else None
        if inv_v is not None and inv_v < 0.0:
            raise ConfigError(f"{bw}：invested 不可為負數")
        if units_v is not None and units_v < 0.0:
            raise ConfigError(f"{bw}：units 不可為負數")
        cash_v = _check_num(item.get("cash", 0.0), "cash", bw)
        if cash_v < 0.0:
            raise ConfigError(f"{bw}：cash 不可為負數")
        has_ac = "avg_cost" in item and item["avg_cost"] is not None
        has_ur = "unrealized_return" in item and item["unrealized_return"] is not None
        if has_ac and has_ur:
            raise ConfigError(f"{bw}：avg_cost 與 unrealized_return 不可同時指定")
        ac_v = _check_num(item["avg_cost"], "avg_cost", bw) if has_ac else None
        if ac_v is not None and ac_v <= 0.0:
            raise ConfigError(f"{bw}：avg_cost 必須 > 0")
        ur_v = _check_num(item["unrealized_return"], "unrealized_return", bw) if has_ur else None
        if ur_v is not None and ur_v <= -0.99:
            raise ConfigError(f"{bw}：unrealized_return 必須 > -0.99")
        pk_v = _check_num(item["peak_close"], "peak_close", bw) if ("peak_close" in item and item["peak_close"] is not None) else None
        if pk_v is not None and pk_v <= 0.0:
            raise ConfigError(f"{bw}：peak_close 必須 > 0")
        exited_once = item.get("exited_once", False)
        if not isinstance(exited_once, bool):
            raise ConfigError(f"{bw}：exited_once 必須是布林值")
        armed = item.get("armed", False)
        if not isinstance(armed, bool):
            raise ConfigError(f"{bw}：armed 必須是布林值")
        tc_v = _check_num(item["trough_close"], "trough_close", bw) if ("trough_close" in item and item["trough_close"] is not None) else None
        if tc_v is not None and tc_v <= 0.0:
            raise ConfigError(f"{bw}：trough_close 必須 > 0")
        bs_anchor = item.get("signal_anchor")
        if bs_anchor is not None and bs_anchor not in SIGNAL_ANCHOR_MODES:
            raise ConfigError(f"{bw}：signal_anchor 僅支援 {SIGNAL_ANCHOR_MODES}（目前 {bs_anchor!r}）")
        bs_orphan = item.get("orphan_position_policy")
        if bs_orphan is not None and bs_orphan not in ORPHAN_POSITION_POLICIES:
            raise ConfigError(f"{bw}：orphan_position_policy 僅支援 {ORPHAN_POSITION_POLICIES}（目前 {bs_orphan!r}）")
        has_sep = "signal_entry_price" in item and item["signal_entry_price"] is not None
        has_sed = "signal_entry_date" in item and item["signal_entry_date"] is not None
        if has_sep and has_sed:
            raise ConfigError(f"{bw}：signal_entry_price 與 signal_entry_date 不可同時指定")
        sep_v = _check_num(item["signal_entry_price"], "signal_entry_price", bw) if has_sep else None
        if sep_v is not None and sep_v <= 0.0:
            raise ConfigError(f"{bw}：signal_entry_price 必須 > 0")
        sed_v = _check_iso_date(item["signal_entry_date"], "signal_entry_date", bw) if has_sed else None
        if sed_v is not None and sed_v > as_of:
            raise ConfigError(f"{bw}：signal_entry_date ({sed_v}) 不可晚於 as_of_date ({as_of})")
        if has_sep or has_sed:
            if bs_anchor is not None and bs_anchor != "manual":
                raise ConfigError(f"{bw}：指定 signal_entry_price/signal_entry_date 時，signal_anchor 必須為 'manual'")
            bs_anchor = "manual"
        eff_anchor = bs_anchor if bs_anchor is not None else signal_anchor
        has_holding = (inv_v is not None and inv_v > 0.0) or (units_v is not None and units_v > 0.0)
        if eff_anchor == "manual" and has_holding and not (has_sep or has_sed):
            raise ConfigError(f"{bw}：signal_anchor = 'manual' 且有持倉時，須指定 signal_entry_price 或 signal_entry_date")
        parsed_bs.append(
            BucketStateInput(
                name=bname,
                invested=inv_v,
                units=units_v,
                cash=cash_v,
                avg_cost=ac_v,
                unrealized_return=ur_v,
                peak_close=pk_v,
                exited_once=exited_once,
                armed=armed,
                trough_close=tc_v,
                signal_anchor=bs_anchor,
                orphan_position_policy=bs_orphan,
                signal_entry_price=sep_v,
                signal_entry_date=sed_v,
            )
        )

    return PortfolioStateConfig(
        as_of_date=as_of,
        mode="buckets",
        buckets=tuple(parsed_bs),
        target_presets=target_presets,
        cashflows=tuple(cashflows),
        recurring_cashflow=rec_cf,
        source_path=source_path,
        signal_anchor=signal_anchor,
        orphan_position_policy=orphan_policy,
    )


def load_portfolio_state(path: str) -> PortfolioStateConfig:
    """讀入並驗證 portfolio_state.toml。"""
    abs_path = os.path.abspath(path)
    with open(abs_path, "rb") as f:
        raw = tomllib.load(f)
    return parse_portfolio_state(raw, source_path=abs_path)


def load_presets_dir(presets_dir: str) -> list[PresetConfig]:
    """掃描指定資料夾內所有 *.toml，依 (order, filename) 排序回傳。"""
    if not os.path.isdir(presets_dir):
        raise ConfigError(f"策略資料夾不存在：{presets_dir}")
    paths = sorted(glob.glob(os.path.join(presets_dir, "*.toml")))
    if not paths:
        raise ConfigError(f"策略資料夾內找不到任何 .toml：{presets_dir}")
    presets: list[PresetConfig] = []
    seen_ids: set[str] = set()
    for path in paths:
        with open(path, "rb") as f:
            raw = tomllib.load(f)
        p = parse_preset(raw, source_name=os.path.basename(path))
        if p.meta.id in seen_ids:
            raise ConfigError(f"重複的策略 id：{p.meta.id!r}（檔案 {os.path.basename(path)}）")
        seen_ids.add(p.meta.id)
        presets.append(p)
    presets.sort(key=lambda x: (x.meta.order, x.source_name))
    return presets
