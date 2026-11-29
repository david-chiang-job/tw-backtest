"""Viewer 輸入契約：解析 viewer.toml 與 presets 資料夾內的獨立 Preset TOML。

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


@dataclass(frozen=True)
class RebalanceSpec:
    mode: str = "none"  # 目前支援 "none"（純獨立資金池）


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


ENTRY_TYPES = ("ma_below", "drawdown_below", "drawdown_rebound")
EXIT_TYPES = ("hold", "trailing_stop", "right_shoulder_breakdown", "ma_above")
FILL_MODES = ("touch", "close_next_open")
REBALANCE_MODES = ("none",)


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


def load_viewer_config(
    config_path: str,
    *,
    data_dir: str | None = None,
    presets_dir: str | None = None,
    output_html: str | None = None,
) -> ViewerConfig:
    """讀入 viewer.toml，並套用命令列路徑覆蓋。"""
    abs_cfg = os.path.abspath(config_path)
    base_dir = os.path.dirname(abs_cfg)
    with open(abs_cfg, "rb") as f:
        raw = tomllib.load(f)
    if not isinstance(raw, dict):
        raise ConfigError("viewer 設定檔根節點必須是表")

    known_top = {"title", "start_date", "data", "presets", "output", "account", "costs"}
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
            try:
                date.fromisoformat(sd_clean)
            except ValueError as exc:
                raise ConfigError(f"start_date 格式錯誤（須為 'auto' 或 YYYY-MM-DD）：{sd_clean!r}") from exc
            start_date_val = sd_clean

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
        bucket = BucketSpec(name=meta.name, weight=1.0, entry=entry, exit=exit_rule, reentry=reentry)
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
    buckets = []
    total_w = 0.0
    for idx, b in enumerate(b_raw):
        where = f"{source_name} [[buckets]][{idx}]"
        if not isinstance(b, dict):
            raise ConfigError(f"{where} 必須是表")
        b_name = str(b.get("name") or f"桶 {idx + 1}").strip()
        w = _check_num(b.get("weight"), "weight", where)
        if not 0.0 < w <= 1.0:
            raise ConfigError(f"{where}：weight 必須介於 (0, 1]（目前 {w!r}）")
        total_w += w
        if "entry" not in b:
            raise ConfigError(f"{where}：缺少 entry")
        entry = _validate_entry_rule(b["entry"], f"{where}.entry")
        exit_rule = _validate_exit_rule(b.get("exit", {"type": "hold"}), f"{where}.exit")
        reentry = _validate_entry_rule(b["reentry"], f"{where}.reentry") if "reentry" in b else None
        buckets.append(BucketSpec(name=b_name, weight=w, entry=entry, exit=exit_rule, reentry=reentry))
    if abs(total_w - 1.0) > 1e-6:
        raise ConfigError(f"Preset {source_name}：所有 [[buckets]] 的 weight 總和必須為 1.0（目前 {total_w:.6f}）")

    reb_raw = raw.get("rebalance", {})
    if not isinstance(reb_raw, dict):
        raise ConfigError(f"Preset {source_name}：[rebalance] 必須是表")
    reb_mode = reb_raw.get("mode", "none")
    if reb_mode not in REBALANCE_MODES:
        raise ConfigError(
            f"Preset {source_name}：[rebalance].mode 只能是 {' 或 '.join(REBALANCE_MODES)}（目前 {reb_mode!r}）"
        )

    return PresetConfig(
        meta=meta,
        kind="portfolio",
        source_name=source_name,
        account=account,
        costs=costs,
        buckets=tuple(buckets),
        rebalance=RebalanceSpec(mode=reb_mode),
    )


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
