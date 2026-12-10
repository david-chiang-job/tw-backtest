"""通用多桶組合模擬核心（銜接 viewer_replay 單窗重播與 Numba 批次滾動窗）。

只抽象經過多次實戰驗證的通用積木：
- 多桶獨立現金池與目標權重
- 合成槓桿（leverage）與年化費用拖累（annual_drag）
- 低頻再平衡（none / flow_only / funnel_guardrail 與 core_cash_mode）
- 嚴格零停損保本約束（min_profit >= 0）
- 支援全部 5 種進場規則與 4 種出場規則，嚴守零前瞻與零私人資料開源邊界。
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .config import Account
from .kernel import cash_growth
from .viewer_config import (
    BucketSpec,
    PortfolioStateConfig,
    PresetConfig,
    RebalanceSpec,
    ViewerCosts,
)


@dataclass(frozen=True)
class PortfolioSpec:
    """通用多桶組合規格（不含任何私人策略名稱或行情資料）。"""

    buckets: tuple[BucketSpec, ...]
    rebalance: RebalanceSpec = field(default_factory=RebalanceSpec)
    account: Account = field(default_factory=Account)
    costs: ViewerCosts = field(default_factory=ViewerCosts)
    name: str = "portfolio"

    @classmethod
    def from_preset(
        cls,
        preset: PresetConfig,
        *,
        default_account: Account | None = None,
        default_costs: ViewerCosts | None = None,
    ) -> "PortfolioSpec":
        acc = preset.account or default_account or Account()
        cst = preset.costs or default_costs or ViewerCosts()
        return cls(
            buckets=preset.buckets,
            rebalance=preset.rebalance,
            account=acc,
            costs=cst,
            name=preset.meta.name,
        )


@dataclass
class MultiBucketResult:
    """單視窗（含可選自訂基準日重播與現金流）多桶模擬完整結果。"""

    equity: np.ndarray
    position: np.ndarray
    effective_leverage: np.ndarray
    trades: list
    final_cash: np.ndarray
    final_units: np.ndarray
    final_avg_cost: list[float | None]
    rebalance_stats: dict
    overlay_lines: list[dict] = field(default_factory=list)
    sub_indicators: list[dict] = field(default_factory=list)
    end_states: list = field(default_factory=list)
    tomorrow_signals: dict = field(default_factory=dict)
    extra: dict = field(default_factory=dict)


@dataclass(frozen=True)
class BatchMultiBucketResult:
    """多視窗批次滾動窗結果（CSR 索引對齊 twbacktest.windows.Windows）。"""

    nav: np.ndarray  # [E] float64，終點淨值
    max_drawdown: np.ndarray  # [E] float64，窗口最大回撤（0..1）
    lowest: np.ndarray  # [E] float64，窗口最低收盤淨值
    first_buy: np.ndarray  # [E] int64，首筆買進交易日索引（無則 -1）
    trade_count: np.ndarray  # [E] int64，窗口累計交易筆數
    loss_sells: np.ndarray  # [E] int64，窗口累計虧損賣出筆數


def build_leveraged_nav(close: np.ndarray, leverage: float = 1.0, annual_drag: float = 0.0) -> np.ndarray:
    """建立合成槓桿淨值序列（leverage == 1 且 annual_drag == 0 時直接回傳 close 陣列）。"""
    if abs(leverage - 1.0) <= 1e-12 and abs(annual_drag) <= 1e-12:
        return np.asarray(close, dtype=np.float64)
    n = len(close)
    nav = np.empty(n, dtype=np.float64)
    nav[0] = 10.0
    daily_drag = float(annual_drag) / 252.0
    lev = float(leverage)
    for t in range(1, n):
        r1 = float(close[t]) / float(close[t - 1]) - 1.0
        r_lev = max(-0.99, lev * r1 - daily_drag)
        nav[t] = nav[t - 1] * (1.0 + r_lev)
    return nav


def leveraged_price_at(
    nav_series: np.ndarray,
    close_1x: np.ndarray,
    day_idx: int,
    price_1x: float,
    leverage: float = 1.0,
    annual_drag: float = 0.0,
) -> float:
    """由當日 1× 價位換算當日合成槓桿價格（嚴格零前視，僅用 t-1 與當日價位）。"""
    if abs(leverage - 1.0) <= 1e-12 and abs(annual_drag) <= 1e-12:
        return float(price_1x)
    if day_idx <= 0:
        return float(nav_series[0])
    r1 = float(price_1x) / float(close_1x[day_idx - 1]) - 1.0
    r_lev = max(-0.99, float(leverage) * r1 - float(annual_drag) / 252.0)
    return float(nav_series[day_idx - 1]) * (1.0 + r_lev)


def route_cash_underweight(
    amount: float,
    cash: np.ndarray,
    mv: np.ndarray,
    target_w: np.ndarray,
    exclude_idx: int = -1,
) -> np.ndarray:
    """將新現金依各桶落後目標金額比例優先導流（無落後桶時依目標權重分配）。"""
    m = len(target_w)
    out = np.zeros(m, dtype=np.float64)
    if amount <= 0.0:
        return out
    total_after = float(np.sum(cash) + np.sum(mv)) + float(amount)
    deficits = np.zeros(m, dtype=np.float64)
    for k in range(m):
        if k == exclude_idx or target_w[k] <= 0.0:
            continue
        cur = float(cash[k] + mv[k])
        d = float(target_w[k]) * total_after - cur
        if d > 0.0:
            deficits[k] = d
    s_def = float(np.sum(deficits))
    if s_def > 1e-12:
        out = float(amount) * (deficits / s_def)
    else:
        w = target_w.copy()
        if 0 <= exclude_idx < m:
            w[exclude_idx] = 0.0
        sw = float(np.sum(w))
        if sw > 0.0:
            out = float(amount) * (w / sw)
    return out


def _slice_market(market, end_len: int):
    """切片 Market 至 [:end_len] 供重播接軌歷史策略狀態機使用（零前視偏差）。"""
    from .data import Market

    return Market(
        dates=market.dates[:end_len],
        open=market.open[:end_len],
        high=market.high[:end_len],
        low=market.low[:end_len],
        close=market.close[:end_len],
        price_index=market.price_index,
        total_return=market.total_return,
        volume=market.volume[:end_len] if market.volume is not None else None,
        turnover=market.turnover[:end_len] if market.turnover is not None else None,
        transactions=market.transactions[:end_len] if market.transactions is not None else None,
        volume_source=market.volume_source,
    )


@dataclass
class _SimState:
    """單視窗多桶逐日模擬內部共用狀態容器。"""

    spec: PortfolioSpec
    market: object
    n: int
    m: int
    open_: np.ndarray
    high: np.ndarray
    low: np.ndarray
    close: np.ndarray
    dates: np.ndarray
    growth: np.ndarray
    raw_bf: float
    raw_sf: float
    raw_tax: float
    slip: float
    bf: float
    buckets: tuple[BucketSpec, ...]
    reb: RebalanceSpec
    target_w: np.ndarray
    leverages: np.ndarray
    drags: np.ndarray
    bname_to_idx: dict[str, int]
    series_list: list[dict]
    nav_list: list[np.ndarray]
    as_of_raw_idx: int
    as_of_requested: str
    as_of_aligned: str
    as_of_shifted: bool
    is_replay: bool
    daily_cf_amt: dict[int, float]
    daily_cf_notes: dict[int, list[str]]
    check_mask: np.ndarray
    band_check_masks: list[np.ndarray | None]
    loop_start: int = 0
    initial_total: float = 0.0
    cash: np.ndarray = field(init=False)
    units: np.ndarray = field(init=False)
    avg_cost: list[float | None] = field(init=False)
    signal_entry_price: list[float | None] = field(init=False)
    signal_anchor_status: list[str | None] = field(init=False)
    peak_close: list[float | None] = field(init=False)
    trailing_active: list[bool] = field(init=False)
    armed_rebound: list[bool] = field(init=False)
    trough_close: list[float | None] = field(init=False)
    has_exited_once: list[bool] = field(init=False)
    pending_buy: list[bool] = field(init=False)
    pending_buy_reason: list[str] = field(init=False)
    pending_sell: list[bool] = field(init=False)
    pending_sell_reason: list[str] = field(init=False)
    pending_guardrail_sell: np.ndarray = field(init=False)
    pending_buy_rungs: list[list[int]] = field(init=False)
    ladder_filled: list[list[bool]] = field(init=False)
    pending_band_rebal_side: list[str | None] = field(init=False)
    pending_band_rebal_amt: np.ndarray = field(init=False)
    cost_assumed: list[bool] = field(init=False)
    total_equity: np.ndarray = field(init=False)
    total_position: np.ndarray = field(init=False)
    eff_leverage: np.ndarray = field(init=False)
    buy_lines: list[np.ndarray] = field(init=False)
    sell_lines: list[np.ndarray] = field(init=False)
    cost_lines: list[np.ndarray] = field(init=False)
    trades: list = field(default_factory=list)
    cashflow_records: list[dict] = field(default_factory=list)
    stage2_sweeps: int = 0
    stage3_sells: int = 0
    total_injected: float = 0.0
    loss_sells: int = 0

    def __post_init__(self) -> None:
        self.loop_start = self.as_of_raw_idx
        self.cash = np.zeros(self.m, dtype=np.float64)
        self.units = np.zeros(self.m, dtype=np.float64)
        self.avg_cost = [None] * self.m
        self.signal_entry_price = [None] * self.m
        self.signal_anchor_status = [None] * self.m
        self.peak_close = [None] * self.m
        self.trailing_active = [False] * self.m
        self.armed_rebound = [False] * self.m
        self.trough_close = [None] * self.m
        self.has_exited_once = [False] * self.m
        self.pending_buy = [False] * self.m
        self.pending_buy_reason = [""] * self.m
        self.pending_sell = [False] * self.m
        self.pending_sell_reason = [""] * self.m
        self.pending_guardrail_sell = np.zeros(self.m, dtype=np.float64)
        self.pending_buy_rungs = [[] for _ in range(self.m)]
        self.ladder_filled = [
            [False] * len(b.entry["rungs"]) if b.entry["type"] == "rvol_ma_ladder" else []
            for b in self.buckets
        ]
        self.pending_band_rebal_side = [None] * self.m
        self.pending_band_rebal_amt = np.zeros(self.m, dtype=np.float64)
        self.cost_assumed = [False] * self.m
        self.total_equity = np.full(self.n, np.nan, dtype=np.float64)
        self.total_position = np.full(self.n, np.nan, dtype=np.float64)
        self.eff_leverage = np.full(self.n, np.nan, dtype=np.float64)
        self.buy_lines = [np.full(self.n, np.nan, dtype=np.float64) for _ in range(self.m)]
        self.sell_lines = [np.full(self.n, np.nan, dtype=np.float64) for _ in range(self.m)]
        self.cost_lines = [np.full(self.n, np.nan, dtype=np.float64) for _ in range(self.m)]


def _apply_replay_simple(st: _SimState, portfolio_state: PortfolioStateConfig) -> None:
    """以 simple 模式依 fill_priority 分配重播基準日之持倉與現金。"""
    tot_inv = float(portfolio_state.total_invested or 0.0)
    tot_cash = float(portfolio_state.total_cash or 0.0)
    tot_cap = tot_inv + tot_cash
    ur_given = portfolio_state.unrealized_return
    ur_eff = float(ur_given) if ur_given is not None else 0.0
    order = sorted(
        range(st.m),
        key=lambda i: (st.buckets[i].fill_priority if st.buckets[i].fill_priority is not None else 10**9, i),
    )
    inv_alloc = np.zeros(st.m, dtype=np.float64)
    rem_inv = tot_inv
    for i in order:
        take = min(rem_inv, tot_cap * st.target_w[i])
        inv_alloc[i] = take
        rem_inv -= take
    if rem_inv > 1e-9:
        inv_alloc[order[-1]] += rem_inv
    rem_cap = np.maximum(0.0, tot_cap * st.target_w - inv_alloc)
    sum_rem = float(np.sum(rem_cap))
    st.cash[:] = tot_cash * (rem_cap / sum_rem) if sum_rem > 1e-12 else tot_cash * st.target_w
    for i in range(st.m):
        px0 = float(st.nav_list[i][st.as_of_raw_idx])
        if inv_alloc[i] > 0.0 and px0 > 0.0:
            st.units[i] = inv_alloc[i] / px0
            st.avg_cost[i] = px0 / (1.0 + ur_eff)
            st.cost_assumed[i] = ur_given is None


def _apply_replay_buckets(st: _SimState, portfolio_state: PortfolioStateConfig) -> dict[int, object]:
    """以 buckets 模式載入各桶基準日持倉、現金與警戒狀態。"""
    bs_by_idx: dict[int, object] = {}
    for bs in portfolio_state.buckets:
        i = st.bname_to_idx[bs.name]
        bs_by_idx[i] = bs
        px0 = float(st.nav_list[i][st.as_of_raw_idx])
        st.cash[i] = float(bs.cash)
        if bs.units is not None:
            st.units[i] = float(bs.units)
        elif bs.invested is not None and px0 > 0.0:
            st.units[i] = float(bs.invested) / px0
        if st.units[i] > 0.0:
            if bs.avg_cost is not None:
                st.avg_cost[i] = float(bs.avg_cost)
                st.cost_assumed[i] = False
            elif bs.unrealized_return is not None:
                st.avg_cost[i] = px0 / (1.0 + float(bs.unrealized_return))
                st.cost_assumed[i] = False
            else:
                st.avg_cost[i] = px0
                st.cost_assumed[i] = True
        st.has_exited_once[i] = bool(bs.exited_once)
        st.armed_rebound[i] = bool(bs.armed)
        if bs.trough_close is not None:
            st.trough_close[i] = float(bs.trough_close)
        elif bs.armed:
            st.trough_close[i] = float(st.close[st.as_of_raw_idx])
    return bs_by_idx


def _init_replay_signal_anchors(
    st: _SimState,
    portfolio_state: PortfolioStateConfig,
    bs_by_idx: dict[int, object],
) -> None:
    """重播基準日為持倉桶接軌訊號錨點、波峰與移動停利啟動狀態。"""
    from .viewer_replay import align_as_of_date

    need_hist = any(
        st.units[i] > 0.0
        and (
            bs_by_idx[i].signal_anchor
            if (i in bs_by_idx and bs_by_idx[i].signal_anchor is not None)
            else portfolio_state.signal_anchor
        )
        == "inherit_strategy"
        for i in range(st.m)
    )
    hist_end_states = None
    if need_hist and st.as_of_raw_idx > 0:
        sliced_mkt = _slice_market(st.market, st.as_of_raw_idx + 1)
        hist_end_states = run_multi_bucket(st.spec, sliced_mkt, start_idx=0, portfolio_state=None).end_states

    for i in range(st.m):
        if st.units[i] <= 0.0:
            continue
        px0 = float(st.nav_list[i][st.as_of_raw_idx])
        bs_i = bs_by_idx.get(i)
        eff_anchor = (
            bs_i.signal_anchor
            if (bs_i is not None and bs_i.signal_anchor is not None)
            else portfolio_state.signal_anchor
        )
        eff_orphan = (
            bs_i.orphan_position_policy
            if (bs_i is not None and bs_i.orphan_position_policy is not None)
            else portfolio_state.orphan_position_policy
        )
        user_pk = float(bs_i.peak_close) if (bs_i is not None and bs_i.peak_close is not None) else None
        ex = st.buckets[i].exit

        if eff_anchor == "cost_basis":
            st.signal_entry_price[i] = st.avg_cost[i]
            st.peak_close[i] = max(user_pk, px0) if user_pk is not None else px0
            st.signal_anchor_status[i] = "cost_basis"
        elif eff_anchor == "manual":
            assert bs_i is not None
            if bs_i.signal_entry_date is not None:
                sig_idx, _, _ = align_as_of_date(st.dates[: st.as_of_raw_idx + 1], bs_i.signal_entry_date)
                st.signal_entry_price[i] = float(st.nav_list[i][sig_idx])
                hist_pk = float(np.max(st.nav_list[i][sig_idx : st.as_of_raw_idx + 1]))
                st.peak_close[i] = max(user_pk, hist_pk) if user_pk is not None else hist_pk
            else:
                st.signal_entry_price[i] = float(bs_i.signal_entry_price)
                st.peak_close[i] = max(user_pk, px0) if user_pk is not None else px0
            st.signal_anchor_status[i] = "manual"
        else:
            hist_es = hist_end_states[i] if (hist_end_states is not None and i < len(hist_end_states)) else None
            if hist_es is not None and hist_es.state == "holding" and hist_es.avg_cost is not None:
                st.signal_entry_price[i] = float(hist_es.avg_cost)
                hist_pk = float(hist_es.peak_close) if hist_es.peak_close is not None else px0
                st.peak_close[i] = max(user_pk, hist_pk, px0) if user_pk is not None else max(hist_pk, px0)
                st.trailing_active[i] = bool(hist_es.trailing_active)
                st.signal_anchor_status[i] = "inherited"
            else:
                st.signal_entry_price[i] = st.avg_cost[i]
                st.peak_close[i] = max(user_pk, px0) if user_pk is not None else px0
                if eff_orphan == "immediate_trailing":
                    if ex["type"] == "trailing_stop":
                        st.trailing_active[i] = True
                    st.signal_anchor_status[i] = "orphan_immediate_trailing"
                    continue
                st.signal_anchor_status[i] = "orphan_fallback_cost"

        if (
            ex["type"] == "trailing_stop"
            and st.signal_entry_price[i] is not None
            and st.peak_close[i] >= st.signal_entry_price[i] * (1.0 + float(ex["activate_gain"]))
        ):
            st.trailing_active[i] = True


def _init_replay_day0(st: _SimState) -> None:
    """寫入重播基準日（day 0）估值、成本線與空手警戒判定，並將迴圈起點移至隔日。"""
    d0 = st.as_of_raw_idx
    mv0 = np.array([st.units[k] * float(st.nav_list[k][d0]) for k in range(st.m)], dtype=np.float64)
    tot0 = float(np.sum(st.cash) + np.sum(mv0))
    st.total_equity[d0] = tot0
    st.total_position[d0] = (float(np.sum(mv0)) / tot0) if tot0 > 0.0 else 0.0
    st.eff_leverage[d0] = (float(np.sum(mv0 * st.leverages)) / tot0) if tot0 > 0.0 else 0.0
    for k in range(st.m):
        if st.units[k] > 0.0 and st.avg_cost[k] is not None and abs(st.leverages[k] - 1.0) <= 1e-12:
            st.cost_lines[k][d0] = float(st.avg_cost[k])
        active_tag = "reentry" if (st.has_exited_once[k] and st.buckets[k].reentry is not None) else "entry"
        ent_k = st.buckets[k].reentry if active_tag == "reentry" else st.buckets[k].entry
        if st.units[k] == 0.0 and ent_k["type"] == "drawdown_rebound" and not st.armed_rebound[k]:
            arm_trig = float(st.series_list[k][f"{active_tag}_arm_trig"][d0])
            if np.isfinite(arm_trig) and float(st.close[d0]) <= arm_trig:
                st.armed_rebound[k] = True
                st.trough_close[k] = float(st.close[d0])
    st.loop_start = st.as_of_raw_idx + 1


def _init_sim_state(
    spec: PortfolioSpec,
    market,
    start_idx: int,
    portfolio_state: PortfolioStateConfig | None,
) -> _SimState:
    """建立並初始化單視窗多桶模擬狀態（含預計算序列、重播狀態與現金流排程）。"""
    from .viewer_engine import _precompute_bucket_series
    from .viewer_replay import _build_cashflow_schedule, _build_check_mask, align_as_of_date

    n = len(market.close)
    buckets = spec.buckets
    m = len(buckets)
    costs = spec.costs
    as_of_raw_idx = max(0, min(int(start_idx), n - 1))
    as_of_requested = str(market.dates[as_of_raw_idx])
    as_of_aligned = as_of_requested
    as_of_shifted = False
    is_replay = portfolio_state is not None
    if is_replay:
        assert portfolio_state is not None
        as_of_raw_idx, as_of_aligned, as_of_shifted = align_as_of_date(market.dates, portfolio_state.as_of_date)
        as_of_requested = portfolio_state.as_of_date

    daily_cf_amt, daily_cf_notes, is_payday = _build_cashflow_schedule(
        market.dates, as_of_raw_idx, as_of_aligned, portfolio_state
    )
    st = _SimState(
        spec=spec,
        market=market,
        n=n,
        m=m,
        open_=market.open,
        high=market.high,
        low=market.low,
        close=market.close,
        dates=market.dates,
        growth=cash_growth(market.dates, spec.account.cash_rate),
        raw_bf=float(costs.buy_fee),
        raw_sf=float(costs.sell_fee),
        raw_tax=float(costs.sell_tax),
        slip=float(costs.slippage),
        bf=float(costs.buy_fee) + float(costs.slippage),
        buckets=buckets,
        reb=spec.rebalance,
        target_w=np.array([float(b.weight) for b in buckets], dtype=np.float64),
        leverages=np.array([float(b.leverage) for b in buckets], dtype=np.float64),
        drags=np.array([float(b.annual_drag) for b in buckets], dtype=np.float64),
        bname_to_idx={b.name: i for i, b in enumerate(buckets)},
        series_list=[_precompute_bucket_series(b, market) for b in buckets],
        nav_list=[build_leveraged_nav(market.close, b.leverage, b.annual_drag) for b in buckets],
        as_of_raw_idx=as_of_raw_idx,
        as_of_requested=as_of_requested,
        as_of_aligned=as_of_aligned,
        as_of_shifted=as_of_shifted,
        is_replay=is_replay,
        daily_cf_amt=daily_cf_amt,
        daily_cf_notes=daily_cf_notes,
        check_mask=_build_check_mask(market.dates, is_payday, spec.rebalance.check_schedule),
        band_check_masks=[
            _build_check_mask(market.dates, is_payday, b.entry.get("check_schedule", "month_start"))
            if b.entry["type"] == "band_rebalance"
            else None
            for b in buckets
        ],
    )

    if is_replay:
        assert portfolio_state is not None
        bs_by_idx = (
            _apply_replay_buckets(st, portfolio_state)
            if portfolio_state.mode != "simple"
            else {}
        )
        if portfolio_state.mode == "simple":
            _apply_replay_simple(st, portfolio_state)
        _init_replay_signal_anchors(st, portfolio_state, bs_by_idx)
        for i in range(m):
            if st.ladder_filled[i] and st.units[i] > 0.0 and st.cash[i] <= 1.0:
                st.ladder_filled[i] = [True] * len(st.ladder_filled[i])
        _init_replay_day0(st)
    else:
        st.cash[:] = float(spec.account.cash) * st.target_w

    st.initial_total = float(
        np.sum(st.cash) + sum(st.units[k] * float(st.nav_list[k][st.as_of_raw_idx]) for k in range(m))
    )
    return st


def run_multi_bucket(
    spec: PortfolioSpec,
    market,
    *,
    start_idx: int = 0,
    portfolio_state: PortfolioStateConfig | None = None,
) -> MultiBucketResult:
    """執行單視窗多桶逐日同步核心（支援槓桿、現金流導流、護欄再平衡與基準日重播）。"""
    from .multi_bucket_results import assemble_multi_bucket_result
    from .multi_bucket_steps import run_simulation_day

    st = _init_sim_state(spec, market, start_idx, portfolio_state)
    for d in range(st.loop_start, st.n):
        run_simulation_day(st, d)
    return assemble_multi_bucket_result(st)


from .multi_bucket_numba import run_multi_bucket_windows  # noqa: E402,F401
