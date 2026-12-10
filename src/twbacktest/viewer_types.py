"""Viewer 共用型別與常數定義模組。"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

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
