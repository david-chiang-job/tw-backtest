"""twbacktest.multi_bucket 共用多桶核心引擎與 Numba 批次滾動窗單元測試。

使用純合成行情驗證：
1. PortfolioSpec.from_preset 與 run_multi_bucket 基本契約。
2. 純 Python（run_multi_bucket）vs. Numba 批次核心（run_multi_bucket_windows）
   跨全部 5 種進場規則、4 種出場規則、槓桿與護欄再平衡逐筆對帳誤差 <= 1e-12。
3. 6 截斷點零前瞻稽核與零停損保本約束。
"""

from __future__ import annotations

import os
import tempfile
import unittest

import numpy as np

from twbacktest.config import Account
from twbacktest.data import Market, SourceFile, load_market
from twbacktest.multi_bucket import (
    PortfolioSpec,
    run_multi_bucket,
    run_multi_bucket_windows,
)
from twbacktest.synthetic import write_csv, write_volume_csv
from twbacktest.viewer_config import ViewerCosts, parse_preset
from twbacktest.windows import Windows, build_windows


def _make_synthetic_market(days: int = 800, seed: int = 41) -> Market:
    with tempfile.TemporaryDirectory() as tmp:
        write_csv(tmp, days=days, seed=seed)
        write_volume_csv(tmp, days=days, seed=seed)
        return load_market(
            os.path.join(tmp, "taiex.csv"),
            os.path.join(tmp, "taiex-total-return.csv"),
            volume=os.path.join(tmp, "taiex-volume.csv"),
        )


def _truncate_market(m: Market, cut: int) -> Market:
    dates = m.dates[:cut]
    src = SourceFile(m.price_index.name, len(dates), str(dates[0]), str(dates[-1]), m.price_index.sha256)
    return Market(
        dates=dates,
        open=m.open[:cut],
        high=m.high[:cut],
        low=m.low[:cut],
        close=m.close[:cut],
        price_index=src,
        total_return=src,
        volume=m.volume[:cut] if m.volume is not None else None,
        turnover=m.turnover[:cut] if m.turnover is not None else None,
        transactions=m.transactions[:cut] if m.transactions is not None else None,
        volume_source=src if m.volume_source is not None else None,
    )


def _python_window_metrics(spec: PortfolioSpec, mkt: Market, start: int, end: int):
    sub_mkt = _truncate_market(mkt, end + 1)
    res = run_multi_bucket(spec, sub_mkt, start_idx=start)
    eq = res.equity
    cash0 = float(spec.account.cash)
    peaks = np.maximum.accumulate(np.maximum(eq, cash0))
    mdd = float(np.max(1.0 - eq / peaks))
    lowest = float(np.min(eq))
    buys = [t.day_index + start for t in res.trades if t.side == "buy"]
    first_buy = min(buys) if buys else -1
    return (
        float(eq[-1]),
        mdd,
        lowest,
        first_buy,
        len(res.trades),
        int(res.rebalance_stats["loss_sells"]),
    )


class MultiBucketCoreEngineTest(unittest.TestCase):
    def _spec_ladder_funnel_swing(self) -> PortfolioSpec:
        preset = parse_preset(
            {
                "meta": {"id": "mb_ladder_swing", "name": "階梯護欄與波段"},
                "rebalance": {
                    "mode": "funnel_guardrail",
                    "core_cash_mode": "buy_now",
                    "guardrail_band": 0.15,
                    "check_schedule": "month_start",
                },
                "buckets": [
                    {
                        "name": "B_CORE",
                        "weight": 0.50,
                        "leverage": 1.0,
                        "entry": {
                            "type": "rvol_ma_ladder",
                            "ma_days": 50,
                            "vol_window": 50,
                            "rungs": [
                                {"k_sigma": -5.0, "fraction": 0.50},
                                {"k_sigma": -9.0, "fraction": 0.50},
                            ],
                            "fill": "touch",
                        },
                        "exit": {"type": "hold"},
                    },
                    {
                        "name": "B_LEV",
                        "weight": 0.20,
                        "leverage": 2.0,
                        "annual_drag": 0.015,
                        "guardrail_target": "B_CORE",
                        "entry": {
                            "type": "rvol_ma_ladder",
                            "ma_days": 50,
                            "vol_window": 50,
                            "rungs": [
                                {"k_sigma": -5.0, "fraction": 0.50},
                                {"k_sigma": -9.0, "fraction": 0.50},
                            ],
                            "fill": "touch",
                        },
                        "exit": {"type": "hold"},
                    },
                    {
                        "name": "B_SWING",
                        "weight": 0.30,
                        "leverage": 1.0,
                        "entry": {
                            "type": "drawdown_rebound",
                            "lookback": 30,
                            "drawdown": -0.08,
                            "rebound": 0.02,
                            "fill": "touch",
                        },
                        "exit": {
                            "type": "trailing_stop",
                            "activate_gain": 0.12,
                            "pullback": 0.06,
                            "min_profit": 0.0,
                            "fill": "touch",
                        },
                    },
                ],
            },
            source_name="mb_ladder_swing.toml",
        )
        return PortfolioSpec.from_preset(
            preset,
            default_account=Account(cash=1_000_000.0, cash_rate=0.015),
            default_costs=ViewerCosts(slippage=0.001),
        )

    def _spec_band_rebalance_and_rsb_ma(self) -> PortfolioSpec:
        preset = parse_preset(
            {
                "meta": {"id": "mb_band_rsb", "name": "區間再平衡與多規則組合"},
                "rebalance": {
                    "mode": "funnel_guardrail",
                    "core_cash_mode": "wait_entry",
                    "guardrail_band": 0.10,
                    "check_schedule": "month_start",
                },
                "buckets": [
                    {
                        "name": "B_BAND",
                        "weight": 0.40,
                        "leverage": 1.0,
                        "entry": {
                            "type": "band_rebalance",
                            "target_equity_weight": 0.85,
                            "band": 0.10,
                            "check_schedule": "month_start",
                            "min_profit": 0.0,
                        },
                        "exit": {"type": "hold"},
                    },
                    {
                        "name": "B_RSB",
                        "weight": 0.30,
                        "leverage": 1.5,
                        "annual_drag": 0.01,
                        "entry": {"type": "ma_below", "days": 40, "threshold": -0.05, "fill": "touch"},
                        "reentry": {"type": "drawdown_below", "lookback": 30, "drawdown": -0.08, "fill": "close_next_open"},
                        "exit": {
                            "type": "right_shoulder_breakdown",
                            "ma_days": 20,
                            "min_profit": 0.0,
                            "fill": "close_next_open",
                        },
                    },
                    {
                        "name": "B_MA_EXIT",
                        "weight": 0.30,
                        "leverage": 1.0,
                        "entry": {"type": "ma_below", "days": 30, "threshold": -0.04, "fill": "close_next_open"},
                        "exit": {"type": "ma_above", "days": 30, "threshold": 0.06, "min_profit": 0.0, "fill": "touch"},
                    },
                ],
            },
            source_name="mb_band_rsb.toml",
        )
        return PortfolioSpec.from_preset(
            preset,
            default_account=Account(cash=1_000_000.0, cash_rate=0.015),
            default_costs=ViewerCosts(),
        )

    def test_python_vs_numba_exact_parity_all_rules(self):
        mkt = _make_synthetic_market(days=700, seed=47)
        # 選取多組不同起跑日與多終點（含 CSR 一對多終點）
        starts = np.array([0, 60, 140, 250, 380], dtype=np.int64)
        ends = np.array([250, 500, 699, 320, 699, 420, 699, 550, 699, 699], dtype=np.int64)
        ptr = np.array([0, 3, 5, 7, 9, 10], dtype=np.int64)
        win = Windows(
            starts=starts,
            ptr=ptr,
            ends=ends,
            kind=np.array(["custom"] * len(ends)),
            key=np.full(len(ends), -1, dtype=np.int64),
        )

        for spec in (self._spec_ladder_funnel_swing(), self._spec_band_rebalance_and_rsb_ma()):
            with self.subTest(spec=spec.name):
                batch = run_multi_bucket_windows(spec, mkt, win, threads=2)
                self.assertEqual(len(batch.nav), len(ends))
                self.assertTrue(np.all(batch.loss_sells == 0))

                for j in range(len(starts)):
                    st = int(starts[j])
                    for e in range(int(ptr[j]), int(ptr[j + 1])):
                        en = int(ends[e])
                        py_nav, py_mdd, py_low, py_fb, py_tc, py_ls = _python_window_metrics(spec, mkt, st, en)
                        nav_rel = abs(float(batch.nav[e]) - py_nav) / max(1.0, abs(py_nav))
                        low_rel = abs(float(batch.lowest[e]) - py_low) / max(1.0, abs(py_low))
                        mdd_diff = abs(float(batch.max_drawdown[e]) - py_mdd)
                        self.assertLessEqual(nav_rel, 1e-12, f"NAV mismatch at ({st},{en})")
                        self.assertLessEqual(low_rel, 1e-12, f"Lowest mismatch at ({st},{en})")
                        self.assertLessEqual(mdd_diff, 1e-12, f"MDD mismatch at ({st},{en})")
                        self.assertEqual(int(batch.first_buy[e]), py_fb, f"first_buy mismatch at ({st},{en})")
                        self.assertEqual(int(batch.trade_count[e]), py_tc, f"trade_count mismatch at ({st},{en})")
                        self.assertEqual(int(batch.loss_sells[e]), py_ls, f"loss_sells mismatch at ({st},{en})")

    def test_batch_six_cutoff_zero_lookahead(self):
        mkt = _make_synthetic_market(days=600, seed=53)
        spec = self._spec_ladder_funnel_swing()
        cutoffs = [120, 200, 280, 360, 440, 520]
        win_full = Windows(
            starts=np.array([0], dtype=np.int64),
            ptr=np.array([0, len(cutoffs)], dtype=np.int64),
            ends=np.array([c - 1 for c in cutoffs], dtype=np.int64),
            kind=np.array(["cut"] * len(cutoffs)),
            key=np.full(len(cutoffs), -1, dtype=np.int64),
        )
        full_b = run_multi_bucket_windows(spec, mkt, win_full, threads=1)
        for idx, cut in enumerate(cutoffs):
            with self.subTest(cut=cut):
                win_sub = Windows(
                    starts=np.array([0], dtype=np.int64),
                    ptr=np.array([0, 1], dtype=np.int64),
                    ends=np.array([cut - 1], dtype=np.int64),
                    kind=np.array(["cut"]),
                    key=np.array([-1], dtype=np.int64),
                )
                sub_b = run_multi_bucket_windows(spec, _truncate_market(mkt, cut), win_sub, threads=1)
                self.assertLessEqual(abs(float(sub_b.nav[0]) - float(full_b.nav[idx])), 1e-12)
                self.assertLessEqual(abs(float(sub_b.max_drawdown[0]) - float(full_b.max_drawdown[idx])), 1e-12)
                self.assertEqual(int(sub_b.trade_count[0]), int(full_b.trade_count[idx]))

    def test_rolling_windows_integration_with_build_windows(self):
        mkt = _make_synthetic_market(days=600, seed=61)
        spec = self._spec_ladder_funnel_swing()
        win = build_windows(mkt.dates, mkt.close, {"fixed": {"lengths": [120, 240]}})
        batch = run_multi_bucket_windows(spec, mkt, win)
        self.assertEqual(len(batch.nav), len(win.ends))
        self.assertTrue(np.all(np.isfinite(batch.nav)))
        self.assertTrue(np.all(batch.nav > 0.0))
        self.assertTrue(np.all((batch.max_drawdown >= 0.0) & (batch.max_drawdown <= 1.0)))
        self.assertTrue(np.all(batch.loss_sells == 0))


if __name__ == "__main__":
    unittest.main()
