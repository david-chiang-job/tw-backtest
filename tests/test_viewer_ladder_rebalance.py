"""rvol_ma_ladder 與 band_rebalance 原生桶訊號之單元測試、零前瞻稽核與零停損驗證。"""

from __future__ import annotations

import tempfile
import os
import unittest

import numpy as np

from twbacktest.config import Account, ConfigError
from twbacktest.data import Market, SourceFile, load_market
from twbacktest.synthetic import write_csv, write_volume_csv
from twbacktest.viewer_config import ViewerCosts, parse_portfolio_state, parse_preset
from twbacktest.viewer_engine import preset_warmup_days, simulate_preset
from twbacktest.viewer_replay import simulate_preset_full, simulate_preset_replay


def _market_from_ohlc(dates, open_, high, low, close) -> Market:
    src = SourceFile("<synthetic>", len(dates), str(dates[0]), str(dates[-1]), "0" * 64)
    turn = np.full(len(dates), 1_000_000.0, dtype=np.float64)
    return Market(
        dates=dates,
        open=open_,
        high=high,
        low=low,
        close=close,
        price_index=src,
        total_return=src,
        volume=turn,
        turnover=turn,
        transactions=turn,
        volume_source=src,
    )


def _make_synthetic_market(days: int = 600, seed: int = 23) -> Market:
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


class RvolMaLadderAndBandRebalanceTest(unittest.TestCase):
    def test_schema_validation_rvol_ma_ladder(self):
        preset = parse_preset(
            {
                "meta": {"id": "ladder_ok", "name": "波動階梯"},
                "entry": {
                    "type": "rvol_ma_ladder",
                    "ma_days": 40,
                    "vol_window": 30,
                    "rungs": [
                        {"k_sigma": -12.0, "fraction": 0.4},
                        {"k_sigma": -6.0, "fraction": 0.6},
                    ],
                    "fill": "touch",
                },
                "exit": {"type": "hold"},
            },
            source_name="ladder_ok.toml",
        )
        # 應自動由淺到深排序（-6.0 在 -12.0 之前）
        rungs = preset.buckets[0].entry["rungs"]
        self.assertEqual([r["k_sigma"] for r in rungs], [-6.0, -12.0])
        self.assertEqual(preset_warmup_days(preset), 40)

        # 各種非法設定應拋出 ConfigError
        bad_entries = [
            {"type": "rvol_ma_ladder", "ma_days": 1, "vol_window": 20, "rungs": [{"k_sigma": -5.0, "fraction": 1.0}]},
            {"type": "rvol_ma_ladder", "ma_days": 20, "vol_window": 3, "rungs": [{"k_sigma": -5.0, "fraction": 1.0}]},
            {"type": "rvol_ma_ladder", "ma_days": 20, "vol_window": 20, "rungs": []},
            {"type": "rvol_ma_ladder", "ma_days": 20, "vol_window": 20, "rungs": [{"k_sigma": 2.0, "fraction": 1.0}]},
            {
                "type": "rvol_ma_ladder",
                "ma_days": 20,
                "vol_window": 20,
                "rungs": [{"k_sigma": -5.0, "fraction": 0.5}, {"k_sigma": -5.0, "fraction": 0.5}],
            },
            {
                "type": "rvol_ma_ladder",
                "ma_days": 20,
                "vol_window": 20,
                "rungs": [{"k_sigma": -5.0, "fraction": 0.4}, {"k_sigma": -10.0, "fraction": 0.4}],
            },
            {"type": "rvol_ma_ladder", "ma_days": 20, "vol_window": 20, "rungs": [{"k_sigma": -5.0, "fraction": 1.0}], "unknown": 1},
        ]
        for bad in bad_entries:
            with self.subTest(bad=bad):
                with self.assertRaises(ConfigError):
                    parse_preset({"meta": {"id": "bad"}, "entry": bad}, source_name="bad.toml")

    def test_schema_validation_band_rebalance(self):
        preset = parse_preset(
            {
                "meta": {"id": "band_ok", "name": "區間再平衡"},
                "entry": {
                    "type": "band_rebalance",
                    "target_equity_weight": 0.85,
                    "band": 0.10,
                },
                "exit": {"type": "hold"},
            },
            source_name="band_ok.toml",
        )
        ent = preset.buckets[0].entry
        self.assertEqual(ent["fill"], "close_next_open")
        self.assertEqual(ent["check_schedule"], "month_start")
        self.assertEqual(ent["min_profit"], 0.0)
        self.assertEqual(preset_warmup_days(preset), 0)

        bad_entries = [
            {"type": "band_rebalance", "target_equity_weight": 0.85, "band": 0.10, "fill": "touch"},
            {"type": "band_rebalance", "target_equity_weight": 1.0, "band": 0.10},
            {"type": "band_rebalance", "target_equity_weight": 0.85, "band": 0.20},
            {"type": "band_rebalance", "target_equity_weight": 0.85, "band": 0.10, "min_profit": -0.05},
            {"type": "band_rebalance", "target_equity_weight": 0.85, "band": 0.10, "check_schedule": "weekly"},
        ]
        for bad in bad_entries:
            with self.subTest(bad=bad):
                with self.assertRaises(ConfigError):
                    parse_preset({"meta": {"id": "bad"}, "entry": bad}, source_name="bad.toml")

    def test_rvol_ma_ladder_staggered_fills_and_tomorrow_signals(self):
        # 建構 60 天波動平穩（±1% 交替）後分兩階段下跌的合成行情
        n = 80
        dates = np.array([np.datetime64("2024-01-02") + np.timedelta64(i, "D") for i in range(n)])
        close = np.empty(n, dtype=np.float64)
        close[0] = 100.0
        for i in range(1, 60):
            close[i] = 100.0 * (1.01 if i % 2 == 1 else 0.99)
        # 日 60..69 維持 100（均線約 100，日報酬標準差約 0.02）
        close[60:70] = 100.0
        # 日 70 跌到 89（觸發第一段 -5σ ≈ 90，未觸發第二段 -10σ ≈ 80）
        close[70:75] = 89.0
        # 日 75 跌到 60（觸發第二段 -10σ）
        close[75:] = 60.0
        open_ = close.copy()
        high = close * 1.005
        low = close * 0.995
        mkt = _market_from_ohlc(dates, open_, high, low, close)

        preset = parse_preset(
            {
                "meta": {"id": "ladder_two", "name": "兩段波動階梯"},
                "entry": {
                    "type": "rvol_ma_ladder",
                    "ma_days": 20,
                    "vol_window": 20,
                    "rungs": [
                        {"k_sigma": -5.0, "fraction": 0.50},
                        {"k_sigma": -10.0, "fraction": 0.50},
                    ],
                    "fill": "touch",
                },
                "exit": {"type": "hold"},
            },
            source_name="ladder_two.toml",
        )

        # 截斷至第 65 天（空手）：tomorrow_signals 應同時吐出兩段預掛價位與各 50% 預估下單金額
        res_flat = simulate_preset_full(preset, _truncate_market(mkt, 65), Account(cash=1_000_000.0, cash_rate=0.0), ViewerCosts(buy_fee=0.0, sell_fee=0.0, sell_tax=0.0))
        self.assertEqual(len(res_flat.trades), 0)
        conds_flat = res_flat.tomorrow_signals["buckets"][0]["conditions"]
        self.assertEqual(len(conds_flat), 2)
        self.assertEqual(conds_flat[0]["action"], "buy")
        self.assertEqual(conds_flat[1]["action"], "buy")
        self.assertGreater(conds_flat[0]["trigger_price"], conds_flat[1]["trigger_price"])
        self.assertAlmostEqual(conds_flat[0]["estimated_order_amount"], 500_000.0, delta=1.0)
        self.assertAlmostEqual(conds_flat[1]["estimated_order_amount"], 500_000.0, delta=1.0)

        # 截斷至第 72 天（已成交第 1 段，尚待第 2 段）：tomorrow_signals 應僅剩第 2 段買進與核心長抱
        res_mid = simulate_preset_full(preset, _truncate_market(mkt, 72), Account(cash=1_000_000.0, cash_rate=0.0), ViewerCosts(buy_fee=0.0, sell_fee=0.0, sell_tax=0.0))
        self.assertEqual(len(res_mid.trades), 1)
        self.assertIn("第 1 段", res_mid.trades[0].reason)
        conds_mid = res_mid.tomorrow_signals["buckets"][0]["conditions"]
        buy_conds_mid = [c for c in conds_mid if c["action"] == "buy"]
        self.assertEqual(len(buy_conds_mid), 1)
        self.assertIn("第 2 段", buy_conds_mid[0]["label"])

        # 全長 80 天：兩段皆應依序成交，最終持股水位接近 100%
        res_full = simulate_preset_full(preset, mkt, Account(cash=1_000_000.0, cash_rate=0.0), ViewerCosts(buy_fee=0.0, sell_fee=0.0, sell_tax=0.0))
        self.assertEqual(len(res_full.trades), 2)
        self.assertIn("第 1 段", res_full.trades[0].reason)
        self.assertIn("第 2 段", res_full.trades[1].reason)
        self.assertGreater(res_full.position[-1], 0.99)

    def test_band_rebalance_initial_deploy_rebalance_and_zero_stop_loss(self):
        # 建立橫跨 4 個月的合成行情：先大漲觸發減碼（正報酬），後大跌觸發加碼
        dates = np.array([np.datetime64("2024-01-02") + np.timedelta64(i, "D") for i in range(130)])
        close = np.full(130, 100.0, dtype=np.float64)
        # 1 月底漲到 350（85% -> ~95.2% > 95%，於 2 月首日收盤觸發減碼，隔日開盤執行）
        close[20:45] = 350.0
        # 3 月初跌回 80（持股權重大幅跌破 75%，於 3 月首日收盤觸發加碼，隔日開盤執行）
        close[45:] = 80.0
        open_ = close.copy()
        high = close * 1.005
        low = close * 0.995
        mkt = _market_from_ohlc(dates, open_, high, low, close)

        preset = parse_preset(
            {
                "meta": {"id": "band_single", "name": "85/15 區間再平衡"},
                "entry": {
                    "type": "band_rebalance",
                    "target_equity_weight": 0.85,
                    "band": 0.10,
                    "check_schedule": "month_start",
                    "min_profit": 0.0,
                },
                "exit": {"type": "hold"},
            },
            source_name="band_single.toml",
        )
        res = simulate_preset(preset, mkt, Account(cash=1_000_000.0), ViewerCosts())
        # 首日即應建倉約 85%
        self.assertAlmostEqual(float(res.position[0]), 0.85, delta=0.01)
        sells = [t for t in res.trades if t.side == "sell"]
        buys = [t for t in res.trades if t.side == "buy"]
        self.assertGreaterEqual(len(sells), 1)
        self.assertGreaterEqual(len(buys), 2)  # 初始建倉 + 至少一次下跌加碼
        for s in sells:
            self.assertIsNotNone(s.trade_return)
            self.assertGreaterEqual(s.trade_return, 0.0)

        # 嚴格零停損驗證：透過 portfolio_state 設定高成本（帳面虧損）但持股比例超標 (>95%)，仍不可虧損減碼
        loss_mkt = _market_from_ohlc(
            np.array([np.datetime64("2024-01-25") + np.timedelta64(i, "D") for i in range(25)]),
            np.full(25, 100.0),
            np.full(25, 101.0),
            np.full(25, 99.0),
            np.full(25, 100.0),
        )
        multi_preset = parse_preset(
            {
                "meta": {"id": "band_bucket", "name": "單桶再平衡"},
                "buckets": [
                    {
                        "name": "再平衡桶",
                        "weight": 1.0,
                        "entry": {
                            "type": "band_rebalance",
                            "target_equity_weight": 0.85,
                            "band": 0.10,
                            "check_schedule": "month_start",
                            "min_profit": 0.0,
                        },
                        "exit": {"type": "hold"},
                    }
                ],
            },
            source_name="band_bucket.toml",
        )
        ps = parse_portfolio_state(
            {
                "as_of_date": "2024-01-25",
                "buckets": [
                    {"name": "再平衡桶", "invested": 980_000.0, "cash": 20_000.0, "avg_cost": 150.0}
                ],
            }
        )
        rep = simulate_preset_replay(multi_preset, loss_mkt, Account(), ViewerCosts(), ps)
        self.assertIsNotNone(rep)
        self.assertEqual(len([t for t in rep.trades if t.side == "sell"]), 0)
        self.assertEqual(rep.rebalance_stats["loss_sells"], 0)

    def test_six_cutoff_zero_lookahead_audit(self):
        mkt = _make_synthetic_market(days=600, seed=31)
        preset = parse_preset(
            {
                "meta": {"id": "combo_audit", "name": "階梯與區間再平衡組合"},
                "rebalance": {
                    "mode": "funnel_guardrail",
                    "core_cash_mode": "buy_now",
                    "guardrail_band": 0.15,
                    "check_schedule": "month_start",
                },
                "buckets": [
                    {
                        "name": "核心1x",
                        "weight": 0.50,
                        "leverage": 1.0,
                        "entry": {
                            "type": "rvol_ma_ladder",
                            "ma_days": 60,
                            "vol_window": 60,
                            "rungs": [
                                {"k_sigma": -6.0, "fraction": 0.50},
                                {"k_sigma": -10.0, "fraction": 0.50},
                            ],
                            "fill": "touch",
                        },
                        "exit": {"type": "hold"},
                    },
                    {
                        "name": "護欄2x",
                        "weight": 0.20,
                        "leverage": 2.0,
                        "annual_drag": 0.015,
                        "guardrail_target": "核心1x",
                        "entry": {
                            "type": "rvol_ma_ladder",
                            "ma_days": 60,
                            "vol_window": 60,
                            "rungs": [
                                {"k_sigma": -6.0, "fraction": 0.50},
                                {"k_sigma": -10.0, "fraction": 0.50},
                            ],
                            "fill": "touch",
                        },
                        "exit": {"type": "hold"},
                    },
                    {
                        "name": "區間再平衡",
                        "weight": 0.30,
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
                ],
            },
            source_name="combo_audit.toml",
        )

        acc = Account(cash=1_000_000.0)
        cst = ViewerCosts()
        full_res = simulate_preset_full(preset, mkt, acc, cst)
        cutoffs = [120, 200, 280, 360, 440, 520]
        for cut in cutoffs:
            with self.subTest(cut=cut):
                sub_res = simulate_preset_full(preset, _truncate_market(mkt, cut), acc, cst)
                eq_diff = float(np.max(np.abs(sub_res.equity - full_res.equity[:cut])))
                pos_diff = float(np.max(np.abs(sub_res.position - full_res.position[:cut])))
                self.assertLessEqual(eq_diff, 1e-12)
                self.assertLessEqual(pos_diff, 1e-12)
                full_trades_before = [
                    (t.day_index, t.side, t.bucket, t.price, t.qty)
                    for t in full_res.trades
                    if t.day_index < cut
                ]
                sub_trades = [
                    (t.day_index, t.side, t.bucket, t.price, t.qty)
                    for t in sub_res.trades
                ]
                self.assertEqual(sub_trades, full_trades_before)

        # 所有賣出交易嚴守零停損
        for tr in full_res.trades:
            if tr.side == "sell" and tr.trade_return is not None:
                self.assertGreaterEqual(tr.trade_return, -1e-9)


if __name__ == "__main__":
    unittest.main()
