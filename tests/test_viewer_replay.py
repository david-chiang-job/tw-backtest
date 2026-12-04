"""twbacktest viewer 自訂基準日現況輸入、槓桿與導流再平衡單元測試。"""

from __future__ import annotations

import json
import os
import re
import tempfile
import unittest
from datetime import date, timedelta

import numpy as np

from twbacktest.cli import main
from twbacktest.config import Account, ConfigError
from twbacktest.data import Market, SourceFile, load_market
from twbacktest.synthetic import write_csv, write_volume_csv
from twbacktest.viewer_config import ViewerCosts, parse_portfolio_state, parse_preset
from twbacktest.viewer_replay import build_leveraged_nav, route_cash_underweight, simulate_preset_replay

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EXAMPLE_VIEWER_TOML = os.path.join(REPO_ROOT, "examples", "viewer", "viewer.toml")
EXAMPLE_PORTFOLIO_STATE = os.path.join(REPO_ROOT, "examples", "viewer", "portfolio_state.toml")


def _extract_embedded_bundle(html_text: str) -> dict:
    m = re.search(
        r'<script id="viewer-bundle" type="application/json">(.*?)</script>',
        html_text,
        flags=re.DOTALL,
    )
    assert m is not None, "HTML 中找不到內嵌的 viewer-bundle JSON"
    raw = m.group(1).replace("<\\/", "</")
    return json.loads(raw)


def _synthetic_market_from_arrays(dates, open_, high, low, close) -> Market:
    src = SourceFile("<memory>", len(dates), str(dates[0]), str(dates[-1]), "0" * 64)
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


def _make_market(days: int = 400, seed: int = 11) -> Market:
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


class ViewerPortfolioStateAndLeverageTest(unittest.TestCase):
    def _make_four_bucket_preset(self, *, reb_mode="funnel_guardrail", core_cash_mode="buy_now", guardrail_band=0.10):
        return parse_preset(
            {
                "meta": {"id": "four_bucket", "name": "四桶組合", "group": "測試", "order": 1},
                "rebalance": {
                    "mode": reb_mode,
                    "core_cash_mode": core_cash_mode,
                    "guardrail_band": guardrail_band,
                    "check_schedule": "month_start",
                },
                "buckets": [
                    {
                        "name": "核心1x",
                        "weight": 0.20,
                        "symbol": "SYM-1X",
                        "leverage": 1.0,
                        "fill_priority": 3,
                        "entry": {"type": "ma_below", "days": 60, "threshold": -0.10, "fill": "touch"},
                        "exit": {"type": "hold"},
                    },
                    {
                        "name": "核心2x",
                        "weight": 0.20,
                        "symbol": "SYM-2X",
                        "leverage": 2.0,
                        "annual_drag": 0.015,
                        "fill_priority": 4,
                        "guardrail_target": "核心1x",
                        "entry": {"type": "ma_below", "days": 60, "threshold": -0.10, "fill": "touch"},
                        "exit": {"type": "hold"},
                    },
                    {
                        "name": "減碼層",
                        "weight": 0.30,
                        "symbol": "SYM-TRIM",
                        "fill_priority": 2,
                        "entry": {"type": "ma_below", "days": 60, "threshold": -0.10, "fill": "touch"},
                        "reentry": {"type": "drawdown_rebound", "lookback": 30, "drawdown": -0.08, "rebound": 0.02, "fill": "touch"},
                        "exit": {"type": "right_shoulder_breakdown", "ma_days": 20, "min_profit": 0.0, "fill": "close_next_open"},
                    },
                    {
                        "name": "波段桶",
                        "weight": 0.30,
                        "symbol": "SYM-SWING",
                        "fill_priority": 1,
                        "entry": {"type": "drawdown_rebound", "lookback": 30, "drawdown": -0.08, "rebound": 0.02, "fill": "touch"},
                        "exit": {"type": "trailing_stop", "activate_gain": 0.12, "pullback": 0.06, "min_profit": 0.0, "fill": "touch"},
                    },
                ],
            },
            source_name="four_bucket.toml",
        )

    def test_simple_mode_fill_priority_unrealized_return_and_identity(self):
        market = _make_market(days=400, seed=11)
        preset = self._make_four_bucket_preset()
        last_date = str(market.dates[-1])
        ps = parse_portfolio_state(
            {
                "as_of_date": last_date,
                "total_invested": 2_000_000.0,
                "total_cash": 3_000_000.0,
                "unrealized_return": -0.03,
            }
        )
        rep = simulate_preset_replay(preset, market, Account(cash=1_000_000.0), ViewerCosts(), ps)
        self.assertIsNotNone(rep)
        self.assertEqual(len(rep.trades), 0)
        self.assertFalse(rep.as_of_date_shifted)

        snaps = {b["bucket"]: b for b in rep.bucket_snapshots}
        self.assertAlmostEqual(snaps["波段桶"]["market_value"], 1_500_000.0, places=2)
        self.assertAlmostEqual(snaps["波段桶"]["cash"], 0.0, places=2)
        self.assertAlmostEqual(snaps["減碼層"]["market_value"], 500_000.0, places=2)
        self.assertAlmostEqual(snaps["減碼層"]["cash"], 1_000_000.0, places=2)
        self.assertAlmostEqual(snaps["核心1x"]["cash"], 1_000_000.0, places=2)
        self.assertAlmostEqual(snaps["核心2x"]["cash"], 1_000_000.0, places=2)
        self.assertFalse(snaps["波段桶"]["cost_assumed"])
        self.assertAlmostEqual(snaps["波段桶"]["unrealized_return"], -0.03, places=5)

        tot_sum = sum(b["cash"] + b["market_value"] for b in rep.bucket_snapshots)
        self.assertLessEqual(abs(tot_sum - 5_000_000.0), 1e-9)

        ps_no_ur = parse_portfolio_state(
            {"as_of_date": last_date, "total_invested": 2_000_000.0, "total_cash": 3_000_000.0}
        )
        rep2 = simulate_preset_replay(preset, market, Account(cash=1_000_000.0), ViewerCosts(), ps_no_ur)
        snaps2 = {b["bucket"]: b for b in rep2.bucket_snapshots}
        self.assertTrue(snaps2["波段桶"]["cost_assumed"])

    def test_non_trading_day_alignment_and_tomorrow_order_amounts(self):
        market = _make_market(days=300, seed=12)
        preset = self._make_four_bucket_preset()
        weekend_str = None
        expected_prev = None
        for i in range(100, len(market.dates)):
            d_prev = date.fromisoformat(str(market.dates[i - 1]))
            d_cur = date.fromisoformat(str(market.dates[i]))
            if (d_cur - d_prev).days >= 3:
                weekend_str = (d_prev + timedelta(days=1)).isoformat()
                expected_prev = str(market.dates[i - 1])
                break
        self.assertIsNotNone(weekend_str)
        ps = parse_portfolio_state(
            {"as_of_date": weekend_str, "total_invested": 1_000_000.0, "total_cash": 1_000_000.0}
        )
        rep = simulate_preset_replay(preset, market, Account(), ViewerCosts(), ps)
        self.assertIsNotNone(rep)
        self.assertTrue(rep.as_of_date_shifted)
        self.assertEqual(rep.as_of_date_aligned, expected_prev)
        tm_buckets = {b["bucket"]: b for b in rep.tomorrow_signals["buckets"]}
        core1_cond = tm_buckets["核心1x"]["conditions"][0]
        if core1_cond["action"] == "buy":
            expected_amt = round(tm_buckets["核心1x"]["cash"] / (1.0 + ViewerCosts().buy_fee), 2)
            self.assertAlmostEqual(core1_cond["estimated_order_amount"], expected_amt, delta=0.02)

    def test_advanced_buckets_breakeven_and_incompatible_preset_skipped(self):
        n = 120
        dates = np.array([np.datetime64("2023-01-02") + np.timedelta64(i, "D") for i in range(n)])
        close = np.full(n, 100.0, dtype=np.float64)
        close[80:95] = np.linspace(100.0, 120.0, 15)
        close[95:105] = np.linspace(120.0, 105.0, 10)
        close[105:] = 105.0
        open_ = close.copy()
        high = close * 1.01
        low = close * 0.99
        market = _synthetic_market_from_arrays(dates, open_, high, low, close)

        preset = parse_preset(
            {
                "meta": {"id": "swing_only", "name": "單波段"},
                "buckets": [
                    {
                        "name": "波段桶",
                        "weight": 1.0,
                        "entry": {"type": "drawdown_rebound", "lookback": 20, "drawdown": -0.08, "rebound": 0.02},
                        "exit": {"type": "trailing_stop", "activate_gain": 0.12, "pullback": 0.06, "min_profit": 0.0},
                    }
                ],
            },
            source_name="swing.toml",
        )
        ps = parse_portfolio_state(
            {
                "as_of_date": str(dates[79]),
                "buckets": [{"name": "波段桶", "invested": 100_000.0, "cash": 0.0, "avg_cost": 130.0}],
            }
        )
        rep = simulate_preset_replay(preset, market, Account(), ViewerCosts(), ps)
        self.assertIsNotNone(rep)
        self.assertEqual(len([t for t in rep.trades if t.side == "sell"]), 0)
        self.assertEqual(rep.rebalance_stats["loss_sells"], 0)

        other_preset = self._make_four_bucket_preset()
        ps_other = parse_portfolio_state(
            {"as_of_date": str(dates[79]), "buckets": [{"name": "不存在的桶", "invested": 1000.0, "cash": 0.0}]}
        )
        self.assertIsNone(simulate_preset_replay(other_preset, market, Account(), ViewerCosts(), ps_other))

    def test_cashflows_underweight_routing_and_leveraged_hand_audit(self):
        c = np.array([100.0, 100.0, 150.0, 250.0])
        mv = np.array([100.0, 100.0, 150.0, 250.0])
        w = np.array([0.2, 0.2, 0.3, 0.3])
        alloc = route_cash_underweight(80.0, c, mv, w)
        expected = 80.0 * np.array([56.0, 56.0, 84.0, 0.0]) / 196.0
        self.assertLessEqual(float(np.max(np.abs(alloc - expected))), 1e-12)

        close_arr = np.array([100.0, 105.0, 99.75, 104.7375], dtype=np.float64)
        nav2 = build_leveraged_nav(close_arr, leverage=2.0, annual_drag=0.015)
        hand = [10.0]
        for i in range(1, len(close_arr)):
            r1 = close_arr[i] / close_arr[i - 1] - 1.0
            hand.append(hand[-1] * (1.0 + 2.0 * r1 - 0.015 / 252.0))
        self.assertLessEqual(float(np.max(np.abs(nav2 - np.array(hand)))), 1e-12)

        n = 260
        dates = np.array([np.datetime64("2024-01-02") + np.timedelta64(i, "D") for i in range(n)])
        close = 100.0 * np.power(1.004, np.arange(n))
        open_ = close * 0.999
        high = close * 1.005
        low = close * 0.995
        market = _synthetic_market_from_arrays(dates, open_, high, low, close)
        preset = self._make_four_bucket_preset(reb_mode="funnel_guardrail", core_cash_mode="buy_now", guardrail_band=0.05)

        ps = parse_portfolio_state(
            {
                "as_of_date": str(dates[80]),
                "buckets": [
                    {"name": "核心1x", "invested": 200_000.0, "cash": 0.0, "unrealized_return": 0.05},
                    {"name": "核心2x", "invested": 200_000.0, "cash": 0.0, "unrealized_return": 0.10},
                    {"name": "減碼層", "invested": 300_000.0, "cash": 0.0, "unrealized_return": 0.05},
                    {"name": "波段桶", "invested": 300_000.0, "cash": 0.0, "unrealized_return": 0.05},
                ],
                "cashflows": [{"date": str(dates[100]), "amount": 50_000.0, "note": "單筆"}],
                "recurring_cashflow": {"amount": 20_000.0, "day_of_month": 5},
            }
        )
        rep = simulate_preset_replay(preset, market, Account(), ViewerCosts(), ps)
        self.assertIsNotNone(rep)
        self.assertGreater(rep.total_injected, 50_000.0)
        self.assertGreater(rep.rebalance_stats["stage3_guardrail_sells"], 0)
        self.assertEqual(rep.rebalance_stats["loss_sells"], 0)
        snap_sum = sum(b["cash"] + b["market_value"] for b in rep.bucket_snapshots)
        self.assertLessEqual(abs(snap_sum - rep.tomorrow_signals["total_nav"]), 1e-2)

    def test_replay_zero_lookahead_truncation(self):
        market = _make_market(days=450, seed=19)
        preset = self._make_four_bucket_preset()
        as_of = str(market.dates[200])
        ps = parse_portfolio_state(
            {
                "as_of_date": as_of,
                "total_invested": 1_000_000.0,
                "total_cash": 1_500_000.0,
                "unrealized_return": -0.02,
                "recurring_cashflow": {"amount": 30_000.0, "day_of_month": 5},
            }
        )
        full_rep = simulate_preset_replay(preset, market, Account(), ViewerCosts(), ps)
        self.assertIsNotNone(full_rep)
        for cut in (260, 340, 410):
            sub_m = _truncate_market(market, cut)
            sub_rep = simulate_preset_replay(preset, sub_m, Account(), ViewerCosts(), ps)
            self.assertIsNotNone(sub_rep)
            ln = len(sub_rep.equity)
            diff_eq = float(np.max(np.abs(sub_rep.equity - full_rep.equity[:ln])))
            diff_pos = float(np.max(np.abs(sub_rep.position - full_rep.position[:ln])))
            self.assertEqual(diff_eq, 0.0)
            self.assertEqual(diff_pos, 0.0)

    def test_cli_with_portfolio_state_and_validation(self):
        with self.assertRaises(ConfigError):
            parse_portfolio_state({"as_of_date": "2024-01-01"})
        with self.assertRaises(ConfigError):
            parse_portfolio_state({"as_of_date": "2024-01-01", "total_invested": 100, "total_cash": 100, "buckets": [{"name": "A"}]})

        with tempfile.TemporaryDirectory() as tmp:
            data_dir = os.path.join(tmp, "data")
            out_html = os.path.join(tmp, "viewer_replay.html")
            write_csv(data_dir, days=700, seed=7)
            write_volume_csv(data_dir, days=700, seed=7)
            rc = main(
                [
                    "viewer",
                    "--config",
                    EXAMPLE_VIEWER_TOML,
                    "--data-dir",
                    data_dir,
                    "--portfolio-state",
                    EXAMPLE_PORTFOLIO_STATE,
                    "--output",
                    out_html,
                ]
            )
            self.assertEqual(rc, 0)
            with open(out_html, encoding="utf-8") as f:
                html_text = f.read()
            bundle = _extract_embedded_bundle(html_text)
            self.assertIn("portfolio_state", bundle["meta"])
            replayed = [s for s in bundle["strategies"] if s.get("replay") is not None]
            self.assertGreaterEqual(len(replayed), 2)


def test_matched_exposure_baseline_for_leveraged_preset():
    """含槓桿桶 Preset 應自動以同曝險 All-in（而非純 1× All-in）計算基準與超額報酬。"""
    import tomllib
    from dataclasses import replace
    from pathlib import Path
    from twbacktest.viewer_bundle import build_viewer_bundle
    from twbacktest.viewer_config import load_viewer_config, parse_preset
    from twbacktest.viewer_replay import run_matched_baseline_series

    market = _make_market(days=420)
    vc = replace(
        load_viewer_config("examples/viewer/viewer.toml"),
        account=Account(cash=1_000_000.0, cash_rate=0.015),
        costs=ViewerCosts(),
        start_date=str(market.dates[250]),
    )
    raw = tomllib.loads(Path("examples/viewer/04_leveraged_funnel_sample.toml").read_text(encoding="utf-8"))
    preset_lev = parse_preset(raw, source_name="04_leveraged_funnel_sample.toml")
    eq_m, metrics_m, exp_m = run_matched_baseline_series(preset_lev, market, vc.account, vc.costs, start_idx=250)
    assert abs(exp_m - 1.25) <= 1e-6
    assert abs(metrics_m["exposure"] - 1.25) <= 1e-6

    bundle = build_viewer_bundle(vc, [preset_lev], market)
    s0 = bundle["strategies"][0]
    assert "baseline" in s0
    assert abs(s0["baseline"]["exposure"] - 1.25) <= 1e-6
    assert "1.25×" in s0["baseline"]["label"]
    assert abs(s0["metrics"]["baseline_max_drawdown"] - s0["baseline"]["metrics"]["max_drawdown"]) <= 1e-6
    expected_excess_pp = round((s0["metrics"]["total_return"] - s0["baseline"]["metrics"]["total_return"]) * 100.0, 2)
    assert abs(s0["metrics"]["excess_total_pp"] - expected_excess_pp) <= 0.05


class SignalAnchorReplayContractTest(unittest.TestCase):
    def _make_swing_preset(self):
        return parse_preset(
            {
                "meta": {"id": "swing_anchor", "name": "波段訊號錨點測試"},
                "buckets": [
                    {
                        "name": "波段桶",
                        "weight": 1.0,
                        "entry": {"type": "drawdown_rebound", "lookback": 20, "drawdown": -0.10, "rebound": 0.02, "fill": "touch"},
                        "exit": {"type": "trailing_stop", "activate_gain": 0.15, "pullback": 0.08, "min_profit": 0.0, "fill": "touch"},
                    }
                ],
            },
            source_name="swing_anchor.toml",
        )

    def test_signal_anchor_inherit_strategy_preserves_buy_signal_and_zero_stop_loss(self):
        # 0..29 橫盤 100 → 30..38 急跌至 85（啟動反彈監控）→ 39..42 反彈買進（~86.7）→ 43..59 漲至 112（+29%，已啟動移動停利）
        # → 60 (as_of_date) 收 108；使用者在 108 帶 +1.8% 未實現（真實成本 ~106.09）進場
        # → 61..62 跌至 102（低於 112*0.92=103.04，但低於真實成本 106.09，必須受零停損保護不賣）
        # → 63..68 漲至 120（新高 120）→ 69..72 回落至 109（觸及 120*0.92=110.4 > 106.09，獲利賣出）
        n = 75
        dates = np.array([np.datetime64("2024-01-02") + np.timedelta64(i, "D") for i in range(n)])
        close = np.full(n, 100.0, dtype=np.float64)
        close[30:39] = np.linspace(100.0, 85.0, 9)
        close[39] = 88.0
        close[40:58] = np.linspace(90.0, 112.0, 18)
        close[58] = 112.0
        close[59] = 110.0
        close[60] = 108.0
        close[61:63] = [104.0, 102.0]
        close[63:69] = np.linspace(105.0, 120.0, 6)
        close[69:73] = [116.0, 110.0, 109.0, 109.0]
        close[73:] = 109.0
        open_ = close.copy()
        high = close * 1.005
        low = close * 0.995

        preset = self._make_swing_preset()
        mkt_at_asof = _synthetic_market_from_arrays(dates[:61], open_[:61], high[:61], low[:61], close[:61])
        mkt_full = _synthetic_market_from_arrays(dates, open_, high, low, close)

        # 預設 inherit_strategy：在 as_of_date 當天應已繼承歷史買訊與波段高點 112，且移動停利已啟動
        ps_inherit = parse_portfolio_state(
            {
                "as_of_date": str(dates[60]),
                "buckets": [{"name": "波段桶", "invested": 100_000.0, "cash": 0.0, "unrealized_return": 0.018}],
            }
        )
        rep_asof = simulate_preset_replay(preset, mkt_at_asof, Account(), ViewerCosts(), ps_inherit)
        tb_inh = rep_asof.tomorrow_signals["buckets"][0]
        self.assertEqual(tb_inh["signal_anchor_status"], "inherited")
        self.assertLess(tb_inh["signal_entry_price"], 92.0)
        self.assertAlmostEqual(tb_inh["peak_close"], 112.0, places=2)
        self.assertEqual(tb_inh["conditions"][0]["action"], "sell")
        # 112 * 0.92 = 103.04 < 真實成本 ~106.09，明日觸發價應被零停損地板夾住不低於真實成本
        self.assertGreaterEqual(tb_inh["conditions"][0]["trigger_price"], tb_inh["avg_cost"])

        # 跑完整後段：61..62 跌到 102 不可虧損賣出，69..72 創高 120 回落到 110.4 才獲利賣出
        rep_full = simulate_preset_replay(preset, mkt_full, Account(), ViewerCosts(), ps_inherit)
        self.assertEqual(rep_full.rebalance_stats["loss_sells"], 0)
        sells = [t for t in rep_full.trades if t.side == "sell"]
        self.assertEqual(len(sells), 1)
        self.assertGreater(sells[0].trade_return, 0.0)
        self.assertGreaterEqual(sells[0].date, str(dates[69]))

        # 對照組 cost_basis：以個人成本 ~106.09 起算，波段高為 108，尚未啟動移動停利
        ps_cost = parse_portfolio_state(
            {
                "as_of_date": str(dates[60]),
                "signal_anchor": "cost_basis",
                "buckets": [{"name": "波段桶", "invested": 100_000.0, "cash": 0.0, "unrealized_return": 0.018}],
            }
        )
        rep_cost = simulate_preset_replay(preset, mkt_at_asof, Account(), ViewerCosts(), ps_cost)
        tb_cost = rep_cost.tomorrow_signals["buckets"][0]
        self.assertEqual(tb_cost["signal_anchor_status"], "cost_basis")
        self.assertAlmostEqual(tb_cost["signal_entry_price"], tb_cost["avg_cost"], places=2)
        self.assertEqual(tb_cost["conditions"][0]["action"], "hold")

    def test_signal_anchor_orphan_position_policies(self):
        # 全程未觸發買訊（一路溫和上漲，策略在 as_of_date 為空手）
        n = 90
        dates = np.array([np.datetime64("2024-01-02") + np.timedelta64(i, "D") for i in range(n)])
        close = np.full(n, 100.0, dtype=np.float64)
        close[61:64] = [95.0, 94.0, 96.0]  # 跌破真實成本 ~98.04，驗證零停損
        close[64:74] = np.linspace(98.0, 112.0, 10)  # 漲到 112
        close[74:80] = [108.0, 102.5, 102.0, 102.0, 102.0, 102.0]  # 112*0.92=103.04 > 真實成本 98.04
        close[80:] = 102.0
        open_ = close.copy()
        high = close * 1.005
        low = close * 0.995
        preset = self._make_swing_preset()
        mkt_asof = _synthetic_market_from_arrays(dates[:61], open_[:61], high[:61], low[:61], close[:61])
        mkt_full = _synthetic_market_from_arrays(dates, open_, high, low, close)

        # fallback_cost_basis（預設）：標記過渡倉，尚未啟動移動停利
        ps_fb = parse_portfolio_state(
            {
                "as_of_date": str(dates[60]),
                "buckets": [{"name": "波段桶", "invested": 100_000.0, "cash": 0.0, "unrealized_return": 0.02}],
            }
        )
        rep_fb = simulate_preset_replay(preset, mkt_asof, Account(), ViewerCosts(), ps_fb)
        tb_fb = rep_fb.tomorrow_signals["buckets"][0]
        self.assertEqual(tb_fb["signal_anchor_status"], "orphan_fallback_cost")
        self.assertEqual(tb_fb["conditions"][0]["action"], "hold")

        # immediate_trailing：直接啟動移動停利，跌破成本不賣、創高 112 回落至 103.04 獲利賣出
        ps_imm = parse_portfolio_state(
            {
                "as_of_date": str(dates[60]),
                "orphan_position_policy": "immediate_trailing",
                "buckets": [{"name": "波段桶", "invested": 100_000.0, "cash": 0.0, "unrealized_return": 0.02}],
            }
        )
        rep_imm_asof = simulate_preset_replay(preset, mkt_asof, Account(), ViewerCosts(), ps_imm)
        tb_imm = rep_imm_asof.tomorrow_signals["buckets"][0]
        self.assertEqual(tb_imm["signal_anchor_status"], "orphan_immediate_trailing")
        self.assertEqual(tb_imm["conditions"][0]["action"], "sell")

        rep_imm_full = simulate_preset_replay(preset, mkt_full, Account(), ViewerCosts(), ps_imm)
        self.assertEqual(rep_imm_full.rebalance_stats["loss_sells"], 0)
        sells = [t for t in rep_imm_full.trades if t.side == "sell"]
        self.assertEqual(len(sells), 1)
        self.assertGreater(sells[0].trade_return, 0.0)

    def test_signal_anchor_manual_and_config_validation(self):
        n = 65
        dates = np.array([np.datetime64("2024-01-02") + np.timedelta64(i, "D") for i in range(n)])
        close = np.full(n, 100.0, dtype=np.float64)
        close[20] = 85.0
        close[21:45] = np.linspace(86.0, 115.0, 24)
        close[45:] = 108.0
        open_ = close.copy()
        high = close * 1.005
        low = close * 0.995
        mkt = _synthetic_market_from_arrays(dates, open_, high, low, close)
        preset = self._make_swing_preset()

        # manual by signal_entry_date：自動從 day 20 (85.0) 算至 as_of_date，波段高點自動抓到 115.0 並啟動移動停利
        ps_date = parse_portfolio_state(
            {
                "as_of_date": str(dates[60]),
                "buckets": [
                    {
                        "name": "波段桶",
                        "invested": 100_000.0,
                        "cash": 0.0,
                        "unrealized_return": 0.01,
                        "signal_entry_date": str(dates[20]),
                    }
                ],
            }
        )
        rep_date = simulate_preset_replay(preset, mkt, Account(), ViewerCosts(), ps_date)
        tb_d = rep_date.tomorrow_signals["buckets"][0]
        self.assertEqual(tb_d["signal_anchor_status"], "manual")
        self.assertAlmostEqual(tb_d["signal_entry_price"], 85.0, places=2)
        self.assertAlmostEqual(tb_d["peak_close"], 115.0, places=2)
        self.assertEqual(tb_d["conditions"][0]["action"], "sell")

        # manual by signal_entry_price
        ps_px = parse_portfolio_state(
            {
                "as_of_date": str(dates[60]),
                "buckets": [
                    {
                        "name": "波段桶",
                        "invested": 100_000.0,
                        "cash": 0.0,
                        "unrealized_return": 0.01,
                        "signal_entry_price": 90.0,
                    }
                ],
            }
        )
        rep_px = simulate_preset_replay(preset, mkt, Account(), ViewerCosts(), ps_px)
        tb_p = rep_px.tomorrow_signals["buckets"][0]
        self.assertEqual(tb_p["signal_anchor_status"], "manual")
        self.assertAlmostEqual(tb_p["signal_entry_price"], 90.0, places=2)
        self.assertEqual(tb_p["conditions"][0]["action"], "sell")

        # Schema 拒絕測試（反向契約）
        bad_cases = [
            {"as_of_date": "2024-03-01", "total_invested": 100, "total_cash": 100, "signal_anchor": "invalid"},
            {"as_of_date": "2024-03-01", "total_invested": 100, "total_cash": 100, "orphan_position_policy": "invalid"},
            {"as_of_date": "2024-03-01", "total_invested": 100, "total_cash": 100, "signal_anchor": "manual"},
            {
                "as_of_date": "2024-03-01",
                "buckets": [{"name": "A", "invested": 100, "signal_entry_price": 80.0, "signal_entry_date": "2024-02-01"}],
            },
            {
                "as_of_date": "2024-03-01",
                "buckets": [{"name": "A", "invested": 100, "signal_entry_date": "2024-03-05"}],
            },
            {
                "as_of_date": "2024-03-01",
                "buckets": [{"name": "A", "invested": 100, "signal_anchor": "manual"}],
            },
            {
                "as_of_date": "2024-03-01",
                "buckets": [{"name": "A", "invested": 100, "signal_anchor": "cost_basis", "signal_entry_price": 80.0}],
            },
        ]
        for raw in bad_cases:
            with self.subTest(raw=raw):
                with self.assertRaises(ConfigError):
                    parse_portfolio_state(raw)
