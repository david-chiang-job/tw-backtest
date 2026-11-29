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
