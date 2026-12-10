"""twbacktest viewer 單元與整合測試：契約解耦、核心對帳、明日反推與動態選單。"""

from __future__ import annotations

import os
import shutil
import tempfile
import unittest

import numpy as np

from twbacktest.baseline import run_baseline_fills
from twbacktest.cli import main
from twbacktest.config import Account, ConfigError, Costs
from twbacktest.data import Market, SourceFile, load_market
from twbacktest.grid import IndicatorCache, Strategy
from twbacktest.kernel import run_accounts_with_fills
from twbacktest.signals import build_signals
from twbacktest.synthetic import write_csv, write_volume_csv
from twbacktest.viewer_bundle import SCHEMA_VERSION, build_viewer_bundle, validate_viewer_bundle
from twbacktest.viewer_config import (
    ViewerCosts,
    BucketSpec,
    load_presets_dir,
    load_viewer_config,
    parse_preset,
)
from twbacktest.viewer_engine import simulate_preset
from twbacktest.viewer_tomorrow import compute_bucket_tomorrow
from twbacktest.viewer_types import BucketEndState
from twbacktest.viewer_html import render_viewer_html
from twbacktest.windows import Windows
from tests.fixtures import extract_embedded_bundle

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EXAMPLE_VIEWER_TOML = os.path.join(REPO_ROOT, "examples", "viewer", "viewer.toml")
EXAMPLE_PRESETS_DIR = os.path.join(REPO_ROOT, "examples", "viewer", "presets")


def _make_synthetic_market(closes: list[float], *, turnovers: list[float] | None = None) -> Market:
    n = len(closes)
    dates = np.array([np.datetime64("2020-01-01") + np.timedelta64(i, "D") for i in range(n)], dtype="datetime64[D]")
    c = np.asarray(closes, dtype=np.float64)
    o = c.copy()
    h = c * 1.005
    lo = c * 0.995
    src = SourceFile("syn.csv", n, str(dates[0]), str(dates[-1]), "0" * 64)
    turn = np.asarray(turnovers, dtype=np.float64) if turnovers is not None else None
    vol_src = SourceFile("vol.csv", n, str(dates[0]), str(dates[-1]), "1" * 64) if turn is not None else None
    return Market(dates, o, h, lo, c, src, src, volume=turn, turnover=turn, transactions=turn, volume_source=vol_src)


class ViewerDecoupledBundleTest(unittest.TestCase):
    def test_minimal_synthetic_bundle_renders_standalone_html(self):
        minimal = {
            "schema_version": SCHEMA_VERSION,
            "title": "最小合成契約測試",
            "meta": {
                "generated_at": "2026-01-01T00:00:00+00:00",
                "framework_version": "0.5.0",
                "start_date": "2025-01-02",
                "end_date": "2025-01-04",
                "trading_days": 3,
                "sources": {},
                "account": {"cash": 1000000, "cash_rate": 0.01},
                "costs": {"buy_fee": 0.0005, "sell_fee": 0.0005, "sell_tax": 0.001, "slippage": 0.0},
            },
            "prices": {
                "dates": ["2025-01-02", "2025-01-03", "2025-01-04"],
                "open": [100.0, 102.0, 105.0],
                "high": [103.0, 104.0, 106.0],
                "low": [99.0, 101.0, 103.0],
                "close": [102.0, 103.0, 105.0],
                "turnover": None,
            },
            "baseline": {
                "equity": [1000000.0, 1010000.0, 1030000.0],
                "metrics": {
                    "final_nav": 1030000.0,
                    "multiple": 1.03,
                    "total_return": 0.03,
                    "cagr": 0.1,
                    "max_drawdown": 0.01,
                },
            },
            "strategies": [
                {
                    "id": "min_strat",
                    "name": "最小契約策略",
                    "group": "測試群組",
                    "description": "驗證前端只依賴 ViewerBundle JSON",
                    "status": "active",
                    "kind": "state_machine",
                    "equity": [1000000.0, 1005000.0, 1040000.0],
                    "position": [0.0, 1.0, 1.0],
                    "trades": [],
                    "overlay_lines": [],
                    "sub_indicators": [],
                    "metrics": {
                        "final_nav": 1040000.0,
                        "multiple": 1.04,
                        "total_return": 0.04,
                        "cagr": 0.12,
                        "excess_total_pp": 1.0,
                        "excess_cagr_pp": 2.0,
                        "max_drawdown": 0.01,
                        "baseline_max_drawdown": 0.01,
                        "trade_count": 0,
                        "buy_count": 0,
                        "sell_count": 0,
                        "win_rate": None,
                        "flat_ratio": 0.3333,
                    },
                    "tomorrow_signals": {
                        "as_of_date": "2025-01-04",
                        "last_close": 105.0,
                        "current_position": 1.0,
                        "buckets": [
                            {
                                "bucket": "主桶",
                                "weight": 1.0,
                                "state": "holding",
                                "state_label": "持股中",
                                "avg_cost": 101.0,
                                "unrealized_return": 0.0396,
                                "conditions": [
                                    {
                                        "action": "sell",
                                        "label": "測試停利",
                                        "execution_mode": "intraday_touch",
                                        "execution_label": "盤中觸價（可盤前預掛）",
                                        "trigger_price": 112.5,
                                        "pct_from_close": 0.071429,
                                        "volume_note": None,
                                        "summary": "明日漲至 112.50 觸發賣出。",
                                    }
                                ],
                            }
                        ],
                    },
                }
            ],
        }
        out = render_viewer_html(minimal)
        self.assertIn("最小契約策略", out)
        self.assertIn("112.5", out)
        # 嚴禁任何外部 CDN 相依
        self.assertNotIn("https://", out.replace("http://www.w3.org/2000/svg", ""))
        self.assertNotIn("cdn.", out.lower())
        embedded = extract_embedded_bundle(out)
        self.assertEqual(embedded["strategies"][0]["id"], "min_strat")
        # 行情過期提醒：容器（預設隱藏、位於頂欄前）、判斷函式與啟動呼叫都要在
        self.assertIn('id="stale-banner"', out)
        self.assertIn("function staleExpectedDate(", out)
        self.assertIn("initStaleBanner();", out)
        self.assertLess(out.index('id="stale-banner"'), out.index('<header class="topbar">'))
        self.assertRegex(out, r'id="stale-banner"[^>]*hidden')

    def test_validate_rejects_bad_bundle(self):
        with self.assertRaises(ValueError):
            validate_viewer_bundle({"schema_version": 999})
        with self.assertRaises(ValueError):
            validate_viewer_bundle({"schema_version": SCHEMA_VERSION, "meta": {}, "prices": {"dates": []}, "baseline": {}, "strategies": []})


class ViewerCoreParityTest(unittest.TestCase):
    def test_tiers_preset_matches_core_kernel_exactly(self):
        with tempfile.TemporaryDirectory() as tmp:
            p, t = write_csv(tmp, days=900, seed=7)
            market = load_market(p, t)
            presets = load_presets_dir(EXAMPLE_PRESETS_DIR)
            tiers_preset = [x for x in presets if x.kind == "tiers"][0]

            vcfg = load_viewer_config(
                EXAMPLE_VIEWER_TOML,
                data_dir=tmp,
                presets_dir=EXAMPLE_PRESETS_DIR,
                output_html=os.path.join(tmp, "out.html"),
            )
            bundle = build_viewer_bundle(vcfg, [tiers_preset], market)
            s_out = bundle["strategies"][0]

            # 直接呼叫 tw-backtest 核心對帳
            n = len(market.close)
            win = Windows(
                starts=np.array([0], dtype=np.int64),
                ends=np.array([n - 1], dtype=np.int64),
                ptr=np.array([0, 1], dtype=np.int64),
                kind=np.array(["full"]),
                key=np.array([-1], dtype=np.int64),
            )
            strat = Strategy(tiers_preset.core_config, {})
            sig = build_signals([strat], market, cache=IndicatorCache(market.close))
            acc, fills = run_accounts_with_fills(
                sig, market, win.starts, win.ends, win.ptr,
                account=vcfg.account, costs=vcfg.costs.to_core_costs(), threads=1,
            )
            b_acc, _ = run_baseline_fills(
                market, win, account=vcfg.account, costs=vcfg.costs.to_core_costs(), threads=1,
            )

            # 1. 終點淨值與 All-in 差距誤差 <= 1e-6（bundle 四捨五入到小數 2 位）
            core_nav = float(acc.nav[0, 0])
            core_b_nav = float(b_acc.nav[0, 0])
            self.assertAlmostEqual(s_out["equity"][-1], round(core_nav, 2), places=2)
            self.assertAlmostEqual(bundle["baseline"]["equity"][-1], round(core_b_nav, 2), places=2)

            core_excess_pp = ((core_nav / vcfg.account.cash - 1.0) - (core_b_nav / vcfg.account.cash - 1.0)) * 100.0
            self.assertAlmostEqual(s_out["metrics"]["excess_total_pp"], core_excess_pp, delta=1e-3)

            # 2. 歷史成交日與成交價逐筆 100% 吻合
            self.assertEqual(len(s_out["trades"]), len(fills.day))
            for tr, d_idx, p_fill, qty_fill in zip(s_out["trades"], fills.day, fills.price, fills.qty):
                self.assertEqual(tr["date"], str(market.dates[int(d_idx)]))
                self.assertAlmostEqual(tr["price"], float(p_fill), delta=1e-4)
                self.assertAlmostEqual(tr["qty"], float(qty_fill), delta=1e-4)

    def test_tiers_daily_position_and_tomorrow_position_match_core_kernel(self):
        """契約：當 tiers 策略的每日部位或明日持倉與核心引擎不符時，測試會紅。"""
        with tempfile.TemporaryDirectory() as tmp:
            p, t = write_csv(tmp, days=900, seed=1)
            market = load_market(p, t)
            presets = load_presets_dir(EXAMPLE_PRESETS_DIR)
            tiers_preset = [x for x in presets if x.kind == "tiers"][0]

            vcfg = load_viewer_config(
                EXAMPLE_VIEWER_TOML,
                data_dir=tmp,
                presets_dir=EXAMPLE_PRESETS_DIR,
                output_html=os.path.join(tmp, "out.html"),
            )
            bundle = build_viewer_bundle(vcfg, [tiers_preset], market)
            s_out = bundle["strategies"][0]

            # 直接向核心引擎取每日終點淨值，並由 fills.qty 獨立累計每日持股（不沿用 viewer_tiers 邏輯）
            n = len(market.close)
            strat = Strategy(tiers_preset.core_config, {})
            sig = build_signals([strat], market, cache=IndicatorCache(market.close))
            acc, fills = run_accounts_with_fills(
                sig,
                market,
                np.array([0], dtype=np.int64),
                np.arange(n, dtype=np.int64),
                np.array([0, n], dtype=np.int64),
                account=vcfg.account,
                costs=vcfg.costs.to_core_costs(),
                threads=1,
            )

            # 前提檢查：須同時經過空手、買進與減碼且末日持倉非零，避免零部位造成假綠
            self.assertTrue(np.any(fills.qty > 0))
            self.assertTrue(np.any(fills.qty < 0))

            daily_qty = np.zeros(n, dtype=np.float64)
            np.add.at(daily_qty, fills.day, fills.qty)
            core_units = np.cumsum(daily_qty)
            core_daily_nav = acc.nav[0]
            expected_pos = np.where(core_daily_nav > 0.0, core_units * market.close / core_daily_nav, 0.0)

            self.assertTrue(np.any(expected_pos == 0.0))
            self.assertGreater(float(expected_pos[-1]), 0.0)

            # 1. 每日 position 與 effective_leverage 逐日對上核心引擎（bundle 四捨五入至小數 4 位）
            self.assertEqual(len(s_out["position"]), n)
            np.testing.assert_allclose(s_out["position"], expected_pos, rtol=0, atol=1e-4)
            np.testing.assert_allclose(s_out["effective_leverage"], expected_pos, rtol=0, atol=1e-4)

            # 2. 明日訊號的目前持倉須等於最後一天的核心部位（tomorrow_signals 四捨五入至小數 6 位）
            self.assertAlmostEqual(
                s_out["tomorrow_signals"]["current_position"],
                float(expected_pos[-1]),
                delta=1e-6,
            )


class TomorrowSignalInverseTest(unittest.TestCase):
    def test_intraday_touch_ma_below_and_trailing_stop(self):
        # 5 天收盤 [100, 100, 100, 100, 100]，最後一天收 100
        market = _make_synthetic_market([100.0, 100.0, 100.0, 100.0, 100.0])
        b = BucketSpec(
            name="測試桶",
            weight=1.0,
            entry={"type": "ma_below", "days": 5, "threshold": -0.10, "fill": "touch"},
            exit={"type": "trailing_stop", "activate_gain": 0.15, "pullback": 0.08, "min_profit": 0.02, "fill": "touch"},
        )
        # 1. 空手：應反推明日觸發價 90.0 (-10%)，盤中觸價
        res_flat = compute_bucket_tomorrow(b, market, BucketEndState("測試桶", 1.0, "flat"))
        c0 = res_flat["conditions"][0]
        self.assertEqual(c0["action"], "buy")
        self.assertEqual(c0["execution_mode"], "intraday_touch")
        self.assertAlmostEqual(c0["trigger_price"], 90.0, places=2)
        self.assertAlmostEqual(c0["pct_from_close"], -0.10, places=4)

        # 2. 持股中但尚未啟動移動停利（成本 95，目前 100 僅 +5.26% < +15%）
        res_wait = compute_bucket_tomorrow(
            b, market, BucketEndState("測試桶", 1.0, "holding", avg_cost=95.0, peak_close=100.0, trailing_active=False)
        )
        c1 = res_wait["conditions"][0]
        self.assertEqual(c1["action"], "hold")
        self.assertEqual(c1["execution_mode"], "none")
        self.assertAlmostEqual(c1["trigger_price"], 95.0 * 1.15, places=2)

        # 3. 持股中且已啟動移動停利（成本 80，高點 110 -> 回落 8% = 101.2 > 保本 81.6）
        res_act = compute_bucket_tomorrow(
            b, market, BucketEndState("測試桶", 1.0, "holding", avg_cost=80.0, peak_close=110.0, trailing_active=True)
        )
        c2 = res_act["conditions"][0]
        self.assertEqual(c2["action"], "sell")
        self.assertEqual(c2["execution_mode"], "intraday_touch")
        self.assertAlmostEqual(c2["trigger_price"], 110.0 * 0.92, places=2)

    def test_drawdown_rebound_flat_and_armed_states(self):
        market = _make_synthetic_market([100.0, 120.0, 110.0, 105.0, 102.0])
        b = BucketSpec(
            name="反彈桶",
            weight=1.0,
            entry={"type": "drawdown_rebound", "lookback": 5, "drawdown": -0.15, "rebound": 0.03, "fill": "touch"},
            exit={"type": "hold"},
        )
        # 空手：近 5 日高 120，-15% = 102.0，收盤確認進入警戒
        r_flat = compute_bucket_tomorrow(b, market, BucketEndState("反彈桶", 1.0, "flat"))
        self.assertEqual(r_flat["conditions"][0]["action"], "arm_alert")
        self.assertEqual(r_flat["conditions"][0]["execution_mode"], "close_confirm")
        self.assertAlmostEqual(r_flat["conditions"][0]["trigger_price"], 102.0, places=2)

        # 已警戒（低點 100）：反彈 +3% = 103.0，盤中觸價買進
        r_armed = compute_bucket_tomorrow(b, market, BucketEndState("反彈桶", 1.0, "armed", trough_close=100.0))
        self.assertEqual(r_armed["conditions"][0]["action"], "buy")
        self.assertEqual(r_armed["conditions"][0]["execution_mode"], "intraday_touch")
        self.assertAlmostEqual(r_armed["conditions"][0]["trigger_price"], 103.0, places=2)

    def test_close_confirm_right_shoulder_and_pending_next_open(self):
        closes = [100.0 + i * 0.5 for i in range(70)]
        turns = [1e11] * 70
        market = _make_synthetic_market(closes, turnovers=turns)
        b = BucketSpec(
            name="減碼桶",
            weight=1.0,
            entry={"type": "ma_below", "days": 20, "threshold": -0.10, "fill": "touch"},
            exit={
                "type": "right_shoulder_breakdown",
                "ma_days": 10,
                "vol_window": 20,
                "vol_ratio_min": 1.4,
                "drop_sigma_window": 20,
                "drop_sigma_min": 1.5,
                "min_profit": 0.05,
                "fill": "close_next_open",
            },
        )
        r_hold = compute_bucket_tomorrow(b, market, BucketEndState("減碼桶", 1.0, "holding", avg_cost=100.0))
        c = r_hold["conditions"][0]
        self.assertEqual(c["action"], "sell")
        self.assertEqual(c["execution_mode"], "close_confirm")
        self.assertIn("中位量", c["volume_note"])
        self.assertIn("保本價", c["volume_note"])

        # 昨日收盤已確認明日開盤賣出
        r_pend = compute_bucket_tomorrow(
            b,
            market,
            BucketEndState(
                "減碼桶", 1.0, "holding", avg_cost=100.0,
                pending_next_open_side="sell", pending_next_open_reason="右肩破線確認賣出",
            ),
        )
        self.assertEqual(r_pend["conditions"][0]["execution_mode"], "next_open_confirmed")
        self.assertEqual(r_pend["conditions"][0]["action"], "sell")

    def test_right_shoulder_optional_filters_and_next_open_breakeven(self):
        # 驗證 require_black_candle、max_drawdown_from_peak、shoulder_min_gap/max_gap 與次日開盤保本保護
        n = 160
        closes = np.full(n, 100.0, dtype=np.float64)
        for i in range(1, 90):
            closes[i] = closes[i - 1] * 1.001
        # 90..95: 形成跌破 20MA 之前低 L1 (index 95)
        closes[90:96] = closes[89] * np.array([0.99, 0.985, 0.98, 0.975, 0.97, 0.965])
        # 96..110: 反彈 >= 2% 但不超過前高 H1
        for i in range(96, 111):
            closes[i] = closes[95] * (1.0 + 0.025 * (i - 95) / 15.0)
        # 111..114: 回落
        for i in range(111, 115):
            closes[i] = closes[i - 1] * 0.996
        # 115: 右肩破前低 L1 的放量黑 K（gap = 20 ∈ [8, 45]，回撤約 -5% > -12%）
        closes[115] = closes[95] * 0.97
        closes[116:] = closes[115] * 1.01

        opens = closes.copy()
        opens[115] = closes[115] * 1.02  # 黑 K
        highs = np.maximum(opens, closes) * 1.002
        lows = np.minimum(opens, closes) * 0.998
        turns = np.full(n, 2.0e11, dtype=np.float64)
        turns[115] = 4.0e11  # 量比 2.0x

        dates = np.array(["2024-01-01"] * n, dtype="datetime64[D]") + np.arange(n)
        src = SourceFile("syn.csv", "0" * 64, str(dates[0]), str(dates[-1]), n)
        mkt = Market(dates, opens, highs, lows, closes, src, src, volume=turns / 100.0, turnover=turns, volume_source=src)

        def _run_with_exit(exit_rule, custom_mkt=mkt):
            preset = parse_preset({
                "meta": {"id": "rsb_test", "name": "RSB Test", "order": 1},
                "buckets": [{
                    "name": "B1",
                    "weight": 1.0,
                    "entry": {"type": "ma_below", "days": 2, "threshold": 0.50, "fill": "touch"},
                    "exit": exit_rule,
                }],
            }, source_name="rsb.toml")
            return simulate_preset(preset, custom_mkt, Account(cash=1_000_000.0), ViewerCosts())

        base_exit = {
            "type": "right_shoulder_breakdown",
            "ma_days": 20,
            "lookback_peak": 40,
            "max_drawdown_from_peak": -0.12,
            "require_black_candle": True,
            "shoulder_min_gap": 8,
            "shoulder_max_gap": 45,
            "shoulder_rebound_min": 0.015,
            "vol_window": 20,
            "vol_ratio_min": 1.3,
            "drop_sigma_window": 20,
            "drop_sigma_min": 2.0,
            "min_profit": 0.0,
            "fill": "close_next_open",
        }
        # 正向案例：115 確認、116 開盤賣出
        res_ok = _run_with_exit(base_exit)
        sells = [t for t in res_ok.trades if t.side == "sell"]
        self.assertEqual(len(sells), 1)
        self.assertEqual(sells[0].day_index, 116)

        # 負向控制 1：改為紅 K（close > open）應被 require_black_candle 擋下
        opens_red = opens.copy()
        opens_red[115] = closes[115] * 0.99
        mkt_red = Market(dates, opens_red, np.maximum(opens_red, closes) * 1.002, np.minimum(opens_red, closes) * 0.998, closes, src, src, volume=turns / 100.0, turnover=turns, volume_source=src)
        res_red = _run_with_exit(base_exit, custom_mkt=mkt_red)
        self.assertEqual([t for t in res_red.trades if t.side == "sell"], [])

        # 負向控制 2：max_drawdown_from_peak 設為 -0.02（已跌超 2% 不追殺）應擋下
        tight_dd = dict(base_exit, max_drawdown_from_peak=-0.02)
        res_dd = _run_with_exit(tight_dd)
        self.assertEqual([t for t in res_dd.trades if t.side == "sell"], [])

        # 負向控制 3：次日開盤跳空跌破成本應被保本保護取消賣出
        opens_gap = opens.copy()
        opens_gap[116] = 80.0
        mkt_gap = Market(dates, opens_gap, np.maximum(opens_gap, closes) * 1.002, np.minimum(opens_gap, closes) * 0.998, closes, src, src, volume=turns / 100.0, turnover=turns, volume_source=src)
        res_gap = _run_with_exit(base_exit, custom_mkt=mkt_gap)
        self.assertEqual([t for t in res_gap.trades if t.side == "sell"], [])

        # 明日觸發反推：在尚未形成右肩結構時回傳 trigger_price=None
        flat_closes = [100.0 + i * 0.2 for i in range(120)]
        flat_mkt = _make_synthetic_market(flat_closes, turnovers=[2.0e11] * 120)
        b = BucketSpec(name="B1", weight=1.0, entry={"type": "ma_below", "days": 20, "threshold": -0.10, "fill": "touch"}, exit=base_exit)
        tmrw = compute_bucket_tomorrow(b, flat_mkt, BucketEndState("B1", 1.0, "holding", avg_cost=100.0))
        self.assertIsNone(tmrw["conditions"][0]["trigger_price"])
        self.assertIn("尚未形成有效右肩", tmrw["conditions"][0]["summary"])

    def test_right_shoulder_config_validation_rejects_bad_optional_params(self):
        base = {
            "meta": {"id": "bad", "name": "Bad", "order": 1},
            "buckets": [{
                "name": "B1",
                "weight": 1.0,
                "entry": {"type": "ma_below", "days": 20, "threshold": -0.10},
                "exit": {"type": "right_shoulder_breakdown", "ma_days": 20, "shoulder_min_gap": 8},
            }],
        }
        with self.assertRaises(ConfigError):
            parse_preset(base, source_name="bad.toml")
        base["buckets"][0]["exit"] = {
            "type": "right_shoulder_breakdown",
            "ma_days": 20,
            "shoulder_min_gap": 20,
            "shoulder_max_gap": 10,
        }
        with self.assertRaises(ConfigError):
            parse_preset(base, source_name="bad.toml")
        base["buckets"][0]["exit"] = {
            "type": "right_shoulder_breakdown",
            "ma_days": 20,
            "require_black_candle": "yes",
        }
        with self.assertRaises(ConfigError):
            parse_preset(base, source_name="bad.toml")


class ViewerZeroLookaheadAndCliTest(unittest.TestCase):
    def test_state_machine_zero_lookahead(self):
        with tempfile.TemporaryDirectory() as tmp:
            p, t = write_csv(tmp, days=500, seed=11)
            v = write_volume_csv(tmp, days=500, seed=11)
            full_m = load_market(p, t, volume=v)
            cut = 350
            sub_m = Market(
                full_m.dates[:cut], full_m.open[:cut], full_m.high[:cut], full_m.low[:cut], full_m.close[:cut],
                full_m.price_index, full_m.total_return,
                full_m.volume[:cut], full_m.turnover[:cut], full_m.transactions[:cut], full_m.volume_source,
            )
            presets = load_presets_dir(EXAMPLE_PRESETS_DIR)
            acc = Account(cash=1_000_000, cash_rate=0.015)
            cst = load_viewer_config(EXAMPLE_VIEWER_TOML).costs
            for preset in presets:
                with self.subTest(preset=preset.meta.id):
                    r_full = simulate_preset(preset, full_m, acc, cst)
                    r_sub = simulate_preset(preset, sub_m, acc, cst)
                    np.testing.assert_allclose(r_full.equity[:cut], r_sub.equity, rtol=0, atol=1e-9)
                    np.testing.assert_allclose(r_full.position[:cut], r_sub.position, rtol=0, atol=1e-9)

    def test_cli_dynamic_presets_add_and_remove(self):
        with tempfile.TemporaryDirectory() as tmp:
            data_dir = os.path.join(tmp, "data")
            presets_dir = os.path.join(tmp, "presets")
            out_html = os.path.join(tmp, "viewer.html")
            write_csv(data_dir, days=600, seed=4)
            write_volume_csv(data_dir, days=600, seed=4)
            shutil.copytree(EXAMPLE_PRESETS_DIR, presets_dir)

            rc = main(["viewer", "--config", EXAMPLE_VIEWER_TOML, "--data-dir", data_dir, "--presets-dir", presets_dir, "--output", out_html])
            self.assertEqual(rc, 0)
            with open(out_html, encoding="utf-8") as f:
                b1 = extract_embedded_bundle(f.read())
            self.assertEqual(len(b1["strategies"]), 3)

            # 新增一份 preset 後重跑，選單自動增加
            extra_toml = os.path.join(presets_dir, "04_extra_sample.toml")
            with open(extra_toml, "w", encoding="utf-8") as f:
                f.write(
                    '[meta]\nid = "extra_hold"\nname = "新增範例"\ngroup = "測試"\n\n'
                    '[entry]\ntype = "ma_below"\ndays = 60\nthreshold = -0.05\nfill = "touch"\n\n'
                    '[exit]\ntype = "hold"\n'
                )
            rc2 = main(["viewer", "--config", EXAMPLE_VIEWER_TOML, "--data-dir", data_dir, "--presets-dir", presets_dir, "--output", out_html])
            self.assertEqual(rc2, 0)
            with open(out_html, encoding="utf-8") as f:
                b2 = extract_embedded_bundle(f.read())
            self.assertEqual(len(b2["strategies"]), 4)
            self.assertIn("extra_hold", [s["id"] for s in b2["strategies"]])

            # 移除該 preset 後重跑，選單自動減少
            os.remove(extra_toml)
            rc3 = main(["viewer", "--config", EXAMPLE_VIEWER_TOML, "--data-dir", data_dir, "--presets-dir", presets_dir, "--output", out_html])
            self.assertEqual(rc3, 0)
            with open(out_html, encoding="utf-8") as f:
                b3 = extract_embedded_bundle(f.read())
            self.assertEqual(len(b3["strategies"]), 3)


class ViewerStartDateAndWarmupTest(unittest.TestCase):
    def test_rolling_high_prev_requires_full_lookback(self):
        from twbacktest.viewer_series import _rolling_high_prev

        close = np.arange(1.0, 20.0, dtype=np.float64)
        rh = _rolling_high_prev(close, 5)
        self.assertTrue(np.all(np.isnan(rh[:5])))
        self.assertEqual(rh[5], 5.0)
        self.assertEqual(rh[10], 10.0)

    def test_start_date_auto_and_explicit_and_validation(self):
        from dataclasses import replace

        rng = np.random.default_rng(42)
        closes = list(10000.0 * np.cumprod(1.0 + rng.normal(0.0005, 0.015, 320)))
        market = _make_synthetic_market(closes)
        vcfg = load_viewer_config(EXAMPLE_VIEWER_TOML)
        presets = load_presets_dir(vcfg.presets_dir)

        # auto: skips longest indicator warmup across presets
        b_auto = build_viewer_bundle(replace(vcfg, start_date="auto"), presets, market)
        self.assertGreater(b_auto["meta"]["start_date"], str(market.dates[0]))
        n_auto = b_auto["meta"]["trading_days"]
        self.assertEqual(len(b_auto["prices"]["dates"]), n_auto)
        self.assertEqual(len(b_auto["baseline"]["equity"]), n_auto)
        for s in b_auto["strategies"]:
            self.assertEqual(len(s["equity"]), n_auto)
            for tr in s["trades"]:
                self.assertGreaterEqual(tr["day_index"], 0)
                self.assertLess(tr["day_index"], n_auto)

        # explicit YYYY-MM-DD
        target_d = str(market.dates[100])
        b_exp = build_viewer_bundle(replace(vcfg, start_date=target_d), presets, market)
        self.assertEqual(b_exp["meta"]["start_date"], target_d)
        self.assertEqual(b_exp["meta"]["trading_days"], len(market.dates) - 100)

        # invalid start_date rejected
        with tempfile.TemporaryDirectory() as td:
            bad_cfg = os.path.join(td, "viewer.toml")
            with open(bad_cfg, "w", encoding="utf-8") as f:
                f.write(
                    'title = "bad"\n'
                    'start_date = "not-a-date"\n'
                    '[presets]\ndir = "."\n'
                    '[output]\nhtml = "out.html"\n'
                )
            with self.assertRaises(ConfigError):
                load_viewer_config(bad_cfg)


if __name__ == "__main__":
    unittest.main()
