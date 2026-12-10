"""Tests for gain_graduate exit, strict_profit reentry_switch, and viewer leverage level."""
from __future__ import annotations

import unittest

import numpy as np

from twbacktest import multi_bucket, viewer_bundle, viewer_config, viewer_html
from twbacktest.config import Account
from twbacktest.data import Market, SourceFile
from twbacktest.viewer_config import BucketSpec, PresetConfig, PresetMeta, RebalanceSpec, ViewerConfig, ViewerCosts


def _make_synthetic_market(n: int = 900) -> Market:
    rng = np.random.default_rng(42)
    dates = np.array([np.datetime64("2020-01-01") + np.timedelta64(i, "D") for i in range(n)])
    close = np.empty(n, dtype=np.float64)
    close[0] = 100.0
    for i in range(1, n):
        if 380 <= i <= 420:
            r = -0.012  # sharp crash -> triggers D2
        elif 421 <= i <= 540:
            r = 0.008   # strong rebound -> triggers +50% graduation on 2x
        elif 620 <= i <= 655:
            r = -0.012  # second crash -> triggers strict_profit 1x->2x reentry_switch
        elif 656 <= i <= 760:
            r = 0.007
        else:
            r = 0.0005 + float(rng.normal(0.0, 0.004))
        close[i] = max(10.0, close[i - 1] * (1.0 + r))
    open_ = np.roll(close, 1)
    open_[0] = close[0]
    high = np.maximum(open_, close) * 1.006
    low = np.minimum(open_, close) * 0.994
    src = SourceFile(name="synthetic.csv", rows=n, start=str(dates[0]), end=str(dates[-1]), sha256="0" * 64)
    return Market(dates=dates, open=open_, high=high, low=low, close=close, price_index=src, total_return=src)


def _make_preset(with_reentry: bool = True) -> PresetConfig:
    b_core = BucketSpec(
        name="Core 1x",
        weight=0.70,
        symbol="SYN1X",
        leverage=1.0,
        entry={"type": "rvol_ma_ladder", "ma_days": 360, "vol_window": 360, "rungs": [{"k_sigma": -9.0, "fraction": 0.5}, {"k_sigma": -14.0, "fraction": 0.5}], "fill": "touch", "band": (0.10, 0.90)},
        exit={"type": "hold"},
        fill_priority=2,
    )
    b_lev2 = BucketSpec(
        name="Lev 2x",
        weight=0.30,
        symbol="SYN2X",
        leverage=2.0,
        annual_drag=0.045,
        entry={"type": "rvol_ma_ladder", "ma_days": 360, "vol_window": 360, "rungs": [{"k_sigma": -9.0, "fraction": 0.5}, {"k_sigma": -14.0, "fraction": 0.5}], "fill": "touch", "band": (0.10, 0.90)},
        exit={"type": "gain_graduate", "target_gain": 0.50, "graduate_target": "Core 1x", "min_profit": 0.0, "fill": "touch", "band": (0.10, 0.90)},
        guardrail_target="Core 1x",
        reentry_switch="strict_profit" if with_reentry else "none",
        fill_priority=1,
    )
    return PresetConfig(
        meta=PresetMeta(id="test_grad", name="Test Graduation", description="synthetic test"),
        source_name="test.toml",
        kind="buckets",
        buckets=(b_core, b_lev2),
        rebalance=RebalanceSpec(mode="funnel_guardrail", core_cash_mode="buy_now", guardrail_band=0.15, check_schedule="month_start"),
    )


class GainGraduateTest(unittest.TestCase):
    def test_gain_graduate_and_reentry_switch_zero_loss(self):
        mkt = _make_synthetic_market()
        preset = _make_preset(with_reentry=True)
        spec = multi_bucket.PortfolioSpec.from_preset(preset)
        res = multi_bucket.run_multi_bucket(spec, mkt)

        grad_sells = [t for t in res.trades if t.side == "sell" and "畢業轉入" in t.reason]
        self.assertGreaterEqual(len(grad_sells), 1, "Expected at least one gain_graduate transfer")
        for t in grad_sells:
            self.assertIsNotNone(t.trade_return)
            self.assertGreaterEqual(t.trade_return, 0.49)

        # Zero loss sells across all trades
        for t in res.trades:
            if t.side == "sell" and t.trade_return is not None:
                self.assertGreaterEqual(t.trade_return, -1e-9)

        # Effective leverage exceeds 1.0 when holding 2x bucket
        self.assertGreater(float(np.max(res.effective_leverage)), 1.05)

    def test_viewer_bundle_exposes_effective_leverage_and_html_uses_leverage_label(self):
        mkt = _make_synthetic_market()
        preset = _make_preset(with_reentry=True)
        vc = ViewerConfig(data=None, presets_dir=".", output_html="out.html", account=Account(), costs=ViewerCosts())
        bundle = viewer_bundle.build_viewer_bundle(vc, [preset], mkt)
        s0 = bundle["strategies"][0]
        self.assertIn("effective_leverage", s0)
        self.assertEqual(len(s0["effective_leverage"]), len(s0["position"]))
        self.assertGreater(max(s0["effective_leverage"]), max(s0["position"]) + 0.05)

        html_out = viewer_html.render_viewer_html(bundle)
        self.assertIn("槓桿水位", html_out)
        self.assertIn("正 2 以 2 倍曝險計", html_out)

    def test_config_validation_rejects_invalid_graduate_target(self):
        raw = {
            "meta": {"id": "bad", "name": "Bad"},
            "buckets": [
                {
                    "name": "B1",
                    "weight": 1.0,
                    "entry": {"type": "ma_below", "days": 60, "threshold": -0.05},
                    "exit": {"type": "gain_graduate", "target_gain": 0.50, "graduate_target": "Missing"},
                }
            ],
        }
        with self.assertRaisesRegex(viewer_config.ConfigError, "不存在於"):
            viewer_config.parse_preset(raw, source_name="bad.toml")
