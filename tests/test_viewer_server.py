"""本地即時重算伺服器（twbacktest serve）與雙模式 HTML 的單元／整合測試。"""

from __future__ import annotations

import json
import os
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from twbacktest import synthetic
from twbacktest import viewer_html
from twbacktest.viewer_server import ViewerRuntime, inject_live_server_ui, make_viewer_server


def _write_demo_workspace(root: Path) -> tuple[Path, Path, Path]:
    data_dir = root / "data"
    presets_dir = root / "presets"
    data_dir.mkdir(parents=True, exist_ok=True)
    presets_dir.mkdir(parents=True, exist_ok=True)

    synthetic.write_csv(str(data_dir), days=420, seed=7)
    synthetic.write_volume_csv(str(data_dir), days=420, seed=7)

    cfg = root / "viewer.toml"
    cfg.write_text(
        """title = "測試即時檢視器"
start_date = "auto"

[data]
dir = "data"
price_index = "taiex.csv"
total_return = "taiex-total-return.csv"
volume = "taiex-volume.csv"

[presets]
dir = "presets"

[output]
html = "out/viewer.html"

[account]
cash = 1000000
cash_rate = 0.015

[costs]
buy_fee = 0.0005
sell_fee = 0.0005
sell_tax = 0.001
slippage = 0.0
""",
        encoding="utf-8",
    )

    p1 = presets_dir / "01_base.toml"
    p1.write_text(
        """[meta]
id = "base_d1"
name = "基礎底倉策略"
order = 1

[[buckets]]
name = "底倉 100%"
weight = 1.0

[buckets.entry]
type = "ma_below"
days = 60
threshold = -0.05
fill = "touch"
band = [0.1, 0.9]

[buckets.exit]
type = "hold"
""",
        encoding="utf-8",
    )
    return cfg, presets_dir, data_dir


def _http_get(url: str) -> tuple[int, dict[str, str], bytes]:
    try:
        with urlopen(url, timeout=10) as resp:
            return resp.status, dict(resp.headers.items()), resp.read()
    except HTTPError as exc:
        return exc.code, dict(exc.headers.items()), exc.read()


def _http_post(url: str) -> tuple[int, bytes]:
    req = Request(url, data=b"", method="POST")
    try:
        with urlopen(req, timeout=10) as resp:
            return resp.status, resp.read()
    except HTTPError as exc:
        return exc.code, exc.read()


class TestViewerServer(unittest.TestCase):
    def test_runtime_cache_and_live_preset_crud(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg, presets_dir, _ = _write_demo_workspace(root)
            rt = ViewerRuntime(str(cfg))

            with mock.patch("twbacktest.viewer_server.build_viewer_bundle", wraps=__import__("twbacktest.viewer_bundle", fromlist=["build_viewer_bundle"]).build_viewer_bundle) as spy:
                s1 = rt.get_snapshot()
                self.assertIsNone(s1["error"])
                self.assertEqual(s1["presets_count"], 1)
                self.assertEqual(spy.call_count, 1)

                # 未變動時應命中記憶體快取
                s2 = rt.get_snapshot()
                self.assertEqual(s2["version"], s1["version"])
                self.assertEqual(spy.call_count, 1)

                # 新增策略檔應立即觸發重算
                p2 = presets_dir / "02_swing.toml"
                p2.write_text(
                    """[meta]
id = "swing_m1"
name = "新增波段策略"
order = 2

[[buckets]]
name = "波段 100%"
weight = 1.0

[buckets.entry]
type = "drawdown_rebound"
lookback = 30
drawdown = -0.06
rebound = 0.02
fill = "touch"
band = [0.1, 0.9]

[buckets.exit]
type = "trailing_stop"
activate_gain = 0.08
pullback = 0.04
min_profit = 0.0
fill = "touch"
band = [0.1, 0.9]
""",
                    encoding="utf-8",
                )
                s3 = rt.get_snapshot()
                self.assertNotEqual(s3["version"], s1["version"])
                self.assertEqual(s3["presets_count"], 2)
                self.assertEqual(spy.call_count, 2)

                # 刪除策略檔也應立即觸發重算
                p2.unlink()
                s4 = rt.get_snapshot()
                self.assertEqual(s4["presets_count"], 1)
                self.assertEqual(spy.call_count, 3)

    def test_runtime_recovers_from_toml_syntax_error(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg, presets_dir, _ = _write_demo_workspace(root)
            rt = ViewerRuntime(str(cfg))
            ok_snap = rt.get_snapshot()
            self.assertIsNone(ok_snap["error"])

            broken = presets_dir / "02_broken.toml"
            broken.write_text("[meta\nid = broken", encoding="utf-8")
            err_snap = rt.get_snapshot()
            self.assertIsNotNone(err_snap["error"])
            # 保留上一次有效 bundle，不讓伺服器崩潰
            self.assertIsNotNone(err_snap["bundle"])

            broken.unlink()
            fixed_snap = rt.get_snapshot()
            self.assertIsNone(fixed_snap["error"])
            self.assertEqual(fixed_snap["presets_count"], 1)

    def test_http_endpoints_and_refresh_cmd(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg, presets_dir, _ = _write_demo_workspace(root)
            marker = root / "refreshed.txt"
            refresh_cmd = [
                sys.executable,
                "-c",
                f"from pathlib import Path; Path({str(marker)!r}).write_text('ok', encoding='utf-8')",
            ]
            rt = ViewerRuntime(str(cfg), refresh_cmd=refresh_cmd, refresh_cwd=str(root))
            server = make_viewer_server(rt, host="127.0.0.1", port=0, quiet=True)
            port = server.server_address[1]
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            try:
                base = f"http://127.0.0.1:{port}"
                st, headers, body = _http_get(f"{base}/")
                self.assertEqual(st, 200)
                self.assertIn("text/html", headers.get("Content-Type", ""))
                self.assertIn("btn-live-toggle", body.decode("utf-8"))

                st, _, vraw = _http_get(f"{base}/api/version")
                self.assertEqual(st, 200)
                v1 = json.loads(vraw.decode("utf-8"))
                self.assertTrue(v1["has_refresh"])
                self.assertEqual(v1["presets_count"], 1)
                self.assertIsNone(v1["error"])

                st, _, braw = _http_get(f"{base}/api/bundle")
                self.assertEqual(st, 200)
                b1 = json.loads(braw.decode("utf-8"))
                self.assertEqual(b1["version"], v1["version"])
                self.assertEqual(len(b1["bundle"]["strategies"]), 1)

                # 新增 portfolio_state.toml 自動偵測生效
                ps_file = root / "portfolio_state.toml"
                ps_file.write_text(
                    f'as_of_date = "{v1["end_date"]}"\ntotal_invested = 400000\ntotal_cash = 600000\n',
                    encoding="utf-8",
                )
                st, _, vraw2 = _http_get(f"{base}/api/version")
                v2 = json.loads(vraw2.decode("utf-8"))
                self.assertNotEqual(v2["version"], v1["version"])
                st, _, braw2 = _http_get(f"{base}/api/bundle")
                b2 = json.loads(braw2.decode("utf-8"))
                self.assertIsNotNone(b2["bundle"]["strategies"][0].get("replay"))

                # 匯出離線單檔 HTML
                st, headers, exp_body = _http_get(f"{base}/export.html")
                self.assertEqual(st, 200)
                self.assertIn("attachment; filename=", headers.get("Content-Disposition", ""))
                self.assertIn("viewer-bundle", exp_body.decode("utf-8"))
                self.assertNotIn("btn-live-toggle", exp_body.decode("utf-8"))

                # POST /api/refresh 觸發外部更新指令
                st, rraw = _http_post(f"{base}/api/refresh")
                self.assertEqual(st, 200)
                rdata = json.loads(rraw.decode("utf-8"))
                self.assertTrue(rdata["ok"])
                self.assertTrue(marker.is_file())
            finally:
                server.shutdown()
                server.server_close()
                thread.join(timeout=3)

    def test_refresh_returns_400_when_unconfigured(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg, _, _ = _write_demo_workspace(root)
            rt = ViewerRuntime(str(cfg))
            server = make_viewer_server(rt, host="127.0.0.1", port=0, quiet=True)
            port = server.server_address[1]
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            try:
                st, raw = _http_post(f"http://127.0.0.1:{port}/api/refresh")
                self.assertEqual(st, 400)
                self.assertFalse(json.loads(raw.decode("utf-8"))["ok"])
            finally:
                server.shutdown()
                server.server_close()
                thread.join(timeout=3)




class TestViewerServerYearlyShard(unittest.TestCase):
    def test_fingerprint_changes_when_yearly_shard_csv_updated(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            data_dir = os.path.join(tmp, "data")
            for sub, fn, body in [
                ("taiex", "2026.csv", "date,open,high,low,close\n2026-01-02,100,105,99,104\n"),
                ("taiex-total-return", "2026.csv", "date,close\n2026-01-02,208\n"),
                ("taiex-volume", "2026.csv", "date,volume,turnover,transactions\n2026-01-02,1000,2000,300\n"),
            ]:
                os.makedirs(os.path.join(data_dir, sub), exist_ok=True)
                Path(data_dir, sub, fn).write_text(body, encoding="utf-8")
            presets_dir = os.path.join(tmp, "presets")
            os.makedirs(presets_dir, exist_ok=True)
            cfg_path = os.path.join(tmp, "viewer.toml")
            Path(cfg_path).write_text('[data]\ndir = "data"\n', encoding="utf-8")

            rt = ViewerRuntime(cfg_path, data_dir=data_dir, presets_dir=presets_dir, auto_portfolio_state=False)
            fp1 = rt.compute_fingerprint()
            Path(data_dir, "taiex", "2026.csv").write_text(
                "date,open,high,low,close\n2026-01-02,100,105,99,104\n2026-01-05,104,106,103,105\n",
                encoding="utf-8",
            )
            fp2 = rt.compute_fingerprint()
            self.assertNotEqual(fp1, fp2)


class TestInjectLiveServerUI(unittest.TestCase):
    def test_inject_applies_all_anchors_and_preserves_theme_and_stale_banner(self) -> None:
        html = inject_live_server_ui(viewer_html._HTML_TEMPLATE)
        # CSS 注入於 </style> 之前
        self.assertIn(".live-controls {", html)
        self.assertIn(".live-error-banner {", html)
        # 控制列注入於 header 內且保留深色模式切換鈕
        self.assertIn('id="btn-theme"', html)
        self.assertIn('id="btn-live-toggle"', html)
        self.assertIn('id="btn-refresh-data"', html)
        self.assertIn('id="btn-export-html"', html)
        self.assertLess(html.index('id="btn-theme"'), html.index('id="live-controls"'))
        self.assertLess(html.index('id="live-controls"'), html.index("</header>"))
        # 錯誤橫幅、可重賦值 BUNDLE/N、熱重整重跑 stale banner 與啟動呼叫
        self.assertIn('id="live-error-banner"', html)
        self.assertIn('let BUNDLE = JSON.parse(document.getElementById("viewer-bundle").textContent);', html)
        self.assertIn("let N = BUNDLE.prices.dates.length;", html)
        self.assertIn("function applyBundle(newBundle)", html)
        self.assertIn("populateHeader(true);\n    initStaleBanner();", html)
        self.assertIn("initStaleBanner();\n  attachChartInteraction", html)
        self.assertIn("renderAll();\n  initLiveServerMode();\n})();", html)

    def test_inject_raises_value_error_when_anchor_missing(self) -> None:
        with self.assertRaises(ValueError) as ctx:
            inject_live_server_ui("<html><body>minimal</body></html>")
        self.assertIn("css", str(ctx.exception))


if __name__ == "__main__":
    unittest.main()
