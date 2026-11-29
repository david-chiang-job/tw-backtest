"""通用研究報告離線互動 HTML 模板（report_html.py 與 twbacktest report CLI）單元測試。

全程僅使用純合成假資料，零私人策略或真實行情。
"""

from __future__ import annotations

import csv
import json
import os
import tempfile
import unittest

from twbacktest.cli import main as cli_main
from twbacktest.report_html import (
    SCHEMA_VERSION,
    load_report_spec,
    render_report_html,
    validate_report_spec,
    write_report_html,
)


class ReportHtmlTemplateTest(unittest.TestCase):
    def _sample_spec(self, csv_path: str | None = None, svg_path: str | None = None) -> dict:
        tables = []
        if csv_path:
            tables.append({
                "title": "主實驗比較表",
                "tab_label": "主比較",
                "csv_path": csv_path,
                "filter": {"mode": "M1"},
                "columns": [
                    {"key": "name", "label": "組別"},
                    {"key": "ret", "label": "報酬", "suffix": "%"},
                ],
                "label_map": {"A": "方案甲"},
                "highlight_rows": ["方案甲"],
            })
        else:
            tables.append({
                "title": "內嵌表格",
                "headers": ["組別", "數值"],
                "rows": [["X", "10.5%"], ["Y", "12.0%"]],
            })

        charts = [
            {
                "type": "timeseries",
                "title": "合成淨值走勢",
                "dates": ["2020-01-01", "2020-06-01", "2021-01-01"],
                "series": [
                    {"id": "s1", "label": "基準"},
                    {"id": "s2", "label": "測試組", "color": "#10b981"},
                ],
                "panels": [
                    {
                        "title": "淨值",
                        "unit": "M",
                        "log_scale": True,
                        "markers": ["2020-06-01"],
                        "data": {"s1": [10.0, 11.2, 12.5], "s2": [10.0, 12.0, 14.0]},
                    }
                ],
            }
        ]
        if svg_path:
            charts.append({
                "type": "svg",
                "title": "附圖 1",
                "svg_path": svg_path,
            })

        return {
            "schema_version": SCHEMA_VERSION,
            "header": {
                "title": "合成策略對照報告 <Test>",
                "meta": "合成資料 2020–2021",
                "badges": [{"text": "PASS", "tone": "green"}],
            },
            "callout": {
                "title": "摘要結論",
                "body": "測試組勝出。",
                "tone": "success",
            },
            "tables": tables,
            "charts": charts,
        }

    def test_validate_rejects_bad_specs(self):
        with self.assertRaises(ValueError):
            validate_report_spec({"schema_version": 999, "header": {"title": "x"}})
        with self.assertRaises(ValueError):
            validate_report_spec({"schema_version": 1, "header": {}})
        with self.assertRaises(ValueError):
            validate_report_spec({"schema_version": 1, "header": {"title": "ok"}, "tables": [{}]})
        with self.assertRaises(ValueError):
            validate_report_spec({"schema_version": 1, "header": {"title": "ok"}, "charts": [{"type": "pie"}]})

    def test_render_inline_and_xss_escape(self):
        spec = self._sample_spec()
        spec["callout"]["body"] = "</script><script>alert(1)</script>"
        out = render_report_html(spec)
        self.assertIn("<title>合成策略對照報告 &lt;Test&gt;</title>", out)
        self.assertNotIn("</script><script>alert(1)", out)
        self.assertIn("--bg: #f8fafc;", out)
        self.assertIn("tw-backtest 通用研究報告離線預覽模板", out)
        # 驗證版面順序：重點結論 -> 互動走勢圖 -> 靜態圖 -> 詳細數據附錄（置底）
        self.assertLess(out.index('id="calloutSlot"'), out.index('id="chartsSlot"'))
        self.assertLess(out.index('id="chartsSlot"'), out.index('id="svgsSlot"'))
        self.assertLess(out.index('id="svgsSlot"'), out.index('id="tablesSlot"'))

    def test_csv_svg_loading_and_cli_roundtrip(self):
        with tempfile.TemporaryDirectory() as td:
            csv_p = os.path.join(td, "metrics.csv")
            with open(csv_p, "w", encoding="utf-8", newline="") as f:
                w = csv.writer(f)
                w.writerow(["mode", "name", "ret"])
                w.writerow(["M1", "A", "12.5"])
                w.writerow(["M1", "B", "10.1"])
                w.writerow(["M2", "C", "9.0"])

            svg_p = os.path.join(td, "sample.svg")
            with open(svg_p, "w", encoding="utf-8") as f:
                f.write('<svg xmlns="http://www.w3.org/2000/svg" width="100" height="40"><rect width="100" height="40" fill="#eee"/></svg>')

            spec_p = os.path.join(td, "report_spec.json")
            spec = self._sample_spec(csv_path="metrics.csv", svg_path="sample.svg")
            with open(spec_p, "w", encoding="utf-8") as f:
                json.dump(spec, f, ensure_ascii=False)

            loaded = load_report_spec(spec_p)
            self.assertEqual(loaded["tables"][0]["rows"], [["方案甲", "12.5%"], ["B", "10.1%"]])
            self.assertIn("<svg", loaded["charts"][1]["svg_markup"])

            out_html = os.path.join(td, "out", "preview.html")
            rc = cli_main(["report", "--spec", spec_p, "--out", out_html])
            self.assertEqual(rc, 0)
            self.assertTrue(os.path.isfile(out_html))
            with open(out_html, encoding="utf-8") as f:
                content = f.read()
            self.assertIn("方案甲", content)
            self.assertIn("12.5%", content)
            self.assertIn("width=\\\"100\\\"", content)


if __name__ == "__main__":
    unittest.main()
