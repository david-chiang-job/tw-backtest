"""零相依單檔離線 HTML＋互動 SVG 渲染器。

嚴格只依賴 ViewerBundle JSON 契約，不接觸回測引擎或原始 CSV；
產出純原生 HTML / CSS / JS / SVG（無外部 CDN、無需伺服器、Chrome file:// 直接開啟）。
"""

from __future__ import annotations

import html
import json
import os
from functools import lru_cache
from importlib import resources

from .viewer_bundle import validate_viewer_bundle


@lru_cache(maxsize=1)
def _load_html_template() -> str:
    assets = resources.files(__package__).joinpath("viewer_assets")
    template = assets.joinpath("viewer.html").read_text(encoding="utf-8")
    style = assets.joinpath("viewer.css").read_text(encoding="utf-8").removesuffix("\n")
    script_ui = assets.joinpath("viewer_ui.js").read_text(encoding="utf-8").removesuffix("\n")
    script_charts = assets.joinpath("viewer_charts.js").read_text(encoding="utf-8").removesuffix("\n")
    return (
        template.replace("__STYLE__", style)
        .replace("__SCRIPT_UI__", script_ui)
        .replace("__SCRIPT_CHARTS__", script_charts)
    )


def render_viewer_html(bundle: dict) -> str:
    """從 ViewerBundle JSON 字典渲染出零相依單檔離線 HTML 字串。"""
    validate_viewer_bundle(bundle)
    title = html.escape(str(bundle.get("title") or "tw-backtest Viewer"))
    raw_json = json.dumps(bundle, ensure_ascii=False, separators=(",", ":"))
    safe_json = raw_json.replace("</", "<\\/")
    return (
        _load_html_template()
        .replace("__TITLE__", title)
        .replace("__BUNDLE_JSON__", safe_json)
    )


def write_viewer_html(bundle: dict, output_path: str) -> str:
    """渲染並寫出單檔 HTML。"""
    html_text = render_viewer_html(bundle)
    out = os.path.abspath(output_path)
    parent = os.path.dirname(out)
    if parent:
        os.makedirs(parent, exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        f.write(html_text)
    return out
