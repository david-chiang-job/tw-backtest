"""tw-backtest 測試共用夾具：合成行情建構、截斷與內嵌 ViewerBundle 擷取。"""

from __future__ import annotations

import json
import os
import re
import tempfile

import numpy as np

from twbacktest.data import Market, SourceFile, load_market
from twbacktest.synthetic import write_csv, write_volume_csv


def extract_embedded_bundle(html_text: str) -> dict:
    """從單檔離線 HTML 中擷取內嵌的 viewer-bundle JSON。"""
    m = re.search(
        r'<script id="viewer-bundle" type="application/json">(.*?)</script>',
        html_text,
        flags=re.DOTALL,
    )
    assert m is not None, "HTML 中找不到內嵌的 viewer-bundle JSON"
    raw = m.group(1).replace("<\\/", "</")
    return json.loads(raw)


def make_synthetic_market(days: int = 400, seed: int = 11) -> Market:
    """透過 synthetic CSV 產生含成交量的合成行情物件。"""
    with tempfile.TemporaryDirectory() as tmp:
        write_csv(tmp, days=days, seed=seed)
        write_volume_csv(tmp, days=days, seed=seed)
        return load_market(
            os.path.join(tmp, "taiex.csv"),
            os.path.join(tmp, "taiex-total-return.csv"),
            volume=os.path.join(tmp, "taiex-volume.csv"),
        )


def make_market_from_ohlc(
    dates,
    open_,
    high,
    low,
    close,
    *,
    source_name: str = "<synthetic>",
) -> Market:
    """由記憶體內 OHLC 陣列直接組裝含固定成交量的 Market 物件。"""
    src = SourceFile(source_name, len(dates), str(dates[0]), str(dates[-1]), "0" * 64)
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


def truncate_market(m: Market, cut: int) -> Market:
    """將 Market 物件截斷至前 cut 個交易日（用於零前瞻稽核）。"""
    dates = m.dates[:cut]
    src = SourceFile(
        m.price_index.name,
        len(dates),
        str(dates[0]),
        str(dates[-1]),
        m.price_index.sha256,
    )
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
