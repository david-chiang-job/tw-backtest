"""讀入股價指數與報酬指數兩份 CSV（支援單檔或按年切分目錄），檢查後換算報酬指數的開高低。"""
from __future__ import annotations

import csv
import hashlib
import os
import re
from dataclasses import dataclass
from datetime import date

import numpy as np


class DataError(ValueError):
    """資料檔不合格；訊息寫出檔名、日期或行號、原因。"""


@dataclass(frozen=True)
class SourceFile:
    name: str
    rows: int
    start: str
    end: str
    sha256: str


@dataclass(frozen=True)
class VolumeData:
    dates: np.ndarray
    volume: np.ndarray
    turnover: np.ndarray
    transactions: np.ndarray
    source: SourceFile


@dataclass(frozen=True)
class Market:
    dates: np.ndarray
    open: np.ndarray
    high: np.ndarray
    low: np.ndarray
    close: np.ndarray
    price_index: SourceFile
    total_return: SourceFile
    volume: np.ndarray | None = None
    turnover: np.ndarray | None = None
    transactions: np.ndarray | None = None
    volume_source: SourceFile | None = None


_PRICE_COLS = ["date", "open", "high", "low", "close"]
_TR_COLS = ["date", "close"]
_VOLUME_COLS = ["date", "volume", "turnover", "transactions"]
_YEAR_CSV_RE = re.compile(r"^\d{4}\.csv$")


def resolve_csv_source(path) -> str | None:
    """解析單一 CSV 檔或按年切分目錄（傳入 foo.csv 若單檔不存在且同名目錄 foo/ 存在則自動回退）。"""
    p = os.fspath(path)
    if os.path.isfile(p) or os.path.isdir(p):
        return p
    if p.lower().endswith(".csv"):
        stem = p[:-4]
        if os.path.isdir(stem):
            return stem
    return None


def list_csv_files(path) -> list[str]:
    """回傳實際要讀取的 CSV 檔案清單（單檔回傳單一元素；目錄回傳依年份排序之 YYYY.csv）。"""
    resolved = resolve_csv_source(path)
    if resolved is None:
        raise FileNotFoundError(os.fspath(path))
    if os.path.isfile(resolved):
        return [resolved]
    names = sorted(n for n in os.listdir(resolved) if _YEAR_CSV_RE.match(n) and os.path.isfile(os.path.join(resolved, n)))
    if not names:
        raise DataError(f"{os.path.basename(resolved)}/: 目錄內找不到任何 YYYY.csv 檔案")
    return [os.path.join(resolved, n) for n in names]


def _read(path, cols):
    raw_path = os.fspath(path)
    resolved = resolve_csv_source(raw_path)
    if resolved is None:
        with open(raw_path, "rb"):  # 保留原生 FileNotFoundError 行為
            pass

    if os.path.isfile(resolved):
        name = os.path.basename(resolved)
        with open(resolved, "rb") as f:
            raw = f.read()
        sha = hashlib.sha256(raw).hexdigest()
        files = [(name, raw, None)]
    else:
        dir_name = os.path.basename(os.path.normpath(resolved))
        name = f"{dir_name}/"
        csv_paths = list_csv_files(resolved)
        hasher = hashlib.sha256()
        files = []
        for fp in csv_paths:
            fname = os.path.basename(fp)
            with open(fp, "rb") as f:
                raw = f.read()
            hasher.update(fname.encode("utf-8") + b"\n" + raw)
            files.append((f"{dir_name}/{fname}", raw, fname[:4]))
        sha = hasher.hexdigest()

    out = []
    prev = None
    for disp_name, raw, expected_year in files:
        try:
            text = raw.decode("utf-8-sig")
        except UnicodeDecodeError as e:
            raise DataError(f"{disp_name}: 不是 UTF-8（{e}）") from None
        reader = csv.reader(text.splitlines())
        header = next(reader, None)
        if header != cols:
            raise DataError(f"{disp_name}: 標頭必須是 {','.join(cols)}，實際是 {header}")
        for lineno, row in enumerate(reader, start=2):
            if len(row) != len(cols):
                raise DataError(f"{disp_name}: 第 {lineno} 行欄位數應為 {len(cols)}")
            try:
                d = date.fromisoformat(row[0])
            except ValueError:
                raise DataError(f"{disp_name}: 第 {lineno} 行日期不是 YYYY-MM-DD：{row[0]!r}") from None
            if len(row[0]) != 10:
                raise DataError(f"{disp_name}: 第 {lineno} 行日期不是 YYYY-MM-DD：{row[0]!r}")
            if expected_year is not None and row[0][:4] != expected_year:
                raise DataError(f"{disp_name}: 第 {lineno} 行日期 {row[0]} 不屬於年份 {expected_year}")
            if prev is not None and d <= prev:
                raise DataError(f"{disp_name}: 第 {lineno} 行日期 {row[0]} 沒有嚴格遞增")
            prev = d
            vals = []
            for col, s in zip(cols[1:], row[1:]):
                try:
                    v = float(s)
                except ValueError:
                    raise DataError(f"{disp_name}: {row[0]} 的 {col} 不是數字：{s!r}") from None
                if not np.isfinite(v) or v <= 0:
                    raise DataError(f"{disp_name}: {row[0]} 的 {col} 必須是有限正數：{s!r}")
                vals.append(v)
            out.append((row[0], vals))
    if not out:
        raise DataError(f"{name}: 沒有資料列")
    src = SourceFile(name, len(out), out[0][0], out[-1][0], sha)
    return out, src


def load_volume(volume) -> VolumeData:
    """讀入大盤成交量 CSV（date,volume,turnover,transactions）。"""
    v_rows, v_src = _read(volume, _VOLUME_COLS)
    n = len(v_rows)
    vol = np.empty(n)
    turn = np.empty(n)
    tx = np.empty(n)
    for i, (_, (vv, tv, xv)) in enumerate(v_rows):
        vol[i] = vv
        turn[i] = tv
        tx[i] = xv
    dates = np.array([d for d, _ in v_rows], dtype="datetime64[D]")
    return VolumeData(dates, vol, turn, tx, v_src)


def load_market(price_index, total_return, volume=None) -> Market:
    p_rows, p_src = _read(price_index, _PRICE_COLS)
    t_rows, t_src = _read(total_return, _TR_COLS)
    first = t_rows[0][0]
    p_rows = [r for r in p_rows if r[0] >= first]
    p_by_date = {d: v for d, v in p_rows}
    for d, _ in t_rows:
        if d not in p_by_date:
            raise DataError(f"{p_src.name}: 缺少 {d}（報酬指數 {t_src.name} 有這一天）")
    t_dates = {d for d, _ in t_rows}
    for d, _ in p_rows:
        if d not in t_dates:
            raise DataError(f"{p_src.name}: {d} 在報酬指數 {t_src.name} 沒有")
    n = len(t_rows)
    o = np.empty(n); h = np.empty(n); lo = np.empty(n); c = np.empty(n)
    for i, (d, (tc,)) in enumerate(t_rows):
        po, ph, pl, pc = p_by_date[d]
        if not (pl <= po <= ph and pl <= pc <= ph):
            raise DataError(f"{p_src.name}: {d} 開高低收不合理（需 最低 ≤ 開、收 ≤ 最高）")
        ratio = tc / pc
        o[i] = po * ratio
        h[i] = ph * ratio
        lo[i] = pl * ratio
        c[i] = tc
    dates = np.array([d for d, _ in t_rows], dtype="datetime64[D]")
    if volume is None:
        return Market(dates, o, h, lo, c, p_src, t_src)
    v_rows, v_src = _read(volume, _VOLUME_COLS)
    v_rows = [r for r in v_rows if r[0] >= first]
    v_by_date = {d: v for d, v in v_rows}
    for d, _ in t_rows:
        if d not in v_by_date:
            raise DataError(f"{v_src.name}: 缺少 {d}（報酬指數 {t_src.name} 有這一天）")
    for d, _ in v_rows:
        if d not in t_dates:
            raise DataError(f"{v_src.name}: {d} 在報酬指數 {t_src.name} 沒有")
    vol = np.empty(n); turn = np.empty(n); tx = np.empty(n)
    for i, (d, _) in enumerate(t_rows):
        vv, tv, xv = v_by_date[d]
        vol[i] = vv
        turn[i] = tv
        tx[i] = xv
    return Market(dates, o, h, lo, c, p_src, t_src, vol, turn, tx, v_src)
