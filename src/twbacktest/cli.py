"""命令列：run 跑整批並寫 scores.csv、windows.csv、orders.csv、run.json 與圖表資料四份檔；score 只用逐窗結果重新評分排名。"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import platform
import sys
import time
from dataclasses import asdict, fields
from importlib import metadata

import numba
import numpy as np

from . import synthetic
from .charts import write_charts
from .config import ConfigError, load_config, shared_run
from .data import load_market, resolve_csv_source
from .grid import expand
from .kernel import Accounts
from .runner import run_strategies
from .scoring import RANK_BY, WindowMetrics, rank, summarize
from .viewer_bundle import build_viewer_bundle, write_viewer_bundle
from .viewer_config import load_portfolio_state, load_presets_dir, load_viewer_config
from .report_html import write_report_html
from .viewer_html import write_viewer_html
from .viewer_server import CHILD_ENV_FLAG, run_with_code_watcher, serve_viewer

WINDOW_HEAD = ["strategy", "kind", "start", "end", "cycle"]
METRIC_NAMES = [f.name for f in fields(WindowMetrics)]
ORDER_HEAD = WINDOW_HEAD + ["tier", "trade_date", "trigger", "price", "units", "fee", "tax",
                            "cash_before", "cash_after", "units_after"]
BASELINE = "baseline"
RECORD_FILE = "run.json"
PACKAGE = "tw-backtest"


class _W:  # summarize 只需要 kind 與 key
    def __init__(self, kind, key):
        self.kind, self.key = kind, key


def _num(x):
    return repr(float(x))


def _path_name(path):
    return ".".join(str(p) for p in path)


def _write_scores(path, strategies, result):
    axes = list(strategies[0].picks) if strategies else []
    score_names = list(result.summary)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["rank", "strategy"] + [_path_name(p) for p in axes] + score_names)
        for r, i in enumerate(result.ranking, start=1):
            w.writerow([r, int(i)] + [repr(strategies[i].picks[p]) for p in axes]
                       + [_num(result.summary[k][i]) for k in score_names])


def _window_rows(label_rows, windows, dates):
    start = np.repeat(windows.starts, np.diff(windows.ptr))
    for name, metrics in label_rows:
        for e in range(len(windows.ends)):
            key = int(windows.key[e])
            yield [name, str(windows.kind[e]), str(dates[start[e]]), str(dates[windows.ends[e]]),
                   str(dates[key]) if key >= 0 else ""] + [_num(getattr(metrics, m)[e]) for m in METRIC_NAMES]


def _write_windows(path, result, dates):
    def one(m, row):
        return WindowMetrics(**{n: getattr(m, n)[row] for n in METRIC_NAMES})

    rows = [(str(i), one(result.top_metrics, j)) for j, i in enumerate(result.top)]
    rows.append((BASELINE, one(result.baseline_metrics, 0)))
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(WINDOW_HEAD + METRIC_NAMES)
        w.writerows(_window_rows(rows, result.windows, dates))


def _qty(x):
    """股數：整數寫整數，其餘照 _num。"""
    return str(int(x)) if float(x).is_integer() else _num(x)


def _order_rows(label, trades, row, tier_names, windows, dates):
    """一組策略的 orders 列：每個窗口一一列出成交日不晚於終點的成交，窗口順序同 windows.csv。"""
    f = trades.fills
    J = len(windows.starts)
    job_of = np.repeat(np.arange(J), np.diff(windows.ptr))
    for e in range(len(windows.ends)):
        job = row * J + int(job_of[e])
        lo, hi = int(f.offset[job]), int(f.offset[job + 1])
        hi = lo + int(np.searchsorted(f.day[lo:hi], windows.ends[e], side="right"))
        if lo == hi:
            continue
        key = int(windows.key[e])
        head = [label, str(windows.kind[e]), str(dates[windows.starts[job_of[e]]]), str(dates[windows.ends[e]]),
                str(dates[key]) if key >= 0 else ""]
        for i in range(lo, hi):
            tier = BASELINE if tier_names is None else tier_names[int(f.tier[i])]
            yield head + [tier, str(dates[f.day[i]]), _num(trades.trigger[i]), _num(f.price[i]), _qty(f.qty[i]),
                          _num(f.fee[i]), _num(f.tax[i]), _num(f.cash_before[i]), _num(f.cash_after[i]),
                          _qty(f.units_after[i])]


def _write_orders(path, result, strategies, dates, which="top"):
    """which 是 "top"（跟 windows.csv 相同）或 "kept"；baseline 一律另加在最後。"""
    ids, trades = (result.top, result.top_trades) if which == "top" else (result.kept, result.kept_trades)
    groups = [(str(i), trades, r, [t.name for t in strategies[i].config.tiers]) for r, i in enumerate(ids)]
    groups.append((BASELINE, result.baseline_trades, 0, None))
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(ORDER_HEAD)
        for g in groups:
            w.writerows(_order_rows(*g, result.windows, dates))


def _framework():
    """套件版本與 commit；commit 只有從 git 網址安裝時 pip 才記下，其他裝法是 None。"""
    try:
        dist = metadata.distribution(PACKAGE)
    except metadata.PackageNotFoundError:
        return {"name": PACKAGE, "version": None, "commit": None}
    direct = json.loads(dist.read_text("direct_url.json") or "{}")
    return {"name": PACKAGE, "version": dist.version, "commit": direct.get("vcs_info", {}).get("commit_id")}


def _write_record(path, cfg_path, data, market, secs):
    """對帳用：哪一版框架、哪份行情與設定、什麼執行環境跑出這批輸出。"""
    with open(cfg_path, "rb") as f:
        cfg_sha = hashlib.sha256(f.read()).hexdigest()
    doc = {"version": 1,
           "framework": _framework(),
           "runtime": {"python": platform.python_version(), "numpy": np.__version__, "numba": numba.__version__},
           "inputs": {"price_index": asdict(market.price_index), "total_return": asdict(market.total_return)},
           "config": {"name": os.path.basename(cfg_path), "sha256": cfg_sha, "values": data},
           "seconds": round(secs, 3)}
    with open(path, "w", encoding="utf-8") as f:
        json.dump(doc, f, ensure_ascii=False, indent=2, default=str)  # TOML 的日期寫成 ISO 字串
        f.write("\n")


def read_windows(path):
    """讀 windows.csv，回傳 (策略標籤 list, WindowMetrics [S, E], 窗口 kind/key 物件)。分組鍵同一個日期對到同一個整數。"""
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.reader(f))
    if rows[0] != WINDOW_HEAD + METRIC_NAMES:
        raise ValueError(f"windows.csv 欄位不符：{rows[0]}")
    labels = list(dict.fromkeys(r[0] for r in rows[1:]))
    by = {k: [] for k in labels}
    for r in rows[1:]:
        by[r[0]].append(r)
    first = by[labels[0]]
    sig = [(r[1], r[2], r[3], r[4]) for r in first]
    for k in labels:
        if [(r[1], r[2], r[3], r[4]) for r in by[k]] != sig:
            raise ValueError(f"策略 {k} 的窗口跟 {labels[0]} 不同")
    kind = np.array([r[1] for r in first])
    key = np.array([int(np.datetime64(r[4], "D").astype(np.int64)) if r[4] else -1 for r in first], dtype=np.int64)
    cols = {n: np.array([[float(r[5 + j]) for r in by[k]] for k in labels]) for j, n in enumerate(METRIC_NAMES)}
    return labels, WindowMetrics(**cols), _W(kind, key)


def score_file(path, by=RANK_BY):
    """回傳 (標籤, summary, 名次)；baseline 列算分數但不參與名次。"""
    labels, metrics, w = read_windows(path)
    summary = summarize(metrics, w)
    if by not in summary:
        raise KeyError(f"沒有分數欄 {by!r}；可用：{sorted(summary)}")
    idx = [i for i, k in enumerate(labels) if k != BASELINE]
    order = rank({by: summary[by][idx]}, by)
    return labels, summary, [idx[i] for i in order]


def _market(data, base, folder=None):
    """folder 有給就蓋過設定檔的 [data] dir；檔名照舊讀設定檔。"""
    d = data.get("data", {})
    folder = folder or os.path.join(base, d.get("dir", "."))
    return load_market(os.path.join(folder, d.get("price_index", synthetic.PRICE_FILE)),
                       os.path.join(folder, d.get("total_return", synthetic.TOTAL_RETURN_FILE)))


def cmd_run(a):
    cfg_path = os.path.abspath(a.config)
    data = load_config(cfg_path)
    strategies = expand(data)
    run = shared_run([s.config for s in strategies])
    market = _market(data, os.path.dirname(cfg_path), os.path.abspath(a.data) if a.data else None)
    t0 = time.perf_counter()
    result = run_strategies(strategies, market, keep_top=run.keep_windows, threads=run.threads)
    secs = time.perf_counter() - t0
    os.makedirs(a.out, exist_ok=True)
    _write_scores(os.path.join(a.out, "scores.csv"), strategies, result)
    _write_windows(os.path.join(a.out, "windows.csv"), result, market.dates)
    _write_orders(os.path.join(a.out, "orders.csv"), result, strategies, market.dates)
    _write_record(os.path.join(a.out, RECORD_FILE), cfg_path, data, market, secs)
    drawn = write_charts(a.out, result, strategies, market, which="top")
    print(f"組數 {len(strategies)}，每塊 {result.chunk_size} 組，執行緒 {result.threads}，{secs:.2f} 秒")
    print(f"圖 {len(drawn)} 張")
    for r, i in enumerate(result.ranking[:5], start=1):
        print(f"{r}. 策略 {int(i)} {RANK_BY}={result.summary[RANK_BY][i]:.6g} {dict((_path_name(p), v) for p, v in strategies[i].picks.items())}")


def cmd_score(a):
    labels, summary, order = score_file(a.windows, a.by)
    names = list(summary)
    out = open(a.out, "w", newline="", encoding="utf-8") if a.out else sys.stdout
    try:
        w = csv.writer(out)
        w.writerow(["rank", "strategy"] + names)
        for r, i in enumerate(order, start=1):
            w.writerow([r, labels[i]] + [_num(summary[k][i]) for k in names])
        for i, k in enumerate(labels):
            if k == BASELINE:
                w.writerow(["", k] + [_num(summary[n][i]) for n in names])
    finally:
        if a.out:
            out.close()


def cmd_viewer(a):
    vcfg = load_viewer_config(
        a.config,
        data_dir=a.data_dir,
        presets_dir=a.presets_dir,
        output_html=a.output,
        portfolio_state=a.portfolio_state,
    )
    presets = load_presets_dir(vcfg.presets_dir)
    price_path = os.path.join(vcfg.data.dir, vcfg.data.price_index)
    tr_path = os.path.join(vcfg.data.dir, vcfg.data.total_return)
    vol_path = None
    if vcfg.data.volume:
        cand = os.path.join(vcfg.data.dir, vcfg.data.volume)
        resolved = resolve_csv_source(cand)
        if resolved is not None:
            vol_path = resolved
        else:
            raise OSError(f"找不到設定的成交量檔案：{cand}")
    else:
        default_vol = os.path.join(vcfg.data.dir, synthetic.VOLUME_FILE)
        resolved = resolve_csv_source(default_vol)
        if resolved is not None:
            vol_path = resolved

    market = load_market(price_path, tr_path, volume=vol_path)
    ps_cfg = load_portfolio_state(vcfg.portfolio_state) if vcfg.portfolio_state else None
    bundle = build_viewer_bundle(vcfg, presets, market, portfolio_state=ps_cfg)
    out_html = write_viewer_html(bundle, vcfg.output_html)
    if a.bundle_out:
        write_viewer_bundle(bundle, a.bundle_out)
    print(f"策略 {len(presets)} 套，交易日 {len(market.dates)} 天，已產出 {out_html}")


def cmd_report(a):
    out_html = write_report_html(a.spec, a.out)
    print(f"已產出研究報告離線預覽：{out_html}")


def cmd_serve(a):
    if a.watch_code and os.environ.get(CHILD_ENV_FLAG) != "1":
        child_argv = ["serve", "--config", a.config, "--host", a.host, "--port", str(a.port), "--no-watch-code"]
        if a.data_dir:
            child_argv.extend(["--data-dir", a.data_dir])
        if a.presets_dir:
            child_argv.extend(["--presets-dir", a.presets_dir])
        if a.portfolio_state:
            child_argv.extend(["--portfolio-state", a.portfolio_state])
        if a.no_portfolio_state:
            child_argv.append("--no-portfolio-state")
        if a.refresh_cmd:
            child_argv.extend(["--refresh-cmd", a.refresh_cmd])
        if a.refresh_cwd:
            child_argv.extend(["--refresh-cwd", a.refresh_cwd])
        if a.open_browser:
            child_argv.append("--open")
        if a.quiet:
            child_argv.append("--quiet")
        return run_with_code_watcher(child_argv)
    return serve_viewer(
        a.config,
        data_dir=a.data_dir,
        presets_dir=a.presets_dir,
        portfolio_state=None if a.no_portfolio_state else a.portfolio_state,
        auto_portfolio_state=not a.no_portfolio_state,
        host=a.host,
        port=a.port,
        open_browser=a.open_browser,
        refresh_cmd=a.refresh_cmd,
        refresh_cwd=a.refresh_cwd,
        quiet=a.quiet,
    )


def main(argv=None):
    ap = argparse.ArgumentParser(prog="twbacktest")
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="跑整批策略")
    r.add_argument("config")
    r.add_argument("--out", required=True, help="輸出資料夾")
    r.add_argument("--data", help="行情資料夾，蓋過設定檔的 [data] dir；相對路徑從目前資料夾算")
    r.set_defaults(fn=cmd_run)
    s = sub.add_parser("score", help="用 windows.csv 重新評分排名")
    s.add_argument("windows")
    s.add_argument("--by", default=RANK_BY)
    s.add_argument("--out")
    s.set_defaults(fn=cmd_score)
    v = sub.add_parser("viewer", help="建置靜態單檔 HTML 訊號檢視與明日觸發工具")
    v.add_argument("--config", required=True, help="viewer.toml 設定檔路徑")
    v.add_argument("--data-dir", help="覆蓋設定檔的 [data].dir（行情資料夾）")
    v.add_argument("--presets-dir", help="覆蓋設定檔的 [presets].dir（策略資料夾）")
    v.add_argument("--output", help="覆蓋設定檔的 [output].html（輸出 HTML 路徑）")
    v.add_argument("--portfolio-state", help="選填：外部投資組合現況檔 portfolio_state.toml 路徑（覆蓋設定檔）")
    v.add_argument("--bundle-out", help="選填：另存 ViewerBundle JSON 供除錯或外部整合")
    v.set_defaults(fn=cmd_viewer)
    sv = sub.add_parser("serve", help="啟動本地即時重算伺服器，策略與現況修改後瀏覽器自動生效")
    sv.add_argument("--config", required=True, help="viewer.toml 設定檔路徑")
    sv.add_argument("--data-dir", help="覆蓋設定檔的 [data].dir（行情資料夾）")
    sv.add_argument("--presets-dir", help="覆蓋設定檔的 [presets].dir（策略資料夾）")
    sv.add_argument("--portfolio-state", help="選填：外部投資組合現況檔 portfolio_state.toml 路徑")
    sv.add_argument("--no-portfolio-state", action="store_true", help="停用自動偵測 viewer.toml 同目錄之 portfolio_state.toml")
    sv.add_argument("--host", default="127.0.0.1", help="監聽主機（預設：127.0.0.1）")
    sv.add_argument("--port", type=int, default=8765, help="監聽埠號（預設：8765）")
    sv.add_argument("--open", action="store_true", dest="open_browser", help="啟動後自動開啟瀏覽器")
    sv.add_argument("--refresh-cmd", help="選填：網頁「更新行情」按鈕要執行的外部更新指令")
    sv.add_argument("--refresh-cwd", help="選填：執行 --refresh-cmd 的工作目錄（預設為 viewer.toml 所在目錄）")
    sv.add_argument("--no-watch-code", action="store_false", dest="watch_code", default=True, help="停用 twbacktest 原始碼變動自動重啟")
    sv.add_argument("--quiet", action="store_true", help="減少 HTTP 存取日誌輸出")
    sv.set_defaults(fn=cmd_serve)
    rp = sub.add_parser("report", help="依通用 ReportSpec JSON 產出與看盤同風格的離線互動研究報告 HTML")
    rp.add_argument("--spec", required=True, help="report_spec.json 路徑")
    rp.add_argument("--out", required=True, help="輸出離線 HTML 路徑")
    rp.set_defaults(fn=cmd_report)
    a = ap.parse_args(argv)
    try:
        rc = a.fn(a)
        if isinstance(rc, int):
            return rc
    except (ConfigError, ValueError, KeyError, OSError) as e:
        print(f"錯誤：{e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
