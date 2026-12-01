"""零相依本地即時重算伺服器（twbacktest serve）。

以 Python 標準庫 http.server 實作，透過檔案 mtime／大小指紋快取自動偵測
viewer.toml、presets/*.toml（含增刪改名）、portfolio_state.toml 與行情 CSV 的變動：
- 無變動時直接回傳記憶體快取（毫秒級）；
- 有變動時即時重跑 build_viewer_bundle() 並透過 /api/version、/api/bundle 供前端熱重整；
- 保留 /export.html 隨需下載離線單檔 HTML，並支援通用 --refresh-cmd 與 --watch-code。
"""

from __future__ import annotations

import glob
import hashlib
import html
import json
import os
import subprocess
import sys
import threading
import time
import tomllib
import webbrowser
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any
from urllib.parse import urlparse

from . import synthetic
from .config import ConfigError
from .data import list_csv_files, load_market, resolve_csv_source
from .viewer_bundle import build_viewer_bundle
from .viewer_config import load_portfolio_state, load_presets_dir, load_viewer_config
from .viewer_html import render_viewer_html

CHILD_ENV_FLAG = "_TWBACKTEST_SERVE_CHILD"


def _stat_token(path: str | None) -> tuple[str, int, int] | None:
    if not path:
        return None
    try:
        st = os.stat(path)
        return (os.path.abspath(path), int(st.st_mtime_ns), int(st.st_size))
    except OSError:
        return (os.path.abspath(path), -1, -1)


def _data_stat_tokens(path: str) -> list[tuple[str, int, int]]:
    resolved = resolve_csv_source(path)
    if resolved is None:
        return [_stat_token(path)]
    if os.path.isdir(resolved):
        try:
            return [_stat_token(fp) for fp in list_csv_files(resolved)]
        except Exception:
            return [_stat_token(resolved)]
    return [_stat_token(resolved)]


def _resolve_volume_path(data_dir: str, volume_name: str | None) -> str | None:
    if volume_name:
        cand = os.path.join(data_dir, volume_name)
        resolved = resolve_csv_source(cand)
        if resolved is not None:
            return resolved
        raise OSError(f"找不到設定的成交量檔案：{cand}")
    default_vol = os.path.join(data_dir, synthetic.VOLUME_FILE)
    resolved = resolve_csv_source(default_vol)
    if resolved is not None:
        return resolved
    return None


class ViewerRuntime:
    """管理設定檔指紋快取、即時重算與外部行情更新指令。"""

    def __init__(
        self,
        config_path: str,
        *,
        data_dir: str | None = None,
        presets_dir: str | None = None,
        portfolio_state: str | None = None,
        auto_portfolio_state: bool = True,
        refresh_cmd: str | list[str] | None = None,
        refresh_cwd: str | None = None,
    ) -> None:
        self.config_path = os.path.abspath(config_path)
        self.data_dir = os.path.abspath(data_dir) if data_dir else None
        self.presets_dir = os.path.abspath(presets_dir) if presets_dir else None
        self.portfolio_state = os.path.abspath(portfolio_state) if portfolio_state else None
        self.auto_portfolio_state = auto_portfolio_state
        self.refresh_cmd = refresh_cmd
        self.refresh_cwd = os.path.abspath(refresh_cwd) if refresh_cwd else os.path.dirname(self.config_path)

        self._lock = threading.Lock()
        self._refresh_lock = threading.Lock()
        self._cached_fp: str | None = None
        self._cached_bundle: dict[str, Any] | None = None
        self._cached_html: str | None = None
        self._cached_error: str | None = None
        self._last_paths: dict[str, Any] = {}

    def _effective_portfolio_state_path(self, cfg_ps: str | None) -> str | None:
        if self.portfolio_state is not None:
            return self.portfolio_state
        if cfg_ps:
            return cfg_ps
        if self.auto_portfolio_state:
            cand = os.path.join(os.path.dirname(self.config_path), "portfolio_state.toml")
            if os.path.isfile(cand):
                return cand
            return cand  # 仍納入指紋監控，使用者新建檔案時可立即偵測
        return None

    def _inspect_paths(self) -> dict[str, Any]:
        base_dir = os.path.dirname(self.config_path)
        presets_dir = self.presets_dir
        data_dir = self.data_dir
        price_name = "taiex.csv"
        tr_name = "taiex-total-return.csv"
        vol_name: str | None = None
        cfg_ps: str | None = None

        try:
            with open(self.config_path, "rb") as f:
                raw = tomllib.load(f)
            if isinstance(raw, dict):
                data_sec = raw.get("data") or {}
                if isinstance(data_sec, dict):
                    if data_dir is None and data_sec.get("dir"):
                        data_dir = os.path.abspath(os.path.join(base_dir, str(data_sec["dir"])))
                    if data_sec.get("price_index"):
                        price_name = str(data_sec["price_index"])
                    if data_sec.get("total_return"):
                        tr_name = str(data_sec["total_return"])
                    if data_sec.get("volume"):
                        vol_name = str(data_sec["volume"])
                presets_sec = raw.get("presets") or {}
                if isinstance(presets_sec, dict) and presets_dir is None and presets_sec.get("dir"):
                    presets_dir = os.path.abspath(os.path.join(base_dir, str(presets_sec["dir"])))
                ps_raw = raw.get("portfolio_state")
                if isinstance(ps_raw, str) and ps_raw.strip():
                    cfg_ps = os.path.abspath(os.path.join(base_dir, ps_raw))
        except Exception:
            if self._last_paths:
                return dict(self._last_paths)

        info = {
            "presets_dir": presets_dir or os.path.join(base_dir, "presets"),
            "data_dir": data_dir or base_dir,
            "price_name": price_name,
            "tr_name": tr_name,
            "vol_name": vol_name,
            "portfolio_state": self._effective_portfolio_state_path(cfg_ps),
        }
        self._last_paths = info
        return info

    def compute_fingerprint(self) -> str:
        """對設定檔、策略目錄、現況檔與行情 CSV 計算快速 mtime／大小指紋。"""
        info = self._inspect_paths()
        parts: list[Any] = [_stat_token(self.config_path)]

        pdir = info["presets_dir"]
        if pdir and os.path.isdir(pdir):
            for path in sorted(glob.glob(os.path.join(pdir, "*.toml"))):
                parts.append(_stat_token(path))
        else:
            parts.append(("presets_missing", pdir))

        parts.append(_stat_token(info["portfolio_state"]))

        ddir = info["data_dir"]
        if ddir:
            parts.extend(_data_stat_tokens(os.path.join(ddir, info["price_name"])))
            parts.extend(_data_stat_tokens(os.path.join(ddir, info["tr_name"])))
            vname = info["vol_name"] or synthetic.VOLUME_FILE
            parts.extend(_data_stat_tokens(os.path.join(ddir, vname)))

        raw = json.dumps(parts, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        return hashlib.sha256(raw).hexdigest()[:16]

    def _build_locked(self, fp: str) -> None:
        try:
            vcfg = load_viewer_config(
                self.config_path,
                data_dir=self.data_dir,
                presets_dir=self.presets_dir,
                portfolio_state=self.portfolio_state,
            )
            eff_ps = vcfg.portfolio_state
            if eff_ps is None and self.auto_portfolio_state:
                cand = os.path.join(os.path.dirname(self.config_path), "portfolio_state.toml")
                if os.path.isfile(cand):
                    eff_ps = cand

            presets = load_presets_dir(vcfg.presets_dir)
            price_path = os.path.join(vcfg.data.dir, vcfg.data.price_index)
            tr_path = os.path.join(vcfg.data.dir, vcfg.data.total_return)
            vol_path = _resolve_volume_path(vcfg.data.dir, vcfg.data.volume)
            market = load_market(price_path, tr_path, volume=vol_path)
            ps_cfg = load_portfolio_state(eff_ps) if eff_ps else None
            bundle = build_viewer_bundle(vcfg, presets, market, portfolio_state=ps_cfg)
            rendered = render_viewer_html(bundle)

            self._cached_fp = fp
            self._cached_bundle = bundle
            self._cached_html = rendered
            self._cached_error = None
        except (ConfigError, ValueError, KeyError, OSError, tomllib.TOMLDecodeError) as exc:
            self._cached_fp = fp
            self._cached_error = str(exc)

    def get_snapshot(self, *, force: bool = False) -> dict[str, Any]:
        with self._lock:
            fp = self.compute_fingerprint()
            if force or self._cached_fp != fp or (self._cached_bundle is None and self._cached_error is None):
                self._build_locked(fp)
            bundle = self._cached_bundle
            meta = (bundle or {}).get("meta") or {}
            return {
                "version": self._cached_fp or fp,
                "bundle": bundle,
                "html": self._cached_html,
                "error": self._cached_error,
                "has_refresh": bool(self.refresh_cmd),
                "presets_count": len((bundle or {}).get("strategies") or []),
                "end_date": meta.get("end_date"),
                "generated_at": meta.get("generated_at"),
            }

    def run_refresh(self) -> dict[str, Any]:
        if not self.refresh_cmd:
            raise ValueError("未設定 --refresh-cmd，無法執行外部行情更新。")
        with self._refresh_lock:
            proc = subprocess.run(
                self.refresh_cmd,
                shell=isinstance(self.refresh_cmd, str),
                cwd=self.refresh_cwd,
                capture_output=True,
                text=True,
                check=False,
            )
            snap = self.get_snapshot(force=True)
            ok = proc.returncode == 0 and snap["error"] is None
            return {
                "ok": ok,
                "returncode": proc.returncode,
                "stdout": (proc.stdout or "")[-4000:],
                "stderr": (proc.stderr or "")[-4000:],
                "version": snap["version"],
                "end_date": snap["end_date"],
                "error": snap["error"],
            }


_LIVE_CSS = """  .bucket-holdings { font-family: var(--mono); font-size: 12px; color: #334155; }
  .live-controls { display: flex; align-items: center; gap: 6px; flex-wrap: wrap; }
  .live-badge { display: inline-flex; align-items: center; gap: 5px; font-size: 12px; font-weight: 600; padding: 4px 9px; border-radius: 999px; background: #ecfdf5; color: #047857; border: 1px solid #a7f3d0; cursor: pointer; }
  .live-badge.paused { background: #f1f5f9; color: #475569; border-color: #cbd5e1; }
  .live-badge.err { background: #fef2f2; color: #b91c1c; border-color: #fecaca; }
  .live-error-banner { display: none; background: #fef2f2; border: 1px solid #fecaca; color: #991b1b; border-radius: 10px; padding: 10px 14px; font-size: 13px; white-space: pre-wrap; }
</style>"""

_LIVE_BUTTONS = """    <button id="btn-export">匯出 SVG</button>
    <div class="live-controls" id="live-controls">
      <button id="btn-live-toggle" class="live-badge" title="切換檔案變動自動重整">● 自動重整</button>
      <button id="btn-refresh-data" style="display:none;" title="抓取最新行情並重算">更新行情</button>
      <button id="btn-export-html" title="下載可離線開啟的單檔 HTML">匯出離線 HTML</button>
    </div>
  </div>
</header>"""

_LIVE_INIT_REPLACE = """  function populateHeader(preserveSelection = false) {
    const prevId = (preserveSelection && curStrat()) ? curStrat().id : null;
    if (BUNDLE.title) {
      $("page-title").textContent = BUNDLE.title;
      document.title = BUNDLE.title;
    }
    $("meta-info").textContent = `${BUNDLE.meta.start_date} ~ ${BUNDLE.meta.end_date} (${N} 交易日)`;
    $("footer-note").textContent = `tw-backtest v${BUNDLE.meta.framework_version} | schema v${BUNDLE.schema_version} | 產出時間 ${BUNDLE.meta.generated_at}`;

    const sel = $("strategy-select");
    sel.innerHTML = "";
    const groups = new Map();
    BUNDLE.strategies.forEach((s, idx) => {
      const g = s.group || "預設";
      if (!groups.has(g)) groups.set(g, []);
      groups.get(g).push({ s, idx });
    });
    groups.forEach((items, gName) => {
      const og = document.createElement("optgroup");
      og.label = gName;
      items.forEach(({ s, idx }) => {
        const opt = document.createElement("option");
        opt.value = String(idx);
        opt.textContent = s.name;
        og.appendChild(opt);
      });
      sel.appendChild(og);
    });

    if (preserveSelection && prevId) {
      const matched = BUNDLE.strategies.findIndex((s) => s.id === prevId);
      state.stratIdx = matched >= 0 ? matched : 0;
      sel.value = String(state.stratIdx);
      state.viewEnd = Math.min(state.viewEnd, Math.max(0, N - 1));
      state.viewStart = Math.max(0, Math.min(state.viewStart, state.viewEnd));
      if (state.viewEnd === 0 && N > 1) state.viewEnd = N - 1;
    } else {
      const firstRepIdx = BUNDLE.strategies.findIndex((s) => !!s.replay);
      if (firstRepIdx >= 0) {
        state.stratIdx = firstRepIdx;
        sel.value = String(firstRepIdx);
        state.viewMode = "replay";
        const rep = BUNDLE.strategies[firstRepIdx].replay;
        state.viewStart = Math.max(0, Math.min(N - 1, rep.as_of_index - 20));
        state.viewEnd = N - 1;
      } else {
        state.stratIdx = 0;
        sel.value = "0";
      }
    }
  }

  function applyBundle(newBundle) {
    const scrollY = window.scrollY;
    BUNDLE = newBundle;
    N = BUNDLE.prices.dates.length;
    state.selectedTradeIdx = null;
    populateHeader(true);
    renderAll();
    window.scrollTo(0, scrollY);
  }

  function initHeader() {
    populateHeader(false);
    const sel = $("strategy-select");"""

_LIVE_BOOT_REPLACE = r"""  function initLiveServerMode() {
    const btnToggle = $("btn-live-toggle");
    const btnRefresh = $("btn-refresh-data");
    const btnExportHtml = $("btn-export-html");
    const errBanner = $("live-error-banner");
    if (!btnToggle) return;

    let liveEnabled = true;
    let currentVersion = null;
    let pollBusy = false;

    const setBadge = (text, cls) => {
      btnToggle.textContent = text;
      btnToggle.classList.remove("paused", "err");
      if (cls) btnToggle.classList.add(cls);
    };
    const setError = (msg) => {
      if (!errBanner) return;
      if (msg) {
        errBanner.style.display = "block";
        errBanner.textContent = "設定檔或策略載入失敗（修正存檔後自動恢復）：\n" + msg;
        setBadge("⚠ 設定錯誤", "err");
      } else {
        errBanner.style.display = "none";
        errBanner.textContent = "";
        setBadge(liveEnabled ? "● 自動重整" : "○ 自動重整：關", liveEnabled ? "" : "paused");
      }
    };

    if (btnExportHtml) {
      btnExportHtml.addEventListener("click", () => {
        window.location.href = "/export.html";
      });
    }
    btnToggle.addEventListener("click", () => {
      liveEnabled = !liveEnabled;
      setBadge(liveEnabled ? "● 自動重整" : "○ 自動重整：關", liveEnabled ? "" : "paused");
    });

    async function fetchAndApplyBundle() {
      const resp = await fetch("/api/bundle", { cache: "no-store" });
      if (!resp.ok) return;
      const data = await resp.json();
      if (data.bundle) {
        currentVersion = data.version;
        applyBundle(data.bundle);
      }
      setError(data.error || null);
    }

    if (btnRefresh) {
      btnRefresh.addEventListener("click", async () => {
        btnRefresh.disabled = true;
        const orig = btnRefresh.textContent;
        btnRefresh.textContent = "更新中...";
        try {
          const resp = await fetch("/api/refresh", { method: "POST" });
          const data = await resp.json();
          if (!resp.ok || !data.ok) {
            setError(data.error || data.stderr || "更新行情失敗");
          } else {
            await fetchAndApplyBundle();
          }
        } catch (err) {
          setError(String(err));
        } finally {
          btnRefresh.textContent = orig;
          btnRefresh.disabled = false;
        }
      });
    }

    async function pollVersion() {
      if (pollBusy) return;
      pollBusy = true;
      try {
        const resp = await fetch("/api/version", { cache: "no-store" });
        if (!resp.ok) return;
        const info = await resp.json();
        if (btnRefresh && info.has_refresh) {
          btnRefresh.style.display = "";
        }
        if (info.error) {
          setError(info.error);
          return;
        }
        if (currentVersion === null) {
          currentVersion = info.version;
          setError(null);
        } else if (info.version !== currentVersion && liveEnabled) {
          setBadge("⟳ 同步中...", "");
          await fetchAndApplyBundle();
        } else {
          setError(null);
        }
      } catch (_) {
        // 伺服器可能正在自動重啟（--watch-code），靜默等待下次輪詢重連
      } finally {
        pollBusy = false;
      }
    }

    pollVersion();
    setInterval(pollVersion, 1500);
  }

  initHeader();
  attachChartInteraction($("main-svg"));
  attachChartInteraction($("sub-svg"));
  renderAll();
  initLiveServerMode();
})();"""


def inject_live_server_ui(offline_html: str) -> str:
    """為本地 HTTP 伺服模式注入即時熱重整、更新行情與匯出離線 HTML 控制列。

    /export.html 仍直接回傳未注入之純離線單檔 HTML，確保零相依離線體驗不變。
    """
    out = offline_html
    out = out.replace(
        "  .bucket-holdings { font-family: var(--mono); font-size: 12px; color: #334155; }\n</style>",
        _LIVE_CSS,
        1,
    )
    out = out.replace(
        '    <button id="btn-export">匯出 SVG</button>\n  </div>\n</header>',
        _LIVE_BUTTONS,
        1,
    )
    out = out.replace(
        '<main class="container">\n  <section class="card strategy-banner" id="strategy-banner"></section>',
        '<main class="container">\n  <div class="live-error-banner" id="live-error-banner"></div>\n  <section class="card strategy-banner" id="strategy-banner"></section>',
        1,
    )
    out = out.replace(
        '  const BUNDLE = JSON.parse(document.getElementById("viewer-bundle").textContent);\n  const N = BUNDLE.prices.dates.length;',
        '  let BUNDLE = JSON.parse(document.getElementById("viewer-bundle").textContent);\n  let N = BUNDLE.prices.dates.length;',
        1,
    )
    init_orig = """  function initHeader() {
    $("meta-info").textContent = `${BUNDLE.meta.start_date} ~ ${BUNDLE.meta.end_date} (${N} 交易日)`;
    $("footer-note").textContent = `tw-backtest v${BUNDLE.meta.framework_version} | schema v${BUNDLE.schema_version} | 產出時間 ${BUNDLE.meta.generated_at}`;

    const sel = $("strategy-select");
    sel.innerHTML = "";
    const groups = new Map();
    BUNDLE.strategies.forEach((s, idx) => {
      const g = s.group || "預設";
      if (!groups.has(g)) groups.set(g, []);
      groups.get(g).push({ s, idx });
    });
    groups.forEach((items, gName) => {
      const og = document.createElement("optgroup");
      og.label = gName;
      items.forEach(({ s, idx }) => {
        const opt = document.createElement("option");
        opt.value = String(idx);
        opt.textContent = s.name;
        og.appendChild(opt);
      });
      sel.appendChild(og);
    });
    const firstRepIdx = BUNDLE.strategies.findIndex((s) => !!s.replay);
    if (firstRepIdx >= 0) {
      state.stratIdx = firstRepIdx;
      sel.value = String(firstRepIdx);
      state.viewMode = "replay";
      const rep = BUNDLE.strategies[firstRepIdx].replay;
      state.viewStart = Math.max(0, Math.min(N - 1, rep.as_of_index - 20));
      state.viewEnd = N - 1;
    }"""
    out = out.replace(init_orig, _LIVE_INIT_REPLACE, 1)
    boot_orig = """  initHeader();
  attachChartInteraction($("main-svg"));
  attachChartInteraction($("sub-svg"));
  renderAll();
})();"""
    out = out.replace(boot_orig, _LIVE_BOOT_REPLACE, 1)
    return out


def _render_error_page(error_msg: str) -> str:
    escaped = html.escape(error_msg)
    return f"""<!DOCTYPE html>
<html lang="zh-Hant">
<head>
<meta charset="utf-8">
<title>tw-backtest Viewer 設定錯誤</title>
<style>
  body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", "Noto Sans TC", sans-serif; background: #f8fafc; color: #0f172a; padding: 32px; }}
  .box {{ max-width: 760px; margin: 0 auto; background: #fff; border: 1px solid #fecaca; border-radius: 12px; padding: 20px 24px; box-shadow: 0 1px 3px rgba(0,0,0,0.06); }}
  h1 {{ margin: 0 0 10px; font-size: 18px; color: #b91c1c; }}
  pre {{ background: #fef2f2; color: #7f1d1d; padding: 12px; border-radius: 8px; overflow-x: auto; white-space: pre-wrap; }}
  p {{ color: #475569; font-size: 13px; }}
</style>
</head>
<body>
<div class="box">
  <h1>設定檔或策略載入失敗（修正存檔後將自動重載）</h1>
  <pre>{escaped}</pre>
  <p>本地伺服器會每 1.5 秒自動檢查檔案是否已修正。</p>
</div>
<script>
setInterval(async () => {{
  try {{
    const r = await fetch('/api/version', {{ cache: 'no-store' }});
    const d = await r.json();
    if (!d.error) location.reload();
  }} catch (_) {{}}
}}, 1500);
</script>
</body>
</html>
"""


def make_viewer_server(
    runtime: ViewerRuntime,
    *,
    host: str = "127.0.0.1",
    port: int = 8765,
    quiet: bool = False,
) -> ThreadingHTTPServer:
    """建立綁定指定 ViewerRuntime 的多執行緒本地 HTTP 伺服器。"""

    class ViewerRequestHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            if not quiet:
                super().log_message(format, *args)

        def _send_bytes(
            self,
            status: int,
            content_type: str,
            body: bytes,
            *,
            extra_headers: dict[str, str] | None = None,
        ) -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store, max-age=0")
            if extra_headers:
                for k, v in extra_headers.items():
                    self.send_header(k, v)
            self.end_headers()
            self.wfile.write(body)

        def _send_json(self, status: int, payload: dict[str, Any]) -> None:
            raw = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
            self._send_bytes(status, "application/json; charset=utf-8", raw)

        def do_GET(self) -> None:
            path = urlparse(self.path).path
            if path in ("/", "/index.html"):
                snap = runtime.get_snapshot()
                if snap["html"] is not None:
                    live_html = inject_live_server_ui(snap["html"])
                    self._send_bytes(HTTPStatus.OK, "text/html; charset=utf-8", live_html.encode("utf-8"))
                else:
                    err_html = _render_error_page(snap["error"] or "未知錯誤")
                    self._send_bytes(HTTPStatus.INTERNAL_SERVER_ERROR, "text/html; charset=utf-8", err_html.encode("utf-8"))
                return

            if path == "/api/version":
                snap = runtime.get_snapshot()
                self._send_json(
                    HTTPStatus.OK,
                    {
                        "version": snap["version"],
                        "has_refresh": snap["has_refresh"],
                        "presets_count": snap["presets_count"],
                        "end_date": snap["end_date"],
                        "generated_at": snap["generated_at"],
                        "error": snap["error"],
                    },
                )
                return

            if path == "/api/bundle":
                snap = runtime.get_snapshot()
                if snap["error"] is not None and snap["bundle"] is None:
                    self._send_json(
                        HTTPStatus.INTERNAL_SERVER_ERROR,
                        {"version": snap["version"], "error": snap["error"]},
                    )
                    return
                self._send_json(
                    HTTPStatus.OK,
                    {
                        "version": snap["version"],
                        "bundle": snap["bundle"],
                        "error": snap["error"],
                    },
                )
                return

            if path == "/export.html":
                snap = runtime.get_snapshot()
                if snap["html"] is None:
                    self._send_json(
                        HTTPStatus.INTERNAL_SERVER_ERROR,
                        {"error": snap["error"] or "無法匯出 HTML"},
                    )
                    return
                end_d = snap["end_date"] or "offline"
                fname = f"viewer-{end_d}.html"
                self._send_bytes(
                    HTTPStatus.OK,
                    "text/html; charset=utf-8",
                    snap["html"].encode("utf-8"),
                    extra_headers={"Content-Disposition": f'attachment; filename="{fname}"'},
                )
                return

            self._send_json(HTTPStatus.NOT_FOUND, {"error": f"找不到路徑：{path}"})

        def do_POST(self) -> None:
            path = urlparse(self.path).path
            if path == "/api/refresh":
                if not runtime.refresh_cmd:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"ok": False, "error": "未設定 --refresh-cmd"})
                    return
                result = runtime.run_refresh()
                status = HTTPStatus.OK if result["ok"] else HTTPStatus.INTERNAL_SERVER_ERROR
                self._send_json(status, result)
                return
            self._send_json(HTTPStatus.NOT_FOUND, {"error": f"找不到路徑：{path}"})

    class _ReusableThreadingHTTPServer(ThreadingHTTPServer):
        allow_reuse_address = True

    return _ReusableThreadingHTTPServer((host, port), ViewerRequestHandler)


def _package_code_fingerprint() -> str:
    pkg_dir = os.path.dirname(os.path.abspath(__file__))
    items = []
    for path in sorted(glob.glob(os.path.join(pkg_dir, "*.py"))):
        items.append(_stat_token(path))
    raw = json.dumps(items, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()[:16]


def run_with_code_watcher(child_argv: list[str], *, poll_interval: float = 1.0) -> int:
    """監控 twbacktest 套件原始碼變動並自動重啟子行程（供本機開發即時生效）。"""
    env = dict(os.environ)
    env[CHILD_ENV_FLAG] = "1"
    pkg_src = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    existing_pp = env.get("PYTHONPATH", "")
    if pkg_src not in existing_pp.split(os.pathsep):
        env["PYTHONPATH"] = f"{pkg_src}{os.pathsep}{existing_pp}" if existing_pp else pkg_src

    first_argv = list(child_argv)
    restart_argv = [arg for arg in child_argv if arg != "--open"]
    fp = _package_code_fingerprint()
    proc = subprocess.Popen([sys.executable, "-m", "twbacktest.cli", *first_argv], env=env)
    try:
        while True:
            rc = proc.poll()
            if rc is not None:
                return rc
            time.sleep(poll_interval)
            new_fp = _package_code_fingerprint()
            if new_fp != fp:
                fp = new_fp
                print("[twbacktest serve] 偵測到 twbacktest 原始碼變動，正在自動重啟伺服器...", flush=True)
                proc.terminate()
                try:
                    proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait(timeout=5)
                proc = subprocess.Popen([sys.executable, "-m", "twbacktest.cli", *restart_argv], env=env)
    except KeyboardInterrupt:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
        return 0


def serve_viewer(
    config_path: str,
    *,
    data_dir: str | None = None,
    presets_dir: str | None = None,
    portfolio_state: str | None = None,
    auto_portfolio_state: bool = True,
    host: str = "127.0.0.1",
    port: int = 8765,
    open_browser: bool = False,
    refresh_cmd: str | list[str] | None = None,
    refresh_cwd: str | None = None,
    quiet: bool = False,
) -> int:
    """啟動本地即時重算伺服器並阻塞服務直到 Ctrl+C。"""
    runtime = ViewerRuntime(
        config_path,
        data_dir=data_dir,
        presets_dir=presets_dir,
        portfolio_state=portfolio_state,
        auto_portfolio_state=auto_portfolio_state,
        refresh_cmd=refresh_cmd,
        refresh_cwd=refresh_cwd,
    )
    snap = runtime.get_snapshot()
    server = make_viewer_server(runtime, host=host, port=port, quiet=quiet)
    actual_port = server.server_address[1]
    url = f"http://{host}:{actual_port}/"
    if snap["error"]:
        print(f"[twbacktest serve] 已啟動於 {url}（目前設定有誤，修正存檔後自動重載：{snap['error']}）", flush=True)
    else:
        print(
            f"[twbacktest serve] 已啟動於 {url}（策略 {snap['presets_count']} 套，資料截至 {snap['end_date']}；按 Ctrl+C 結束）",
            flush=True,
        )
    if open_browser:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0
