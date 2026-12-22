"""
Lightweight localhost-only Web UI for weight-xray.

Pure Python stdlib ThreadingHTTPServer (zero Node/npm build step, zero external CDN).
Binds to 127.0.0.1 by default.
"""

from __future__ import annotations

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import math
import threading
from typing import Any
from urllib.parse import urlparse, urlsplit
import webbrowser

from . import __version__
from .render import FOOTER_TEXT, render_html, render_svg
from .scanner import scan_target

_SPA_HTML = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width, initial-scale=1"/>
<title>weight-xray // Aktor Lab</title>
<style>
  :root {{
    --bg: #F4F4F6;
    --surface: #FFFFFF;
    --hairline: #D1D3D9;
    --ink: #0A0A0C;
    --ink-2: #4A4D55;
    --muted: #7A7E88;
    --accent: #FF4D00;
    --accent-soft: #FFF1EB;
  }}
  * {{ box-sizing: border-box; }}
  body {{ margin: 0; background: var(--bg); color: var(--ink); font-family: Inter, -apple-system, sans-serif; line-height: 1.5; }}
  .wrap {{ max-width: 1080px; margin: 0 auto; padding: 28px 20px 48px; }}
  .card {{ background: var(--surface); border: 1px solid var(--hairline); border-radius: 10px; padding: 20px 24px; margin-bottom: 16px; }}
  .eyebrow {{ font-family: ui-monospace, monospace; font-size: 11px; letter-spacing: 0.12em; text-transform: uppercase; color: var(--ink-2); display: flex; align-items: center; gap: 8px; }}
  .dot {{ width: 8px; height: 8px; background: var(--accent); display: inline-block; }}
  h1 {{ font-size: 26px; margin: 8px 0 4px; letter-spacing: -0.02em; }}
  .sub {{ font-size: 14px; color: var(--ink-2); margin-bottom: 16px; }}
  .form-row {{ display: flex; flex-wrap: wrap; gap: 10px; align-items: center; }}
  input[type=text], input[type=number], select {{
    border: 1px solid var(--hairline); border-radius: 6px; padding: 9px 12px;
    font-family: ui-monospace, monospace; font-size: 13px; background: #fff; color: var(--ink);
  }}
  input.repo {{ flex: 1 1 320px; }}
  button.primary {{
    background: var(--ink); color: #fff; border: 1px solid var(--ink); border-radius: 6px;
    padding: 9px 18px; font-family: ui-monospace, monospace; font-size: 13px; cursor: pointer;
  }}
  button.primary:disabled {{ opacity: 0.5; cursor: not-allowed; }}
  button.btn {{
    background: #fff; color: var(--ink); border: 1px solid var(--hairline); border-radius: 6px;
    padding: 6px 12px; font-family: ui-monospace, monospace; font-size: 12px; cursor: pointer; text-decoration: none;
  }}
  .status {{ font-family: ui-monospace, monospace; font-size: 12px; color: var(--ink-2); margin-top: 12px; }}
  .prog {{ height: 6px; background: #ECEEF2; border-radius: 3px; overflow: hidden; margin-top: 6px; }}
  .prog-fill {{ height: 100%; background: var(--accent); width: 0%; transition: width 0.2s; }}
  .kpis {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(170px, 1fr)); gap: 12px; margin-bottom: 16px; }}
  .kpi {{ background: var(--surface); border: 1px solid var(--hairline); border-radius: 10px; padding: 14px 16px; }}
  .kpi-label {{ font-family: ui-monospace, monospace; font-size: 10px; letter-spacing: 0.1em; color: var(--muted); text-transform: uppercase; }}
  .kpi-val {{ font-size: 24px; font-weight: 700; margin-top: 4px; font-variant-numeric: tabular-nums; }}
  .bar-row {{ display: grid; grid-template-columns: 52px 1fr 78px; gap: 10px; align-items: center; padding: 3px 0; font-family: ui-monospace, monospace; font-size: 12px; }}
  .bar-track {{ background: #ECEEF2; height: 12px; border-radius: 3px; overflow: hidden; }}
  .bar-fill {{ height: 100%; background: var(--ink); border-radius: 3px; }}
  .bar-fill.hot {{ background: var(--accent); }}
  .catch {{ border-left: 3px solid var(--accent); background: var(--accent-soft); padding: 9px 12px; border-radius: 0 6px 6px 0; margin: 7px 0; font-size: 13px; }}
  footer {{ margin-top: 24px; padding-top: 12px; border-top: 1px solid var(--hairline); font-family: ui-monospace, monospace; font-size: 12px; color: var(--muted); }}
</style>
</head>
<body>
<div class="wrap">
  <div class="card">
    <div class="eyebrow"><span class="dot"></span> AKTOR LAB // WEIGHT-XRAY v{__version__}</div>
    <h1>Dead-Weight Scanner</h1>
    <div class="sub">Zero-download Hugging Face HTTP Range or local safetensors scan. Every number with a receipt.</div>
    <div class="form-row">
      <input class="repo" id="target" type="text" placeholder="nvidia/Nemotron-Labs-Cascade-3-30B-A3B or /path/to/model"/>
      <select id="mode">
        <option value="quick">quick</option>
        <option value="deep">deep</option>
        <option value="exhaustive">exhaustive</option>
      </select>
      <input id="thresh" type="text" value="1e-4" style="width:86px" title="RMS near-zero threshold"/>
      <input id="maxgb" type="number" value="1.0" step="0.1" min="0.1" style="width:84px" title="Max GB download cap"/>
      <button class="primary" id="run-btn">Scan</button>
    </div>
    <div class="status" id="status">Idle. Bound to localhost only (CPU-only).</div>
    <div class="prog"><div class="prog-fill" id="prog"></div></div>
  </div>

  <div id="results" style="display:none;">
    <div class="kpis" id="kpis"></div>
    <div class="card">
      <div class="form-row" style="justify-content:space-between;margin-bottom:10px;">
        <div class="eyebrow"><span class="dot"></span> PER-LAYER PROFILE</div>
        <div style="display:flex;gap:8px;">
          <a class="btn" href="/api/export/json" download="weight-xray-report.json">Export JSON</a>
          <a class="btn" href="/api/export/html" download="weight-xray-report.html">Export HTML</a>
          <a class="btn" href="/api/export/svg" download="weight-xray-card.svg">Export SVG</a>
        </div>
      </div>
      <div id="bars"></div>
    </div>
    <div class="card">
      <div class="eyebrow" style="margin-bottom:8px;"><span class="dot"></span> HONEST CATCHES</div>
      <div id="catches"></div>
    </div>
  </div>

  <footer>{FOOTER_TEXT}</footer>
</div>
<script>
let timer = null;
const btn = document.getElementById("run-btn");
const statusEl = document.getElementById("status");
const progEl = document.getElementById("prog");

btn.addEventListener("click", async () => {{
  const target = document.getElementById("target").value.trim();
  if (!target) return;
  btn.disabled = true;
  statusEl.textContent = "Starting scan...";
  progEl.style.width = "5%";
  const res = await fetch("/api/scan", {{
    method: "POST",
    headers: {{"Content-Type": "application/json"}},
    body: JSON.stringify({{
      target,
      mode: document.getElementById("mode").value,
      rms_thresh: parseFloat(document.getElementById("thresh").value) || 1e-4,
      max_gb: parseFloat(document.getElementById("maxgb").value) || 1.0
    }})
  }});
  if (!res.ok) {{
    const err = await res.json().catch(() => ({{}}));
    statusEl.textContent = "Error: " + (err.error || res.statusText);
    btn.disabled = false;
    return;
  }}
  if (timer) clearInterval(timer);
  timer = setInterval(pollStatus, 600);
}});

async function pollStatus() {{
  const st = await (await fetch("/api/status")).json();
  statusEl.textContent = st.message || st.state;
  progEl.style.width = (st.pct || 0) + "%";
  if (st.state === "done") {{
    clearInterval(timer);
    btn.disabled = false;
    const rep = await (await fetch("/api/report")).json();
    renderReport(rep);
  }} else if (st.state === "error") {{
    clearInterval(timer);
    btn.disabled = false;
  }}
}}

function escHtml(s) {{
  return String(s ?? "").replace(/[&<>"']/g, ch => ({{
    "&": "&amp;",
    "<": "&lt;",
    ">": "&gt;",
    '"': "&quot;",
    "'": "&#39;"
  }}[ch]));
}}

function renderReport(R) {{
  document.getElementById("results").style.display = "block";
  const U = R.unbiased || {{}};
  const V = R.savings || {{}};
  const NA = "not measurable";
  const measurable = U.dead_neuron_pct !== null;
  const gib = v => measurable ? (v || 0).toFixed(4) + " GiB" : NA;
  const pct = v => v === null ? NA : (v || 0).toFixed(4) + "%";
  const kpis = [
    ["Unbiased Dead %", pct(U.dead_neuron_pct)],
    ["Effective Dead %", pct(U.effective_dead_neuron_pct)],
    ["Near-Zero RMS %", U.near_zero_rms_pct == null ? "n/a" : U.near_zero_rms_pct.toFixed(4) + "%"],
    ["Ragged-128 Saved", gib(V.ragged_128_gib)],
    ["Uniform-128 Saved", gib(V.uniform_128_gib)],
  ];
  document.getElementById("kpis").innerHTML = kpis.map(([l, v]) =>
    '<div class="kpi"><div class="kpi-label">' + escHtml(l) + '</div><div class="kpi-val">' + escHtml(v) + '</div></div>'
  ).join("");
  const layers = R.per_layer || [];
  function m(l) {{
    const e = l.effective_dead_neuron_pct || l.dead_neuron_pct || 0;
    if (e > 0) return e;
    return l.near_zero ? (l.near_zero.rms_lt_thresh_pct || l.near_zero.rms_lt_1e4_pct || 0) : 0;
  }}
  const maxV = Math.max(0.0001, ...layers.map(m));
  document.getElementById("bars").innerHTML = layers.map(l => {{
    const v = m(l);
    const w = v > 0 ? Math.max(1, (v / maxV) * 100) : 0;
    const hot = v > 0 && v >= maxV * 0.7 ? " hot" : "";
    return '<div class="bar-row"><span>L' + escHtml(String(l.layer).padStart(2, "0")) + '</span>' +
      '<div class="bar-track"><div class="bar-fill' + hot + '" style="width:' + w.toFixed(1) + '%"></div></div>' +
      '<span style="text-align:right">' + (l.dead_neuron_pct === null ? "n/a" : v.toFixed(2) + "%") + '</span></div>';
  }}).join("");
  document.getElementById("catches").innerHTML = (R.honest_catches || []).map(c =>
    '<div class="catch">' + escHtml(c) + '</div>'
  ).join("");
}}
</script>
</body>
</html>
"""


class _UIState:
    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.state = "idle"
        self.message = "Idle"
        self.pct = 0
        self.report: dict[str, Any] | None = None
        self.error: str | None = None

    def set_progress(self, payload: dict[str, Any]) -> None:
        with self.lock:
            self.message = str(payload.get("message", self.message))
            if "pct" in payload:
                self.pct = int(payload["pct"])

    def snapshot(self) -> dict[str, Any]:
        with self.lock:
            return {
                "state": self.state,
                "message": self.message,
                "pct": self.pct,
                "has_report": self.report is not None,
                "error": self.error,
            }


def create_server(host: str = "127.0.0.1", port: int = 8765) -> ThreadingHTTPServer:
    """Create a ThreadingHTTPServer serving the weight-xray Polar Studio Light SPA."""
    state = _UIState()

    def _run_scan(params: dict[str, Any]) -> None:
        try:
            rep = scan_target(
                target=str(params["target"]),
                mode=str(params.get("mode", "quick")),
                rms_thresh=float(params.get("rms_thresh", 1e-4)),
                max_gb=float(params.get("max_gb", 1.0)),
                workers=int(params.get("workers", 8)),
                progress_cb=state.set_progress,
            )
            with state.lock:
                state.report = rep
                state.state = "done"
                state.pct = 100
                state.message = f"Done: {rep.get('target')} ({rep.get('elapsed_sec', 0):.1f}s)"
        except Exception as exc:
            with state.lock:
                state.state = "error"
                state.error = str(exc)
                state.message = f"Error: {exc}"

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            return  # quiet clean stdout

        _allowed_hostnames = (
            {"127.0.0.1", "localhost", "::1"}
            if str(host).strip().lower() in ("127.0.0.1", "localhost", "::1")
            else None
        )

        def _host_allowed(self) -> bool:
            if self._allowed_hostnames is None:
                return True
            raw_host = (self.headers.get("Host") or "").strip()
            if not raw_host or "@" in raw_host or "/" in raw_host or "\\" in raw_host:
                return False
            try:
                parsed = urlsplit("//" + raw_host)
                hostname = (parsed.hostname or "").lower()
            except ValueError:
                return False
            if parsed.path or parsed.query or parsed.fragment or parsed.username or parsed.password:
                return False
            return hostname in self._allowed_hostnames

        def _send_bytes(self, body: bytes, content_type: str, code: int = 200, filename: str | None = None) -> None:
            self.send_response(code)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            if filename:
                self.send_header("Content-Disposition", f'attachment; filename="{filename}"')
            self.end_headers()
            self.wfile.write(body)

        def _send_json(self, obj: Any, code: int = 200, filename: str | None = None) -> None:
            self._send_bytes(
                json.dumps(obj, indent=2).encode("utf-8"),
                "application/json; charset=utf-8",
                code=code,
                filename=filename,
            )

        def do_GET(self) -> None:
            if not self._host_allowed():
                self._send_json({"error": "Host not allowed"}, code=403)
                return
            path = urlparse(self.path).path
            if path == "/":
                self._send_bytes(_SPA_HTML.encode("utf-8"), "text/html; charset=utf-8")
            elif path == "/api/health":
                self._send_json({"status": "ok", "version": __version__, "gpu_used": False})
            elif path == "/api/status":
                self._send_json(state.snapshot())
            elif path == "/api/report":
                with state.lock:
                    rep = state.report
                if rep is None:
                    self._send_json({"error": "No report available yet"}, code=404)
                else:
                    self._send_json(rep)
            elif path == "/api/export/json":
                with state.lock:
                    rep = state.report
                if rep is None:
                    self._send_json({"error": "No report available"}, code=404)
                else:
                    self._send_json(rep, filename="weight-xray-report.json")
            elif path == "/api/export/html":
                with state.lock:
                    rep = state.report
                if rep is None:
                    self._send_json({"error": "No report available"}, code=404)
                else:
                    self._send_bytes(
                        render_html(rep).encode("utf-8"),
                        "text/html; charset=utf-8",
                        filename="weight-xray-report.html",
                    )
            elif path == "/api/export/svg":
                with state.lock:
                    rep = state.report
                if rep is None:
                    self._send_json({"error": "No report available"}, code=404)
                else:
                    self._send_bytes(
                        render_svg(rep).encode("utf-8"),
                        "image/svg+xml; charset=utf-8",
                        filename="weight-xray-card.svg",
                    )
            else:
                self._send_json({"error": "Not found"}, code=404)

        def do_POST(self) -> None:
            if not self._host_allowed():
                self._send_json({"error": "Host not allowed"}, code=403)
                return
            path = urlparse(self.path).path
            if path != "/api/scan":
                self._send_json({"error": "Not found"}, code=404)
                return
            ctype = (self.headers.get("Content-Type") or "").split(";", 1)[0].strip().lower()
            if ctype != "application/json":
                self._send_json({"error": "Content-Type must be application/json"}, code=415)
                return
            origin = self.headers.get("Origin")
            if origin:
                parsed_origin = urlsplit(origin)
                host = (self.headers.get("Host") or "").strip().lower()
                if (
                    parsed_origin.scheme.lower() not in ("http", "https")
                    or parsed_origin.netloc.lower() != host
                ):
                    self._send_json({"error": "Cross-origin requests are not allowed"}, code=403)
                    return
            try:
                length = int(self.headers.get("Content-Length", "0"))
            except ValueError:
                length = -1
            if length < 0 or length > 65536:
                self._send_json({"error": "Invalid Content-Length"}, code=400)
                return
            raw = self.rfile.read(length)
            try:
                body = json.loads(raw.decode("utf-8"))
            except (json.JSONDecodeError, UnicodeDecodeError):
                self._send_json({"error": "Invalid JSON"}, code=400)
                return
            if not isinstance(body, dict):
                self._send_json({"error": "JSON body must be an object"}, code=400)
                return
            target = str(body.get("target", "")).strip()
            if not target or len(target) > 512:
                self._send_json({"error": "Missing or invalid target"}, code=400)
                return
            mode = str(body.get("mode", "quick"))
            if mode not in ("quick", "deep", "exhaustive"):
                self._send_json({"error": "Invalid mode"}, code=400)
                return
            try:
                rms_thresh = float(body.get("rms_thresh", 1e-4))
                max_gb = float(body.get("max_gb", 1.0))
                workers = int(body.get("workers", 8))
            except (TypeError, ValueError):
                self._send_json({"error": "Invalid numeric scan parameter"}, code=400)
                return
            if not math.isfinite(rms_thresh) or rms_thresh <= 0:
                self._send_json({"error": "rms_thresh must be positive"}, code=400)
                return
            if not math.isfinite(max_gb) or max_gb <= 0 or max_gb > 64.0:
                self._send_json({"error": "max_gb must be in (0, 64]"}, code=400)
                return
            workers = max(1, min(64, workers))
            params = {
                "target": target,
                "mode": mode,
                "rms_thresh": rms_thresh,
                "max_gb": max_gb,
                "workers": workers,
            }
            with state.lock:
                if state.state == "running":
                    self._send_json({"error": "Scan already running"}, code=409)
                    return
                state.state = "running"
                state.pct = 2
                state.error = None
                state.message = f"Scanning {target}..."
            t = threading.Thread(target=_run_scan, args=(params,), daemon=True)
            t.start()
            self._send_json({"started": True, "target": target})

    return ThreadingHTTPServer((host, int(port)), Handler)


def run_ui(host: str = "127.0.0.1", port: int = 8765, open_browser: bool = True) -> None:
    srv = create_server(host=host, port=port)
    url = f"http://{host}:{srv.server_address[1]}"
    print(f"weight-xray Web UI listening on {url} (Ctrl+C to stop)")
    if open_browser:
        try:
            webbrowser.open(url)
        except Exception:
            pass
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()
