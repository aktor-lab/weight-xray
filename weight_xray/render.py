"""
Renderers for weight-xray:
  1. Terminal UI with ANSI styling (auto-disabled for non-TTY) and Unicode bar charts.
  2. Self-contained Polar Studio Light HTML report (zero external CDN dependencies).
  3. Shareable Polar Studio Light SVG summary card (1280x640, safe bottom clearance).

Design tokens: Aktor Lab Polar Studio Light
  - Canvas:    #F4F4F6
  - Surface:   #FFFFFF
  - Hairline:  #D1D3D9
  - Ink:       #0A0A0C
  - Secondary: #4A4D55
  - Muted:     #7A7E88
  - Accent:    #FF4D00 (Signal Orange, <= 3%)
"""

from __future__ import annotations

import html as html_mod
import json
import sys
from typing import Any

from .formats import fmt_pct

FOOTER_TEXT = "@lasse_ai · @niklaslenz_ai · @AktorLab | Every number with a receipt"


def _use_ansi(force: bool | None = None) -> bool:
    if force is not None:
        return force
    return hasattr(sys.stdout, "isatty") and sys.stdout.isatty()


def _layer_metric(layer: dict[str, Any]) -> tuple[float, str]:
    """Choose the most informative per-layer % metric for display."""
    eff = float(layer.get("effective_dead_neuron_pct", layer.get("dead_neuron_pct", 0.0)) or 0.0)
    if eff > 0:
        return eff, "dead"
    nz = layer.get("near_zero")
    if nz is not None:
        pct = float(nz.get("rms_lt_thresh_pct", nz.get("rms_lt_1e4_pct", 0.0)))
        if pct > 0:
            return pct, "near-zero"
    return eff, "dead"


def _unicode_bar(pct: float, max_pct: float, width: int = 24) -> str:
    if max_pct <= 0 or pct <= 0:
        return "·" * width
    filled = max(1, int(round((pct / max_pct) * width)))
    filled = min(width, filled)
    return ("█" * filled) + ("░" * (width - filled))


def format_terminal_report(report: dict[str, Any], ansi: bool | None = None) -> str:
    """Format a crisp terminal report with Unicode bars and Honest Catches."""
    c = _use_ansi(ansi)
    BOLD = "\033[1m" if c else ""
    DIM = "\033[2m" if c else ""
    ORANGE = "\033[38;2;255;77;0m" if c else ""
    GREEN = "\033[32m" if c else ""
    RESET = "\033[0m" if c else ""

    lines: list[str] = []
    lines.append(f"{ORANGE}■{RESET} {BOLD}WEIGHT-XRAY v{report.get('tool_version', '0.1.0')}{RESET} {DIM}// AKTOR LAB{RESET}")
    lines.append(f"  Target:   {BOLD}{report.get('target')}{RESET}")
    lines.append(
        f"  Arch:     {report.get('arch_family')} ({report.get('kind')}) | "
        f"act={report.get('activation')} | mode={report.get('mode')} ({report.get('coverage')})"
    )
    if report.get("source") == "hf_http_range":
        lines.append(
            f"  Network:  {report.get('network_mb_downloaded', 0):.2f} MB via HTTP Range "
            f"(zero shards saved) | {report.get('elapsed_sec', 0):.1f}s"
        )
    else:
        lines.append(f"  Source:   {report.get('source')} | {report.get('elapsed_sec', 0):.1f}s")

    if report.get("kind") == "gguf":
        g = report.get("gguf", {})
        lines.append("")
        lines.append(f"  GGUF v{g.get('gguf_version')}: {g.get('tensor_count')} tensors, {g.get('kv_count')} KV entries")
        lines.append(f"  Types:    {g.get('type_counts')}")
        lines.append("")
        lines.append(f"  {ORANGE}Note:{RESET} {g.get('note')}")
        lines.append(f"  {DIM}{FOOTER_TEXT}{RESET}")
        return "\n".join(lines)

    s = report.get("summary", {})
    u = report.get("unbiased", {})
    sav = report.get("savings", {})

    lines.append("")
    lines.append(f"{BOLD}  Summary (layer-weighted unbiased){RESET}")
    measurable = u.get("dead_neuron_pct", 0.0) is not None
    lines.append(
        f"    Exact dead neurons:     {BOLD}{fmt_pct(u.get('dead_neuron_pct', 0.0))}{RESET}"
        + (f" (sampled: {s.get('dead_neurons', 0):,} / {s.get('neurons', 0):,})" if measurable else "")
    )
    if u.get("effective_dead_neuron_pct", 0.0) != u.get("dead_neuron_pct", 0.0):
        lines.append(f"    Effective dead (scale): {BOLD}{u.get('effective_dead_neuron_pct', 0.0):.4f}%{RESET}")
    if u.get("near_zero_rms_pct") is not None:
        lines.append(
            f"    Near-zero (rms<{report.get('rms_thresh', 1e-4):.0e}):  {BOLD}{u['near_zero_rms_pct']:.4f}%{RESET}"
        )
    lines.append(
        f"    Zero elements (+0/-0):  {s.get('zero_elem_pct', 0.0):.4f}% "
        f"(+0={s.get('pos_zero_elems', 0):,}, -0={s.get('neg_zero_elems', 0):,})"
    )

    if (sav.get("unaligned_bytes") or 0) > 0:
        lines.append("")
        lines.append(f"{BOLD}  Theoretical Savings (sampled w2/down_proj basis){RESET}")
        lines.append(
            f"    Unaligned:   {sav.get('unaligned_gib', 0.0):.4f} GiB  |  "
            f"Ragged-128: {GREEN}{sav.get('ragged_128_gib', 0.0):.4f} GiB{RESET} ({sav.get('ragged_128_retention_pct', 0):.1f}%)  |  "
            f"Uniform-128: {sav.get('uniform_128_gib', 0.0):.4f} GiB ({sav.get('uniform_128_retention_pct', 0):.1f}%)"
        )

    per_layer = report.get("per_layer", [])
    if per_layer and measurable:
        vals = [_layer_metric(l) for l in per_layer]
        max_pct = max((v[0] for v in vals), default=0.0)
        lines.append("")
        lines.append(f"{BOLD}  Per-Layer Profile{RESET} {DIM}(max {max_pct:.2f}%){RESET}")
        for l, (pct, kind_lbl) in zip(per_layer, vals):
            bar = _unicode_bar(pct, max_pct, width=22)
            col = ORANGE if (max_pct > 0 and pct >= max_pct * 0.7 and pct > 0.5) else ""
            rst = RESET if col else ""
            esc = "*" if l.get("escalated") else " "
            lines.append(
                f"    L{int(l['layer']):02d}{esc} {col}{bar}{rst} {pct:6.2f}% "
                f"{DIM}({kind_lbl}, {l['sampled_experts']}/{l['total_experts']} exp){RESET}"
            )

    catches = report.get("honest_catches", [])
    if catches:
        lines.append("")
        lines.append(f"{BOLD}  Honest Catches{RESET}")
        for item in catches:
            lines.append(f"    {ORANGE}■{RESET} {item}")

    lines.append("")
    lines.append(f"  {DIM}{FOOTER_TEXT}{RESET}")
    return "\n".join(lines)


def render_svg(report: dict[str, Any]) -> str:
    """Render a crisp 1280x640 Polar Studio Light SVG summary card."""
    w, h = 1280, 640
    target = html_mod.escape(str(report.get("target", "model")))
    arch = html_mod.escape(f"{report.get('arch_family', 'unknown')} / {report.get('kind', '')} / {report.get('coverage', 'sampled')}")
    u = report.get("unbiased", {})
    s = report.get("summary", {})
    sav = report.get("savings", {})

    measurable = u.get("effective_dead_neuron_pct", u.get("dead_neuron_pct", 0.0)) is not None
    dead_pct = float(u.get("effective_dead_neuron_pct", u.get("dead_neuron_pct", 0.0)) or 0.0)
    near_pct = u.get("near_zero_rms_pct")
    if not measurable:
        headline_val = "n/a"
        headline_lbl = "DEAD NEURONS NOT MEASURABLE"
    elif dead_pct > 0:
        headline_val = f"{dead_pct:.2f}%"
        headline_lbl = "EFFECTIVE DEAD NEURONS"
    elif near_pct is not None and float(near_pct) > 0:
        headline_val = f"{float(near_pct):.2f}%"
        headline_lbl = f"NEAR-ZERO (RMS < {report.get('rms_thresh', 1e-4):.0e})"
    else:
        headline_val = "0.00%"
        headline_lbl = "DEAD NEURONS"

    ze_pct = f"{s.get('zero_elem_pct', 0.0):.2f}%"
    rag_gib = f"{sav.get('ragged_128_gib', 0.0):.3f} GiB" if measurable else "n/a"
    uni_gib = f"{sav.get('uniform_128_gib', 0.0):.3f} GiB" if measurable else "n/a"

    per_layer = report.get("per_layer", [])[:24] if measurable else []
    bars_svg: list[str] = []
    if per_layer:
        vals = [_layer_metric(l)[0] for l in per_layer]
        max_v = max(max(vals), 1.0)
        chart_x, chart_y, chart_w, chart_h = 64, 300, 1152, 200
        gap = 8
        bar_w = max(8, (chart_w - gap * (len(per_layer) - 1)) / max(1, len(per_layer)))
        bars_svg.append(f'<line x1="{chart_x}" y1="{chart_y + chart_h}" x2="{chart_x + chart_w}" y2="{chart_y + chart_h}" stroke="#D1D3D9" stroke-width="1"/>')
        for i, (l, v) in enumerate(zip(per_layer, vals)):
            bh = max(2, int((v / max_v) * (chart_h - 18))) if v > 0 else 2
            bx = chart_x + i * (bar_w + gap)
            by = chart_y + chart_h - bh
            fill = "#FF4D00" if (v > 0 and v >= max_v * 0.75) else ("#0A0A0C" if v > 0 else "#D1D3D9")
            bars_svg.append(f'<rect x="{bx:.1f}" y="{by:.1f}" width="{bar_w:.1f}" height="{bh:.1f}" rx="2" fill="{fill}"/>')
            if len(per_layer) <= 16 or i % 2 == 0:
                bars_svg.append(
                    f'<text x="{bx + bar_w / 2:.1f}" y="{chart_y + chart_h + 18}" '
                    f'font-family="ui-monospace, monospace" font-size="11" fill="#7A7E88" text-anchor="middle">L{int(l["layer"]):02d}</text>'
                )

    catch_line = (report.get("honest_catches") or [""])[0]
    if len(catch_line) > 125:
        catch_line = catch_line[:122] + "..."
    catch_esc = html_mod.escape(catch_line)

    return f"""<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}">
  <rect width="{w}" height="{h}" fill="#F4F4F6"/>
  <rect x="32" y="28" width="{w - 64}" height="{h - 56}" rx="12" fill="#FFFFFF" stroke="#D1D3D9" stroke-width="1"/>

  <rect x="64" y="60" width="10" height="10" fill="#FF4D00"/>
  <text x="84" y="70" font-family="ui-monospace, monospace" font-size="12" font-weight="600" letter-spacing="1.5" fill="#4A4D55">AKTOR LAB // WEIGHT-XRAY v{html_mod.escape(str(report.get('tool_version', '0.1.0')))}</text>
  <rect x="1010" y="52" width="206" height="24" rx="12" fill="#0A0A0C"/>
  <text x="1113" y="68" font-family="ui-monospace, monospace" font-size="10" font-weight="600" letter-spacing="1" fill="#FFFFFF" text-anchor="middle">EVERY NUMBER WITH A RECEIPT</text>

  <text x="64" y="114" font-family="Inter, system-ui, sans-serif" font-size="28" font-weight="700" fill="#0A0A0C">{target}</text>
  <text x="64" y="140" font-family="ui-monospace, monospace" font-size="13" fill="#4A4D55">{arch}</text>

  <line x1="64" y1="162" x2="1216" y2="162" stroke="#D1D3D9" stroke-width="1"/>

  <text x="64" y="196" font-family="ui-monospace, monospace" font-size="11" letter-spacing="1" fill="#7A7E88">{html_mod.escape(headline_lbl)}</text>
  <text x="64" y="242" font-family="Inter, system-ui, sans-serif" font-size="44" font-weight="700" fill="#0A0A0C">{html_mod.escape(headline_val)}</text>

  <text x="380" y="196" font-family="ui-monospace, monospace" font-size="11" letter-spacing="1" fill="#7A7E88">ZERO ELEMENTS (+0/-0)</text>
  <text x="380" y="242" font-family="Inter, system-ui, sans-serif" font-size="34" font-weight="700" fill="#0A0A0C">{html_mod.escape(ze_pct)}</text>

  <text x="690" y="196" font-family="ui-monospace, monospace" font-size="11" letter-spacing="1" fill="#7A7E88">RAGGED-128 SAVED</text>
  <text x="690" y="242" font-family="Inter, system-ui, sans-serif" font-size="34" font-weight="700" fill="#0A0A0C">{html_mod.escape(rag_gib)}</text>

  <text x="970" y="196" font-family="ui-monospace, monospace" font-size="11" letter-spacing="1" fill="#7A7E88">UNIFORM-128 SAVED</text>
  <text x="970" y="242" font-family="Inter, system-ui, sans-serif" font-size="34" font-weight="700" fill="#4A4D55">{html_mod.escape(uni_gib)}</text>

  <text x="64" y="284" font-family="ui-monospace, monospace" font-size="11" letter-spacing="1" fill="#7A7E88">PER-LAYER PROFILE (ORANGE = PEAK HOT LAYERS)</text>
  {''.join(bars_svg)}

  <text x="64" y="542" font-family="Inter, system-ui, sans-serif" font-size="13" fill="#4A4D55">{catch_esc}</text>
  <line x1="64" y1="560" x2="1216" y2="560" stroke="#D1D3D9" stroke-width="1"/>
  <text x="64" y="586" font-family="ui-monospace, monospace" font-size="12" fill="#7A7E88">{html_mod.escape(FOOTER_TEXT)}</text>
</svg>
"""


def render_html(report: dict[str, Any]) -> str:
    """Render a 100% self-contained Polar Studio Light HTML report (zero external CDN)."""
    data_json = (
        json.dumps(report)
        .replace("&", "\\u0026")
        .replace("<", "\\u003c")
        .replace(">", "\\u003e")
    )
    title = html_mod.escape(f"weight-xray: {report.get('target', 'report')}")
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width, initial-scale=1"/>
<title>{title}</title>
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
  body {{
    margin: 0;
    background: var(--bg);
    color: var(--ink);
    font-family: Inter, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
    line-height: 1.5;
  }}
  .wrap {{ max-width: 1120px; margin: 0 auto; padding: 28px 20px 48px; }}
  .card {{
    background: var(--surface);
    border: 1px solid var(--hairline);
    border-radius: 10px;
    padding: 20px 24px;
    margin-bottom: 16px;
  }}
  .eyebrow {{
    font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
    font-size: 11px;
    letter-spacing: 0.12em;
    text-transform: uppercase;
    color: var(--ink-2);
    display: flex;
    align-items: center;
    gap: 8px;
  }}
  .dot {{ width: 8px; height: 8px; background: var(--accent); display: inline-block; }}
  h1 {{ font-size: 24px; margin: 10px 0 4px; letter-spacing: -0.02em; word-break: break-word; }}
  .meta {{ font-family: ui-monospace, monospace; font-size: 12px; color: var(--ink-2); }}
  .row {{ display: flex; flex-wrap: wrap; gap: 12px; align-items: center; justify-content: space-between; }}
  .pill {{
    background: var(--ink);
    color: #fff;
    font-family: ui-monospace, monospace;
    font-size: 10px;
    letter-spacing: 0.1em;
    padding: 5px 10px;
    border-radius: 999px;
  }}
  .btn {{
    border: 1px solid var(--hairline);
    background: var(--surface);
    color: var(--ink);
    font-family: ui-monospace, monospace;
    font-size: 12px;
    padding: 6px 12px;
    border-radius: 6px;
    cursor: pointer;
  }}
  .btn:hover {{ border-color: var(--ink); }}
  .kpis {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(180px, 1fr)); gap: 12px; margin-bottom: 16px; }}
  .kpi {{ background: var(--surface); border: 1px solid var(--hairline); border-radius: 10px; padding: 14px 16px; }}
  .kpi-label {{ font-family: ui-monospace, monospace; font-size: 10px; letter-spacing: 0.1em; color: var(--muted); text-transform: uppercase; }}
  .kpi-val {{ font-size: 26px; font-weight: 700; margin-top: 4px; font-variant-numeric: tabular-nums; }}
  .kpi-sub {{ font-family: ui-monospace, monospace; font-size: 11px; color: var(--ink-2); margin-top: 2px; }}
  .bar-row {{ display: grid; grid-template-columns: 56px 1fr 84px 96px; gap: 10px; align-items: center; padding: 4px 0; font-family: ui-monospace, monospace; font-size: 12px; }}
  .bar-track {{ background: #ECEEF2; height: 12px; border-radius: 3px; overflow: hidden; }}
  .bar-fill {{ height: 100%; background: var(--ink); border-radius: 3px; }}
  .bar-fill.hot {{ background: var(--accent); }}
  .catch {{ border-left: 3px solid var(--accent); background: var(--accent-soft); padding: 10px 14px; border-radius: 0 6px 6px 0; margin: 8px 0; font-size: 13px; color: var(--ink); }}
  input.filter {{
    border: 1px solid var(--hairline);
    border-radius: 6px;
    padding: 6px 10px;
    font-family: ui-monospace, monospace;
    font-size: 12px;
    width: 220px;
  }}
  table {{ width: 100%; border-collapse: collapse; font-family: ui-monospace, monospace; font-size: 12px; }}
  th, td {{ text-align: right; padding: 7px 8px; border-bottom: 1px solid var(--hairline); font-variant-numeric: tabular-nums; }}
  th:first-child, td:first-child {{ text-align: left; }}
  th {{ color: var(--muted); font-size: 11px; text-transform: uppercase; letter-spacing: 0.06em; }}
  footer {{ margin-top: 24px; padding-top: 14px; border-top: 1px solid var(--hairline); font-family: ui-monospace, monospace; font-size: 12px; color: var(--muted); display: flex; justify-content: space-between; flex-wrap: wrap; gap: 8px; }}
</style>
</head>
<body>
<div class="wrap">
  <div class="card">
    <div class="row">
      <div class="eyebrow"><span class="dot"></span> AKTOR LAB // WEIGHT-XRAY v<span id="ver"></span></div>
      <div style="display:flex;gap:8px;align-items:center;">
        <button class="btn" id="dl-json">Download JSON Receipt</button>
        <span class="pill">EVERY NUMBER WITH A RECEIPT</span>
      </div>
    </div>
    <h1 id="target"></h1>
    <div class="meta" id="meta"></div>
  </div>

  <div class="kpis" id="kpis"></div>

  <div class="card">
    <div class="row" style="margin-bottom:10px;">
      <div class="eyebrow"><span class="dot"></span> PER-LAYER PROFILE</div>
      <input class="filter" id="layer-filter" type="text" placeholder="Filter layer (e.g. 03 or >1)"/>
    </div>
    <div id="bars"></div>
  </div>

  <div class="card">
    <div class="eyebrow" style="margin-bottom:8px;"><span class="dot"></span> HONEST CATCHES</div>
    <div id="catches"></div>
  </div>

  <div class="card" style="overflow-x:auto;">
    <div class="eyebrow" style="margin-bottom:10px;"><span class="dot"></span> LAYER INSPECTOR</div>
    <table>
      <thead>
        <tr><th>Layer</th><th>Dtype</th><th>Sampled</th><th>Dead %</th><th>Eff. Dead %</th><th>Near-Zero %</th><th>Zero Elem %</th><th>Alive Min-Max</th></tr>
      </thead>
      <tbody id="tbody"></tbody>
    </table>
  </div>

  <footer>
    <span>{html_mod.escape(FOOTER_TEXT)}</span>
    <span id="ts"></span>
  </footer>
</div>

<script id="wx-data" type="application/json">{data_json}</script>
<script>
(function() {{
  function escHtml(s) {{
    return String(s ?? "").replace(/[&<>"']/g, ch => ({{
      "&": "&amp;",
      "<": "&lt;",
      ">": "&gt;",
      '"': "&quot;",
      "'": "&#39;"
    }}[ch]));
  }}
  const R = JSON.parse(document.getElementById("wx-data").textContent);
  document.getElementById("ver").textContent = R.tool_version || "0.1.0";
  document.getElementById("target").textContent = R.target || "";
  document.getElementById("meta").textContent = [
    "arch=" + (R.arch_family || "unknown"),
    "kind=" + (R.kind || ""),
    "mode=" + (R.mode || "") + " (" + (R.coverage || "sampled") + ")",
    "source=" + (R.source || ""),
    R.network_mb_downloaded ? ("net=" + R.network_mb_downloaded + " MB") : null,
    "elapsed=" + (R.elapsed_sec || 0) + "s"
  ].filter(Boolean).join("  |  ");
  document.getElementById("ts").textContent = R.timestamp || "";

  const U = R.unbiased || {{}};
  const S = R.summary || {{}};
  const V = R.savings || {{}};
  const NA = "not measurable";
  const measurable = U.dead_neuron_pct !== null;
  const gib = v => measurable ? (v || 0).toFixed(4) + " GiB" : NA;
  const pct = v => v === null ? NA : (v || 0).toFixed(4) + "%";
  const kpis = [
    ["Unbiased Dead %", pct(U.dead_neuron_pct), measurable ? "sampled " + (S.dead_neurons || 0).toLocaleString() + " / " + (S.neurons || 0).toLocaleString() : "see catches"],
    ["Effective Dead %", pct(U.effective_dead_neuron_pct), "incl. zero scale blocks"],
    ["Near-Zero RMS %", U.near_zero_rms_pct == null ? "n/a" : U.near_zero_rms_pct.toFixed(4) + "%", "rms < " + (R.rms_thresh || 1e-4)],
    ["Zero Elems (+0/-0)", (S.zero_elem_pct || 0).toFixed(4) + "%", "-0 share: " + (S.neg_zero_share_pct || 0).toFixed(1) + "%"],
    ["Ragged-128 Saved", gib(V.ragged_128_gib), measurable ? (V.ragged_128_retention_pct || 100).toFixed(1) + "% of unaligned" : ""],
    ["Uniform-128 Saved", gib(V.uniform_128_gib), measurable ? (V.uniform_128_retention_pct || 100).toFixed(1) + "% of unaligned" : ""],
  ];
  document.getElementById("kpis").innerHTML = kpis.map(([l, v, sub]) =>
    '<div class="kpi"><div class="kpi-label">' + escHtml(l) + '</div><div class="kpi-val">' + escHtml(v) + '</div><div class="kpi-sub">' + escHtml(sub) + '</div></div>'
  ).join("");

  const catches = R.honest_catches || [];
  document.getElementById("catches").innerHTML = catches.map(c =>
    '<div class="catch">' + escHtml(c) + '</div>'
  ).join("");

  const layers = R.per_layer || [];
  function metricOf(l) {{
    if (l.dead_neuron_pct === null) return [0, "n/a"];
    const eff = l.effective_dead_neuron_pct || l.dead_neuron_pct || 0;
    if (eff > 0) return [eff, "dead"];
    if (l.near_zero) return [l.near_zero.rms_lt_thresh_pct || l.near_zero.rms_lt_1e4_pct || 0, "near"];
    return [0, "dead"];
  }}
  function renderLayers(q) {{
    const filt = layers.filter(l => {{
      if (!q) return true;
      const [m] = metricOf(l);
      if (q.startsWith(">")) {{
        const thr = parseFloat(q.slice(1));
        return !isNaN(thr) && m > thr;
      }}
      const lbl = ("L" + String(l.layer).padStart(2, "0") + " " + String(l.dtype ?? "")).toLowerCase();
      return lbl.includes(q.toLowerCase());
    }});
    const maxV = Math.max(0.0001, ...filt.map(l => metricOf(l)[0]));
    document.getElementById("bars").innerHTML = filt.map(l => {{
      const [v, tag] = metricOf(l);
      const w = v > 0 ? Math.max(1, (v / maxV) * 100) : 0;
      const hot = v > 0 && v >= maxV * 0.7 ? " hot" : "";
      return '<div class="bar-row"><span>L' + escHtml(String(l.layer).padStart(2, "0")) + (l.escalated ? "*" : "") + '</span>' +
        '<div class="bar-track"><div class="bar-fill' + hot + '" style="width:' + w.toFixed(1) + '%"></div></div>' +
        '<span style="text-align:right">' + (tag === "n/a" ? "n/a" : v.toFixed(2) + "%") + '</span>' +
        '<span style="color:#7A7E88;text-align:right">' + escHtml(tag) + '</span></div>';
    }}).join("") || '<div class="meta">No matching layers.</div>';

    document.getElementById("tbody").innerHTML = filt.map(l => {{
      const nz = l.near_zero ? (l.near_zero.rms_lt_thresh_pct ?? l.near_zero.rms_lt_1e4_pct ?? 0).toFixed(4) + "%" : "n/a";
      return '<tr><td>L' + escHtml(String(l.layer).padStart(2, "0")) + (l.escalated ? "*" : "") + '</td>' +
        '<td>' + escHtml(l.dtype) + '</td>' +
        '<td>' + escHtml(l.sampled_experts) + '/' + escHtml(l.total_experts) + '</td>' +
        '<td>' + pct(l.dead_neuron_pct) + '</td>' +
        '<td>' + pct(l.effective_dead_neuron_pct) + '</td>' +
        '<td>' + escHtml(nz) + '</td>' +
        '<td>' + (l.zero_elem_pct || 0).toFixed(4) + '%</td>' +
        '<td>' + escHtml(l.min_alive ?? "-") + '-' + escHtml(l.max_alive ?? "-") + '</td></tr>';
    }}).join("");
  }}
  renderLayers("");
  document.getElementById("layer-filter").addEventListener("input", e => renderLayers(e.target.value.trim()));

  document.getElementById("dl-json").addEventListener("click", () => {{
    const blob = new Blob([JSON.stringify(R, null, 2)], {{type: "application/json"}});
    const a = document.createElement("a");
    a.href = URL.createObjectURL(blob);
    a.download = "weight-xray-report.json";
    a.click();
    URL.revokeObjectURL(a.href);
  }});
}})();
</script>
</body>
</html>
"""
