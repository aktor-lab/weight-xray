"""
Polar Studio Light 2D volumetric dot-matrix / lattice visualizations.

Design tokens:
  - Canvas:    #F4F4F6
  - Surface:   #FFFFFF
  - Hairline:  #D1D3D9
  - Ink:       #0A0A0C (alive)
  - Secondary: #4A4D55
  - Muted:     #7A7E88
  - Accent:    #FF4D00 (Signal Orange, dead/near-zero)

Zero em dashes or en dashes anywhere.
Pillow is strictly optional; PNG rendering returns False cleanly when Pillow is absent.
"""

from __future__ import annotations

import html as html_mod
import math
from pathlib import Path
from typing import Any

from . import __version__

FOOTER_TEXT = f"Lasse (Maxrio9) & Niklas Lenz (Nipale-ai) | Aktor Lab | weight-xray v{__version__}"
TRACE_THRESHOLD = 0.03125  # 3.125% = half of one 16-column solid dot (6.25%)
LEGEND_TEXT = "solid = ~6.25% | ring = trace <3% | dark = live"


def _layer_dead_ratio(layer: dict[str, Any]) -> tuple[float, str]:
    if layer.get("dead_neuron_pct", 0.0) is None:
        return 0.0, "n/a"
    eff = float(layer.get("effective_dead_neuron_pct", layer.get("dead_neuron_pct", 0.0)))
    if eff > 0:
        return min(1.0, eff / 100.0), "dead"
    nz = layer.get("near_zero")
    if nz is not None:
        pct = float(nz.get("rms_lt_thresh_pct", nz.get("rms_lt_1e4_pct", 0.0)))
        if pct > 0:
            return min(1.0, pct / 100.0), "near-zero"
    return 0.0, "alive"


def _build_grid_cells(report: dict[str, Any], max_cols: int = 24, max_rows: int = 16) -> tuple[list[list[float]], list[str], str]:
    """
    Build a normalized 2D grid [row][col] of dead/near-zero intensities in [0.0, 1.0].
    Rows represent layers; columns represent sampled experts or normalized neuron bins.
    """
    per_layer = report.get("per_layer") or []
    if not per_layer:
        return [[0.0] * 12 for _ in range(6)], [f"L{i:02d}" for i in range(6)], "status"

    # Downsample layers evenly if more than max_rows
    if len(per_layer) > max_rows:
        step = (len(per_layer) - 1) / max(1, max_rows - 1)
        picked = [per_layer[int(round(i * step))] for i in range(max_rows)]
    else:
        picked = list(per_layer)

    metric_kind = "dead"
    grid: list[list[float]] = []
    labels: list[str] = []
    for lyr in picked:
        labels.append(f"L{int(lyr.get('layer', 0)):02d}")
        epcts = lyr.get("expert_dead_pcts")
        ratio, mk = _layer_dead_ratio(lyr)
        if mk != "alive":
            metric_kind = mk
        if epcts and len(epcts) >= 2 and max(epcts) > 0:
            if len(epcts) <= max_cols:
                row = [min(1.0, max(0.0, float(v) / 100.0)) for v in epcts]
            else:
                cols = max_cols
                row = []
                n_ep = len(epcts)
                for c in range(cols):
                    lo_i = (c * n_ep) // cols
                    hi_i = max(lo_i + 1, ((c + 1) * n_ep) // cols)
                    chunk = [float(x) for x in epcts[lo_i:hi_i]]
                    row.append(min(1.0, max(0.0, (sum(chunk) / len(chunk)) / 100.0)))
            grid.append(row)
        else:
            # Represent layer ratio as a crisp 16-dot lattice:
            # 0 -> all dark live; 0 < ratio < 3.125% -> 1 trace ring; >= 3.125% -> rounded solid dots
            cols = min(max_cols, 16)
            if ratio <= 0.0:
                row = [0.0] * cols
            elif ratio < TRACE_THRESHOLD:
                row = [ratio] + [0.0] * (cols - 1)
            else:
                lit = max(1, min(cols, int(math.floor(ratio * cols + 0.5))))
                row = [max(0.25, ratio) if c < lit else 0.0 for c in range(cols)]
            grid.append(row)

    # Pad rows to uniform width
    width = max((len(r) for r in grid), default=12)
    for r in grid:
        if len(r) < width:
            r.extend([0.0] * (width - len(r)))
    return grid, labels, metric_kind


def _sample_suffix(info: dict[str, Any] | None) -> str:
    """' | read x%' for sampled scans, empty for full counts and old reports."""
    if not info or info.get("complete"):
        return ""
    return f" | read {info['read_share_pct']:.3g}%"


def render_dot_matrix_svg(report: dict[str, Any], title: str | None = None) -> str:
    """Render a 1280x680 Polar Studio Light 2D volumetric dot-matrix SVG."""
    w, h = 1280, 680
    target = title or str(report.get("target", "model"))
    status = str(report.get("status", "ok"))
    fmt = str(report.get("format", report.get("kind", "safetensors")))
    arch = str(report.get("arch_family", "unknown"))
    u = report.get("unbiased") or {}
    s = report.get("summary") or {}

    measurable = u.get("effective_dead_neuron_pct", u.get("dead_neuron_pct", 0.0)) is not None
    dead_pct = float(u.get("effective_dead_neuron_pct", u.get("dead_neuron_pct", 0.0)) or 0.0)
    dead_txt = f"{dead_pct:.2f}%" if measurable else "n/a"
    if status == "ok" and not measurable:
        status = "not measurable"
    near_pct = u.get("near_zero_rms_pct")
    ze_pct = float(s.get("zero_elem_pct", 0.0))

    grid, row_labels, metric_kind = _build_grid_cells(report)
    n_rows = len(grid)
    n_cols = len(grid[0]) if grid else 1

    # Lattice drawing box
    box_x, box_y, box_w, box_h = 110, 198, 760, 390
    dx = box_w / max(1, n_cols)
    dy = box_h / max(1, n_rows)
    base_r = max(4.0, min(dx, dy) * 0.34)

    dots_svg: list[str] = []
    # Subtle isometric/lattice guide lines
    for r in range(n_rows):
        cy = box_y + (r + 0.5) * dy
        dots_svg.append(
            f'<line x1="{box_x}" y1="{cy:.1f}" x2="{box_x + box_w}" y2="{cy:.1f}" '
            f'stroke="#ECEEF2" stroke-width="1"/>'
        )
        dots_svg.append(
            f'<text x="{box_x - 14}" y="{cy + 4:.1f}" font-family="ui-monospace, monospace" '
            f'font-size="11" fill="#7A7E88" text-anchor="end">{html_mod.escape(row_labels[r])}</text>'
        )

    for r in range(n_rows):
        for c in range(n_cols):
            cx = box_x + (c + 0.5) * dx
            cy = box_y + (r + 0.5) * dy
            val = grid[r][c]
            if status in ("gated", "not measurable"):
                dots_svg.append(
                    f'<circle cx="{cx + 1.4:.1f}" cy="{cy + 2.0:.1f}" r="{base_r:.1f}" fill="#E4E6EC"/>'
                )
                dots_svg.append(
                    f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="{base_r * 0.85:.1f}" fill="#D1D3D9"/>'
                )
            elif val >= TRACE_THRESHOLD:
                dots_svg.append(
                    f'<circle cx="{cx + 1.4:.1f}" cy="{cy + 2.0:.1f}" r="{base_r:.1f}" fill="#E4E6EC"/>'
                )
                rr = base_r * (0.85 + 0.25 * min(1.0, val * 2.0))
                # Soft orange glow halo for surgical emphasis
                dots_svg.append(
                    f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="{rr + 3.0:.1f}" fill="#FF4D00" fill-opacity="0.16"/>'
                )
                dots_svg.append(
                    f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="{rr:.1f}" fill="#FF4D00"/>'
                )
                # Specular highlight dot for volumetric lattice look
                dots_svg.append(
                    f'<circle cx="{cx - rr * 0.28:.1f}" cy="{cy - rr * 0.28:.1f}" r="{max(1.2, rr * 0.22):.1f}" fill="#FFB394"/>'
                )
            elif val > 0.0:
                # Trace dot (< 3.125%): distinct hollow Signal Orange ring
                tr = base_r * 0.72
                sw = max(1.8, base_r * 0.28)
                dots_svg.append(
                    f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="{tr + 2.2:.1f}" fill="#FF4D00" fill-opacity="0.10"/>'
                )
                dots_svg.append(
                    f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="{tr:.1f}" fill="#FFFFFF" stroke="#FF4D00" stroke-width="{sw:.1f}"/>'
                )
            else:
                dots_svg.append(
                    f'<circle cx="{cx + 1.4:.1f}" cy="{cy + 2.0:.1f}" r="{base_r:.1f}" fill="#E4E6EC"/>'
                )
                dots_svg.append(
                    f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="{base_r * 0.86:.1f}" fill="#0A0A0C" fill-opacity="0.88"/>'
                )
                dots_svg.append(
                    f'<circle cx="{cx - base_r * 0.25:.1f}" cy="{cy - base_r * 0.25:.1f}" r="{max(1.0, base_r * 0.2):.1f}" fill="#4A4D55"/>'
                )

    sub_line = f"format={fmt} | arch={arch} | status={status} | metric={metric_kind}{_sample_suffix(report.get('sampling'))}"
    near_txt = f"{float(near_pct):.2f}%" if near_pct is not None else "n/a"
    net_mb = f"{float(report.get('network_mb_downloaded', 0.0)):.2f} MB"
    layers_txt = f"{report.get('layers_scanned', 0)}/{report.get('layers_total', 0)}"

    return f"""<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}">
  <rect width="{w}" height="{h}" fill="#F4F4F6"/>
  <rect x="28" y="24" width="{w - 56}" height="{h - 48}" rx="14" fill="#FFFFFF" stroke="#D1D3D9" stroke-width="1"/>

  <rect x="64" y="58" width="10" height="10" fill="#FF4D00"/>
  <text x="84" y="68" font-family="ui-monospace, monospace" font-size="12" font-weight="600" letter-spacing="1.4" fill="#4A4D55">WEIGHT-XRAY 2D VOLUMETRIC DOT MATRIX</text>
  <rect x="1032" y="50" width="184" height="24" rx="12" fill="#0A0A0C"/>
  <text x="1124" y="66" font-family="ui-monospace, monospace" font-size="10" font-weight="600" letter-spacing="1" fill="#FFFFFF" text-anchor="middle">POLAR STUDIO LIGHT</text>

  <text x="64" y="108" font-family="Inter, system-ui, sans-serif" font-size="26" font-weight="700" fill="#0A0A0C">{html_mod.escape(target)}</text>
  <text x="64" y="134" font-family="ui-monospace, monospace" font-size="13" fill="#4A4D55">{html_mod.escape(sub_line)}</text>

  <line x1="64" y1="156" x2="1216" y2="156" stroke="#D1D3D9" stroke-width="1"/>

  <text x="110" y="182" font-family="ui-monospace, monospace" font-size="11" letter-spacing="1" fill="#7A7E88">LAYERS x SAMPLED CELLS</text>
  <circle cx="332" cy="178" r="4.5" fill="#FF4D00"/>
  <circle cx="482" cy="178" r="4.0" fill="#FFFFFF" stroke="#FF4D00" stroke-width="1.8"/>
  <circle cx="642" cy="178" r="4.3" fill="#0A0A0C"/>
  <text x="344" y="182" font-family="ui-monospace, monospace" font-size="11" fill="#7A7E88">solid = ~6.25%</text>
  <text x="458" y="182" font-family="ui-monospace, monospace" font-size="11" fill="#B0B4BE">|</text>
  <text x="494" y="182" font-family="ui-monospace, monospace" font-size="11" fill="#7A7E88">ring = trace &lt;3%</text>
  <text x="618" y="182" font-family="ui-monospace, monospace" font-size="11" fill="#B0B4BE">|</text>
  <text x="654" y="182" font-family="ui-monospace, monospace" font-size="11" fill="#7A7E88">dark = live</text>
  {''.join(dots_svg)}

  <rect x="920" y="198" width="296" height="390" rx="10" fill="#F4F4F6" stroke="#D1D3D9" stroke-width="1"/>
  <text x="944" y="232" font-family="ui-monospace, monospace" font-size="11" letter-spacing="1" fill="#7A7E88">EFFECTIVE DEAD</text>
  <text x="944" y="274" font-family="Inter, system-ui, sans-serif" font-size="40" font-weight="700" fill="#FF4D00">{dead_txt}</text>

  <line x1="944" y1="296" x2="1192" y2="296" stroke="#D1D3D9" stroke-width="1"/>
  <text x="944" y="328" font-family="ui-monospace, monospace" font-size="11" letter-spacing="1" fill="#7A7E88">NEAR-ZERO (RMS&lt;1e-4)</text>
  <text x="944" y="358" font-family="Inter, system-ui, sans-serif" font-size="24" font-weight="700" fill="#0A0A0C">{near_txt}</text>

  <text x="944" y="396" font-family="ui-monospace, monospace" font-size="11" letter-spacing="1" fill="#7A7E88">ZERO ELEMENTS (+0/-0)</text>
  <text x="944" y="426" font-family="Inter, system-ui, sans-serif" font-size="24" font-weight="700" fill="#0A0A0C">{ze_pct:.2f}%</text>

  <text x="944" y="464" font-family="ui-monospace, monospace" font-size="11" letter-spacing="1" fill="#7A7E88">LAYERS SCANNED</text>
  <text x="944" y="494" font-family="Inter, system-ui, sans-serif" font-size="22" font-weight="700" fill="#0A0A0C">{html_mod.escape(layers_txt)}</text>

  <text x="944" y="532" font-family="ui-monospace, monospace" font-size="11" letter-spacing="1" fill="#7A7E88">HTTP RANGE STREAMED</text>
  <text x="944" y="560" font-family="ui-monospace, monospace" font-size="18" font-weight="600" fill="#4A4D55">{html_mod.escape(net_mb)}</text>

  <line x1="64" y1="610" x2="1216" y2="610" stroke="#D1D3D9" stroke-width="1"/>
  <text x="64" y="636" font-family="ui-monospace, monospace" font-size="12" fill="#7A7E88">{html_mod.escape(FOOTER_TEXT)}</text>
</svg>
"""


def _load_pil_font(size: int, bold: bool = False):
    from PIL import ImageFont

    candidates = (
        [
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
            "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
        ]
        if bold
        else [
            "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        ]
    )
    for fp in candidates:
        if Path(fp).exists():
            return ImageFont.truetype(fp, size=size)
    return ImageFont.load_default()


def render_dot_matrix_png(report: dict[str, Any], out_path: str | Path, title: str | None = None) -> bool:
    """
    Render a crisp 1280x680 Polar Studio Light 2D volumetric dot-matrix PNG using Pillow.
    Returns True if PNG was written, False if Pillow is not installed.
    """
    try:
        from PIL import Image, ImageDraw
    except ImportError:
        return False

    w, h = 1280, 680
    img = Image.new("RGB", (w, h), (244, 244, 246))
    draw = ImageDraw.Draw(img)

    # Outer card
    draw.rounded_rectangle([28, 24, w - 28, h - 24], radius=14, fill=(255, 255, 255), outline=(209, 211, 217), width=1)
    draw.rectangle([64, 58, 74, 68], fill=(255, 77, 0))

    f_eyebrow = _load_pil_font(12)
    f_title = _load_pil_font(26, bold=True)
    f_sub = _load_pil_font(13)
    f_big = _load_pil_font(40, bold=True)
    f_med = _load_pil_font(22, bold=True)
    f_sm = _load_pil_font(11)

    target = title or str(report.get("target", "model"))
    status = str(report.get("status", "ok"))
    fmt = str(report.get("format", report.get("kind", "safetensors")))
    arch = str(report.get("arch_family", "unknown"))
    u = report.get("unbiased") or {}
    s = report.get("summary") or {}
    measurable = u.get("effective_dead_neuron_pct", u.get("dead_neuron_pct", 0.0)) is not None
    dead_pct = float(u.get("effective_dead_neuron_pct", u.get("dead_neuron_pct", 0.0)) or 0.0)
    dead_txt = f"{dead_pct:.2f}%" if measurable else "n/a"
    if status == "ok" and not measurable:
        status = "not measurable"
    near_pct = u.get("near_zero_rms_pct")
    ze_pct = float(s.get("zero_elem_pct", 0.0))

    draw.text((84, 56), "WEIGHT-XRAY 2D VOLUMETRIC DOT MATRIX", fill=(74, 77, 85), font=f_eyebrow)
    draw.rounded_rectangle([1032, 50, 1216, 74], radius=12, fill=(10, 10, 12))
    draw.text((1062, 56), "POLAR STUDIO LIGHT", fill=(255, 255, 255), font=f_sm)
    draw.text((64, 86), target[:64], fill=(10, 10, 12), font=f_title)
    draw.text(
        (64, 122),
        f"format={fmt} | arch={arch} | status={status}{_sample_suffix(report.get('sampling'))}",
        fill=(74, 77, 85),
        font=f_sub,
    )
    draw.line([(64, 156), (1216, 156)], fill=(209, 211, 217), width=1)

    # Crisp lattice header and proportional dot legend
    draw.text((110, 172), "LAYERS x SAMPLED CELLS", fill=(122, 126, 136), font=f_sm)
    ly = 178
    draw.ellipse([327, ly - 4.5, 336, ly + 4.5], fill=(255, 77, 0))
    draw.text((342, 172), "solid = ~6.25%", fill=(122, 126, 136), font=f_sm)
    draw.text((454, 172), "|", fill=(176, 180, 190), font=f_sm)
    draw.ellipse([474, ly - 4.0, 482, ly + 4.0], fill=(255, 255, 255), outline=(255, 77, 0), width=2)
    draw.text((488, 172), "ring = trace <3%", fill=(122, 126, 136), font=f_sm)
    draw.text((614, 172), "|", fill=(176, 180, 190), font=f_sm)
    draw.ellipse([634, ly - 4.3, 642.6, ly + 4.3], fill=(10, 10, 12))
    draw.text((649, 172), "dark = live", fill=(122, 126, 136), font=f_sm)

    grid, row_labels, _ = _build_grid_cells(report)
    n_rows = len(grid)
    n_cols = len(grid[0]) if grid else 1
    box_x, box_y, box_w, box_h = 110, 198, 760, 390
    dx = box_w / max(1, n_cols)
    dy = box_h / max(1, n_rows)
    base_r = max(4.0, min(dx, dy) * 0.34)

    for r in range(n_rows):
        cy = box_y + (r + 0.5) * dy
        draw.line([(box_x, cy), (box_x + box_w, cy)], fill=(236, 238, 242), width=1)
        draw.text((box_x - 42, cy - 6), row_labels[r], fill=(122, 126, 136), font=f_sm)
        for c in range(n_cols):
            cx = box_x + (c + 0.5) * dx
            val = grid[r][c]
            if status in ("gated", "not measurable"):
                draw.ellipse([cx + 1 - base_r, cy + 2 - base_r, cx + 1 + base_r, cy + 2 + base_r], fill=(228, 230, 236))
                rr = base_r * 0.85
                draw.ellipse([cx - rr, cy - rr, cx + rr, cy + rr], fill=(209, 211, 217))
            elif val >= TRACE_THRESHOLD:
                draw.ellipse([cx + 1 - base_r, cy + 2 - base_r, cx + 1 + base_r, cy + 2 + base_r], fill=(228, 230, 236))
                rr = base_r * (0.85 + 0.25 * min(1.0, val * 2.0))
                draw.ellipse([cx - rr, cy - rr, cx + rr, cy + rr], fill=(255, 77, 0))
                hr = max(1.2, rr * 0.22)
                draw.ellipse([cx - rr * 0.3 - hr, cy - rr * 0.3 - hr, cx - rr * 0.3 + hr, cy - rr * 0.3 + hr], fill=(255, 179, 148))
            elif val > 0.0:
                tr = base_r * 0.72
                sw = max(2, int(round(base_r * 0.30)))
                draw.ellipse([cx - tr, cy - tr, cx + tr, cy + tr], fill=(255, 255, 255), outline=(255, 77, 0), width=sw)
            else:
                draw.ellipse([cx + 1 - base_r, cy + 2 - base_r, cx + 1 + base_r, cy + 2 + base_r], fill=(228, 230, 236))
                rr = base_r * 0.86
                draw.ellipse([cx - rr, cy - rr, cx + rr, cy + rr], fill=(10, 10, 12))
                hr = max(1.0, rr * 0.2)
                draw.ellipse([cx - rr * 0.28 - hr, cy - rr * 0.28 - hr, cx - rr * 0.28 + hr, cy - rr * 0.28 + hr], fill=(74, 77, 85))

    # Right summary panel
    draw.rounded_rectangle([920, 198, 1216, 588], radius=10, fill=(244, 244, 246), outline=(209, 211, 217), width=1)
    draw.text((944, 222), "EFFECTIVE DEAD", fill=(122, 126, 136), font=f_sm)
    draw.text((944, 244), dead_txt, fill=(255, 77, 0), font=f_big)
    draw.line([(944, 298), (1192, 298)], fill=(209, 211, 217), width=1)
    draw.text((944, 318), "NEAR-ZERO (RMS<1e-4)", fill=(122, 126, 136), font=f_sm)
    draw.text((944, 340), f"{float(near_pct):.2f}%" if near_pct is not None else "n/a", fill=(10, 10, 12), font=f_med)
    draw.text((944, 386), "ZERO ELEMENTS (+0/-0)", fill=(122, 126, 136), font=f_sm)
    draw.text((944, 408), f"{ze_pct:.2f}%", fill=(10, 10, 12), font=f_med)
    draw.text((944, 454), "LAYERS SCANNED", fill=(122, 126, 136), font=f_sm)
    draw.text((944, 476), f"{report.get('layers_scanned', 0)}/{report.get('layers_total', 0)}", fill=(10, 10, 12), font=f_med)
    draw.text((944, 522), "HTTP RANGE STREAMED", fill=(122, 126, 136), font=f_sm)
    draw.text((944, 544), f"{float(report.get('network_mb_downloaded', 0.0)):.2f} MB", fill=(74, 77, 85), font=f_sub)

    draw.line([(64, 610), (1216, 610)], fill=(209, 211, 217), width=1)
    draw.text((64, 626), FOOTER_TEXT, fill=(122, 126, 136), font=f_sm)

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    img.save(out, format="PNG")
    return True


def render_timeline_dot_matrix_svg(entries: list[dict[str, Any]], title: str = "Chronological Dead-Weight Dot Matrix") -> str:
    """Render a multi-model chronological Polar Studio Light dot-matrix SVG."""
    row_h = 34
    top_y = 160
    n = max(1, len(entries))
    w = 1480
    h = max(460, top_y + n * row_h + 90)
    dots_cols = 20
    grid_x = 570
    grid_w = 560
    dx = grid_w / dots_cols

    rows_svg: list[str] = []
    for i, e in enumerate(entries):
        cy = top_y + i * row_h + row_h * 0.5
        label = str(e.get("short_name") or e.get("target") or f"model_{i}")
        if len(label) > 40:
            label = label[:37] + "..."
        status = str(e.get("status", "ok"))
        measurable = e.get("effective_dead_pct", 0.0) is not None
        eff = float(e.get("effective_dead_pct", 0.0) or 0.0)
        near = float(e.get("near_zero_pct", 0.0) or 0.0)
        fmt = str(e.get("format", "st"))
        if status == "ok" and not measurable:
            status = "not measurable"
        val = max(eff, near) if status == "ok" else 0.0
        is_trace = 0.0 < val < 2.5
        lit = 0 if (val <= 0.0 or is_trace) else max(1, min(dots_cols, int(math.floor((val / 100.0) * dots_cols + 0.5))))

        rows_svg.append(
            f'<line x1="64" y1="{cy + row_h * 0.5:.1f}" x2="{w - 64}" y2="{cy + row_h * 0.5:.1f}" stroke="#ECEEF2" stroke-width="1"/>'
        )
        rows_svg.append(
            f'<text x="64" y="{cy + 4:.1f}" font-family="ui-monospace, monospace" font-size="12" fill="#0A0A0C">{html_mod.escape(label)}</text>'
        )
        rows_svg.append(
            f'<text x="548" y="{cy + 4:.1f}" font-family="ui-monospace, monospace" font-size="11" fill="#7A7E88" text-anchor="end">{html_mod.escape(fmt)}</text>'
        )

        for c in range(dots_cols):
            cx = grid_x + (c + 0.5) * dx
            if status != "ok":
                rows_svg.append(f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="5.5" fill="#D1D3D9"/>')
            elif is_trace and c == 0:
                rows_svg.append(f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="4.6" fill="#FFFFFF" stroke="#FF4D00" stroke-width="2.0"/>')
            elif c < lit:
                rows_svg.append(f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="8.0" fill="#FF4D00" fill-opacity="0.16"/>')
                rows_svg.append(f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="6.2" fill="#FF4D00"/>')
            else:
                rows_svg.append(f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="5.5" fill="#0A0A0C" fill-opacity="0.82"/>')

        if status == "gated":
            stat_txt = "GATED"
            stat_col = "#7A7E88"
        elif status != "ok":
            stat_txt = status.upper()
            stat_col = "#7A7E88"
        else:
            stat_txt = f"dead {eff:.2f}% | nz {near:.2f}%{_sample_suffix(e.get('sampling'))}"
            stat_col = "#FF4D00" if val > 0.5 else "#4A4D55"
        rows_svg.append(
            f'<text x="{grid_x + grid_w + 24}" y="{cy + 4:.1f}" font-family="ui-monospace, monospace" font-size="11" fill="{stat_col}">{html_mod.escape(stat_txt)}</text>'
        )

    return f"""<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}">
  <rect width="{w}" height="{h}" fill="#F4F4F6"/>
  <rect x="28" y="24" width="{w - 56}" height="{h - 48}" rx="14" fill="#FFFFFF" stroke="#D1D3D9" stroke-width="1"/>
  <rect x="64" y="54" width="10" height="10" fill="#FF4D00"/>
  <text x="84" y="64" font-family="ui-monospace, monospace" font-size="12" font-weight="600" letter-spacing="1.4" fill="#4A4D55">AKTOR LAB // CHRONOLOGICAL AUDIT TIMELINE</text>
  <text x="64" y="102" font-family="Inter, system-ui, sans-serif" font-size="26" font-weight="700" fill="#0A0A0C">{html_mod.escape(title)}</text>
  <text x="64" y="128" font-family="ui-monospace, monospace" font-size="12" fill="#7A7E88">Solid orange = ~5%  |  Ring = trace &lt;2.5%  |  Dark = live  |  Gray = gated / unavailable  |  Zero full shards downloaded</text>
  <line x1="64" y1="146" x2="{w - 64}" y2="146" stroke="#D1D3D9" stroke-width="1"/>
  {''.join(rows_svg)}
  <line x1="64" y1="{h - 58}" x2="{w - 64}" y2="{h - 58}" stroke="#D1D3D9" stroke-width="1"/>
  <text x="64" y="{h - 36}" font-family="ui-monospace, monospace" font-size="12" fill="#7A7E88">{html_mod.escape(FOOTER_TEXT)}</text>
</svg>
"""


def render_timeline_dot_matrix_png(
    entries: list[dict[str, Any]],
    out_path: str | Path,
    title: str = "Chronological Dead-Weight Dot Matrix",
) -> bool:
    """Render a multi-model chronological Polar Studio Light dot-matrix PNG using Pillow."""
    try:
        from PIL import Image, ImageDraw
    except ImportError:
        return False

    row_h = 34
    top_y = 160
    n = max(1, len(entries))
    w = 1480
    h = max(460, top_y + n * row_h + 90)
    dots_cols = 20
    grid_x = 570
    grid_w = 560
    dx = grid_w / dots_cols

    img = Image.new("RGB", (w, h), (244, 244, 246))
    draw = ImageDraw.Draw(img)
    draw.rounded_rectangle([28, 24, w - 28, h - 24], radius=14, fill=(255, 255, 255), outline=(209, 211, 217), width=1)
    draw.rectangle([64, 54, 74, 64], fill=(255, 77, 0))

    f_eyebrow = _load_pil_font(12)
    f_title = _load_pil_font(26, bold=True)
    f_sm = _load_pil_font(11)

    draw.text((84, 52), "AKTOR LAB // CHRONOLOGICAL AUDIT TIMELINE", fill=(74, 77, 85), font=f_eyebrow)
    draw.text((64, 78), title[:76], fill=(10, 10, 12), font=f_title)
    draw.text(
        (64, 118),
        "Solid orange = ~5%  |  Ring = trace <2.5%  |  Dark = live  |  Gray = gated / unavailable  |  Zero shards downloaded",
        fill=(122, 126, 136),
        font=f_sm,
    )
    draw.line([(64, 146), (w - 64, 146)], fill=(209, 211, 217), width=1)

    for i, e in enumerate(entries):
        cy = top_y + i * row_h + row_h * 0.5
        label = str(e.get("short_name") or e.get("target") or f"model_{i}")[:40]
        status = str(e.get("status", "ok"))
        measurable = e.get("effective_dead_pct", 0.0) is not None
        eff = float(e.get("effective_dead_pct", 0.0) or 0.0)
        near = float(e.get("near_zero_pct", 0.0) or 0.0)
        fmt = str(e.get("format", "st"))
        if status == "ok" and not measurable:
            status = "not measurable"
        val = max(eff, near) if status == "ok" else 0.0
        is_trace = 0.0 < val < 2.5
        lit = 0 if (val <= 0.0 or is_trace) else max(1, min(dots_cols, int(math.floor((val / 100.0) * dots_cols + 0.5))))

        draw.line([(64, cy + row_h * 0.5), (w - 64, cy + row_h * 0.5)], fill=(236, 238, 242), width=1)
        draw.text((64, cy - 6), label, fill=(10, 10, 12), font=f_sm)
        # Right-align format label against grid_x with generous room for compressed-tensors / safetensors
        bbox = draw.textbbox((0, 0), fmt, font=f_sm)
        fmt_w = bbox[2] - bbox[0]
        draw.text((max(360, grid_x - 22 - fmt_w), cy - 6), fmt, fill=(122, 126, 136), font=f_sm)
        for c in range(dots_cols):
            cx = grid_x + (c + 0.5) * dx
            if status != "ok":
                draw.ellipse([cx - 5.5, cy - 5.5, cx + 5.5, cy + 5.5], fill=(209, 211, 217))
            elif is_trace and c == 0:
                draw.ellipse([cx - 4.6, cy - 4.6, cx + 4.6, cy + 4.6], fill=(255, 255, 255), outline=(255, 77, 0), width=2)
            elif c < lit:
                draw.ellipse([cx - 6.2, cy - 6.2, cx + 6.2, cy + 6.2], fill=(255, 77, 0))
            else:
                draw.ellipse([cx - 5.5, cy - 5.5, cx + 5.5, cy + 5.5], fill=(10, 10, 12))
        if status == "gated":
            stat_txt = "GATED"
            stat_col = (122, 126, 136)
        elif status != "ok":
            stat_txt = status.upper()
            stat_col = (122, 126, 136)
        else:
            stat_txt = f"dead {eff:.2f}% | nz {near:.2f}%{_sample_suffix(e.get('sampling'))}"
            stat_col = (255, 77, 0) if val > 0.5 else (74, 77, 85)
        draw.text((grid_x + grid_w + 24, cy - 6), stat_txt, fill=stat_col, font=f_sm)

    draw.line([(64, h - 58), (w - 64, h - 58)], fill=(209, 211, 217), width=1)
    draw.text((64, h - 40), FOOTER_TEXT, fill=(122, 126, 136), font=f_sm)

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    img.save(out, format="PNG")
    return True
