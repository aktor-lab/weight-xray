"""
Zero-friction CLI entry point for weight-xray.

Subcommands:
  - health  7-scan deterministic forensic health suite emitting health_summary.json & HEALTH_REPORT.md
  - audit   1-command forensic audit emitting summary.json, REPORT.md, report.html, dot_matrix.svg/.png
  - diff    Compare base vs candidate models (HF HTTP Range or local) under a shared byte budget
  - scan    Scan a Hugging Face repo ID (HTTP Range), local safetensors dir/file, or .gguf
  - doctor  Check environment, optional dependencies, and HF auth status (no token leaked)
  - prune   Lossless / near-lossless neuron compaction (uniform or ragged) with format-alignment guards
  - verify  Deterministic forward-pass parity check (Gaussian + heavy-tailed Laplace)
  - report  Render Polar Studio HTML report, SVG card, and dot-matrix from a scan JSON
  - ui      Launch localhost Polar Studio Light Web UI (zero Node/npm)
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import platform
import sys
from typing import Any

from . import __version__
from .diff import (
    diff_targets,
    evaluate_diff_regression,
    format_diff_terminal,
    render_diff_markdown,
)
from .dot_matrix import render_dot_matrix_png, render_dot_matrix_svg
from .fitq import audit_fitq, format_fitq_terminal, render_fitq_markdown
from .formats import NOT_MEASURABLE, fmt_pct
from .health import render_health_markdown, run_health_suite
from .hf_range import BudgetExceededError, GatedRepoError, RepoNotFoundError, has_hf_token
from .pruner import FORMAT_ALIGNMENT_SPECS, prune_model
from .render import format_terminal_report, render_html, render_svg
from .scanner import scan_target
from .verifier import verify_pruned_model
from .web_ui import run_ui

EXIT_OK = 0
EXIT_ERROR = 1
EXIT_GATE_FAILED = 2


def _validate_non_negative_threshold(flag_name: str, value: float | None) -> float | None:
    if value is None:
        return None
    try:
        val = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{flag_name} must be a non-negative finite number, got {value!r}") from exc
    if not math.isfinite(val) or val < 0.0:
        raise ValueError(f"{flag_name} must be a non-negative finite number, got {value!r}")
    return val


def _evaluate_dead_policy_gate(
    *,
    exact_dead_pct: float | None,
    effective_dead_pct: float | None,
    near_zero_pct: float | None,
    dead_measurable: bool,
    fail_on_dead: float | None,
    fail_on_near_zero: float | None,
    strict_measurable: bool,
) -> tuple[bool, bool, str]:
    """
    Evaluate --fail-on-dead, --fail-on-near-zero, and --strict-measurable gates.
    Returns (gate_requested, passed, verdict_line).
    """
    gate_requested = (
        fail_on_dead is not None
        or fail_on_near_zero is not None
        or bool(strict_measurable)
    )
    if not gate_requested:
        return False, True, ""

    reasons: list[str] = []
    if strict_measurable and (not dead_measurable or exact_dead_pct is None or effective_dead_pct is None):
        reasons.append(f"dead neurons are {NOT_MEASURABLE} (--strict-measurable)")
    if fail_on_dead is not None and dead_measurable:
        if exact_dead_pct is not None and float(exact_dead_pct) > fail_on_dead:
            reasons.append(f"exact dead {float(exact_dead_pct):.4f}% > {fail_on_dead:.4f}%")
        if effective_dead_pct is not None and float(effective_dead_pct) > fail_on_dead:
            reasons.append(f"effective dead {float(effective_dead_pct):.4f}% > {fail_on_dead:.4f}%")
    if fail_on_near_zero is not None and near_zero_pct is not None:
        if float(near_zero_pct) > fail_on_near_zero:
            reasons.append(f"near-zero {float(near_zero_pct):.4f}% > {fail_on_near_zero:.4f}%")

    if reasons:
        return True, False, f"gate: FAIL ({'; '.join(reasons)})"

    checks_desc: list[str] = []
    if fail_on_dead is not None:
        if dead_measurable and effective_dead_pct is not None:
            checks_desc.append(f"dead {float(effective_dead_pct):.4f}% <= {fail_on_dead:.4f}%")
        else:
            checks_desc.append(f"dead {NOT_MEASURABLE} (not gated without --strict-measurable)")
    if fail_on_near_zero is not None:
        nz_s = f"{float(near_zero_pct):.4f}%" if near_zero_pct is not None else "n/a"
        checks_desc.append(f"near-zero {nz_s} <= {fail_on_near_zero:.4f}%")
    if strict_measurable:
        checks_desc.append("measurable=yes")
    return True, True, f"gate: PASS ({', '.join(checks_desc)})"


def _round_or_none(value: Any) -> float | None:
    return None if value is None else round(float(value), 6)


def _gib(value: Any) -> str:
    return NOT_MEASURABLE if value is None else f"{float(value):.4f} GiB"


def _build_audit_summary(rep: dict[str, Any], status: str = "ok", error_msg: str | None = None) -> dict[str, Any]:
    u = rep.get("unbiased") or {}
    s = rep.get("summary") or {}
    sav = rep.get("savings") or {}
    per_layer = rep.get("per_layer") or []

    worst_layers = sorted(
        per_layer,
        key=lambda l: (
            float(l.get("effective_dead_neuron_pct", l.get("dead_neuron_pct", 0.0)) or 0.0),
            float((l.get("near_zero") or {}).get("rms_lt_thresh_pct", 0.0)),
            float(l.get("zero_elem_pct", 0.0)),
        ),
        reverse=True,
    )[:5]

    return {
        "schema_version": "weight-xray-audit-summary/v0.2",
        "tool_version": __version__,
        "timestamp": rep.get("timestamp") or datetime.now(timezone.utc).isoformat(),
        "target": rep.get("target"),
        "status": status,
        "error": error_msg,
        "source": rep.get("source"),
        "format": rep.get("format", rep.get("kind", "unknown")),
        "weight_dtype": rep.get("weight_dtype") or (per_layer[0].get("dtype") if per_layer else "unknown"),
        "arch_family": rep.get("arch_family", "unknown"),
        "kind": rep.get("kind", "unknown"),
        "mode": rep.get("mode"),
        "coverage": rep.get("coverage"),
        "layers_total": rep.get("layers_total", 0),
        "layers_scanned": rep.get("layers_scanned", 0),
        "row_sliced_tensors": int(rep.get("row_sliced_tensors", 0) or 0),
        "partial_row_sampling": bool(rep.get("partial_row_sampling", False)),
        "dead_neurons_measurable": rep.get("dead_neurons_measurable", u.get("dead_neuron_pct", 0.0) is not None),
        "exact_dead_pct": _round_or_none(u.get("dead_neuron_pct", 0.0)),
        "effective_dead_pct": _round_or_none(u.get("effective_dead_neuron_pct", 0.0)),
        "near_zero_pct": round(float(u["near_zero_rms_pct"]), 6) if u.get("near_zero_rms_pct") is not None else None,
        "zero_elem_pct": round(float(s.get("zero_elem_pct", 0.0)), 6),
        "neg_zero_share_pct": round(float(s.get("neg_zero_share_pct", 0.0)), 4),
        "worst_layers": [
            {
                "layer": l.get("layer"),
                "dtype": l.get("dtype"),
                "dead_neuron_pct": l.get("dead_neuron_pct"),
                "effective_dead_neuron_pct": l.get("effective_dead_neuron_pct"),
                "near_zero_pct": (l.get("near_zero") or {}).get("rms_lt_thresh_pct"),
                "zero_elem_pct": l.get("zero_elem_pct"),
            }
            for l in worst_layers
        ],
        "pruning_estimate": {
            "scope": sav.get("scope", "exact_down_proj"),
            "extrapolated": bool(sav.get("extrapolated", False)),
            "unaligned_gib": sav.get("unaligned_gib", 0.0),
            "ragged_128_gib": sav.get("ragged_128_gib", 0.0),
            "uniform_128_gib": sav.get("uniform_128_gib", 0.0),
            "outlier_warning": sav.get("outlier_warning"),
            "note": (
                "down_proj/w2 bytes only (extrapolated to all layers and experts); paired up_proj/w1 compaction scales savings ~2x (2.125x MXFP4 with scales, 3x SwiGLU)."
                if sav.get("extrapolated")
                else "down_proj/w2 bytes only; paired up_proj/w1 compaction scales savings ~2x (2.125x MXFP4 with scales, 3x SwiGLU)."
            ),
        },
        "network_mb_downloaded": rep.get("network_mb_downloaded", 0.0),
        "elapsed_sec": rep.get("elapsed_sec", 0.0),
        "honest_catches": rep.get("honest_catches", []),
        "sampling": rep.get("sampling"),
    }


def _render_audit_markdown(summary: dict[str, Any]) -> str:
    lines: list[str] = [
        f"# weight-xray Audit: {summary['target']}",
        "",
        f"- **Authors:** Lasse (`Maxrio9`) and Niklas Lenz (`Nipale-ai`), Aktor Lab",
        f"- **Status:** `{summary['status']}`",
        f"- **Format:** `{summary['format']}` | **Arch:** `{summary['arch_family']}` (`{summary['kind']}`)",
        f"- **Mode / Coverage:** `{summary['mode']}` (`{summary['coverage']}`) | **Layers:** {summary['layers_scanned']}/{summary['layers_total']}",
        f"- **HTTP Range Streamed:** {summary['network_mb_downloaded']:.2f} MB (zero shards saved) | **Elapsed:** {summary['elapsed_sec']:.2f}s",
        "",
    ]
    if summary["status"] != "ok":
        lines.append("## Notes")
        lines.append(f"- {summary.get('error') or 'Repository unavailable.'}")
        lines.append("")
        return "\n".join(lines) + "\n"

    nz = f"{summary['near_zero_pct']:.4f}%" if summary["near_zero_pct"] is not None else "n/a"
    pr = summary["pruning_estimate"]
    lines.extend(
        [
            "## Key Metrics",
            "",
            "| Metric | Value |",
            "|---|---|",
            f"| Exact Dead Neurons | {fmt_pct(summary['exact_dead_pct'])} |",
            f"| Effective Dead (incl. zero scales) | {fmt_pct(summary['effective_dead_pct'])} |",
            f"| Near-Zero (rms < 1e-4) | {nz} |",
            f"| Zero Elements (+0/-0) | {summary['zero_elem_pct']:.4f}% (-0 share: {summary['neg_zero_share_pct']:.1f}%) |",
            f"| Estimated Pruning Savings (ragged-128) | {_gib(pr['ragged_128_gib'])} |",
            f"| Estimated Pruning Savings (uniform-128) | {_gib(pr['uniform_128_gib'])} |",
            "",
        ]
    )
    info = summary.get("sampling")
    if info and not info["complete"]:
        span = info["dead_pct_range_95"]
        lines[-1:-1] = [
            f"| Read Share (sample) | {info['read_share_pct']:.3g}% |",
            "| Effective Dead, rough 95% range | "
            + (f"{span[0]:.2f}-{span[1]:.2f}% |" if span else "unknown |"),
        ]
    if summary.get("worst_layers"):
        lines.append("## Worst Sampled Layers")
        lines.append("")
        lines.append("| Layer | Dtype | Dead % | Eff. Dead % | Near-Zero % | Zero Elem % |")
        lines.append("|---|---|---:|---:|---:|---:|")
        for l in summary["worst_layers"]:
            lnz = f"{l['near_zero_pct']:.4f}%" if l.get("near_zero_pct") is not None else "n/a"
            lines.append(
                f"| L{int(l['layer']):02d} | {l['dtype']} | {fmt_pct(l['dead_neuron_pct'])} | "
                f"{fmt_pct(l['effective_dead_neuron_pct'])} | {lnz} | {float(l['zero_elem_pct'] or 0):.4f}% |"
            )
        lines.append("")
    if summary.get("honest_catches"):
        lines.append("## Honest Catches")
        lines.append("")
        for c in summary["honest_catches"]:
            lines.append(f"- {c}")
        lines.append("")
    return "\n".join(lines) + "\n"


def _format_health_stdout(rep: dict[str, Any], out_dir: Path) -> str:
    """Format a crisp, Polar-clean plain-text terminal summary for `weight-xray health`."""
    overall = str(rep.get("overall_status", "SKIP"))
    target = str(rep.get("target", "unknown"))
    status = str(rep.get("status", "ok"))
    fmt = str(rep.get("format", "unknown"))
    arch = str(rep.get("arch_family", "unknown"))
    mode = str(rep.get("mode", "quick"))
    net_mb = float(rep.get("network_mb_downloaded", 0.0))
    elapsed = float(rep.get("elapsed_sec", 0.0))

    lines: list[str] = [f"weight-xray health [{overall}] {target}"]
    if status != "ok":
        lines.append(f"  status:  {status} | format: {fmt} | {net_mb:.2f} MB in {elapsed:.2f}s")
        if rep.get("error"):
            lines.append(f"  note:    {rep['error']}")
        lines.append(f"  saved:   {out_dir / 'HEALTH_REPORT.md'}, {out_dir / 'health_summary.json'}")
        return "\n".join(lines)

    lines.append(f"  format:  {fmt} ({arch}) | mode: {mode} | {net_mb:.2f} MB in {elapsed:.2f}s")
    checks = rep.get("checks") or {}
    check_order = (
        "outliers",
        "moe_routers",
        "quant_corruption",
        "norm_gammas",
        "effective_rank",
        "aux_modules",
        "vram_fit",
    )
    for name in check_order:
        chk = checks.get(name) or {}
        st = str(chk.get("status", "SKIP"))
        reason = str(chk.get("reason", "")).strip()
        if len(reason) > 120:
            reason = reason[:117] + "..."
        lines.append(f"  [{st:4s}] {name:16s} {reason}")

    vf_m = (checks.get("vram_fit") or {}).get("metrics") or {}
    w_gib = vf_m.get("weight_gib")
    if vf_m.get("kv_estimated"):
        min_card = vf_m.get("min_card_128k_fp8_gb")
        kv_fp8 = ((vf_m.get("kv_cache_gib") or {}).get("fp8") or {}).get("128k", 0.0)
        ov = float(vf_m.get("runtime_overhead_gib", 0.0))
        if min_card is not None:
            cd = (vf_m.get("cards") or {}).get(f"{min_card}GB") or {}
            hr = cd.get("headroom_128k_fp8_gib")
            hr_txt = f" (headroom {hr:+.2f} GiB)" if hr is not None else ""
            fit_str = (
                f"{min_card}GB (weights {float(w_gib):.2f} GiB + 128K FP8 KV {float(kv_fp8):.2f} GiB "
                f"+ {ov:.2f} GiB overhead){hr_txt}"
            )
        else:
            need = float(w_gib or 0.0) + float(kv_fp8) + ov
            fit_str = (
                f"multi-GPU (>128GB; needs {need:.2f} GiB = {float(w_gib or 0.0):.2f} GiB weights "
                f"+ {float(kv_fp8):.2f} GiB 128K FP8 KV + {ov:.2f} GiB overhead)"
            )
    elif w_gib is not None and float(w_gib) > 0:
        fit_str = f"weights {float(w_gib):.2f} GiB (128K FP8 KV geometry unavailable)"
    else:
        fit_str = "unavailable"
    lines.append(f"  fit:     min card @ 128K FP8 KV: {fit_str}")
    lines.append(f"  saved:   {out_dir / 'HEALTH_REPORT.md'}, {out_dir / 'health_summary.json'}")
    return "\n".join(lines)


def _format_audit_stdout(summary: dict[str, Any], out_dir: Path, png_ok: bool) -> str:
    """Format a crisp, Polar-clean plain-text terminal summary for `weight-xray audit`."""
    status = str(summary.get("status", "ok"))
    target = str(summary.get("target", "unknown"))
    fmt = str(summary.get("format", "unknown"))
    wdt = str(summary.get("weight_dtype", "unknown"))
    arch = str(summary.get("arch_family", "unknown"))
    kind = str(summary.get("kind", "unknown"))
    mode = str(summary.get("mode", "quick"))
    cov = str(summary.get("coverage", "sampled"))
    l_scan = int(summary.get("layers_scanned", 0))
    l_tot = int(summary.get("layers_total", 0))
    net_mb = float(summary.get("network_mb_downloaded", 0.0))
    elapsed = float(summary.get("elapsed_sec", 0.0))

    dot_name = "dot_matrix.png" if png_ok else "dot_matrix.svg"
    saved_line = (
        f"  saved:   {out_dir / 'REPORT.md'}, {out_dir / 'summary.json'}, "
        f"{out_dir / dot_name}, {out_dir / 'report.html'}"
    )

    lines: list[str] = [f"weight-xray audit [{status.upper()}] {target}"]
    if status != "ok":
        lines.append(f"  status:  {status} | format: {fmt} | layers: {l_scan}/{l_tot}")
        if summary.get("error"):
            lines.append(f"  note:    {summary['error']}")
        lines.append(saved_line)
        return "\n".join(lines)

    nz_val = summary.get("near_zero_pct")
    nz_str = f"{float(nz_val):.4f}%" if nz_val is not None else "n/a"
    lines.append(
        f"  format:  {fmt} ({wdt}, {arch}/{kind}) | layers: {l_scan}/{l_tot} ({mode}/{cov}) | "
        f"{net_mb:.2f} MB in {elapsed:.2f}s"
    )
    lines.append(
        f"  metrics: exact dead {fmt_pct(summary.get('exact_dead_pct'))} | "
        f"eff. dead {fmt_pct(summary.get('effective_dead_pct'))} | "
        f"near-zero {nz_str} | zero-elem {float(summary.get('zero_elem_pct', 0.0)):.4f}% "
        f"(-0 share {float(summary.get('neg_zero_share_pct', 0.0)):.1f}%)"
    )

    worst = (summary.get("worst_layers") or [])[:5]
    if worst:
        lines.append(f"  worst layers (top {len(worst)}):")
        for lyr in worst:
            lnz = f"{float(lyr['near_zero_pct']):.2f}%" if lyr.get("near_zero_pct") is not None else "n/a"
            dead_s = f"{float(lyr['dead_neuron_pct']):6.2f}%" if lyr.get("dead_neuron_pct") is not None else "   n/a "
            eff_s = (
                f"{float(lyr['effective_dead_neuron_pct']):6.2f}%"
                if lyr.get("effective_dead_neuron_pct") is not None
                else "   n/a "
            )
            lines.append(
                f"    L{int(lyr['layer']):02d}  dead {dead_s} | "
                f"eff {eff_s} | "
                f"nz {lnz:>7s} | zero-elem {float(lyr.get('zero_elem_pct') or 0.0):6.2f}%"
            )

    pr = summary.get("pruning_estimate") or {}
    if pr.get("scope") == "not_measurable" or pr.get("ragged_128_gib") is None:
        lines.append(
            f"  prune:   ragged-128 {_gib(pr.get('ragged_128_gib'))} | "
            f"uniform-128 {_gib(pr.get('uniform_128_gib'))}"
        )
    else:
        scope_tag = "down_proj only, extrapolated" if pr.get("extrapolated") else "down_proj only, exact"
        lines.append(
            f"  prune:   ragged-128 {_gib(pr.get('ragged_128_gib'))} | "
            f"uniform-128 {_gib(pr.get('uniform_128_gib'))} ({scope_tag})"
        )

    catches = summary.get("honest_catches") or []
    if catches:
        top_catch = str(catches[0]).strip()
        if len(top_catch) > 140:
            top_catch = top_catch[:137] + "..."
        lines.append(f"  catch:   {top_catch}")

    lines.append(saved_line)
    return "\n".join(lines)


def _cmd_health(args: argparse.Namespace) -> int:
    fail_on = getattr(args, "fail_on", None)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    rep = run_health_suite(
        target=args.target,
        mode=args.mode,
        max_gb=args.max_gb,
        workers=args.workers,
        revision=args.revision,
    )
    (out_dir / "health_summary.json").write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
    (out_dir / "HEALTH_REPORT.md").write_text(render_health_markdown(rep), encoding="utf-8")

    if getattr(args, "quiet", False):
        chk_str = " ".join(
            f"{k}={v['status']}" for k, v in (rep.get("checks") or {}).items()
        )
        print(
            f"weight-xray health [{rep['overall_status']}] {args.target} -> {out_dir} "
            f"(status={rep['status']}, format={rep['format']}, {chk_str}, "
            f"net={rep['network_mb_downloaded']:.2f}MB, {rep['elapsed_sec']:.2f}s)"
        )
    else:
        print(_format_health_stdout(rep, out_dir))

    if fail_on is not None:
        if rep.get("status") != "ok":
            print(f"gate: ERROR (health status={rep.get('status')}: {rep.get('error') or 'unavailable'})")
            return EXIT_ERROR
        overall = str(rep.get("overall_status", "SKIP"))
        triggered = (fail_on == "fail" and overall == "FAIL") or (
            fail_on == "warn" and overall in ("WARN", "FAIL")
        )
        if triggered:
            print(f"gate: FAIL (overall_status={overall} triggered --fail-on {fail_on})")
            return EXIT_GATE_FAILED
        print(f"gate: PASS (overall_status={overall} passed --fail-on {fail_on})")
    return EXIT_OK


def _cmd_audit(args: argparse.Namespace) -> int:
    fail_on_dead = _validate_non_negative_threshold("--fail-on-dead", getattr(args, "fail_on_dead", None))
    fail_on_near_zero = _validate_non_negative_threshold(
        "--fail-on-near-zero", getattr(args, "fail_on_near_zero", None)
    )
    strict_measurable = bool(getattr(args, "strict_measurable", False))
    gate_requested = (
        fail_on_dead is not None or fail_on_near_zero is not None or strict_measurable
    )

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    status = "ok"
    error_msg: str | None = None
    try:
        rep = scan_target(
            target=args.target,
            mode=args.mode,
            dtype=args.dtype,
            rms_thresh=args.rms_thresh,
            max_gb=args.max_gb,
            workers=args.workers,
            revision=args.revision,
        )
    except GatedRepoError as exc:
        status = "gated"
        error_msg = exc.hint
        rep = {
            "tool_version": __version__,
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "target": str(args.target),
            "status": "gated",
            "source": "hf_http_range",
            "format": "gated",
            "arch_family": "unknown",
            "kind": "gated",
            "mode": args.mode,
            "coverage": "none",
            "layers_total": 0,
            "layers_scanned": 0,
            "summary": {},
            "unbiased": {},
            "savings": {},
            "per_layer": [],
            "honest_catches": [exc.hint],
            "network_mb_downloaded": 0.0,
            "elapsed_sec": 0.0,
        }
    except RepoNotFoundError as exc:
        status = "not_found"
        error_msg = exc.hint
        rep = {
            "tool_version": __version__,
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "target": str(args.target),
            "status": "not_found",
            "source": "hf_http_range",
            "format": "not_found",
            "arch_family": "unknown",
            "kind": "not_found",
            "mode": args.mode,
            "coverage": "none",
            "layers_total": 0,
            "layers_scanned": 0,
            "summary": {},
            "unbiased": {},
            "savings": {},
            "per_layer": [],
            "honest_catches": [exc.hint],
            "network_mb_downloaded": 0.0,
            "elapsed_sec": 0.0,
        }
    except BudgetExceededError as exc:
        status = "budget_exceeded"
        error_msg = str(exc)
        rep = {
            "tool_version": __version__,
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "target": str(args.target),
            "status": "budget_exceeded",
            "source": "hf_http_range",
            "format": "budget_exceeded",
            "arch_family": "unknown",
            "kind": "budget_exceeded",
            "mode": args.mode,
            "coverage": "none",
            "layers_total": 0,
            "layers_scanned": 0,
            "summary": {},
            "unbiased": {},
            "savings": {},
            "per_layer": [],
            "honest_catches": [str(exc)],
            "network_mb_downloaded": 0.0,
            "elapsed_sec": 0.0,
        }

    if status == "ok" and int(rep.get("layers_scanned", 0)) == 0:
        status = "no_layers_scanned"
        error_msg = (
            "No layers could be sampled within the byte budget or tensor layout. "
            "Try increasing --max-gb or inspect the model's tensor naming."
        )
    rep["status"] = status
    summary = _build_audit_summary(rep, status=status, error_msg=error_msg)

    (out_dir / "scan.json").write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    (out_dir / "REPORT.md").write_text(_render_audit_markdown(summary), encoding="utf-8")
    (out_dir / "report.html").write_text(render_html(rep), encoding="utf-8")
    (out_dir / "dot_matrix.svg").write_text(render_dot_matrix_svg(rep), encoding="utf-8")
    png_ok = render_dot_matrix_png(rep, out_dir / "dot_matrix.png")

    if getattr(args, "quiet", False):
        print(
            f"weight-xray audit [{status.upper()}] {args.target} -> {out_dir} "
            f"(format={summary['format']}, dead={fmt_pct(summary['effective_dead_pct'])}, "
            f"nz={summary['near_zero_pct'] if summary['near_zero_pct'] is not None else 'n/a'}, "
            f"png={'yes' if png_ok else 'no'})"
        )
    else:
        print(_format_audit_stdout(summary, out_dir, png_ok))

    if gate_requested:
        if status != "ok":
            print(f"gate: ERROR (audit status={status}: {error_msg or 'unavailable'})")
            return EXIT_ERROR
        _, passed, verdict = _evaluate_dead_policy_gate(
            exact_dead_pct=summary.get("exact_dead_pct"),
            effective_dead_pct=summary.get("effective_dead_pct"),
            near_zero_pct=summary.get("near_zero_pct"),
            dead_measurable=bool(summary.get("dead_neurons_measurable")),
            fail_on_dead=fail_on_dead,
            fail_on_near_zero=fail_on_near_zero,
            strict_measurable=strict_measurable,
        )
        print(verdict)
        return EXIT_OK if passed else EXIT_GATE_FAILED
    return EXIT_OK


def _cmd_diff(args: argparse.Namespace) -> int:
    max_dead_delta = _validate_non_negative_threshold(
        "--max-dead-delta", getattr(args, "max_dead_delta", 0.0)
    )
    assert max_dead_delta is not None
    fail_on = getattr(args, "fail_on", None)

    out_dir = Path(args.out) if args.out else None
    rep = diff_targets(
        base=args.base,
        candidate=args.candidate,
        mode=args.mode,
        max_gb=args.max_gb,
        workers=args.workers,
        skip_health=bool(args.skip_health),
        rms_thresh=args.rms_thresh,
        dtype=args.dtype,
        base_revision=args.base_revision,
        candidate_revision=args.candidate_revision,
    )

    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "diff_summary.json").write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
        (out_dir / "DIFF_REPORT.md").write_text(render_diff_markdown(rep), encoding="utf-8")

    status = str(rep.get("status", "ok"))
    if getattr(args, "quiet", False):
        m = rep.get("metrics") or {}
        eff_d = (m.get("effective_dead_pct") or {}).get("delta")
        nz_d = (m.get("near_zero_pct") or {}).get("delta")
        both_m = bool(m.get("dead_neurons_measurable"))
        eff_s = f"{float(eff_d):+.4f}pp" if eff_d is not None else (NOT_MEASURABLE if not both_m else "n/a")
        nz_s = f"{float(nz_d):+.4f}pp" if nz_d is not None else "n/a"
        h_tr = (rep.get("health") or {}).get("overall_transition") or "skipped"
        net_mb = float((rep.get("network") or {}).get("total_mb", 0.0))
        print(
            f"weight-xray diff [{status.upper()}] {args.base} -> {args.candidate} "
            f"(eff_dead_delta={eff_s}, nz_delta={nz_s}, health={h_tr}, net={net_mb:.2f}MB)"
        )
    else:
        print(format_diff_terminal(rep, out_dir=out_dir))

    if status != "ok":
        if fail_on is not None:
            print(f"gate: ERROR (diff status={status}: {rep.get('error') or 'unavailable'})")
        return EXIT_ERROR

    if fail_on == "regression":
        passed, reasons = evaluate_diff_regression(rep, max_dead_delta=max_dead_delta)
        if not passed:
            print(f"gate: FAIL ({'; '.join(reasons)})")
            return EXIT_GATE_FAILED
        print(f"gate: PASS (no health regressions; dead/near-zero deltas <= {max_dead_delta:.4f} pp)")
    return EXIT_OK


def _cmd_doctor(_args: argparse.Namespace) -> int:
    def _has_mod(name: str) -> str:
        try:
            mod = __import__(name)
            return f"ok ({getattr(mod, '__version__', 'installed')})"
        except ImportError:
            return "missing (optional)"

    checks = [
        ("weight-xray", __version__),
        ("python", platform.python_version()),
        ("numpy", _has_mod("numpy")),
        ("pillow (PNG cards)", _has_mod("PIL")),
        ("safetensors (opt)", _has_mod("safetensors")),
        ("torch (opt)", _has_mod("torch")),
        ("HF_TOKEN configured", "yes (value hidden)" if has_hf_token() else "no (public repos only)"),
        ("formats supported", "safetensors (BF16/F16/F32/FP8/MXFP4/NVFP4), GGUF v2/v3, EXL3, native FITQ (.fitq)"),
    ]
    print("weight-xray doctor")
    for k, v in checks:
        print(f"  {k:22s}: {v}")
    if _has_mod("PIL").startswith("missing"):
        print("  hint                  : Install PNG rendering with `uv run --with pillow weight-xray audit ...`")
    return 0


def _cmd_scan(args: argparse.Namespace) -> int:
    fail_on_dead = _validate_non_negative_threshold("--fail-on-dead", getattr(args, "fail_on_dead", None))
    fail_on_near_zero = _validate_non_negative_threshold(
        "--fail-on-near-zero", getattr(args, "fail_on_near_zero", None)
    )
    strict_measurable = bool(getattr(args, "strict_measurable", False))

    rep = scan_target(
        target=args.target,
        mode=args.mode,
        dtype=args.dtype,
        rms_thresh=args.rms_thresh,
        max_gb=args.max_gb,
        workers=args.workers,
        revision=args.revision,
    )
    print(format_terminal_report(rep))
    if args.json:
        p = Path(args.json)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
        print(f"Wrote JSON: {p}")
    if args.html:
        p = Path(args.html)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(render_html(rep), encoding="utf-8")
        print(f"Wrote HTML: {p}")
    if args.svg:
        p = Path(args.svg)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(render_svg(rep), encoding="utf-8")
        print(f"Wrote SVG:  {p}")
    if args.dot_matrix:
        p = Path(args.dot_matrix)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(render_dot_matrix_svg(rep), encoding="utf-8")
        print(f"Wrote DOT:  {p}")

    gate_req = (
        fail_on_dead is not None
        or fail_on_near_zero is not None
        or strict_measurable
    )
    if int(rep.get("layers_scanned", 0) or 0) == 0:
        msg = "No layers were scanned within the byte budget or tensor layout (layers_scanned=0)."
        if gate_req:
            print(f"gate: ERROR ({msg})")
        else:
            print(f"error: {msg}", file=sys.stderr)
        return EXIT_ERROR

    u = rep.get("unbiased") or {}
    exact_d = _round_or_none(u.get("dead_neuron_pct"))
    eff_d = _round_or_none(u.get("effective_dead_neuron_pct"))
    nz_d = _round_or_none(u.get("near_zero_rms_pct"))
    dead_m = bool(rep.get("dead_neurons_measurable", True)) and exact_d is not None and eff_d is not None
    gate_req, passed, verdict = _evaluate_dead_policy_gate(
        exact_dead_pct=exact_d,
        effective_dead_pct=eff_d,
        near_zero_pct=nz_d,
        dead_measurable=dead_m,
        fail_on_dead=fail_on_dead,
        fail_on_near_zero=fail_on_near_zero,
        strict_measurable=strict_measurable,
    )
    if gate_req:
        print(verdict)
        return EXIT_OK if passed else EXIT_GATE_FAILED
    return EXIT_OK


def _cmd_prune(args: argparse.Namespace) -> int:
    receipt = prune_model(
        local_dir=args.local_model_dir,
        out_dir=args.out,
        mode=args.mode,
        rms_thresh=args.rms_thresh,
        layout=args.layout,
        align=args.align,
        allow_reblock=args.allow_reblock,
        dry_run=args.dry_run,
        skip_paired_check=args.skip_paired_check,
        target_format=args.target_format,
        max_shard_gb=args.max_shard_gb,
        prune_shared=args.prune_shared,
        report_path=args.report,
    )
    tag = "DRY-RUN" if receipt["dry_run"] else "WRITTEN"
    print(
        f"weight-xray prune [{tag}] layout={receipt['layout']} align={receipt['align']} "
        f"mode={receipt['mode']} target_format={receipt['format_alignment']['target_format']} "
        f"global_uniform_width={receipt['global_uniform_width']}"
    )
    print(f"  Uniform saved:   {receipt['uniform_saved_gib']:.6f} GiB")
    print(f"  Per-layer saved: {receipt['per_layer_saved_gib']:.6f} GiB")
    print(f"  Ragged saved:    {receipt['ragged_saved_gib']:.6f} GiB (gap: {receipt['uniform_vs_ragged_gap_pct']:.2f}%)")
    for l in receipt["layers"]:
        print(
            f"  L{int(l['layer']):02d}: orig={l['orig_width']} alive={l['alive_min']}-{l['alive_max']} "
            f"uniform={l['uniform_width']} global_uniform={l['global_uniform_width']} "
            f"ragged_mean={l['ragged_mean_width']}"
        )
    if not receipt["dry_run"]:
        print(
            f"  Output dir:      {receipt['out_dir']} "
            f"({receipt['shard_count']} shards, {len(receipt['files_written'])} files)"
        )
    return 0


def _cmd_verify(args: argparse.Namespace) -> int:
    res = verify_pruned_model(
        orig_dir=args.orig_dir,
        pruned_dir=args.pruned_dir,
        samples=args.samples,
        seed=args.seed,
        json_path=args.json,
        full_logits=args.full_logits,
    )
    status = "PASS" if res["passed"] else "FAIL"
    sc = res.get("structure_check") or {}
    sc_tag = "PASS" if sc.get("passed") else "FAIL"
    print(
        f"weight-xray verify [{status}] layout={res['layout']} samples={res['samples_checked']} "
        f"structure={sc_tag} ({sc.get('shards_checked', 0)} shards, {sc.get('tensors_indexed', 0)} tensors)"
    )
    print(
        f"  max_abs_err={res['max_abs_err']:.3e}  rel_l2={res['max_rel_l2']:.3e}  "
        f"min_cos={res['min_cosine_sim']:.9f}  max_kl_proxy={res['max_abs_kl_proxy']:.3e}"
    )
    if sc.get("errors"):
        for err in sc["errors"][:5]:
            print(f"  structure_error: {err}")
    return 0 if res["passed"] else 1


def _cmd_report(args: argparse.Namespace) -> int:
    rep = json.loads(Path(args.scan_json).read_text(encoding="utf-8"))
    if args.html:
        p = Path(args.html)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(render_html(rep), encoding="utf-8")
        print(f"Wrote HTML: {p}")
    if args.svg:
        p = Path(args.svg)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(render_svg(rep), encoding="utf-8")
        print(f"Wrote SVG:  {p}")
    if args.dot_matrix:
        p = Path(args.dot_matrix)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(render_dot_matrix_svg(rep), encoding="utf-8")
        print(f"Wrote DOT:  {p}")
    if not args.html and not args.svg and not args.dot_matrix:
        print(format_terminal_report(rep))
    return 0


def _cmd_fitq(args: argparse.Namespace) -> int:
    rep = audit_fitq(
        args.target,
        verify_payload=not bool(args.no_verify_payload),
        strict_unknown=bool(args.strict_unknown),
    )
    out_dir = Path(args.out) if args.out else None
    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "fitq_summary.json").write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
        (out_dir / "FITQ_REPORT.md").write_text(render_fitq_markdown(rep), encoding="utf-8")
    if args.json:
        jp = Path(args.json)
        jp.parent.mkdir(parents=True, exist_ok=True)
        jp.write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")

    if getattr(args, "quiet", False):
        hdr = rep["header"]
        summ = rep["summary"]
        spark = rep.get("spark_2x_uma") or {}
        print(
            f"weight-xray fitq [OK] {args.target} "
            f"(v{hdr['container_version']}, tensors={summ['tensor_count']}, "
            f"layers={summ['layer_count']}, bpw={summ['overall_bpw']:.4f}, "
            f"bytes={summ['file_bytes']}, spark2x_128k_fp8={spark.get('fits_128k_fp8')})"
        )
    else:
        print(format_fitq_terminal(rep, out_dir=out_dir))
    return EXIT_OK


def _cmd_ui(args: argparse.Namespace) -> int:
    run_ui(host=args.host, port=args.port, open_browser=not args.no_open)
    return 0


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="weight-xray",
        description="Forensic dead-weight scanner, lossless pruner, and parity verifier for open-weight LLMs (Aktor Lab).",
        epilog=(
            "Examples:\n"
            "  weight-xray doctor\n"
            "  weight-xray health mistralai/Mixtral-8x7B-v0.1 --out ./health-out --mode quick --max-gb 0.5 --fail-on fail\n"
            "  weight-xray audit mistralai/Mistral-7B-Instruct-v0.3 --out ./audit-out --fail-on-dead 1.0\n"
            "  weight-xray diff ./base ./candidate --out ./diff-out --fail-on regression\n"
            "  weight-xray fitq ./model.fitq --out ./fitq-out\n"
            "  weight-xray scan ./model.gguf --mode quick\n"
            "  weight-xray prune ./model --out ./model-pruned --layout uniform --target-format nvfp4 --align 16 --dry-run\n"
            "  weight-xray verify ./model ./model-pruned --samples 32\n"
            "  weight-xray ui --port 8765"
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument("--version", action="version", version=f"weight-xray {__version__}")
    sub = ap.add_subparsers(dest="command", required=True)

    sp_health = sub.add_parser(
        "health",
        help="7-scan deterministic forensic health suite emitting health_summary.json & HEALTH_REPORT.md",
    )
    sp_health.add_argument("target", help="HF repo ID (org/name), local directory, .safetensors, or .gguf")
    sp_health.add_argument("--out", required=True, help="Output directory for health_summary.json & HEALTH_REPORT.md")
    sp_health.add_argument("--mode", choices=("quick", "deep", "exhaustive"), default="quick")
    sp_health.add_argument("--max-gb", type=float, default=0.5)
    sp_health.add_argument("--workers", type=int, default=8)
    sp_health.add_argument("--revision", default="main", help="HF repo branch/tag")
    sp_health.add_argument("-q", "--quiet", action="store_true", help="Compact 1-line stdout summary for scripts/CI")
    sp_health.add_argument(
        "--fail-on",
        choices=("fail", "warn"),
        default=None,
        help="CI exit code gate: exit 2 on FAIL (--fail-on fail) or WARN/FAIL (--fail-on warn)",
    )
    sp_health.set_defaults(func=_cmd_health)

    sp_audit = sub.add_parser("audit", help="1-command audit emitting summary.json, REPORT.md, report.html, dot_matrix.svg/.png")
    sp_audit.add_argument("target", help="HF repo ID (org/name), local directory, .safetensors, or .gguf")
    sp_audit.add_argument("--out", required=True, help="Output directory for audit artifacts")
    sp_audit.add_argument("--mode", choices=("quick", "deep", "exhaustive"), default="quick")
    sp_audit.add_argument("--dtype", choices=("auto", "bf16", "f16", "f32", "fp8", "mxfp4", "nvfp4"), default="auto")
    sp_audit.add_argument("--rms-thresh", type=float, default=1e-4)
    sp_audit.add_argument("--max-gb", type=float, default=0.5)
    sp_audit.add_argument("--workers", type=int, default=8)
    sp_audit.add_argument("--revision", default="main", help="HF repo branch/tag (e.g. EXL3 quant branches)")
    sp_audit.add_argument("-q", "--quiet", action="store_true", help="Compact 1-line stdout summary for scripts/CI")
    sp_audit.add_argument(
        "--fail-on-dead",
        type=float,
        default=None,
        help="CI exit code gate: exit 2 if exact or effective dead neuron %% exceeds threshold",
    )
    sp_audit.add_argument(
        "--fail-on-near-zero",
        type=float,
        default=None,
        help="CI exit code gate: exit 2 if near-zero (rms < thresh) %% exceeds threshold",
    )
    sp_audit.add_argument(
        "--strict-measurable",
        action="store_true",
        help="CI exit code gate: exit 2 if dead neurons are NOT_MEASURABLE (e.g. EXL3/FITQ)",
    )
    sp_audit.set_defaults(func=_cmd_audit)

    sp_diff = sub.add_parser(
        "diff",
        help="Compare base vs candidate models (HF HTTP Range or local) under a shared byte budget",
    )
    sp_diff.add_argument("base", help="Base HF repo ID (org/name) or local checkpoint path")
    sp_diff.add_argument("candidate", help="Candidate HF repo ID (org/name) or local checkpoint path")
    sp_diff.add_argument("--out", default=None, help="Optional output directory for diff_summary.json & DIFF_REPORT.md")
    sp_diff.add_argument("--mode", choices=("quick", "deep"), default="quick")
    sp_diff.add_argument("--dtype", choices=("auto", "bf16", "f16", "f32", "fp8", "mxfp4", "nvfp4"), default="auto")
    sp_diff.add_argument("--rms-thresh", type=float, default=1e-4)
    sp_diff.add_argument(
        "--max-gb",
        type=float,
        default=0.5,
        help="Shared network byte budget in GiB across both base and candidate (default: 0.5)",
    )
    sp_diff.add_argument("--workers", type=int, default=8)
    sp_diff.add_argument("--base-revision", default="main", help="HF branch/tag for base repo")
    sp_diff.add_argument("--candidate-revision", default="main", help="HF branch/tag for candidate repo")
    sp_diff.add_argument("-q", "--quiet", action="store_true", help="Compact 1-line stdout summary for scripts/CI")
    sp_diff.add_argument(
        "--skip-health",
        action="store_true",
        help="Skip 7-scan health suite for faster dead-weight + header-only VRAM diff",
    )
    sp_diff.add_argument(
        "--fail-on",
        choices=("regression",),
        default=None,
        help="CI exit code gate: exit 2 on health status regression or dead/near-zero delta > --max-dead-delta",
    )
    sp_diff.add_argument(
        "--max-dead-delta",
        type=float,
        default=0.0,
        help="Allowed dead/near-zero percentage-point increase before --fail-on regression triggers (default: 0.0)",
    )
    sp_diff.set_defaults(func=_cmd_diff)

    sp_fitq = sub.add_parser(
        "fitq",
        help="Native CPU-only .fitq file/folder audit (header, layer BPW, bit budget, size breakdown, 2x Spark UMA fit)",
    )
    sp_fitq.add_argument("target", help="Local .fitq file or model folder containing a single *.fitq file")
    sp_fitq.add_argument("--out", default=None, help="Optional output directory for fitq_summary.json & FITQ_REPORT.md")
    sp_fitq.add_argument("--json", default=None, help="Optional path to write full FITQ audit JSON")
    sp_fitq.add_argument(
        "--no-verify-payload",
        action="store_true",
        help="Skip full payload gap/sha256 streaming check (header/signature/layout still fail-closed)",
    )
    sp_fitq.add_argument(
        "--strict-unknown",
        action="store_true",
        help="Fail closed if any tensor record uses an unknown FITQ kind, code type, or dtype",
    )
    sp_fitq.add_argument("-q", "--quiet", action="store_true", help="Compact 1-line stdout summary for scripts/CI")
    sp_fitq.set_defaults(func=_cmd_fitq)

    sp_doc = sub.add_parser("doctor", help="Check Python, optional Pillow/torch/safetensors, and HF_TOKEN presence")
    sp_doc.set_defaults(func=_cmd_doctor)

    sp_scan = sub.add_parser("scan", help="Scan a Hugging Face repo ID or local model path")
    sp_scan.add_argument("target", help="HF repo ID (org/name), local directory, .safetensors, or .gguf")
    sp_scan.add_argument("--mode", choices=("quick", "deep", "exhaustive"), default="quick")
    sp_scan.add_argument("--dtype", choices=("auto", "bf16", "f16", "f32", "fp8", "mxfp4", "nvfp4"), default="auto")
    sp_scan.add_argument("--rms-thresh", type=float, default=1e-4)
    sp_scan.add_argument("--max-gb", type=float, default=2.0)
    sp_scan.add_argument("--workers", type=int, default=8)
    sp_scan.add_argument("--revision", default="main", help="HF repo branch/tag")
    sp_scan.add_argument("--json", help="Write JSON report to path")
    sp_scan.add_argument("--html", help="Write Polar Studio Light HTML report to path")
    sp_scan.add_argument("--svg", help="Write Polar Studio Light SVG summary card to path")
    sp_scan.add_argument("--dot-matrix", help="Write Polar Studio Light 2D dot-matrix SVG to path")
    sp_scan.add_argument(
        "--fail-on-dead",
        type=float,
        default=None,
        help="CI exit code gate: exit 2 if exact or effective dead neuron %% exceeds threshold",
    )
    sp_scan.add_argument(
        "--fail-on-near-zero",
        type=float,
        default=None,
        help="CI exit code gate: exit 2 if near-zero (rms < thresh) %% exceeds threshold",
    )
    sp_scan.add_argument(
        "--strict-measurable",
        action="store_true",
        help="CI exit code gate: exit 2 if dead neurons are NOT_MEASURABLE (e.g. EXL3/FITQ)",
    )
    sp_scan.set_defaults(func=_cmd_scan)

    sp_prune = sub.add_parser("prune", help="Prune dead or near-zero neurons from a local safetensors model")
    sp_prune.add_argument("local_model_dir", help="Local model directory containing .safetensors")
    sp_prune.add_argument("--out", required=True, help="Output directory for pruned checkpoint")
    sp_prune.add_argument("--mode", choices=("exact", "near-zero"), default="exact")
    sp_prune.add_argument("--rms-thresh", type=float, default=1e-4)
    sp_prune.add_argument("--layout", choices=("uniform", "per-layer", "ragged"), default="uniform")
    sp_prune.add_argument("--align", type=int, default=128)
    sp_prune.add_argument(
        "--max-shard-gb",
        type=float,
        default=5.0,
        help="Maximum safetensors shard size in GiB for streaming multi-shard output (default: 5.0)",
    )
    sp_prune.add_argument(
        "--prune-shared",
        action="store_true",
        help="Opt-in: also prune dead neurons in MoE shared_expert layers",
    )
    sp_prune.add_argument(
        "--target-format",
        choices=("auto", *sorted(FORMAT_ALIGNMENT_SPECS.keys())),
        default="safetensors",
        help="Validate width alignment for downstream quantization format (prune-before-quantize)",
    )
    sp_prune.add_argument("--allow-reblock", action="store_true", help="Allow packed MXFP4/NVFP4 re-blocking")
    sp_prune.add_argument("--skip-paired-check", action="store_true", help="Allow near-zero pruning without paired up_proj/w1")
    sp_prune.add_argument("--dry-run", action="store_true", help="Report savings without writing files")
    sp_prune.add_argument("--report", help="Write prune receipt JSON to path")
    sp_prune.set_defaults(func=_cmd_prune)

    sp_verify = sub.add_parser("verify", help="Verify numerical parity and structure between original and pruned models")
    sp_verify.add_argument("orig_dir", help="Original model directory")
    sp_verify.add_argument("pruned_dir", help="Pruned model directory")
    sp_verify.add_argument("--samples", type=int, default=32)
    sp_verify.add_argument("--seed", type=int, default=0)
    sp_verify.add_argument(
        "--full-logits",
        action="store_true",
        help="Optional: compare full CausalLM logits on CPU (requires torch and transformers)",
    )
    sp_verify.add_argument("--json", help="Write verification JSON to path")
    sp_verify.set_defaults(func=_cmd_verify)

    sp_rep = sub.add_parser("report", help="Generate HTML/SVG/dot-matrix reports from an existing scan JSON")
    sp_rep.add_argument("scan_json", help="Path to scan JSON file")
    sp_rep.add_argument("--html", help="Output HTML path")
    sp_rep.add_argument("--svg", help="Output SVG path")
    sp_rep.add_argument("--dot-matrix", help="Output 2D dot-matrix SVG path")
    sp_rep.set_defaults(func=_cmd_report)

    sp_ui = sub.add_parser("ui", help="Launch localhost Polar Studio Light Web UI")
    sp_ui.add_argument("--host", default="127.0.0.1")
    sp_ui.add_argument("--port", type=int, default=8765)
    sp_ui.add_argument("--no-open", action="store_true")
    sp_ui.set_defaults(func=_cmd_ui)

    return ap


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.func(args))
    except Exception as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
