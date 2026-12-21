"""
Zero-friction CLI entry point for weight-xray.

Subcommands:
  - scan    Scan a Hugging Face repo ID (HTTP Range), local safetensors dir/file, or .gguf
  - prune   Lossless / near-lossless neuron compaction (uniform or ragged)
  - verify  Deterministic forward-pass parity check (Gaussian + heavy-tailed Laplace)
  - report  Render Polar Studio HTML report and/or SVG card from a scan JSON
  - ui      Launch localhost Polar Studio Light Web UI (zero Node/npm)
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

from . import __version__
from .pruner import prune_model
from .render import format_terminal_report, render_html, render_svg
from .scanner import scan_target
from .verifier import verify_pruned_model
from .web_ui import run_ui


def _cmd_scan(args: argparse.Namespace) -> int:
    rep = scan_target(
        target=args.target,
        mode=args.mode,
        dtype=args.dtype,
        rms_thresh=args.rms_thresh,
        max_gb=args.max_gb,
        workers=args.workers,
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
    return 0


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
        report_path=args.report,
    )
    tag = "DRY-RUN" if receipt["dry_run"] else "WRITTEN"
    print(f"weight-xray prune [{tag}] layout={receipt['layout']} align={receipt['align']} mode={receipt['mode']}")
    print(f"  Uniform saved: {receipt['uniform_saved_gib']:.6f} GiB")
    print(f"  Ragged saved:  {receipt['ragged_saved_gib']:.6f} GiB (gap: {receipt['uniform_vs_ragged_gap_pct']:.2f}%)")
    for l in receipt["layers"]:
        print(
            f"  L{int(l['layer']):02d}: orig={l['orig_width']} alive={l['alive_min']}-{l['alive_max']} "
            f"uniform={l['uniform_width']} ragged_mean={l['ragged_mean_width']}"
        )
    if not receipt["dry_run"]:
        print(f"  Output dir:    {receipt['out_dir']} ({len(receipt['files_written'])} files)")
    return 0


def _cmd_verify(args: argparse.Namespace) -> int:
    res = verify_pruned_model(
        orig_dir=args.orig_dir,
        pruned_dir=args.pruned_dir,
        samples=args.samples,
        seed=args.seed,
        json_path=args.json,
    )
    status = "PASS" if res["passed"] else "FAIL"
    print(f"weight-xray verify [{status}] layout={res['layout']} samples={res['samples_checked']}")
    print(
        f"  max_abs_err={res['max_abs_err']:.3e}  rel_l2={res['max_rel_l2']:.3e}  "
        f"min_cos={res['min_cosine_sim']:.9f}  max_kl_proxy={res['max_abs_kl_proxy']:.3e}"
    )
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
    if not args.html and not args.svg:
        print(format_terminal_report(rep))
    return 0


def _cmd_ui(args: argparse.Namespace) -> int:
    run_ui(host=args.host, port=args.port, open_browser=not args.no_open)
    return 0


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="weight-xray",
        description="Forensic dead-weight scanner, lossless pruner, and parity verifier for open-weight LLMs (Aktor Lab).",
        epilog=(
            "Examples:\n"
            "  weight-xray scan nvidia/Nemotron-Labs-Cascade-3-30B-A3B --mode quick --max-gb 0.3\n"
            "  weight-xray prune ./model --out ./model-pruned --layout uniform --dry-run\n"
            "  weight-xray verify ./model ./model-pruned --samples 32\n"
            "  weight-xray ui --port 8765"
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument("--version", action="version", version=f"weight-xray {__version__}")
    sub = ap.add_subparsers(dest="command", required=True)

    sp_scan = sub.add_parser("scan", help="Scan a Hugging Face repo ID or local model path")
    sp_scan.add_argument("target", help="HF repo ID (org/name), local directory, .safetensors, or .gguf")
    sp_scan.add_argument("--mode", choices=("quick", "deep", "exhaustive"), default="quick")
    sp_scan.add_argument("--dtype", choices=("auto", "bf16", "f16", "f32", "fp8", "mxfp4", "nvfp4"), default="auto")
    sp_scan.add_argument("--rms-thresh", type=float, default=1e-4)
    sp_scan.add_argument("--max-gb", type=float, default=2.0)
    sp_scan.add_argument("--workers", type=int, default=8)
    sp_scan.add_argument("--json", help="Write JSON report to path")
    sp_scan.add_argument("--html", help="Write Polar Studio Light HTML report to path")
    sp_scan.add_argument("--svg", help="Write Polar Studio Light SVG summary card to path")
    sp_scan.set_defaults(func=_cmd_scan)

    sp_prune = sub.add_parser("prune", help="Prune dead or near-zero neurons from a local safetensors model")
    sp_prune.add_argument("local_model_dir", help="Local model directory containing .safetensors")
    sp_prune.add_argument("--out", required=True, help="Output directory for pruned checkpoint")
    sp_prune.add_argument("--mode", choices=("exact", "near-zero"), default="exact")
    sp_prune.add_argument("--rms-thresh", type=float, default=1e-4)
    sp_prune.add_argument("--layout", choices=("uniform", "ragged"), default="uniform")
    sp_prune.add_argument("--align", type=int, default=128)
    sp_prune.add_argument("--allow-reblock", action="store_true", help="Allow packed MXFP4/NVFP4 re-blocking")
    sp_prune.add_argument("--skip-paired-check", action="store_true", help="Allow near-zero pruning without paired up_proj/w1")
    sp_prune.add_argument("--dry-run", action="store_true", help="Report savings without writing files")
    sp_prune.add_argument("--report", help="Write prune receipt JSON to path")
    sp_prune.set_defaults(func=_cmd_prune)

    sp_verify = sub.add_parser("verify", help="Verify numerical parity between original and pruned models")
    sp_verify.add_argument("orig_dir", help="Original model directory")
    sp_verify.add_argument("pruned_dir", help="Pruned model directory")
    sp_verify.add_argument("--samples", type=int, default=32)
    sp_verify.add_argument("--seed", type=int, default=0)
    sp_verify.add_argument("--json", help="Write verification JSON to path")
    sp_verify.set_defaults(func=_cmd_verify)

    sp_rep = sub.add_parser("report", help="Generate HTML/SVG reports from an existing scan JSON")
    sp_rep.add_argument("scan_json", help="Path to scan JSON file")
    sp_rep.add_argument("--html", help="Output HTML path")
    sp_rep.add_argument("--svg", help="Output SVG path")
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
