---
name: weight-xray
description: Forensic dead-weight scanner, format-aware lossless pruner, and parity verifier for open-weight LLMs (CPU-only, zero full shard downloads). Use when auditing safetensors, GGUF, EXL3, or FITQ models or quants in 1-2 tool calls.
---

# weight-xray v0.2

Equal co-authors: Lasse (`Maxrio9`) and Niklas Lenz (`Nipale-ai`), Aktor Lab.

## Quick Start (1-2 Tool Calls)

1. Check environment once:
   ```bash
   CUDA_VISIBLE_DEVICES="" weight-xray doctor
   ```
2. Run a 1-command audit (works on Hugging Face repo IDs, local safetensors dirs, GGUF single/split files, EXL3, and FITQ):
   ```bash
   CUDA_VISIBLE_DEVICES="" uv run --with pillow weight-xray audit <org/repo_or_path> --out <out_dir> --mode quick --max-gb 0.5
   ```
   Outputs in `<out_dir>`:
   - `summary.json` (read this first: `status`, `format`, `weight_dtype`, `exact_dead_pct`, `effective_dead_pct`, `near_zero_pct`, `worst_layers`, `pruning_estimate`)
   - `REPORT.md` (plain-English summary)
   - `report.html` (Polar Studio interactive view)
   - `dot_matrix.svg` (+ `dot_matrix.png` when Pillow is available)

Gated repos never crash batch runs: they write `status: "gated"` cleanly to `summary.json`.

## Prune-Before-Quantize Alignment Guide

Always prune source `BF16` / `F16` / `F32` weights BEFORE quantizing, and pass `--target-format`:

| Target Format | Alignment Guard | Command Flag |
|---|---|---|
| `NVFP4` | 16-element blocks | `--target-format nvfp4 --align 16` |
| `MXFP4` | 32-element UE8M0 blocks | `--target-format mxfp4 --align 32` |
| `GGUF` (`Q8_0`/`Q4_0`/`IQ4_NL`) | 32-element blocks | `--target-format gguf-q8_0 --align 32` |
| `GGUF` (`Q4_K`/`Q6_K`/`IQ4_XS`) | 256-element superblocks | `--target-format gguf-q4_k --align 256` |
| `EXL3` / `FITQ` | 16x16 / H128 tiles | `--target-format exl3 --align 128` |

Dry-run first, then prune and verify:
```bash
weight-xray prune <local_model_dir> --out <pruned_dir> --mode exact --layout ragged --target-format nvfp4 --align 16 --dry-run
weight-xray prune <local_model_dir> --out <pruned_dir> --mode exact --layout ragged --target-format nvfp4 --align 16
weight-xray verify <local_model_dir> <pruned_dir> --samples 32 --json verify.json
```

## Hard Rules

- Always run CPU-only (`CUDA_VISIBLE_DEVICES=""`).
- Never guess tensor names; let `weight-xray audit` auto-detect Dense, MoE 2D, MoE 3D, GGUF (single/split), EXL3, and FITQ.
- Always check both `+0.0` and `-0.0` magnitude bits (never `== 0x00`).
- Do not confuse 4-bit quantization zero nibbles with dead neuron columns.
- Always verify pruned checkpoints with `weight-xray verify` (`min_cosine_sim >= 0.999999`, `max_rel_l2 <= 1e-5`).
