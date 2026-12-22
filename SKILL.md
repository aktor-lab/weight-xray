---
name: weight-xray
description: Deterministic 7-scan forensic health suite, dead-weight scanner, format-aware lossless pruner, and parity verifier for open-weight LLMs (CPU-only, zero full shard downloads). Use when auditing or health-checking safetensors, GGUF, EXL3, or FITQ models in 1-2 tool calls.
---

# weight-xray v0.3

Equal co-authors: Lasse (`Maxrio9`) and Niklas Lenz (`Nipale-ai`), Aktor Lab.

## Quick Start (1-2 Tool Calls)

1. Check environment once:
   ```bash
   CUDA_VISIBLE_DEVICES="" weight-xray doctor
   ```
2. Run the 7-scan deterministic forensic health suite (HF repo IDs, local safetensors dirs, GGUF single/split, EXL3, FITQ):
   ```bash
   CUDA_VISIBLE_DEVICES="" weight-xray health <org/repo_or_path> --out <out_dir> --mode quick --max-gb 0.5
   ```
   Outputs in `<out_dir>`:
   - `health_summary.json` (read this first: `status`, `overall_status`, `flags`, `format`, `arch_family`, `network_mb_downloaded`, and `checks.{outliers,moe_routers,quant_corruption,norm_gammas,effective_rank,aux_modules,vram_fit}` each with `status: PASS|WARN|FAIL|SKIP`, `metrics`, `worst_layers`, `reason`)
   - `HEALTH_REPORT.md` (plain-English 7-check summary + VRAM & 128K context card-fit matrix across 16/24/32/48/96/128 GB)

   The 7 deterministic checks:
   - `outliers`: per-channel `max(|w|)/median(rms)` spike ratio & excess kurtosis on sampled projections
   - `moe_routers`: row L2 norm skew, starved experts, and max pairwise cosine collinearity (`SKIP` on dense)
   - `quant_corruption`: `NaN`/`Inf`, subnormal floods, saturated FP8/FP4/F16 blocks, and low-bit sensitive headers (`lm_head`, `embed_tokens`, `norm`, `router`)
   - `norm_gammas`: 1D RMSNorm/LayerNorm gamma explosions (`>50`), dead/negative gammas (Gemma/zero-centered `1+w` aware)
   - `effective_rank`: pure-NumPy randomized SVD stable rank & 99%-energy rank ratio
   - `aux_modules`: bundled MTP/drafter & vision/`mmproj` health (`SKIP` when absent)
   - `vram_fit`: header-only (`<2 MB`) exact weight GiB, 8K/32K/128K KV cache (`BF16` & `FP8`, GQA/MLA/hybrid/sliding-window aware), and 16-128 GB card fit

3. Run a 1-command dead-neuron audit (dead neurons, near-zero `relu2`, pruning estimates, dot-matrix card):
   ```bash
   CUDA_VISIBLE_DEVICES="" uv run --with pillow weight-xray audit <org/repo_or_path> --out <out_dir> --mode quick --max-gb 0.5
   ```
   Outputs in `<out_dir>`:
   - `summary.json` (`status`, `format`, `weight_dtype`, `exact_dead_pct`, `effective_dead_pct`, `near_zero_pct`, `worst_layers`, `pruning_estimate`)
   - `REPORT.md`, `report.html`, `dot_matrix.svg` (+ `dot_matrix.png` when Pillow is available)

Gated repos never crash batch runs: both `health` and `audit` write `status: "gated"` cleanly and exit `0`.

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
- Never guess tensor names; let `weight-xray health` and `weight-xray audit` auto-detect Dense, MoE 2D, MoE 3D, GGUF (single/split + `mmproj`), EXL3, and FITQ.
- Always check both `+0.0` and `-0.0` magnitude bits (never `== 0x00`), and remember UE8M0 `0x80` is alive (`2.0`), not zero.
- Do not confuse 4-bit quantization zero nibbles with dead neuron columns.
- Always verify pruned checkpoints with `weight-xray verify` (`min_cosine_sim >= 0.999999`, `max_rel_l2 <= 1e-5` for exact BF16/F16/F32 pruning). This is a sampled MLP/MoE block parity check on synthetic probes, not end-to-end full-model logits. Packed MXFP4 `--allow-reblock` is near-lossless (see README Honest Catch 6), so ragged verify may exceed the strict exact gate and report the measured error. FP8-quantized sources are refused by `prune` because sibling block scales would go stale.
- GGUF dead-neuron percentages are sampled complete-row column estimates; quant-block zeros appear separately under `zero_quant_blocks` and are not dead neurons.
- `prune --out` must be a separate directory (never the source, inside it, or its parent). Uniform output copies tokenizer/generation/custom auxiliary files; ragged output uses a custom manifest and is not stock-Transformers loadable.
- `--max-gb` is a strict network budget including metadata/headers; `health` records `status: "budget_exceeded"` cleanly if metadata alone exceeds it.
