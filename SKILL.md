---
name: weight-xray
description: Deterministic 7-scan forensic health suite, dead-weight scanner, format-aware lossless pruner, and parity verifier for open-weight LLMs (CPU-only, zero full shard downloads). Use when auditing or health-checking safetensors, GGUF, EXL3, or FITQ models in 1-2 tool calls.
---

# weight-xray v0.6.0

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
   - `vram_fit`: header-only (`<2 MB`) exact weight GiB, 8K/32K/128K KV cache (`BF16` & `FP8`, GQA/MLA/hybrid/sliding-window aware), 16-128 GB single-GPU card fit, and separate per-node 2x DGX Spark (128 GB UMA each, TP=2, replicating embeddings/PLE/norms/LM head per node and sharding other weights and KV)

3. Run a 1-command dead-neuron audit (dead neurons, near-zero `relu2`, pruning estimates, dot-matrix card):
   ```bash
   CUDA_VISIBLE_DEVICES="" uv run --with pillow weight-xray audit <org/repo_or_path> --out <out_dir> --mode quick --max-gb 0.5
   ```
   Outputs in `<out_dir>`:
   - `summary.json` (`status`, `format`, `weight_dtype`, `exact_dead_pct`, `effective_dead_pct`, `near_zero_pct`, `worst_layers`, `pruning_estimate`)
   - `REPORT.md`, `report.html`, `dot_matrix.svg` (+ `dot_matrix.png` when Pillow is available)

4. Compare two models (`base` vs `candidate`, HF repo IDs over HTTP Range or local checkpoints) under a single shared `--max-gb` byte cap:
   ```bash
   CUDA_VISIBLE_DEVICES="" weight-xray diff <base> <candidate> --out <diff_dir> --mode quick --max-gb 0.5 --fail-on regression
   ```
   Outputs in `<diff_dir>` (when `--out` is passed):
   - `diff_summary.json` (`metrics`, `layers.top_regressions`, `layers.top_improvements`, `health.checks`, `vram`, `network`)
   - `DIFF_REPORT.md` (dead/near-zero deltas with strict `not measurable` preservation for `EXL3`/`FITQ`, 7-scan health transitions, header-only VRAM & 128K FP8 card-fit delta)
   - Pass `--skip-health` for a faster dead-weight + header-only VRAM diff, `--max-dead-delta <pct>` (default `0.0`) to allow bounded tolerance, and `--quiet` for 1-line CI output.

5. Run a native CPU-only `.fitq` file or folder audit (zero torch conversion, fail-closed integrity):
   ```bash
   CUDA_VISIBLE_DEVICES="" weight-xray fitq <file.fitq_or_dir> --out <fitq_out>
   ```
   Outputs in `<fitq_out>`:
   - `fitq_summary.json` (header/version, tensor/layer table, layer BPW, bit budget, size breakdown, kurtosis/metadata when present, single-GPU VRAM fit, and per-node 2x Spark 128 GB UMA profile)
   - `FITQ_REPORT.md`

Gated repos never crash batch runs without policy gates: both `health` and `audit` write `status: "gated"` cleanly and exit `0`. When any `--fail-on*` or `--strict-measurable` CI policy gate is passed (or on any `diff` error), unavailable/budget errors exit `1`.

## CI Exit Codes (`--fail-on`)

Standardized exit code contract across `health`, `audit`, `scan`, and `diff`:
- `0`: completed and passed policy gates (or no gate requested)
- `2`: completed cleanly, policy gate failed
- `1`: runtime, network, gated/not-found, invalid threshold, or `--max-gb` budget error

Gate flags:
- `health`: `--fail-on fail` (exits `2` on `FAIL`) or `--fail-on warn` (exits `2` on `WARN` or `FAIL`)
- `audit` / `scan`: `--fail-on-dead <pct>`, `--fail-on-near-zero <pct>`, `--strict-measurable` (exits `2` if dead neurons are `not measurable`)
- `diff`: `--fail-on regression` (exits `2` on any `PASS->WARN/FAIL` or `WARN->FAIL` health regression, or if exact/effective dead % or near-zero % increases strictly more than `--max-dead-delta <pct>`, default `0.0`)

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
weight-xray prune <local_model_dir> --out <pruned_dir> --mode exact --layout uniform --max-shard-gb 5.0 --dry-run
weight-xray prune <local_model_dir> --out <pruned_dir> --mode exact --layout uniform --max-shard-gb 5.0
weight-xray verify <local_model_dir> <pruned_dir> --samples 32 --json verify.json
```

## Inference Engine Compatibility

- **`--layout uniform` (default):** Zero inference engine changes needed. Computes `global_uniform_width = max(layer_uniform_widths)`, updates `config.json`, streams standard HF shards (`model-00001-of-000NN.safetensors` + `model.safetensors.index.json`), and loads directly in stock Transformers, vLLM, SGLang, Basalt, TensorFold, Hyperflare, and GGUF converters.
- **`--layout per-layer` and `--layout ragged`:** Require engine support to read `weight_xray_per_layer_manifest.json` (`widths`) or `weight_xray_ragged_manifest.json` (`offsets`/`widths`) so MoE savings are preserved when outlier experts or layers block uniform trimming.
- **Source-weight requirement:** Scanning (`health`/`audit`/`scan`) runs over HTTP Range with zero full shard downloads; pruning (`prune`) requires local `BF16` / `F16` / `F32` source weights.
- **Fused `gate_up_proj` & shared experts:** Fused `gate_up_proj` (`[2*I, H]` and `[E, 2*I, H]`) is detected and pruned symmetrically. `--prune-shared` is opt-in (default off); when enabled with `--layout uniform`, `config.json` is only written when shared width can be represented consistently.

## Hard Rules

- Always run CPU-only (`CUDA_VISIBLE_DEVICES=""`).
- Never guess tensor names; let `weight-xray health` and `weight-xray audit` auto-detect Dense, MoE 2D, MoE 3D, GGUF (single/split + `mmproj`), EXL3, and FITQ.
- Always check both `+0.0` and `-0.0` magnitude bits (never `== 0x00`), and remember UE8M0 `0x80` is alive (`2.0`), not zero.
- Do not confuse 4-bit quantization zero nibbles with dead neuron columns.
- Always verify pruned checkpoints with `weight-xray verify` (`min_cosine_sim >= 0.999999`, `max_rel_l2 <= 1e-5` for exact BF16/F16/F32 pruning). `verify` runs `verify_checkpoint_structure` (shard/index/config consistency) plus sampled MLP/MoE block parity on synthetic probes; pass `--full-logits` (only when optional `torch` + `transformers` are installed) for CPU CausalLM logit parity. Packed MXFP4 `--allow-reblock` is near-lossless (see README Honest Catch 6), so ragged verify may exceed the strict exact gate and report the measured error. FP8-quantized sources are refused by `prune` because sibling block scales would go stale.
- GGUF dead-neuron percentages are sampled complete-row column estimates; quant-block zeros appear separately under `zero_quant_blocks` and are not dead neurons.
- `prune --out` must be a separate directory (never the source, inside it, or its parent). Uniform output copies tokenizer/generation/custom auxiliary files and loads directly in stock inference engines; `per-layer` and `ragged` outputs emit manifests and require engine support.
- `--max-gb` is a strict network budget including metadata/headers; `health` records `status: "budget_exceeded"` cleanly if metadata alone exceeds it.
