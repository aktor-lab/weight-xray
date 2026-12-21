---
name: weight-xray
description: Forensic dead-weight scanner, lossless/near-lossless pruner, and parity verifier for open-weight LLMs (CPU-only, zero full shard downloads). Use when inspecting MoE or dense checkpoints for dead/dying neurons, estimating VRAM savings, or pruning safetensors weights safely.
---

# weight-xray

Use `weight-xray` to audit, prune, and verify open-weight LLMs strictly on CPU with zero full shard downloads and zero mandatory `torch`/`safetensors`/`huggingface_hub` dependencies.

## Workflow

1. **Fast remote prescreen (zero shards saved to disk):**
   ```bash
   CUDA_VISIBLE_DEVICES="" weight-xray scan <org/repo> --mode quick --max-gb 0.3 --json out.json --html out.html --svg out.svg
   ```
2. **Deep unbiased audit (stratified two-stage, layer-weighted):**
   ```bash
   CUDA_VISIBLE_DEVICES="" weight-xray scan <org/repo> --mode deep --max-gb 2.0 --json out.json
   ```
   Always report `unbiased.dead_neuron_pct` / `unbiased.near_zero_rms_pct`, never naive pooled ratios when Phase 2 escalates hot layers.
3. **Dry-run compaction plan before touching disk:**
   ```bash
   weight-xray prune <local_model_dir> --out <out_dir> --layout uniform --dry-run
   ```
   Compare `uniform_saved_gib` vs `ragged_saved_gib`. If outlier experts eat uniform savings, switch to `--layout ragged`.
4. **Prune safely (BF16/FP16/FP32 exact deletion is lossless):**
   ```bash
   weight-xray prune <local_model_dir> --out <out_dir> --mode exact --layout ragged --align 128
   ```
   - Never pass `--allow-reblock` on packed MXFP4/NVFP4 column-major weights without disclosing the ~4% UE8M0 scale re-blocking error.
   - Keep paired `up_proj`/`w1` verification enabled for `--mode near-zero`.
5. **Verify numerical parity:**
   ```bash
   weight-xray verify <local_model_dir> <out_dir> --samples 32 --json verify.json
   ```
   Pass gate for exact BF16/FP16/FP32 pruning: `min_cosine_sim >= 0.999999` and `max_rel_l2 <= 1e-5`.
6. **Interactive local UI (zero Node/npm):**
   ```bash
   weight-xray ui --host 127.0.0.1 --port 8765
   ```

## Hard Rules

- Always check both `+0.0` and `-0.0` magnitude bits (never `== 0x00`).
- Do not confuse normal 4-bit quantization zero nibbles (~9-12%) with dead neuron columns (entire column zero).
- Never claim a pruned checkpoint is lossless without running `weight-xray verify`.
