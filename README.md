![weight-xray](assets/social-preview.png)

# weight-xray v0.6.0

**Deterministic 7-scan forensic health suite, dead-weight scanner, and lossless pruner for open-weight LLMs without downloading full shards.** Every number with a receipt.

Built by **Aktor Lab (`@AktorLab`)**: **Lasse (`@lasse_ai` / `Maxrio9`)** and **Niklas Lenz (`@niklaslenz_ai` / `Nipale-ai`)**.

---

## 1-Command Install (Beginner Friendly)

No GPU, no `torch`, no Hugging Face login needed for public models, and zero giant shard downloads (only `numpy` + Python 3.10+).

**Fastest (zero install, macOS / Linux / Windows):**
Open **Terminal** (macOS / Linux) or **PowerShell** (Windows) and paste:

```bash
uvx --with pillow --from git+https://github.com/aktor-lab/weight-xray weight-xray audit mistralai/NemoChonk-Nano-95B-A7B-Preview --out ./audit-out --mode quick --max-gb 0.3
```

*(No `uv` yet? Install `uv` in 1 line: macOS/Linux `curl -LsSf https://astral.sh/uv/install.sh | sh` | Windows PowerShell `powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"`.)*

**Or install permanently with `pip`:**

```bash
pip install "weight-xray[viz] @ git+https://github.com/aktor-lab/weight-xray.git"
```

Then run your first check. On `NemoChonk-Nano-95B-A7B-Preview`, `audit` streams `< 30 MB` and saves `REPORT.md`, `summary.json`, interactive `report.html`, and `dot_matrix.png` into `./audit-out`, while the 7-scan `health` suite streams `~100 MB` into `./health-out`. Both print a readable summary directly to stdout (pass `--quiet` for a compact 1-line format in scripts/CI):

```bash
weight-xray doctor
weight-xray health mistralai/NemoChonk-Nano-95B-A7B-Preview --out ./health-out --mode quick --max-gb 0.5
weight-xray audit mistralai/NemoChonk-Nano-95B-A7B-Preview --out ./audit-out --mode quick --max-gb 0.3
```

**Windows Command Prompt tip:** Use `set CUDA_VISIBLE_DEVICES=` before running (or skip it; `weight-xray` never touches your GPU).
**Using an AI coding agent?** Point your agent to [`SKILL.md`](SKILL.md). Even a small local model (`Qwen4-35B-A3B`) can check models in 1-2 tool calls.

### More Commands (7-Scan Health Suite, Local Pruning, Verification & Web UI)

CPU-only, supports **7 formats**: `BF16`, `F16`/`F32`, `FP8`, `MXFP4`/`NVFP4`, `GGUF` (single & split), `EXL3`, and `FITQ`.

For `EXL3` and `FITQ`, dead neurons are **not measurable** from the quantized weights and are reported as such, never as 0%. Sampled scans state how much was read and, where possible, a rough 95% range.

> **GGUF note:** GGUF dead-neuron percentages are column estimates from evenly distributed sampled complete rows (never quant-block counts). Zero quant blocks are reported separately as `zero_quant_blocks` / `zero_quant_block_pct` and are not counted as dead neurons.

```bash
# Deterministic 7-scan forensic health suite over HTTP Range (zero shards saved)
# Emits health_summary.json & HEALTH_REPORT.md (outliers, MoE routers, quant corruption,
# norm gammas, effective rank, MTP/vision aux modules, header-only VRAM, 16-128 GB single-GPU
# card fit, and separate per-node 2x DGX Spark 128 GB UMA TP=2 fit)
weight-xray health <org/repo> --out ./health-out --mode quick --max-gb 0.5

# Prune-before-quantize on a local BF16/F16/F32 checkpoint with streaming sharded output
weight-xray prune ./model --out ./model-pruned --mode exact --layout uniform --max-shard-gb 5.0 --dry-run
weight-xray prune ./model --out ./model-pruned --mode exact --layout uniform --max-shard-gb 5.0
weight-xray verify ./model ./model-pruned --samples 32

# Or use per-layer / ragged layouts when outlier experts block uniform trimming
weight-xray prune ./model --out ./model-pruned-per-layer --mode exact --layout per-layer --align 128
weight-xray prune ./model --out ./model-pruned-ragged --mode exact --layout ragged --target-format nvfp4 --align 16

# Prune notes:
# - --out must be a separate directory (not the source, inside it, or its parent).
# - Supports both separate gate_proj/up_proj/down_proj and fused gate_up_proj
#   (dense [2*I, H], 2D routed experts, and 3D MoE [E, 2*I, H]).
# - Streams layers sequentially into HF-sharded model-00001-of-000NN.safetensors
#   files (controlled by --max-shard-gb, default 5.0) plus model.safetensors.index.json
#   and SHA-256 weight_xray_prune_receipt.json without holding full models in RAM.
# - --prune-shared is opt-in (default off); shared experts stay untouched unless enabled.
# - verify checks checkpoint shard/index/config structure plus sampled MLP/MoE expert
#   blocks on synthetic Gaussian and sparse-Laplace probes. Pass --full-logits (when
#   optional torch + transformers are installed) for CPU end-to-end CausalLM logit parity.
# - Packed MXFP4 (--allow-reblock) outputs are decoded with sibling scales during
#   verify; FP8-quantized sources are refused because block scales would go stale.
#   MXFP4 re-blocking is near-lossless (see Honest Catch 6), so ragged verify can
#   report > 1e-5 relative L2 and fail the strict exact gate by design.

# Compare a base checkpoint against a candidate (HF HTTP Range or local) under a shared byte cap
weight-xray diff <base_repo_or_dir> <candidate_repo_or_dir> --out ./diff-out --mode quick --max-gb 0.5 --fail-on regression

# Native CPU-only FITQ (.fitq) container file or folder audit (zero torch conversion)
# Verifies FITQ v1 header, signature, weights_sha256, part layout/gaps/tensor_sha256,
# emits per-layer BPW, bit budget, size breakdown, kurtosis/metadata, and 2x Spark 128 GB UMA fit
weight-xray fitq ./model.fitq --out ./fitq-out

# Launch the Polar Studio Light local Web UI (zero Node/npm)
weight-xray ui --port 8765
```

*(For local development from a clone: `git clone https://github.com/aktor-lab/weight-xray && cd weight-xray && pip install -e .`.)*

---

## CI Policy Gates (`--fail-on`) & GitHub Actions Example

`weight-xray` uses a standardized 3-way exit code contract across `health`, `audit`, `scan`, and `diff`:

- **`0`**: completed and passed policy gates (or no gate requested)
- **`2`**: completed cleanly, policy gate failed
- **`1`**: runtime, network, gated/not-found, invalid threshold, or `--max-gb` budget error

| Command | Policy Gate Flags |
|---|---|
| `health` | `--fail-on fail` (exits `2` on `FAIL`) or `--fail-on warn` (exits `2` on `WARN` or `FAIL`) |
| `audit` / `scan` | `--fail-on-dead <pct>`, `--fail-on-near-zero <pct>`, `--strict-measurable` (exits `2` when dead neurons are `not measurable`) |
| `diff` | `--fail-on regression` (exits `2` on any `PASS->WARN/FAIL` or `WARN->FAIL` health regression, or dead/near-zero increase `>` `--max-dead-delta <pct>`, default `0.0`) |

Copy-pasteable GitHub Actions CI step (CPU-only, zero full shard downloads):

```yaml
name: model-checkpoint-gate

on:
  workflow_dispatch:
    inputs:
      base_model:
        description: "Base Hugging Face repo ID"
        required: true
      candidate_model:
        description: "Candidate Hugging Face repo ID"
        required: true

jobs:
  weight-xray-gate:
    runs-on: ubuntu-latest
    steps:
      - uses: astral-sh/setup-uv@v5
      - name: Run weight-xray regression and health gate
        env:
          CUDA_VISIBLE_DEVICES: ""
          HF_TOKEN: ${{ secrets.HF_TOKEN }}
          BASE_MODEL: ${{ inputs.base_model }}
          CANDIDATE_MODEL: ${{ inputs.candidate_model }}
        run: |
          uvx weight-xray health "$CANDIDATE_MODEL" \
            --out ./health-out --mode quick --max-gb 0.5 --fail-on fail --quiet
          uvx weight-xray diff "$BASE_MODEL" "$CANDIDATE_MODEL" \
            --out ./diff-out --mode quick --max-gb 0.5 --fail-on regression --max-dead-delta 0.5
      - uses: actions/upload-artifact@v4
        if: always()
        with:
          name: weight-xray-ci-reports
          path: |
            ./health-out/
            ./diff-out/
```

---

## Inference Engine Compatibility

| Prune Layout | Engine Changes Needed? | Output Format & Compatibility |
|---|---|---|
| `--layout uniform` (default) | **None (0 changes)** | Computes `global_uniform_width = max(layer_uniform_widths)`, updates `config.json` (`intermediate_size` / `moe_intermediate_size`), streams standard HF shards (`model-00001-of-000NN.safetensors` + `model.safetensors.index.json`), and copies tokenizer/generation/custom files unchanged. Loads directly in stock Hugging Face Transformers, vLLM, SGLang, Basalt, TensorFold, Hyperflare, and GGUF converters. |
| `--layout per-layer` | **Engine support required** | Keeps uniform tensors inside each layer (`u_w_L`), writes `weight_xray_per_layer_manifest.json` with per-layer widths so differing layer depths do not collapse to a single global width. Requires an inference engine that reads per-layer widths from the manifest. |
| `--layout ragged` | **Engine support required** | Packs each MoE expert independently into neuron-major tensors (`experts_ragged.*`) with `weight_xray_ragged_manifest.json` (`offsets`, `widths`, `alive_indices`), preserving 97-99% of theoretical savings when outlier experts block uniform trimming. Requires an engine kernel that indexes experts via `offsets` and `widths`. |

- **Source-weight requirement:** Scanning (`health`, `audit`, `scan`) works over HTTP Range with zero full shard downloads, while pruning (`prune`) requires local `BF16` / `F16` / `F32` source weights (packed `MXFP4` requires explicit `--allow-reblock`; `FP8` is refused so block scales never go stale).
- **Fused `gate_up_proj`:** Dense (`[2*I, H]`), 2D routed MoE, and 3D MoE (`[E, 2*I, H]`, e.g. Qwen3.5 / Qwen4-35B-A3B / Llama-4 style) checkpoints are split, pruned symmetrically across `gate` and `up` halves, and re-concatenated cleanly.

---

## Real-World Findings (Aktor Lab Audits)

Every figure below was produced using the same bit-exact `+0.0`/`-0.0` detection, HTTP Range slicing, and layer-weighted unbiased aggregation implemented in `weight-xray`.

In a **3-year Mistral chronological audit** across 25 public repositories (2.12 GB total streamed in the initial Wave 1 sweep; 2.20 GB decimal / 2.05 GiB binary in the live re-run across 1T, 675B, and 422B MoEs plus GGUF, EXL3, and FITQ quants), **every flagship release from `Mixtral-8x7B` (Dec 2023) through `Mistral-Large-4-1T-A52B` (Oct 2026) measured `0.0000%` dead neurons**, before dead-weight collapse appeared in the Dec 2026 NemoChonk Preview wave. Credit to **`@adamheimann`** for independently spotting the `NemoChonk-Flash` collapse.

| Model | Format | Exact Dead % | Near-Zero % (`rms<1e-4`) | Peak Layer | Compactable / Notes |
|---|---|---:|---:|---:|---|
| `mistralai/NemoChonk-Flash-422B-A24B-Preview` | MXFP4 | 17.48% (36/36 exhaustive) | n/a | L16: 75.46% | 35.10 GiB unaligned (34.27 GiB ragged-128) of 240.53 GiB ckpt (14.6%) |
| `mistralai/NemoChonk-Nano-95B-A7B-Preview` | MXFP4 | 1.90% (28/28 exhaustive; 3.3905% quick sample) | n/a | L05: 17.07% (14.11% quick) | 0.85 GiB unaligned (0.65 GiB ragged-128) of 58.94 GiB ckpt (1.44%) |
| `mistralai/Mixtral-8x7B` .. `Mistral-Large-4-1T-A52B` | BF16 / FP8 / NVFP4 | 0.00% | 0.00% | 0.00% | 3-year Mistral chronology control (Dec 2023 to Oct 2026, all 0.0000% dead) |
| `nvidia/NVIDIA-Nemotron-3-Super-120B-A12B-NVFP4` | NVFP4 | 3.12% (3.23% eff.) | n/a | L03: 81.63% eff. | 116,474 zero FP8 scale blocks (~1.69 GiB `up+down`) |
| `nvidia/NVIDIA-Nemotron-3-Super-120B-A12B-BF16` | BF16 | 0.00% | 3.15% | L03: 82.10% | ~6.61 GiB `up+down` decay plateau |
| `nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-BF16` | BF16 | 0.00% | 3.13% | L03: 82.17% | ~6.58 GiB `up+down` decay plateau |
| `nvidia/NVIDIA-Nemotron-3.5-Bolt-74B-A9B-BF16` | BF16 | 0.00% | 1.50% | L03: 80.16% | ~1.85 GiB `up+down` decay plateau |
| `nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-NVFP4` | NVFP4 | 0.23% | n/a | L03: 3.13% | 0 zero FP8 scale blocks (~0.03 GiB `up+down`) |
| `nvidia/Nemotron-Labs-Cascade-3-30B-A3B` | BF16 | 0.00% | 0.28% | L03: 3.43% | ~0.15 GiB `up+down`, 100% paired overlap |
| `nvidia/NVIDIA-Nemotron-3.5-Decision-8B-BF16` | BF16 | 0.00% | 0.00% | 0.00% | Dense `silu` control (12/34 layers) |
| `meta-models/Muse-Glimmer-1.5-30B` | BF16 | 0.00% | 0.00% | 0.00% | Control (52 tensors) |
| `Qwen/Qwen4-35B-A3B` | BF16 | 0.00% | 0.00% | 0.00% | Control (41 MoE layers, 10,496 experts) |
| `deepseek-ai/DeepSeek-V4.1-Flash-1214` | FP4 | 0.00% | n/a | 0.00% | 11.66% normal zero nibbles, 0/368,640 dead |

> **Speedup note:** On `NemoChonk-Flash-422B-A24B-Preview`, peak single-layer collapse reaches `75.46%` at L16 (`7.47x` local CUDA-graph speedup when 8 pruned BF16 experts fit inside L2 cache), whereas whole-model decode speedup tracks the `~15%` (`14.6%`) checkpoint-wide weight traffic reduction.

---

## Real Pruned `relu2` Receipt (`nvidia/Nemotron-H-8B-Reasoning-128K`)

End-to-end CPU-only (`CUDA_VISIBLE_DEVICES=""`) streaming prune, parity verification, and forensic diff on the real `nvidia/Nemotron-H-8B-Reasoning-128K` BF16 Mamba-hybrid checkpoint (`16.20 GB` decimal / `15.09 GiB` binary safetensors weight bytes across 4 shards; `16.22 GB` total repo including tokenizer/config files; 24 `relu2` 2-projection MLP layers `up_proj` + `down_proj` out of 52 total layers, `intermediate_size = 21,504`, `516,096` total MLP neurons):

| Field | Measured Receipt |
|---|---|
| Source checkpoint | `nvidia/Nemotron-H-8B-Reasoning-128K` (BF16, 4 shards, `16.20 GB` / `15.0890 GiB` weight bytes, `16,201,705,472 B`) |
| HTTP Range pre-scan (`--mode deep --max-gb 0.5`) | `528.54 MB` streamed in `14.2s` (`3/24` layers within cap: `L01 4.72%`, `L03 23.44%`, `L05 10.14%` near-zero) |
| Prune mode & alignment | `--mode near-zero --rms-thresh 1e-4 --align 128` (paired `up_proj` & `down_proj` check) |
| Pruned neurons (24 layers) | `9,806` raw paired near-zero (`1.90%`, peak `L03`: `5,040 / 21,504 = 23.44%`); `9,472` (`1.84%`) removed after 128-alignment (`334` zero-pad columns) |
| Uniform vs Per-Layer savings | `--layout uniform`: **`0.000000 GiB`** (`global_uniform_width = 21,504`, blocked by 100%-alive L21-L51) vs `--layout per-layer`: **`0.144531 GiB`** (`155,189,248 B`, `-0.96%` total checkpoint, `100.00%` gap) |
| Streaming output | `4` shards (`--max-shard-gb 5.0`), `7` generated files + `39` copied auxiliary files (`14.9445 GiB` / `16,046,516,224 B`) |
| CPU wall time & peak RSS | **`108.38s`** (`1m 48.38s`) wall time, **`5,459.43 MiB`** (`5,590,456 KiB`) peak RSS (~1/3 of checkpoint size) |
| `verify` (`--samples 32`, all 24 layers) | **PASS** (`structure=PASS`, `4 shards`, `311 tensors`), `max_rel_l2 = 2.039e-07`, `min_cosine_sim = 1.000000000` (`0.999999999999979`), `max_abs_err = 3.815e-05`, `max_abs_kl_proxy = 4.141e-13` |
| `diff` (`src -> pruned`, quick 12/24 layers) | Near-zero `1.3796% -> 0.0911%` (`-1.2885 pp`), exact dead `0.0000% -> 0.0911%` (`+0.0911 pp` from 128-alignment tail zero-padding), weights `15.09 GiB -> 14.94 GiB` (`-0.14 GiB`), 128K FP8 card `24GB -> 24GB`, health `WARN->WARN` (all 7 checks unchanged) |

Compact receipt JSON:

```json
{
  "source_repo": "nvidia/Nemotron-H-8B-Reasoning-128K",
  "mode": "near-zero",
  "rms_thresh": 1e-4,
  "layout": "per-layer",
  "align": 128,
  "neurons_total": 516096,
  "neurons_raw_pruned": 9806,
  "neurons_removed_aligned": 9472,
  "uniform_saved_gib": 0.0,
  "per_layer_saved_gib": 0.144531,
  "shard_count": 4,
  "wall_time_sec": 108.38,
  "peak_rss_mib": 5459.43,
  "verify_passed": true,
  "max_rel_l2": 2.0387125132819482e-07,
  "min_cosine_sim": 0.9999999999999791,
  "diff_near_zero_delta_pp": -1.288508,
  "diff_weight_gib_delta": -0.144531,
  "diff_health_transition": "WARN->WARN"
}
```

Reproducible CPU-only commands:

```bash
# 1. Zero-download HTTP Range pre-scan
CUDA_VISIBLE_DEVICES="" weight-xray scan nvidia/Nemotron-H-8B-Reasoning-128K --mode deep --max-gb 0.5

# 2. Download source weights locally, compare uniform dry-run vs per-layer streaming prune
hf download nvidia/Nemotron-H-8B-Reasoning-128K --local-dir ./nemotron-h-src
CUDA_VISIBLE_DEVICES="" weight-xray prune ./nemotron-h-src --out ./nemotron-h-uniform --mode near-zero --rms-thresh 1e-4 --layout uniform --align 128 --dry-run
CUDA_VISIBLE_DEVICES="" weight-xray prune ./nemotron-h-src --out ./nemotron-h-pruned --mode near-zero --rms-thresh 1e-4 --layout per-layer --align 128 --max-shard-gb 5.0

# 3. Verify MLP-block forward parity & checkpoint structure, then diff
CUDA_VISIBLE_DEVICES="" weight-xray verify ./nemotron-h-src ./nemotron-h-pruned --samples 32
CUDA_VISIBLE_DEVICES="" weight-xray diff ./nemotron-h-src ./nemotron-h-pruned --out ./nemotron-h-diff
```

> **Honest caveat:** `--mode near-zero` removes `rms < 1e-4` weight-decay plateau neurons and is **not guaranteed bit-exact lossless** (unlike `--mode exact`). Even though synthetic block-level parity passes tightly (`max_rel_l2 = 2.039e-07`, `min_cosine_sim = 1.000000000`), always check downstream evaluation perplexity/benchmarks before serving a near-zero pruned checkpoint. Additionally, `--layout per-layer` emits `weight_xray_per_layer_manifest.json` and requires inference engine support for per-layer intermediate widths.

---

## Local Agent Test (`Qwen4-35B-A3B`)

To prove `weight-xray` is truly agent-ergonomic out of the box, we ran a live end-to-end dogfood test with a local **`Qwen4-35B-A3B`** model (NVFP4 + DFlash-2, `--reasoning-effort none`) given **ONLY `SKILL.md`** and a single CPU-only shell tool.

- **Pass Rate:** `3/3` real Hugging Face repositories audited (`status=ok`), `3/3` exact ground-truth verdict matches against `summary.json`.
- **Efficiency:** `7` total tool calls across `4` turns (`1` `doctor` check + `2` tool calls per repo: `audit` + read `summary.json`), `0` failed commands, `0` retries, `45.21s` end-to-end.

| Repo Tested by Local Agent | Format | Tool Calls | Streamed | Exact Dead % | Zero Elem % | Agent Verdict |
|---|---|---:|---:|---:|---:|---|
| `mistralai/NemoChonk-Nano-95B-A7B-Preview` | MXFP4 (`moe_2d`) | 2 | 26.72 MB | **3.3905%** | 13.14% | Collapsed (L05 14.11%, 49.91% `-0.0` trap) |
| `mistralai/Mixtral-8x7B-v0.1` | BF16 (`moe_2d`) | 2 | 113.20 MB | **0.0000%** | 0.00% | Clean control |
| `unsloth/Mistral-Small-3.1-24B-Instruct-2503-GGUF` | GGUF (`Q6_K`/`Q4_K`) | 2 | 8.06 MB | **0.0427%** (row-sampled columns; legacy block scan: 0.0000%) | 1.08% | Clean normal quant zeros (`zero_quant_blocks=0`) |

Dogfooding with `Qwen4-35B-A3B` immediately caught two real JSON-reporting friction points, both fixed in v0.2: (1) `pruning_estimate` in `quick`/`deep` mode now extrapolates linearly across all layers and experts instead of summing only the sampled slice, and (2) `summary.json` now explicitly surfaces `mxfp4`/`nvfp4` and `weight_dtype` when packed `U8` weights carry sibling `weight_scale` tensors.

---

## Honest Catches

1. **Checking `== 0x00` misses 100% of dead neurons in some models.** Dead FP4/MXFP4/BF16 columns split ~50/50 between `+0.0` (`0x0`) and `-0.0` (`0x8`). `weight-xray` always masks the sign bit.
2. **BF16 weight decay hides dead `relu2` neurons at `1e-19..1e-15`.** Naive exact-zero scans report `0.0000%` on checkpoints whose NVFP4 twins have 80%+ dead neurons in early layers.
3. **Normal 4-bit quantization produces ~9-12% zero nibbles.** That is rounding, not dead neurons. A true dead neuron has an entire output column of 768-5,632 weights equal to zero.
4. **Outlier experts destroy uniform pruning savings.** On `NemoChonk-Flash-422B` (36/36 exhaustive), uniform-128 loses 48.5% of MXFP4 ragged-128 savings (`17.63 GiB` vs `34.27 GiB`); on `NemoChonk-Nano-95B` (28/28 exhaustive), uniform-128 loses 84.6% (`0.10 GiB` vs `0.65 GiB`).
5. **Naive pooled averages over-report hot layers.** Two-stage `deep` scans escalate hot layers 4x-8x; `weight-xray` always computes strictly layer-weighted unbiased averages.
6. **Prune BEFORE quantizing.** Quantization into `EXL3` (Hadamard rotation + trellis) or `GGUF` superblocks masks dead columns, and repacking column-major `MXFP4`/`NVFP4` shifts UE8M0/FP8 block scales (~4% relative L2 weight error), so `prune` refuses packed FP4 unless `--allow-reblock` is passed explicitly.
7. **GGUF dead-neuron percentages are row-sampled column estimates.** Quantization blocks (32/256 contiguous input channels in one output row) are not neurons; `weight-xray` reports all-zero quant blocks separately as `zero_quant_blocks` and only counts full input-channel columns that decode to zero across sampled complete rows. Compare GGUF estimates to safetensors exhaustive numbers only with that coverage difference in mind.
8. **`verify` is an MLP-block parity check, not full-model logits.** It compares sampled MLP/MoE expert blocks on synthetic Gaussian and sparse-Laplace probes; it does not load the causal LM or check Hugging Face end-to-end logits. Ragged prune output is a custom manifest layout, not a stock Transformers checkpoint; uniform output copies auxiliary tokenizer/config/code files unchanged.
9. **`--max-gb` is a strict network byte cap.** Metadata, headers, and tensor ranges all count toward the cap; exceeding it writes a `budget_exceeded` record in `audit`/`health` or returns a CLI error in `scan`. The Web UI rejects cross-origin/non-JSON scan requests and non-loopback `Host` headers.

---

## CLI Reference

| Command | Purpose |
|---|---|
| `weight-xray doctor` | Check Python, optional Pillow/torch/safetensors, and HF auth status |
| `weight-xray health <target> --out <dir>` | 7-scan deterministic forensic health suite (`--quiet`, `--fail-on fail\|warn`) saving `health_summary.json` and `HEALTH_REPORT.md` |
| `weight-xray audit <target> --out <dir>` | 1-command dead-neuron audit (`--quiet`, `--fail-on-dead`, `--fail-on-near-zero`, `--strict-measurable`) saving `summary.json`, `REPORT.md`, `report.html`, `dot_matrix.svg/.png` |
| `weight-xray diff <base> <cand>` | Compare base vs candidate models over HTTP Range or local disk under a shared `--max-gb` cap (`--out`, `--skip-health`, `--fail-on regression`, `--max-dead-delta`) |
| `weight-xray scan <target>` | Scan HF repo (HTTP Range), local `.safetensors`, `.gguf`, `EXL3`, or `FITQ` (`--fail-on-dead`, `--fail-on-near-zero`, `--strict-measurable`) |
| `weight-xray prune <dir> --out <out>` | Streaming multi-shard lossless/near-lossless compaction (`uniform`/`per-layer`/`ragged`, `--max-shard-gb`, `--prune-shared`, `--target-format`, `--dry-run`); supports fused `gate_up_proj`, copies auxiliary files, refuses `--out` overlapping the source |
| `weight-xray verify <orig> <pruned>` | Structural shard/index/config check plus sampled MLP/MoE block parity on synthetic Gaussian + sparse Laplace probes (optional `--full-logits` for CPU CausalLM logits) |
| `weight-xray report <scan.json>` | Render Polar Studio Light HTML report, SVG card, and 2D dot-matrix |
| `weight-xray ui` | Launch localhost Web UI (`127.0.0.1:8765`, zero Node/npm) |

---

## v0.3 Deterministic 7-Scan Forensic Health Suite (`weight-xray health`)

All 7 checks preserve the same zero-shard-download HTTP-Range architecture and return deterministic `PASS` / `WARN` / `FAIL` / `SKIP` verdicts plus exact numeric receipts in `health_summary.json` and `HEALTH_REPORT.md`:

1. **`outliers`** (per-channel `max(|w|)/median(rms)` spike ratios and excess kurtosis spikes that break 4-bit/8-bit quantizers)
2. **`moe_routers`** (row L2 norm skew, starved experts, and pairwise cosine collinearity across MoE `gate.weight` routers; `SKIP` on dense models)
3. **`quant_corruption`** (`NaN`/`Inf`, subnormal floods, saturated FP8/FP4/F16 blocks, UE8M0/`F8_E8M0` scale checks, and low-bit precision checks on sensitive headers `lm_head`, `embed_tokens`, `norm`, `router`)
4. **`norm_gammas`** (1D RMSNorm/LayerNorm gamma explosions `>50`, dead channels, and negative gammas, accounting cleanly for Gemma/zero-centered `1+w` shifts)
5. **`effective_rank`** (pure-NumPy deterministic randomized SVD stable rank and 99%-energy rank ratio on sampled projections)
6. **`aux_modules`** (bundled MTP/speculative drafter and vision/`mmproj` health checks; `SKIP` when absent)
7. **`vram_fit`** (header-only `<2 MB` exact weight GiB + dtype breakdown, theoretical 8K/32K/128K KV cache in BF16 and FP8 respecting GQA, MLA, hybrid SSM/linear attention, and sliding-window configs, and card-fit matrix across 16/24/32/48/96/128 GB)

---

## License & Credits

MIT License. Built by **Lasse (`@lasse_ai` / `Maxrio9`)** and **Niklas Lenz (`@niklaslenz_ai` / `Nipale-ai`)** at **Aktor Lab (`@AktorLab`)**.

Community credits:
- **`@adamheimann`** for independently spotting the `NemoChonk-Flash` dead-neuron collapse.
- **`@kdqemre`** (PR #1: GGUF column-wise dead-neuron metric, strict `--max-gb`, redirect/Web UI/pruner hardening).
