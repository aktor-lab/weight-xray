# weight-xray

**Find and safely delete dead neurons in open-weight LLMs without downloading full shards.** Every number with a receipt.

Built by **Aktor Lab (`@AktorLab`)**: **Lasse (`@lasse_ai`)** and **Niklas Lenz (`@niklaslenz_ai`)**.

---

## 30-Second Quick Start

Zero mandatory `torch`, `safetensors`, or `huggingface_hub` dependencies. Only `numpy` + Python >= 3.10 stdlib.

```bash
pip install -e .

# 1. Stream a Hugging Face repo over HTTP Range (zero shards saved to disk)
CUDA_VISIBLE_DEVICES="" weight-xray scan nvidia/Nemotron-Labs-Cascade-3-30B-A3B \
  --mode quick --max-gb 0.3 --html report.html --svg card.svg --json report.json

# 2. Dry-run lossless pruning on a local safetensors model
weight-xray prune ./model --out ./model-pruned --layout uniform --dry-run

# 3. Compact dead neurons (uniform or ragged) and verify parity
weight-xray prune ./model --out ./model-pruned --mode exact --layout ragged --align 128
weight-xray verify ./model ./model-pruned --samples 32

# 4. Launch the Polar Studio Light local Web UI (zero Node/npm)
weight-xray ui --port 8765
```

---

## Real-World Findings (Aktor Lab Audits)

Every figure below was produced using the same bit-exact `+0.0`/`-0.0` detection, HTTP Range slicing, and layer-weighted unbiased aggregation implemented in `weight-xray`.

| Model | Format | Exact Dead % | Near-Zero % (`rms<1e-4`) | Peak Layer | Compactable / Notes |
|---|---|---:|---:|---:|---|
| `mistralai/NemoChonk-Flash-422B-A24B-Preview` | MXFP4 | 37.28% (L1-L16 exhaustive) | n/a | L16: 75.65% | 33.09 GiB MXFP4 / 23.02 GiB EXL3 ragged-128 |
| `mistralai/NemoChonk-Nano-95B-A7B-Preview` | MXFP4 | 2.12% | n/a | L05: 16.65% | ~0.86 GiB lossless (`w1+w2`) |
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

---

## Honest Catches

1. **Checking `== 0x00` misses 100% of dead neurons in some models.** Dead FP4/MXFP4/BF16 columns split ~50/50 between `+0.0` (`0x0`) and `-0.0` (`0x8`). `weight-xray` always masks the sign bit.
2. **BF16 weight decay hides dead `relu2` neurons at `1e-19..1e-15`.** Naive exact-zero scans report `0.0000%` on checkpoints whose NVFP4 twins have 80%+ dead neurons in early layers.
3. **Normal 4-bit quantization produces ~9-12% zero nibbles.** That is rounding, not dead neurons. A true dead neuron has an entire output column of 768-5,632 weights equal to zero.
4. **Outlier experts destroy uniform pruning savings.** On NemoChonk-422B (L1-L16), uniform-128 loses 72.1% of EXL3 savings (`6.42 GiB` vs `23.02 GiB` ragged-128).
5. **Naive pooled averages over-report hot layers.** Two-stage `deep` scans escalate hot layers 4x-8x; `weight-xray` always computes strictly layer-weighted unbiased averages.
6. **MXFP4 column-major repacking is not lossless.** Re-blocking surviving columns shifts 32-neuron UE8M0 scales (~4% relative L2 weight error), so `prune` refuses packed MXFP4/NVFP4 unless `--allow-reblock` is passed explicitly.

---

## CLI Reference

| Command | Purpose |
|---|---|
| `weight-xray scan <target>` | Scan HF repo (HTTP Range), local `.safetensors`, or `.gguf` metadata |
| `weight-xray prune <dir> --out <out>` | Lossless/near-lossless compaction (`uniform` or `ragged`, `--dry-run`) |
| `weight-xray verify <orig> <pruned>` | Parity check on Gaussian + heavy-tailed sparse Laplace inputs |
| `weight-xray report <scan.json>` | Render Polar Studio Light HTML report and/or SVG summary card |
| `weight-xray ui` | Launch localhost Web UI (`127.0.0.1:8765`, zero Node/npm) |

---

## License & Credits

MIT License. Equal credit to **Lasse (`@lasse_ai`)** and **Niklas Lenz (`@niklaslenz_ai`)** at **Aktor Lab (`@AktorLab`)**.
