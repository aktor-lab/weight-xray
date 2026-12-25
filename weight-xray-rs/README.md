# weight-xray-rs

CPU-only matrix diagnostics for a single local safetensors file. The Rust binary
runs independently of Python. It reads a bounded JSON header, maps one selected
weight and its optional scale at a time, and scans both axes in one pass.
Keep input files immutable while the CLI is running.

## Usage

From the repository root with a current stable Rust toolchain:

```sh
export CUDA_VISIBLE_DEVICES=""
cargo build --release --locked --manifest-path weight-xray-rs/Cargo.toml
tool=weight-xray-rs/target/release/weight-xray-rs
"$tool" header model.safetensors
"$tool" scan model.safetensors --json matrices.json
"$tool" scan model.safetensors --tensor model.layers.0.mlp.down_proj.weight --exact
"$tool" decode model.safetensors --tensor model.layers.0.mlp.down_proj.weight > matrix.f32
```

- `header` prints the header object, including metadata. It consumes only the
  8-byte length and the declared JSON bytes (maximum 256 MiB). Payload bounds
  are checked when the selected tensors are mapped.
- `scan` emits JSON on stdout or to a new file via `--json`. Check the exit
  status before consuming the streamed report. The default selection includes
  nonempty 2D BF16, F16, F32, F8_E4M3 and F8_E5M2 weights and skips scale keys.
- `decode` streams little-endian float32 in row-major order. It retains signed
  zeros and nonfinite values. Library callers can use `Tensor::new` with a
  borrowed byte slice, then iterate `Tensor::values` or `Matrix::row` lazily.

## Python compatibility

Each entry in the scan object is keyed by tensor name. The four fields follow
the Python matrix functions. See [the executable reference](tests/reference.py)
for the complete composition and JSON conversion. Nonfinite floats become
JSON `null`. Counts and masks stay explicit.

| Field | Python equivalent |
| --- | --- |
| `rows` | `formats.analyze_tensor(..., out_axis=1)` |
| `columns` | `formats.analyze_tensor(..., out_axis=0)` |
| `corruption` | `health.inspect_raw_corruption(...)` |
| `rank` | `health.randomized_svd_rank(health.decode_tensor_to_f32(...))` |

Both dead masks cover the full matrix. Raw death requires all signed zeros.
Effective death also allows zero-scale blocks. Scale lookup follows
`arch.find_scale_key` for siblings in the same file. For FP8, scalar, row,
column, element and ceiling-padded block scales multiply decoded weights.
An incompatible shape produces `matched_shape=false` and raw FP8 values.
Malformed lengths and out-of-file ranges fail the scan.

U8, I8 and F8_E8M0 scale bytes all encode unsigned UE8M0. Byte 255 is NaN.
Byte 0 decodes to exactly 2^-127 and is counted as a zero-scale block in the
audit. Byte 128 decodes to 2. Floating-point scale tensors are also supported.

Rank uses the upper-left block capped at 512 per side (`--max-block N`).
Nonfinite values contribute zero only to the rank calculation. For a smaller
dimension above 256 the default uses a seed-zero Gaussian sketch, 16 extra
columns and one power iteration. `sampled_submatrix` indicates cropping.
`--exact` disables cropping and sketching and runs dense SVD on the whole
matrix. It can require substantial memory. The default allocates channel
statistics, masks and bounded rank scratch without expanding the full
matrix or its block scales. Mapped pages also contribute to RSS.

This CLI reports matrix primitives. Model-level layer selection, multi-shard
lookup, packed FP4 weights, global scale configuration and other health checks
remain in the Python package.

## Tests and benchmark

Run from the repository root. The benchmark uses GNU time for peak RSS.

```sh
export CUDA_VISIBLE_DEVICES="" PYTHONPATH=.
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
uv sync --frozen --extra dev --no-install-project
(
  cd weight-xray-rs
  cargo fmt --check
  cargo clippy --locked --all-targets -- -D warnings
  cargo test --locked
  cargo build --release --locked
)
.venv/bin/python -m pytest tests weight-xray-rs/tests/test_parity.py
.venv/bin/python weight-xray-rs/tests/benchmark.py --side 2048 --repeats 5
```

The benchmark generates one deterministic shard with five matrices of shape
`(side + 1, side - 1)` and three scale tensors. It checks every JSON report,
excludes one warm-up per CLI, and alternates execution order. Timings include
process startup, header parsing, scanning, rank and JSON output. Generation
and comparison run outside the timed interval. Throughput divides weight and
scale payload bytes by median wall time. Compare results on the same machine
and software versions.
