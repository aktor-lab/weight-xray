"""Single-thread, warm-cache end-to-end benchmark on one reproducible shard."""

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import statistics
import subprocess
import sys
import tempfile
import time

# Set before importing NumPy or spawning either CLI.
os.environ["CUDA_VISIBLE_DEVICES"] = ""
for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[variable] = "1"

import numpy as np

from weight_xray.formats import f32_to_bf16_u16
from weight_xray.safetensors_io import write_safetensors_file

HERE = Path(__file__).resolve().parent
BIN = HERE.parent / "target/release/weight-xray-rs"


def generate(path, side):
    rng = np.random.default_rng(42)
    shape = (side + 1, side - 1)
    tensors = {}
    for dtype in ("BF16", "F16"):
        w = rng.standard_normal(shape, dtype=np.float32)
        w[::101] = -0.0
        w[:, ::127] = 0.0
        tensors[f"{dtype}.weight"] = (f32_to_bf16_u16(w) if dtype == "BF16" else w.astype("<f2"), dtype)
    for dtype, scale_dtype, block in (
        ("F8_E4M3", "U8", (1, 32)),
        ("F8_E5M2", "I8", (128, 128)),
        ("F8_E4M3", "F8_E8M0", (1, 32)),
    ):
        # Both signs, finite codes, and signed dead rows and columns.
        w = rng.integers(0, 120, shape, dtype="u1")
        w |= rng.integers(0, 2, shape, dtype="u1") << 7
        w[::101] = 128
        w[:, ::127] = 0
        s = rng.integers(114, 121, tuple(math.ceil(d / b) for d, b in zip(shape, block)), dtype="u1")
        s[:, -1] = 0
        tensors[f"{scale_dtype}.weight"] = (w, dtype)
        tensors[f"{scale_dtype}.weight_scale_inv"] = (s, scale_dtype)
    write_safetensors_file(path, tensors)
    return sum(a.nbytes for a, _ in tensors.values())


def measure(command, directory):
    usage = directory / "usage.txt"
    start = time.perf_counter()
    output = subprocess.check_output(["/usr/bin/time", "-f", "%M", "-o", usage, *command])
    elapsed = time.perf_counter() - start
    return json.loads(output), elapsed, int(usage.read_text())


def comparable(actual, expected):
    if isinstance(expected, dict):
        return actual.keys() == expected.keys() and all(comparable(actual[k], v) for k, v in expected.items())
    if isinstance(expected, list):
        return len(actual) == len(expected) and all(comparable(a, e) for a, e in zip(actual, expected))
    if isinstance(expected, float):
        return math.isclose(actual, expected, rel_tol=1e-10, abs_tol=1e-15)
    return actual == expected


def benchmark(directory, side, repeats):
    path = directory / "fixture.safetensors"
    payload = generate(path, side)
    commands = {
        "python": [sys.executable, HERE / "reference.py", path],
        "rust": [BIN, "scan", path],
    }
    # Exclude one run per CLI. Validate JSON outside the timed interval.
    reference, _, _ = measure(commands["python"], directory)
    rust, _, _ = measure(commands["rust"], directory)
    if not comparable(rust, reference):
        raise ValueError("warm-up reports differ")
    counts = {
        "matrices": len(reference),
        "weight_elements": sum(t["rows"]["total_elems"] for t in reference.values()),
        "scale_elements": sum(t["corruption"]["total_scale_blocks"] for t in reference.values()),
        "dead_rows": sum(t["rows"]["dead_neurons"] for t in reference.values()),
        "dead_columns": sum(t["columns"]["dead_neurons"] for t in reference.values()),
        "effective_dead_columns": sum(t["columns"]["effective_dead_neurons"] for t in reference.values()),
        "stable_ranks": {key: t["rank"]["stable_rank"] for key, t in reference.items()},
    }
    results = {name: {"seconds": [], "peak_rss_kib": []} for name in commands}
    for i in range(repeats):
        for name in (commands if i % 2 == 0 else reversed(commands)):
            report, duration, rss = measure(commands[name], directory)
            if not comparable(report, reference):
                raise ValueError(f"{name} report differs in trial {i + 1}")
            results[name]["seconds"].append(duration)
            results[name]["peak_rss_kib"].append(rss)
    for values in results.values():
        median = statistics.median(values["seconds"])
        values["median_seconds"] = median
        values["median_peak_rss_kib"] = statistics.median(values["peak_rss_kib"])
        values["mib_per_second"] = payload / 2**20 / median
        values["million_weights_per_second"] = counts["weight_elements"] / 1e6 / median
    return {
        "shape": [side + 1, side - 1], "seed": 42, "payload_bytes": payload,
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "counts": counts, "results": results,
        "speedup": results["python"]["median_seconds"] / results["rust"]["median_seconds"],
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--side", type=int, default=2048)
    parser.add_argument("--repeats", type=int, default=5)
    args = parser.parse_args()
    if args.repeats < 1 or args.side < 3:
        parser.error("use at least one repeat and a side of at least three")
    with tempfile.TemporaryDirectory() as tmp:
        print(json.dumps(benchmark(Path(tmp), args.side, args.repeats), indent=2))
