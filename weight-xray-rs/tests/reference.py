"""Compose the Python matrix primitives into the same per-tensor JSON as scan."""

import json
import math
import sys
from pathlib import Path

import numpy as np

from weight_xray.arch import find_scale_key
from weight_xray.formats import analyze_tensor
from weight_xray.health import (
    _is_scale_key,
    decode_tensor_to_f32,
    inspect_raw_corruption,
    randomized_svd_rank,
)
from weight_xray.safetensors_io import parse_safetensors_header, read_tensor_raw


def matrices(path):
    start, header = parse_safetensors_header(path)
    cache = {str(path): (start, header)}
    for name, info in sorted(header.items()):
        if name == "__metadata__" or _is_scale_key(name) or name.endswith("_scale"):
            continue
        if info["dtype"] not in ("BF16", "F16", "F32", "F8_E4M3", "F8_E5M2"):
            continue
        if len(info["shape"]) != 2 or not all(info["shape"]):
            continue
        weight = read_tensor_raw(path, name, cache)
        key = find_scale_key(header, name) if info["dtype"].startswith("F8") else None
        scale = read_tensor_raw(path, key, cache) if key else (None, None, None)
        yield name, weight, scale


def diagnostics(weight, scale, max_block=512):
    raw, dtype, shape = scale
    kwargs = dict(scale_raw=raw, scale_dtype=dtype, scale_shape=shape)
    rows = analyze_tensor(*weight, out_axis=1, **kwargs)
    columns = analyze_tensor(*weight, out_axis=0, **kwargs)
    corruption = inspect_raw_corruption(*weight, **kwargs)
    values = decode_tensor_to_f32(*weight, **kwargs)
    rank = randomized_svd_rank(values, max_block=max_block)
    return dict(rows=rows, columns=columns, corruption=corruption, rank=rank)


def json_safe(value):
    """Match serde_json's null for nonfinite floating-point values."""
    if isinstance(value, dict):
        return {k: json_safe(v) for k, v in value.items()}
    if isinstance(value, np.ndarray):
        if value.dtype.kind == "f" and not np.isfinite(value).all():
            return [json_safe(v) for v in value.tolist()]
        return value.tolist()
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def reference(path, max_block=512):
    return {
        name: json_safe(diagnostics(weight, scale, max_block))
        for name, weight, scale in matrices(path)
    }


if __name__ == "__main__":
    print(json.dumps(reference(Path(sys.argv[1])), allow_nan=False, separators=(",", ":")))
