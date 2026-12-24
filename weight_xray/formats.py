"""
Bit-level numeric format utilities for weight-xray.

Supports bit-exact +0.0 and -0.0 detection across:
  - BF16 / F16: (u16 & 0x7FFF) == 0
  - F32:        (u32 & 0x7FFFFFFF) == 0
  - F8_E4M3 / F8_E5M2: (u8 & 0x7F) == 0
  - Packed MXFP4 / NVFP4 (U8 or I8 E2M1): (nibble & 0x7) == 0

Also provides:
  - Sibling weight_scale (F8_E4M3 / F8_E5M2 / UE8M0) zero-scale effective-dead check.
  - Near-zero dying-neuron diagnostics (per-neuron RMS, max_abs, quantiles).
  - Pure-NumPy BF16/F16/FP8/MXFP4 dequantization & MXFP4 row quantization helpers.
  - Strictly layer-weighted unbiased aggregation helpers.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

# OCP E2M1 lookup table indexed by 4-bit nibble (bit3=sign, bits2..0=exp/mant)
E2M1_LUT = np.array(
    [
        0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
        -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
    ],
    dtype=np.float32,
)

SUPPORTED_DTYPES = ("BF16", "F16", "F32", "F8_E4M3", "F8_E5M2", "U8", "I8")
QUANTIZED_PACKED_DTYPES = ("U8", "I8")
ALLOWED_TRELLIS_DTYPES = frozenset(
    {"U8", "I8", "U16", "I16", "U32", "I32", "F16", "BF16", "F32", "F8_E4M3", "F8_E5M2"}
)


def ceil_mult(x: int, m: int) -> int:
    """Round non-negative integer x up to the nearest multiple of m."""
    if m <= 1:
        return int(x)
    return ((int(x) + int(m) - 1) // int(m)) * int(m)


def bytes_per_element(dtype: str) -> float:
    """Return effective bytes per logical element."""
    if dtype in ("BF16", "F16"):
        return 2.0
    if dtype == "F32":
        return 4.0
    if dtype in ("F8_E4M3", "F8_E5M2"):
        return 1.0
    if dtype in ("U8", "I8"):
        return 0.5
    raise ValueError(f"Unsupported dtype: {dtype}")


def bf16_u16_to_f32(arr_u16: np.ndarray) -> np.ndarray:
    """Convert raw uint16 BF16 array to float32."""
    return (arr_u16.astype(np.uint32) << 16).view(np.float32)


def f32_to_bf16_u16(arr_f32: np.ndarray) -> np.ndarray:
    """Convert float32 array to raw uint16 BF16 using round-to-nearest-even."""
    f32 = np.asarray(arr_f32, dtype=np.float32)
    u32 = f32.view(np.uint32)
    # Round-to-nearest-even bias on lower 16 bits, preserving NaN/Inf.
    rounding_bias = ((u32 >> 16) & 1) + 0x7FFF
    return ((u32 + rounding_bias) >> 16).astype(np.uint16)


def decode_ue8m0_to_f32(arr_u8: np.ndarray) -> np.ndarray:
    """Decode OCP UE8M0 unsigned exponent bytes to exact float32 scales.

    Values 0..254 map to 2^(u8 - 127), including 0 -> exact float32 subnormal
    2^-127, 127 -> 1.0, and 254 -> 2^127. Value 255 (0xFF) maps to NaN without
    emitting runtime overflow warnings.
    """
    arr = np.asarray(arr_u8)
    u = arr.view(np.uint8) if arr.dtype in (np.uint8, np.int8) else arr.astype(np.uint8)
    is_nan = u == 0xFF
    safe_exp = np.where(is_nan, np.int32(0), u.astype(np.int32) - np.int32(127))
    scales = np.ldexp(np.float32(1.0), safe_exp).astype(np.float32)
    if np.any(is_nan):
        scales = np.where(is_nan, np.float32(np.nan), scales)
    return scales


def dequant_mxfp4(w_u8: np.ndarray, s_u8: np.ndarray) -> np.ndarray:
    """Dequantize packed MXFP4 [..., K//2] + UE8M0 [..., K//32] -> float32 [..., K]."""
    w = np.asarray(w_u8).view(np.uint8)
    s = np.asarray(s_u8).view(np.uint8)
    shape = w.shape
    out_k = shape[-1] * 2
    lo = E2M1_LUT[w & 0x0F]
    hi = E2M1_LUT[(w >> 4) & 0x0F]
    vals = np.empty((*shape[:-1], out_k), dtype=np.float32)
    vals[..., 0::2] = lo
    vals[..., 1::2] = hi
    scales = decode_ue8m0_to_f32(s)
    scales = np.repeat(scales, 32, axis=-1)
    return vals * scales


def quant_mxfp4_rows(mat: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """
    Quantize float32 [..., K] (K multiple of 32) -> (packed_u8 [..., K//2], scale_u8 [..., K//32]).
    Uses OCP MXFP4 round-to-nearest E2M1 with ceiling UE8M0 scale.
    """
    arr = np.asarray(mat, dtype=np.float32)
    if arr.shape[-1] % 32 != 0:
        raise ValueError(f"Last dim must be a multiple of 32, got {arr.shape[-1]}")
    orig_shape = arr.shape
    blocks = arr.reshape(*orig_shape[:-1], orig_shape[-1] // 32, 32)
    amax = np.max(np.abs(blocks), axis=-1)
    safe = np.where(amax > 0, amax / np.float32(6.0), np.float32(1.0))
    exp = np.ceil(np.log2(safe)).astype(np.int32)
    exp = np.where(amax > 0, exp, -127)
    exp = np.clip(exp, -127, 127)
    scale = np.ldexp(np.float32(1.0), exp).astype(np.float32)
    scale_u8 = (exp + 127).astype(np.uint8)

    normed = np.where(amax[..., None] > 0, blocks / scale[..., None], np.float32(0.0))
    mag = np.abs(normed)
    code = (
        (mag >= 0.25).astype(np.uint8)
        + (mag >= 0.75).astype(np.uint8)
        + (mag >= 1.25).astype(np.uint8)
        + (mag >= 1.75).astype(np.uint8)
        + (mag >= 2.50).astype(np.uint8)
        + (mag >= 3.50).astype(np.uint8)
        + (mag >= 5.00).astype(np.uint8)
    )
    sign = (normed < 0).astype(np.uint8) << 3
    nib = (sign | code).reshape(*orig_shape)
    packed = nib[..., 0::2] | (nib[..., 1::2] << 4)
    return np.ascontiguousarray(packed), np.ascontiguousarray(scale_u8)


def decode_fp8_exact(arr_u8: np.ndarray, kind: str) -> np.ndarray:
    """Decode F8_E4M3 (E4M3FN) or F8_E5M2 uint8 array to float32, preserving NaN/Inf."""
    u = np.asarray(arr_u8, dtype=np.uint8)
    sign = np.where((u & 0x80) != 0, np.float32(-1.0), np.float32(1.0))
    if kind == "F8_E4M3":
        exp = ((u >> 3) & 0x0F).astype(np.int32)
        mant = (u & 0x07).astype(np.float32)
        normal = np.ldexp(np.float32(1.0) + mant / np.float32(8.0), exp - 7)
        subnormal = np.ldexp(mant / np.float32(8.0), -6)
        val = np.where(exp == 0, subnormal, normal)
        out = (sign * val).astype(np.float32)
        is_nan = (u & 0x7F) == 0x7F
        if np.any(is_nan):
            out = np.where(is_nan, np.float32(np.nan), out)
        return out
    if kind == "F8_E5M2":
        exp = ((u >> 2) & 0x1F).astype(np.int32)
        mant = (u & 0x03).astype(np.float32)
        normal = np.ldexp(np.float32(1.0) + mant / np.float32(4.0), exp - 15)
        subnormal = np.ldexp(mant / np.float32(4.0), -14)
        val = np.where(exp == 0, subnormal, normal)
        out = (sign * val).astype(np.float32)
        is_inf = ((u & 0x7C) == 0x7C) & ((u & 0x03) == 0)
        is_nan = ((u & 0x7C) == 0x7C) & ((u & 0x03) != 0)
        if np.any(is_inf):
            out = np.where(is_inf, sign * np.float32(np.inf), out)
        if np.any(is_nan):
            out = np.where(is_nan, np.float32(np.nan), out)
        return out
    raise ValueError(f"Unsupported FP8 kind: {kind}")


def _decode_fp8_to_f32(arr_u8: np.ndarray, kind: str) -> np.ndarray:
    """Decode F8_E4M3FN or F8_E5M2 uint8 array to float32."""
    return decode_fp8_exact(arr_u8, kind)


_SCALE_DTYPE_BYTES: dict[str, int] = {
    "F32": 4,
    "F16": 2,
    "BF16": 2,
    "F8_E4M3": 1,
    "F8_E5M2": 1,
    "F8_E8M0": 1,
    "U8": 1,
    "I8": 1,
}

_STANDARD_QUANT_BLOCK_SIZES = (16, 32, 64, 128, 256)


def infer_scale_block_size(target_dim: int, scale_dim: int) -> int | None:
    """Infer block size B >= 1 such that ceil(target_dim / B) == scale_dim.

    Returns None when no valid block size exists (e.g. scale_dim > target_dim).
    Prefers exact power-of-2 divisors, then standard hardware quant block sizes
    (16, 32, 64, 128, 256) for ceiling-padded dimensions, then exact integer
    divisors, then the smallest valid ceiling block size.
    """
    if target_dim <= 0 or scale_dim <= 0 or scale_dim > target_dim:
        return None
    if scale_dim == target_dim:
        return 1
    if scale_dim == 1:
        return target_dim
    lo_b = (target_dim + scale_dim - 1) // scale_dim
    hi_b = (target_dim - 1) // (scale_dim - 1)
    if lo_b > hi_b:
        return None
    if target_dim % scale_dim == 0:
        exact = target_dim // scale_dim
        if (exact & (exact - 1)) == 0:
            return exact
        for b in _STANDARD_QUANT_BLOCK_SIZES:
            if lo_b <= b <= hi_b:
                return b
        return exact
    p2 = 1 << (lo_b - 1).bit_length() if lo_b > 1 else 1
    if lo_b <= p2 <= hi_b:
        return p2
    return lo_b


def decode_scale_array(raw: bytes, dtype: str, shape: tuple[int, ...]) -> np.ndarray | None:
    """Decode raw scale tensor bytes (F32/F16/BF16/FP8/UE8M0 U8/I8/F8_E8M0) to float32."""
    elem_bytes = _SCALE_DTYPE_BYTES.get(dtype, 0)
    if elem_bytes <= 0:
        return None
    expected_elems = 1
    for d in shape:
        if int(d) < 0:
            return None
        expected_elems *= int(d)
    if len(raw) < expected_elems * elem_bytes:
        return None
    buf = raw[: expected_elems * elem_bytes]
    shape_t = tuple(int(d) for d in shape)
    if dtype == "F32":
        return np.frombuffer(buf, dtype=np.float32).reshape(shape_t).copy()
    if dtype == "F16":
        return np.frombuffer(buf, dtype=np.float16).reshape(shape_t).astype(np.float32)
    if dtype == "BF16":
        return bf16_u16_to_f32(np.frombuffer(buf, dtype=np.uint16).reshape(shape_t))
    if dtype in ("F8_E4M3", "F8_E5M2"):
        return decode_fp8_exact(np.frombuffer(buf, dtype=np.uint8).reshape(shape_t), dtype)
    if dtype in ("U8", "I8", "F8_E8M0"):
        return decode_ue8m0_to_f32(np.frombuffer(buf, dtype=np.uint8).reshape(shape_t))
    return None


def broadcast_scale_array(sc: np.ndarray, target_shape: tuple[int, ...]) -> np.ndarray | None:
    """Expand/broadcast a scale (or boolean scale mask) array to match target_shape.

    Supports scalar/per-tensor, exact shape, 2D block scales (e.g. [1, 32],
    [128, 128]), non-divisible ceiling-padded dimensions (repeat + slice),
    and 1D row/col scales for 2D weights. Returns None on incompatible shapes.
    """
    if sc.size == 0 or any(int(d) <= 0 for d in target_shape):
        return None
    if sc.size == 1:
        return sc.reshape((1,) * len(target_shape))
    if sc.shape == target_shape:
        return sc
    if sc.ndim == len(target_shape):
        expanded = sc
        for ax in range(len(target_shape)):
            t_d = int(target_shape[ax])
            s_d = int(expanded.shape[ax])
            if s_d == t_d or s_d == 1:
                continue
            rep = infer_scale_block_size(t_d, s_d)
            if rep is None:
                return None
            expanded = np.repeat(expanded, rep, axis=ax)
            if expanded.shape[ax] > t_d:
                sl = [slice(None)] * len(target_shape)
                sl[ax] = slice(0, t_d)
                expanded = expanded[tuple(sl)]
        return expanded
    if sc.ndim == 1 and len(target_shape) == 2:
        if sc.shape[0] == target_shape[0]:
            return sc[:, None]
        if sc.shape[0] == target_shape[1]:
            return sc[None, :]
    return None


def raw_to_f32(raw_bytes: bytes, dtype: str, shape: tuple[int, ...]) -> np.ndarray:
    """Convert raw tensor bytes into float32 numpy array for parity verification."""
    if dtype == "F32":
        return np.frombuffer(raw_bytes, dtype=np.float32).reshape(shape).copy()
    if dtype == "F16":
        return np.frombuffer(raw_bytes, dtype=np.float16).reshape(shape).astype(np.float32)
    if dtype == "BF16":
        u16 = np.frombuffer(raw_bytes, dtype=np.uint16).reshape(shape)
        return bf16_u16_to_f32(u16)
    if dtype in ("F8_E4M3", "F8_E5M2"):
        u8 = np.frombuffer(raw_bytes, dtype=np.uint8).reshape(shape)
        return _decode_fp8_to_f32(u8, dtype)
    raise ValueError(f"Cannot convert dtype {dtype} directly to float32 without scale")


def _compute_near_stats(f32: np.ndarray, out_axis: int, rms_thresh: float) -> dict[str, Any]:
    """Compute per-neuron RMS and max_abs diagnostics along out_axis."""
    if not np.all(np.isfinite(f32)):
        finite = np.isfinite(f32)
        all_finite_neuron = np.all(finite, axis=out_axis)
        safe = np.where(finite, f32, np.float32(0.0))
        abs_f32 = np.abs(safe)
        max_abs = np.where(all_finite_neuron, np.max(abs_f32, axis=out_axis), np.float32(np.inf))
        rms = np.where(
            all_finite_neuron,
            np.sqrt(np.mean(np.square(safe, dtype=np.float32), axis=out_axis, dtype=np.float64)),
            np.float64(np.inf),
        )
    else:
        abs_f32 = np.abs(f32)
        max_abs = np.max(abs_f32, axis=out_axis)
        rms = np.sqrt(np.mean(np.square(f32, dtype=np.float32), axis=out_axis, dtype=np.float64))
    return {
        "rms_thresh": float(rms_thresh),
        "max_abs_lt_1e5": int(np.count_nonzero(max_abs < 1e-5)),
        "max_abs_lt_1e3": int(np.count_nonzero(max_abs < 1e-3)),
        "rms_lt_thresh": int(np.count_nonzero(rms < rms_thresh)),
        "rms_lt_1e4": int(np.count_nonzero(rms < 1e-4)),
        "rms_values": rms,
        "max_abs_values": max_abs,
        "near_thresh_mask": rms < rms_thresh,
        "near_1e3_mask": max_abs < 1e-3,
    }


def _zero_scale_mask(sc_u8: np.ndarray, scale_dtype: str) -> np.ndarray:
    """
    Identify zero-valued scale blocks.
    - F8_E4M3 / F8_E5M2: +0.0 (0x00) and -0.0 (0x80) -> (u8 & 0x7F) == 0.
    - UE8M0 / U8 / I8 / F8_E8M0: unsigned exponent where 0x00 is the minimum exponent (2^-127)
      and 0x80 (128) is normal scale 2.0 -> sc_u8 == 0.
    """
    if scale_dtype in ("F8_E4M3", "F8_E5M2"):
        return (sc_u8 & 0x7F) == 0
    return sc_u8 == 0


def _zero_scale_mask_from_raw(
    scale_raw: bytes,
    scale_dtype: str,
    scale_shape: tuple[int, ...],
) -> np.ndarray | None:
    """Parse raw scale bytes into a boolean zero-scale mask without raising on truncated input."""
    elem_bytes = _SCALE_DTYPE_BYTES.get(scale_dtype, 0)
    if elem_bytes <= 0:
        return None
    expected_elems = 1
    for d in scale_shape:
        if int(d) < 0:
            return None
        expected_elems *= int(d)
    if len(scale_raw) < expected_elems * elem_bytes:
        return None
    buf = scale_raw[: expected_elems * elem_bytes]
    if scale_dtype in ("F8_E4M3", "F8_E5M2", "U8", "I8", "F8_E8M0"):
        sc_u8 = np.frombuffer(buf, dtype=np.uint8).reshape(scale_shape)
        return _zero_scale_mask(sc_u8, scale_dtype)
    if scale_dtype == "F32":
        return np.frombuffer(buf, dtype=np.float32).reshape(scale_shape) == 0.0
    if scale_dtype in ("F16", "BF16"):
        return (np.frombuffer(buf, dtype=np.uint16).reshape(scale_shape) & 0x7FFF) == 0
    return None


def analyze_tensor(
    raw_bytes: bytes,
    dtype: str,
    shape: tuple[int, ...] | list[int],
    out_axis: int = 0,
    scale_raw: bytes | None = None,
    scale_dtype: str | None = None,
    scale_shape: tuple[int, ...] | list[int] | None = None,
    rms_thresh: float = 1e-4,
    keep_masks: bool = True,
) -> dict[str, Any]:
    """
    Forensic dead-neuron analysis of a 2D weight matrix.

    Axis convention (PyTorch Linear [out_features, in_features]):
      - down_proj / w2: shape [hidden, intermediate] -> out_axis=0 (neurons are columns)
      - up_proj / w1:   shape [intermediate, hidden] -> out_axis=1 (neurons are rows)
    """
    shape_t = tuple(int(s) for s in shape)
    if len(shape_t) != 2:
        raise ValueError(f"Expected 2D matrix, got shape {shape_t}")

    near_stats: dict[str, Any] | None = None
    scale_stats: dict[str, Any] | None = None
    eff_dtype = dtype

    if dtype == "BF16":
        arr = np.frombuffer(raw_bytes, dtype=np.uint16).reshape(shape_t)
        pos_z = arr == 0x0000
        neg_z = arr == 0x8000
        is_z = (arr & 0x7FFF) == 0
        eff_shape = shape_t
        bpe = 2.0
        f32 = bf16_u16_to_f32(arr)
        near_stats = _compute_near_stats(f32, out_axis, rms_thresh)
    elif dtype == "F16":
        arr = np.frombuffer(raw_bytes, dtype=np.uint16).reshape(shape_t)
        pos_z = arr == 0x0000
        neg_z = arr == 0x8000
        is_z = (arr & 0x7FFF) == 0
        eff_shape = shape_t
        bpe = 2.0
        f32 = np.frombuffer(raw_bytes, dtype=np.float16).reshape(shape_t).astype(np.float32)
        near_stats = _compute_near_stats(f32, out_axis, rms_thresh)
    elif dtype == "F32":
        arr = np.frombuffer(raw_bytes, dtype=np.uint32).reshape(shape_t)
        pos_z = arr == 0x00000000
        neg_z = arr == 0x80000000
        is_z = (arr & 0x7FFFFFFF) == 0
        eff_shape = shape_t
        bpe = 4.0
        f32 = np.frombuffer(raw_bytes, dtype=np.float32).reshape(shape_t)
        near_stats = _compute_near_stats(f32, out_axis, rms_thresh)
    elif dtype in ("F8_E4M3", "F8_E5M2"):
        arr = np.frombuffer(raw_bytes, dtype=np.uint8).reshape(shape_t)
        pos_z = arr == 0x00
        neg_z = arr == 0x80
        is_z = (arr & 0x7F) == 0
        eff_shape = shape_t
        bpe = 1.0
    elif dtype in ("U8", "I8"):
        # Packed MXFP4 / NVFP4 E2M1: 2 nibbles per byte along axis 1.
        # View I8 as U8 so bit masks work identically without signed shift bugs.
        arr = np.frombuffer(raw_bytes, dtype=np.uint8).reshape(shape_t)
        lo = arr & 0x0F
        hi = (arr >> 4) & 0x0F
        unpacked = np.empty((shape_t[0], shape_t[1] * 2), dtype=np.uint8)
        unpacked[:, 0::2] = lo
        unpacked[:, 1::2] = hi
        pos_z = unpacked == 0x0
        neg_z = unpacked == 0x8
        is_z = (unpacked & 0x7) == 0
        eff_shape = unpacked.shape
        bpe = 0.5
        eff_dtype = dtype
    else:
        raise ValueError(f"Unsupported dtype: {dtype}")

    n_elems = int(is_z.size)
    n_pos_z = int(np.count_nonzero(pos_z))
    n_neg_z = int(np.count_nonzero(neg_z))
    n_z = int(np.count_nonzero(is_z))

    dead_mask = np.all(is_z, axis=out_axis)
    n_neurons = int(dead_mask.size)
    n_dead_neurons = int(np.count_nonzero(dead_mask))

    n_blocks = n_neurons // 32
    dead_blocks = 0
    if n_blocks > 0:
        dead_blocks = int(
            np.count_nonzero(np.all(dead_mask[: n_blocks * 32].reshape(n_blocks, 32), axis=1))
        )

    eff_dead_mask = dead_mask
    eff_dead_neurons = n_dead_neurons
    if (
        dtype in ("U8", "I8", "F8_E4M3", "F8_E5M2")
        and scale_raw is not None
        and scale_shape is not None
        and scale_dtype in _SCALE_DTYPE_BYTES
    ):
        sc_shape_t = tuple(int(s) for s in scale_shape)
        sc_z = _zero_scale_mask_from_raw(scale_raw, scale_dtype, sc_shape_t)
        if sc_z is not None:
            z_blocks = int(np.count_nonzero(sc_z))
            tot_blocks = int(sc_z.size)
            sc_z_exp = broadcast_scale_array(sc_z, eff_shape)
            matched_shape = sc_z_exp is not None
            if sc_z_exp is not None:
                eff_dead_mask = np.all(is_z | sc_z_exp, axis=out_axis)
                eff_dead_neurons = int(np.count_nonzero(eff_dead_mask))
                if dtype in ("F8_E4M3", "F8_E5M2"):
                    sc_f32 = decode_scale_array(scale_raw, scale_dtype, sc_shape_t)
                    if sc_f32 is not None:
                        sc_f32_exp = broadcast_scale_array(sc_f32, eff_shape)
                        if sc_f32_exp is not None:
                            fp8_f32 = decode_fp8_exact(arr, dtype) * sc_f32_exp
                            near_stats = _compute_near_stats(fp8_f32, out_axis, rms_thresh)
            scale_stats = {
                "scale_dtype": scale_dtype,
                "scale_shape": list(sc_shape_t),
                "matched_shape": matched_shape,
                "zero_scale_blocks": z_blocks,
                "total_scale_blocks": tot_blocks,
                "effective_dead_neurons": eff_dead_neurons,
            }

    dead_bytes = int(round(n_dead_neurons * eff_shape[out_axis] * bpe))
    rec: dict[str, Any] = {
        "dtype": eff_dtype,
        "raw_shape": list(shape_t),
        "eff_shape": list(eff_shape),
        "out_axis": out_axis,
        "total_bytes": len(raw_bytes),
        "total_elems": n_elems,
        "pos_zero_elems": n_pos_z,
        "neg_zero_elems": n_neg_z,
        "zero_elems": n_z,
        "neurons": n_neurons,
        "dead_neurons": n_dead_neurons,
        "effective_dead_neurons": eff_dead_neurons,
        "blocks32": n_blocks,
        "dead_blocks32": dead_blocks,
        "dead_bytes": dead_bytes,
    }
    if keep_masks:
        rec["dead_mask"] = dead_mask
        rec["effective_dead_mask"] = eff_dead_mask
    if near_stats is not None:
        if not keep_masks:
            near_stats = {
                k: v for k, v in near_stats.items() if k not in ("near_thresh_mask", "near_1e3_mask")
            }
        rec["near_stats"] = near_stats
    if scale_stats is not None:
        rec["scale_stats"] = scale_stats
    return rec


DEAD_KEYS = ("dead_neurons", "dead_neuron_pct", "effective_dead_neurons", "effective_dead_neuron_pct")
NOT_MEASURABLE = "not measurable"


def fmt_pct(value: Any, digits: int = 4) -> str:
    """Format a percentage; None means the format does not allow measuring it."""
    return NOT_MEASURABLE if value is None else f"{float(value):.{digits}f}%"


def summarize_records(recs: list[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate a list of per-tensor analysis records."""
    tot_elems = sum(r["total_elems"] for r in recs)
    tot_pos = sum(r["pos_zero_elems"] for r in recs)
    tot_neg = sum(r["neg_zero_elems"] for r in recs)
    tot_z = sum(r["zero_elems"] for r in recs)
    tot_neu = sum(r["neurons"] for r in recs)
    measurable = all(r["dead_neurons"] is not None for r in recs)
    tot_dead = sum(r["dead_neurons"] for r in recs) if measurable else 0
    tot_eff_dead = sum(r["effective_dead_neurons"] for r in recs) if measurable else 0
    tot_blk = sum(r["blocks32"] for r in recs)
    tot_dblk = sum(r["dead_blocks32"] for r in recs)
    tot_bytes = sum(r["total_bytes"] for r in recs)
    tot_dbytes = sum(r["dead_bytes"] for r in recs) if measurable else 0

    out: dict[str, Any] = {
        "sampled_tensors": len(recs),
        "total_bytes": tot_bytes,
        "dead_bytes": tot_dbytes,
        "total_elems": tot_elems,
        "pos_zero_elems": tot_pos,
        "neg_zero_elems": tot_neg,
        "zero_elems": tot_z,
        "zero_elem_pct": (100.0 * tot_z / tot_elems) if tot_elems else 0.0,
        "neg_zero_share_pct": (100.0 * tot_neg / tot_z) if tot_z else 0.0,
        "neurons": tot_neu,
        "dead_neurons": tot_dead,
        "dead_neuron_pct": (100.0 * tot_dead / tot_neu) if tot_neu else 0.0,
        "effective_dead_neurons": tot_eff_dead,
        "effective_dead_neuron_pct": (100.0 * tot_eff_dead / tot_neu) if tot_neu else 0.0,
        "blocks32": tot_blk,
        "dead_blocks32": tot_dblk,
        "dead_block32_pct": (100.0 * tot_dblk / tot_blk) if tot_blk else 0.0,
    }
    if not measurable:
        for key in ("dead_bytes", *DEAD_KEYS):
            out[key] = None

    near_recs = [r for r in recs if "near_stats" in r]
    if near_recs:
        near_neu = sum(r["neurons"] for r in near_recs)
        lt1e5 = sum(r["near_stats"]["max_abs_lt_1e5"] for r in near_recs)
        lt1e3 = sum(r["near_stats"]["max_abs_lt_1e3"] for r in near_recs)
        rms_t = sum(r["near_stats"]["rms_lt_thresh"] for r in near_recs)
        rms_1e4 = sum(r["near_stats"]["rms_lt_1e4"] for r in near_recs)
        rms_thresh = near_recs[0]["near_stats"]["rms_thresh"]
        all_rms = np.concatenate([r["near_stats"]["rms_values"] for r in near_recs])
        all_max = np.concatenate([r["near_stats"]["max_abs_values"] for r in near_recs])
        fin_rms = all_rms[np.isfinite(all_rms)]
        fin_max = all_max[np.isfinite(all_max)]
        out["near_zero"] = {
            "tensors": len(near_recs),
            "neurons": near_neu,
            "rms_thresh": rms_thresh,
            "max_abs_lt_1e5": lt1e5,
            "max_abs_lt_1e5_pct": (100.0 * lt1e5 / near_neu) if near_neu else 0.0,
            "max_abs_lt_1e3": lt1e3,
            "max_abs_lt_1e3_pct": (100.0 * lt1e3 / near_neu) if near_neu else 0.0,
            "rms_lt_thresh": rms_t,
            "rms_lt_thresh_pct": (100.0 * rms_t / near_neu) if near_neu else 0.0,
            "rms_lt_1e4": rms_1e4,
            "rms_lt_1e4_pct": (100.0 * rms_1e4 / near_neu) if near_neu else 0.0,
            "rms_quantiles": {
                "min": float(np.min(fin_rms)) if fin_rms.size else 0.0,
                "p01": float(np.percentile(fin_rms, 1)) if fin_rms.size else 0.0,
                "p05": float(np.percentile(fin_rms, 5)) if fin_rms.size else 0.0,
                "p50": float(np.percentile(fin_rms, 50)) if fin_rms.size else 0.0,
                "p95": float(np.percentile(fin_rms, 95)) if fin_rms.size else 0.0,
            },
            "max_abs_quantiles": {
                "min": float(np.min(fin_max)) if fin_max.size else 0.0,
                "p01": float(np.percentile(fin_max, 1)) if fin_max.size else 0.0,
                "p05": float(np.percentile(fin_max, 5)) if fin_max.size else 0.0,
                "p50": float(np.percentile(fin_max, 50)) if fin_max.size else 0.0,
                "p95": float(np.percentile(fin_max, 95)) if fin_max.size else 0.0,
            },
        }

    sc_recs = [r["scale_stats"] for r in recs if "scale_stats" in r]
    if sc_recs:
        zb = sum(s["zero_scale_blocks"] for s in sc_recs)
        tb = sum(s["total_scale_blocks"] for s in sc_recs)
        out["scale_stats"] = {
            "tensors_with_scale": len(sc_recs),
            "matched_shape_tensors": sum(1 for s in sc_recs if s["matched_shape"]),
            "zero_scale_blocks": zb,
            "total_scale_blocks": tb,
            "zero_scale_pct": (100.0 * zb / tb) if tb else 0.0,
            "sample_scale_shape": sc_recs[0]["scale_shape"],
            "sample_scale_dtype": sc_recs[0]["scale_dtype"],
        }

    return out


def compute_layer_weighted_summary(per_layer: list[dict[str, Any]]) -> dict[str, Any]:
    """
    Compute strictly unbiased layer-weighted dead/effective-dead/near-zero percentages.

    When Phase 2 escalates hot layers to more sampled experts than cold layers,
    a naive pooled ratio (sum(dead_sampled) / sum(neurons_sampled)) overweights
    hot layers by 4x-8x. This function weights each layer by its total neuron
    capacity (total_experts * neurons_per_expert), never by how many experts
    happened to be sampled.
    """
    if not per_layer:
        return {
            "dead_neuron_pct": 0.0,
            "effective_dead_neuron_pct": 0.0,
            "near_zero_rms_pct": None,
            "zero_elem_pct": 0.0,
            "total_est_neurons": 0,
            "est_dead_neurons": 0.0,
            "est_effective_dead_neurons": 0.0,
            "est_near_zero_neurons": None,
            "naive_pooled_dead_pct": 0.0,
            "sampling_bias_pp": 0.0,
        }

    total_weight = 0.0
    w_dead = 0.0
    w_eff = 0.0
    w_zelem = 0.0
    w_near = 0.0
    near_weight = 0.0

    pooled_dead = 0
    pooled_neu = 0
    measurable = all(layer.get("dead_neuron_pct", 0.0) is not None for layer in per_layer)

    for layer in per_layer:
        sampled_e = max(1, int(layer.get("sampled_experts", 1)))
        total_e = max(1, int(layer.get("total_experts", sampled_e)))
        n_per_e = float(layer.get("neurons", 0)) / sampled_e
        layer_weight = n_per_e * total_e
        if layer_weight <= 0:
            continue

        total_weight += layer_weight
        if measurable:
            w_dead += layer_weight * (float(layer.get("dead_neuron_pct", 0.0)) / 100.0)
            w_eff += layer_weight * (float(layer.get("effective_dead_neuron_pct", layer.get("dead_neuron_pct", 0.0))) / 100.0)
        w_zelem += layer_weight * (float(layer.get("zero_elem_pct", 0.0)) / 100.0)

        nz = layer.get("near_zero")
        if nz is not None:
            near_weight += layer_weight
            w_near += layer_weight * (float(nz.get("rms_lt_thresh_pct", nz.get("rms_lt_1e4_pct", 0.0))) / 100.0)

        pooled_dead += int(layer.get("dead_neurons") or 0)
        pooled_neu += int(layer.get("neurons", 0))

    unbiased_dead_pct = (100.0 * w_dead / total_weight) if total_weight > 0 else 0.0
    unbiased_eff_pct = (100.0 * w_eff / total_weight) if total_weight > 0 else 0.0
    unbiased_zelem_pct = (100.0 * w_zelem / total_weight) if total_weight > 0 else 0.0
    unbiased_near_pct = (100.0 * w_near / near_weight) if near_weight > 0 else None
    naive_pooled_dead_pct = (100.0 * pooled_dead / pooled_neu) if pooled_neu > 0 else 0.0

    out = {
        "dead_neuron_pct": round(unbiased_dead_pct, 6),
        "effective_dead_neuron_pct": round(unbiased_eff_pct, 6),
        "near_zero_rms_pct": round(unbiased_near_pct, 6) if unbiased_near_pct is not None else None,
        "zero_elem_pct": round(unbiased_zelem_pct, 6),
        "total_est_neurons": int(round(total_weight)),
        "est_dead_neurons": round(w_dead, 1),
        "est_effective_dead_neurons": round(w_eff, 1),
        "est_near_zero_neurons": round(w_near, 1) if near_weight > 0 else None,
        "naive_pooled_dead_pct": round(naive_pooled_dead_pct, 6),
        "sampling_bias_pp": round(naive_pooled_dead_pct - unbiased_dead_pct, 6),
    }
    if not measurable:
        for key in (
            "dead_neuron_pct",
            "effective_dead_neuron_pct",
            "est_dead_neurons",
            "est_effective_dead_neurons",
            "naive_pooled_dead_pct",
            "sampling_bias_pp",
        ):
            out[key] = None
    return out


def compute_savings_breakdown(
    layer_alive_widths: list[dict[str, Any]],
    bytes_per_neuron_factor: float = 1.0,
    layers_total: int | None = None,
) -> dict[str, Any]:
    """
    Given per-layer list of dicts with:
      {"layer": int, "total_width": int, "alive_widths": list[int], "bytes_per_neuron": float,
       optional "total_experts": int}
    compute theoretical byte savings for:
      - unaligned
      - ragged_32 / ragged_128
      - uniform_32 / uniform_128
    plus an explicit warning when outlier experts eat uniform savings.
    When total_experts > len(alive_widths) or layers_total > scanned layers,
    savings are extrapolated linearly to the full model's down_proj/w2 matrices.
    """
    tot_bytes = 0.0
    unaligned_saved = 0.0
    rag32_saved = 0.0
    rag128_saved = 0.0
    uni32_saved = 0.0
    uni128_saved = 0.0
    n_scanned_layers = 0
    extrapolated_experts = False

    outlier_layers: list[dict[str, Any]] = []
    for item in layer_alive_widths:
        orig_w = int(item["total_width"])
        alives = [int(a) for a in item["alive_widths"]]
        if not alives or orig_w <= 0:
            continue
        n_scanned_layers += 1
        bpn = float(item["bytes_per_neuron"]) * bytes_per_neuron_factor
        n_e = len(alives)
        tot_e = int(item.get("total_experts") or n_e)
        if tot_e > n_e:
            extrapolated_experts = True
        exp_scale = float(tot_e) / float(n_e)
        full_layer = orig_w * n_e * bpn
        tot_bytes += full_layer * exp_scale

        keep_unaligned = sum(alives)
        keep_r32 = sum(max(32, ceil_mult(a, 32)) if a > 0 else 0 for a in alives)
        keep_r128 = sum(max(128, ceil_mult(a, 128)) if a > 0 else 0 for a in alives)
        max_a = max(alives)
        keep_u32 = (max(32, ceil_mult(max_a, 32)) if max_a > 0 else 0) * n_e
        keep_u128 = (max(128, ceil_mult(max_a, 128)) if max_a > 0 else 0) * n_e

        unaligned_saved += max(0.0, full_layer - keep_unaligned * bpn) * exp_scale
        r32_s = max(0.0, full_layer - keep_r32 * bpn) * exp_scale
        r128_s = max(0.0, full_layer - keep_r128 * bpn) * exp_scale
        u32_s = max(0.0, full_layer - keep_u32 * bpn) * exp_scale
        u128_s = max(0.0, full_layer - keep_u128 * bpn) * exp_scale

        rag32_saved += r32_s
        rag128_saved += r128_s
        uni32_saved += u32_s
        uni128_saved += u128_s

        if r128_s > 0 and (u128_s / r128_s) < 0.7:
            outlier_layers.append(
                {
                    "layer": item.get("layer"),
                    "mean_alive": round(sum(alives) / n_e, 1),
                    "max_alive": max_a,
                    "uniform_128_retention_pct": round(100.0 * u128_s / r128_s, 1),
                }
            )

    extrapolated_layers = bool(layers_total is not None and n_scanned_layers > 0 and int(layers_total) > n_scanned_layers)
    if extrapolated_layers:
        layer_scale = float(int(layers_total)) / float(n_scanned_layers)
        tot_bytes *= layer_scale
        unaligned_saved *= layer_scale
        rag32_saved *= layer_scale
        rag128_saved *= layer_scale
        uni32_saved *= layer_scale
        uni128_saved *= layer_scale

    is_extrapolated = extrapolated_experts or extrapolated_layers
    scope = "extrapolated_down_proj" if is_extrapolated else "exact_down_proj"

    gib = float(1024 ** 3)
    warning = None
    if rag128_saved > 0 and (uni128_saved / rag128_saved) < 0.75:
        lost_pct = 100.0 * (1.0 - uni128_saved / rag128_saved)
        warning = (
            f"Outlier experts eat {lost_pct:.1f}% of uniform-128 savings "
            f"({uni128_saved / gib:.3f} GiB uniform vs {rag128_saved / gib:.3f} GiB ragged). "
            "Use --layout ragged to retain 97-99% of theoretical savings."
        )

    return {
        "scope": scope,
        "extrapolated": is_extrapolated,
        "total_bytes": int(round(tot_bytes)),
        "total_gib": round(tot_bytes / gib, 4),
        "unaligned_bytes": int(round(unaligned_saved)),
        "unaligned_gib": round(unaligned_saved / gib, 4),
        "ragged_32_bytes": int(round(rag32_saved)),
        "ragged_32_gib": round(rag32_saved / gib, 4),
        "ragged_128_bytes": int(round(rag128_saved)),
        "ragged_128_gib": round(rag128_saved / gib, 4),
        "uniform_32_bytes": int(round(uni32_saved)),
        "uniform_32_gib": round(uni32_saved / gib, 4),
        "uniform_128_bytes": int(round(uni128_saved)),
        "uniform_128_gib": round(uni128_saved / gib, 4),
        "ragged_128_retention_pct": round(100.0 * rag128_saved / unaligned_saved, 2) if unaligned_saved > 0 else 100.0,
        "uniform_128_retention_pct": round(100.0 * uni128_saved / unaligned_saved, 2) if unaligned_saved > 0 else 100.0,
        "outlier_warning": warning,
        "outlier_layers": outlier_layers[:8],
    }


def _vector_to_f32(raw_bytes: bytes, dtype: str) -> np.ndarray:
    if dtype == "F16":
        return np.frombuffer(raw_bytes, dtype=np.float16).astype(np.float32)
    if dtype == "BF16":
        return bf16_u16_to_f32(np.frombuffer(raw_bytes, dtype=np.uint16))
    if dtype == "F32":
        return np.frombuffer(raw_bytes, dtype=np.float32).copy()
    if dtype in ("F8_E4M3", "F8_E5M2"):
        return _decode_fp8_to_f32(np.frombuffer(raw_bytes, dtype=np.uint8), dtype)
    return np.frombuffer(raw_bytes, dtype=np.uint16).astype(np.float32)


def analyze_trellis_tensor(
    trellis_raw: bytes,
    trellis_dtype: str,
    trellis_shape: tuple[int, ...] | list[int],
    svh_raw: bytes | None = None,
    svh_dtype: str | None = None,
    suh_raw: bytes | None = None,
    suh_dtype: str | None = None,
    scale_raw: bytes | None = None,
    scale_dtype: str | None = None,
    rms_thresh: float = 1e-4,
) -> dict[str, Any]:
    """
    Inspect EXL3 / FITQ trellis-quantized linear weights.

    EXL3 stores trellis codes between Hadamard rotations, with the diagonal
    scales svh and suh. Neither scale tells which neurons are dead: svh sits on
    the other side of down_proj, and suh does not match the dead neurons of the
    source weights either. Dead-neuron fields are therefore None ("not
    measurable"), never 0. The svh/suh zero counts are reported as raw facts.
    """
    if trellis_dtype not in ALLOWED_TRELLIS_DTYPES:
        raise ValueError(
            f"Unsupported trellis_dtype '{trellis_dtype}'. "
            f"Allowed safetensors dtypes: {', '.join(sorted(ALLOWED_TRELLIS_DTYPES))}"
        )
    shape_t = tuple(int(s) for s in trellis_shape)
    if trellis_dtype in ("U16", "I16"):
        t_u = np.frombuffer(trellis_raw, dtype=np.uint16)
    elif trellis_dtype in ("U8", "I8"):
        t_u = np.frombuffer(trellis_raw, dtype=np.uint8)
    elif trellis_dtype in ("U32", "I32"):
        t_u = np.frombuffer(trellis_raw, dtype=np.uint32)
    else:
        t_u = np.frombuffer(trellis_raw, dtype=np.uint16)

    n_words = int(t_u.size)
    zero_words = int(np.count_nonzero(t_u == 0))
    # View trellis as 16-element or row-aligned blocks to detect dead tiles
    block_size = 16
    if len(shape_t) >= 2 and shape_t[-1] >= 1:
        block_size = int(shape_t[-1])
    n_blocks = n_words // max(1, block_size)
    dead_blocks = 0
    block_norms: np.ndarray | None = None
    if n_blocks > 0:
        blocks = t_u[: n_blocks * block_size].reshape(n_blocks, block_size)
        dead_blocks = int(np.count_nonzero(np.all(blocks == 0, axis=1)))
        # Normalized bit-activity / magnitude proxy per trellis block (0.0 when dead)
        sample_blocks = blocks[: min(n_blocks, 4096)].astype(np.float32)
        denom = float(np.iinfo(t_u.dtype).max) if np.issubdtype(t_u.dtype, np.integer) else 1.0
        block_norms = np.sqrt(np.mean((sample_blocks / denom) ** 2, axis=1))

    svh_zeros = 0
    svh_len = 0
    svh_near = 0
    if svh_raw is not None and svh_dtype is not None:
        svh = _vector_to_f32(svh_raw, svh_dtype)
        svh_len = int(svh.size)
        svh_zeros = int(np.count_nonzero(svh == 0.0))
        svh_near = int(np.count_nonzero(np.abs(svh) < rms_thresh))

    suh_zeros = 0
    suh_len = 0
    suh_near = 0
    if suh_raw is not None and suh_dtype is not None:
        suh = _vector_to_f32(suh_raw, suh_dtype)
        suh_len = int(suh.size)
        suh_zeros = int(np.count_nonzero(suh == 0.0))
        suh_near = int(np.count_nonzero(np.abs(suh) < rms_thresh))

    zero_scales = 0
    total_scales = 0
    if scale_raw is not None and scale_dtype is not None:
        sc = _vector_to_f32(scale_raw, scale_dtype)
        total_scales = int(sc.size)
        zero_scales = int(np.count_nonzero(sc == 0.0))

    n_channels = svh_len if svh_len > 0 else max(1, n_blocks)

    rec_norm_mean = float(np.mean(block_norms)) if block_norms is not None and block_norms.size else 0.0
    rec_norm_p05 = float(np.percentile(block_norms, 5)) if block_norms is not None and block_norms.size else 0.0

    rec: dict[str, Any] = {
        "dtype": f"TRELLIS_{trellis_dtype}",
        "raw_shape": list(shape_t),
        "eff_shape": list(shape_t),
        "out_axis": 0,
        "total_bytes": len(trellis_raw) + (len(svh_raw) if svh_raw else 0) + (len(suh_raw) if suh_raw else 0),
        "total_elems": n_words,
        "pos_zero_elems": zero_words,
        "neg_zero_elems": 0,
        "zero_elems": zero_words,
        "neurons": n_channels,
        "dead_neurons": None,
        "effective_dead_neurons": None,
        "blocks32": n_blocks,
        "dead_blocks32": dead_blocks,
        "dead_bytes": None,
        "trellis_stats": {
            "dead_blocks": dead_blocks,
            "total_blocks": n_blocks,
            "dead_block_pct": round(100.0 * dead_blocks / n_blocks, 6) if n_blocks else 0.0,
            "svh_zero_channels": svh_zeros,
            "svh_total_channels": svh_len,
            "svh_near_zero_channels": svh_near,
            "suh_zero_channels": suh_zeros,
            "suh_total_channels": suh_len,
            "suh_near_zero_channels": suh_near,
            "zero_scales": zero_scales,
            "total_scales": total_scales,
            "block_norm_mean": round(rec_norm_mean, 6),
            "block_norm_p05": round(rec_norm_p05, 6),
        },
    }
    return rec
