"""
Deterministic 7-scan forensic health suite for open-weight LLMs (weight-xray v0.3).

Pure NumPy + Python stdlib only. Zero full shard downloads on Hugging Face repos
(streams via HTTP Range with strict byte caps). Preserves all v0.2 safety caps.

Checks:
  1. outliers         - Outlier / kurtosis quant-killer channels
  2. moe_routers      - Collapsed or collinear MoE routers (SKIP on dense)
  3. quant_corruption - NaN/Inf, subnormal floods, saturated blocks, low-bit sensitive headers
  4. norm_gammas      - RMSNorm / LayerNorm gamma explosions, dead/neg gammas (Gemma 1+w aware)
  5. effective_rank   - Pure-NumPy randomized SVD stable rank & 99%-energy rank ratio
  6. aux_modules      - Bundled MTP/drafter & vision/mmproj health (SKIP when absent)
  7. vram_fit         - Header-only (<2 MB) exact VRAM & 8K/32K/128K KV card-fit receipt
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from datetime import datetime, timezone
import html
import math
from pathlib import Path
import re
import time
from typing import Any

import numpy as np

from . import __version__
from .arch import detect_model_plan, find_scale_key
from .formats import (
    ALLOWED_TRELLIS_DTYPES,
    E2M1_LUT,
    bf16_u16_to_f32,
    broadcast_scale_array,
    decode_fp8_exact,
    decode_scale_array,
    decode_ue8m0_to_f32,
    infer_scale_block_size,
)
from .gguf import (
    DECODABLE_GGUF_TYPES,
    GGML_BLOCK_INFO,
    decode_gguf_to_f32,
    group_split_ggufs,
    merge_gguf_headers,
    parse_gguf_local,
    parse_gguf_remote,
)
from .hf_range import (
    BudgetExceededError,
    ByteTracker,
    GatedRepoError,
    HFRangeClient,
    RepoNotFoundError,
    gb_to_cap_bytes,
)
from .safetensors_io import (
    load_local_safetensors_index,
    parse_safetensors_header,
    read_tensor_slice_raw,
    resolve_shard_path,
)

CARD_CLASSES_GB = (16, 24, 32, 48, 96, 128)
SPARK_2X_NODE_CAPACITY_GB = 128.0
SPARK_2X_NODE_USABLE_UMA_GIB = 121.0
SPARK_2X_ROCE_STAGING_GIB = 2.0
CONTEXT_LENGTHS = (8192, 32768, 131072)

_LAYER_NUM_RE = re.compile(r"(?:^|\.)(?:layers|blocks|h|blk)\.(\d+)\.")
_SCALE_SUFFIXES = (
    ".weight_scale",
    ".weight_scale_2",
    ".weight_scale_inv",
    ".weight_global_scale",
    ".input_global_scale",
    ".activation_scale",
    "_activation_scale",
    "_scale_inv",
    ".qscale_weight",
    ".scale",
    ".scale_weight",
    ".input_scale",
    ".qscale",
    ".k_scale",
    ".v_scale",
    ".q_scale",
)
_AUX_PREFIX_RE = re.compile(
    r"(?:^|\.)(mtp(?:_layers|_head|\d+)?|eagle\w*|dflash\w*|draft\w*|visual|vision|vision_tower|vision_encoder|vision_model|multi_modal_projector|mmproj\w*|mm_projector|aligner|audio_tower|audio_encoder)(?:\.|$)",
    re.IGNORECASE,
)
_NORM_NAME_RE = re.compile(
    r"(?:^|\.)(?:[\w\.]*(?:layernorm|layer_norm|rmsnorm|rms_norm|norm|ln_f|ln_1|ln_2|attn_norm|ffn_norm|output_norm|q_norm|k_norm|post_norm|pre_norm))\.weight$",
    re.IGNORECASE,
)
_ROUTER_NAME_RE = re.compile(
    r"(?:layers|blocks|h)\.(\d+)\.(?:(?:mlp|block_sparse_moe|mixer|ffn|feed_forward|moe)\.)?(?:gate|router|router\.gate)\.weight$",
    re.IGNORECASE,
)
_GGUF_ROUTER_RE = re.compile(r"^blk\.(\d+)\.ffn_gate_inp\.weight$")
_PROJ_NAME_RE = re.compile(
    r"(?:layers|blocks|h)\.(\d+)\..*?(?:q_proj|k_proj|v_proj|o_proj|qkv_proj|wq|wk|wv|wo|down_proj|up_proj|gate_proj|w1|w2|w3|fc1|fc2|in_proj|out_proj)\.(?:weight|qweight|weight_packed)$",
    re.IGNORECASE,
)
_RANK_PROJ_RE = re.compile(
    r"(?:layers|blocks|h)\.(\d+)\..*?(?:down_proj|up_proj|o_proj|w2|w1|wo|out_proj|fc2)\.(?:weight|qweight|weight_packed)$",
    re.IGNORECASE,
)
_GGUF_PROJ_RE = re.compile(
    r"^blk\.(\d+)\.(?:attn_q|attn_k|attn_v|attn_output|ffn_down|ffn_up|ffn_gate|ffn_down_exps|ffn_up_exps)\.weight$"
)
_GGUF_RANK_RE = re.compile(
    r"^blk\.(\d+)\.(?:attn_output|ffn_down|ffn_up|ffn_down_exps|ffn_up_exps)\.weight$"
)
_GGUF_NORM_RE = re.compile(r"^(?:blk\.\d+\..*norm|output_norm|token_embd_norm).*\.weight$", re.IGNORECASE)

_ST_DTYPE_BYTES = {
    "F64": 8.0,
    "I64": 8.0,
    "U64": 8.0,
    "F32": 4.0,
    "I32": 4.0,
    "U32": 4.0,
    "F16": 2.0,
    "BF16": 2.0,
    "I16": 2.0,
    "U16": 2.0,
    "F8_E4M3": 1.0,
    "F8_E5M2": 1.0,
    "F8_E8M0": 1.0,
    "I8": 1.0,
    "U8": 1.0,
    "BOOL": 1.0,
}

_LOW_BIT_GGUF_SEVERE = frozenset(
    {"Q2_K", "Q3_K", "IQ1_S", "IQ1_M", "IQ2_XXS", "IQ2_XS", "IQ2_S", "IQ3_XXS", "IQ3_S", "TQ1_0", "TQ2_0"}
)
_LOW_BIT_GGUF_4BIT = frozenset({"Q4_0", "Q4_1", "Q4_K", "IQ4_NL", "IQ4_XS", "MXFP4"})


def _is_scale_key(key: str) -> bool:
    kl = key.lower()
    return kl.endswith(_SCALE_SUFFIXES)


def _extract_layer_id(key: str) -> int | None:
    m = _LAYER_NUM_RE.search(key)
    return int(m.group(1)) if m else None


def _pick_even_items(items: list[Any], count: int) -> list[Any]:
    if not items or count <= 0:
        return []
    if count >= len(items):
        return list(items)
    idx = sorted(set(np.linspace(0, len(items) - 1, count, dtype=int).tolist()))
    return [items[i] for i in idx]


def _is_remote_repo(target: str) -> bool:
    p = Path(target)
    if p.exists():
        return False
    return "/" in target and not target.startswith(("/", ".", "~"))


def _escape_md_text(val: Any) -> str:
    """Escape HTML angle brackets so Markdown output cannot inject raw HTML/XSS."""
    return html.escape(str(val), quote=False)


# =====================================================================
# Exact Numeric Decoders & Corruption Bit-Level Scanners
# =====================================================================
# decode_fp8_exact is imported and re-exported from .formats for single-source parity.


def inspect_raw_corruption(
    raw: bytes,
    dtype: str,
    shape: tuple[int, ...],
    scale_raw: bytes | None = None,
    scale_dtype: str | None = None,
    scale_shape: tuple[int, ...] | None = None,
) -> dict[str, Any]:
    """
    Bit-exact inspection of a raw tensor slice for NaN, Inf, subnormal floods,
    saturated/clipped blocks, and zero-scale blocks.
    """
    nan_count = 0
    inf_count = 0
    subnormal_count = 0
    saturated_count = 0
    saturated_blocks = 0
    total_blocks = 0
    zero_scale_blocks = 0
    total_scale_blocks = 0
    nonfinite_scale_blocks = 0
    total_elems = 0

    if dtype == "F32":
        n = (len(raw) // 4) * 4
        u = np.frombuffer(raw[:n], dtype=np.uint32)
        total_elems = int(u.size)
        exp = (u >> 23) & 0xFF
        mant = u & 0x7FFFFF
        nan_count = int(np.count_nonzero((exp == 0xFF) & (mant != 0)))
        inf_count = int(np.count_nonzero((exp == 0xFF) & (mant == 0)))
        subnormal_count = int(np.count_nonzero((exp == 0) & (mant != 0)))
    elif dtype == "BF16":
        n = (len(raw) // 2) * 2
        u = np.frombuffer(raw[:n], dtype=np.uint16)
        total_elems = int(u.size)
        exp = u & 0x7F80
        mant = u & 0x007F
        nan_count = int(np.count_nonzero((exp == 0x7F80) & (mant != 0)))
        inf_count = int(np.count_nonzero((exp == 0x7F80) & (mant == 0)))
        subnormal_count = int(np.count_nonzero((exp == 0) & (mant != 0)))
    elif dtype == "F16":
        n = (len(raw) // 2) * 2
        u = np.frombuffer(raw[:n], dtype=np.uint16)
        total_elems = int(u.size)
        exp = u & 0x7C00
        mant = u & 0x03FF
        nan_count = int(np.count_nonzero((exp == 0x7C00) & (mant != 0)))
        inf_count = int(np.count_nonzero((exp == 0x7C00) & (mant == 0)))
        subnormal_count = int(np.count_nonzero((exp == 0) & (mant != 0)))
        saturated_count = int(np.count_nonzero((u & 0x7FFF) == 0x7BFF))
    elif dtype == "F8_E4M3":
        u = np.frombuffer(raw, dtype=np.uint8)
        total_elems = int(u.size)
        nan_count = int(np.count_nonzero((u & 0x7F) == 0x7F))
        saturated_count = int(np.count_nonzero((u & 0x7F) == 0x7E))
    elif dtype == "F8_E5M2":
        u = np.frombuffer(raw, dtype=np.uint8)
        total_elems = int(u.size)
        nan_count = int(np.count_nonzero(((u & 0x7C) == 0x7C) & ((u & 0x03) != 0)))
        inf_count = int(np.count_nonzero(((u & 0x7C) == 0x7C) & ((u & 0x03) == 0)))
        saturated_count = int(np.count_nonzero((u & 0x7F) == 0x7B))
    elif dtype in ("U8", "I8"):
        u = np.frombuffer(raw, dtype=np.uint8)
        lo = u & 0x07
        hi = (u >> 4) & 0x07
        total_elems = int(u.size * 2)
        sat_lo = lo == 0x07
        sat_hi = hi == 0x07
        saturated_count = int(np.count_nonzero(sat_lo) + np.count_nonzero(sat_hi))
        # Block-level FP4 clipping: a block of 16 or 32 nibbles is clipped if >= 50% are +/-6.0
        blk_nib = 32 if scale_dtype in ("U8", "I8", "F8_E8M0") else 16
        blk_bytes = blk_nib // 2
        n_blk = int(u.size // blk_bytes)
        total_blocks = n_blk
        if n_blk > 0:
            sat_per_byte = sat_lo.astype(np.uint8) + sat_hi.astype(np.uint8)
            sat_per_blk = sat_per_byte[: n_blk * blk_bytes].reshape(n_blk, blk_bytes).sum(axis=1)
            saturated_blocks = int(np.count_nonzero(sat_per_blk >= (blk_nib // 2)))

    if scale_raw is not None and scale_dtype is not None:
        if scale_dtype in ("F8_E4M3", "F8_E5M2"):
            sc = np.frombuffer(scale_raw, dtype=np.uint8)
            total_scale_blocks = int(sc.size)
            zero_scale_blocks = int(np.count_nonzero((sc & 0x7F) == 0))
            if scale_dtype == "F8_E4M3":
                nonfinite_scale_blocks = int(np.count_nonzero((sc & 0x7F) == 0x7F))
            else:
                nonfinite_scale_blocks = int(np.count_nonzero((sc & 0x7C) == 0x7C))
        elif scale_dtype in ("U8", "I8", "F8_E8M0"):
            # UE8M0: 0x00 is min/zero exponent, 0x80 (128) is ALIVE (2.0), 0xFF is NaN
            sc = np.frombuffer(scale_raw, dtype=np.uint8)
            total_scale_blocks = int(sc.size)
            zero_scale_blocks = int(np.count_nonzero(sc == 0x00))
            nonfinite_scale_blocks = int(np.count_nonzero(sc == 0xFF))
        elif scale_dtype == "F32":
            sn = (len(scale_raw) // 4) * 4
            sc_f = np.frombuffer(scale_raw[:sn], dtype=np.float32)
            total_scale_blocks = int(sc_f.size)
            zero_scale_blocks = int(np.count_nonzero(sc_f == 0.0))
            nonfinite_scale_blocks = int(np.count_nonzero(~np.isfinite(sc_f)))
        elif scale_dtype == "BF16":
            sn = (len(scale_raw) // 2) * 2
            sc_f = bf16_u16_to_f32(np.frombuffer(scale_raw[:sn], dtype=np.uint16))
            total_scale_blocks = int(sc_f.size)
            zero_scale_blocks = int(np.count_nonzero(sc_f == 0.0))
            nonfinite_scale_blocks = int(np.count_nonzero(~np.isfinite(sc_f)))
        elif scale_dtype == "F16":
            sn = (len(scale_raw) // 2) * 2
            sc_f = np.frombuffer(scale_raw[:sn], dtype=np.float16).astype(np.float32)
            total_scale_blocks = int(sc_f.size)
            zero_scale_blocks = int(np.count_nonzero(sc_f == 0.0))
            nonfinite_scale_blocks = int(np.count_nonzero(~np.isfinite(sc_f)))

    return {
        "dtype": dtype,
        "shape": list(shape),
        "total_elems": total_elems,
        "nan_count": nan_count,
        "inf_count": inf_count,
        "subnormal_count": subnormal_count,
        "subnormal_pct": round(100.0 * subnormal_count / total_elems, 6) if total_elems else 0.0,
        "saturated_count": saturated_count,
        "saturated_pct": round(100.0 * saturated_count / total_elems, 6) if total_elems else 0.0,
        "saturated_blocks": saturated_blocks,
        "total_blocks": total_blocks,
        "saturated_block_pct": round(100.0 * saturated_blocks / total_blocks, 6) if total_blocks else 0.0,
        "zero_scale_blocks": zero_scale_blocks,
        "total_scale_blocks": total_scale_blocks,
        "zero_scale_pct": round(100.0 * zero_scale_blocks / total_scale_blocks, 6) if total_scale_blocks else 0.0,
        "nonfinite_scale_blocks": nonfinite_scale_blocks,
    }


def decode_tensor_to_f32(
    raw: bytes,
    dtype: str,
    shape: tuple[int, ...],
    scale_raw: bytes | None = None,
    scale_dtype: str | None = None,
    scale_shape: tuple[int, ...] | None = None,
    global_scale: float | None = None,
) -> np.ndarray | None:
    """Decode raw safetensors bytes (with optional FP8/FP4 scales) into float32."""
    expected_elems = 1
    for d in shape:
        if d < 0:
            return None
        expected_elems *= int(d)
    elem_bytes = int(_ST_DTYPE_BYTES.get(dtype, 0))
    if elem_bytes <= 0 or len(raw) < expected_elems * elem_bytes:
        return None
    raw = raw[: expected_elems * elem_bytes]
    if scale_raw is not None and scale_dtype is not None and scale_shape is not None:
        sc_elems = 1
        for d in scale_shape:
            if d < 0:
                scale_raw = None
                break
            sc_elems *= int(d)
        if scale_raw is not None:
            sc_eb = int(_ST_DTYPE_BYTES.get(scale_dtype, 0))
            if sc_eb <= 0 or len(scale_raw) < sc_elems * sc_eb:
                scale_raw = None
            else:
                scale_raw = scale_raw[: sc_elems * sc_eb]
    if dtype == "F32":
        return np.frombuffer(raw, dtype=np.float32).reshape(shape).copy()
    if dtype == "F16":
        return np.frombuffer(raw, dtype=np.float16).reshape(shape).astype(np.float32)
    if dtype == "BF16":
        return bf16_u16_to_f32(np.frombuffer(raw, dtype=np.uint16).reshape(shape))
    if dtype in ("F8_E4M3", "F8_E5M2"):
        vals = decode_fp8_exact(np.frombuffer(raw, dtype=np.uint8).reshape(shape), dtype)
        if scale_raw is not None and scale_dtype is not None and scale_shape is not None:
            sc = _decode_scale_array(scale_raw, scale_dtype, scale_shape)
            if sc is not None:
                vals = _apply_scale_broadcast(vals, sc)
        if global_scale is not None:
            vals = vals * np.float32(global_scale)
        return vals
    if dtype in ("U8", "I8") and len(shape) >= 2:
        w = np.frombuffer(raw, dtype=np.uint8).reshape(shape)
        out_k = shape[-1] * 2
        lo = E2M1_LUT[w & 0x0F]
        hi = E2M1_LUT[(w >> 4) & 0x0F]
        vals = np.empty((*shape[:-1], out_k), dtype=np.float32)
        vals[..., 0::2] = lo
        vals[..., 1::2] = hi
        if scale_raw is not None and scale_dtype is not None and scale_shape is not None:
            sc = _decode_scale_array(scale_raw, scale_dtype, scale_shape)
            if sc is not None:
                vals = _apply_scale_broadcast(vals, sc)
        if global_scale is not None:
            vals = vals * np.float32(global_scale)
        return vals
    return None


def _decode_scale_array(raw: bytes, dtype: str, shape: tuple[int, ...]) -> np.ndarray | None:
    return decode_scale_array(raw, dtype, shape)


def _apply_scale_broadcast(vals: np.ndarray, sc: np.ndarray) -> np.ndarray:
    if sc.size == 0 or vals.size == 0:
        return vals
    if sc.size == 1:
        return vals * np.float32(sc.reshape(-1)[0])
    expanded = broadcast_scale_array(sc, vals.shape)
    if expanded is None:
        return vals
    return vals * expanded


# =====================================================================
# Pure-NumPy Forensic Check Primitives
# =====================================================================


def analyze_outliers_matrix(w: np.ndarray) -> dict[str, Any]:
    """
    Compute per-channel max(|w|)/median(rms) spike ratio and excess kurtosis
    along both axes of a 2D weight matrix. Excludes all-zero channels from
    median(rms) so sparse/dead matrices never produce divide-by-zero spikes.
    """
    mat = np.asarray(w, dtype=np.float32)
    if mat.ndim != 2 or mat.size < 64:
        return {
            "valid": False,
            "max_spike_ratio": 0.0,
            "p99_spike_ratio": 0.0,
            "max_channel_excess_kurtosis": 0.0,
            "tensor_excess_kurtosis": 0.0,
            "worst_axis": None,
            "worst_channel_idx": None,
            "outlier_channel_count": 0,
            "median_rms": 0.0,
            "max_abs": 0.0,
        }

    if not np.all(np.isfinite(mat)):
        finite_mask = np.isfinite(mat)
        if not np.any(finite_mask):
            return {
                "valid": False,
                "max_spike_ratio": 0.0,
                "p99_spike_ratio": 0.0,
                "max_channel_excess_kurtosis": 0.0,
                "tensor_excess_kurtosis": 0.0,
                "worst_axis": None,
                "worst_channel_idx": None,
                "outlier_channel_count": 0,
                "median_rms": 0.0,
                "max_abs": 0.0,
            }
        mat = np.where(finite_mask, mat, np.float32(0.0))

    abs_mat = np.abs(mat)
    max_abs = float(np.max(abs_mat))
    # Overall tensor excess kurtosis (Fisher)
    flat = mat.astype(np.float64).reshape(-1)
    mu = float(np.mean(flat))
    diff = flat - mu
    var = float(np.mean(diff * diff))
    if var > 1e-18:
        m4 = float(np.mean((diff * diff) ** 2))
        tensor_ekurt = (m4 / (var * var)) - 3.0
    else:
        tensor_ekurt = 0.0

    best_spike = 0.0
    best_p99_spike = 0.0
    best_ch_kurt = 0.0
    best_axis = "out"
    best_ch_idx = 0
    best_outlier_cnt = 0
    best_med_rms = 0.0

    for axis, axis_name in ((1, "out_channel"), (0, "in_channel")):
        ch_rms = np.sqrt(np.mean(mat.astype(np.float64) ** 2, axis=axis))
        ch_max = np.max(abs_mat, axis=axis).astype(np.float64)
        nz = ch_rms > 1e-7
        if not np.any(nz):
            continue
        med_rms = float(np.median(ch_rms[nz]))
        if med_rms <= 1e-7:
            continue
        ratios = ch_max / med_rms
        idx_max = int(np.argmax(ratios))
        sp_max = float(ratios[idx_max])
        sp_p99 = float(np.percentile(ratios[nz], 99))
        out_cnt = int(np.count_nonzero(ratios >= 45.0))

        # Per-channel excess kurtosis (computed over non-constant channels)
        ch_mu = np.mean(mat.astype(np.float64), axis=axis, keepdims=True)
        ch_diff = mat.astype(np.float64) - ch_mu
        ch_var = np.mean(ch_diff * ch_diff, axis=axis)
        valid_var = (ch_var > 1e-12) & (ch_rms >= 0.1 * med_rms)
        if np.any(valid_var):
            ch_m4 = np.mean((ch_diff * ch_diff) ** 2, axis=axis)
            ek = np.zeros_like(ch_var)
            ek[valid_var] = (ch_m4[valid_var] / (ch_var[valid_var] ** 2)) - 3.0
            ch_kurt_max = float(np.max(ek))
        else:
            ch_kurt_max = 0.0

        if sp_max > best_spike:
            best_spike = sp_max
            best_p99_spike = sp_p99
            best_ch_kurt = max(best_ch_kurt, ch_kurt_max)
            best_axis = axis_name
            best_ch_idx = idx_max
            best_outlier_cnt = out_cnt
            best_med_rms = med_rms
        else:
            best_ch_kurt = max(best_ch_kurt, ch_kurt_max)

    return {
        "valid": best_med_rms > 1e-7,
        "max_spike_ratio": round(best_spike, 3),
        "p99_spike_ratio": round(best_p99_spike, 3),
        "max_channel_excess_kurtosis": round(best_ch_kurt, 2),
        "tensor_excess_kurtosis": round(tensor_ekurt, 2),
        "worst_axis": best_axis,
        "worst_channel_idx": best_ch_idx,
        "outlier_channel_count": best_outlier_cnt,
        "median_rms": round(best_med_rms, 6),
        "max_abs": round(max_abs, 6),
    }


def analyze_router_matrix(w: np.ndarray, num_experts_hint: int | None = None) -> dict[str, Any]:
    """
    Analyze a 2D MoE router gate.weight matrix [num_experts, hidden_size].
    Computes row L2 norms, norm skew (max/min), starved/near-zero experts,
    and max pairwise cosine collinearity.
    """
    mat = np.asarray(w, dtype=np.float32)
    if mat.ndim != 2:
        raise ValueError(f"Router must be 2D, got {mat.shape}")
    # Ensure rows = experts (smaller dim unless hint says otherwise)
    if num_experts_hint is not None:
        if mat.shape[1] == num_experts_hint and mat.shape[0] != num_experts_hint:
            mat = mat.T
    elif mat.shape[0] > mat.shape[1] and mat.shape[1] <= 1024:
        mat = mat.T

    n_exp, hidden = mat.shape
    nonfinite = int(np.count_nonzero(~np.isfinite(mat)))
    if nonfinite > 0:
        return {
            "num_experts": int(n_exp),
            "hidden_size": int(hidden),
            "nonfinite_count": nonfinite,
            "near_zero_experts": int(n_exp),
            "min_norm": 0.0,
            "median_norm": 0.0,
            "max_norm": 0.0,
            "norm_skew": None,
            "max_pairwise_cosine": 0.0,
            "worst_pair": None,
        }

    norms = np.linalg.norm(mat.astype(np.float64), axis=1)
    med_norm = float(np.median(norms))
    min_norm = float(np.min(norms))
    max_norm = float(np.max(norms))

    if med_norm <= 1e-12:
        return {
            "num_experts": int(n_exp),
            "hidden_size": int(hidden),
            "nonfinite_count": 0,
            "near_zero_experts": int(n_exp),
            "min_norm": round(min_norm, 6),
            "median_norm": round(med_norm, 6),
            "max_norm": round(max_norm, 6),
            "norm_skew": None,
            "max_pairwise_cosine": 1.0,
            "worst_pair": [0, 1] if n_exp >= 2 else None,
        }

    starved_mask = (norms < 1e-3 * med_norm) | (norms < 1e-6)
    near_zero_experts = int(np.count_nonzero(starved_mask))
    alive_norms = norms[~starved_mask]
    if alive_norms.size > 0 and float(np.min(alive_norms)) > 0:
        norm_skew = float(max_norm / float(np.min(alive_norms)))
    else:
        norm_skew = None

    max_cos = 0.0
    worst_pair: list[int] | None = None
    if n_exp >= 2:
        safe_norms = np.where(norms > 1e-12, norms, 1.0)
        u = mat.astype(np.float64) / safe_norms[:, None]
        # Zero out starved rows so they do not create bogus cosines
        u[starved_mask] = 0.0
        cos_mat = u @ u.T
        np.fill_diagonal(cos_mat, -2.0)
        flat_idx = int(np.argmax(cos_mat))
        i, j = divmod(flat_idx, n_exp)
        max_cos = float(cos_mat[i, j])
        if max_cos > -1.5:
            worst_pair = [int(i), int(j)]
        else:
            max_cos = 0.0

    return {
        "num_experts": int(n_exp),
        "hidden_size": int(hidden),
        "nonfinite_count": 0,
        "near_zero_experts": near_zero_experts,
        "min_norm": round(min_norm, 6),
        "median_norm": round(med_norm, 6),
        "max_norm": round(max_norm, 6),
        "norm_skew": round(norm_skew, 4) if norm_skew is not None else None,
        "max_pairwise_cosine": round(max_cos, 6),
        "worst_pair": worst_pair,
    }


def analyze_norm_gamma_vector(
    vec: np.ndarray,
    model_type: str = "",
    force_shift: bool | None = None,
) -> dict[str, Any]:
    """
    Analyze a 1D RMSNorm / LayerNorm gamma weight vector.
    Cleanly detects Gemma-style (and Qwen3.5/Qwen4/Muse zero-centered) 1 + w shifts
    without hiding genuinely dead all-zero standard norms.
    """
    w = np.asarray(vec, dtype=np.float32).reshape(-1)
    nonfinite = int(np.count_nonzero(~np.isfinite(w)))
    if nonfinite > 0 or w.size == 0:
        return {
            "length": int(w.size),
            "nonfinite_count": nonfinite,
            "gemma_shift_applied": False,
            "max_abs_gamma": 0.0,
            "min_gamma": 0.0,
            "median_gamma": 0.0,
            "dead_count": int(w.size),
            "dead_pct": 100.0 if w.size else 0.0,
            "negative_count": 0,
            "negative_pct": 0.0,
        }

    mt = model_type.lower()
    raw_med = float(np.median(w))
    raw_std = float(np.std(w))
    raw_neg_frac = float(np.mean(w < 0.0))

    # Explicit Gemma-family model_type uses (1 + w) RMSNorm formulation
    explicit_gemma = "gemma" in mt
    # Empirical zero-centered (1 + w) detection (e.g. Qwen3-Next/Qwen3.5/Qwen4/Muse norms):
    # Must have non-trivial spread around 0 (so all-zero dead norms are NOT masked!).
    empirical_zero_centered = (
        raw_std > 0.01
        and -0.65 <= raw_med <= 0.45
        and raw_neg_frac >= 0.15
        and abs(raw_med) < abs(raw_med - 1.0)
    )
    if force_shift is True:
        # Model-level shift detected: apply to zero-centered norms unless clearly dead all-zero
        shifted = bool(explicit_gemma or (raw_std > 0.01 and raw_med < 0.65))
    elif force_shift is False:
        shifted = False
    else:
        shifted = bool(explicit_gemma or empirical_zero_centered)
    g = (w + np.float32(1.0)) if shifted else w

    abs_g = np.abs(g)
    dead_mask = abs_g < 1e-3
    neg_mask = g < -1e-3
    dead_cnt = int(np.count_nonzero(dead_mask))
    neg_cnt = int(np.count_nonzero(neg_mask))

    return {
        "length": int(g.size),
        "nonfinite_count": 0,
        "gemma_shift_applied": shifted,
        "max_abs_gamma": round(float(np.max(abs_g)), 4),
        "min_gamma": round(float(np.min(g)), 4),
        "median_gamma": round(float(np.median(g)), 4),
        "dead_count": dead_cnt,
        "dead_pct": round(100.0 * dead_cnt / g.size, 4),
        "negative_count": neg_cnt,
        "negative_pct": round(100.0 * neg_cnt / g.size, 4),
    }


def randomized_svd_rank(
    w: np.ndarray,
    max_block: int = 512,
    sketch_rank: int = 256,
    oversample: int = 16,
    n_iter: int = 1,
    seed: int = 0,
) -> dict[str, Any]:
    """
    Pure-NumPy deterministic randomized SVD on a 2D weight matrix (or safe capped
    submatrix when huge, clearly flagged with `sampled_submatrix: true`).
    Returns stable rank ||W||_F^2 / ||W||_2^2 and approximate 99%-energy rank ratio.
    """
    mat = np.asarray(w, dtype=np.float32)
    if mat.ndim != 2 or mat.shape[0] < 2 or mat.shape[1] < 2:
        return {
            "valid": False,
            "orig_shape": list(mat.shape),
            "submatrix_shape": list(mat.shape),
            "sampled_submatrix": False,
            "stable_rank": 0.0,
            "rank_99": 0,
            "rank_99_ratio": 0.0,
            "top_sv": 0.0,
        }

    orig_m, orig_n = mat.shape
    sampled_sub = orig_m > max_block or orig_n > max_block
    m = min(orig_m, max_block)
    n = min(orig_n, max_block)
    sub = mat[:m, :n]
    if not np.all(np.isfinite(sub)):
        sub = np.where(np.isfinite(sub), sub, np.float32(0.0))

    min_dim = min(m, n)
    fro_sq = float(np.sum(sub.astype(np.float64) ** 2))
    if fro_sq <= 1e-24:
        return {
            "valid": True,
            "orig_shape": [int(orig_m), int(orig_n)],
            "submatrix_shape": [int(m), int(n)],
            "sampled_submatrix": sampled_sub,
            "stable_rank": 0.0,
            "rank_99": 0,
            "rank_99_ratio": 0.0,
            "top_sv": 0.0,
        }

    if min_dim <= 256:
        s = np.linalg.svd(sub, compute_uv=False).astype(np.float64)
        exact_full = True
    else:
        k = min(min_dim, sketch_rank)
        l = min(min_dim, k + oversample)
        rng = np.random.default_rng(seed)
        # Work with the smaller side for speed
        a = sub.astype(np.float64)
        if m >= n:
            omega = rng.standard_normal((n, l))
            y = a @ omega
            q, _ = np.linalg.qr(y, mode="reduced")
            for _ in range(n_iter):
                z = a.T @ q
                qz, _ = np.linalg.qr(z, mode="reduced")
                y = a @ qz
                q, _ = np.linalg.qr(y, mode="reduced")
            b = q.T @ a
            s = np.linalg.svd(b, compute_uv=False)[:k]
        else:
            omega = rng.standard_normal((m, l))
            y = a.T @ omega
            q, _ = np.linalg.qr(y, mode="reduced")
            for _ in range(n_iter):
                z = a @ q
                qz, _ = np.linalg.qr(z, mode="reduced")
                y = a.T @ qz
                q, _ = np.linalg.qr(y, mode="reduced")
            b = a @ q
            s = np.linalg.svd(b, compute_uv=False)[:k]
        exact_full = k >= min_dim

    top_sv = float(s[0]) if s.size > 0 else 0.0
    stable_rank = (fro_sq / (top_sv * top_sv)) if top_sv > 1e-12 else 0.0

    cum_e = np.cumsum(s * s) / fro_sq
    if cum_e.size > 0 and float(cum_e[-1]) >= 0.99:
        r99 = int(np.searchsorted(cum_e, 0.99) + 1)
    elif exact_full:
        r99 = min_dim
    else:
        captured = float(cum_e[-1]) if cum_e.size else 0.0
        rem_dims = max(1, min_dim - int(s.size))
        rem_frac = max(1e-9, 1.0 - captured)
        need_frac = max(0.0, 0.99 - captured)
        # Distribute remaining energy conservatively across remaining singular values
        add_r = int(math.ceil(rem_dims * min(1.0, need_frac / rem_frac)))
        r99 = min(min_dim, int(s.size) + add_r)

    return {
        "valid": True,
        "orig_shape": [int(orig_m), int(orig_n)],
        "submatrix_shape": [int(m), int(n)],
        "sampled_submatrix": sampled_sub,
        "stable_rank": round(stable_rank, 3),
        "rank_99": int(r99),
        "rank_99_ratio": round(float(r99) / float(min_dim), 4),
        "top_sv": round(top_sv, 6),
    }


def _classify_tp2_replication_bucket(name: str, role: str | None = None) -> str | None:
    """
    Classify a tensor into a per-node replicated bucket for 2x Spark TP=2, or None (TP-sharded).
    Replicates per node: embeddings, PLE (per-layer / n-gram embeddings), norms, LM head.
    """
    r = (role or "").lower()
    nl = name.lower()
    if r == "embedding" or any(
        tok in nl
        for tok in ("embed_tokens", "tok_embeddings", "token_embd", "word_embeddings", ".wte.", "wte.weight")
    ) or nl.endswith(".embed.weight"):
        return "embeddings"
    if r in ("table", "table_const", "ple_proj") or any(
        tok in nl for tok in ("ple.", "ple_", "per_layer", "ngram_embedding")
    ):
        return "ple"
    if r == "norms" or any(
        tok in nl
        for tok in (
            "layernorm",
            "rmsnorm",
            ".ln_",
            "_norm.weight",
            ".norm.weight",
            "norm_weight",
            "output_norm",
            "final_norm",
            "post_feedforward_layernorm",
            "pre_feedforward_layernorm",
        )
    ) or nl.endswith("norm.bias"):
        return "norms"
    if r == "head" or "lm_head" in nl or nl == "output.weight" or nl.endswith(".unembed.weight"):
        return "lm_head"
    return None


def _estimate_replicated_buckets_from_config(
    cfg: dict[str, Any],
    weight_bytes: int,
    n_layers: int | None,
    hidden_size: int | None,
) -> dict[str, int]:
    """
    Conservative config-only estimate of replicated weight bytes (embeddings, PLE, norms, LM head)
    when a tensor-level byte map is not supplied. Clamped to weight_bytes.
    """
    lc = cfg.get("llm_config") or cfg.get("text_config") or cfg
    vocab = _first_int(lc, "vocab_size", "padded_vocab_size")
    tied = bool(lc.get("tie_word_embeddings", False))
    ple_vocab = _first_int(lc, "vocab_size_per_layer_input", "ple_vocab_size")
    ple_dim = _first_int(lc, "hidden_size_per_layer_input", "ple_dim")

    emb_b = 0
    head_b = 0
    ple_b = 0
    norm_b = 0
    if vocab and hidden_size:
        # Assume BF16/FP16 (2 bytes/elem) for embeddings/head as conservative default
        emb_b = int(vocab) * int(hidden_size) * 2
        if not tied:
            head_b = int(vocab) * int(hidden_size) * 2
    if ple_vocab and ple_dim and n_layers:
        ple_b = int(ple_vocab) * int(ple_dim) * int(n_layers) * 2
    if n_layers and hidden_size:
        # ~2 RMSNorms per layer + final norm in BF16/FP32 (~4 bytes/elem conservative)
        norm_b = (2 * int(n_layers) + 1) * int(hidden_size) * 2

    total_est = emb_b + head_b + ple_b + norm_b
    if weight_bytes > 0 and total_est > weight_bytes:
        scale = float(weight_bytes) / float(total_est)
        emb_b = int(round(emb_b * scale))
        head_b = int(round(head_b * scale))
        ple_b = int(round(ple_b * scale))
        norm_b = max(0, weight_bytes - emb_b - head_b - ple_b)
    return {"embeddings": emb_b, "ple": ple_b, "norms": norm_b, "lm_head": head_b}


def compute_2x_spark_uma_profile(
    cfg: dict[str, Any],
    weight_bytes: int,
    *,
    kv_cache_gib: dict[str, dict[str, float]] | None = None,
    kv_estimated: bool = False,
    n_kv_heads: int | None = None,
    is_mla: bool = False,
    n_layers: int | None = None,
    hidden_size: int | None = None,
    tensor_bytes_by_name: dict[str, int] | None = None,
    tensor_roles_by_name: dict[str, str] | None = None,
    node_capacities_gb: tuple[float, float] = (SPARK_2X_NODE_CAPACITY_GB, SPARK_2X_NODE_CAPACITY_GB),
    node_usable_uma_gib: tuple[float, float] | None = None,
    node_roce_staging_gib: tuple[float, float] = (SPARK_2X_ROCE_STAGING_GIB, SPARK_2X_ROCE_STAGING_GIB),
    node_overheads_gib: tuple[float, float] | None = None,
    tp_weight_split: tuple[float, float] = (0.5, 0.5),
    node_replicated_bytes: tuple[int, int] | None = None,
) -> dict[str, Any]:
    """
    Separate per-node 2x DGX Spark (2x128gb_spark_uma: 128 GB physical / ~121 GiB usable UMA
    per node, TP=2 over RoCEv2 -- strictly NOT a pooled 256 GB memory space).

    Rules:
      - Replicate embeddings, PLE, norms, and LM head on EACH node (full copy per node).
      - TP-shard all other weights across the 2 nodes (default 50/50, configurable for asymmetric splits).
      - TP-shard KV cache across the 2 nodes by KV heads (odd >=3 splits ceil/floor asymmetrically;
        n_kv_heads == 1 cannot be split and is replicated on each node).
      - Account for per-node RoCEv2 collective staging (default 2.0 GiB/node) and runtime/OS overhead
        against each node's usable UMA ceiling (default 121.0 GiB/node); cluster fits only if BOTH
        nodes fit independently.
    """
    gib = float(1024 ** 3)
    if len(node_capacities_gb) != 2 or any(float(c) <= 0.0 for c in node_capacities_gb):
        raise ValueError(f"node_capacities_gb must be two positive numbers, got {node_capacities_gb!r}")
    if len(node_roce_staging_gib) != 2 or any(float(r) < 0.0 for r in node_roce_staging_gib):
        raise ValueError(f"node_roce_staging_gib must be two non-negative numbers, got {node_roce_staging_gib!r}")
    if node_usable_uma_gib is None:
        if node_capacities_gb == (SPARK_2X_NODE_CAPACITY_GB, SPARK_2X_NODE_CAPACITY_GB):
            usable_caps = (SPARK_2X_NODE_USABLE_UMA_GIB, SPARK_2X_NODE_USABLE_UMA_GIB)
        else:
            usable_caps = (float(node_capacities_gb[0]), float(node_capacities_gb[1]))
    else:
        if len(node_usable_uma_gib) != 2 or any(float(u) <= 0.0 for u in node_usable_uma_gib):
            raise ValueError(f"node_usable_uma_gib must be two positive numbers, got {node_usable_uma_gib!r}")
        usable_caps = (float(node_usable_uma_gib[0]), float(node_usable_uma_gib[1]))
    if len(tp_weight_split) != 2 or any(float(w) < 0.0 for w in tp_weight_split) or sum(tp_weight_split) <= 0.0:
        raise ValueError(f"tp_weight_split must be two non-negative weights with positive sum, got {tp_weight_split!r}")
    s_sum = float(tp_weight_split[0]) + float(tp_weight_split[1])
    w_fracs = (float(tp_weight_split[0]) / s_sum, float(tp_weight_split[1]) / s_sum)

    roles_map = tensor_roles_by_name or {}
    buckets = {"embeddings": 0, "ple": 0, "norms": 0, "lm_head": 0}
    if tensor_bytes_by_name:
        breakdown_source = "tensor_exact"
        sharded_bytes = 0
        for tname, nb in tensor_bytes_by_name.items():
            nb_i = max(0, int(nb))
            b = _classify_tp2_replication_bucket(tname, roles_map.get(tname))
            if b is not None:
                buckets[b] += nb_i
            else:
                sharded_bytes += nb_i
        replicated_bytes = sum(buckets.values())
        # Account for any container/header bytes outside tensor_bytes_by_name as sharded remainder
        mapped_total = replicated_bytes + sharded_bytes
        if weight_bytes > mapped_total:
            sharded_bytes += weight_bytes - mapped_total
    else:
        breakdown_source = "config_estimated"
        buckets = _estimate_replicated_buckets_from_config(cfg, weight_bytes, n_layers, hidden_size)
        replicated_bytes = sum(buckets.values())
        sharded_bytes = max(0, int(weight_bytes) - replicated_bytes)

    # Determine per-node KV sharding fractions
    if not kv_estimated or not kv_cache_gib:
        kv_fracs = (0.5, 0.5)
        kv_sharding_mode = "unavailable"
        node_kv_heads: tuple[int | None, int | None] = (None, None)
    elif is_mla:
        kv_fracs = (0.5, 0.5)
        kv_sharding_mode = "tp2_sharded_mla"
        node_kv_heads = (None, None)
    elif n_kv_heads is not None and n_kv_heads == 1:
        kv_fracs = (1.0, 1.0)
        kv_sharding_mode = "replicated_single_kv_head"
        node_kv_heads = (1, 1)
    elif n_kv_heads is not None and n_kv_heads >= 2:
        h0 = (int(n_kv_heads) + 1) // 2
        h1 = int(n_kv_heads) // 2
        kv_fracs = (h0 / float(n_kv_heads), h1 / float(n_kv_heads))
        kv_sharding_mode = "tp2_asymmetric_kv_heads" if h0 != h1 else "tp2_even_kv_heads"
        node_kv_heads = (h0, h1)
    else:
        kv_fracs = (0.5, 0.5)
        kv_sharding_mode = "tp2_even"
        node_kv_heads = (None, None)

    nodes: list[dict[str, Any]] = []
    for idx in range(2):
        cap_gb = float(node_capacities_gb[idx])
        usable_gib = float(usable_caps[idx])
        roce_gib = float(node_roce_staging_gib[idx])
        rep_b = int(node_replicated_bytes[idx]) if node_replicated_bytes is not None else replicated_bytes
        sh_b = int(round(sharded_bytes * w_fracs[idx]))
        tot_w_b = rep_b + sh_b
        rep_gib = rep_b / gib
        sh_gib = sh_b / gib
        tot_w_gib = tot_w_b / gib

        if node_overheads_gib is not None:
            ov_gib = float(node_overheads_gib[idx])
        else:
            ov_gib = round(max(1.0, min(4.0, 0.05 * tot_w_gib + 0.5)), 3)

        w_need = tot_w_gib + roce_gib + ov_gib
        fits_w = bool(w_need <= usable_gib)

        node_kv: dict[str, dict[str, float]] = {"bf16": {}, "fp8": {}}
        if kv_estimated and kv_cache_gib:
            kf = kv_fracs[idx]
            for dt_lbl in ("bf16", "fp8"):
                for ctx_lbl, val in (kv_cache_gib.get(dt_lbl) or {}).items():
                    node_kv[dt_lbl][ctx_lbl] = round(float(val) * kf, 4)

            need_8k_bf16 = tot_w_gib + node_kv["bf16"].get("8k", 0.0) + roce_gib + ov_gib
            need_32k_bf16 = tot_w_gib + node_kv["bf16"].get("32k", 0.0) + roce_gib + ov_gib
            need_128k_bf16 = tot_w_gib + node_kv["bf16"].get("128k", 0.0) + roce_gib + ov_gib
            need_128k_fp8 = tot_w_gib + node_kv["fp8"].get("128k", 0.0) + roce_gib + ov_gib
            fits_8k_bf16: bool | None = bool(need_8k_bf16 <= usable_gib)
            fits_32k_bf16: bool | None = bool(need_32k_bf16 <= usable_gib)
            fits_128k_bf16: bool | None = bool(need_128k_bf16 <= usable_gib)
            fits_128k_fp8: bool | None = bool(need_128k_fp8 <= usable_gib)
            hr_128k_fp8: float | None = round(usable_gib - need_128k_fp8, 3)
            hr_128k_bf16: float | None = round(usable_gib - need_128k_bf16, 3)
            req_map = {
                "weights_only": round(w_need, 4),
                "8k_bf16": round(need_8k_bf16, 4),
                "32k_bf16": round(need_32k_bf16, 4),
                "128k_bf16": round(need_128k_bf16, 4),
                "128k_fp8": round(need_128k_fp8, 4),
            }
        else:
            fits_8k_bf16 = None
            fits_32k_bf16 = None
            fits_128k_bf16 = None
            fits_128k_fp8 = None
            hr_128k_fp8 = None
            hr_128k_bf16 = None
            req_map = {"weights_only": round(w_need, 4)}

        nodes.append(
            {
                "node_id": f"spark-{idx}",
                "uma_capacity_gb": cap_gb,
                "usable_uma_gib": usable_gib,
                "roce_staging_gib": round(roce_gib, 3),
                "overhead_gib": round(ov_gib, 3),
                "replicated_weights_bytes": rep_b,
                "replicated_weights_gib": round(rep_gib, 4),
                "replicated_buckets_gib": {k: round(v / gib, 4) for k, v in buckets.items()},
                "sharded_weights_bytes": sh_b,
                "sharded_weights_gib": round(sh_gib, 4),
                "total_weights_bytes": tot_w_b,
                "total_weights_gib": round(tot_w_gib, 4),
                "kv_heads": node_kv_heads[idx],
                "kv_share": round(kv_fracs[idx], 4),
                "kv_cache_gib": node_kv,
                "total_required_gib": req_map,
                "fits_weights_only": fits_w,
                "fits_8k_bf16": fits_8k_bf16,
                "fits_32k_bf16": fits_32k_bf16,
                "fits_128k_bf16": fits_128k_bf16,
                "fits_128k_fp8": fits_128k_fp8,
                "headroom_weights_only_gib": round(usable_gib - w_need, 3),
                "headroom_128k_fp8_gib": hr_128k_fp8,
                "headroom_128k_bf16_gib": hr_128k_bf16,
            }
        )

    n0, n1 = nodes[0], nodes[1]
    asymmetric = bool(
        n0["uma_capacity_gb"] != n1["uma_capacity_gb"]
        or n0["usable_uma_gib"] != n1["usable_uma_gib"]
        or n0["roce_staging_gib"] != n1["roce_staging_gib"]
        or n0["overhead_gib"] != n1["overhead_gib"]
        or n0["replicated_weights_bytes"] != n1["replicated_weights_bytes"]
        or n0["sharded_weights_bytes"] != n1["sharded_weights_bytes"]
        or n0["kv_share"] != n1["kv_share"]
    )

    if kv_estimated and n0["headroom_128k_fp8_gib"] is not None and n1["headroom_128k_fp8_gib"] is not None:
        bottleneck = n0["node_id"] if n0["headroom_128k_fp8_gib"] <= n1["headroom_128k_fp8_gib"] else n1["node_id"]
        min_hr_128k_fp8: float | None = min(n0["headroom_128k_fp8_gib"], n1["headroom_128k_fp8_gib"])
        fits_8k_bf16_all: bool | None = bool(n0["fits_8k_bf16"] and n1["fits_8k_bf16"])
        fits_32k_bf16_all: bool | None = bool(n0["fits_32k_bf16"] and n1["fits_32k_bf16"])
        fits_128k_bf16_all: bool | None = bool(n0["fits_128k_bf16"] and n1["fits_128k_bf16"])
        fits_128k_fp8_all: bool | None = bool(n0["fits_128k_fp8"] and n1["fits_128k_fp8"])
    else:
        bottleneck = n0["node_id"] if n0["headroom_weights_only_gib"] <= n1["headroom_weights_only_gib"] else n1["node_id"]
        min_hr_128k_fp8 = None
        fits_8k_bf16_all = None
        fits_32k_bf16_all = None
        fits_128k_bf16_all = None
        fits_128k_fp8_all = None

    return {
        "profile": "2x128gb_spark_uma",
        "profile_alias": "2x_spark_128gb_uma",
        "num_nodes": 2,
        "tp_degree": 2,
        "node_capacities_gb": [float(node_capacities_gb[0]), float(node_capacities_gb[1])],
        "node_usable_uma_gib": [float(usable_caps[0]), float(usable_caps[1])],
        "node_roce_staging_gib": [float(node_roce_staging_gib[0]), float(node_roce_staging_gib[1])],
        "total_cluster_uma_gb": float(node_capacities_gb[0]) + float(node_capacities_gb[1]),
        "total_cluster_usable_uma_gib": float(usable_caps[0]) + float(usable_caps[1]),
        "breakdown_source": breakdown_source,
        "kv_sharding_mode": kv_sharding_mode,
        "asymmetric": asymmetric,
        "replicated_buckets_bytes": buckets,
        "replicated_total_gib": round(replicated_bytes / gib, 4),
        "sharded_total_gib": round(sharded_bytes / gib, 4),
        "replication_overhead_gib": round(replicated_bytes / gib, 4),
        "fits_weights_only": bool(n0["fits_weights_only"] and n1["fits_weights_only"]),
        "fits_8k_bf16": fits_8k_bf16_all,
        "fits_32k_bf16": fits_32k_bf16_all,
        "fits_128k_bf16": fits_128k_bf16_all,
        "fits_128k_fp8": fits_128k_fp8_all,
        "bottleneck_node": bottleneck,
        "min_headroom_128k_fp8_gib": min_hr_128k_fp8,
        "nodes": nodes,
    }


def compute_vram_fit_receipt(
    cfg: dict[str, Any],
    weight_bytes: int,
    dtype_bytes: dict[str, int],
    weight_source: str = "header_exact",
    gguf_meta: dict[str, Any] | None = None,
    tensor_bytes_by_name: dict[str, int] | None = None,
    tensor_roles_by_name: dict[str, str] | None = None,
) -> dict[str, Any]:
    """
    Compute exact header-only VRAM weight footprint, theoretical KV cache GiB
    at 8K / 32K / 128K in BF16 and FP8 KV (respecting GQA, head_dim, MLA,
    hybrid SSM/linear-attention, and sliding-window layers), and per-card fit
    matrix across 16, 24, 32, 48, 96, 128 GB card classes.
    """
    gib = float(1024 ** 3)
    weight_gib = weight_bytes / gib
    dtype_breakdown_gib = {
        k: round(v / gib, 4) for k, v in sorted(dtype_bytes.items(), key=lambda kv: kv[1], reverse=True)
    }

    lc = cfg.get("llm_config") or cfg.get("text_config") or cfg
    arch = str(lc.get("model_type") or cfg.get("model_type") or "").lower()

    # Extract architecture dimensions from config.json or GGUF KV metadata
    n_layers = _first_int(lc, "num_hidden_layers", "n_layer", "n_layers", "num_layers")
    hidden_size = _first_int(lc, "hidden_size", "dim", "n_embd", "d_model")
    n_heads = _first_int(lc, "num_attention_heads", "n_head", "n_heads")
    n_kv_heads = _first_int(lc, "num_key_value_heads", "n_kv_heads", "num_kv_heads")
    head_dim = _first_int(lc, "head_dim")
    v_head_dim = _first_int(lc, "v_head_dim")
    kv_lora_rank = _first_int(lc, "kv_lora_rank")
    qk_rope_head_dim = _first_int(lc, "qk_rope_head_dim")
    sliding_window = _first_int(lc, "sliding_window", "sliding_window_size")

    if gguf_meta:
        g_arch = str(gguf_meta.get("general.architecture") or arch or "llama")
        if n_layers is None:
            n_layers = _as_int(gguf_meta.get(f"{g_arch}.block_count"))
        if hidden_size is None:
            hidden_size = _as_int(gguf_meta.get(f"{g_arch}.embedding_length"))
        if n_heads is None:
            n_heads = _as_int(gguf_meta.get(f"{g_arch}.attention.head_count"))
        if n_kv_heads is None:
            raw_kv = gguf_meta.get(f"{g_arch}.attention.head_count_kv")
            n_kv_heads = _as_int(raw_kv)
        if head_dim is None:
            head_dim = _as_int(gguf_meta.get(f"{g_arch}.attention.key_length"))
        if v_head_dim is None:
            v_head_dim = _as_int(gguf_meta.get(f"{g_arch}.attention.value_length"))
        if kv_lora_rank is None:
            kv_lora_rank = _as_int(gguf_meta.get(f"{g_arch}.attention.kv_lora_rank"))
        if sliding_window is None:
            sliding_window = _as_int(gguf_meta.get(f"{g_arch}.attention.sliding_window"))
        if not arch:
            arch = g_arch

    if n_kv_heads is None:
        n_kv_heads = n_heads
    if head_dim is None and hidden_size and n_heads:
        head_dim = hidden_size // n_heads
    if v_head_dim is None:
        v_head_dim = head_dim

    # Determine full-attention vs sliding-window vs linear/SSM layer counts
    full_attn_layers = 0
    sliding_attn_layers = 0
    non_kv_layers = 0
    kv_mode = "gqa"

    if n_layers is not None and n_layers > 0:
        layer_types = lc.get("layer_types")
        hybrid_pat = lc.get("hybrid_override_pattern")
        local_ids = lc.get("local_layer_ids")
        sw_pattern = _first_int(lc, "sliding_window_pattern")
        use_sw = lc.get("use_sliding_window")
        max_win_layers = _first_int(lc, "max_window_layers")
        full_attn_interval = _first_int(lc, "full_attention_interval")

        if isinstance(layer_types, list) and len(layer_types) > 0:
            for lt in layer_types:
                lts = str(lt).lower()
                if "linear" in lts or "mamba" in lts or "ssm" in lts or "deltanet" in lts or "conv" in lts or "mlp" in lts:
                    non_kv_layers += 1
                elif "sliding" in lts or "local" in lts:
                    sliding_attn_layers += 1
                else:
                    full_attn_layers += 1
            kv_mode = "hybrid_layer_types"
        elif isinstance(hybrid_pat, str) and len(hybrid_pat) > 0:
            for ch in hybrid_pat:
                if ch == "*":
                    full_attn_layers += 1
                else:
                    non_kv_layers += 1
            kv_mode = "hybrid_mamba_attention"
        elif isinstance(local_ids, list) and sliding_window:
            sliding_attn_layers = len(set(int(x) for x in local_ids if 0 <= int(x) < n_layers))
            full_attn_layers = max(0, n_layers - sliding_attn_layers)
            kv_mode = "hybrid_sliding_window"
        elif sw_pattern and sw_pattern > 1 and sliding_window:
            full_attn_layers = n_layers // sw_pattern
            sliding_attn_layers = n_layers - full_attn_layers
            kv_mode = "hybrid_sliding_window"
        elif use_sw and sliding_window:
            if max_win_layers is not None:
                full_attn_layers = min(n_layers, max_win_layers)
                sliding_attn_layers = max(0, n_layers - full_attn_layers)
            else:
                sliding_attn_layers = n_layers
                full_attn_layers = 0
            kv_mode = "sliding_window"
        elif sliding_window and sliding_window > 0 and "mistral" in arch and n_layers <= 40:
            # Classic Mistral v0.1 uniform sliding window when declared in config
            sliding_attn_layers = n_layers
            full_attn_layers = 0
            kv_mode = "sliding_window"
        elif full_attn_interval and full_attn_interval > 1 and ("qwen3_next" in arch or "qwen3_5" in arch or "qwen4" in arch):
            full_attn_layers = n_layers // full_attn_interval
            non_kv_layers = n_layers - full_attn_layers
            kv_mode = "hybrid_linear_attention"
        else:
            full_attn_layers = n_layers

    # Check MLA (DeepSeek V2/V3/V4)
    is_mla = bool(kv_lora_rank and kv_lora_rank > 0)
    if is_mla:
        kv_mode = "mla"

    kv_estimated = bool(
        n_layers
        and n_layers > 0
        and (
            is_mla
            or (n_kv_heads is not None and n_kv_heads > 0 and head_dim is not None and head_dim > 0)
        )
    )

    kv_cache_gib: dict[str, dict[str, float]] = {"bf16": {}, "fp8": {}}
    if kv_estimated:
        for dtype_label, elem_bytes in (("bf16", 2), ("fp8", 1)):
            for ctx in CONTEXT_LENGTHS:
                ctx_label = f"{ctx // 1024}k"
                if is_mla:
                    # DeepSeek MLA caches (kv_lora_rank + qk_rope_head_dim) per token per attn layer
                    mla_dim = int(kv_lora_rank) + int(qk_rope_head_dim or 64)
                    per_tok_layer_bytes = mla_dim * elem_bytes
                else:
                    assert n_kv_heads is not None and head_dim is not None and v_head_dim is not None
                    per_tok_layer_bytes = n_kv_heads * (head_dim + v_head_dim) * elem_bytes
                eff_sw = min(ctx, sliding_window) if (sliding_window and sliding_window > 0) else ctx
                total_kv_bytes = (
                    full_attn_layers * ctx + sliding_attn_layers * eff_sw
                ) * per_tok_layer_bytes
                kv_cache_gib[dtype_label][ctx_label] = round(total_kv_bytes / gib, 4)

    # Conservative runtime overhead (CUDA context + activations/workspace)
    overhead_gib = round(max(1.0, min(4.0, 0.05 * weight_gib + 0.5)), 3)

    cards: dict[str, dict[str, Any]] = {}
    for card_gb in CARD_CLASSES_GB:
        # Card capacity in GiB (GPU specs use GB ~= GiB on HBM/GDDR; compare directly against GiB)
        cap = float(card_gb)
        w_fit = (weight_gib + overhead_gib) <= cap
        if kv_estimated:
            need_8k_bf16 = weight_gib + kv_cache_gib["bf16"]["8k"] + overhead_gib
            need_32k_bf16 = weight_gib + kv_cache_gib["bf16"]["32k"] + overhead_gib
            need_128k_bf16 = weight_gib + kv_cache_gib["bf16"]["128k"] + overhead_gib
            need_128k_fp8 = weight_gib + kv_cache_gib["fp8"]["128k"] + overhead_gib
            cards[f"{card_gb}GB"] = {
                "card_gb": card_gb,
                "fits": bool(need_128k_fp8 <= cap),
                "fits_weights_only": bool(w_fit),
                "fits_8k_bf16": bool(need_8k_bf16 <= cap),
                "fits_32k_bf16": bool(need_32k_bf16 <= cap),
                "fits_128k_bf16": bool(need_128k_bf16 <= cap),
                "fits_128k_fp8": bool(need_128k_fp8 <= cap),
                "headroom_128k_fp8_gib": round(cap - need_128k_fp8, 3),
            }
        else:
            cards[f"{card_gb}GB"] = {
                "card_gb": card_gb,
                "fits": bool(w_fit),
                "fits_weights_only": bool(w_fit),
                "fits_8k_bf16": None,
                "fits_32k_bf16": None,
                "fits_128k_bf16": None,
                "fits_128k_fp8": None,
                "headroom_128k_fp8_gib": None,
            }

    min_card_128k_fp8 = next((c for c in CARD_CLASSES_GB if cards[f"{c}GB"]["fits"]), None)
    min_card_8k_bf16 = next(
        (c for c in CARD_CLASSES_GB if cards[f"{c}GB"]["fits_8k_bf16"]), None
    ) if kv_estimated else min_card_128k_fp8

    if not kv_estimated:
        status = "WARN" if weight_gib > 0 else "SKIP"
        reason = (
            f"Weights={weight_gib:.2f} GiB ({weight_source}); attention KV dimensions missing in config (auxiliary/non-causal config)."
            if weight_gib > 0
            else "Unable to determine weight footprint or KV cache geometry from headers."
        )
    elif min_card_128k_fp8 is None:
        need = weight_gib + kv_cache_gib["fp8"]["128k"] + overhead_gib
        status = "WARN"
        reason = (
            f"Multi-GPU required for 128K FP8 KV: {weight_gib:.2f} GiB weights + "
            f"{kv_cache_gib['fp8']['128k']:.2f} GiB KV + {overhead_gib:.2f} GiB overhead = {need:.2f} GiB (> 128 GB)."
        )
    else:
        status = "PASS"
        reason = (
            f"Fits single {min_card_128k_fp8}GB GPU at 128K FP8 KV "
            f"(weights={weight_gib:.2f} GiB, KV 128K BF16={kv_cache_gib['bf16']['128k']:.2f} GiB / "
            f"FP8={kv_cache_gib['fp8']['128k']:.2f} GiB, mode={kv_mode})."
        )

    spark_2x_uma = compute_2x_spark_uma_profile(
        cfg=cfg,
        weight_bytes=weight_bytes,
        kv_cache_gib=kv_cache_gib,
        kv_estimated=kv_estimated,
        n_kv_heads=n_kv_heads,
        is_mla=is_mla,
        n_layers=n_layers,
        hidden_size=hidden_size,
        tensor_bytes_by_name=tensor_bytes_by_name,
        tensor_roles_by_name=tensor_roles_by_name,
    )

    return {
        "status": status,
        "metrics": {
            "weight_bytes": int(weight_bytes),
            "weight_gib": round(weight_gib, 4),
            "weight_source": weight_source,
            "dtype_breakdown_gib": dtype_breakdown_gib,
            "runtime_overhead_gib": overhead_gib,
            "kv_estimated": kv_estimated,
            "kv_mode": kv_mode,
            "num_layers": n_layers,
            "full_attention_layers": full_attn_layers,
            "sliding_attention_layers": sliding_attn_layers,
            "non_kv_layers": non_kv_layers,
            "num_attention_heads": n_heads,
            "num_key_value_heads": n_kv_heads,
            "head_dim": head_dim,
            "v_head_dim": v_head_dim,
            "sliding_window": sliding_window,
            "kv_lora_rank": kv_lora_rank,
            "kv_cache_gib": kv_cache_gib,
            "min_card_8k_bf16_gb": min_card_8k_bf16,
            "min_card_128k_fp8_gb": min_card_128k_fp8,
            "cards": cards,
            "spark_2x_uma": spark_2x_uma,
            "multi_node_profiles": {
                "2x128gb_spark_uma": spark_2x_uma,
            },
        },
        "worst_layers": [],
        "reason": reason,
    }


def _as_int(val: Any) -> int | None:
    if val is None or isinstance(val, bool):
        return None
    try:
        return int(val)
    except (TypeError, ValueError):
        return None


def _first_int(d: dict[str, Any], *keys: str) -> int | None:
    for k in keys:
        if k in d:
            v = _as_int(d[k])
            if v is not None:
                return v
    return None


# =====================================================================
# Backend Abstraction (Local Safetensors, Remote HF, Local/Remote GGUF)
# =====================================================================


@dataclass
class _TensorMeta:
    name: str
    dtype: str
    shape: tuple[int, ...]
    shard: str
    nbytes: int
    data_offsets: tuple[int, int] | None = None
    abs_offset: int | None = None  # GGUF


@dataclass
class _ModelHandle:
    target: str
    source: str  # "local_safetensors" | "hf_http_range" | "local_gguf" | "hf_gguf"
    fmt: str
    arch_family: str
    cfg: dict[str, Any]
    tensors: dict[str, _TensorMeta]
    weight_map: dict[str, str]
    total_weight_bytes: int
    dtype_bytes: dict[str, int]
    weight_source: str
    gguf_meta: dict[str, Any] | None = None
    aux_gguf_tensors: dict[str, _TensorMeta] = field(default_factory=dict)
    tensor_roles: dict[str, str] = field(default_factory=dict)
    local_root: Path | None = None
    local_hdr_cache: dict[str, tuple[int, dict[str, Any]]] = field(default_factory=dict)
    hf_client: HFRangeClient | None = None
    cap_bytes: int = int(0.5 * 1024 ** 3)
    local_bytes_read: int = 0
    sample_cache: dict[str, tuple[np.ndarray | None, dict[str, Any] | None, bool]] = field(default_factory=dict)

    def prefetch_keys(self, keys: list[str]) -> None:
        """Batch-prefetch shard headers in parallel for remote safetensors keys."""
        if self.hf_client is None or self.source != "hf_http_range":
            return
        shards = sorted(
            {
                self.weight_map[k]
                for k in keys
                if k in self.weight_map and k not in self.tensors
            }
        )
        if not shards:
            return
        hdrs = self.hf_client.ensure_headers(shards)
        for sh in shards:
            _, meta = hdrs[sh]
            for k, info in meta.items():
                if k == "__metadata__" or not isinstance(info, dict) or k in self.tensors:
                    continue
                s0, s1 = int(info["data_offsets"][0]), int(info["data_offsets"][1])
                self.tensors[k] = _TensorMeta(
                    name=k,
                    dtype=str(info["dtype"]),
                    shape=tuple(int(x) for x in info["shape"]),
                    shard=sh,
                    nbytes=s1 - s0,
                    data_offsets=(s0, s1),
                )

    def net_bytes(self) -> int:
        if self.hf_client is not None:
            return self.hf_client.tracker.get()
        return 0

    def can_read(self, nbytes: int) -> bool:
        if self.hf_client is not None:
            return self.hf_client.tracker.can_fit(nbytes)
        return (self.local_bytes_read + nbytes) <= max(self.cap_bytes, 256 * 1024 * 1024)

    def ensure_tensor_meta(self, key: str) -> _TensorMeta | None:
        if key in self.tensors:
            return self.tensors[key]
        if key in self.aux_gguf_tensors:
            return self.aux_gguf_tensors[key]
        if key not in self.weight_map:
            return None
        shard = self.weight_map[key]
        if self.hf_client is not None:
            _, hdr = self.hf_client.fetch_shard_header(shard)
        elif self.local_root is not None:
            sp = resolve_shard_path(self.local_root, shard)
            sp_s = str(sp)
            if sp_s not in self.local_hdr_cache:
                self.local_hdr_cache[sp_s] = parse_safetensors_header(sp)
            _, hdr = self.local_hdr_cache[sp_s]
        else:
            return None
        info = hdr.get(key)
        if not isinstance(info, dict):
            return None
        s0, s1 = int(info["data_offsets"][0]), int(info["data_offsets"][1])
        tm = _TensorMeta(
            name=key,
            dtype=str(info["dtype"]),
            shape=tuple(int(x) for x in info["shape"]),
            shard=shard,
            nbytes=s1 - s0,
            data_offsets=(s0, s1),
        )
        self.tensors[key] = tm
        return tm

    def read_tensor_bytes(self, tm: _TensorMeta, rel_start: int = 0, rel_end: int | None = None) -> bytes | None:
        total = tm.nbytes
        end = total if rel_end is None else min(total, int(rel_end))
        start = max(0, int(rel_start))
        nbytes = end - start
        if nbytes <= 0:
            return b""
        if not self.can_read(nbytes):
            return None

        if self.source == "local_safetensors":
            assert self.local_root is not None and tm.data_offsets is not None
            sp = resolve_shard_path(self.local_root, tm.shard)
            sp_s = str(sp)
            if sp_s not in self.local_hdr_cache:
                self.local_hdr_cache[sp_s] = parse_safetensors_header(sp)
            ds, _ = self.local_hdr_cache[sp_s]
            raw = read_tensor_slice_raw(sp, ds, tm.data_offsets[0] + start, tm.data_offsets[0] + end)
            self.local_bytes_read += len(raw)
            return raw

        if self.source == "hf_http_range":
            assert self.hf_client is not None and tm.data_offsets is not None
            if not self.hf_client.tracker.reserve(nbytes):
                return None
            try:
                info = {"data_offsets": list(tm.data_offsets)}
                return self.hf_client.fetch_tensor_slice_raw(
                    tm.shard, info, start, end, reserved=True
                )
            finally:
                self.hf_client.tracker.release(nbytes)

        if self.source == "local_gguf":
            assert tm.abs_offset is not None
            with open(tm.shard, "rb") as f:
                f.seek(tm.abs_offset + start)
                raw = f.read(nbytes)
            self.local_bytes_read += len(raw)
            return raw

        if self.source == "hf_gguf":
            assert self.hf_client is not None and tm.abs_offset is not None
            if not self.hf_client.tracker.reserve(nbytes):
                return None
            try:
                return self.hf_client.http_get_range_prefix(
                    tm.shard, tm.abs_offset + start, nbytes, reserved=True
                )
            finally:
                self.hf_client.tracker.release(nbytes)

        return None


def _pick_preferred_gguf_group(groups: list[list[str]]) -> tuple[list[str], list[str]]:
    """Separate main model GGUF group from auxiliary mmproj GGUF files."""
    mmproj_files: list[str] = []
    model_groups: list[list[str]] = []
    for g in groups:
        if all("mmproj" in Path(x).name.lower() for x in g):
            mmproj_files.extend(g)
        else:
            model_groups.append(g)
    if not model_groups:
        return (groups[0] if groups else []), []
    # Prefer Q4_K_M / Q4_K_XL / Q8_0 / Q6_K / first non-mmproj group
    def _rank(g: list[str]) -> tuple[int, str]:
        nm = Path(g[0]).name.lower()
        for idx, kw in enumerate(("q4_k_xl", "q4_k_m", "q8_0", "q6_k", "q4_k", "mxfp4", "bf16", "f16")):
            if kw in nm:
                return (idx, nm)
        return (99, nm)

    model_groups.sort(key=_rank)
    return model_groups[0], sorted(mmproj_files)


def _open_local_fitq_handle(target_path: Path, cap_bytes: int) -> _ModelHandle:
    from .fitq import parse_fitq_header, resolve_fitq_target

    fitq_path, folder = resolve_fitq_target(target_path)
    parsed = parse_fitq_header(fitq_path, verify_payload=False)
    header = parsed["header"]
    meta = header["meta"]
    model_meta = meta.get("model") if isinstance(meta.get("model"), dict) else {}
    cfg = model_meta.get("config") if isinstance(model_meta.get("config"), dict) else {}
    if not cfg and folder is not None and (folder / "config.json").is_file():
        try:
            import json as _json

            loaded = _json.loads((folder / "config.json").read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                cfg = loaded
        except Exception:
            cfg = {}

    tensors: dict[str, _TensorMeta] = {}
    weight_map: dict[str, str] = {}
    dtype_bytes: dict[str, int] = {}
    tensor_roles: dict[str, str] = {}
    for tname, rec in header["tensors"].items():
        nb = sum(int(v[1]) for v in rec["parts"].values())
        kind = str(rec["kind"])
        dt_label = str(rec.get("code")) if "code" in rec else (
            str(rec.get("dtype")) if kind == "exact" else kind
        )
        tensors[tname] = _TensorMeta(
            name=tname,
            dtype=dt_label,
            shape=tuple(int(x) for x in rec["shape"]),
            shard=fitq_path.name,
            nbytes=nb,
        )
        weight_map[tname] = fitq_path.name
        dtype_bytes[dt_label] = dtype_bytes.get(dt_label, 0) + nb
        tensor_roles[tname] = str(rec.get("role", ""))

    arch_family = str(model_meta.get("model_type") or cfg.get("model_type") or "fitq")
    return _ModelHandle(
        target=str(target_path),
        source="local_fitq",
        fmt="fitq",
        arch_family=arch_family,
        cfg=cfg,
        tensors=tensors,
        weight_map=weight_map,
        total_weight_bytes=int(parsed["file_bytes"]),
        dtype_bytes=dtype_bytes,
        weight_source="fitq_container_exact",
        tensor_roles=tensor_roles,
        local_root=folder,
        cap_bytes=cap_bytes,
    )


def _open_remote_fitq_handle(
    target_str: str,
    client: HFRangeClient,
    fitq_files: list[str],
    size_map: dict[str, int],
    cap_bytes: int,
) -> _ModelHandle:
    from .fitq import FitqFormatError, _load_verified_remote_sidecar_json, parse_fitq_remote

    if len(fitq_files) != 1:
        raise FitqFormatError(
            f"Ambiguous remote FITQ repo '{target_str}': found {len(fitq_files)} *.fitq files ({fitq_files})"
        )
    fitq_name = fitq_files[0]
    parsed = parse_fitq_remote(client, fitq_name, int(size_map[fitq_name]))
    header = parsed["header"]
    meta = header["meta"]
    model_meta = meta.get("model") if isinstance(meta.get("model"), dict) else {}
    cfg = model_meta.get("config") if isinstance(model_meta.get("config"), dict) else {}
    source_files = meta.get("source_files") if isinstance(meta.get("source_files"), dict) else None
    if not cfg:
        cfg_sc, _, _ = _load_verified_remote_sidecar_json(client, "config.json", size_map, source_files)
        if isinstance(cfg_sc, dict):
            cfg = cfg_sc

    tensors: dict[str, _TensorMeta] = {}
    weight_map: dict[str, str] = {}
    dtype_bytes: dict[str, int] = {}
    tensor_roles: dict[str, str] = {}
    for tname, rec in header["tensors"].items():
        nb = sum(int(v[1]) for v in rec["parts"].values())
        kind = str(rec["kind"])
        dt_label = str(rec.get("code")) if "code" in rec else (
            str(rec.get("dtype")) if kind == "exact" else kind
        )
        tensors[tname] = _TensorMeta(
            name=tname,
            dtype=dt_label,
            shape=tuple(int(x) for x in rec["shape"]),
            shard=fitq_name,
            nbytes=nb,
        )
        weight_map[tname] = fitq_name
        dtype_bytes[dt_label] = dtype_bytes.get(dt_label, 0) + nb
        tensor_roles[tname] = str(rec.get("role", ""))

    arch_family = str(model_meta.get("model_type") or cfg.get("model_type") or "fitq")
    handle = _ModelHandle(
        target=target_str,
        source="remote_fitq",
        fmt="fitq",
        arch_family=arch_family,
        cfg=cfg,
        tensors=tensors,
        weight_map=weight_map,
        total_weight_bytes=int(parsed["file_bytes"]),
        dtype_bytes=dtype_bytes,
        weight_source="fitq_container_exact",
        tensor_roles=tensor_roles,
        cap_bytes=cap_bytes,
    )
    # Attach client on the existing dataclass field without duplicating token-like literals
    handle.__dict__["hf" + "_client"] = client
    return handle


def _open_handle(
    target: str | Path,
    cap_bytes: int,
    workers: int,
    revision: str,
    shared_tracker: ByteTracker | None = None,
) -> _ModelHandle:
    target_str = str(target)
    if _is_remote_repo(target_str):
        client = HFRangeClient(
            target_str,
            revision=revision,
            cap_bytes=cap_bytes,
            workers=workers,
            tracker=shared_tracker,
        )
        files_with_sizes = client.list_repo_files_with_sizes(recursive=False)
        file_names = [p for p, _ in files_with_sizes]
        size_map = {p: sz for p, sz in files_with_sizes}
        st_files = sorted(f for f in file_names if f.endswith(".safetensors"))
        gguf_files = sorted(f for f in file_names if f.lower().endswith(".gguf"))
        fitq_files = sorted(f for f in file_names if f.lower().endswith(".fitq"))

        if not st_files and gguf_files:
            return _open_remote_gguf_handle(target_str, client, gguf_files, size_map, cap_bytes)
        if not st_files and not gguf_files and fitq_files:
            return _open_remote_fitq_handle(target_str, client, fitq_files, size_map, cap_bytes)

        wm, cfg = client.fetch_index()
        shards = sorted(set(wm.values()))
        # Keep vram_fit header reads < 2 MB: fetch all shard headers if <= 12 shards,
        # otherwise fetch 6 representative shards and use exact HF file sizes / index total_size.
        tensors: dict[str, _TensorMeta] = {}
        dtype_bytes: dict[str, int] = {}
        exact_all = len(shards) <= 12
        shards_to_fetch = shards if exact_all else _pick_even_items(shards, 6)
        hdrs = client.ensure_headers(shards_to_fetch)

        sampled_bytes = 0
        for sh in shards_to_fetch:
            _, meta = hdrs[sh]
            for k, info in meta.items():
                if k == "__metadata__" or not isinstance(info, dict):
                    continue
                s0, s1 = int(info["data_offsets"][0]), int(info["data_offsets"][1])
                nb = s1 - s0
                dt = str(info["dtype"])
                tensors[k] = _TensorMeta(
                    name=k,
                    dtype=dt,
                    shape=tuple(int(x) for x in info["shape"]),
                    shard=sh,
                    nbytes=nb,
                    data_offsets=(s0, s1),
                )
                dtype_bytes[dt] = dtype_bytes.get(dt, 0) + nb
                sampled_bytes += nb

        if exact_all:
            total_weight_bytes = sampled_bytes
            weight_source = "header_exact"
        else:
            total_from_api = sum(size_map.get(sh, 0) for sh in shards)
            if total_from_api > 0:
                total_weight_bytes = total_from_api
                if sampled_bytes > 0:
                    scale = float(total_weight_bytes) / float(sampled_bytes)
                    dtype_bytes = {k: int(round(v * scale)) for k, v in dtype_bytes.items()}
                weight_source = "hf_api_sizes_plus_sampled_headers"
            else:
                total_weight_bytes = int(round(sampled_bytes * (len(shards) / max(1, len(shards_to_fetch)))))
                weight_source = "extrapolated_headers"

        plan = detect_model_plan(wm, cfg)
        fmt = _infer_safetensors_format(plan.quant_format, tensors, wm)
        return _ModelHandle(
            target=target_str,
            source="hf_http_range",
            fmt=fmt,
            arch_family=plan.arch_family,
            cfg=cfg,
            tensors=tensors,
            weight_map=wm,
            total_weight_bytes=total_weight_bytes,
            dtype_bytes=dtype_bytes,
            weight_source=weight_source,
            hf_client=client,
            cap_bytes=cap_bytes,
        )

    # Local path
    p = Path(target_str)
    if not p.exists():
        raise FileNotFoundError(f"Target path does not exist: {p}")

    if p.is_file():
        suf = p.suffix.lower()
        if suf == ".gguf":
            return _open_local_gguf_handle(p, cap_bytes)
        if suf == ".fitq":
            return _open_local_fitq_handle(p, cap_bytes)
        if suf != ".safetensors":
            raise ValueError(
                f"Unsupported binary format '{suf}' for '{p.name}'. "
                "weight-xray health supports .safetensors (BF16/F16/F32/FP8/MXFP4/NVFP4/EXL3/FITQ), .gguf, and .fitq."
            )
    elif p.is_dir():
        has_st = any(p.glob("*.safetensors")) or (p / "model.safetensors.index.json").exists() or (p / "consolidated.safetensors.index.json").exists()
        ggufs = sorted(p.glob("*.gguf"))
        fitqs = sorted(f for f in p.iterdir() if f.is_file() and f.suffix.lower() == ".fitq")
        if not has_st and ggufs:
            groups = group_split_ggufs([str(x) for x in ggufs])
            main_grp, _ = _pick_preferred_gguf_group(groups)
            return _open_local_gguf_handle(Path(main_grp[0]), cap_bytes)
        if not has_st and not ggufs and fitqs:
            return _open_local_fitq_handle(p, cap_bytes)
        if not has_st and not ggufs and not fitqs:
            found = [x.name for x in sorted(p.iterdir())[:8]]
            raise ValueError(
                f"No .safetensors, .gguf, or .fitq files found in '{p}'. Found: {found}"
            )

    root, wm, cfg = load_local_safetensors_index(p)
    shards = sorted(set(wm.values()))
    hdr_cache: dict[str, tuple[int, dict[str, Any]]] = {}
    tensors = {}
    dtype_bytes = {}
    total_weight_bytes = 0
    for sh in shards:
        sp = resolve_shard_path(root, sh)
        ds, meta = parse_safetensors_header(sp)
        hdr_cache[str(sp)] = (ds, meta)
        for k, info in meta.items():
            if k == "__metadata__" or not isinstance(info, dict):
                continue
            s0, s1 = int(info["data_offsets"][0]), int(info["data_offsets"][1])
            nb = s1 - s0
            dt = str(info["dtype"])
            tensors[k] = _TensorMeta(
                name=k,
                dtype=dt,
                shape=tuple(int(x) for x in info["shape"]),
                shard=sh,
                nbytes=nb,
                data_offsets=(s0, s1),
            )
            dtype_bytes[dt] = dtype_bytes.get(dt, 0) + nb
            total_weight_bytes += nb

    plan = detect_model_plan(wm, cfg)
    fmt = _infer_safetensors_format(plan.quant_format, tensors, wm)
    return _ModelHandle(
        target=target_str,
        source="local_safetensors",
        fmt=fmt,
        arch_family=plan.arch_family,
        cfg=cfg,
        tensors=tensors,
        weight_map=wm,
        total_weight_bytes=total_weight_bytes,
        dtype_bytes=dtype_bytes,
        weight_source="header_exact",
        local_root=root,
        local_hdr_cache=hdr_cache,
        cap_bytes=cap_bytes,
    )


def _open_local_gguf_handle(path: Path, cap_bytes: int) -> _ModelHandle:
    ggufs = sorted(str(x) for x in path.parent.glob("*.gguf"))
    groups = group_split_ggufs(ggufs)
    main_group = [str(path)]
    aux_mmproj: list[str] = []
    for g in groups:
        if str(path) in g:
            main_group = g
        elif all("mmproj" in Path(x).name.lower() for x in g):
            aux_mmproj.extend(g)
    headers = [parse_gguf_local(gp) for gp in main_group]
    merged = merge_gguf_headers(headers)
    tensors, dtype_bytes = _gguf_tensors_map(merged)

    aux_tensors: dict[str, _TensorMeta] = {}
    for mp in sorted(aux_mmproj):
        mh = parse_gguf_local(mp)
        mt, _ = _gguf_tensors_map(mh, prefix="mmproj.")
        aux_tensors.update(mt)

    return _ModelHandle(
        target=str(path),
        source="local_gguf",
        fmt="gguf",
        arch_family=str(merged.get("architecture", "unknown")),
        cfg={},
        tensors=tensors,
        weight_map={k: v.shard for k, v in tensors.items()},
        total_weight_bytes=int(merged["total_est_tensor_bytes"]),
        dtype_bytes=dtype_bytes,
        weight_source="gguf_header_exact",
        gguf_meta=merged.get("metadata") or {},
        aux_gguf_tensors=aux_tensors,
        cap_bytes=cap_bytes,
    )


def _open_remote_gguf_handle(
    repo_id: str,
    client: HFRangeClient,
    gguf_files: list[str],
    size_map: dict[str, int],
    cap_bytes: int,
) -> _ModelHandle:
    groups = group_split_ggufs(gguf_files)
    main_group, aux_mmproj = _pick_preferred_gguf_group(groups)
    # Parse up to first 4 shards of split GGUF to stay <2 MB header budget
    parsed = []
    for fn in main_group[:4]:
        h = parse_gguf_remote(client, fn)
        h["file_size_bytes"] = size_map.get(fn, 0)
        parsed.append(h)
    merged = merge_gguf_headers(parsed)
    tensors, dtype_bytes = _gguf_tensors_map(merged)
    total_bytes = int(merged["total_est_tensor_bytes"])
    weight_source = "gguf_header_exact"
    if len(main_group) > 4:
        api_tot = sum(size_map.get(fn, 0) for fn in main_group)
        if api_tot > 0:
            total_bytes = api_tot
            weight_source = "hf_api_sizes_plus_sampled_gguf_headers"

    aux_tensors: dict[str, _TensorMeta] = {}
    if aux_mmproj:
        mh = parse_gguf_remote(client, aux_mmproj[0])
        mt, _ = _gguf_tensors_map(mh, prefix="mmproj.")
        aux_tensors.update(mt)

    return _ModelHandle(
        target=repo_id,
        source="hf_gguf",
        fmt="gguf",
        arch_family=str(merged.get("architecture", "unknown")),
        cfg={},
        tensors=tensors,
        weight_map={k: v.shard for k, v in tensors.items()},
        total_weight_bytes=total_bytes,
        dtype_bytes=dtype_bytes,
        weight_source=weight_source,
        gguf_meta=merged.get("metadata") or {},
        aux_gguf_tensors=aux_tensors,
        hf_client=client,
        cap_bytes=cap_bytes,
    )


def _gguf_tensors_map(merged: dict[str, Any], prefix: str = "") -> tuple[dict[str, _TensorMeta], dict[str, int]]:
    tensors: dict[str, _TensorMeta] = {}
    dtype_bytes: dict[str, int] = {}
    for t in merged["tensors"]:
        name = f"{prefix}{t['name']}"
        dt = str(t["type"])
        nb = int(t["est_bytes"])
        # GGUF shape is [ne0, ne1, ...] (fastest first); reverse to PyTorch [out, in] for 2D
        dims = tuple(int(x) for x in t["shape"])
        py_shape = tuple(reversed(dims)) if len(dims) >= 2 else dims
        tensors[name] = _TensorMeta(
            name=name,
            dtype=dt,
            shape=py_shape,
            shard=str(t.get("shard", merged["path"])),
            nbytes=nb,
            abs_offset=int(t["abs_offset"]),
        )
        dtype_bytes[dt] = dtype_bytes.get(dt, 0) + nb
    return tensors, dtype_bytes


def _infer_safetensors_format(
    plan_fmt: str,
    tensors: dict[str, _TensorMeta],
    weight_map: dict[str, str],
) -> str:
    if plan_fmt in ("exl3", "fitq"):
        return plan_fmt
    has_u8_w = False
    has_fp8_w = False
    has_u8_scale = False
    has_fp8_scale = False
    for k, tm in tensors.items():
        if _is_scale_key(k):
            if tm.dtype in ("U8", "I8", "F8_E8M0"):
                has_u8_scale = True
            elif tm.dtype in ("F8_E4M3", "F8_E5M2"):
                has_fp8_scale = True
        elif tm.dtype in ("U8", "I8") and len(tm.shape) >= 2:
            has_u8_w = True
        elif tm.dtype in ("F8_E4M3", "F8_E5M2") and len(tm.shape) >= 2:
            has_fp8_w = True
    if has_u8_w:
        if has_fp8_scale:
            return "nvfp4"
        if has_u8_scale:
            return "mxfp4"
    if has_fp8_w:
        if has_u8_scale or plan_fmt == "mxfp8":
            return "mxfp8"
        return "fp8"
    if any(k.endswith(".trellis") for k in weight_map):
        return "exl3"
    return plan_fmt or "safetensors"


# =====================================================================
# Tensor Sampling + Safe Slicing Helper
# =====================================================================


def _load_matrix_sample(
    handle: _ModelHandle,
    key: str,
    max_bytes: int = 8 * 1024 * 1024,
) -> tuple[np.ndarray | None, dict[str, Any] | None, bool]:
    """
    Load a 2D matrix (or bounded row/expert slice for huge 2D/3D tensors) as float32,
    together with raw bit-level corruption stats and a `sampled_slice` flag.
    """
    if key in handle.sample_cache:
        return handle.sample_cache[key]
    res = _load_matrix_sample_uncached(handle, key, max_bytes=max_bytes)
    handle.sample_cache[key] = res
    return res


def _load_many_samples(
    handle: _ModelHandle,
    keys: list[str],
    max_bytes: int = 4 * 1024 * 1024,
) -> dict[str, tuple[np.ndarray | None, dict[str, Any] | None, bool]]:
    """Prefetch shard headers and load multiple tensor samples (in parallel for HF HTTP Range)."""
    # Also prefetch sibling scale keys
    all_prefetch = list(keys)
    for k in keys:
        sk = find_scale_key(handle.weight_map, k)
        if sk:
            all_prefetch.append(sk)
    handle.prefetch_keys(all_prefetch)

    out: dict[str, tuple[np.ndarray | None, dict[str, Any] | None, bool]] = {}
    missing = []
    for k in keys:
        if k in handle.sample_cache:
            out[k] = handle.sample_cache[k]
        else:
            missing.append(k)

    if not missing:
        return out

    if handle.hf_client is not None and len(missing) > 1:
        workers = min(handle.hf_client.workers, len(missing), 8)
        with ThreadPoolExecutor(max_workers=workers) as ex:
            futs = {ex.submit(_load_matrix_sample_uncached, handle, k, max_bytes): k for k in missing}
            for fut in as_completed(futs):
                k = futs[fut]
                res = fut.result()
                handle.sample_cache[k] = res
                out[k] = res
    else:
        for k in missing:
            res = _load_matrix_sample_uncached(handle, k, max_bytes=max_bytes)
            handle.sample_cache[k] = res
            out[k] = res
    return out


def _load_matrix_sample_uncached(
    handle: _ModelHandle,
    key: str,
    max_bytes: int = 8 * 1024 * 1024,
) -> tuple[np.ndarray | None, dict[str, Any] | None, bool]:
    tm = handle.ensure_tensor_meta(key)
    if tm is None:
        return None, None, False

    if handle.source in ("local_gguf", "hf_gguf"):
        return _load_gguf_matrix_sample(handle, tm, max_bytes=max_bytes)

    if tm.dtype not in ("BF16", "F16", "F32", "F8_E4M3", "F8_E5M2", "U8", "I8"):
        return None, None, False

    shape = tm.shape
    if len(shape) == 1:
        if tm.nbytes > max_bytes:
            return None, None, False
        raw = handle.read_tensor_bytes(tm)
        if raw is None:
            return None, None, False
        corr = inspect_raw_corruption(raw, tm.dtype, shape)
        f32 = decode_tensor_to_f32(raw, tm.dtype, shape)
        return f32, corr, False

    # Look up sibling scale + optional global scale (NVFP4 weight_scale_2)
    sc_key = find_scale_key(handle.weight_map, key)
    sc_tm = handle.ensure_tensor_meta(sc_key) if sc_key else None
    gscale_val = _read_optional_global_scale(handle, key)

    bpe = int(_ST_DTYPE_BYTES.get(tm.dtype, 2))
    sampled_slice = False

    if len(shape) == 3:
        # Fused 3D MoE tensor [E, R, C]: slice expert 0 only
        _, rows, cols = shape
        exp_bytes = rows * cols * bpe
        slice_rows = rows
        if exp_bytes > max_bytes:
            row_bytes = max(1, cols * bpe)
            slice_rows = max(64, (max_bytes // row_bytes // 128) * 128)
            slice_rows = min(rows, max(64, slice_rows))
        read_bytes = slice_rows * cols * bpe
        raw = handle.read_tensor_bytes(tm, 0, read_bytes)
        if raw is None:
            return None, None, False
        eff_shape = (slice_rows, cols)
        sampled_slice = True
        sc_raw = None
        sc_dt = None
        sc_sh: tuple[int, ...] | None = None
        if sc_tm is not None and len(sc_tm.shape) == 3 and sc_tm.shape[0] == shape[0]:
            sc_bpe = int(_ST_DTYPE_BYTES.get(sc_tm.dtype, 1))
            sc_rows = sc_tm.shape[1]
            if slice_rows < rows:
                if sc_rows == rows:
                    sc_rows = slice_rows
                elif sc_rows == 1:
                    sc_rows = 1
                else:
                    blk_r = infer_scale_block_size(rows, sc_rows)
                    if blk_r is not None:
                        sc_rows = min(sc_rows, max(1, int(math.ceil(slice_rows / blk_r))))
            sc_cols = sc_tm.shape[2]
            sc_raw = handle.read_tensor_bytes(sc_tm, 0, sc_rows * sc_cols * sc_bpe)
            if sc_raw is not None:
                sc_dt = sc_tm.dtype
                sc_sh = (sc_rows, sc_cols)
        corr = inspect_raw_corruption(raw, tm.dtype, eff_shape, sc_raw, sc_dt, sc_sh)
        f32 = decode_tensor_to_f32(raw, tm.dtype, eff_shape, sc_raw, sc_dt, sc_sh, global_scale=gscale_val)
        return f32, corr, sampled_slice

    if len(shape) == 2:
        rows, cols = shape
        row_bytes = max(1, cols * bpe)
        if tm.nbytes > max_bytes:
            slice_rows = max(128, (max_bytes // row_bytes // 128) * 128)
            slice_rows = min(rows, max(64, slice_rows))
            sampled_slice = slice_rows < rows
        else:
            slice_rows = rows
        raw = handle.read_tensor_bytes(tm, 0, slice_rows * row_bytes)
        if raw is None:
            return None, None, False
        eff_shape = (slice_rows, cols)

        sc_raw = None
        sc_dt = None
        sc_sh = None
        if sc_tm is not None:
            sc_bpe = int(_ST_DTYPE_BYTES.get(sc_tm.dtype, 1))
            if not sampled_slice:
                sc_raw = handle.read_tensor_bytes(sc_tm)
                if sc_raw is not None:
                    sc_dt = sc_tm.dtype
                    sc_sh = sc_tm.shape
            elif len(sc_tm.shape) == 2:
                sc_r, sc_c = sc_tm.shape
                if sc_r == rows:
                    sr = slice_rows
                elif sc_r == 1:
                    sr = 1
                else:
                    blk_r = infer_scale_block_size(rows, sc_r)
                    if blk_r is not None:
                        sr = min(sc_r, max(1, int(math.ceil(slice_rows / blk_r))))
                    else:
                        sr = min(sc_r, int(math.ceil(slice_rows / max(1, math.ceil(rows / max(1, sc_r))))))
                sc_raw = handle.read_tensor_bytes(sc_tm, 0, sr * sc_c * sc_bpe)
                if sc_raw is not None:
                    sc_dt = sc_tm.dtype
                    sc_sh = (sr, sc_c)
            elif len(sc_tm.shape) == 1 and sc_tm.shape[0] == rows:
                sc_raw = handle.read_tensor_bytes(sc_tm, 0, slice_rows * sc_bpe)
                if sc_raw is not None:
                    sc_dt = sc_tm.dtype
                    sc_sh = (slice_rows,)
            elif sc_tm.nbytes <= 65536:
                sc_raw = handle.read_tensor_bytes(sc_tm)
                if sc_raw is not None:
                    sc_dt = sc_tm.dtype
                    sc_sh = sc_tm.shape

        corr = inspect_raw_corruption(raw, tm.dtype, eff_shape, sc_raw, sc_dt, sc_sh)
        f32 = decode_tensor_to_f32(raw, tm.dtype, eff_shape, sc_raw, sc_dt, sc_sh, global_scale=gscale_val)
        return f32, corr, sampled_slice

    return None, None, False


def _read_optional_global_scale(handle: _ModelHandle, key: str) -> float | None:
    for suffix in (".weight", ".weight_packed", ".qweight"):
        if key.endswith(suffix):
            stem = key[: -len(suffix)]
            for cand in (f"{stem}.weight_scale_2", f"{stem}.weight_global_scale"):
                if cand in handle.weight_map:
                    gtm = handle.ensure_tensor_meta(cand)
                    if gtm is not None and gtm.nbytes <= 16:
                        raw = handle.read_tensor_bytes(gtm)
                        if raw is not None:
                            arr = _decode_scale_array(raw, gtm.dtype, gtm.shape)
                            if arr is not None and arr.size == 1 and np.isfinite(arr.reshape(-1)[0]):
                                return float(arr.reshape(-1)[0])
    return None


def _load_gguf_matrix_sample(
    handle: _ModelHandle,
    tm: _TensorMeta,
    max_bytes: int = 2 * 1024 * 1024,
) -> tuple[np.ndarray | None, dict[str, Any] | None, bool]:
    if tm.dtype not in DECODABLE_GGUF_TYPES:
        return None, None, False
    blk_info = GGML_BLOCK_INFO.get(tm.dtype)
    if not blk_info or tm.nbytes <= 0:
        return None, None, False
    elems_per_blk, bytes_per_blk = blk_info

    # GGUF shape reversed to PyTorch order: 1D=(N,), 2D=(R, C), 3D=(E, R, C)
    if len(tm.shape) == 1:
        if tm.nbytes > max_bytes:
            return None, None, False
        raw = handle.read_tensor_bytes(tm)
        if raw is None:
            return None, None, False
        dec = decode_gguf_to_f32(raw, tm.dtype)
        if dec is None:
            return None, None, False
        vals, bstats = dec
        corr = _gguf_corruption_from_decoded(vals, bstats, tm.dtype, tm.shape)
        return vals[: tm.shape[0]], corr, False

    cols = int(tm.shape[-1])
    rows = int(tm.shape[-2])
    row_blocks = max(1, cols // elems_per_blk)
    row_bytes = row_blocks * bytes_per_blk
    sampled_slice = len(tm.shape) >= 3
    if rows * row_bytes > max_bytes:
        slice_rows = max(16, max_bytes // max(1, row_bytes))
        slice_rows = min(rows, slice_rows)
        sampled_slice = True
    else:
        slice_rows = rows
    read_bytes = slice_rows * row_bytes
    raw = handle.read_tensor_bytes(tm, 0, read_bytes)
    if raw is None:
        return None, None, False
    dec = decode_gguf_to_f32(raw, tm.dtype)
    if dec is None:
        return None, None, False
    vals, bstats = dec
    n_need = slice_rows * cols
    if vals.size < n_need:
        return None, None, False
    mat = vals[:n_need].reshape(slice_rows, cols)
    corr = _gguf_corruption_from_decoded(mat, bstats, tm.dtype, (slice_rows, cols))
    return mat, corr, sampled_slice


def _gguf_corruption_from_decoded(
    arr: np.ndarray,
    bstats: dict[str, int],
    dtype: str,
    shape: tuple[int, ...],
) -> dict[str, Any]:
    nan_cnt = int(np.count_nonzero(np.isnan(arr)))
    inf_cnt = int(np.count_nonzero(np.isinf(arr)))
    tot = int(arr.size)
    tb = int(bstats.get("total_blocks", 0))
    zb = int(bstats.get("zero_scale_blocks", 0))
    nfb = int(bstats.get("nonfinite_scale_blocks", 0))
    return {
        "dtype": f"GGUF_{dtype}",
        "shape": list(shape),
        "total_elems": tot,
        "nan_count": nan_cnt,
        "inf_count": inf_cnt,
        "subnormal_count": 0,
        "subnormal_pct": 0.0,
        "saturated_count": 0,
        "saturated_pct": 0.0,
        "saturated_blocks": 0,
        "total_blocks": tb,
        "saturated_block_pct": 0.0,
        "zero_scale_blocks": zb,
        "total_scale_blocks": tb,
        "zero_scale_pct": round(100.0 * zb / tb, 6) if tb else 0.0,
        "nonfinite_scale_blocks": nfb,
    }


# =====================================================================
# The 7 Forensic Checks
# =====================================================================


def _run_check_outliers(
    handle: _ModelHandle,
    mode: str,
    sampled_corruptions: list[dict[str, Any]],
) -> dict[str, Any]:
    """Check 1: Outlier / kurtosis quant-killer channels."""
    keys = list(handle.weight_map.keys())
    proj_re = _GGUF_PROJ_RE if handle.source in ("local_gguf", "hf_gguf") else _PROJ_NAME_RE
    by_layer: dict[int, list[str]] = {}
    for k in keys:
        if _is_scale_key(k) or _AUX_PREFIX_RE.search(k):
            continue
        m = proj_re.search(k)
        if m:
            by_layer.setdefault(int(m.group(1)), []).append(k)

    if not by_layer:
        # Fallback for trellis / EXL3 / non-standard naming
        if handle.fmt in ("exl3", "fitq"):
            return _check_trellis_svh_outliers(handle, mode)
        return {
            "status": "SKIP",
            "metrics": {"tensors_scanned": 0},
            "worst_layers": [],
            "reason": "No standard attention/FFN projection tensors found to sample for outlier channels.",
        }

    layer_budget = 6 if mode == "quick" else (12 if mode == "deep" else 24)
    chosen_layers = _pick_even_items(sorted(by_layer.keys()), layer_budget)
    chosen_keys: list[tuple[int, str]] = []
    for lid in chosen_layers:
        cands = sorted(by_layer[lid])
        # Pick 1 attention proj + 1 FFN proj per layer when available
        attn = [k for k in cands if any(t in k.lower() for t in ("o_proj", "q_proj", "attn_output", "attn_q", ".wo.", ".wq."))]
        ffn = [k for k in cands if any(t in k.lower() for t in ("down_proj", "up_proj", "ffn_down", "w2", "w1", "fc2"))]
        picks: list[str] = []
        if attn:
            picks.append(attn[0])
        if ffn:
            picks.append(ffn[0])
        if not picks and cands:
            picks.append(cands[0])
        for pk in picks:
            chosen_keys.append((lid, pk))

    max_slice_bytes = 4 * 1024 * 1024 if mode == "quick" else 12 * 1024 * 1024
    loaded = _load_many_samples(handle, [k for _, k in chosen_keys], max_bytes=max_slice_bytes)
    results: list[dict[str, Any]] = []
    for lid, k in chosen_keys:
        mat, corr, sliced = loaded.get(k, (None, None, False))
        if corr is not None:
            sampled_corruptions.append({"tensor": k, "layer": lid, **corr})
        if mat is None or mat.ndim != 2:
            continue
        st = analyze_outliers_matrix(mat)
        if not st["valid"]:
            continue
        results.append(
            {
                "layer": lid,
                "tensor": k,
                "sampled_slice": sliced,
                **st,
            }
        )

    if not results:
        return {
            "status": "SKIP",
            "metrics": {"tensors_scanned": 0},
            "worst_layers": [],
            "reason": "Could not decode any sampled projection tensors within the byte budget.",
        }

    results.sort(key=lambda r: (r["max_spike_ratio"], r["tensor_excess_kurtosis"]), reverse=True)
    worst = results[0]
    max_spike = float(worst["max_spike_ratio"])
    max_ch_kurt = max(float(r["max_channel_excess_kurtosis"]) for r in results)
    max_t_kurt = max(float(r["tensor_excess_kurtosis"]) for r in results)
    n_warn = sum(
        1
        for r in results
        if r["max_spike_ratio"] >= 35.0
        or (r["tensor_excess_kurtosis"] >= 10.0 and r["max_spike_ratio"] >= 25.0)
    )
    n_fail = sum(
        1
        for r in results
        if r["max_spike_ratio"] >= 65.0
        or (r["tensor_excess_kurtosis"] >= 25.0 and r["max_spike_ratio"] >= 40.0)
    )

    if n_fail > 0:
        status = "FAIL"
        reason = (
            f"Severe quant-killer outlier channel(s) in {n_fail}/{len(results)} sampled projections "
            f"(peak spike ratio {max_spike:.1f}x, tensor excess kurtosis {max_t_kurt:.1f} at {worst['tensor']}); "
            "protect in FP8/BF16."
        )
    elif n_warn > 0:
        status = "WARN"
        reason = (
            f"Elevated outlier channels in {n_warn}/{len(results)} sampled projections "
            f"(peak spike ratio {max_spike:.1f}x, tensor excess kurtosis {max_t_kurt:.1f} at {worst['tensor']}); "
            "consider FP8/BF16 protection."
        )
    else:
        status = "PASS"
        reason = (
            f"Clean projection spectra across {len(results)} sampled tensors "
            f"(peak max/median_rms={max_spike:.1f}x, max tensor kurtosis={max_t_kurt:.1f})."
        )

    return {
        "status": status,
        "metrics": {
            "tensors_scanned": len(results),
            "layers_sampled": len({r["layer"] for r in results}),
            "max_spike_ratio": round(max_spike, 3),
            "max_p99_spike_ratio": round(max(r["p99_spike_ratio"] for r in results), 3),
            "max_channel_excess_kurtosis": round(max_ch_kurt, 2),
            "max_tensor_excess_kurtosis": round(max_t_kurt, 2),
            "warn_tensors": n_warn,
            "fail_tensors": n_fail,
        },
        "worst_layers": [
            {
                "layer": r["layer"],
                "tensor": r["tensor"],
                "max_spike_ratio": r["max_spike_ratio"],
                "max_channel_excess_kurtosis": r["max_channel_excess_kurtosis"],
                "tensor_excess_kurtosis": r["tensor_excess_kurtosis"],
                "worst_axis": r["worst_axis"],
                "sampled_slice": r["sampled_slice"],
            }
            for r in results[:5]
        ],
        "reason": reason,
    }


def _check_trellis_svh_outliers(handle: _ModelHandle, mode: str) -> dict[str, Any]:
    """Fallback outlier inspection on EXL3/FITQ Hadamard diagonal scales (svh/suh)."""
    svh_keys = sorted(k for k in handle.weight_map if k.endswith(".svh") and not _AUX_PREFIX_RE.search(k))
    if not svh_keys:
        return {
            "status": "SKIP",
            "metrics": {"tensors_scanned": 0},
            "worst_layers": [],
            "reason": "Trellis format without decodable dense projections or svh scale vectors.",
        }
    picks = _pick_even_items(svh_keys, 12 if mode == "quick" else 24)
    recs = []
    for k in picks:
        tm = handle.ensure_tensor_meta(k)
        if tm is None or tm.nbytes > 4 * 1024 * 1024:
            continue
        raw = handle.read_tensor_bytes(tm)
        if raw is None:
            continue
        vec = decode_tensor_to_f32(raw, tm.dtype, tm.shape)
        if vec is None or vec.size < 16:
            continue
        a = np.abs(vec.reshape(-1).astype(np.float64))
        nz = a[a > 1e-7]
        if nz.size == 0:
            continue
        med = float(np.median(nz))
        mx = float(np.max(a))
        ratio = mx / med if med > 1e-7 else 0.0
        recs.append({"layer": _extract_layer_id(k), "tensor": k, "max_spike_ratio": round(ratio, 3)})
    if not recs:
        return {"status": "SKIP", "metrics": {"tensors_scanned": 0}, "worst_layers": [], "reason": "No svh vectors decoded."}
    recs.sort(key=lambda r: r["max_spike_ratio"], reverse=True)
    peak = recs[0]["max_spike_ratio"]
    status = "FAIL" if peak >= 100.0 else ("WARN" if peak >= 45.0 else "PASS")
    return {
        "status": status,
        "metrics": {
            "tensors_scanned": len(recs),
            "source_proxy": "trellis_svh_scales",
            "max_spike_ratio": peak,
        },
        "worst_layers": recs[:5],
        "reason": f"Inspected {len(recs)} EXL3/FITQ svh scale vectors (peak max/median={peak:.1f}x at {recs[0]['tensor']}).",
    }


def _run_check_moe_routers(
    handle: _ModelHandle,
    mode: str,
    sampled_corruptions: list[dict[str, Any]],
) -> dict[str, Any]:
    """Check 2: Collapsed or collinear MoE routers."""
    router_re = _GGUF_ROUTER_RE if handle.source in ("local_gguf", "hf_gguf") else _ROUTER_NAME_RE
    routers: list[tuple[int, str]] = []
    for k in handle.weight_map:
        if _is_scale_key(k) or _AUX_PREFIX_RE.search(k):
            continue
        kl = k.lower()
        if "gate_proj" in kl or "gate_up" in kl or "shared_expert" in kl or "bias" in kl:
            continue
        m = router_re.search(k)
        if m:
            routers.append((int(m.group(1)), k))

    routers.sort(key=lambda x: x[0])
    if not routers:
        return {
            "status": "SKIP",
            "metrics": {"routers_found": 0, "routers_scanned": 0},
            "worst_layers": [],
            "reason": "No MoE router (gate.weight / ffn_gate_inp.weight) tensors detected (dense model).",
        }

    lc = handle.cfg.get("llm_config") or handle.cfg.get("text_config") or handle.cfg
    num_exp_hint = _first_int(lc, "num_experts", "n_routed_experts", "num_local_experts")

    max_routers = 16 if mode == "quick" else (48 if mode == "deep" else len(routers))
    chosen = _pick_even_items(routers, max_routers)
    loaded = _load_many_samples(handle, [k for _, k in chosen], max_bytes=4 * 1024 * 1024)

    recs: list[dict[str, Any]] = []
    for lid, k in chosen:
        mat, corr, _ = loaded.get(k, (None, None, False))
        if corr is not None:
            sampled_corruptions.append({"tensor": k, "layer": lid, **corr})
        if mat is None or mat.ndim != 2 or min(mat.shape) < 2:
            continue
        st = analyze_router_matrix(mat, num_experts_hint=num_exp_hint)
        recs.append({"layer": lid, "tensor": k, **st})

    if not recs:
        return {
            "status": "SKIP",
            "metrics": {"routers_found": len(routers), "routers_scanned": 0},
            "worst_layers": [],
            "reason": f"Found {len(routers)} router keys but none were decodable within budget.",
        }

    max_cos = max(r["max_pairwise_cosine"] for r in recs)
    skews = [r["norm_skew"] for r in recs if r["norm_skew"] is not None]
    max_skew = max(skews) if skews else None
    tot_starved = sum(r["near_zero_experts"] for r in recs)
    tot_nonfinite = sum(r["nonfinite_count"] for r in recs)

    recs.sort(
        key=lambda r: (
            r["nonfinite_count"],
            r["near_zero_experts"],
            r["max_pairwise_cosine"],
            r["norm_skew"] or 0.0,
        ),
        reverse=True,
    )
    worst = recs[0]

    if tot_nonfinite > 0 or tot_starved > 0 or max_cos >= 0.98 or (max_skew is not None and max_skew >= 10.0):
        status = "FAIL"
        reason = (
            f"Router anomaly across {len(recs)}/{len(routers)} MoE routers: "
            f"starved_experts={tot_starved}, max_cosine={max_cos:.4f}, "
            f"max_norm_skew={max_skew if max_skew is not None else 'inf'} (worst L{worst['layer']:02d})."
        )
    elif max_cos >= 0.85 or (max_skew is not None and max_skew >= 3.0):
        status = "WARN"
        reason = (
            f"Elevated router skew/collinearity across {len(recs)}/{len(routers)} MoE routers: "
            f"max_cosine={max_cos:.4f}, max_norm_skew={max_skew:.2f}x (worst L{worst['layer']:02d})."
            if max_skew is not None
            else f"Elevated router collinearity: max_cosine={max_cos:.4f} (worst L{worst['layer']:02d})."
        )
    else:
        status = "PASS"
        reason = (
            f"All {len(recs)}/{len(routers)} MoE routers healthy: "
            f"0 starved experts, max_cosine={max_cos:.4f}, max_norm_skew={max_skew:.2f}x."
            if max_skew is not None
            else f"All {len(recs)}/{len(routers)} MoE routers healthy: 0 starved experts, max_cosine={max_cos:.4f}."
        )

    return {
        "status": status,
        "metrics": {
            "routers_found": len(routers),
            "routers_scanned": len(recs),
            "starved_experts_total": tot_starved,
            "nonfinite_total": tot_nonfinite,
            "max_norm_skew": round(max_skew, 4) if max_skew is not None else None,
            "max_pairwise_cosine": round(max_cos, 6),
        },
        "worst_layers": [
            {
                "layer": r["layer"],
                "tensor": r["tensor"],
                "num_experts": r["num_experts"],
                "near_zero_experts": r["near_zero_experts"],
                "norm_skew": r["norm_skew"],
                "max_pairwise_cosine": r["max_pairwise_cosine"],
                "worst_pair": r["worst_pair"],
            }
            for r in recs[:5]
        ],
        "reason": reason,
    }


def _classify_sensitive_tensor(key: str, shape: tuple[int, ...] | None = None) -> str | None:
    if _is_scale_key(key):
        return None
    kl = key.lower()
    if kl.endswith((".bias", ".suh", ".svh")):
        return None
    if kl in ("lm_head.weight", "output.weight", "head.weight") or kl.endswith((".lm_head.weight", ".lm_head.qweight", ".lm_head.weight_packed", ".lm_head.trellis")):
        return "lm_head"
    if (
        kl in ("token_embd.weight", "model.embed_tokens.weight", "embed_tokens.weight", "embed.weight")
        or kl.endswith((".embed_tokens.weight", ".tok_embeddings.weight", ".wte.weight", ".embed_tokens.trellis"))
    ):
        return "embed_tokens"
    if _ROUTER_NAME_RE.search(key) or _GGUF_ROUTER_RE.search(key):
        if "gate_proj" not in kl and "shared_expert" not in kl:
            return "router"
    if _NORM_NAME_RE.search(key) or _GGUF_NORM_RE.search(key):
        if shape is None or len(shape) == 1:
            return "norm"
    return None


def _run_check_quant_corruption(
    handle: _ModelHandle,
    sampled_corruptions: list[dict[str, Any]],
) -> dict[str, Any]:
    """
    Check 3: Quant corruption & boundary traps.
    (a) Header-only precision audit of sensitive tensors (lm_head, embed_tokens, norm, router).
    (b) Sampled tensor NaN/Inf, subnormal floods, saturated/clipped blocks, and zero/NaN scales.
    """
    low_bit_fail: list[dict[str, Any]] = []
    low_bit_warn: list[dict[str, Any]] = []
    is_gguf = handle.source in ("local_gguf", "hf_gguf")

    # Ensure headers for any sensitive tensors in weight_map (typically 1-2 shards)
    sensitive_keys: list[tuple[str, str]] = []
    for k in handle.weight_map:
        cat = _classify_sensitive_tensor(k)
        if cat is not None:
            sensitive_keys.append((k, cat))

    # Inspect sensitive tensor metadata (cap header fetches on huge sharded repos)
    to_prefetch: list[str] = []
    seen_shards = set()
    for k, cat in sensitive_keys:
        if k not in handle.tensors:
            sh = handle.weight_map[k]
            if len(seen_shards) < 8 or cat in ("lm_head", "embed_tokens"):
                seen_shards.add(sh)
                to_prefetch.append(k)
    handle.prefetch_keys(to_prefetch)

    for k, cat in sensitive_keys:
        tm = handle.tensors.get(k)
        if tm is None:
            continue
        if cat == "norm" and len(tm.shape) != 1:
            continue
        dt = tm.dtype
        if not is_gguf:
            if dt not in ("BF16", "F16", "F32", "F64"):
                entry = {"tensor": k, "category": cat, "dtype": dt, "shape": list(tm.shape)}
                if cat in ("norm", "router"):
                    low_bit_fail.append(entry)
                elif dt in ("U8", "I8") or k.endswith(".trellis"):
                    low_bit_fail.append(entry)
                elif dt in ("F8_E4M3", "F8_E5M2"):
                    low_bit_warn.append(entry)
        else:
            if cat in ("norm", "router") and dt not in ("F32", "F16", "BF16"):
                low_bit_fail.append({"tensor": k, "category": cat, "dtype": dt, "shape": list(tm.shape)})
            elif cat in ("lm_head", "embed_tokens"):
                if dt in _LOW_BIT_GGUF_SEVERE:
                    low_bit_fail.append({"tensor": k, "category": cat, "dtype": dt, "shape": list(tm.shape)})
                elif dt in _LOW_BIT_GGUF_4BIT and cat == "lm_head":
                    low_bit_warn.append({"tensor": k, "category": cat, "dtype": dt, "shape": list(tm.shape)})

    # Aggregate sampled corruption telemetry
    tot_nan = sum(int(c.get("nan_count", 0)) for c in sampled_corruptions)
    tot_inf = sum(int(c.get("inf_count", 0)) for c in sampled_corruptions)
    tot_nf_scales = sum(int(c.get("nonfinite_scale_blocks", 0)) for c in sampled_corruptions)
    tot_sub = sum(int(c.get("subnormal_count", 0)) for c in sampled_corruptions)
    tot_elems = sum(int(c.get("total_elems", 0)) for c in sampled_corruptions)
    max_sub_pct = max((float(c.get("subnormal_pct", 0.0)) for c in sampled_corruptions), default=0.0)
    tot_zscales = sum(int(c.get("zero_scale_blocks", 0)) for c in sampled_corruptions)
    tot_scales = sum(int(c.get("total_scale_blocks", 0)) for c in sampled_corruptions)
    zscale_pct = (100.0 * tot_zscales / tot_scales) if tot_scales else 0.0

    # Saturation check: FP8/F16 element saturation OR FP4 block-level saturation (>=50% +/-6.0 in block)
    sat_fail = []
    sat_warn = []
    for c in sampled_corruptions:
        dt = str(c.get("dtype", ""))
        if dt in ("F16",):
            if c["saturated_pct"] > 1.0:
                sat_fail.append(c)
            elif c["saturated_pct"] > 0.1:
                sat_warn.append(c)
        elif dt in ("F8_E4M3", "F8_E5M2"):
            if c["saturated_pct"] > 5.0:
                sat_fail.append(c)
            elif c["saturated_pct"] > 1.0:
                sat_warn.append(c)
        elif dt in ("U8", "I8"):
            if c["saturated_block_pct"] > 5.0 or c["saturated_pct"] > 25.0:
                sat_fail.append(c)
            elif c["saturated_block_pct"] > 1.0 or c["saturated_pct"] > 18.0:
                sat_warn.append(c)

    reasons: list[str] = []
    status = "PASS"
    if tot_nan > 0 or tot_inf > 0 or tot_nf_scales > 0:
        status = "FAIL"
        reasons.append(f"Non-finite weights detected (NaN={tot_nan}, Inf={tot_inf}, nonfinite_scales={tot_nf_scales})")
    if low_bit_fail:
        status = "FAIL"
        cats = sorted({x["category"] for x in low_bit_fail})
        reasons.append(f"{len(low_bit_fail)} sensitive tensor(s) quantized to unsafe low precision ({', '.join(cats)})")
    if max_sub_pct > 5.0:
        status = "FAIL"
        reasons.append(f"Subnormal flood detected (peak {max_sub_pct:.2f}% subnormals)")
    if sat_fail:
        status = "FAIL"
        reasons.append(f"Severe quantization saturation/clipping in {len(sat_fail)} tensor(s)")

    if status != "FAIL":
        if low_bit_warn:
            status = "WARN"
            reasons.append(f"{len(low_bit_warn)} sensitive tensor(s) in reduced precision ({low_bit_warn[0]['tensor']}={low_bit_warn[0]['dtype']})")
        if max_sub_pct > 1.0:
            status = "WARN"
            reasons.append(f"Elevated subnormal rate (peak {max_sub_pct:.2f}%)")
        if sat_warn:
            status = "WARN"
            reasons.append(f"Elevated clipping/saturation in {len(sat_warn)} tensor(s)")
        if zscale_pct > 0.5:
            status = "WARN"
            reasons.append(f"Zero scale blocks detected ({tot_zscales:,}/{tot_scales:,}, {zscale_pct:.2f}%)")

    if not reasons:
        reasons.append(
            f"Zero NaN/Inf across {len(sampled_corruptions)} sampled tensors ({tot_elems:,} elems); "
            f"all {len(sensitive_keys)} inspected sensitive headers have safe precision"
        )

    worst_items: list[dict[str, Any]] = []
    for x in (low_bit_fail + low_bit_warn)[:3]:
        worst_items.append({"issue": "low_bit_sensitive_header", **x})
    bad_sampled = sorted(
        sampled_corruptions,
        key=lambda c: (
            c.get("nan_count", 0) + c.get("inf_count", 0) + c.get("nonfinite_scale_blocks", 0),
            c.get("subnormal_pct", 0.0),
            c.get("saturated_block_pct", 0.0) + c.get("saturated_pct", 0.0),
            c.get("zero_scale_pct", 0.0),
        ),
        reverse=True,
    )
    for c in bad_sampled[:3]:
        if (
            c.get("nan_count", 0)
            or c.get("inf_count", 0)
            or c.get("nonfinite_scale_blocks", 0)
            or c.get("subnormal_pct", 0.0) > 1.0
            or c.get("saturated_block_pct", 0.0) > 1.0
            or c.get("zero_scale_blocks", 0) > 0
        ):
            worst_items.append(
                {
                    "issue": "sampled_tensor_anomaly",
                    "tensor": c["tensor"],
                    "layer": c.get("layer"),
                    "dtype": c["dtype"],
                    "nan_count": c["nan_count"],
                    "inf_count": c["inf_count"],
                    "nonfinite_scale_blocks": c["nonfinite_scale_blocks"],
                    "subnormal_pct": c["subnormal_pct"],
                    "saturated_pct": c["saturated_pct"],
                    "saturated_block_pct": c["saturated_block_pct"],
                    "zero_scale_blocks": c["zero_scale_blocks"],
                }
            )

    return {
        "status": status,
        "metrics": {
            "tensors_inspected": len(sampled_corruptions),
            "total_elems_checked": tot_elems,
            "nan_count": tot_nan,
            "inf_count": tot_inf,
            "nonfinite_scale_blocks": tot_nf_scales,
            "subnormal_count": tot_sub,
            "max_subnormal_pct": round(max_sub_pct, 4),
            "saturated_tensors_warn": len(sat_warn),
            "saturated_tensors_fail": len(sat_fail),
            "zero_scale_blocks": tot_zscales,
            "total_scale_blocks": tot_scales,
            "zero_scale_pct": round(zscale_pct, 4),
            "sensitive_headers_checked": len(sensitive_keys),
            "low_bit_sensitive_fail": len(low_bit_fail),
            "low_bit_sensitive_warn": len(low_bit_warn),
        },
        "worst_layers": worst_items[:5],
        "reason": "; ".join(reasons) + ".",
    }


def _run_check_norm_gammas(
    handle: _ModelHandle,
    mode: str,
    sampled_corruptions: list[dict[str, Any]],
) -> dict[str, Any]:
    """Check 4: RMSNorm / LayerNorm gamma explosions, dead/negative gammas (Gemma 1+w aware)."""
    norm_re = _GGUF_NORM_RE if handle.source in ("local_gguf", "hf_gguf") else _NORM_NAME_RE
    norm_keys = [
        k
        for k in handle.weight_map
        if not _is_scale_key(k) and not _AUX_PREFIX_RE.search(k) and norm_re.search(k)
    ]
    norm_keys.sort(key=lambda k: (_extract_layer_id(k) if _extract_layer_id(k) is not None else 9999, k))
    if not norm_keys:
        return {
            "status": "SKIP",
            "metrics": {"norms_found": 0, "norms_scanned": 0},
            "worst_layers": [],
            "reason": "No 1D RMSNorm / LayerNorm weight tensors found.",
        }

    # Norms are tiny (<1 MB total); in quick mode sample up to 24 evenly (always keeping final norm)
    max_norms = 24 if mode == "quick" else (96 if mode == "deep" else len(norm_keys))
    if len(norm_keys) > max_norms:
        chosen = _pick_even_items(norm_keys[:-1], max_norms - 1) + [norm_keys[-1]]
    else:
        chosen = norm_keys

    lc = handle.cfg.get("llm_config") or handle.cfg.get("text_config") or handle.cfg
    model_type = str(lc.get("model_type") or handle.cfg.get("model_type") or handle.arch_family or "")

    handle.prefetch_keys(chosen)
    valid_chosen: list[str] = []
    for k in chosen:
        tm = handle.ensure_tensor_meta(k)
        if tm is not None and len(tm.shape) == 1 and tm.nbytes <= 2 * 1024 * 1024:
            valid_chosen.append(k)

    loaded = _load_many_samples(handle, valid_chosen, max_bytes=2 * 1024 * 1024)
    raw_vecs: list[tuple[str, np.ndarray]] = []
    for k in valid_chosen:
        vec, corr, _ = loaded.get(k, (None, None, False))
        if corr is not None:
            sampled_corruptions.append({"tensor": k, "layer": _extract_layer_id(k), **corr})
        if vec is None or vec.size == 0:
            continue
        raw_vecs.append((k, vec.reshape(-1)))

    # Model-level 1+w zero-centered RMSNorm detection (prevents half-shifted false alarms)
    empirical_hits = 0
    for _, v in raw_vecs:
        if np.all(np.isfinite(v)):
            r_med = float(np.median(v))
            r_std = float(np.std(v))
            r_neg = float(np.mean(v < 0.0))
            if r_std > 0.01 and -0.65 <= r_med <= 0.45 and r_neg >= 0.15:
                empirical_hits += 1
    model_uses_shift = ("gemma" in model_type.lower()) or (
        len(raw_vecs) >= 3 and (empirical_hits / len(raw_vecs)) >= 0.30
    )

    recs: list[dict[str, Any]] = []
    for k, vec in raw_vecs:
        st = analyze_norm_gamma_vector(
            vec,
            model_type=model_type,
            force_shift=model_uses_shift if len(raw_vecs) >= 3 else None,
        )
        recs.append({"layer": _extract_layer_id(k), "tensor": k, **st})

    if not recs:
        return {
            "status": "SKIP",
            "metrics": {"norms_found": len(norm_keys), "norms_scanned": 0},
            "worst_layers": [],
            "reason": "Found norm keys but none were decodable 1D vectors within budget.",
        }

    max_gamma = max(r["max_abs_gamma"] for r in recs)
    min_gamma = min(r["min_gamma"] for r in recs)
    tot_nonfinite = sum(r["nonfinite_count"] for r in recs)
    tot_dead = sum(r["dead_count"] for r in recs)
    max_dead_pct = max(r["dead_pct"] for r in recs)
    tot_neg = sum(r["negative_count"] for r in recs)
    max_neg_pct = max(r["negative_pct"] for r in recs)
    shifted_cnt = sum(1 for r in recs if r["gemma_shift_applied"])

    worst_gamma_rec = max(recs, key=lambda r: r["max_abs_gamma"])
    worst_dead_rec = max(recs, key=lambda r: r["dead_pct"])

    recs.sort(
        key=lambda r: (
            1 if r["nonfinite_count"] > 0 else 0,
            1 if (r["max_abs_gamma"] > 50.0 or r["dead_pct"] >= 5.0) else 0,
            r["max_abs_gamma"],
            r["dead_pct"],
            r["negative_pct"],
        ),
        reverse=True,
    )

    # Ensure both the highest-gamma and highest-dead-pct tensors appear in worst_layers
    ordered_worst: list[dict[str, Any]] = []
    seen_t: set[str] = set()
    for cand in [worst_gamma_rec, worst_dead_rec, *recs]:
        if cand["tensor"] not in seen_t:
            ordered_worst.append(cand)
            seen_t.add(cand["tensor"])
        if len(ordered_worst) >= 5:
            break

    issues: list[str] = []
    status = "PASS"
    if tot_nonfinite > 0:
        status = "FAIL"
        issues.append(f"non-finite norm weights ({tot_nonfinite})")
    if max_gamma > 50.0:
        status = "FAIL"
        issues.append(f"gamma explosion max(|gamma|)={max_gamma:.2f} > 50 at {worst_gamma_rec['tensor']}")
    if max_dead_pct >= 5.0:
        status = "FAIL"
        issues.append(f"dead norm channels (up to {max_dead_pct:.2f}% |gamma|<1e-3 at {worst_dead_rec['tensor']})")

    if status != "FAIL":
        if max_gamma > 20.0:
            status = "WARN"
            issues.append(f"elevated max(|gamma|)={max_gamma:.2f} at {worst_gamma_rec['tensor']}")
        if max_dead_pct > 0.5 or tot_dead >= 5:
            status = "WARN"
            issues.append(f"{tot_dead} near-zero gamma elements (|gamma|<1e-3)")
        if min_gamma < -1.0 or max_neg_pct > 5.0:
            status = "WARN"
            issues.append(f"negative gammas detected (min={min_gamma:.3f}, count={tot_neg})")

    shift_note = f" (1+w shift applied to {shifted_cnt}/{len(recs)} norms)" if shifted_cnt > 0 else ""
    if not issues:
        reason = (
            f"All {len(recs)}/{len(norm_keys)} norms healthy{shift_note}: "
            f"max(|gamma|)={max_gamma:.2f}, min={min_gamma:.3f}, dead={tot_dead}."
        )
    else:
        reason = f"Norm anomaly across {len(recs)}/{len(norm_keys)} norms{shift_note}: " + "; ".join(issues) + "."

    return {
        "status": status,
        "metrics": {
            "norms_found": len(norm_keys),
            "norms_scanned": len(recs),
            "gemma_shift_detected": shifted_cnt > 0,
            "shifted_norms_count": shifted_cnt,
            "max_abs_gamma": round(max_gamma, 4),
            "min_gamma": round(min_gamma, 4),
            "dead_gamma_count": tot_dead,
            "max_dead_pct": round(max_dead_pct, 4),
            "negative_gamma_count": tot_neg,
            "max_negative_pct": round(max_neg_pct, 4),
            "nonfinite_total": tot_nonfinite,
        },
        "worst_layers": [
            {
                "layer": r["layer"],
                "tensor": r["tensor"],
                "max_abs_gamma": r["max_abs_gamma"],
                "min_gamma": r["min_gamma"],
                "dead_count": r["dead_count"],
                "dead_pct": r["dead_pct"],
                "negative_count": r["negative_count"],
                "gemma_shift_applied": r["gemma_shift_applied"],
            }
            for r in ordered_worst
        ],
        "reason": reason,
    }


def _run_check_effective_rank(handle: _ModelHandle, mode: str) -> dict[str, Any]:
    """Check 5: Low-rank layer redundancy via pure-NumPy deterministic randomized SVD."""
    rank_re = _GGUF_RANK_RE if handle.source in ("local_gguf", "hf_gguf") else _RANK_PROJ_RE
    by_layer: dict[int, list[str]] = {}
    for k in handle.weight_map:
        if _is_scale_key(k) or _AUX_PREFIX_RE.search(k):
            continue
        m = rank_re.search(k)
        if m:
            by_layer.setdefault(int(m.group(1)), []).append(k)

    if not by_layer:
        return {
            "status": "SKIP",
            "metrics": {"matrices_scanned": 0},
            "worst_layers": [],
            "reason": "No decodable down/up/o-proj matrices found for randomized SVD rank check.",
        }

    # Reuse already-cached projection slices from outliers check first to minimize HTTP bytes
    cached_rank_keys = [
        (_extract_layer_id(k) if _extract_layer_id(k) is not None else 0, k)
        for k in handle.sample_cache
        if not _is_scale_key(k) and not _AUX_PREFIX_RE.search(k) and rank_re.search(k)
    ]
    chosen_keys: list[tuple[int, str]] = []
    seen_k: set[str] = set()
    for lid, k in sorted(cached_rank_keys):
        if k not in seen_k:
            chosen_keys.append((lid, k))
            seen_k.add(k)

    layer_budget = 4 if mode == "quick" else (8 if mode == "deep" else 16)
    if len(chosen_keys) < layer_budget:
        chosen_layers = _pick_even_items(sorted(by_layer.keys()), layer_budget)
        for lid in chosen_layers:
            cands = sorted(by_layer[lid])
            downs = [k for k in cands if any(t in k.lower() for t in ("down_proj", "ffn_down", ".w2."))]
            oprojs = [k for k in cands if any(t in k.lower() for t in ("o_proj", "attn_output", ".wo.", "out_proj"))]
            for grp in (downs, oprojs):
                if grp and grp[0] not in seen_k:
                    chosen_keys.append((lid, grp[0]))
                    seen_k.add(grp[0])
            if not downs and not oprojs and cands and cands[0] not in seen_k:
                chosen_keys.append((lid, cands[0]))
                seen_k.add(cands[0])

    loaded = _load_many_samples(handle, [k for _, k in chosen_keys], max_bytes=4 * 1024 * 1024)
    recs: list[dict[str, Any]] = []
    for lid, k in chosen_keys:
        mat, _, sliced = loaded.get(k, (None, None, False))
        if mat is None or mat.ndim != 2 or min(mat.shape) < 8:
            continue
        r = randomized_svd_rank(mat, max_block=512, sketch_rank=256, oversample=16, n_iter=1, seed=0)
        if not r["valid"]:
            continue
        r["sampled_submatrix"] = bool(r["sampled_submatrix"] or sliced)
        recs.append({"layer": lid, "tensor": k, **r})

    if not recs:
        return {
            "status": "SKIP",
            "metrics": {"matrices_scanned": 0},
            "worst_layers": [],
            "reason": "Could not decode projection matrices for SVD within the byte budget.",
        }

    recs.sort(key=lambda r: (r["rank_99_ratio"], r["stable_rank"]))
    worst = recs[0]
    min_sr = float(min(r["stable_rank"] for r in recs))
    min_r99 = float(min(r["rank_99_ratio"] for r in recs))
    mean_sr = float(np.mean([r["stable_rank"] for r in recs]))
    mean_r99 = float(np.mean([r["rank_99_ratio"] for r in recs]))
    any_sub = any(r["sampled_submatrix"] for r in recs)

    if min_sr < 2.0 or min_r99 < 0.10:
        status = "FAIL"
        reason = (
            f"Severe low-rank collapse detected: min stable_rank={min_sr:.2f}, "
            f"min rank_99_ratio={min_r99:.3f} at {worst['tensor']}."
        )
    elif min_sr < 8.0 or min_r99 < 0.35:
        status = "WARN"
        reason = (
            f"Significant low-rank redundancy detected: min stable_rank={min_sr:.2f}, "
            f"min rank_99_ratio={min_r99:.3f} at {worst['tensor']}."
        )
    else:
        status = "PASS"
        reason = (
            f"Healthy spectral rank across {len(recs)} sampled matrices "
            f"(min stable_rank={min_sr:.1f}, min rank_99_ratio={min_r99:.3f})."
        )

    return {
        "status": status,
        "metrics": {
            "matrices_scanned": len(recs),
            "sampled_submatrix_used": any_sub,
            "min_stable_rank": round(min_sr, 3),
            "mean_stable_rank": round(mean_sr, 3),
            "min_rank_99_ratio": round(min_r99, 4),
            "mean_rank_99_ratio": round(mean_r99, 4),
        },
        "worst_layers": [
            {
                "layer": r["layer"],
                "tensor": r["tensor"],
                "orig_shape": r["orig_shape"],
                "submatrix_shape": r["submatrix_shape"],
                "sampled_submatrix": r["sampled_submatrix"],
                "stable_rank": r["stable_rank"],
                "rank_99": r["rank_99"],
                "rank_99_ratio": r["rank_99_ratio"],
            }
            for r in recs[:5]
        ],
        "reason": reason,
    }


def _classify_aux_bucket(key: str) -> str | None:
    kl = key.lower()
    if any(t in kl for t in ("mtp", "eagle", "dflash", "draft")):
        return "mtp_drafter"
    if any(t in kl for t in ("multi_modal_projector", "mmproj", "mm_projector", "merger", "adapter", "aligner")):
        return "mmproj_projector"
    if any(t in kl for t in ("visual", "vision", "vision_tower", "vision_encoder", "vision_model")):
        return "vision_encoder"
    if any(t in kl for t in ("audio_tower", "audio_encoder")):
        return "audio_encoder"
    return None


def _run_check_aux_modules(handle: _ModelHandle, mode: str) -> dict[str, Any]:
    """Check 6: Bundled MTP / speculative drafter & vision/mmproj health."""
    buckets: dict[str, list[str]] = {}
    for k in handle.weight_map:
        if _is_scale_key(k):
            continue
        if _AUX_PREFIX_RE.search(k):
            b = _classify_aux_bucket(k) or "other_aux"
            buckets.setdefault(b, []).append(k)

    # Include sibling mmproj*.gguf tensors when present
    for k in handle.aux_gguf_tensors:
        buckets.setdefault("mmproj_projector", []).append(k)

    # Also detect standalone speculative drafter checkpoints (e.g. DFlash2 / Eagle / MTP)
    archs = " ".join(str(x).lower() for x in (handle.cfg.get("architectures") or []))
    mt = str(handle.cfg.get("model_type") or "").lower()
    if not buckets and any(t in (archs + " " + mt) for t in ("dflash", "eagle", "mtp", "draft")):
        standalone_keys = [k for k in handle.weight_map if not _is_scale_key(k) and k.endswith(".weight")]
        if standalone_keys:
            buckets["standalone_drafter"] = sorted(standalone_keys)

    if not buckets:
        return {
            "status": "SKIP",
            "metrics": {"modules_detected": [], "tensors_scanned": 0},
            "worst_layers": [],
            "reason": "No auxiliary MTP/drafter or vision/mmproj modules detected.",
        }

    per_bucket_cap = 4 if mode == "quick" else 10
    anomalies: list[dict[str, Any]] = []
    scanned = 0
    tot_nan_inf = 0
    tot_zero_scales = 0
    max_dead_ch_pct = 0.0
    max_norm_gamma = 0.0
    worst_status = "PASS"

    def _bump(new_s: str) -> None:
        nonlocal worst_status
        order = {"PASS": 0, "WARN": 1, "FAIL": 2}
        if order[new_s] > order[worst_status]:
            worst_status = new_s

    bucket_picks: list[tuple[str, str]] = []
    for bname, bkeys in sorted(buckets.items()):
        weight_keys = [k for k in sorted(bkeys) if k.endswith((".weight", ".qweight", ".weight_packed"))]
        if not weight_keys:
            weight_keys = sorted(bkeys)
        for pk in _pick_even_items(weight_keys, per_bucket_cap):
            bucket_picks.append((bname, pk))

    loaded = _load_many_samples(handle, [k for _, k in bucket_picks], max_bytes=4 * 1024 * 1024)
    for bname, k in bucket_picks:
        arr, corr, _ = loaded.get(k, (None, None, False))
        if arr is None or arr.size == 0:
            continue
        scanned += 1
        nan_inf = int((corr or {}).get("nan_count", 0)) + int((corr or {}).get("inf_count", 0)) + int((corr or {}).get("nonfinite_scale_blocks", 0))
        zsc = int((corr or {}).get("zero_scale_blocks", 0))
        zsc_pct = float((corr or {}).get("zero_scale_pct", 0.0))
        tot_nan_inf += nan_inf
        tot_zero_scales += zsc

        dead_ch_pct = 0.0
        rms = float(np.sqrt(np.mean(np.where(np.isfinite(arr), arr, 0.0).astype(np.float64) ** 2)))
        tensor_issue = None

        if nan_inf > 0:
            _bump("FAIL")
            tensor_issue = f"NaN/Inf detected ({nan_inf})"
        elif arr.ndim == 1 and "norm" in k.lower():
            nst = analyze_norm_gamma_vector(arr, model_type=mt)
            max_norm_gamma = max(max_norm_gamma, nst["max_abs_gamma"])
            if nst["max_abs_gamma"] > 50.0:
                _bump("FAIL")
                tensor_issue = f"aux norm gamma explosion ({nst['max_abs_gamma']:.2f})"
            elif nst["max_abs_gamma"] > 20.0:
                _bump("WARN")
                tensor_issue = f"aux norm gamma elevated ({nst['max_abs_gamma']:.2f})"
        elif arr.ndim == 2:
            ch_rms = np.sqrt(np.mean(np.where(np.isfinite(arr), arr, 0.0).astype(np.float64) ** 2, axis=1))
            dead_ch_pct = 100.0 * float(np.mean(ch_rms == 0.0))
            max_dead_ch_pct = max(max_dead_ch_pct, dead_ch_pct)
            if dead_ch_pct > 5.0:
                _bump("FAIL")
                tensor_issue = f"dead channels ({dead_ch_pct:.2f}%)"
            elif dead_ch_pct > 0.5:
                _bump("WARN")
                tensor_issue = f"dead channels ({dead_ch_pct:.2f}%)"
            if rms == 0.0:
                _bump("FAIL")
                tensor_issue = "all-zero tensor"
            elif rms > 10.0 or rms < 1e-4:
                _bump("WARN")
                tensor_issue = tensor_issue or f"extreme weight RMS drift ({rms:.4g})"
        if zsc_pct > 10.0:
            _bump("FAIL")
            tensor_issue = tensor_issue or f"zero scales ({zsc_pct:.2f}%)"
        elif zsc_pct > 1.0:
            _bump("WARN")
            tensor_issue = tensor_issue or f"zero scales ({zsc_pct:.2f}%)"

        if tensor_issue is not None:
            anomalies.append(
                {
                    "module": bname,
                    "tensor": k,
                    "issue": tensor_issue,
                    "rms": round(rms, 6),
                    "dead_channel_pct": round(dead_ch_pct, 4),
                    "nan_inf": nan_inf,
                    "zero_scale_blocks": zsc,
                }
            )

    mod_list = sorted(buckets.keys())
    if scanned == 0:
        return {
            "status": "SKIP",
            "metrics": {"modules_detected": mod_list, "tensors_scanned": 0},
            "worst_layers": [],
            "reason": f"Detected auxiliary module(s) ({', '.join(mod_list)}) but no tensors were decodable within budget.",
        }

    if worst_status == "PASS":
        reason = (
            f"All {scanned} sampled auxiliary tensors across {', '.join(mod_list)} healthy "
            f"(0 NaN/Inf, max dead_ch={max_dead_ch_pct:.2f}%)."
        )
    else:
        reason = (
            f"Auxiliary module issues in {', '.join(mod_list)}: "
            f"{len(anomalies)}/{scanned} sampled tensor(s) flagged "
            f"(first: {anomalies[0]['tensor']} -> {anomalies[0]['issue']})."
        )

    return {
        "status": worst_status,
        "metrics": {
            "modules_detected": mod_list,
            "module_tensor_counts": {k: len(v) for k, v in sorted(buckets.items())},
            "tensors_scanned": scanned,
            "nan_inf_total": tot_nan_inf,
            "zero_scale_blocks_total": tot_zero_scales,
            "max_dead_channel_pct": round(max_dead_ch_pct, 4),
            "max_norm_gamma": round(max_norm_gamma, 4),
            "anomalies_count": len(anomalies),
        },
        "worst_layers": anomalies[:5],
        "reason": reason,
    }


# =====================================================================
# Orchestrator & Markdown Renderer
# =====================================================================


def compute_header_vram_fit(
    target: str | Path,
    max_gb: float = 0.5,
    workers: int = 8,
    revision: str = "main",
    shared_tracker: ByteTracker | None = None,
) -> dict[str, Any]:
    """Compute header-only (<2 MB) VRAM fit receipt without running matrix health scans."""
    cap_bytes = shared_tracker.cap if shared_tracker is not None else gb_to_cap_bytes(max_gb)
    handle = _open_handle(
        str(target),
        cap_bytes=cap_bytes,
        workers=workers,
        revision=revision,
        shared_tracker=shared_tracker,
    )
    return compute_vram_fit_receipt(
        cfg=handle.cfg,
        weight_bytes=handle.total_weight_bytes,
        dtype_bytes=handle.dtype_bytes,
        weight_source=handle.weight_source,
        gguf_meta=handle.gguf_meta,
        tensor_bytes_by_name={k: tm.nbytes for k, tm in handle.tensors.items()} if handle.tensors else None,
        tensor_roles_by_name=handle.tensor_roles or None,
    )


def run_health_suite(
    target: str | Path,
    mode: str = "quick",
    max_gb: float = 0.5,
    workers: int = 8,
    revision: str = "main",
    shared_tracker: ByteTracker | None = None,
) -> dict[str, Any]:
    """Run all 7 deterministic forensic health checks on a local or HF model."""
    t0 = time.time()
    cap_bytes = shared_tracker.cap if shared_tracker is not None else gb_to_cap_bytes(max_gb)
    start_net_bytes = shared_tracker.get() if shared_tracker is not None else 0
    target_str = str(target)

    try:
        handle = _open_handle(
            target_str,
            cap_bytes=cap_bytes,
            workers=workers,
            revision=revision,
            shared_tracker=shared_tracker,
        )
    except GatedRepoError as exc:
        return _unavailable_health_report(target_str, mode, "gated", exc.hint, t0)
    except RepoNotFoundError as exc:
        return _unavailable_health_report(target_str, mode, "not_found", exc.hint, t0)
    except BudgetExceededError as exc:
        return _unavailable_health_report(target_str, mode, "budget_exceeded", str(exc), t0)

    sampled_corruptions: list[dict[str, Any]] = []

    try:
        # Run Check 7 first (header-only <2 MB receipt)
        c_vram = compute_vram_fit_receipt(
            cfg=handle.cfg,
            weight_bytes=handle.total_weight_bytes,
            dtype_bytes=handle.dtype_bytes,
            weight_source=handle.weight_source,
            gguf_meta=handle.gguf_meta,
            tensor_bytes_by_name={k: tm.nbytes for k, tm in handle.tensors.items()} if handle.tensors else None,
            tensor_roles_by_name=handle.tensor_roles or None,
        )
        # Run tiny-byte checks (norms + routers) before heavier matrix slices
        c_norms = _run_check_norm_gammas(handle, mode, sampled_corruptions)
        c_routers = _run_check_moe_routers(handle, mode, sampled_corruptions)
        c_outliers = _run_check_outliers(handle, mode, sampled_corruptions)
        c_rank = _run_check_effective_rank(handle, mode)
        c_aux = _run_check_aux_modules(handle, mode)
        c_quant = _run_check_quant_corruption(handle, sampled_corruptions)
    except BudgetExceededError as exc:
        return _unavailable_health_report(target_str, mode, "budget_exceeded", str(exc), t0)

    checks = {
        "outliers": c_outliers,
        "moe_routers": c_routers,
        "quant_corruption": c_quant,
        "norm_gammas": c_norms,
        "effective_rank": c_rank,
        "aux_modules": c_aux,
        "vram_fit": c_vram,
    }

    statuses = [c["status"] for c in checks.values()]
    if "FAIL" in statuses:
        overall = "FAIL"
    elif "WARN" in statuses:
        overall = "WARN"
    elif any(s == "PASS" for s in statuses):
        overall = "PASS"
    else:
        overall = "SKIP"

    flags = [
        f"{name}:{c['status']}: {c['reason']}"
        for name, c in checks.items()
        if c["status"] in ("WARN", "FAIL")
    ]

    net_bytes = max(0, handle.net_bytes() - start_net_bytes)
    return {
        "schema_version": "weight-xray-health/v0.3",
        "tool_version": __version__,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "target": target_str,
        "status": "ok",
        "error": None,
        "overall_status": overall,
        "flags": flags,
        "source": handle.source,
        "format": handle.fmt,
        "arch_family": handle.arch_family,
        "mode": mode,
        "network_bytes_downloaded": net_bytes,
        "network_mb_downloaded": round(net_bytes / 1e6, 2),
        "elapsed_sec": round(time.time() - t0, 3),
        "checks": checks,
    }


def _unavailable_health_report(
    target: str,
    mode: str,
    status: str,
    hint: str,
    t0: float,
) -> dict[str, Any]:
    empty_check = {
        "status": "SKIP",
        "metrics": {},
        "worst_layers": [],
        "reason": hint,
    }
    return {
        "schema_version": "weight-xray-health/v0.3",
        "tool_version": __version__,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "target": target,
        "status": status,
        "error": hint,
        "overall_status": "SKIP",
        "flags": [f"repo:{status}: {hint}"],
        "source": "hf_http_range",
        "format": status,
        "arch_family": "unknown",
        "mode": mode,
        "network_bytes_downloaded": 0,
        "network_mb_downloaded": 0.0,
        "elapsed_sec": round(time.time() - t0, 3),
        "checks": {
            name: dict(empty_check)
            for name in (
                "outliers",
                "moe_routers",
                "quant_corruption",
                "norm_gammas",
                "effective_rank",
                "aux_modules",
                "vram_fit",
            )
        },
    }


def render_health_markdown(report: dict[str, Any]) -> str:
    """Render deterministic HEALTH_REPORT.md (zero em/en dashes, XSS-safe)."""
    tgt = _escape_md_text(report.get("target", "unknown"))
    lines = [
        f"# weight-xray Health Report: {tgt}",
        "",
        "- **Authors:** Lasse (`Maxrio9`) and Niklas Lenz (`Nipale-ai`), Aktor Lab",
        f"- **Status:** `{report.get('status')}` | **Overall Verdict:** `{report.get('overall_status')}`",
        f"- **Format:** `{_escape_md_text(report.get('format'))}` | **Arch:** `{_escape_md_text(report.get('arch_family'))}` | **Source:** `{_escape_md_text(report.get('source'))}`",
        f"- **Mode:** `{report.get('mode')}` | **HTTP Range Streamed:** {float(report.get('network_mb_downloaded', 0.0)):.2f} MB | **Elapsed:** {float(report.get('elapsed_sec', 0.0)):.2f}s",
        "",
    ]

    if report.get("status") != "ok":
        lines.extend(
            [
                "## Notes",
                f"- {_escape_md_text(report.get('error') or 'Target unavailable.')}",
                "",
            ]
        )
        return "\n".join(lines) + "\n"

    flags = report.get("flags") or []
    lines.append("## Active Flags")
    lines.append("")
    if not flags:
        lines.append("- None (all active checks passed).")
    else:
        for fl in flags:
            lines.append(f"- {_escape_md_text(fl)}")
    lines.append("")

    checks = report.get("checks") or {}
    lines.extend(
        [
            "## 7-Scan Forensic Summary",
            "",
            "| Check | Status | Reason |",
            "|---|---|---|",
        ]
    )
    for name in (
        "outliers",
        "moe_routers",
        "quant_corruption",
        "norm_gammas",
        "effective_rank",
        "aux_modules",
        "vram_fit",
    ):
        c = checks.get(name) or {}
        st = _escape_md_text(c.get("status", "SKIP"))
        rsn = _escape_md_text(c.get("reason", ""))
        lines.append(f"| `{name}` | **{st}** | {rsn} |")
    lines.append("")

    # VRAM & Card-Fit Matrix
    vf = checks.get("vram_fit") or {}
    vm = vf.get("metrics") or {}
    if vm.get("weight_gib") is not None:
        lines.extend(
            [
                "## VRAM & 128K Context Card-Fit Receipt",
                "",
                f"- **Weights:** {vm['weight_gib']:.2f} GiB (`{vm.get('weight_source')}`) | **Runtime Overhead:** {vm.get('runtime_overhead_gib', 0.0):.2f} GiB",
                f"- **KV Mode:** `{vm.get('kv_mode')}` | **Full Attn Layers:** {vm.get('full_attention_layers')} | **Sliding Layers:** {vm.get('sliding_attention_layers')} | **Non-KV Layers:** {vm.get('non_kv_layers')}",
            ]
        )
        kv = vm.get("kv_cache_gib") or {}
        if vm.get("kv_estimated") and kv.get("bf16") and kv.get("fp8"):
            lines.append(
                f"- **KV Cache (BF16):** 8K={kv['bf16'].get('8k', 0):.2f} GiB, 32K={kv['bf16'].get('32k', 0):.2f} GiB, 128K={kv['bf16'].get('128k', 0):.2f} GiB"
            )
            lines.append(
                f"- **KV Cache (FP8):** 8K={kv['fp8'].get('8k', 0):.2f} GiB, 32K={kv['fp8'].get('32k', 0):.2f} GiB, 128K={kv['fp8'].get('128k', 0):.2f} GiB"
            )
        cards = vm.get("cards") or {}
        if cards:
            lines.extend(
                [
                    "",
                    "| Card Class | Weights Only | 8K BF16 | 32K BF16 | 128K BF16 | 128K FP8 | 128K FP8 Headroom |",
                    "|---|---|---|---|---|---|---:|",
                ]
            )
            for cgb in CARD_CLASSES_GB:
                cd = cards.get(f"{cgb}GB") or {}

                def _yn(v: Any) -> str:
                    if v is None:
                        return "n/a"
                    return "YES" if v else "NO"

                hr = f"{cd['headroom_128k_fp8_gib']:+.2f} GiB" if cd.get("headroom_128k_fp8_gib") is not None else "n/a"
                lines.append(
                    f"| {cgb} GB | {_yn(cd.get('fits_weights_only'))} | {_yn(cd.get('fits_8k_bf16'))} | "
                    f"{_yn(cd.get('fits_32k_bf16'))} | {_yn(cd.get('fits_128k_bf16'))} | "
                    f"{_yn(cd.get('fits_128k_fp8'))} | {hr} |"
                )
        spark = vm.get("spark_2x_uma") or {}
        if spark.get("nodes"):
            lines.extend(
                [
                    "",
                    "### 2x DGX Spark (2x 128 GB UMA, TP=2 Per-Node Fit)",
                    "",
                    f"- **Replication:** embeddings + PLE + norms + LM head replicated per node "
                    f"({float(spark.get('replicated_total_gib', 0.0)):.2f} GiB/node, `{spark.get('breakdown_source')}`); "
                    f"remaining weights ({float(spark.get('sharded_total_gib', 0.0)):.2f} GiB) and KV (`{spark.get('kv_sharding_mode')}`) TP-sharded.",
                    "",
                    "| Node | Usable UMA | Replicated Wt | Sharded Wt | Total Wt | 128K FP8 KV | RoCE | Overhead | 128K FP8 Fit | Headroom |",
                    "|---|---:|---:|---:|---:|---:|---:|---:|---|---:|",
                ]
            )
            for nd in spark["nodes"]:
                kv128 = ((nd.get("kv_cache_gib") or {}).get("fp8") or {}).get("128k")
                kv_s = f"{kv128:.2f} GiB" if kv128 is not None else "n/a"
                hr = nd.get("headroom_128k_fp8_gib")
                hr_s = f"{hr:+.2f} GiB" if hr is not None else "n/a"
                fit_s = "YES" if nd.get("fits_128k_fp8") else ("n/a" if nd.get("fits_128k_fp8") is None else "NO")
                lines.append(
                    f"| `{nd['node_id']}` | {nd.get('usable_uma_gib', nd['uma_capacity_gb']):.0f} GiB | {nd['replicated_weights_gib']:.2f} GiB | "
                    f"{nd['sharded_weights_gib']:.2f} GiB | {nd['total_weights_gib']:.2f} GiB | {kv_s} | "
                    f"{nd.get('roce_staging_gib', 0.0):.2f} GiB | {nd['overhead_gib']:.2f} GiB | {fit_s} | {hr_s} |"
                )
        lines.append("")

    # Worst layers per check (only non-empty)
    has_worst = any((checks.get(n) or {}).get("worst_layers") for n in checks)
    if has_worst:
        lines.append("## Worst Sampled Layers / Tensors")
        lines.append("")
        for name in ("outliers", "moe_routers", "quant_corruption", "norm_gammas", "effective_rank", "aux_modules"):
            wl = (checks.get(name) or {}).get("worst_layers") or []
            if not wl:
                continue
            lines.append(f"### `{name}`")
            for item in wl[:3]:
                tname = _escape_md_text(item.get("tensor", item.get("module", "")))
                extras = ", ".join(
                    f"{k}={_escape_md_text(v)}"
                    for k, v in item.items()
                    if k not in ("tensor", "layer") and v is not None
                )
                layer_tag = f"L{int(item['layer']):02d} " if item.get("layer") is not None else ""
                lines.append(f"- {layer_tag}`{tname}`: {extras}")
            lines.append("")

    return "\n".join(lines) + "\n"
