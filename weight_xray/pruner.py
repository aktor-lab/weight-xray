"""
Lossless and near-lossless streaming pruner for local safetensors models.

Supports:
  - --dry-run: exact per-layer surviving widths, GiB saved, and uniform vs per-layer vs ragged gap
               without writing a single byte.
  - --layout uniform: computes global_uniform_width = max(layer_uniform_widths) in pass 1,
                      streams every layer/expert to that uniform width in pass 2, updates
                      config.json, writes sharded HF-loadable .safetensors + index + SHA-256
                      weight_xray_prune_receipt.json, and copies auxiliary files unchanged.
                      Zero inference engine changes required.
  - --layout per-layer: trims each layer to its own uniform width across experts (u_w_L),
                        writes weight_xray_per_layer_manifest.json alongside standard layer
                        tensor keys. Requires engine support to read per-layer widths.
  - --layout ragged: compacts each expert independently to ceil_mult(alive_e, align),
                     writes packed tensors + weight_xray_ragged_manifest.json
                     (offsets, widths, alive_indices) retaining 97-99% of theoretical savings.
                     Requires engine support; not directly loadable by stock Transformers.

Safety guardrails:
  - Refuses packed MXFP4/NVFP4 (U8/I8) column-major pruning unless --allow-reblock is passed.
  - Refuses FP8-quantized weights (F8_E4M3/F8_E5M2) whose block scales would go stale.
  - Refuses --mode near-zero without paired up_proj/w1 or gate_up_proj verification unless
    --skip-paired-check is passed.
  - Refuses an --out path equal to, inside of, or a parent of the source model directory.
  - Refuses writing an inconsistent config.json when --prune-shared + --layout uniform
    produces a shared-expert width that cannot be represented in config.json.
"""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import shutil
from typing import Any

import numpy as np

from . import __version__
from .arch import detect_model_plan, find_scale_key
from .formats import (
    analyze_tensor,
    bytes_per_element,
    ceil_mult,
    dequant_mxfp4,
    quant_mxfp4_rows,
)
from .safetensors_io import (
    StreamingShardWriter,
    load_local_safetensors_index,
    parse_safetensors_header,
    read_tensor_numpy,
    read_tensor_raw,
    resolve_shard_path,
)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(4 * 1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _dead_mask_from_tensor(
    arr: np.ndarray,
    st_dtype: str,
    out_axis: int,
    mode: str,
    rms_thresh: float,
    scale_arr: np.ndarray | None = None,
    scale_dtype: str | None = None,
) -> np.ndarray:
    raw = arr.tobytes()
    sc_raw = scale_arr.tobytes() if scale_arr is not None else None
    sc_shape = scale_arr.shape if scale_arr is not None else None
    rec = analyze_tensor(
        raw,
        st_dtype,
        arr.shape,
        out_axis=out_axis,
        scale_raw=sc_raw,
        scale_dtype=scale_dtype,
        scale_shape=sc_shape,
        rms_thresh=rms_thresh,
        keep_masks=True,
    )
    if mode == "exact":
        return rec["effective_dead_mask"]
    if mode == "near-zero":
        if "near_stats" not in rec:
            raise ValueError(f"--mode near-zero requires BF16/F16/F32 weights, got {st_dtype}")
        return rec["dead_mask"] | rec["near_stats"]["near_thresh_mask"]
    raise ValueError(f"Unsupported prune mode: {mode}")


def _pad_or_slice_rows(arr: np.ndarray, keep_idx: np.ndarray, target_width: int) -> np.ndarray:
    sliced = arr[keep_idx, :]
    if sliced.shape[0] < target_width:
        pad = np.zeros((target_width - sliced.shape[0], arr.shape[1]), dtype=arr.dtype)
        return np.concatenate([sliced, pad], axis=0)
    return np.ascontiguousarray(sliced)


def _pad_or_slice_cols(arr: np.ndarray, keep_idx: np.ndarray, target_width: int) -> np.ndarray:
    sliced = arr[:, keep_idx]
    if sliced.shape[1] < target_width:
        pad = np.zeros((arr.shape[0], target_width - sliced.shape[1]), dtype=arr.dtype)
        return np.concatenate([sliced, pad], axis=1)
    return np.ascontiguousarray(sliced)


def _validate_gate_up_shape(key: str, shape: tuple[int, ...], orig_w: int, is_3d: bool = False) -> None:
    expected_ndim = 3 if is_3d else 2
    if len(shape) != expected_ndim:
        raise ValueError(
            f"Fused gate_up_proj tensor '{key}' must be {expected_ndim}D, got shape {list(shape)}"
        )
    inter_dim = int(shape[-2])
    if (inter_dim % 2) != 0 or inter_dim != 2 * orig_w:
        raise ValueError(
            f"Fused gate_up_proj tensor '{key}' has intermediate dim {inter_dim}, "
            f"expected even 2 * {orig_w} = {2 * orig_w} matching down_proj."
        )


def _prune_gate_up_2d(
    arr: np.ndarray,
    orig_w: int,
    keep_idx: np.ndarray,
    target_width: int,
) -> np.ndarray:
    """Split [2*orig_w, H] into gate and up halves, slice/pad identically, and re-concatenate."""
    gate = arr[:orig_w, :]
    up = arr[orig_w:, :]
    g_p = _pad_or_slice_rows(gate, keep_idx, target_width)
    u_p = _pad_or_slice_rows(up, keep_idx, target_width)
    return np.ascontiguousarray(np.concatenate([g_p, u_p], axis=0))


def _reblock_mxfp4_cols(
    arr: np.ndarray,
    scale_arr: np.ndarray,
    st_dtype: str,
    keep_idx: np.ndarray,
    target_width: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Dequantize MXFP4 2D matrix, slice/pad logical columns, and re-block via quant_mxfp4_rows."""
    if target_width % 32 != 0:
        raise ValueError(
            f"MXFP4 --allow-reblock requires aligned width to be a multiple of 32 "
            f"(got {target_width}; pass --align 32 or a higher multiple of 32)."
        )
    f32 = dequant_mxfp4(arr, scale_arr)
    sliced = _pad_or_slice_cols(f32, keep_idx, target_width)
    packed_u8, new_scale_u8 = quant_mxfp4_rows(sliced)
    packed = packed_u8.view(np.int8) if st_dtype == "I8" else packed_u8
    return np.ascontiguousarray(packed), np.ascontiguousarray(new_scale_u8)


def _slice_mxfp4_rows(
    arr: np.ndarray,
    scale_arr: np.ndarray,
    keep_idx: np.ndarray,
    target_width: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Slice/pad rows of a packed MXFP4 weight matrix and its sibling UE8M0 scale matrix."""
    return (
        _pad_or_slice_rows(arr, keep_idx, target_width),
        _pad_or_slice_rows(scale_arr, keep_idx, target_width),
    )


def _slice_mxfp4_gate_up_2d(
    arr: np.ndarray,
    scale_arr: np.ndarray,
    orig_w: int,
    keep_idx: np.ndarray,
    target_width: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Slice/pad fused [2*orig_w, H/2] MXFP4 gate_up_proj and its [2*orig_w, H/32] scale."""
    return (
        _prune_gate_up_2d(arr, orig_w, keep_idx, target_width),
        _prune_gate_up_2d(scale_arr, orig_w, keep_idx, target_width),
    )


def _update_config(
    cfg: dict[str, Any],
    kind: str,
    new_width: int,
    shared_width: int | None = None,
) -> dict[str, Any]:
    out = json.loads(json.dumps(cfg))
    target_cfg = out.get("llm_config") or out.get("text_config") or out
    if kind in ("moe_2d", "moe_3d"):
        if "moe_intermediate_size" in target_cfg:
            target_cfg["moe_intermediate_size"] = int(new_width)
        elif "intermediate_size" in target_cfg:
            target_cfg["intermediate_size"] = int(new_width)
        else:
            target_cfg["moe_intermediate_size"] = int(new_width)
    else:
        target_cfg["intermediate_size"] = int(new_width)

    if shared_width is not None:
        sw = int(shared_width)
        if "shared_expert_intermediate_size" in target_cfg:
            target_cfg["shared_expert_intermediate_size"] = sw
        elif "moe_shared_expert_intermediate_size" in target_cfg:
            target_cfg["moe_shared_expert_intermediate_size"] = sw
        else:
            n_shared = int(target_cfg.get("n_shared_experts") or 1)
            implied_sw = int(new_width) * n_shared
            if sw != implied_sw:
                raise ValueError(
                    f"Cannot represent --prune-shared uniform width ({sw}) in config.json: "
                    f"routed width is {new_width} (implied shared width {implied_sw}) and config.json "
                    "has no shared_expert_intermediate_size or moe_shared_expert_intermediate_size key. "
                    "Use --layout per-layer, omit --prune-shared, or use a model config with "
                    "shared_expert_intermediate_size."
                )
    return out


FORMAT_ALIGNMENT_SPECS: dict[str, dict[str, Any]] = {
    "safetensors": {"min_align": 1, "recommended_align": 128, "note": "Standard BF16/FP16/FP32 safetensors."},
    "fp8": {"min_align": 16, "recommended_align": 128, "note": "FP8 tensor-core friendly alignment."},
    "nvfp4": {"min_align": 16, "recommended_align": 16, "note": "NVFP4 uses 16-element micro-blocks; prune before quantizing."},
    "mxfp4": {"min_align": 32, "recommended_align": 32, "note": "MXFP4 uses 32-element UE8M0 blocks; prune before quantizing."},
    "gguf": {"min_align": 32, "recommended_align": 256, "note": "GGUF Q4_0/Q8_0 require 32; Q4_K/Q6_K/IQ4_XS require 256 superblocks."},
    "gguf-q4_k": {"min_align": 256, "recommended_align": 256, "note": "GGUF Q4_K/Q6_K/IQ4_XS superblocks require 256-element alignment."},
    "gguf-q8_0": {"min_align": 32, "recommended_align": 32, "note": "GGUF Q8_0/Q4_0/IQ4_NL/MXFP4 blocks require 32-element alignment."},
    "exl3": {"min_align": 16, "recommended_align": 128, "note": "EXL3 uses 16x16 tiles and H128 Hadamard transforms; 128 alignment recommended."},
    "fitq": {"min_align": 16, "recommended_align": 128, "note": "FITQ uses 16x16 tiles and H128 Hadamard transforms; 128 alignment recommended."},
}


def validate_format_alignment(target_format: str, align: int) -> dict[str, Any]:
    """Validate pruning width alignment against target quantization format requirements."""
    fmt = (target_format or "safetensors").strip().lower()
    if fmt == "auto":
        fmt = "safetensors"
    if fmt not in FORMAT_ALIGNMENT_SPECS:
        raise ValueError(
            f"Unknown target format '{target_format}'. Expected one of: {', '.join(sorted(FORMAT_ALIGNMENT_SPECS))}"
        )
    spec = FORMAT_ALIGNMENT_SPECS[fmt]
    req = int(spec["min_align"])
    if align < req or (align % req) != 0:
        raise ValueError(
            f"Alignment {align} is invalid for target format '{fmt}' "
            f"(must be a positive multiple of {req}; recommended {spec['recommended_align']}). "
            f"{spec['note']}"
        )
    return {
        "target_format": fmt,
        "align": int(align),
        "min_align": req,
        "recommended_align": int(spec["recommended_align"]),
        "note": spec["note"],
    }


def _is_hf_cache_blob(resolved: Path, source_root_res: Path) -> bool:
    """Allow symlinks targeting Hugging Face cache blobs/ directories for this repo."""
    if resolved.parent.name != "blobs":
        return False
    blob_root = resolved.parent.parent
    if blob_root == blob_root.parent:
        return False
    return blob_root in source_root_res.parents or blob_root == source_root_res.parent


def _refuse_fp8_dtype(dt: str, key: str) -> None:
    if dt in ("F8_E4M3", "F8_E5M2"):
        raise ValueError(
            f"Refusing to prune FP8-quantized weights ('{key}', dtype={dt}): "
            "sibling block scales would become stale. "
            "Prune source BF16/F16/F32 weights before quantizing."
        )


def _prune_2d_mlp_group(
    writer: StreamingShardWriter,
    get_tensor,
    dk: str,
    uk: str | None,
    gk: str | None,
    guk: str | None,
    d_skey: str | None,
    u_skey: str | None,
    g_skey: str | None,
    gu_skey: str | None,
    orig_w: int,
    out_axis: int,
    alive_idx: np.ndarray,
    target_w: int,
) -> None:
    """Prune one 2D MLP group (dense, 2D routed expert, or shared expert) and stream to writer."""
    down_arr, dt = get_tensor(dk)
    if dt in ("U8", "I8"):
        assert d_skey is not None
        d_sc_arr, _ = get_tensor(d_skey)
        if out_axis == 0:
            pw, ps = _reblock_mxfp4_cols(down_arr, d_sc_arr, dt, alive_idx, target_w)
        else:
            pw, ps = _slice_mxfp4_rows(down_arr, d_sc_arr, alive_idx, target_w)
        writer.add(dk, pw, dt)
        writer.add(d_skey, ps, "U8")
        del d_sc_arr, pw, ps
    elif out_axis == 0:
        pw = _pad_or_slice_cols(down_arr, alive_idx, target_w)
        writer.add(dk, pw, dt)
        del pw
    else:
        pw = _pad_or_slice_rows(down_arr, alive_idx, target_w)
        writer.add(dk, pw, dt)
        del pw
    del down_arr

    if uk is not None:
        up_arr, u_dt = get_tensor(uk)
        if u_dt in ("U8", "I8"):
            assert u_skey is not None
            u_sc_arr, _ = get_tensor(u_skey)
            pw, ps = _slice_mxfp4_rows(up_arr, u_sc_arr, alive_idx, target_w)
            writer.add(uk, pw, u_dt)
            writer.add(u_skey, ps, "U8")
            del u_sc_arr, pw, ps
        else:
            pw = _pad_or_slice_rows(up_arr, alive_idx, target_w)
            writer.add(uk, pw, u_dt)
            del pw
        del up_arr

    if gk is not None:
        gate_arr, g_dt = get_tensor(gk)
        if g_dt in ("U8", "I8"):
            assert g_skey is not None
            g_sc_arr, _ = get_tensor(g_skey)
            pw, ps = _slice_mxfp4_rows(gate_arr, g_sc_arr, alive_idx, target_w)
            writer.add(gk, pw, g_dt)
            writer.add(g_skey, ps, "U8")
            del g_sc_arr, pw, ps
        else:
            pw = _pad_or_slice_rows(gate_arr, alive_idx, target_w)
            writer.add(gk, pw, g_dt)
            del pw
        del gate_arr

    if guk is not None:
        gu_arr, gu_dt = get_tensor(guk)
        if gu_dt in ("U8", "I8"):
            assert gu_skey is not None
            gu_sc_arr, _ = get_tensor(gu_skey)
            pw, ps = _slice_mxfp4_gate_up_2d(gu_arr, gu_sc_arr, orig_w, alive_idx, target_w)
            writer.add(guk, pw, gu_dt)
            writer.add(gu_skey, ps, "U8")
            del gu_sc_arr, pw, ps
        else:
            pw = _prune_gate_up_2d(gu_arr, orig_w, alive_idx, target_w)
            writer.add(guk, pw, gu_dt)
            del pw
        del gu_arr


def prune_model(
    local_dir: str | Path,
    out_dir: str | Path,
    mode: str = "exact",
    rms_thresh: float = 1e-4,
    layout: str = "uniform",
    align: int = 128,
    allow_reblock: bool = False,
    dry_run: bool = False,
    skip_paired_check: bool = False,
    target_format: str = "safetensors",
    max_shard_gb: float = 5.0,
    prune_shared: bool = False,
    report_path: str | Path | None = None,
) -> dict[str, Any]:
    """
    Prune dead (or paired near-zero) intermediate neurons from a local safetensors model
    using bounded-RAM streaming multi-shard output.
    """
    if layout not in ("uniform", "per-layer", "ragged"):
        raise ValueError(f"Unsupported layout: {layout} (expected uniform, per-layer, or ragged)")
    if mode not in ("exact", "near-zero"):
        raise ValueError(f"Unsupported prune mode: {mode} (expected exact or near-zero)")
    if align < 1:
        raise ValueError(f"Alignment must be >= 1, got {align}")
    if not isinstance(max_shard_gb, (int, float)) or not math.isfinite(max_shard_gb) or max_shard_gb <= 0:
        raise ValueError(f"--max-shard-gb must be a finite number > 0, got {max_shard_gb!r}")
    fmt_guard = validate_format_alignment(target_format, align)

    src_res = Path(local_dir).resolve()
    out_res = Path(out_dir).resolve()
    root, wm, cfg = load_local_safetensors_index(local_dir)
    root_res = Path(root).resolve()
    if not dry_run:
        for base_res in (root_res, src_res):
            if out_res == base_res:
                raise ValueError("--out must not be the same directory as the source model directory")
            if base_res in out_res.parents:
                raise ValueError("--out must not be inside the source model directory")
            if out_res in base_res.parents:
                raise ValueError("--out must not be a parent directory of the source model directory")

    plan = detect_model_plan(wm, cfg)
    if plan.kind == "unknown" or not plan.layer_ids:
        raise ValueError(f"No supported Dense/MoE MLP weights found in {local_dir}")

    hdr_cache: dict[str, tuple[int, dict[str, Any]]] = {}

    def get_tensor(key: str) -> tuple[np.ndarray, str]:
        return read_tensor_numpy(resolve_shard_path(root, wm[key]), key, header_cache=hdr_cache)

    def get_info(key: str) -> tuple[str, tuple[int, ...]]:
        p = str(resolve_shard_path(root, wm[key]))
        if p not in hdr_cache:
            hdr_cache[p] = parse_safetensors_header(p)
        info = hdr_cache[p][1][key]
        return str(info["dtype"]), tuple(int(s) for s in info["shape"])

    def validate_tensor_meta(key: str) -> tuple[str, tuple[int, ...], str | None]:
        dt, shape = get_info(key)
        _refuse_fp8_dtype(dt, key)
        if dt not in ("U8", "I8"):
            return dt, shape, None
        if not allow_reblock:
            raise ValueError(
                f"Refusing to prune packed MXFP4/NVFP4 ({dt}) column-major weights without --allow-reblock. "
                "Deleting dead columns shifts 32-neuron UE8M0 scale blocks and introduces ~4% relative L2 "
                "re-blocking weight error (unlike lossless BF16/FP16/FP32 deletion). "
                "Pass --allow-reblock to proceed explicitly."
            )
        skey = find_scale_key(wm, key)
        if skey is None:
            raise NotImplementedError(
                f"--allow-reblock requires OCP MXFP4 (U8/I8 weights + U8 UE8M0 32-element weight_scale); "
                f"tensor '{key}' has no sibling scale tensor. Prune source BF16/F16/F32 weights before quantizing."
            )
        sc_dt, sc_shape = get_info(skey)
        logical_k = int(shape[-1]) * 2
        if (
            sc_dt != "U8"
            or sc_shape[:-1] != shape[:-1]
            or (logical_k % 32) != 0
            or sc_shape[-1] != (logical_k // 32)
        ):
            raise NotImplementedError(
                f"--allow-reblock currently supports OCP MXFP4 (U8 UE8M0 32-element scales) only; "
                f"tensor '{key}' has scale '{skey}' with dtype={sc_dt}, shape={list(sc_shape)} "
                f"(expected U8 with shape {list(shape[:-1]) + [logical_k // 32]}). "
                "Prune source BF16/F16/F32 weights before quantizing."
            )
        if align % 32 != 0:
            raise ValueError(
                f"MXFP4 --allow-reblock requires --align to be a positive multiple of 32 (got {align})."
            )
        return dt, shape, skey

    # Safety guardrail 1: fast pre-check on first layer down_proj
    sample_key = None
    if plan.kind == "dense":
        sample_key = plan.dense_down[plan.layer_ids[0]]
    elif plan.kind == "moe_2d":
        L0 = plan.layer_ids[0]
        E0 = next(iter(plan.routed_down[L0]))
        sample_key = plan.routed_down[L0][E0]
    elif plan.kind == "moe_3d":
        sample_key = plan.fused_down[plan.layer_ids[0]]
    if sample_key is not None:
        validate_tensor_meta(sample_key)

    # Safety guardrail 2: near-zero requires paired up_proj/w1 or gate_up_proj verification
    if mode == "near-zero" and not skip_paired_check:
        missing_up = False
        if plan.kind == "dense":
            missing_up = any((L not in plan.dense_up and L not in plan.dense_gate_up) for L in plan.layer_ids)
        elif plan.kind == "moe_2d":
            for L in plan.layer_ids:
                for E in plan.routed_down[L]:
                    if (L, E) not in plan.routed_up and (L, E) not in plan.routed_gate_up:
                        missing_up = True
                        break
                if missing_up:
                    break
        elif plan.kind == "moe_3d":
            missing_up = any((L not in plan.fused_up and L not in plan.fused_gate_up) for L in plan.layer_ids)
        if not missing_up and prune_shared and plan.shared_down:
            missing_up = any(
                (L not in plan.shared_up and L not in plan.shared_gate_up)
                for L in sorted(plan.shared_down)
            )
        if missing_up:
            raise ValueError(
                "Refusing --mode near-zero without paired up_proj/w1 or gate_up_proj tensors for verification "
                "(prevents misclassifying sparse-but-active neurons as dead). "
                "Provide paired up_proj/w1 or gate_up_proj tensors or pass --skip-paired-check to override."
            )

    # =========================================================================
    # Pass 1: Lightweight layer-by-layer analysis (retains only alive indices)
    # =========================================================================
    handled_keys: set[str] = set()
    layer_plans: list[dict[str, Any]] = []
    shared_plans: list[dict[str, Any]] = []

    if plan.kind == "dense":
        for L in plan.layer_ids:
            dk = plan.dense_down[L]
            uk = plan.dense_up.get(L)
            gk = plan.dense_gate.get(L)
            guk = plan.dense_gate_up.get(L)

            dt, d_shape, d_skey = validate_tensor_meta(dk)
            handled_keys.add(dk)
            if d_skey is not None:
                handled_keys.add(d_skey)

            u_skey = g_skey = gu_skey = None
            u_dt = g_dt = gu_dt = dt
            gu_shape: tuple[int, ...] | None = None
            if uk is not None:
                u_dt, _, u_skey = validate_tensor_meta(uk)
                handled_keys.add(uk)
                if u_skey is not None:
                    handled_keys.add(u_skey)
            if gk is not None:
                g_dt, _, g_skey = validate_tensor_meta(gk)
                handled_keys.add(gk)
                if g_skey is not None:
                    handled_keys.add(g_skey)
            if guk is not None:
                gu_dt, gu_shape, gu_skey = validate_tensor_meta(guk)
                handled_keys.add(guk)
                if gu_skey is not None:
                    handled_keys.add(gu_skey)

            down_arr, _ = get_tensor(dk)
            d_sc_arr, d_sc_dt = (get_tensor(d_skey) if d_skey is not None else (None, None))
            eff_rows = down_arr.shape[0]
            eff_cols = down_arr.shape[1] * (2 if dt in ("U8", "I8") else 1)
            out_axis = 0 if (plan.hidden_size is None or eff_rows == plan.hidden_size) else 1
            dead_mask = _dead_mask_from_tensor(
                down_arr, dt, out_axis, mode, rms_thresh, scale_arr=d_sc_arr, scale_dtype=d_sc_dt
            )
            orig_w = int(dead_mask.size)
            hidden_dim = int(eff_rows if out_axis == 0 else eff_cols)
            del down_arr, d_sc_arr

            if guk is not None and gu_shape is not None:
                _validate_gate_up_shape(guk, gu_shape, orig_w, is_3d=False)

            if mode == "near-zero" and not skip_paired_check:
                if uk is not None:
                    up_arr, _ = get_tensor(uk)
                    dead_mask = dead_mask & _dead_mask_from_tensor(up_arr, u_dt, 1, mode, rms_thresh)
                    del up_arr
                elif guk is not None:
                    gu_arr, _ = get_tensor(guk)
                    up_half = np.ascontiguousarray(gu_arr[orig_w:, :])
                    dead_mask = dead_mask & _dead_mask_from_tensor(up_half, gu_dt, 1, mode, rms_thresh)
                    del gu_arr, up_half

            alive_idx = np.flatnonzero(~dead_mask)
            n_alive = int(alive_idx.size)
            raw_aligned = max(align, ceil_mult(n_alive, align)) if n_alive > 0 else align
            u_w = min(orig_w, raw_aligned)
            r_w = raw_aligned

            factor = 1 + (2 if guk is not None else 0) + (1 if uk is not None else 0) + (1 if gk is not None else 0)
            bpn = hidden_dim * bytes_per_element(dt) * factor

            layer_plans.append(
                {
                    "layer": L,
                    "orig_w": orig_w,
                    "hidden_dim": hidden_dim,
                    "out_axis": out_axis,
                    "dt": dt,
                    "bpn": bpn,
                    "n_alive": n_alive,
                    "alive_idx": alive_idx,
                    "u_w": u_w,
                    "r_w": r_w,
                    "keys": (dk, uk, gk, guk),
                    "scale_keys": (d_skey, u_skey, g_skey, gu_skey),
                }
            )

    elif plan.kind == "moe_2d":
        for L in plan.layer_ids:
            exps = sorted(plan.routed_down[L])
            alive_idx_list: list[np.ndarray] = []
            expert_meta: dict[int, dict[str, Any]] = {}
            orig_w = 0
            hidden_dim = 0
            dt0 = "BF16"
            has_up = False
            has_gate = False
            has_gate_up = False

            for E in exps:
                dk = plan.routed_down[L][E]
                uk = plan.routed_up.get((L, E))
                gk = plan.routed_gate.get((L, E))
                guk = plan.routed_gate_up.get((L, E))

                dt, _, d_skey = validate_tensor_meta(dk)
                handled_keys.add(dk)
                if d_skey is not None:
                    handled_keys.add(d_skey)
                dt0 = dt

                u_skey = g_skey = gu_skey = None
                u_dt = g_dt = gu_dt = dt
                gu_shape = None
                if uk is not None:
                    u_dt, _, u_skey = validate_tensor_meta(uk)
                    handled_keys.add(uk)
                    if u_skey is not None:
                        handled_keys.add(u_skey)
                    has_up = True
                if gk is not None:
                    g_dt, _, g_skey = validate_tensor_meta(gk)
                    handled_keys.add(gk)
                    if g_skey is not None:
                        handled_keys.add(g_skey)
                    has_gate = True
                if guk is not None:
                    gu_dt, gu_shape, gu_skey = validate_tensor_meta(guk)
                    handled_keys.add(guk)
                    if gu_skey is not None:
                        handled_keys.add(gu_skey)
                    has_gate_up = True

                down_arr, _ = get_tensor(dk)
                d_sc_arr, d_sc_dt = (get_tensor(d_skey) if d_skey is not None else (None, None))
                eff_rows = down_arr.shape[0]
                eff_cols = down_arr.shape[1] * (2 if dt in ("U8", "I8") else 1)
                out_axis = 0 if (plan.hidden_size is None or eff_rows == plan.hidden_size) else 1
                hidden_dim = int(eff_rows if out_axis == 0 else eff_cols)
                dead_mask = _dead_mask_from_tensor(
                    down_arr, dt, out_axis, mode, rms_thresh, scale_arr=d_sc_arr, scale_dtype=d_sc_dt
                )
                orig_w = int(dead_mask.size)
                del down_arr, d_sc_arr

                if guk is not None and gu_shape is not None:
                    _validate_gate_up_shape(guk, gu_shape, orig_w, is_3d=False)

                if mode == "near-zero" and not skip_paired_check:
                    if uk is not None:
                        up_arr, _ = get_tensor(uk)
                        dead_mask = dead_mask & _dead_mask_from_tensor(up_arr, u_dt, 1, mode, rms_thresh)
                        del up_arr
                    elif guk is not None:
                        gu_arr, _ = get_tensor(guk)
                        up_half = np.ascontiguousarray(gu_arr[orig_w:, :])
                        dead_mask = dead_mask & _dead_mask_from_tensor(up_half, gu_dt, 1, mode, rms_thresh)
                        del gu_arr, up_half

                alive_idx = np.flatnonzero(~dead_mask)
                alive_idx_list.append(alive_idx)
                expert_meta[E] = {
                    "out_axis": out_axis,
                    "keys": (dk, uk, gk, guk),
                    "scale_keys": (d_skey, u_skey, g_skey, gu_skey),
                }

            alive_counts = [int(a.size) for a in alive_idx_list]
            max_alive = max(alive_counts)
            u_w = min(orig_w, max(align, ceil_mult(max_alive, align)))
            r_widths = [max(align, ceil_mult(c, align)) if c > 0 else align for c in alive_counts]
            offsets = [0]
            for w in r_widths:
                offsets.append(offsets[-1] + w)
            n_mats = 1 + (2 if has_gate_up else 0) + (1 if has_up else 0) + (1 if has_gate else 0)
            bpn = hidden_dim * bytes_per_element(dt0) * n_mats

            layer_plans.append(
                {
                    "layer": L,
                    "orig_w": orig_w,
                    "hidden_dim": hidden_dim,
                    "dt": dt0,
                    "bpn": bpn,
                    "exps": exps,
                    "alive_counts": alive_counts,
                    "alive_idx_list": alive_idx_list,
                    "u_w": u_w,
                    "r_widths": r_widths,
                    "offsets": offsets,
                    "expert_meta": expert_meta,
                    "has_up": has_up,
                    "has_gate": has_gate,
                    "has_gate_up": has_gate_up,
                }
            )

    elif plan.kind == "moe_3d":
        for L in plan.layer_ids:
            dk = plan.fused_down[L]
            uk = plan.fused_up.get(L)
            gk = plan.fused_gate.get(L)
            guk = plan.fused_gate_up.get(L)

            dt, _, d_skey = validate_tensor_meta(dk)
            handled_keys.add(dk)
            if d_skey is not None:
                handled_keys.add(d_skey)

            u_skey = g_skey = gu_skey = None
            u_dt = g_dt = gu_dt = dt
            gu_shape = None
            if uk is not None:
                u_dt, _, u_skey = validate_tensor_meta(uk)
                handled_keys.add(uk)
                if u_skey is not None:
                    handled_keys.add(u_skey)
            if gk is not None:
                g_dt, _, g_skey = validate_tensor_meta(gk)
                handled_keys.add(gk)
                if g_skey is not None:
                    handled_keys.add(g_skey)
            if guk is not None:
                gu_dt, gu_shape, gu_skey = validate_tensor_meta(guk)
                handled_keys.add(guk)
                if gu_skey is not None:
                    handled_keys.add(gu_skey)

            down_arr, _ = get_tensor(dk)
            d_sc_arr, d_sc_dt = (get_tensor(d_skey) if d_skey is not None else (None, None))
            E_tot = int(down_arr.shape[0])
            eff_d1 = int(down_arr.shape[1])
            eff_d2 = int(down_arr.shape[2]) * (2 if dt in ("U8", "I8") else 1)
            out_axis = 0 if (plan.hidden_size is None or eff_d1 == plan.hidden_size) else 1
            orig_w = int(eff_d2 if out_axis == 0 else eff_d1)
            hidden_dim = int(eff_d1 if out_axis == 0 else eff_d2)

            if guk is not None and gu_shape is not None:
                _validate_gate_up_shape(guk, gu_shape, orig_w, is_3d=True)

            dead_masks: list[np.ndarray] = []
            for e in range(E_tot):
                dm = _dead_mask_from_tensor(
                    down_arr[e],
                    dt,
                    out_axis,
                    mode,
                    rms_thresh,
                    scale_arr=d_sc_arr[e] if d_sc_arr is not None else None,
                    scale_dtype=d_sc_dt,
                )
                dead_masks.append(dm)
            del down_arr, d_sc_arr

            if mode == "near-zero" and not skip_paired_check:
                if uk is not None:
                    up_arr, _ = get_tensor(uk)
                    for e in range(E_tot):
                        dead_masks[e] = dead_masks[e] & _dead_mask_from_tensor(up_arr[e], u_dt, 1, mode, rms_thresh)
                    del up_arr
                elif guk is not None:
                    gu_arr, _ = get_tensor(guk)
                    for e in range(E_tot):
                        up_half = np.ascontiguousarray(gu_arr[e][orig_w:, :])
                        dead_masks[e] = dead_masks[e] & _dead_mask_from_tensor(up_half, gu_dt, 1, mode, rms_thresh)
                        del up_half
                    del gu_arr

            alive_idx_list = [np.flatnonzero(~dm) for dm in dead_masks]
            alive_counts = [int(a.size) for a in alive_idx_list]
            max_alive = max(alive_counts)
            u_w = min(orig_w, max(align, ceil_mult(max_alive, align)))
            r_widths = [max(align, ceil_mult(c, align)) if c > 0 else align for c in alive_counts]
            offsets = [0]
            for w in r_widths:
                offsets.append(offsets[-1] + w)
            n_mats = 1 + (2 if guk is not None else 0) + (1 if uk is not None else 0) + (1 if gk is not None else 0)
            bpn = hidden_dim * bytes_per_element(dt) * n_mats

            layer_plans.append(
                {
                    "layer": L,
                    "orig_w": orig_w,
                    "hidden_dim": hidden_dim,
                    "out_axis": out_axis,
                    "dt": dt,
                    "bpn": bpn,
                    "E_tot": E_tot,
                    "alive_counts": alive_counts,
                    "alive_idx_list": alive_idx_list,
                    "u_w": u_w,
                    "r_widths": r_widths,
                    "offsets": offsets,
                    "keys": (dk, uk, gk, guk),
                    "scale_keys": (d_skey, u_skey, g_skey, gu_skey),
                }
            )

    # Optional shared-expert analysis in Pass 1 (opt-in via --prune-shared)
    if prune_shared and plan.shared_down:
        for L in sorted(plan.shared_down):
            sdk = plan.shared_down[L]
            suk = plan.shared_up.get(L)
            sgk = plan.shared_gate.get(L)
            sguk = plan.shared_gate_up.get(L)

            dt, _, d_skey = validate_tensor_meta(sdk)
            handled_keys.add(sdk)
            if d_skey is not None:
                handled_keys.add(d_skey)

            u_skey = g_skey = gu_skey = None
            u_dt = g_dt = gu_dt = dt
            gu_shape = None
            if suk is not None:
                u_dt, _, u_skey = validate_tensor_meta(suk)
                handled_keys.add(suk)
                if u_skey is not None:
                    handled_keys.add(u_skey)
            if sgk is not None:
                g_dt, _, g_skey = validate_tensor_meta(sgk)
                handled_keys.add(sgk)
                if g_skey is not None:
                    handled_keys.add(g_skey)
            if sguk is not None:
                gu_dt, gu_shape, gu_skey = validate_tensor_meta(sguk)
                handled_keys.add(sguk)
                if gu_skey is not None:
                    handled_keys.add(gu_skey)

            down_arr, _ = get_tensor(sdk)
            d_sc_arr, d_sc_dt = (get_tensor(d_skey) if d_skey is not None else (None, None))
            eff_rows = down_arr.shape[0]
            eff_cols = down_arr.shape[1] * (2 if dt in ("U8", "I8") else 1)
            out_axis = 0 if (plan.hidden_size is None or eff_rows == plan.hidden_size) else 1
            dead_mask = _dead_mask_from_tensor(
                down_arr, dt, out_axis, mode, rms_thresh, scale_arr=d_sc_arr, scale_dtype=d_sc_dt
            )
            orig_w = int(dead_mask.size)
            hidden_dim = int(eff_rows if out_axis == 0 else eff_cols)
            del down_arr, d_sc_arr

            if sguk is not None and gu_shape is not None:
                _validate_gate_up_shape(sguk, gu_shape, orig_w, is_3d=False)

            if mode == "near-zero" and not skip_paired_check:
                if suk is not None:
                    up_arr, _ = get_tensor(suk)
                    dead_mask = dead_mask & _dead_mask_from_tensor(up_arr, u_dt, 1, mode, rms_thresh)
                    del up_arr
                elif sguk is not None:
                    gu_arr, _ = get_tensor(sguk)
                    up_half = np.ascontiguousarray(gu_arr[orig_w:, :])
                    dead_mask = dead_mask & _dead_mask_from_tensor(up_half, gu_dt, 1, mode, rms_thresh)
                    del gu_arr, up_half

            alive_idx = np.flatnonzero(~dead_mask)
            n_alive = int(alive_idx.size)
            u_w = min(orig_w, max(align, ceil_mult(n_alive, align))) if n_alive > 0 else min(orig_w, align)
            factor = 1 + (2 if sguk is not None else 0) + (1 if suk is not None else 0) + (1 if sgk is not None else 0)
            bpn = hidden_dim * bytes_per_element(dt) * factor

            shared_plans.append(
                {
                    "layer": L,
                    "orig_w": orig_w,
                    "hidden_dim": hidden_dim,
                    "out_axis": out_axis,
                    "dt": dt,
                    "bpn": bpn,
                    "n_alive": n_alive,
                    "alive_idx": alive_idx,
                    "u_w": u_w,
                    "keys": (sdk, suk, sgk, sguk),
                    "scale_keys": (d_skey, u_skey, g_skey, gu_skey),
                }
            )

    # Compute global widths and byte totals across all layers
    global_u_w = max(int(lp["u_w"]) for lp in layer_plans)
    global_shared_w = max((int(sp["u_w"]) for sp in shared_plans), default=None)

    orig_bytes_total = 0
    uniform_bytes_total = 0
    per_layer_bytes_total = 0
    ragged_bytes_total = 0
    layer_summaries: list[dict[str, Any]] = []
    shared_summaries: list[dict[str, Any]] = []

    ragged_manifest: dict[str, Any] = {
        "schema_version": "weight-xray-ragged/v0.2",
        "align": align,
        "mode": mode,
        "kind": plan.kind,
        "layers": {},
    }
    per_layer_manifest: dict[str, Any] = {
        "schema_version": "weight-xray-per-layer/v0.1",
        "align": align,
        "mode": mode,
        "kind": plan.kind,
        "global_uniform_width": global_u_w,
        "layers": {},
    }

    for lp in layer_plans:
        L = lp["layer"]
        orig_w = lp["orig_w"]
        u_w = lp["u_w"]
        bpn = lp["bpn"]

        if plan.kind == "dense":
            n_alive = lp["n_alive"]
            r_w = lp["r_w"]
            orig_b = orig_w * bpn
            per_layer_b = u_w * bpn
            uni_b = global_u_w * bpn
            rag_b = r_w * bpn
            layer_summaries.append(
                {
                    "layer": L,
                    "orig_width": orig_w,
                    "alive_min": n_alive,
                    "alive_max": n_alive,
                    "uniform_width": u_w,
                    "global_uniform_width": global_u_w,
                    "ragged_mean_width": float(r_w),
                    "orig_bytes": int(round(orig_b)),
                    "uniform_bytes": int(round(uni_b)),
                    "per_layer_bytes": int(round(per_layer_b)),
                    "ragged_bytes": int(round(rag_b)),
                }
            )
            ragged_manifest["layers"][str(L)] = {
                "orig_width": orig_w,
                "widths": [r_w],
                "offsets": [0, r_w],
                "alive_indices": [lp["alive_idx"].tolist()],
            }
            per_layer_manifest["layers"][str(L)] = {
                "orig_width": orig_w,
                "uniform_width": u_w,
                "alive_min": n_alive,
                "alive_max": n_alive,
            }
        else:
            exps = lp["exps"] if plan.kind == "moe_2d" else list(range(lp["E_tot"]))
            n_exps = len(exps)
            alive_counts = lp["alive_counts"]
            r_widths = lp["r_widths"]
            offsets = lp["offsets"]
            orig_b = orig_w * n_exps * bpn
            per_layer_b = u_w * n_exps * bpn
            uni_b = global_u_w * n_exps * bpn
            rag_b = sum(r_widths) * bpn
            layer_summaries.append(
                {
                    "layer": L,
                    "orig_width": orig_w,
                    "experts": n_exps,
                    "alive_min": min(alive_counts),
                    "alive_max": max(alive_counts),
                    "uniform_width": u_w,
                    "global_uniform_width": global_u_w,
                    "ragged_mean_width": round(float(np.mean(r_widths)), 1),
                    "orig_bytes": int(round(orig_b)),
                    "uniform_bytes": int(round(uni_b)),
                    "per_layer_bytes": int(round(per_layer_b)),
                    "ragged_bytes": int(round(rag_b)),
                }
            )
            ragged_manifest["layers"][str(L)] = {
                "orig_width": orig_w,
                "experts": exps,
                "widths": r_widths,
                "offsets": offsets,
                "alive_indices": [a.tolist() for a in lp["alive_idx_list"]],
            }
            per_layer_manifest["layers"][str(L)] = {
                "orig_width": orig_w,
                "uniform_width": u_w,
                "experts": exps,
                "alive_min": min(alive_counts),
                "alive_max": max(alive_counts),
            }

        orig_bytes_total += int(round(orig_b))
        uniform_bytes_total += int(round(uni_b))
        per_layer_bytes_total += int(round(per_layer_b))
        ragged_bytes_total += int(round(rag_b))

    if shared_plans:
        ragged_manifest["shared_experts"] = {}
        per_layer_manifest["shared_experts"] = {}
        for sp in shared_plans:
            L = sp["layer"]
            orig_w = sp["orig_w"]
            u_w = sp["u_w"]
            bpn = sp["bpn"]
            assert global_shared_w is not None
            orig_b = orig_w * bpn
            per_layer_b = u_w * bpn
            uni_b = global_shared_w * bpn
            shared_summaries.append(
                {
                    "layer": L,
                    "orig_width": orig_w,
                    "alive": sp["n_alive"],
                    "uniform_width": u_w,
                    "global_uniform_width": global_shared_w,
                    "orig_bytes": int(round(orig_b)),
                    "uniform_bytes": int(round(uni_b)),
                    "per_layer_bytes": int(round(per_layer_b)),
                }
            )
            ragged_manifest["shared_experts"][str(L)] = {
                "orig_width": orig_w,
                "uniform_width": u_w,
                "alive_indices": sp["alive_idx"].tolist(),
            }
            per_layer_manifest["shared_experts"][str(L)] = {
                "orig_width": orig_w,
                "uniform_width": u_w,
                "alive": sp["n_alive"],
            }
            orig_bytes_total += int(round(orig_b))
            uniform_bytes_total += int(round(uni_b))
            per_layer_bytes_total += int(round(per_layer_b))
            ragged_bytes_total += int(round(per_layer_b))

    gib = float(1024 ** 3)
    uniform_saved_b = max(0, orig_bytes_total - uniform_bytes_total)
    per_layer_saved_b = max(0, orig_bytes_total - per_layer_bytes_total)
    ragged_saved_b = max(0, orig_bytes_total - ragged_bytes_total)
    gap_pct = (
        100.0 * (ragged_saved_b - uniform_saved_b) / ragged_saved_b
        if ragged_saved_b > 0
        else 0.0
    )

    receipt: dict[str, Any] = {
        "schema_version": "weight-xray-prune-receipt/v0.3",
        "tool_version": __version__,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "source_dir": str(root),
        "out_dir": str(out_dir),
        "dry_run": dry_run,
        "mode": mode,
        "rms_thresh": rms_thresh,
        "layout": layout,
        "align": align,
        "max_shard_gb": float(max_shard_gb),
        "prune_shared": bool(prune_shared),
        "format_alignment": fmt_guard,
        "allow_reblock": allow_reblock,
        "kind": plan.kind,
        "global_uniform_width": global_u_w,
        "shared_global_uniform_width": global_shared_w,
        "orig_bytes": orig_bytes_total,
        "uniform_bytes": uniform_bytes_total,
        "per_layer_bytes": per_layer_bytes_total,
        "ragged_bytes": ragged_bytes_total,
        "uniform_saved_gib": round(uniform_saved_b / gib, 6),
        "per_layer_saved_gib": round(per_layer_saved_b / gib, 6),
        "ragged_saved_gib": round(ragged_saved_b / gib, 6),
        "uniform_vs_ragged_gap_pct": round(gap_pct, 2),
        "shard_count": 0,
        "layers": layer_summaries,
        "shared_experts": shared_summaries,
        "files_written": [],
        "copied_files": [],
    }

    # =========================================================================
    # Pass 2: Streaming prune + multi-shard write (bounded RAM)
    # =========================================================================
    if not dry_run:
        # Validate config update before touching disk so mismatches never leave partial outputs
        if layout == "uniform":
            target_cfg = cfg.get("llm_config") or cfg.get("text_config") or cfg
            n_shared_raw = target_cfg.get("n_shared_experts")
            if (
                not prune_shared
                and plan.shared_down
                and n_shared_raw is not None
                and int(n_shared_raw) > 0
                and "shared_expert_intermediate_size" not in target_cfg
                and "moe_shared_expert_intermediate_size" not in target_cfg
                and any(global_u_w < int(lp["orig_w"]) for lp in layer_plans)
            ):
                orig_w_ref = max(int(lp["orig_w"]) for lp in layer_plans)
                raise ValueError(
                    f"Refusing --layout uniform without --prune-shared: config.json defines "
                    f"n_shared_experts={int(n_shared_raw)} without an explicit "
                    "shared_expert_intermediate_size or moe_shared_expert_intermediate_size key. "
                    f"Reducing moe_intermediate_size from {orig_w_ref} to {global_u_w} would break "
                    "the implicit moe_intermediate_size * n_shared_experts shared-expert width "
                    "while shared_expert tensors remain unpruned. "
                    "Pass --prune-shared or use --layout ragged / --layout per-layer."
                )
            new_cfg = _update_config(cfg, plan.kind, global_u_w, shared_width=global_shared_w)
        else:
            new_cfg = json.loads(json.dumps(cfg))

        out_path = Path(out_dir)
        out_path.mkdir(parents=True, exist_ok=True)
        shard_meta = {"format": "pt", "weight_xray_layout": layout, "weight_xray_mode": mode}

        with StreamingShardWriter(out_path, max_shard_gb=max_shard_gb, metadata=shard_meta) as writer:
            if plan.kind == "dense":
                for lp in layer_plans:
                    dk, uk, gk, guk = lp["keys"]
                    d_skey, u_skey, g_skey, gu_skey = lp["scale_keys"]
                    if layout == "uniform":
                        target_w = global_u_w
                    elif layout == "per-layer":
                        target_w = lp["u_w"]
                    else:
                        target_w = lp["r_w"]
                    _prune_2d_mlp_group(
                        writer,
                        get_tensor,
                        dk,
                        uk,
                        gk,
                        guk,
                        d_skey,
                        u_skey,
                        g_skey,
                        gu_skey,
                        lp["orig_w"],
                        lp["out_axis"],
                        lp["alive_idx"],
                        target_w,
                    )

            elif plan.kind == "moe_2d":
                for lp in layer_plans:
                    L = lp["layer"]
                    exps = lp["exps"]
                    alive_idx_list = lp["alive_idx_list"]
                    expert_meta = lp["expert_meta"]
                    orig_w = lp["orig_w"]
                    hidden_dim = lp["hidden_dim"]

                    if layout in ("uniform", "per-layer"):
                        target_w = global_u_w if layout == "uniform" else lp["u_w"]
                        for i, E in enumerate(exps):
                            em = expert_meta[E]
                            dk, uk, gk, guk = em["keys"]
                            d_skey, u_skey, g_skey, gu_skey = em["scale_keys"]
                            _prune_2d_mlp_group(
                                writer,
                                get_tensor,
                                dk,
                                uk,
                                gk,
                                guk,
                                d_skey,
                                u_skey,
                                g_skey,
                                gu_skey,
                                orig_w,
                                em["out_axis"],
                                alive_idx_list[i],
                                target_w,
                            )
                    else:
                        # Ragged neuron-major packing (stream one layer at a time)
                        offsets = lp["offsets"]
                        r_widths = lp["r_widths"]
                        total_i = offsets[-1]
                        dk0 = expert_meta[exps[0]]["keys"][0]
                        d0_dt, d0_shape = get_info(dk0)
                        out_axis0 = expert_meta[exps[0]]["out_axis"]

                        if d0_dt in ("U8", "I8"):
                            if hidden_dim % 32 != 0:
                                raise NotImplementedError(
                                    f"MXFP4 ragged neuron-major packing requires hidden_size multiple of 32 (got {hidden_dim})."
                                )
                            w2t_f32 = np.zeros((total_i, hidden_dim), dtype=np.float32)
                            for i, E in enumerate(exps):
                                idx = alive_idx_list[i]
                                if idx.size == 0:
                                    continue
                                o0 = offsets[i]
                                dk_e = expert_meta[E]["keys"][0]
                                d_skey_e = expert_meta[E]["scale_keys"][0]
                                assert d_skey_e is not None
                                d_arr, _ = get_tensor(dk_e)
                                d_sc, _ = get_tensor(d_skey_e)
                                f32_e = dequant_mxfp4(d_arr, d_sc)
                                if expert_meta[E]["out_axis"] == 0:
                                    w2t_f32[o0 : o0 + idx.size] = f32_e[:, idx].T
                                else:
                                    w2t_f32[o0 : o0 + idx.size] = f32_e[idx, :]
                                del d_arr, d_sc, f32_e
                            w2t_u8, w2t_sc = quant_mxfp4_rows(w2t_f32)
                            w2t_packed = w2t_u8.view(np.int8) if d0_dt == "I8" else w2t_u8
                            writer.add(f"layers.{L}.experts_ragged.down_proj_t", w2t_packed, d0_dt)
                            writer.add(f"layers.{L}.experts_ragged.down_proj_t_scale", w2t_sc, "U8")
                            del w2t_f32, w2t_u8, w2t_sc, w2t_packed
                        else:
                            d0_arr, _ = get_tensor(dk0)
                            w2t_packed = np.zeros((total_i, d0_arr.shape[out_axis0]), dtype=d0_arr.dtype)
                            del d0_arr
                            for i, E in enumerate(exps):
                                idx = alive_idx_list[i]
                                if idx.size == 0:
                                    continue
                                o0 = offsets[i]
                                dk_e = expert_meta[E]["keys"][0]
                                d_arr, _ = get_tensor(dk_e)
                                if expert_meta[E]["out_axis"] == 0:
                                    w2t_packed[o0 : o0 + idx.size] = d_arr[:, idx].T
                                else:
                                    w2t_packed[o0 : o0 + idx.size] = d_arr[idx, :]
                                del d_arr
                            writer.add(f"layers.{L}.experts_ragged.down_proj_t", w2t_packed, d0_dt)
                            del w2t_packed

                        if lp["has_up"]:
                            first_u = next(e for e in exps if expert_meta[e]["keys"][1] is not None)
                            u0_arr, u0_dt = get_tensor(expert_meta[first_u]["keys"][1])
                            u0_skey = expert_meta[first_u]["scale_keys"][1]
                            u0_sc = get_tensor(u0_skey)[0] if u0_skey is not None else None
                            w1_packed = np.zeros((total_i, u0_arr.shape[1]), dtype=u0_arr.dtype)
                            w1_sc = np.zeros((total_i, u0_sc.shape[1]), dtype=u0_sc.dtype) if u0_sc is not None else None
                            del u0_arr, u0_sc
                            for i, E in enumerate(exps):
                                idx = alive_idx_list[i]
                                uk_e = expert_meta[E]["keys"][1]
                                if idx.size == 0 or uk_e is None:
                                    continue
                                o0 = offsets[i]
                                u_arr, _ = get_tensor(uk_e)
                                w1_packed[o0 : o0 + idx.size] = u_arr[idx, :]
                                del u_arr
                                u_skey_e = expert_meta[E]["scale_keys"][1]
                                if w1_sc is not None and u_skey_e is not None:
                                    u_sc, _ = get_tensor(u_skey_e)
                                    w1_sc[o0 : o0 + idx.size] = u_sc[idx, :]
                                    del u_sc
                            writer.add(f"layers.{L}.experts_ragged.up_proj", w1_packed, u0_dt)
                            if w1_sc is not None:
                                writer.add(f"layers.{L}.experts_ragged.up_proj_scale", w1_sc, "U8")
                            del w1_packed, w1_sc

                        if lp["has_gate"]:
                            first_g = next(e for e in exps if expert_meta[e]["keys"][2] is not None)
                            g0_arr, g0_dt = get_tensor(expert_meta[first_g]["keys"][2])
                            g0_skey = expert_meta[first_g]["scale_keys"][2]
                            g0_sc = get_tensor(g0_skey)[0] if g0_skey is not None else None
                            w3_packed = np.zeros((total_i, g0_arr.shape[1]), dtype=g0_arr.dtype)
                            w3_sc = np.zeros((total_i, g0_sc.shape[1]), dtype=g0_sc.dtype) if g0_sc is not None else None
                            del g0_arr, g0_sc
                            for i, E in enumerate(exps):
                                idx = alive_idx_list[i]
                                gk_e = expert_meta[E]["keys"][2]
                                if idx.size == 0 or gk_e is None:
                                    continue
                                o0 = offsets[i]
                                g_arr, _ = get_tensor(gk_e)
                                w3_packed[o0 : o0 + idx.size] = g_arr[idx, :]
                                del g_arr
                                g_skey_e = expert_meta[E]["scale_keys"][2]
                                if w3_sc is not None and g_skey_e is not None:
                                    g_sc, _ = get_tensor(g_skey_e)
                                    w3_sc[o0 : o0 + idx.size] = g_sc[idx, :]
                                    del g_sc
                            writer.add(f"layers.{L}.experts_ragged.gate_proj", w3_packed, g0_dt)
                            if w3_sc is not None:
                                writer.add(f"layers.{L}.experts_ragged.gate_proj_scale", w3_sc, "U8")
                            del w3_packed, w3_sc

                        if lp["has_gate_up"]:
                            first_gu = next(e for e in exps if expert_meta[e]["keys"][3] is not None)
                            gu0_arr, gu0_dt = get_tensor(expert_meta[first_gu]["keys"][3])
                            gu0_skey = expert_meta[first_gu]["scale_keys"][3]
                            gu0_sc = get_tensor(gu0_skey)[0] if gu0_skey is not None else None
                            w3_packed = np.zeros((total_i, gu0_arr.shape[1]), dtype=gu0_arr.dtype)
                            w1_packed = np.zeros((total_i, gu0_arr.shape[1]), dtype=gu0_arr.dtype)
                            w3_sc = np.zeros((total_i, gu0_sc.shape[1]), dtype=gu0_sc.dtype) if gu0_sc is not None else None
                            w1_sc = np.zeros((total_i, gu0_sc.shape[1]), dtype=gu0_sc.dtype) if gu0_sc is not None else None
                            del gu0_arr, gu0_sc
                            for i, E in enumerate(exps):
                                idx = alive_idx_list[i]
                                guk_e = expert_meta[E]["keys"][3]
                                if idx.size == 0 or guk_e is None:
                                    continue
                                o0 = offsets[i]
                                gu_arr, _ = get_tensor(guk_e)
                                w3_packed[o0 : o0 + idx.size] = gu_arr[:orig_w, :][idx, :]
                                w1_packed[o0 : o0 + idx.size] = gu_arr[orig_w:, :][idx, :]
                                del gu_arr
                                gu_skey_e = expert_meta[E]["scale_keys"][3]
                                if w3_sc is not None and w1_sc is not None and gu_skey_e is not None:
                                    gu_sc, _ = get_tensor(gu_skey_e)
                                    w3_sc[o0 : o0 + idx.size] = gu_sc[:orig_w, :][idx, :]
                                    w1_sc[o0 : o0 + idx.size] = gu_sc[orig_w:, :][idx, :]
                                    del gu_sc
                            writer.add(f"layers.{L}.experts_ragged.gate_proj", w3_packed, gu0_dt)
                            writer.add(f"layers.{L}.experts_ragged.up_proj", w1_packed, gu0_dt)
                            if w3_sc is not None and w1_sc is not None:
                                writer.add(f"layers.{L}.experts_ragged.gate_proj_scale", w3_sc, "U8")
                                writer.add(f"layers.{L}.experts_ragged.up_proj_scale", w1_sc, "U8")
                            del w3_packed, w1_packed, w3_sc, w1_sc

                        writer.add(f"layers.{L}.experts_ragged.offsets", np.array(offsets, dtype=np.int64), "I64")
                        writer.add(f"layers.{L}.experts_ragged.widths", np.array(r_widths, dtype=np.int32), "I32")

            elif plan.kind == "moe_3d":
                for lp in layer_plans:
                    L = lp["layer"]
                    dk, uk, gk, guk = lp["keys"]
                    d_skey, u_skey, g_skey, gu_skey = lp["scale_keys"]
                    E_tot = lp["E_tot"]
                    orig_w = lp["orig_w"]
                    hidden_dim = lp["hidden_dim"]
                    out_axis = lp["out_axis"]
                    alive_idx_list = lp["alive_idx_list"]

                    if layout in ("uniform", "per-layer"):
                        target_w = global_u_w if layout == "uniform" else lp["u_w"]
                        down_arr, dt = get_tensor(dk)
                        if dt in ("U8", "I8"):
                            assert d_skey is not None
                            d_sc_arr, _ = get_tensor(d_skey)
                            if out_axis == 0:
                                out_d = np.zeros((E_tot, hidden_dim, target_w // 2), dtype=down_arr.dtype)
                                out_ds = np.zeros((E_tot, hidden_dim, target_w // 32), dtype=np.uint8)
                                for e in range(E_tot):
                                    pw, ps = _reblock_mxfp4_cols(down_arr[e], d_sc_arr[e], dt, alive_idx_list[e], target_w)
                                    out_d[e] = pw
                                    out_ds[e] = ps
                            else:
                                out_d = np.zeros((E_tot, target_w, down_arr.shape[2]), dtype=down_arr.dtype)
                                out_ds = np.zeros((E_tot, target_w, d_sc_arr.shape[2]), dtype=np.uint8)
                                for e in range(E_tot):
                                    pw, ps = _slice_mxfp4_rows(down_arr[e], d_sc_arr[e], alive_idx_list[e], target_w)
                                    out_d[e] = pw
                                    out_ds[e] = ps
                            writer.add(dk, out_d, dt)
                            writer.add(d_skey, out_ds, "U8")
                            del d_sc_arr, out_d, out_ds
                        else:
                            if out_axis == 0:
                                out_d = np.zeros((E_tot, hidden_dim, target_w), dtype=down_arr.dtype)
                                for e in range(E_tot):
                                    out_d[e] = _pad_or_slice_cols(down_arr[e], alive_idx_list[e], target_w)
                            else:
                                out_d = np.zeros((E_tot, target_w, hidden_dim), dtype=down_arr.dtype)
                                for e in range(E_tot):
                                    out_d[e] = _pad_or_slice_rows(down_arr[e], alive_idx_list[e], target_w)
                            writer.add(dk, out_d, dt)
                            del out_d
                        del down_arr

                        if uk is not None:
                            up_arr, u_dt = get_tensor(uk)
                            u_sc_arr = get_tensor(u_skey)[0] if u_skey is not None else None
                            out_u = np.zeros((E_tot, target_w, up_arr.shape[2]), dtype=up_arr.dtype)
                            out_us = (
                                np.zeros((E_tot, target_w, u_sc_arr.shape[2]), dtype=u_sc_arr.dtype)
                                if u_sc_arr is not None
                                else None
                            )
                            for e in range(E_tot):
                                out_u[e] = _pad_or_slice_rows(up_arr[e], alive_idx_list[e], target_w)
                                if out_us is not None and u_sc_arr is not None:
                                    out_us[e] = _pad_or_slice_rows(u_sc_arr[e], alive_idx_list[e], target_w)
                            writer.add(uk, out_u, u_dt)
                            if out_us is not None and u_skey is not None:
                                writer.add(u_skey, out_us, "U8")
                            del up_arr, u_sc_arr, out_u, out_us

                        if gk is not None:
                            gate_arr, g_dt = get_tensor(gk)
                            g_sc_arr = get_tensor(g_skey)[0] if g_skey is not None else None
                            out_g = np.zeros((E_tot, target_w, gate_arr.shape[2]), dtype=gate_arr.dtype)
                            out_gs = (
                                np.zeros((E_tot, target_w, g_sc_arr.shape[2]), dtype=g_sc_arr.dtype)
                                if g_sc_arr is not None
                                else None
                            )
                            for e in range(E_tot):
                                out_g[e] = _pad_or_slice_rows(gate_arr[e], alive_idx_list[e], target_w)
                                if out_gs is not None and g_sc_arr is not None:
                                    out_gs[e] = _pad_or_slice_rows(g_sc_arr[e], alive_idx_list[e], target_w)
                            writer.add(gk, out_g, g_dt)
                            if out_gs is not None and g_skey is not None:
                                writer.add(g_skey, out_gs, "U8")
                            del gate_arr, g_sc_arr, out_g, out_gs

                        if guk is not None:
                            gu_arr, gu_dt = get_tensor(guk)
                            gu_sc_arr = get_tensor(gu_skey)[0] if gu_skey is not None else None
                            out_gu = np.zeros((E_tot, 2 * target_w, gu_arr.shape[2]), dtype=gu_arr.dtype)
                            out_gus = (
                                np.zeros((E_tot, 2 * target_w, gu_sc_arr.shape[2]), dtype=gu_sc_arr.dtype)
                                if gu_sc_arr is not None
                                else None
                            )
                            for e in range(E_tot):
                                out_gu[e] = _prune_gate_up_2d(gu_arr[e], orig_w, alive_idx_list[e], target_w)
                                if out_gus is not None and gu_sc_arr is not None:
                                    out_gus[e] = _prune_gate_up_2d(gu_sc_arr[e], orig_w, alive_idx_list[e], target_w)
                            writer.add(guk, out_gu, gu_dt)
                            if out_gus is not None and gu_skey is not None:
                                writer.add(gu_skey, out_gus, "U8")
                            del gu_arr, gu_sc_arr, out_gu, out_gus
                    else:
                        offsets = lp["offsets"]
                        r_widths = lp["r_widths"]
                        total_i = offsets[-1]
                        down_arr, dt = get_tensor(dk)
                        if dt in ("U8", "I8"):
                            assert d_skey is not None
                            d_sc_arr, _ = get_tensor(d_skey)
                            if hidden_dim % 32 != 0:
                                raise NotImplementedError(
                                    f"MXFP4 ragged neuron-major packing requires hidden_size multiple of 32 (got {hidden_dim})."
                                )
                            w2t_f32 = np.zeros((total_i, hidden_dim), dtype=np.float32)
                            for e in range(E_tot):
                                o0 = offsets[e]
                                idx = alive_idx_list[e]
                                if idx.size > 0:
                                    f32_e = dequant_mxfp4(down_arr[e], d_sc_arr[e])
                                    if out_axis == 0:
                                        w2t_f32[o0 : o0 + idx.size] = f32_e[:, idx].T
                                    else:
                                        w2t_f32[o0 : o0 + idx.size] = f32_e[idx, :]
                            w2t_u8, w2t_sc = quant_mxfp4_rows(w2t_f32)
                            w2t_packed = w2t_u8.view(np.int8) if dt == "I8" else w2t_u8
                            writer.add(f"layers.{L}.experts_ragged.down_proj_t", w2t_packed, dt)
                            writer.add(f"layers.{L}.experts_ragged.down_proj_t_scale", w2t_sc, "U8")
                            del d_sc_arr, w2t_f32, w2t_u8, w2t_sc, w2t_packed
                        else:
                            w2t_packed = np.zeros((total_i, hidden_dim), dtype=down_arr.dtype)
                            for e in range(E_tot):
                                o0 = offsets[e]
                                idx = alive_idx_list[e]
                                if idx.size > 0:
                                    if out_axis == 0:
                                        w2t_packed[o0 : o0 + idx.size] = down_arr[e][:, idx].T
                                    else:
                                        w2t_packed[o0 : o0 + idx.size] = down_arr[e][idx, :]
                            writer.add(f"layers.{L}.experts_ragged.down_proj_t", w2t_packed, dt)
                            del w2t_packed
                        del down_arr

                        if uk is not None:
                            up_arr, u_dt = get_tensor(uk)
                            u_sc_arr = get_tensor(u_skey)[0] if u_skey is not None else None
                            w1_packed = np.zeros((total_i, up_arr.shape[2]), dtype=up_arr.dtype)
                            w1_sc = (
                                np.zeros((total_i, u_sc_arr.shape[2]), dtype=u_sc_arr.dtype)
                                if u_sc_arr is not None
                                else None
                            )
                            for e in range(E_tot):
                                o0 = offsets[e]
                                idx = alive_idx_list[e]
                                if idx.size > 0:
                                    w1_packed[o0 : o0 + idx.size] = up_arr[e][idx, :]
                                    if w1_sc is not None and u_sc_arr is not None:
                                        w1_sc[o0 : o0 + idx.size] = u_sc_arr[e][idx, :]
                            writer.add(f"layers.{L}.experts_ragged.up_proj", w1_packed, u_dt)
                            if w1_sc is not None:
                                writer.add(f"layers.{L}.experts_ragged.up_proj_scale", w1_sc, "U8")
                            del up_arr, u_sc_arr, w1_packed, w1_sc

                        if gk is not None:
                            gate_arr, g_dt = get_tensor(gk)
                            g_sc_arr = get_tensor(g_skey)[0] if g_skey is not None else None
                            w3_packed = np.zeros((total_i, gate_arr.shape[2]), dtype=gate_arr.dtype)
                            w3_sc = (
                                np.zeros((total_i, g_sc_arr.shape[2]), dtype=g_sc_arr.dtype)
                                if g_sc_arr is not None
                                else None
                            )
                            for e in range(E_tot):
                                o0 = offsets[e]
                                idx = alive_idx_list[e]
                                if idx.size > 0:
                                    w3_packed[o0 : o0 + idx.size] = gate_arr[e][idx, :]
                                    if w3_sc is not None and g_sc_arr is not None:
                                        w3_sc[o0 : o0 + idx.size] = g_sc_arr[e][idx, :]
                            writer.add(f"layers.{L}.experts_ragged.gate_proj", w3_packed, g_dt)
                            if w3_sc is not None:
                                writer.add(f"layers.{L}.experts_ragged.gate_proj_scale", w3_sc, "U8")
                            del gate_arr, g_sc_arr, w3_packed, w3_sc

                        if guk is not None:
                            gu_arr, gu_dt = get_tensor(guk)
                            gu_sc_arr = get_tensor(gu_skey)[0] if gu_skey is not None else None
                            w3_packed = np.zeros((total_i, gu_arr.shape[2]), dtype=gu_arr.dtype)
                            w1_packed = np.zeros((total_i, gu_arr.shape[2]), dtype=gu_arr.dtype)
                            w3_sc = (
                                np.zeros((total_i, gu_sc_arr.shape[2]), dtype=gu_sc_arr.dtype)
                                if gu_sc_arr is not None
                                else None
                            )
                            w1_sc = (
                                np.zeros((total_i, gu_sc_arr.shape[2]), dtype=gu_sc_arr.dtype)
                                if gu_sc_arr is not None
                                else None
                            )
                            for e in range(E_tot):
                                o0 = offsets[e]
                                idx = alive_idx_list[e]
                                if idx.size > 0:
                                    w3_packed[o0 : o0 + idx.size] = gu_arr[e][:orig_w, :][idx, :]
                                    w1_packed[o0 : o0 + idx.size] = gu_arr[e][orig_w:, :][idx, :]
                                    if w3_sc is not None and w1_sc is not None and gu_sc_arr is not None:
                                        w3_sc[o0 : o0 + idx.size] = gu_sc_arr[e][:orig_w, :][idx, :]
                                        w1_sc[o0 : o0 + idx.size] = gu_sc_arr[e][orig_w:, :][idx, :]
                            writer.add(f"layers.{L}.experts_ragged.gate_proj", w3_packed, gu_dt)
                            writer.add(f"layers.{L}.experts_ragged.up_proj", w1_packed, gu_dt)
                            if w3_sc is not None and w1_sc is not None:
                                writer.add(f"layers.{L}.experts_ragged.gate_proj_scale", w3_sc, "U8")
                                writer.add(f"layers.{L}.experts_ragged.up_proj_scale", w1_sc, "U8")
                            del gu_arr, gu_sc_arr, w3_packed, w1_packed, w3_sc, w1_sc

                        writer.add(f"layers.{L}.experts_ragged.offsets", np.array(offsets, dtype=np.int64), "I64")
                        writer.add(f"layers.{L}.experts_ragged.widths", np.array(r_widths, dtype=np.int32), "I32")

            # Stream shared experts (only when --prune-shared is enabled)
            for sp in shared_plans:
                sdk, suk, sgk, sguk = sp["keys"]
                d_skey, u_skey, g_skey, gu_skey = sp["scale_keys"]
                assert global_shared_w is not None
                target_sw = global_shared_w if layout == "uniform" else sp["u_w"]
                _prune_2d_mlp_group(
                    writer,
                    get_tensor,
                    sdk,
                    suk,
                    sgk,
                    sguk,
                    d_skey,
                    u_skey,
                    g_skey,
                    gu_skey,
                    sp["orig_w"],
                    sp["out_axis"],
                    sp["alive_idx"],
                    target_sw,
                )

            # Stream unhandled tensors verbatim sequentially (zero full-model RAM accumulation)
            for k in sorted(wm):
                if k not in handled_keys:
                    raw, dt, shape = read_tensor_raw(
                        resolve_shard_path(root, wm[k]), k, header_cache=hdr_cache
                    )
                    writer.add_raw(k, raw, dt, shape)
                    del raw

            shard_res = writer.finalize()

        cfg_path = out_path / "config.json"
        cfg_path.write_text(json.dumps(new_cfg, indent=2) + "\n", encoding="utf-8")

        files_written: list[dict[str, Any]] = list(shard_res["shards"])
        files_written.append(shard_res["index_file"])
        files_written.append(
            {"path": "config.json", "bytes": cfg_path.stat().st_size, "sha256": _sha256_file(cfg_path)}
        )

        if layout == "ragged":
            mf_path = out_path / "weight_xray_ragged_manifest.json"
            mf_path.write_text(json.dumps(ragged_manifest, indent=2) + "\n", encoding="utf-8")
            files_written.append(
                {
                    "path": "weight_xray_ragged_manifest.json",
                    "bytes": mf_path.stat().st_size,
                    "sha256": _sha256_file(mf_path),
                }
            )
        elif layout == "per-layer":
            mf_path = out_path / "weight_xray_per_layer_manifest.json"
            mf_path.write_text(json.dumps(per_layer_manifest, indent=2) + "\n", encoding="utf-8")
            files_written.append(
                {
                    "path": "weight_xray_per_layer_manifest.json",
                    "bytes": mf_path.stat().st_size,
                    "sha256": _sha256_file(mf_path),
                }
            )

        # Copy auxiliary files (tokenizer, generation config, custom code) unchanged.
        generated = {
            *(s["path"] for s in shard_res["shards"]),
            "model.safetensors.index.json",
            "config.json",
            "weight_xray_ragged_manifest.json",
            "weight_xray_per_layer_manifest.json",
            "weight_xray_prune_receipt.json",
        }
        skip_suffixes = (
            ".safetensors",
            ".safetensors.index.json",
            ".bin",
            ".pt",
            ".pth",
            ".ckpt",
            ".gguf",
            ".msgpack",
            ".h5",
            ".onnx",
        )
        copied_files: list[dict[str, Any]] = []
        source_root = Path(root)
        source_root_res = source_root.resolve()
        for src_file in sorted(source_root.rglob("*")):
            if not src_file.is_file():
                continue
            rel = src_file.relative_to(source_root)
            if ".git" in rel.parts:
                continue
            resolved = src_file.resolve()
            in_source = resolved == source_root_res or source_root_res in resolved.parents
            if not in_source and not _is_hf_cache_blob(resolved, source_root_res):
                continue
            rel_posix = rel.as_posix()
            name = rel.name
            if rel_posix in generated or name in (
                "weight_xray_ragged_manifest.json",
                "weight_xray_per_layer_manifest.json",
                "weight_xray_prune_receipt.json",
            ):
                continue
            if name.lower().endswith(skip_suffixes):
                continue
            dest = out_path / rel
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src_file, dest)
            copied_files.append(
                {
                    "path": rel_posix,
                    "bytes": dest.stat().st_size,
                    "sha256": _sha256_file(dest),
                }
            )

        receipt["shard_count"] = int(shard_res["shard_count"])
        receipt["files_written"] = files_written
        receipt["copied_files"] = copied_files
        receipt_path = out_path / "weight_xray_prune_receipt.json"
        receipt_path.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")

    if report_path is not None:
        rp = Path(report_path)
        rp.parent.mkdir(parents=True, exist_ok=True)
        rp.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")

    return receipt
