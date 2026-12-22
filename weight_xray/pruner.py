"""
Lossless and near-lossless pruner for local safetensors models.

Supports:
  - --dry-run: exact per-layer surviving widths, GiB saved, and uniform vs ragged gap
               without writing a single byte.
  - --layout uniform: trims every expert/layer to ceil_mult(max_alive, align),
                      updates config.json, writes HF-loadable .safetensors + index
                      + SHA-256 weight_xray_prune_receipt.json, and copies auxiliary
                      files (tokenizer, generation config, custom code) unchanged.
  - --layout ragged: compacts each expert independently to ceil_mult(alive_e, align),
                     writes packed tensors + weight_xray_ragged_manifest.json
                     (offsets, widths, alive_indices) retaining 97-99% of theoretical savings.
                     Ragged output is a custom packed layout and is not directly
                     loadable by stock Hugging Face Transformers.

 Safety guardrails:
   - Refuses packed MXFP4/NVFP4 (U8/I8) column-major pruning unless --allow-reblock is passed.
   - Refuses FP8-quantized weights (F8_E4M3/F8_E5M2) whose block scales would go stale.
   - Refuses --mode near-zero without paired up_proj/w1 verification unless --skip-paired-check is passed.
  - Refuses an --out path equal to, inside of, or a parent of the source model directory.
"""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shutil
from typing import Any

import numpy as np

from . import __version__
from .arch import detect_model_plan, find_scale_key
from .formats import (
    analyze_tensor,
    bf16_u16_to_f32,
    bytes_per_element,
    ceil_mult,
    dequant_mxfp4,
    quant_mxfp4_rows,
)
from .safetensors_io import (
    load_local_safetensors_index,
    parse_safetensors_header,
    read_tensor_numpy,
    read_tensor_raw,
    resolve_shard_path,
    write_safetensors_file,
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


def _update_config(cfg: dict[str, Any], kind: str, new_width: int) -> dict[str, Any]:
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
    report_path: str | Path | None = None,
) -> dict[str, Any]:
    """
    Prune dead (or paired near-zero) intermediate neurons from a local safetensors model.
    """
    if layout not in ("uniform", "ragged"):
        raise ValueError(f"Unsupported layout: {layout} (expected uniform or ragged)")
    if mode not in ("exact", "near-zero"):
        raise ValueError(f"Unsupported prune mode: {mode} (expected exact or near-zero)")
    if align < 1:
        raise ValueError(f"Alignment must be >= 1, got {align}")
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

    def get_dtype(key: str) -> str:
        p = str(resolve_shard_path(root, wm[key]))
        if p not in hdr_cache:
            hdr_cache[p] = parse_safetensors_header(p)
        return hdr_cache[p][1][key]["dtype"]

    def get_mxfp4_scale(key: str, arr: np.ndarray, dt: str) -> tuple[str | None, np.ndarray | None, str | None]:
        if dt not in ("U8", "I8"):
            return None, None, None
        skey = find_scale_key(wm, key)
        if skey is None:
            raise NotImplementedError(
                f"--allow-reblock requires OCP MXFP4 (U8/I8 weights + U8 UE8M0 32-element weight_scale); "
                f"tensor '{key}' has no sibling scale tensor. Prune source BF16/F16/F32 weights before quantizing."
            )
        sc_arr, sc_dt = get_tensor(skey)
        logical_k = int(arr.shape[-1]) * 2
        if (
            sc_dt != "U8"
            or sc_arr.shape[:-1] != arr.shape[:-1]
            or (logical_k % 32) != 0
            or sc_arr.shape[-1] != (logical_k // 32)
        ):
            raise NotImplementedError(
                f"--allow-reblock currently supports OCP MXFP4 (U8 UE8M0 32-element scales) only; "
                f"tensor '{key}' has scale '{skey}' with dtype={sc_dt}, shape={list(sc_arr.shape)} "
                f"(expected U8 with shape {list(arr.shape[:-1]) + [logical_k // 32]}). "
                "Prune source BF16/F16/F32 weights before quantizing."
            )
        return skey, sc_arr, sc_dt

    # Safety guardrail 1: inspect dtypes for packed MXFP4/NVFP4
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
        sample_dt = get_dtype(sample_key)
        if sample_dt in ("F8_E4M3", "F8_E5M2"):
            raise ValueError(
                "Refusing to prune FP8-quantized weights: sibling block scales would become stale. "
                "Prune source BF16/F16/F32 weights before quantizing."
            )
        if sample_dt in ("U8", "I8"):
            if not allow_reblock:
                raise ValueError(
                    f"Refusing to prune packed MXFP4/NVFP4 ({sample_dt}) column-major weights without --allow-reblock. "
                    "Deleting dead columns shifts 32-neuron UE8M0 scale blocks and introduces ~4% relative L2 "
                    "re-blocking weight error (unlike lossless BF16/FP16/FP32 deletion). "
                    "Pass --allow-reblock to proceed explicitly."
                )
            sample_arr, _ = get_tensor(sample_key)
            get_mxfp4_scale(sample_key, sample_arr, sample_dt)
            if align % 32 != 0:
                raise ValueError(
                    f"MXFP4 --allow-reblock requires --align to be a positive multiple of 32 (got {align})."
                )

    # Safety guardrail 2: near-zero requires paired up_proj/w1 verification
    if mode == "near-zero" and not skip_paired_check:
        missing_up = False
        if plan.kind == "dense":
            missing_up = any(L not in plan.dense_up for L in plan.layer_ids)
        elif plan.kind == "moe_2d":
            for L in plan.layer_ids:
                for E in plan.routed_down[L]:
                    if (L, E) not in plan.routed_up:
                        missing_up = True
                        break
        elif plan.kind == "moe_3d":
            missing_up = any(L not in plan.fused_up for L in plan.layer_ids)
        if missing_up:
            raise ValueError(
                "Refusing --mode near-zero without paired up_proj/w1 tensors for verification "
                "(prevents misclassifying sparse-but-active neurons as dead). "
                "Provide paired up_proj/w1 tensors or pass --skip-paired-check to override."
            )

    # Phase 1: Analyze all layers & build per-layer pruning plans
    orig_bytes_total = 0
    uniform_bytes_total = 0
    ragged_bytes_total = 0
    layer_summaries: list[dict[str, Any]] = []
    ragged_manifest: dict[str, Any] = {
        "schema_version": "weight-xray-ragged/v0.1",
        "align": align,
        "mode": mode,
        "layers": {},
    }

    # Build output tensor dictionary only if not dry_run
    out_tensors: dict[str, tuple[np.ndarray, str]] = {}
    handled_keys: set[str] = set()
    uniform_widths_seen: list[int] = []

    if plan.kind == "dense":
        for L in plan.layer_ids:
            dk = plan.dense_down[L]
            uk = plan.dense_up.get(L)
            gk = plan.dense_gate.get(L)
            down_arr, dt = get_tensor(dk)
            handled_keys.add(dk)
            _refuse_fp8_dtype(dt, dk)
            if dt in ("U8", "I8") and not allow_reblock:
                raise ValueError(f"Packed dtype {dt} requires --allow-reblock")
            d_skey, d_sc_arr, d_sc_dt = get_mxfp4_scale(dk, down_arr, dt)
            if d_skey is not None:
                handled_keys.add(d_skey)

            eff_rows = down_arr.shape[0]
            eff_cols = down_arr.shape[1] * (2 if dt in ("U8", "I8") else 1)
            out_axis = 0 if (plan.hidden_size is None or eff_rows == plan.hidden_size) else 1
            dead_mask = _dead_mask_from_tensor(
                down_arr, dt, out_axis, mode, rms_thresh, scale_arr=d_sc_arr, scale_dtype=d_sc_dt
            )
            orig_w = int(dead_mask.size)

            u_skey = u_sc_arr = u_sc_dt = None
            if uk is not None:
                up_arr, u_dt = get_tensor(uk)
                handled_keys.add(uk)
                _refuse_fp8_dtype(u_dt, uk)
                if u_dt in ("U8", "I8") and not allow_reblock:
                    raise ValueError(f"Packed dtype {u_dt} requires --allow-reblock")
                u_skey, u_sc_arr, u_sc_dt = get_mxfp4_scale(uk, up_arr, u_dt)
                if u_skey is not None:
                    handled_keys.add(u_skey)
                if mode == "near-zero" and not skip_paired_check:
                    up_dead = _dead_mask_from_tensor(up_arr, u_dt, 1, mode, rms_thresh)
                    dead_mask = dead_mask & up_dead
            else:
                up_arr = None
                u_dt = dt

            gate_arr = None
            g_dt = dt
            g_skey = g_sc_arr = g_sc_dt = None
            if gk is not None:
                gate_arr, g_dt = get_tensor(gk)
                handled_keys.add(gk)
                _refuse_fp8_dtype(g_dt, gk)
                if g_dt in ("U8", "I8") and not allow_reblock:
                    raise ValueError(f"Packed dtype {g_dt} requires --allow-reblock")
                g_skey, g_sc_arr, g_sc_dt = get_mxfp4_scale(gk, gate_arr, g_dt)
                if g_skey is not None:
                    handled_keys.add(g_skey)

            alive_idx = np.flatnonzero(~dead_mask)
            n_alive = int(alive_idx.size)
            new_w = max(align, ceil_mult(n_alive, align)) if n_alive > 0 else align
            new_w = min(orig_w, new_w) if layout == "uniform" else new_w
            uniform_widths_seen.append(new_w)

            factor = 1 + (1 if uk else 0) + (1 if gk else 0)
            hidden_dim = int(eff_rows if out_axis == 0 else eff_cols)
            bpn = hidden_dim * bytes_per_element(dt) * factor
            orig_b = orig_w * bpn
            new_b = new_w * bpn
            orig_bytes_total += int(round(orig_b))
            uniform_bytes_total += int(round(new_b))
            ragged_bytes_total += int(round(new_b))

            layer_summaries.append(
                {
                    "layer": L,
                    "orig_width": orig_w,
                    "alive_min": n_alive,
                    "alive_max": n_alive,
                    "uniform_width": new_w,
                    "ragged_mean_width": float(new_w),
                    "orig_bytes": int(round(orig_b)),
                    "uniform_bytes": int(round(new_b)),
                    "ragged_bytes": int(round(new_b)),
                }
            )
            ragged_manifest["layers"][str(L)] = {
                "orig_width": orig_w,
                "widths": [new_w],
                "offsets": [0, new_w],
                "alive_indices": [alive_idx.tolist()],
            }

            if not dry_run:
                if dt in ("U8", "I8"):
                    assert d_skey is not None and d_sc_arr is not None
                    if out_axis == 0:
                        pw, ps = _reblock_mxfp4_cols(down_arr, d_sc_arr, dt, alive_idx, new_w)
                    else:
                        pw, ps = _slice_mxfp4_rows(down_arr, d_sc_arr, alive_idx, new_w)
                    out_tensors[dk] = (pw, dt)
                    out_tensors[d_skey] = (ps, "U8")
                elif out_axis == 0:
                    out_tensors[dk] = (_pad_or_slice_cols(down_arr, alive_idx, new_w), dt)
                else:
                    out_tensors[dk] = (_pad_or_slice_rows(down_arr, alive_idx, new_w), dt)

                if up_arr is not None and uk is not None:
                    if u_dt in ("U8", "I8"):
                        assert u_skey is not None and u_sc_arr is not None
                        pw, ps = _slice_mxfp4_rows(up_arr, u_sc_arr, alive_idx, new_w)
                        out_tensors[uk] = (pw, u_dt)
                        out_tensors[u_skey] = (ps, "U8")
                    else:
                        out_tensors[uk] = (_pad_or_slice_rows(up_arr, alive_idx, new_w), u_dt)
                if gate_arr is not None and gk is not None:
                    if g_dt in ("U8", "I8"):
                        assert g_skey is not None and g_sc_arr is not None
                        pw, ps = _slice_mxfp4_rows(gate_arr, g_sc_arr, alive_idx, new_w)
                        out_tensors[gk] = (pw, g_dt)
                        out_tensors[g_skey] = (ps, "U8")
                    else:
                        out_tensors[gk] = (_pad_or_slice_rows(gate_arr, alive_idx, new_w), g_dt)

    elif plan.kind == "moe_2d":
        for L in plan.layer_ids:
            exps = sorted(plan.routed_down[L])
            alive_idx_list: list[np.ndarray] = []
            expert_down: dict[int, tuple[np.ndarray, str, str | None, np.ndarray | None]] = {}
            expert_up: dict[int, tuple[np.ndarray, str, str | None, np.ndarray | None]] = {}
            expert_gate: dict[int, tuple[np.ndarray, str, str | None, np.ndarray | None]] = {}
            orig_w = 0
            hidden_dim = 0
            dt0 = "BF16"
            n_mats = 1

            for E in exps:
                dk = plan.routed_down[L][E]
                down_arr, dt = get_tensor(dk)
                handled_keys.add(dk)
                _refuse_fp8_dtype(dt, dk)
                if dt in ("U8", "I8") and not allow_reblock:
                    raise ValueError(f"Packed dtype {dt} requires --allow-reblock")
                d_skey, d_sc_arr, d_sc_dt = get_mxfp4_scale(dk, down_arr, dt)
                if d_skey is not None:
                    handled_keys.add(d_skey)
                dt0 = dt
                eff_rows = down_arr.shape[0]
                eff_cols = down_arr.shape[1] * (2 if dt in ("U8", "I8") else 1)
                out_axis = 0 if (plan.hidden_size is None or eff_rows == plan.hidden_size) else 1
                hidden_dim = int(eff_rows if out_axis == 0 else eff_cols)
                dead_mask = _dead_mask_from_tensor(
                    down_arr, dt, out_axis, mode, rms_thresh, scale_arr=d_sc_arr, scale_dtype=d_sc_dt
                )
                orig_w = int(dead_mask.size)

                uk = plan.routed_up.get((L, E))
                if uk is not None:
                    up_arr, u_dt = get_tensor(uk)
                    handled_keys.add(uk)
                    _refuse_fp8_dtype(u_dt, uk)
                    if u_dt in ("U8", "I8") and not allow_reblock:
                        raise ValueError(f"Packed dtype {u_dt} requires --allow-reblock")
                    u_skey, u_sc_arr, _ = get_mxfp4_scale(uk, up_arr, u_dt)
                    if u_skey is not None:
                        handled_keys.add(u_skey)
                    n_mats = max(n_mats, 2)
                    if mode == "near-zero" and not skip_paired_check:
                        up_dead = _dead_mask_from_tensor(up_arr, u_dt, 1, mode, rms_thresh)
                        dead_mask = dead_mask & up_dead
                    if not dry_run:
                        expert_up[E] = (up_arr, u_dt, u_skey, u_sc_arr)

                gk = plan.routed_gate.get((L, E))
                if gk is not None:
                    gate_arr, g_dt = get_tensor(gk)
                    handled_keys.add(gk)
                    _refuse_fp8_dtype(g_dt, gk)
                    if g_dt in ("U8", "I8") and not allow_reblock:
                        raise ValueError(f"Packed dtype {g_dt} requires --allow-reblock")
                    g_skey, g_sc_arr, _ = get_mxfp4_scale(gk, gate_arr, g_dt)
                    if g_skey is not None:
                        handled_keys.add(g_skey)
                    n_mats = max(n_mats, 3)
                    if not dry_run:
                        expert_gate[E] = (gate_arr, g_dt, g_skey, g_sc_arr)

                alive_idx = np.flatnonzero(~dead_mask)
                alive_idx_list.append(alive_idx)
                if not dry_run:
                    expert_down[E] = (down_arr, dt, d_skey, d_sc_arr)

            alive_counts = [int(a.size) for a in alive_idx_list]
            max_alive = max(alive_counts)
            u_w = min(orig_w, max(align, ceil_mult(max_alive, align)))
            r_widths = [max(align, ceil_mult(c, align)) if c > 0 else align for c in alive_counts]
            uniform_widths_seen.append(u_w)

            bpn = hidden_dim * bytes_per_element(dt0) * n_mats
            orig_b = orig_w * len(exps) * bpn
            uni_b = u_w * len(exps) * bpn
            rag_b = sum(r_widths) * bpn
            orig_bytes_total += int(round(orig_b))
            uniform_bytes_total += int(round(uni_b))
            ragged_bytes_total += int(round(rag_b))

            offsets = [0]
            for w in r_widths:
                offsets.append(offsets[-1] + w)

            layer_summaries.append(
                {
                    "layer": L,
                    "orig_width": orig_w,
                    "experts": len(exps),
                    "alive_min": min(alive_counts),
                    "alive_max": max_alive,
                    "uniform_width": u_w,
                    "ragged_mean_width": round(float(np.mean(r_widths)), 1),
                    "orig_bytes": int(round(orig_b)),
                    "uniform_bytes": int(round(uni_b)),
                    "ragged_bytes": int(round(rag_b)),
                }
            )
            ragged_manifest["layers"][str(L)] = {
                "orig_width": orig_w,
                "experts": exps,
                "widths": r_widths,
                "offsets": offsets,
                "alive_indices": [a.tolist() for a in alive_idx_list],
            }

            if not dry_run:
                if layout == "uniform":
                    for i, E in enumerate(exps):
                        idx = alive_idx_list[i]
                        dk = plan.routed_down[L][E]
                        d_arr, d_dt, d_skey, d_sc = expert_down[E]
                        eff_rows = d_arr.shape[0]
                        out_axis = 0 if (plan.hidden_size is None or eff_rows == plan.hidden_size) else 1
                        if d_dt in ("U8", "I8"):
                            assert d_skey is not None and d_sc is not None
                            if out_axis == 0:
                                pw, ps = _reblock_mxfp4_cols(d_arr, d_sc, d_dt, idx, u_w)
                            else:
                                pw, ps = _slice_mxfp4_rows(d_arr, d_sc, idx, u_w)
                            out_tensors[dk] = (pw, d_dt)
                            out_tensors[d_skey] = (ps, "U8")
                        elif out_axis == 0:
                            out_tensors[dk] = (_pad_or_slice_cols(d_arr, idx, u_w), d_dt)
                        else:
                            out_tensors[dk] = (_pad_or_slice_rows(d_arr, idx, u_w), d_dt)

                        if E in expert_up:
                            uk = plan.routed_up[(L, E)]
                            u_arr, u_dt, u_skey, u_sc = expert_up[E]
                            if u_dt in ("U8", "I8"):
                                assert u_skey is not None and u_sc is not None
                                pw, ps = _slice_mxfp4_rows(u_arr, u_sc, idx, u_w)
                                out_tensors[uk] = (pw, u_dt)
                                out_tensors[u_skey] = (ps, "U8")
                            else:
                                out_tensors[uk] = (_pad_or_slice_rows(u_arr, idx, u_w), u_dt)
                        if E in expert_gate:
                            gk = plan.routed_gate[(L, E)]
                            g_arr, g_dt, g_skey, g_sc = expert_gate[E]
                            if g_dt in ("U8", "I8"):
                                assert g_skey is not None and g_sc is not None
                                pw, ps = _slice_mxfp4_rows(g_arr, g_sc, idx, u_w)
                                out_tensors[gk] = (pw, g_dt)
                                out_tensors[g_skey] = (ps, "U8")
                            else:
                                out_tensors[gk] = (_pad_or_slice_rows(g_arr, idx, u_w), g_dt)
                else:
                    # Ragged packed tensors per layer (neuron-major for coalesced reads)
                    total_i = offsets[-1]
                    d0_arr, d0_dt, _, _ = expert_down[exps[0]]
                    out_axis0 = 0 if (plan.hidden_size is None or d0_arr.shape[0] == plan.hidden_size) else 1

                    if d0_dt in ("U8", "I8"):
                        if hidden_dim % 32 != 0:
                            raise NotImplementedError(
                                f"MXFP4 ragged neuron-major packing requires hidden_size multiple of 32 (got {hidden_dim})."
                            )
                        w2t_f32 = np.zeros((total_i, hidden_dim), dtype=np.float32)
                        for i, E in enumerate(exps):
                            o0 = offsets[i]
                            idx = alive_idx_list[i]
                            n_a = int(idx.size)
                            d_arr, _, _, d_sc = expert_down[E]
                            assert d_sc is not None
                            if n_a > 0:
                                f32_e = dequant_mxfp4(d_arr, d_sc)
                                if out_axis0 == 0:
                                    w2t_f32[o0 : o0 + n_a] = f32_e[:, idx].T
                                else:
                                    w2t_f32[o0 : o0 + n_a] = f32_e[idx, :]
                        w2t_u8, w2t_sc = quant_mxfp4_rows(w2t_f32)
                        w2t_packed = w2t_u8.view(np.int8) if d0_dt == "I8" else w2t_u8
                        out_tensors[f"layers.{L}.experts_ragged.down_proj_t"] = (w2t_packed, d0_dt)
                        out_tensors[f"layers.{L}.experts_ragged.down_proj_t_scale"] = (w2t_sc, "U8")
                    else:
                        w2t_packed = np.zeros((total_i, d0_arr.shape[out_axis0]), dtype=d0_arr.dtype)
                        for i, E in enumerate(exps):
                            o0 = offsets[i]
                            idx = alive_idx_list[i]
                            n_a = int(idx.size)
                            d_arr, _, _, _ = expert_down[E]
                            if n_a > 0:
                                if out_axis0 == 0:
                                    w2t_packed[o0 : o0 + n_a] = d_arr[:, idx].T
                                else:
                                    w2t_packed[o0 : o0 + n_a] = d_arr[idx, :]
                        out_tensors[f"layers.{L}.experts_ragged.down_proj_t"] = (w2t_packed, d0_dt)

                    if expert_up:
                        u0_arr, u0_dt, _, u0_sc = expert_up[exps[0]]
                        w1_packed = np.zeros((total_i, u0_arr.shape[1]), dtype=u0_arr.dtype)
                        w1_sc = np.zeros((total_i, u0_sc.shape[1]), dtype=u0_sc.dtype) if u0_sc is not None else None
                        for i, E in enumerate(exps):
                            o0 = offsets[i]
                            idx = alive_idx_list[i]
                            n_a = int(idx.size)
                            if n_a > 0 and E in expert_up:
                                w1_packed[o0 : o0 + n_a] = expert_up[E][0][idx, :]
                                if w1_sc is not None and expert_up[E][3] is not None:
                                    w1_sc[o0 : o0 + n_a] = expert_up[E][3][idx, :]
                        out_tensors[f"layers.{L}.experts_ragged.up_proj"] = (w1_packed, u0_dt)
                        if w1_sc is not None:
                            out_tensors[f"layers.{L}.experts_ragged.up_proj_scale"] = (w1_sc, "U8")

                    if expert_gate:
                        g0_arr, g0_dt, _, g0_sc = expert_gate[exps[0]]
                        w3_packed = np.zeros((total_i, g0_arr.shape[1]), dtype=g0_arr.dtype)
                        w3_sc = np.zeros((total_i, g0_sc.shape[1]), dtype=g0_sc.dtype) if g0_sc is not None else None
                        for i, E in enumerate(exps):
                            o0 = offsets[i]
                            idx = alive_idx_list[i]
                            n_a = int(idx.size)
                            if n_a > 0 and E in expert_gate:
                                w3_packed[o0 : o0 + n_a] = expert_gate[E][0][idx, :]
                                if w3_sc is not None and expert_gate[E][3] is not None:
                                    w3_sc[o0 : o0 + n_a] = expert_gate[E][3][idx, :]
                        out_tensors[f"layers.{L}.experts_ragged.gate_proj"] = (w3_packed, g0_dt)
                        if w3_sc is not None:
                            out_tensors[f"layers.{L}.experts_ragged.gate_proj_scale"] = (w3_sc, "U8")

                    out_tensors[f"layers.{L}.experts_ragged.offsets"] = (
                        np.array(offsets, dtype=np.int64),
                        "I64",
                    )
                    out_tensors[f"layers.{L}.experts_ragged.widths"] = (
                        np.array(r_widths, dtype=np.int32),
                        "I32",
                    )

    elif plan.kind == "moe_3d":
        for L in plan.layer_ids:
            dk = plan.fused_down[L]
            down_arr, dt = get_tensor(dk)
            handled_keys.add(dk)
            _refuse_fp8_dtype(dt, dk)
            if dt in ("U8", "I8") and not allow_reblock:
                raise ValueError(f"Packed dtype {dt} requires --allow-reblock")
            d_skey, d_sc_arr, d_sc_dt = get_mxfp4_scale(dk, down_arr, dt)
            if d_skey is not None:
                handled_keys.add(d_skey)
            E_tot = down_arr.shape[0]
            uk = plan.fused_up.get(L)
            gk = plan.fused_gate.get(L)
            up_arr = gate_arr = None
            u_dt = g_dt = dt
            u_skey = u_sc_arr = None
            g_skey = g_sc_arr = None
            if uk is not None:
                up_arr, u_dt = get_tensor(uk)
                handled_keys.add(uk)
                _refuse_fp8_dtype(u_dt, uk)
                if u_dt in ("U8", "I8") and not allow_reblock:
                    raise ValueError(f"Packed dtype {u_dt} requires --allow-reblock")
                u_skey, u_sc_arr, _ = get_mxfp4_scale(uk, up_arr, u_dt)
                if u_skey is not None:
                    handled_keys.add(u_skey)
            if gk is not None:
                gate_arr, g_dt = get_tensor(gk)
                handled_keys.add(gk)
                _refuse_fp8_dtype(g_dt, gk)
                if g_dt in ("U8", "I8") and not allow_reblock:
                    raise ValueError(f"Packed dtype {g_dt} requires --allow-reblock")
                g_skey, g_sc_arr, _ = get_mxfp4_scale(gk, gate_arr, g_dt)
                if g_skey is not None:
                    handled_keys.add(g_skey)

            eff_d1 = down_arr.shape[1]
            eff_d2 = down_arr.shape[2] * (2 if dt in ("U8", "I8") else 1)
            out_axis = 0 if (plan.hidden_size is None or eff_d1 == plan.hidden_size) else 1
            alive_idx_list = []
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
                if up_arr is not None and mode == "near-zero" and not skip_paired_check:
                    dm = dm & _dead_mask_from_tensor(up_arr[e], u_dt, 1, mode, rms_thresh)
                alive_idx_list.append(np.flatnonzero(~dm))

            orig_w = int(eff_d2 if out_axis == 0 else eff_d1)
            alive_counts = [int(a.size) for a in alive_idx_list]
            max_alive = max(alive_counts)
            u_w = min(orig_w, max(align, ceil_mult(max_alive, align)))
            r_widths = [max(align, ceil_mult(c, align)) if c > 0 else align for c in alive_counts]
            uniform_widths_seen.append(u_w)
            n_mats = 1 + (1 if up_arr is not None else 0) + (1 if gate_arr is not None else 0)
            hidden_dim = int(eff_d1 if out_axis == 0 else eff_d2)
            bpn = hidden_dim * bytes_per_element(dt) * n_mats
            orig_b = orig_w * E_tot * bpn
            uni_b = u_w * E_tot * bpn
            rag_b = sum(r_widths) * bpn
            orig_bytes_total += int(round(orig_b))
            uniform_bytes_total += int(round(uni_b))
            ragged_bytes_total += int(round(rag_b))
            offsets = [0]
            for w in r_widths:
                offsets.append(offsets[-1] + w)
            layer_summaries.append(
                {
                    "layer": L,
                    "orig_width": orig_w,
                    "experts": E_tot,
                    "alive_min": min(alive_counts),
                    "alive_max": max_alive,
                    "uniform_width": u_w,
                    "ragged_mean_width": round(float(np.mean(r_widths)), 1),
                    "orig_bytes": int(round(orig_b)),
                    "uniform_bytes": int(round(uni_b)),
                    "ragged_bytes": int(round(rag_b)),
                }
            )
            ragged_manifest["layers"][str(L)] = {
                "orig_width": orig_w,
                "experts": list(range(E_tot)),
                "widths": r_widths,
                "offsets": offsets,
                "alive_indices": [a.tolist() for a in alive_idx_list],
            }
            if not dry_run:
                if layout == "uniform":
                    if dt in ("U8", "I8"):
                        assert d_skey is not None and d_sc_arr is not None
                        out_d = np.zeros((E_tot, hidden_dim, u_w // 2), dtype=down_arr.dtype)
                        out_ds = np.zeros((E_tot, hidden_dim, u_w // 32), dtype=np.uint8)
                        for e in range(E_tot):
                            pw, ps = _reblock_mxfp4_cols(down_arr[e], d_sc_arr[e], dt, alive_idx_list[e], u_w)
                            out_d[e] = pw
                            out_ds[e] = ps
                        out_tensors[dk] = (out_d, dt)
                        out_tensors[d_skey] = (out_ds, "U8")
                    else:
                        out_d = np.zeros((E_tot, hidden_dim, u_w), dtype=down_arr.dtype)
                        for e in range(E_tot):
                            idx = alive_idx_list[e]
                            out_d[e] = _pad_or_slice_cols(down_arr[e], idx, u_w)
                        out_tensors[dk] = (out_d, dt)
                    if up_arr is not None and uk is not None:
                        out_u = np.zeros((E_tot, u_w, up_arr.shape[2]), dtype=up_arr.dtype)
                        out_us = (
                            np.zeros((E_tot, u_w, u_sc_arr.shape[2]), dtype=u_sc_arr.dtype)
                            if u_sc_arr is not None
                            else None
                        )
                        for e in range(E_tot):
                            out_u[e] = _pad_or_slice_rows(up_arr[e], alive_idx_list[e], u_w)
                            if out_us is not None and u_sc_arr is not None:
                                out_us[e] = _pad_or_slice_rows(u_sc_arr[e], alive_idx_list[e], u_w)
                        out_tensors[uk] = (out_u, u_dt)
                        if out_us is not None and u_skey is not None:
                            out_tensors[u_skey] = (out_us, "U8")
                    if gate_arr is not None and gk is not None:
                        out_g = np.zeros((E_tot, u_w, gate_arr.shape[2]), dtype=gate_arr.dtype)
                        out_gs = (
                            np.zeros((E_tot, u_w, g_sc_arr.shape[2]), dtype=g_sc_arr.dtype)
                            if g_sc_arr is not None
                            else None
                        )
                        for e in range(E_tot):
                            out_g[e] = _pad_or_slice_rows(gate_arr[e], alive_idx_list[e], u_w)
                            if out_gs is not None and g_sc_arr is not None:
                                out_gs[e] = _pad_or_slice_rows(g_sc_arr[e], alive_idx_list[e], u_w)
                        out_tensors[gk] = (out_g, g_dt)
                        if out_gs is not None and g_skey is not None:
                            out_tensors[g_skey] = (out_gs, "U8")
                else:
                    total_i = offsets[-1]
                    if dt in ("U8", "I8"):
                        assert d_sc_arr is not None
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
                                w2t_f32[o0 : o0 + idx.size] = f32_e[:, idx].T
                        w2t_u8, w2t_sc = quant_mxfp4_rows(w2t_f32)
                        w2t_packed = w2t_u8.view(np.int8) if dt == "I8" else w2t_u8
                        out_tensors[f"layers.{L}.experts_ragged.down_proj_t"] = (w2t_packed, dt)
                        out_tensors[f"layers.{L}.experts_ragged.down_proj_t_scale"] = (w2t_sc, "U8")
                    else:
                        w2t_packed = np.zeros((total_i, hidden_dim), dtype=down_arr.dtype)
                        for e in range(E_tot):
                            o0 = offsets[e]
                            idx = alive_idx_list[e]
                            if idx.size > 0:
                                w2t_packed[o0 : o0 + idx.size] = down_arr[e][:, idx].T
                        out_tensors[f"layers.{L}.experts_ragged.down_proj_t"] = (w2t_packed, dt)

                    if up_arr is not None:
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
                        out_tensors[f"layers.{L}.experts_ragged.up_proj"] = (w1_packed, u_dt)
                        if w1_sc is not None:
                            out_tensors[f"layers.{L}.experts_ragged.up_proj_scale"] = (w1_sc, "U8")

                    if gate_arr is not None:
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
                        out_tensors[f"layers.{L}.experts_ragged.gate_proj"] = (w3_packed, g_dt)
                        if w3_sc is not None:
                            out_tensors[f"layers.{L}.experts_ragged.gate_proj_scale"] = (w3_sc, "U8")

                    out_tensors[f"layers.{L}.experts_ragged.offsets"] = (np.array(offsets, dtype=np.int64), "I64")
                    out_tensors[f"layers.{L}.experts_ragged.widths"] = (np.array(r_widths, dtype=np.int32), "I32")

    gib = float(1024 ** 3)
    uniform_saved_b = max(0, orig_bytes_total - uniform_bytes_total)
    ragged_saved_b = max(0, orig_bytes_total - ragged_bytes_total)
    gap_pct = (
        100.0 * (ragged_saved_b - uniform_saved_b) / ragged_saved_b
        if ragged_saved_b > 0
        else 0.0
    )

    receipt: dict[str, Any] = {
        "schema_version": "weight-xray-prune-receipt/v0.2",
        "tool_version": __version__,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "source_dir": str(root),
        "out_dir": str(out_dir),
        "dry_run": dry_run,
        "mode": mode,
        "rms_thresh": rms_thresh,
        "layout": layout,
        "align": align,
        "format_alignment": fmt_guard,
        "allow_reblock": allow_reblock,
        "kind": plan.kind,
        "orig_bytes": orig_bytes_total,
        "uniform_bytes": uniform_bytes_total,
        "ragged_bytes": ragged_bytes_total,
        "uniform_saved_gib": round(uniform_saved_b / gib, 6),
        "ragged_saved_gib": round(ragged_saved_b / gib, 6),
        "uniform_vs_ragged_gap_pct": round(gap_pct, 2),
        "layers": layer_summaries,
        "files_written": [],
        "copied_files": [],
    }

    if not dry_run:
        if layout == "uniform" and len(set(uniform_widths_seen)) > 1:
            raise ValueError(
                "Uniform layout produced differing surviving widths across layers "
                f"({sorted(set(uniform_widths_seen))}); a single config.json intermediate_size "
                "cannot represent that. Use --layout ragged or align differently."
            )
        out_path = Path(out_dir)
        out_path.mkdir(parents=True, exist_ok=True)

        # Preserve any unhandled tensors verbatim
        for k in sorted(wm):
            if k not in handled_keys:
                out_tensors[k] = get_tensor(k)

        shard_name = "model-00001-of-00001.safetensors"
        shard_path = out_path / shard_name
        written_bytes = write_safetensors_file(
            shard_path,
            out_tensors,
            metadata={"format": "pt", "weight_xray_layout": layout, "weight_xray_mode": mode},
        )
        index_data = {
            "metadata": {"total_size": written_bytes},
            "weight_map": {k: shard_name for k in sorted(out_tensors)},
        }
        idx_path = out_path / "model.safetensors.index.json"
        idx_path.write_text(json.dumps(index_data, indent=2) + "\n", encoding="utf-8")

        new_cfg = dict(cfg)
        if layout == "uniform" and uniform_widths_seen and len(set(uniform_widths_seen)) == 1:
            new_cfg = _update_config(cfg, plan.kind, uniform_widths_seen[0])
        elif layout == "uniform" and uniform_widths_seen:
            new_cfg = _update_config(cfg, plan.kind, max(uniform_widths_seen))
        cfg_path = out_path / "config.json"
        cfg_path.write_text(json.dumps(new_cfg, indent=2) + "\n", encoding="utf-8")

        files_written = [
            {"path": shard_name, "bytes": written_bytes, "sha256": _sha256_file(shard_path)},
            {"path": "model.safetensors.index.json", "bytes": idx_path.stat().st_size, "sha256": _sha256_file(idx_path)},
            {"path": "config.json", "bytes": cfg_path.stat().st_size, "sha256": _sha256_file(cfg_path)},
        ]

        if layout == "ragged":
            mf_path = out_path / "weight_xray_ragged_manifest.json"
            mf_path.write_text(json.dumps(ragged_manifest, indent=2) + "\n", encoding="utf-8")
            files_written.append(
                {"path": "weight_xray_ragged_manifest.json", "bytes": mf_path.stat().st_size, "sha256": _sha256_file(mf_path)}
            )

        # Copy auxiliary files (tokenizer, generation config, custom code) unchanged.
        generated = {
            shard_name,
            "model.safetensors.index.json",
            "config.json",
            "weight_xray_ragged_manifest.json",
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

        receipt["files_written"] = files_written
        receipt["copied_files"] = copied_files
        receipt_path = out_path / "weight_xray_prune_receipt.json"
        receipt_path.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")

    if report_path is not None:
        rp = Path(report_path)
        rp.parent.mkdir(parents=True, exist_ok=True)
        rp.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")

    return receipt
