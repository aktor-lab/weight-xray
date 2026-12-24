"""
Unified forensic dead-weight scanner for Hugging Face repos and local models.

Supports:
  - Remote Hugging Face HTTP Range streaming (zero full shard downloads, zero weights saved).
  - Local directory & single-file .safetensors scanning (bounded low-RAM reads).
  - Basic .gguf metadata inspection (header + tensor directory + clear quantization note).
  - Modes: quick, deep (stratified two-stage with unbiased layer-weighted aggregation), exhaustive.
  - Paired up_proj/w1 <-> down_proj/w2 verification for near-zero dying-neuron diagnostics.
  - Savings breakdown: unaligned vs ragged (32/128) vs uniform (32/128) with outlier warnings.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
import time
from typing import Any, Callable

import numpy as np

from . import __version__
from .arch import ModelPlan, detect_model_plan, find_scale_key
from .sampling import describe_sampling, sampling_note
from .formats import (
    analyze_tensor,
    analyze_trellis_tensor,
    bytes_per_element,
    compute_layer_weighted_summary,
    compute_savings_breakdown,
    summarize_records,
)
from .gguf import (
    DECODABLE_GGUF_TYPES,
    GGML_BLOCK_INFO,
    decode_gguf_blocks,
    decode_gguf_to_f32,
    find_gguf_down_tensors,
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
    inspect_gguf,
    load_local_safetensors_index,
    parse_safetensors_header,
    read_tensor_slice_raw,
    resolve_shard_path,
)

ProgressFn = Callable[[dict[str, Any]], None]
_QUICK_REMOTE_TENSOR_CAP_BYTES = 12 * 1024 * 1024


def _resolve_out_axis(eff_shape: tuple[int, int], hidden_size: int | None, default_axis: int = 0) -> int:
    rows, cols = eff_shape
    if hidden_size is not None:
        if rows == hidden_size and cols != hidden_size:
            return 0
        if cols == hidden_size and rows != hidden_size:
            return 1
    return default_axis


def _pick_even(items: list[int], count: int) -> list[int]:
    if not items or count <= 0:
        return []
    if count >= len(items):
        return list(items)
    idx = sorted(set(np.linspace(0, len(items) - 1, count, dtype=int).tolist()))
    return [items[i] for i in idx]


def _pick_row_spans(total_rows: int, max_rows: int, max_spans: int = 4) -> list[tuple[int, int]]:
    """Pick evenly distributed contiguous row spans covering <= max_rows complete rows."""
    if total_rows <= 0 or max_rows <= 0:
        return []
    take = min(total_rows, max_rows)
    if take >= total_rows:
        return [(0, total_rows)]
    n_spans = min(max_spans, take)
    span_len = max(1, take // n_spans)
    n_spans = max(1, take // span_len)
    if n_spans == 1:
        start = max(0, (total_rows - span_len) // 2)
        return [(start, span_len)]
    starts = sorted(set(int(x) for x in np.linspace(0, total_rows - span_len, n_spans, dtype=int)))
    return [(s, span_len) for s in starts]


def _emit(cb: ProgressFn | None, **payload: Any) -> None:
    if cb is not None:
        cb(payload)


def _is_remote_repo(target: str) -> bool:
    p = Path(target)
    if p.exists():
        return False
    if target.startswith(("/", ".", "~", "\\")) or "\\" in target:
        return False
    if target.lower().endswith((".gguf", ".safetensors", ".json")):
        return False
    # Repo IDs look like "org/name"
    parts = [part for part in target.split("/") if part]
    return len(parts) == 2 and all(part not in (".", "..") for part in parts)


def _build_honest_catches(
    plan: ModelPlan,
    summary: dict[str, Any],
    unbiased: dict[str, Any],
    savings: dict[str, Any],
    paired_checks: list[dict[str, Any]],
    mode: str,
    row_sliced_tensors: int = 0,
) -> list[str]:
    catches: list[str] = []
    if row_sliced_tensors > 0:
        catches.append(
            f"Row-sliced sampling: {row_sliced_tensors} tensors exceeded the 12 MiB per-tensor remote cap; "
            "their dead-neuron percentages are estimates over sampled leading rows, not exhaustive columns."
        )

    if summary.get("neg_zero_elems", 0) > 0:
        share = summary.get("neg_zero_share_pct", 0.0)
        catches.append(
            f"Sign-bit trap caught: {summary['neg_zero_elems']:,} exact-zero elements ({share:.1f}% of zeros) "
            "are IEEE/FP4 -0.0. Naive `== 0x00` scans miss them completely."
        )

    measurable = summary.get("dead_neuron_pct", 0.0) is not None
    if not measurable:
        catches.append(
            "Dead neurons are NOT MEASURABLE in EXL3/FITQ trellis weights: the svh/suh scales do not say "
            "which neurons are dead. No dead-neuron percentage and no pruning estimate are reported. "
            "This is not a clean bill; scan the source BF16/MXFP4 weights instead."
        )

    if summary.get("dead_neuron_pct", 0.0) == 0.0 and (summary.get("zero_elem_pct", 0.0) > 5.0):
        catches.append(
            f"Normal quantization rounding: {summary['zero_elem_pct']:.2f}% individual elements are exact zero, "
            "yet 0.0000% of full neuron columns are dead. Do not confuse quantized element zeros with dead neurons."
        )

    nz = summary.get("near_zero")
    if nz and measurable and unbiased.get("dead_neuron_pct", 0.0) < 0.05 and (unbiased.get("near_zero_rms_pct") or 0.0) > 0.1:
        catches.append(
            f"BF16/FP16 decay plateau: exact-zero dead neurons are {unbiased['dead_neuron_pct']:.4f}%, "
            f"but unbiased layer-weighted near-zero (rms < {nz['rms_thresh']:.0e}) is {unbiased['near_zero_rms_pct']:.2f}%. "
            "Weight decay often parks dead relu2 neurons near 1e-19..1e-15 instead of literal 0.0."
        )

    if mode == "deep" and abs(unbiased.get("sampling_bias_pp") or 0.0) >= 0.05:
        catches.append(
            f"Sampling-bias correction applied: naive pooled average gives {unbiased['naive_pooled_dead_pct']:.4f}% "
            f"vs unbiased layer-weighted {unbiased['dead_neuron_pct']:.4f}% "
            f"({unbiased['sampling_bias_pp']:+.4f} pp bias from Phase 2 hot-layer escalation)."
        )

    sc = summary.get("scale_stats")
    if sc and sc.get("zero_scale_blocks", 0) > 0:
        catches.append(
            f"Zero scale blocks detected: {sc['zero_scale_blocks']:,} / {sc['total_scale_blocks']:,} "
            f"({sc['zero_scale_pct']:.3f}%) {sc['sample_scale_dtype']} scale blocks are zero, "
            f"raising effective dead neurons from {unbiased['dead_neuron_pct']:.4f}% to {unbiased['effective_dead_neuron_pct']:.4f}%."
        )

    if savings.get("outlier_warning"):
        catches.append(savings["outlier_warning"])

    if paired_checks:
        both_e = sum(c["both_exact_dead"] for c in paired_checks if c.get("both_exact_dead") is not None)
        dn_e = sum(c["down_exact_dead"] for c in paired_checks)
        if dn_e > 0 and both_e == 0:
            catches.append(
                f"Asymmetric collapse: w2/down_proj has {dn_e} exact-dead neurons across spot-checked pairs, "
                "while paired w1/up_proj rows remain non-zero. Their outputs still multiply by zero and can be pruned together."
            )
        elif dn_e > 0 and both_e > 0:
            catches.append(
                f"Symmetric paired collapse: {both_e}/{dn_e} spot-checked dead down_proj neurons are also dead in up_proj."
            )

    if not catches:
        catches.append(
            "Clean checkpoint on sampled checks: no dead-neuron collapse, sign-bit traps, or zero-scale blocks detected."
        )
    return catches


def _scan_gguf_with_sampling(
    merged: dict[str, Any],
    fetch_range: Callable[[str, int, int], bytes],
    target_str: str,
    source: str,
    mode: str,
    t0: float,
    net_bytes_fn: Callable[[], int] | None = None,
    cap_bytes: int = int(2.0 * 1024 ** 3),
    progress_cb: ProgressFn | None = None,
    rms_thresh: float = 1e-4,
    start_net_bytes: int = 0,
) -> dict[str, Any]:
    """Scan GGUF ffn_down tensors by sampling complete rows and counting dead columns.

    A dead neuron is a full input-channel column (ne0 index) that decodes to zero
    across all output rows. GGUF quant blocks (32/256 contiguous ne0 elements in
    one row) are reported separately as block telemetry and are never called
    dead neurons.
    """
    down_tensors = find_gguf_down_tensors(merged["tensors"])
    n_layers = len(down_tensors)
    budget = _scan_mode_budget(mode, source == "hf_http_range", max(1, n_layers))
    idxs = _pick_even(list(range(n_layers)), min(n_layers, budget["layers"]))
    chosen = [down_tensors[i] for i in idxs]

    # Total complete-row sample budget per layer tensor (spread over rows/experts).
    # Guarantee a minimum 8-row floor per sampled layer bounded by a 1 MiB ceiling
    # so wide Q6_K/Q8_0 layers do not false-positive from 1-2 row samples or get skipped.
    sample_cap = 64 * 1024 if mode == "quick" else (256 * 1024 if mode == "deep" else 1024 * 1024)
    min_rows = 8
    max_layer_cap = 1024 * 1024

    per_layer: list[dict[str, Any]] = []
    layer_alive_widths: list[dict[str, Any]] = []
    tot_elems = 0
    tot_zero = 0
    tot_pos_z = 0
    tot_neg_z = 0
    tot_neurons = 0
    tot_dead = 0
    tot_near_cols = 0
    tot_near_1e4_cols = 0
    tot_blocks = 0
    tot_zero_blocks = 0
    tot_zero_scale_blocks = 0
    tot_near_blocks = 0
    tot_bytes_sampled = 0
    row_sampled_any = False
    hit_budget = False

    for i_c, (L, t) in enumerate(chosen):
        tname = t["type"]
        est_b = int(t["est_bytes"])
        blk_info = GGML_BLOCK_INFO.get(tname)
        if not blk_info or tname not in DECODABLE_GGUF_TYPES or est_b <= 0:
            continue
        elems_per_blk, b_per_blk = blk_info
        if elems_per_blk <= 0 or b_per_blk <= 0:
            continue
        dims = [int(x) for x in t["shape"]]
        if len(dims) < 2:
            continue
        cols = dims[0]  # ggml ne0 = fastest dim = input/intermediate channels
        rows = dims[1]
        n_exp = dims[2] if len(dims) >= 3 else 1
        if cols <= 0 or rows <= 0 or n_exp <= 0 or cols % elems_per_blk != 0:
            continue
        row_bytes = (cols // elems_per_blk) * b_per_blk
        if row_bytes <= 0:
            continue
        layer_cap = min(max_layer_cap, max(sample_cap, min(rows, min_rows) * row_bytes))
        if row_bytes > layer_cap:
            continue

        max_rows_total = max(1, layer_cap // row_bytes)
        target_rows_per_exp = min(rows, min_rows)
        max_experts_by_rows = max(1, max_rows_total // max(1, target_rows_per_exp))
        max_experts = max(1, min(n_exp, int(budget["p1_experts"]), max_experts_by_rows))
        selected_exps = _pick_even(list(range(n_exp)), max_experts)
        if not selected_exps:
            continue
        per_exp_rows = max(1, min(rows, max_rows_total // len(selected_exps)))
        if per_exp_rows < rows:
            row_sampled_any = True

        layer_elems = 0
        layer_zero = 0
        layer_pos = 0
        layer_neg = 0
        layer_neurons = 0
        layer_dead = 0
        layer_near_cols = 0
        layer_near_1e4_cols = 0
        layer_sq_sum = 0.0
        layer_vals_seen = 0
        layer_blocks = 0
        layer_zero_blocks = 0
        layer_zero_scale_blocks = 0
        layer_near_blocks = 0
        layer_rows_sampled = 0
        alive_widths: list[int] = []
        expert_dead_pcts: list[float] = []

        shard = t.get("shard", merged["path"])
        tensor_off = int(t["abs_offset"])
        for E in selected_exps:
            spans = _pick_row_spans(rows, per_exp_rows)
            if not spans:
                continue
            nonzero_cols = np.zeros(cols, dtype=bool)
            sq_sum_cols = np.zeros(cols, dtype=np.float64)
            rows_seen = 0
            for r0, rlen in spans:
                read_len = rlen * row_bytes
                if net_bytes_fn is not None and net_bytes_fn() + read_len > cap_bytes:
                    hit_budget = True
                    break
                off = tensor_off + (E * rows + r0) * row_bytes
                try:
                    raw = fetch_range(shard, off, read_len)
                except BudgetExceededError:
                    hit_budget = True
                    break
                if len(raw) < read_len:
                    break
                decoded = decode_gguf_to_f32(raw, tname)
                if decoded is None:
                    break
                vals, _ = decoded
                want = rlen * cols
                if vals.size < want:
                    break
                mat = vals[:want].reshape(rlen, cols)
                tot_bytes_sampled += len(raw)
                stb = decode_gguf_blocks(raw, tname)
                if stb.get("supported"):
                    layer_blocks += int(stb.get("total_blocks", 0))
                    layer_zero_blocks += int(stb.get("zero_blocks", 0))
                    layer_zero_scale_blocks += int(stb.get("zero_scale_blocks", 0))
                    layer_near_blocks += int(stb.get("near_zero_blocks", 0))

                zmask = mat == 0.0
                zc = int(np.count_nonzero(zmask))
                neg = int(np.count_nonzero(zmask & np.signbit(mat)))
                layer_elems += int(mat.size)
                layer_zero += zc
                layer_neg += neg
                layer_pos += zc - neg
                nonzero_cols |= np.any(~zmask, axis=0)
                sq_sum_cols += np.sum(mat.astype(np.float64) ** 2, axis=0)
                rows_seen += rlen
                layer_rows_sampled += rlen

            if rows_seen <= 0:
                continue
            layer_sq_sum += float(np.sum(sq_sum_cols))
            rms_cols = np.sqrt(sq_sum_cols / float(rows_seen))
            near_mask = rms_cols < rms_thresh
            near_cnt = int(np.count_nonzero(near_mask))
            near_1e4_cnt = int(np.count_nonzero(rms_cols < 1e-4))
            dead_mask = ~nonzero_cols
            dead_cnt = int(np.count_nonzero(dead_mask))
            layer_neurons += cols
            layer_dead += dead_cnt
            layer_near_cols += near_cnt
            layer_near_1e4_cols += near_1e4_cnt
            layer_vals_seen += rows_seen * cols
            alive_widths.append(cols - dead_cnt)
            expert_dead_pcts.append(100.0 * dead_cnt / cols)

        if layer_neurons == 0 or not alive_widths:
            continue

        n_sampled = len(alive_widths)
        zero_elem_pct = (100.0 * layer_zero / layer_elems) if layer_elems else 0.0
        dead_pct = (100.0 * layer_dead / layer_neurons) if layer_neurons else 0.0
        near_pct = (100.0 * layer_near_cols / layer_neurons) if layer_neurons else 0.0
        near_1e4_pct = (100.0 * layer_near_1e4_cols / layer_neurons) if layer_neurons else 0.0
        layer_rms = (layer_sq_sum / layer_vals_seen) ** 0.5 if layer_vals_seen else 0.0
        layer_zero_scale_pct = (
            100.0 * layer_zero_scale_blocks / layer_blocks if layer_blocks else 0.0
        )

        tot_elems += layer_elems
        tot_zero += layer_zero
        tot_pos_z += layer_pos
        tot_neg_z += layer_neg
        tot_neurons += layer_neurons
        tot_dead += layer_dead
        tot_near_cols += layer_near_cols
        tot_near_1e4_cols += layer_near_1e4_cols
        tot_blocks += layer_blocks
        tot_zero_blocks += layer_zero_blocks
        tot_zero_scale_blocks += layer_zero_scale_blocks
        tot_near_blocks += layer_near_blocks

        per_layer.append(
            {
                "layer": L,
                "dtype": f"GGUF_{tname}",
                "raw_shape": dims,
                "eff_shape": list(reversed(dims)),
                "sampled_experts": n_sampled,
                "total_experts": n_exp,
                "escalated": False,
                "zero_elem_pct": round(zero_elem_pct, 6),
                "pos_zero": layer_pos,
                "neg_zero": layer_neg,
                "dead_neurons": layer_dead,
                "neurons": layer_neurons,
                "dead_neuron_pct": round(dead_pct, 6),
                "effective_dead_neurons": layer_dead,
                "effective_dead_neuron_pct": round(dead_pct, 6),
                "zero_quant_blocks": layer_zero_blocks,
                "total_quant_blocks": layer_blocks,
                "quant_block_elems": elems_per_blk,
                "sampled_rows": layer_rows_sampled,
                "rows_per_expert": rows,
                "columns_per_expert": cols,
                "est_layer_gib": round(est_b / (1024 ** 3), 4),
                "est_dead_gib": round((est_b / (1024 ** 3)) * (dead_pct / 100.0), 4),
                "min_alive": min(alive_widths),
                "max_alive": max(alive_widths),
                "mean_alive": round(float(np.mean(alive_widths)), 1),
                "expert_dead_pct_range": [
                    round(min(expert_dead_pcts), 2),
                    round(max(expert_dead_pcts), 2),
                ],
                "near_zero": {
                    "rms_thresh": rms_thresh,
                    "rms_lt_thresh": layer_near_cols,
                    "rms_lt_thresh_pct": round(near_pct, 6),
                    "rms_lt_1e4": layer_near_1e4_cols,
                    "rms_lt_1e4_pct": round(near_1e4_pct, 6),
                    "block_rms": round(float(layer_rms), 6),
                },
                "scale_stats": {
                    "scale_dtype": tname,
                    "zero_scale_blocks": layer_zero_scale_blocks,
                    "total_scale_blocks": layer_blocks,
                    "zero_scale_pct": round(layer_zero_scale_pct, 6),
                    "near_zero_blocks": layer_near_blocks,
                },
            }
        )
        bytes_per_neuron = rows * (b_per_blk / float(elems_per_blk))
        layer_alive_widths.append(
            {
                "layer": L,
                "total_width": cols,
                "alive_widths": alive_widths,
                "bytes_per_neuron": bytes_per_neuron,
                "total_experts": n_exp,
            }
        )
        _emit(
            progress_cb,
            stage="phase1",
            message=f"GGUF L{L:02d} ({tname}): {dead_pct:.2f}% dead neuron columns",
            pct=15 + int(75 * (i_c + 1) / max(1, len(chosen))),
        )

    if not per_layer and hit_budget:
        raise BudgetExceededError(cap_bytes)

    pooled_dead_pct = (100.0 * tot_dead / tot_neurons) if tot_neurons else 0.0
    pooled_near_pct = (100.0 * tot_near_cols / tot_neurons) if tot_neurons else 0.0
    pooled_near_1e4_pct = (100.0 * tot_near_1e4_cols / tot_neurons) if tot_neurons else 0.0
    zero_elem_pct_all = (100.0 * tot_zero / tot_elems) if tot_elems else 0.0
    zero_blk_pct_all = (100.0 * tot_zero_blocks / tot_blocks) if tot_blocks else 0.0
    zero_scale_pct_all = (100.0 * tot_zero_scale_blocks / tot_blocks) if tot_blocks else 0.0
    net_bytes = max(0, net_bytes_fn() - start_net_bytes) if net_bytes_fn is not None else 0
    unbiased = compute_layer_weighted_summary(per_layer)
    savings = compute_savings_breakdown(layer_alive_widths, layers_total=n_layers)

    row_sliced_gguf = sum(
        1
        for p in per_layer
        if p["sampled_rows"] < p["rows_per_expert"] * p["sampled_experts"]
    )
    all_bytes = sum(int(t["est_bytes"]) for _, t in down_tensors)
    read_share = 100.0 * tot_bytes_sampled / all_bytes if all_bytes else 0.0
    sampling = {
        "complete": bool(
            all_bytes
            and tot_bytes_sampled >= all_bytes
            and row_sliced_gguf == 0
            and len(per_layer) >= n_layers
        ),
        "layers_read": len(per_layer),
        "layers_total": n_layers,
        "read_share_pct": round(read_share, 4),
        "partly_read_matrices": row_sliced_gguf,
        "dead_pct_range_95": None,
        "range_method": None,
    }

    catches: list[str] = [merged["note"]]
    if not sampling["complete"]:
        catches.insert(
            0,
            f"Sample, not a full count: {read_share:.3g}% of down_proj bytes read "
            "(evenly distributed complete rows across sampled layers). "
            "No uncertainty range can be derived from this; the unread part is unknown.",
        )
    if per_layer:
        catches.append(
            "GGUF dead-neuron percentages are column estimates from evenly distributed sampled "
            "complete rows; quant-block zero counts are reported separately as zero_quant_blocks "
            "and are not counted as dead neurons."
        )
    low_row_layers = [
        p
        for p in per_layer
        if p["sampled_rows"] < min(min_rows, p["rows_per_expert"]) * p["sampled_experts"]
    ]
    if low_row_layers:
        min_seen = min(p["sampled_rows"] for p in low_row_layers)
        catches.append(
            f"Low GGUF row coverage: {len(low_row_layers)} sampled layer(s) read fewer than {min_rows} complete rows "
            f"(minimum {min_seen} rows due to the 1 MiB per-layer ceiling or --max-gb cap); "
            "dead-column percentages may over-report random quant zeros."
        )
    if tot_zero_blocks > 0:
        catches.append(
            f"Zero quant blocks: {tot_zero_blocks:,} / {tot_blocks:,} sampled blocks "
            f"({zero_blk_pct_all:.3f}%) decode to all-zero values (separate from dead neuron columns)."
        )
    if tot_zero_scale_blocks > 0:
        catches.append(
            f"Zero GGUF block scales detected: {tot_zero_scale_blocks:,} / {tot_blocks:,} "
            f"({zero_scale_pct_all:.3f}%) sampled blocks have zero scale."
        )
    if pooled_dead_pct == 0.0 and zero_elem_pct_all > 5.0:
        catches.append(
            f"Normal quantization rounding: {zero_elem_pct_all:.2f}% decoded elements are exact zero, "
            "yet 0.0000% of sampled neuron columns are dead."
        )

    return {
        "schema_version": "weight-xray/v0.2",
        "tool_version": __version__,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "target": target_str,
        "source": source,
        "format": "gguf",
        "weight_dtype": (
            f"GGUF ({', '.join(merged['quantized_types'][:3])})"
            if merged.get("quantized_types")
            else "GGUF"
        ),
        "mode": mode,
        "coverage": "sampled" if per_layer else "metadata_only",
        "arch_family": merged["architecture"],
        "kind": "gguf",
        "activation": "unknown",
        "hidden_size": None,
        "intermediate_size": None,
        "layers_total": n_layers,
        "layers_scanned": len(per_layer),
        "escalated_layers": [],
        "row_sliced_tensors": row_sliced_gguf,
        "partial_row_sampling": bool(row_sampled_any),
        "rms_thresh": rms_thresh,
        "dead_neurons_measurable": True,
        "sampling": sampling,
        "network_bytes_downloaded": net_bytes,
        "network_mb_downloaded": round(net_bytes / 1e6, 2),
        "elapsed_sec": round(time.time() - t0, 3),
        "gguf": {
            "gguf_version": merged["gguf_version"],
            "model_name": merged["model_name"],
            "is_split": merged.get("is_split", False),
            "shards": merged.get("shards", [merged["path"]]),
            "tensor_count": merged["tensor_count"],
            "kv_count": merged["kv_count"],
            "type_counts": merged["type_counts"],
            "quantized_types": merged["quantized_types"],
            "file_size_bytes": merged.get("file_size_bytes", 0),
            "total_est_tensor_bytes": merged["total_est_tensor_bytes"],
            "tensors_sample": merged["tensors_sample"],
            "note": merged["note"],
        },
        "summary": {
            "sampled_tensors": len(per_layer),
            "total_bytes": tot_bytes_sampled,
            "dead_bytes": int(round(tot_bytes_sampled * (pooled_dead_pct / 100.0))),
            "total_elems": tot_elems,
            "pos_zero_elems": tot_pos_z,
            "neg_zero_elems": tot_neg_z,
            "zero_elems": tot_zero,
            "zero_elem_pct": round(zero_elem_pct_all, 6),
            "neg_zero_share_pct": (100.0 * tot_neg_z / tot_zero) if tot_zero else 0.0,
            "neurons": tot_neurons,
            "dead_neurons": tot_dead,
            "dead_neuron_pct": round(pooled_dead_pct, 6),
            "effective_dead_neurons": tot_dead,
            "effective_dead_neuron_pct": round(pooled_dead_pct, 6),
            "zero_quant_blocks": tot_zero_blocks,
            "total_quant_blocks": tot_blocks,
            "zero_quant_block_pct": round(zero_blk_pct_all, 6),
            "near_zero": {
                "tensors": len(per_layer),
                "neurons": tot_neurons,
                "rms_thresh": rms_thresh,
                "rms_lt_thresh": tot_near_cols,
                "rms_lt_thresh_pct": round(pooled_near_pct, 6),
                "rms_lt_1e4": tot_near_1e4_cols,
                "rms_lt_1e4_pct": round(pooled_near_1e4_pct, 6),
            },
            "scale_stats": {
                "zero_scale_blocks": tot_zero_scale_blocks,
                "total_scale_blocks": tot_blocks,
                "zero_scale_pct": round(zero_scale_pct_all, 6),
                "near_zero_blocks": tot_near_blocks,
                "sample_scale_dtype": (
                    merged["quantized_types"][0] if merged["quantized_types"] else "GGUF"
                ),
            },
        },
        "unbiased": unbiased,
        "savings": savings,
        "per_layer": per_layer,
        "paired_up_proj_checks": [],
        "honest_catches": catches,
    }


def _scan_gguf_target(path: Path, t0: float, mode: str = "quick", progress_cb: ProgressFn | None = None, rms_thresh: float = 1e-4) -> dict[str, Any]:
    # Discover split GGUF siblings if applicable
    ggufs = sorted(str(p) for p in path.parent.glob("*.gguf"))
    groups = group_split_ggufs(ggufs)
    chosen_group = [str(path)]
    for g in groups:
        if str(path) in g:
            chosen_group = g
            break
    headers = [parse_gguf_local(gp) for gp in chosen_group]
    merged = merge_gguf_headers(headers)

    def _fetch_local(shard: str, abs_off: int, length: int) -> bytes:
        with open(shard, "rb") as f:
            f.seek(abs_off)
            return f.read(length)

    return _scan_gguf_with_sampling(
        merged,
        _fetch_local,
        target_str=str(path),
        source="local_gguf",
        mode=mode,
        t0=t0,
        progress_cb=progress_cb,
        rms_thresh=rms_thresh,
    )


def _scan_mode_budget(mode: str, is_remote: bool, n_layers: int) -> dict[str, int]:
    if mode == "quick":
        return {
            "layers": min(n_layers, 8 if is_remote else 12),
            "p1_experts": 1 if is_remote else 4,
            "p2_experts": 1 if is_remote else 4,
            "paired": 1 if is_remote else 2,
        }
    if mode == "deep":
        return {
            "layers": n_layers,
            "p1_experts": 4,
            "p2_experts": 16,
            "paired": 4,
        }
    if mode == "exhaustive":
        return {
            "layers": n_layers,
            "p1_experts": 10**6,
            "p2_experts": 10**6,
            "paired": 8,
        }
    raise ValueError(f"Unsupported scan mode: {mode} (expected quick, deep, or exhaustive)")


def scan_target(
    target: str | Path,
    mode: str = "quick",
    dtype: str = "auto",
    rms_thresh: float = 1e-4,
    max_gb: float = 2.0,
    workers: int = 8,
    revision: str = "main",
    progress_cb: ProgressFn | None = None,
    shared_tracker: ByteTracker | None = None,
) -> dict[str, Any]:
    """
    Scan a Hugging Face repo ID, local safetensors directory/file, or local .gguf file.
    Returns a JSON-serializable forensic report dict.
    """
    t0 = time.time()
    target_str = str(target).strip()
    cap_bytes = shared_tracker.cap if shared_tracker is not None else gb_to_cap_bytes(max_gb)
    start_net_bytes = shared_tracker.get() if shared_tracker is not None else 0
    is_remote = _is_remote_repo(target_str)

    if not is_remote:
        p = Path(target_str)
        if p.is_file() and p.suffix.lower() == ".gguf":
            _emit(progress_cb, stage="gguf", message=f"Scanning GGUF blocks: {p.name}", pct=20)
            rep = _scan_gguf_target(p, t0, mode=mode, progress_cb=progress_cb, rms_thresh=rms_thresh)
            _emit(progress_cb, stage="done", message="GGUF scan complete", pct=100)
            return rep
        if p.is_dir():
            ggufs = sorted(p.glob("*.gguf"))
            sts = list(p.glob("*.safetensors"))
            if ggufs and not sts:
                _emit(progress_cb, stage="gguf", message=f"Scanning local GGUF dir: {p.name}", pct=20)
                rep = _scan_gguf_target(ggufs[0], t0, mode=mode, progress_cb=progress_cb, rms_thresh=rms_thresh)
                _emit(progress_cb, stage="done", message="GGUF scan complete", pct=100)
                return rep

    client: HFRangeClient | None = None
    local_root: Path | None = None
    local_hdr_cache: dict[str, tuple[int, dict[str, Any]]] = {}

    _emit(progress_cb, stage="index", message=f"Loading metadata index for {target_str}", pct=5)

    if is_remote:
        client = HFRangeClient(
            target_str,
            revision=revision,
            cap_bytes=cap_bytes,
            workers=workers,
            tracker=shared_tracker,
        )
        try:
            wm, cfg = client.fetch_index()
        except FileNotFoundError:
            # Auto-detect remote GGUF repos (single or split)
            files = client.list_repo_files(recursive=True)
            gguf_files = sorted(f for f in files if f.lower().endswith(".gguf"))
            if not gguf_files:
                raise
            groups = group_split_ggufs(gguf_files)
            # Prefer a single/first group (e.g. Q4_K_M or Q8_0 or smallest split group)
            def _group_rank(g: list[str]) -> tuple[int, int, int, str]:
                joined = " ".join(g).lower()
                # Strongly deprioritize auxiliary mtp/mmproj/imatrix GGUF files
                is_aux = 1 if any(tok in joined for tok in ("mmproj", "imatrix", "/mtp-", "mtp-")) else 0
                if "q4_k_xl" in joined or "q4_k_m" in joined:
                    return (is_aux, 0, len(g), joined)
                if "q8_0" in joined or "q8_k" in joined:
                    return (is_aux, 1, len(g), joined)
                if "q4_k" in joined or "iq4" in joined:
                    return (is_aux, 2, len(g), joined)
                if "bf16" in joined or "f16" in joined:
                    return (is_aux, 3, len(g), joined)
                return (is_aux, 4, len(g), joined)

            groups.sort(key=_group_rank)
            chosen_group = groups[0]
            _emit(progress_cb, stage="gguf", message=f"Parsing remote GGUF header(s): {len(chosen_group)} shard(s)", pct=10)
            headers = [parse_gguf_remote(client, fn) for fn in chosen_group]
            merged = merge_gguf_headers(headers)
            rep = _scan_gguf_with_sampling(
                merged,
                lambda sh, off, ln: client.http_get_range_prefix(sh, off, ln),
                target_str=target_str,
                source="hf_http_range",
                mode=mode,
                t0=t0,
                net_bytes_fn=client.tracker.get,
                cap_bytes=cap_bytes,
                progress_cb=progress_cb,
                rms_thresh=rms_thresh,
                start_net_bytes=start_net_bytes,
            )
            _emit(progress_cb, stage="done", message="Remote GGUF scan complete", pct=100, bytes_downloaded=max(0, client.tracker.get() - start_net_bytes))
            return rep
        source = "hf_http_range"
    else:
        local_root, wm, cfg = load_local_safetensors_index(target_str)
        source = "local_safetensors"

    plan = detect_model_plan(wm, cfg)
    all_layers = plan.layer_ids
    if not all_layers:
        raise ValueError(
            f"Could not locate MLP/MoE down_proj or w2 weight tensors in {target_str}. "
            f"Found {len(wm)} tensors in weight_map."
        )

    budget = _scan_mode_budget(mode, is_remote, len(all_layers))
    target_layers = _pick_even(all_layers, budget["layers"])
    _emit(
        progress_cb,
        stage="plan",
        message=f"Detected {plan.arch_family} ({plan.kind}), {len(all_layers)} layers; scanning {len(target_layers)}",
        pct=10,
        arch=plan.arch_family,
        kind=plan.kind,
        layers_total=len(all_layers),
    )

    def ensure_shard_headers(shards: list[str]) -> dict[str, tuple[int, dict[str, Any]]]:
        if is_remote:
            assert client is not None
            return client.ensure_headers(shards)
        assert local_root is not None
        for sh in sorted(set(shards)):
            full = str(resolve_shard_path(local_root, sh))
            if full not in local_hdr_cache:
                local_hdr_cache[full] = parse_safetensors_header(full)
        return {sh: local_hdr_cache[str(resolve_shard_path(local_root, sh))] for sh in set(shards)}

    def fetch_raw_and_info(
        key: str,
        hdrs: dict[str, tuple[int, dict[str, Any]]],
        reserved: bool = False,
    ) -> tuple[bytes, str, tuple[int, ...]]:
        sh = wm[key]
        ds, meta = hdrs[sh]
        info = meta[key]
        if is_remote:
            assert client is not None
            raw = client.fetch_tensor_raw(sh, info, reserved=reserved)
        else:
            assert local_root is not None
            s0, s1 = info["data_offsets"]
            raw = read_tensor_slice_raw(resolve_shard_path(local_root, sh), ds, s0, s1)
        return raw, info["dtype"], tuple(int(s) for s in info["shape"])

    def fetch_slice_raw(
        key: str,
        hdrs: dict[str, tuple[int, dict[str, Any]]],
        rel_start: int,
        rel_end: int,
        reserved: bool = False,
    ) -> tuple[bytes, str, tuple[int, ...]]:
        sh = wm[key]
        ds, meta = hdrs[sh]
        info = meta[key]
        if is_remote:
            assert client is not None
            raw = client.fetch_tensor_slice_raw(sh, info, rel_start, rel_end, reserved=reserved)
        else:
            assert local_root is not None
            s0, _ = info["data_offsets"]
            raw = read_tensor_slice_raw(resolve_shard_path(local_root, sh), ds, s0 + rel_start, s0 + rel_end)
        return raw, info["dtype"], tuple(int(s) for s in info["shape"])

    def analyze_item_2d(
        key: str,
        hdrs: dict[str, tuple[int, dict[str, Any]]],
        default_out_axis: int = 0,
        fetch_scale: bool = True,
        max_sample_bytes: int | None = None,
        prepaid: bool = False,
    ) -> dict[str, Any]:
        sh = wm[key]
        _, meta = hdrs[sh]
        info = meta[key]
        st_dtype = info["dtype"]
        shape = tuple(int(s) for s in info["shape"])
        s0, s1 = info["data_offsets"]
        total_b = s1 - s0

        eff_dt = st_dtype if dtype == "auto" else dtype.upper()
        if eff_dt == "MXFP4" or eff_dt == "NVFP4":
            eff_dt = st_dtype if st_dtype in ("U8", "I8") else "U8"
        elif eff_dt == "FP8":
            eff_dt = st_dtype if st_dtype in ("F8_E4M3", "F8_E5M2") else "F8_E4M3"

        # Fast row-slice sampling when a single 2D matrix exceeds the per-tensor remote quick cap
        row_sliced = False
        sc_raw = sc_dt = sc_shape = None
        if (
            max_sample_bytes is not None
            and len(shape) == 2
            and total_b > max_sample_bytes
            and shape[0] >= 16
        ):
            row_bytes = total_b // shape[0]
            if row_bytes > 0 and row_bytes <= max_sample_bytes:
                n_rows = max(1, min(shape[0], max_sample_bytes // row_bytes))
                raw, _, _ = fetch_slice_raw(key, hdrs, 0, n_rows * row_bytes, reserved=prepaid)
                shape = (n_rows, shape[1])
                row_sliced = True
            else:
                raw, st_dtype, shape = fetch_raw_and_info(key, hdrs, reserved=prepaid)
        else:
            raw, st_dtype, shape = fetch_raw_and_info(key, hdrs, reserved=prepaid)

        eff_cols = shape[1] * 2 if eff_dt in ("U8", "I8") else shape[1]
        if row_sliced:
            # Complete rows are preserved; preserve the caller's neuron axis:
            # down_proj columns (0) remain columns, up_proj rows (1) remain sampled neuron rows.
            out_axis = default_out_axis
        else:
            out_axis = _resolve_out_axis((shape[0], eff_cols), plan.hidden_size, default_axis=default_out_axis)

        if fetch_scale and eff_dt in ("U8", "I8", "F8_E4M3", "F8_E5M2") and not row_sliced:
            skey = find_scale_key(wm, key)
            if skey:
                try:
                    s_hdrs = ensure_shard_headers([wm[skey]])
                    sc_raw, sc_dt, sc_shape = fetch_raw_and_info(skey, s_hdrs, reserved=False)
                except BudgetExceededError:
                    sc_raw = sc_dt = sc_shape = None

        rec = analyze_tensor(
            raw,
            eff_dt,
            shape,
            out_axis=out_axis,
            scale_raw=sc_raw,
            scale_dtype=sc_dt,
            scale_shape=sc_shape,
            rms_thresh=rms_thresh,
            keep_masks=True,
        )
        if row_sliced:
            rec["row_sliced"] = True
            rec["sampled_rows"] = int(shape[0])
        return rec

    all_recs: list[dict[str, Any]] = []
    recs_by_layer: dict[int, dict[int, dict[str, Any]]] = {L: {} for L in target_layers}
    total_experts_by_layer: dict[int, int] = {}
    escalated_layers: list[int] = []
    paired_checks: list[dict[str, Any]] = []
    layer_alive_widths: list[dict[str, Any]] = []
    hit_budget = False

    quick_remote_tensor_cap = _QUICK_REMOTE_TENSOR_CAP_BYTES if (is_remote and mode == "quick") else None

    if plan.kind == "moe_2d":
        p1_plan: list[tuple[int, int, str]] = []
        needed_shards: list[str] = []
        for L in target_layers:
            exps = sorted(plan.routed_down[L])
            total_experts_by_layer[L] = len(exps)
            chosen = _pick_even(exps, budget["p1_experts"])
            for E in chosen:
                k = plan.routed_down[L][E]
                p1_plan.append((L, E, k))
                needed_shards.append(wm[k])
                sk = find_scale_key(wm, k)
                if sk:
                    needed_shards.append(wm[sk])

        hdrs = ensure_shard_headers(needed_shards)
        _emit(progress_cb, stage="phase1", message=f"Scanning {len(p1_plan)} expert matrices (Phase 1)", pct=20)

        done = 0
        with ThreadPoolExecutor(max_workers=max(1, workers)) as ex:
            futs = {}
            for L, E, k in p1_plan:
                res_sz = 0
                if is_remote and client is not None:
                    sh = wm[k]
                    info = hdrs[sh][1][k]
                    sz = info["data_offsets"][1] - info["data_offsets"][0]
                    res_sz = min(sz, quick_remote_tensor_cap) if quick_remote_tensor_cap else sz
                    if not client.tracker.reserve(res_sz):
                        hit_budget = True
                        continue
                futs[
                    ex.submit(analyze_item_2d, k, hdrs, 0, True, quick_remote_tensor_cap, is_remote)
                ] = (L, E, res_sz)
            for fut in as_completed(futs):
                L, E, res_sz = futs[fut]
                if is_remote and client is not None and res_sz:
                    client.tracker.release(res_sz)
                try:
                    rec = fut.result()
                except BudgetExceededError:
                    hit_budget = True
                    continue
                recs_by_layer[L][E] = rec
                done += 1
                if done % max(1, len(futs) // 8) == 0 or done == len(futs):
                    _emit(
                        progress_cb,
                        stage="phase1",
                        message=f"Phase 1: {done}/{len(futs)} tensors",
                        pct=20 + int(45 * done / max(1, len(futs))),
                        bytes_downloaded=client.tracker.get() if client else 0,
                    )

        # Phase 2 escalation for deep mode
        if mode == "deep":
            p2_plan: list[tuple[int, int, str]] = []
            est_extra = 0
            for L in target_layers:
                lrecs = list(recs_by_layer[L].values())
                if not lrecs:
                    continue
                ls = summarize_records(lrecs)
                hot = (
                    ls["dead_neuron_pct"] > 0.1
                    or ls["effective_dead_neuron_pct"] > 0.1
                    or (ls.get("near_zero", {}).get("rms_lt_thresh_pct", 0.0) > 0.5)
                )
                if not hot:
                    continue
                escalated_layers.append(L)
                exps = sorted(plan.routed_down[L])
                already = set(recs_by_layer[L].keys())
                eb = lrecs[0]["total_bytes"]
                for E in _pick_even(exps, budget["p2_experts"]):
                    if E in already:
                        continue
                    if is_remote and client is not None and (client.tracker.get() + est_extra + eb > cap_bytes):
                        break
                    p2_plan.append((L, E, plan.routed_down[L][E]))
                    est_extra += eb

            if p2_plan:
                _emit(
                    progress_cb,
                    stage="phase2",
                    message=f"Escalating {len(escalated_layers)} hot layers (+{len(p2_plan)} tensors)",
                    pct=70,
                )
                s2 = [wm[k] for _, _, k in p2_plan]
                for _, _, k in p2_plan:
                    sk = find_scale_key(wm, k)
                    if sk:
                        s2.append(wm[sk])
                hdrs.update(ensure_shard_headers(s2))
                with ThreadPoolExecutor(max_workers=max(1, workers)) as ex:
                    futs = {
                        ex.submit(analyze_item_2d, k, hdrs, 0, True, None, False): (L, E)
                        for L, E, k in p2_plan
                    }
                    for fut in as_completed(futs):
                        L, E = futs[fut]
                        try:
                            recs_by_layer[L][E] = fut.result()
                        except BudgetExceededError:
                            continue

        # Paired up_proj spot-checks
        if budget["paired"] > 0 and plan.routed_up:
            pairs: list[tuple[int, int, str]] = []
            cand_layers = [L for L in target_layers if recs_by_layer[L]]
            if cand_layers:
                pick_l = list(dict.fromkeys([cand_layers[0], cand_layers[len(cand_layers) // 2], cand_layers[-1]]))
                # Include peak dead/near-zero layer
                peak_l = max(
                    cand_layers,
                    key=lambda L: (
                        summarize_records(list(recs_by_layer[L].values()))["dead_neuron_pct"],
                        summarize_records(list(recs_by_layer[L].values())).get("near_zero", {}).get("rms_lt_thresh_pct", 0.0),
                    ),
                )
                if peak_l not in pick_l:
                    pick_l.append(peak_l)
                for L in pick_l:
                    for E in sorted(recs_by_layer[L].keys()):
                        if (L, E) in plan.routed_up and len(pairs) < budget["paired"]:
                            pairs.append((L, E, plan.routed_up[(L, E)]))
                            break
            if pairs:
                hdrs.update(ensure_shard_headers([wm[k] for _, _, k in pairs]))
                with ThreadPoolExecutor(max_workers=max(1, workers)) as ex:
                    futs = {
                        ex.submit(analyze_item_2d, k, hdrs, 1, True, quick_remote_tensor_cap, False): (L, E)
                        for L, E, k in pairs
                    }
                    for fut in as_completed(futs):
                        L, E = futs[fut]
                        try:
                            up_rec = fut.result()
                        except BudgetExceededError:
                            continue
                        dn_rec = recs_by_layer[L][E]
                        up_dead = np.asarray(up_rec["dead_mask"], dtype=bool)
                        dn_dead = np.asarray(dn_rec["dead_mask"], dtype=bool)
                        up_sliced = bool(up_rec.get("row_sliced"))
                        compared_over = "full"
                        both_exact: int | None = None
                        if up_dead.size == dn_dead.size:
                            both_exact = int(np.count_nonzero(up_dead & dn_dead))
                        elif up_sliced and up_dead.size < dn_dead.size:
                            both_exact = int(np.count_nonzero(up_dead & dn_dead[: up_dead.size]))
                            compared_over = "sampled_prefix_rows"
                        both_near: int | None = None
                        if "near_stats" in up_rec and "near_stats" in dn_rec:
                            up_near = np.asarray(up_rec["near_stats"]["near_thresh_mask"], dtype=bool)
                            dn_near = np.asarray(dn_rec["near_stats"]["near_thresh_mask"], dtype=bool)
                            if up_near.size == dn_near.size:
                                both_near = int(np.count_nonzero(up_near & dn_near))
                            elif up_sliced and up_near.size < dn_near.size:
                                both_near = int(np.count_nonzero(up_near & dn_near[: up_near.size]))
                        paired_checks.append(
                            {
                                "layer": L,
                                "expert": E,
                                "neurons": dn_rec["neurons"],
                                "down_exact_dead": dn_rec["dead_neurons"],
                                "up_exact_dead": up_rec["dead_neurons"],
                                "up_row_sliced": up_sliced,
                                "pair_compared_over": compared_over,
                                "both_exact_dead": both_exact,
                                "down_near_thresh": dn_rec["near_stats"]["rms_lt_thresh"] if "near_stats" in dn_rec else None,
                                "up_near_thresh": up_rec["near_stats"]["rms_lt_thresh"] if "near_stats" in up_rec else None,
                                "both_near_thresh": both_near,
                            }
                        )
                paired_checks.sort(key=lambda x: (x["layer"], x["expert"]))

    elif plan.kind == "moe_3d":
        needed_shards = [wm[plan.fused_down[L]] for L in target_layers]
        hdrs = ensure_shard_headers(needed_shards)
        for idx_l, L in enumerate(target_layers):
            k = plan.fused_down[L]
            sh = wm[k]
            info = hdrs[sh][1][k]
            shape = info["shape"]
            st_dtype = info["dtype"]
            if len(shape) != 3:
                continue
            E_tot = int(shape[0])
            total_experts_by_layer[L] = E_tot
            sub_shape = (int(shape[1]), int(shape[2]))
            bpe = bytes_per_element(st_dtype)
            eb = int(round(sub_shape[0] * sub_shape[1] * (2 if st_dtype in ("U8", "I8") else 1) * bpe))
            # Exact per-expert byte size from tensor offset
            total_b = info["data_offsets"][1] - info["data_offsets"][0]
            eb = total_b // E_tot
            chosen_e = _pick_even(list(range(E_tot)), budget["p1_experts"])
            for E in chosen_e:
                if is_remote and client is not None and not client.tracker.can_fit(eb):
                    hit_budget = True
                    break
                try:
                    raw, _, _ = fetch_slice_raw(k, hdrs, E * eb, (E + 1) * eb)
                except BudgetExceededError:
                    hit_budget = True
                    break
                eff_cols = sub_shape[1] * 2 if st_dtype in ("U8", "I8") else sub_shape[1]
                out_axis = _resolve_out_axis((sub_shape[0], eff_cols), plan.hidden_size, default_axis=0)
                recs_by_layer[L][E] = analyze_tensor(
                    raw, st_dtype, sub_shape, out_axis=out_axis, rms_thresh=rms_thresh, keep_masks=True
                )
            _emit(
                progress_cb,
                stage="phase1",
                message=f"Scanned layer {L} ({len(recs_by_layer[L])}/{E_tot} experts)",
                pct=15 + int(70 * (idx_l + 1) / max(1, len(target_layers))),
            )

    elif plan.kind == "trellis":
        needed_shards: list[str] = []
        t_items: list[tuple[int, int, str]] = []
        for L in target_layers:
            exps = sorted(plan.trellis_down[L])
            total_experts_by_layer[L] = len(exps)
            chosen_e = _pick_even(exps, budget["p1_experts"])
            for E in chosen_e:
                prefix = plan.trellis_down[L][E]
                t_items.append((L, E, prefix))
                for suf in (".trellis", ".svh", ".suh", ".trellis_scale", ".scale"):
                    k_cand = prefix + suf
                    if k_cand in wm:
                        needed_shards.append(wm[k_cand])
        hdrs = ensure_shard_headers(needed_shards)
        for idx_i, (L, E, prefix) in enumerate(t_items):
            tkey = prefix + ".trellis"
            svh_key = (prefix + ".svh") if (prefix + ".svh") in wm else None
            suh_key = (prefix + ".suh") if (prefix + ".suh") in wm else None
            sc_key = None
            for sc_suf in (".trellis_scale", ".scale"):
                if (prefix + sc_suf) in wm:
                    sc_key = prefix + sc_suf
                    break

            item_keys = [k for k in (tkey, svh_key, suh_key, sc_key) if k is not None]
            total_item_sz = 0
            for ik in item_keys:
                iinfo = hdrs[wm[ik]][1][ik]
                total_item_sz += iinfo["data_offsets"][1] - iinfo["data_offsets"][0]
            if is_remote and client is not None and not client.tracker.can_fit(total_item_sz):
                hit_budget = True
                continue

            try:
                t_raw, t_dt, t_shape = fetch_raw_and_info(tkey, hdrs)
                svh_raw = svh_dt = None
                suh_raw = suh_dt = None
                sc_raw = sc_dt = None
                if svh_key is not None:
                    svh_raw, svh_dt, _ = fetch_raw_and_info(svh_key, hdrs)
                if suh_key is not None:
                    suh_raw, suh_dt, _ = fetch_raw_and_info(suh_key, hdrs)
                if sc_key is not None:
                    sc_raw, sc_dt, _ = fetch_raw_and_info(sc_key, hdrs)
            except BudgetExceededError:
                hit_budget = True
                continue
            recs_by_layer[L][E] = analyze_trellis_tensor(
                t_raw,
                t_dt,
                t_shape,
                svh_raw=svh_raw,
                svh_dtype=svh_dt,
                suh_raw=suh_raw,
                suh_dtype=suh_dt,
                scale_raw=sc_raw,
                scale_dtype=sc_dt,
                rms_thresh=rms_thresh,
            )
            _emit(
                progress_cb,
                stage="phase1",
                message=f"Trellis ({plan.quant_format}) {idx_i + 1}/{len(t_items)}",
                pct=20 + int(65 * (idx_i + 1) / max(1, len(t_items))),
            )

    elif plan.kind == "dense":
        needed_shards = []
        for L in target_layers:
            k = plan.dense_down[L]
            needed_shards.append(wm[k])
            sk = find_scale_key(wm, k)
            if sk:
                needed_shards.append(wm[sk])
        hdrs = ensure_shard_headers(needed_shards)
        with ThreadPoolExecutor(max_workers=max(1, workers)) as ex:
            futs = {}
            for L in target_layers:
                total_experts_by_layer[L] = 1
                k = plan.dense_down[L]
                res_sz = 0
                if is_remote and client is not None:
                    info = hdrs[wm[k]][1][k]
                    sz = info["data_offsets"][1] - info["data_offsets"][0]
                    res_sz = min(sz, quick_remote_tensor_cap) if quick_remote_tensor_cap else sz
                    if not client.tracker.reserve(res_sz):
                        hit_budget = True
                        continue
                futs[
                    ex.submit(analyze_item_2d, k, hdrs, 0, True, quick_remote_tensor_cap, is_remote)
                ] = (L, res_sz)
            done = 0
            for fut in as_completed(futs):
                L, res_sz = futs[fut]
                if is_remote and client is not None and res_sz:
                    client.tracker.release(res_sz)
                try:
                    recs_by_layer[L][0] = fut.result()
                except BudgetExceededError:
                    hit_budget = True
                    continue
                done += 1
                _emit(
                    progress_cb,
                    stage="phase1",
                    message=f"Dense layer {done}/{len(futs)}",
                    pct=20 + int(65 * done / max(1, len(futs))),
                )

    # Assemble per-layer stats and savings breakdown
    per_layer: list[dict[str, Any]] = []
    for L in target_layers:
        lrecs = [recs_by_layer[L][E] for E in sorted(recs_by_layer[L])]
        if not lrecs:
            continue
        all_recs.extend(lrecs)
        ls = summarize_records(lrecs)
        n_e_tot = total_experts_by_layer.get(L, len(lrecs))
        eb = lrecs[0]["total_bytes"]
        est_layer_bytes = eb * n_e_tot
        est_layer_gib = est_layer_bytes / (1024 ** 3)
        measurable = ls["dead_neurons"] is not None
        est_dead_gib = est_layer_gib * (ls["dead_neuron_pct"] / 100.0) if measurable else None
        alive_widths = [r["neurons"] - r["effective_dead_neurons"] for r in lrecs] if measurable else []
        bpe = 0.5 if lrecs[0]["dtype"].startswith("TRELLIS_") else bytes_per_element(lrecs[0]["dtype"])
        out_axis = lrecs[0]["out_axis"]
        bpn = lrecs[0]["eff_shape"][out_axis] * bpe
        layer_alive_widths.append(
            {
                "layer": L,
                "total_width": lrecs[0]["neurons"],
                "alive_widths": alive_widths,
                "bytes_per_neuron": bpn,
                "total_experts": n_e_tot,
            }
        )
        dead_pcts = (
            [100.0 * r["dead_neurons"] / r["neurons"] if r["neurons"] else 0.0 for r in lrecs] if measurable else []
        )
        entry: dict[str, Any] = {
            "layer": L,
            "dtype": lrecs[0]["dtype"],
            "raw_shape": lrecs[0]["raw_shape"],
            "eff_shape": lrecs[0]["eff_shape"],
            "sampled_experts": len(lrecs),
            "total_experts": n_e_tot,
            "escalated": L in escalated_layers,
            "zero_elem_pct": round(ls["zero_elem_pct"], 6),
            "pos_zero": ls["pos_zero_elems"],
            "neg_zero": ls["neg_zero_elems"],
            "dead_neurons": ls["dead_neurons"],
            "neurons": ls["neurons"],
            "dead_neuron_pct": round(ls["dead_neuron_pct"], 6) if measurable else None,
            "effective_dead_neurons": ls["effective_dead_neurons"],
            "effective_dead_neuron_pct": round(ls["effective_dead_neuron_pct"], 6) if measurable else None,
            "dead_blocks32": ls["dead_blocks32"],
            "est_layer_gib": round(est_layer_gib, 4),
            "est_dead_gib": round(est_dead_gib, 4) if measurable else None,
            "min_alive": int(min(alive_widths)) if measurable else None,
            "max_alive": int(max(alive_widths)) if measurable else None,
            "mean_alive": round(float(np.mean(alive_widths)), 1) if measurable else None,
            "expert_dead_pct_range": [round(min(dead_pcts), 2), round(max(dead_pcts), 2)] if measurable else None,
            "expert_dead_pcts": [round(x, 3) for x in dead_pcts],
            "row_sliced_tensors": sum(1 for r in lrecs if r.get("row_sliced")),
        }
        if "trellis_stats" in lrecs[0]:
            entry["trellis_stats"] = lrecs[0]["trellis_stats"]
        if "near_zero" in ls:
            entry["near_zero"] = ls["near_zero"]
        if "scale_stats" in ls:
            entry["scale_stats"] = ls["scale_stats"]
        per_layer.append(entry)

    if not per_layer and hit_budget:
        raise BudgetExceededError(cap_bytes)

    summary = summarize_records(all_recs)
    unbiased = compute_layer_weighted_summary(per_layer)
    # Report down_proj/w2 bytes scaled to full model (total experts x total layers)
    savings = compute_savings_breakdown(
        layer_alive_widths,
        bytes_per_neuron_factor=1.0,
        layers_total=len(all_layers),
    )
    dead_measurable = summary["dead_neurons"] is not None
    if not dead_measurable:
        # Without dead counts there is nothing to estimate: "0 GiB" would be a false statement.
        savings = {
            key: (None if key.endswith(("_bytes", "_gib", "_pct")) else value) for key, value in savings.items()
        }
        savings["scope"] = "not_measurable"

    detected_format = plan.quant_format
    primary_dtype = all_recs[0]["dtype"] if all_recs else "unknown"
    scale_dt = next((r["scale_stats"]["scale_dtype"] for r in all_recs if "scale_stats" in r), None)
    weight_dtype = primary_dtype
    if primary_dtype in ("U8", "I8"):
        if scale_dt in ("F8_E4M3", "F8_E5M2"):
            weight_dtype = f"NVFP4 ({primary_dtype}+{scale_dt})"
            if detected_format == "safetensors":
                detected_format = "nvfp4"
        elif scale_dt in ("U8", "I8", "F8_E8M0"):
            weight_dtype = f"MXFP4 ({primary_dtype}+UE8M0)"
            if detected_format == "safetensors":
                detected_format = "mxfp4"
        else:
            weight_dtype = f"FP4 ({primary_dtype})"
    elif primary_dtype in ("F8_E4M3", "F8_E5M2"):
        if scale_dt in ("U8", "I8", "F8_E8M0"):
            weight_dtype = f"MXFP8 ({primary_dtype}+UE8M0)"
            if detected_format == "safetensors":
                detected_format = "mxfp8"
        elif detected_format == "safetensors":
            detected_format = "fp8"

    is_exhaustive = (
        mode == "exhaustive"
        and len(per_layer) == len(all_layers)
        and all(x["sampled_experts"] == x["total_experts"] for x in per_layer)
    )
    coverage = "exhaustive" if is_exhaustive else "sampled"

    row_sliced_total = sum(1 for r in all_recs if r.get("row_sliced"))
    headline_dead = unbiased["effective_dead_neuron_pct"]
    sampling = describe_sampling(
        per_layer, len(all_layers), headline_dead, partly_read=row_sliced_total
    )
    catches = _build_honest_catches(
        plan, summary, unbiased, savings, paired_checks, mode, row_sliced_tensors=row_sliced_total
    )
    if not sampling["complete"]:
        catches.insert(0, sampling_note(sampling, headline_dead))
    net_bytes = max(0, client.tracker.get() - start_net_bytes) if client else 0

    _emit(progress_cb, stage="done", message="Scan complete", pct=100, bytes_downloaded=net_bytes)

    return {
        "schema_version": "weight-xray/v0.2",
        "tool_version": __version__,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "target": target_str,
        "source": source,
        "format": detected_format,
        "weight_dtype": weight_dtype,
        "mode": mode,
        "coverage": coverage,
        "arch_family": plan.arch_family,
        "kind": plan.kind,
        "activation": plan.activation,
        "hidden_size": plan.hidden_size,
        "intermediate_size": plan.intermediate_size,
        "layers_total": len(all_layers),
        "layers_scanned": len(per_layer),
        "row_sliced_tensors": row_sliced_total,
        "partial_row_sampling": bool(row_sliced_total),
        "escalated_layers": escalated_layers,
        "rms_thresh": rms_thresh,
        "dead_neurons_measurable": dead_measurable,
        "sampling": sampling,
        "network_bytes_downloaded": net_bytes,
        "network_mb_downloaded": round(net_bytes / 1e6, 2),
        "elapsed_sec": round(time.time() - t0, 3),
        "summary": summary,
        "unbiased": unbiased,
        "savings": savings,
        "per_layer": per_layer,
        "paired_up_proj_checks": paired_checks,
        "honest_catches": catches,
    }
