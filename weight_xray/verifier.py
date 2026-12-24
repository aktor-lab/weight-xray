"""
Deterministic forward-pass parity and structural compatibility verifier
for pruned Dense/MoE models.

Tests pruned vs original blocks on both:
  1. RMSNorm Gaussian inputs
  2. RMSNorm heavy-tailed sparse Laplace inputs

Also verifies checkpoint structure (`verify_checkpoint_structure`):
  - model.safetensors.index.json completeness across all shard files (zero missing or orphaned keys)
  - config.json intermediate_size / moe_intermediate_size parity against actual tensor shapes
    (both separate gate_proj/up_proj/down_proj and fused gate_up_proj)

Optionally runs full-model CausalLM logit parity on CPU when `--full-logits` is passed
and optional `torch` + `transformers` are importable.

Pass gate (exact BF16/FP16/FP32 pruning): cos >= 0.999999 and rel_l2 <= 1e-5.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from .arch import detect_model_plan, find_scale_key
from .formats import raw_to_f32
from .safetensors_io import (
    load_local_safetensors_index,
    parse_safetensors_header,
    read_tensor_raw,
    resolve_shard_path,
)


def _rms_norm(x: np.ndarray, eps: float = 1e-5) -> np.ndarray:
    denom = np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + eps)
    return x / denom


def _relu2(x: np.ndarray) -> np.ndarray:
    r = np.maximum(0.0, x)
    return r * r


def _silu(x: np.ndarray) -> np.ndarray:
    return x / (1.0 + np.exp(-np.clip(x, -40.0, 40.0)))


def _log_softmax(x: np.ndarray) -> np.ndarray:
    m = np.max(x, axis=-1, keepdims=True)
    shifted = x - m
    return shifted - np.log(np.sum(np.exp(shifted), axis=-1, keepdims=True))


def _error_metrics(ref: np.ndarray, cand: np.ndarray, proj_head: np.ndarray) -> dict[str, float]:
    ref64 = ref.astype(np.float64)
    cand64 = cand.astype(np.float64)
    diff = cand64 - ref64
    max_abs = float(np.max(np.abs(diff)))
    ref_norm = max(float(np.linalg.norm(ref64)), 1e-12)
    rel_l2 = float(np.linalg.norm(diff) / ref_norm)
    r_flat = ref64.reshape(-1)
    c_flat = cand64.reshape(-1)
    r_norm = float(np.linalg.norm(r_flat))
    c_norm = float(np.linalg.norm(c_flat))
    if r_norm == 0.0 and c_norm == 0.0:
        cos = 1.0
    else:
        denom = max(r_norm * c_norm, 1e-24)
        cos = float(np.dot(r_flat, c_flat) / denom)

    l_ref = ref @ proj_head
    l_cand = cand @ proj_head
    log_p = _log_softmax(l_ref)
    log_q = _log_softmax(l_cand)
    p = np.exp(log_p)
    kl = float(np.mean(np.sum(p * (log_p - log_q), axis=-1)))
    return {
        "max_abs_err": max_abs,
        "rel_l2": rel_l2,
        "cosine_sim": cos,
        "projected_kl_proxy": kl,
    }


def _block_forward(
    x: np.ndarray,
    down_f32: np.ndarray,
    up_f32: np.ndarray | None,
    gate_f32: np.ndarray | None,
    act_name: str,
) -> np.ndarray:
    if up_f32 is not None:
        h = x @ up_f32.T
        if gate_f32 is not None:
            g = x @ gate_f32.T
            h = _silu(g) * h
        else:
            h = _relu2(h) if "relu" in act_name.lower() else _silu(h)
    else:
        # Fallback if only down_proj is present: random positive hidden probe
        h = np.ones((x.shape[0], down_f32.shape[1]), dtype=np.float32)
    return h @ down_f32.T


def _split_gate_up_f32(gu_f32: np.ndarray, key: str) -> tuple[np.ndarray, np.ndarray]:
    if gu_f32.ndim != 2 or (gu_f32.shape[0] % 2) != 0:
        raise ValueError(f"Fused gate_up_proj '{key}' expected 2D even intermediate dim, got {list(gu_f32.shape)}")
    half = gu_f32.shape[0] // 2
    return gu_f32[:half, :], gu_f32[half:, :]


def _logical_down_width(info: dict[str, Any], hidden_size: int | None) -> int:
    shape = [int(s) for s in info["shape"]]
    dt = str(info["dtype"])
    mult = 2 if dt in ("U8", "I8") else 1
    if len(shape) == 2:
        eff_rows = shape[0]
        eff_cols = shape[1] * mult
        out_axis = 0 if (hidden_size is None or eff_rows == hidden_size) else 1
        return eff_cols if out_axis == 0 else eff_rows
    if len(shape) == 3:
        eff_d1 = shape[1]
        eff_d2 = shape[2] * mult
        out_axis = 0 if (hidden_size is None or eff_d1 == hidden_size) else 1
        return eff_d2 if out_axis == 0 else eff_d1
    raise ValueError(f"Unexpected down_proj rank {len(shape)}: {shape}")


def verify_checkpoint_structure(pruned_dir: str | Path) -> dict[str, Any]:
    """
    Verify structural compatibility of a pruned safetensors checkpoint:
      1. model.safetensors.index.json lists every tensor across all shard files
         with zero missing keys, zero orphaned keys, zero orphaned shards, and
         accurate metadata.total_size.
      2. For uniform checkpoints, config.json intermediate_size / moe_intermediate_size
         (and shared_expert_intermediate_size if present) matches actual MLP tensor
         shapes across every shard and layer (both standard and fused gate_up_proj).
      3. For per-layer checkpoints, actual layer shapes match weight_xray_per_layer_manifest.json.
      4. For ragged checkpoints, packed ragged tensor lengths match manifest offsets.
    """
    prun_root = Path(pruned_dir)
    if prun_root.is_file():
        prun_root = prun_root.parent

    errors: list[str] = []
    missing_keys: list[str] = []
    orphaned_keys: list[str] = []
    orphaned_shards: list[str] = []
    shape_mismatches: list[str] = []

    ragged_mf_path = prun_root / "weight_xray_ragged_manifest.json"
    per_layer_mf_path = prun_root / "weight_xray_per_layer_manifest.json"
    if ragged_mf_path.exists():
        layout = "ragged"
    elif per_layer_mf_path.exists():
        layout = "per-layer"
    else:
        layout = "uniform"

    idx_path = prun_root / "model.safetensors.index.json"
    weight_map: dict[str, str] = {}
    meta_total: int | None = None
    if idx_path.exists():
        try:
            idx_data = json.loads(idx_path.read_text(encoding="utf-8"))
            weight_map = dict(idx_data.get("weight_map") or {})
            if not weight_map:
                errors.append("model.safetensors.index.json has an empty weight_map")
            meta = idx_data.get("metadata") or {}
            if "total_size" in meta and meta["total_size"] is not None:
                meta_total = int(meta["total_size"])
        except Exception as exc:
            errors.append(f"Invalid model.safetensors.index.json: {exc}")
    else:
        errors.append("Missing model.safetensors.index.json")

    disk_shards = sorted(f.name for f in prun_root.glob("*.safetensors") if f.is_file())
    referenced_shards = sorted(set(weight_map.values()))
    all_shards = sorted(set(disk_shards) | set(referenced_shards))

    if weight_map:
        for sh in disk_shards:
            if sh not in referenced_shards:
                orphaned_shards.append(sh)
                errors.append(f"Orphaned shard not referenced in index: {sh}")

    shard_headers: dict[str, dict[str, Any]] = {}
    tensor_infos: dict[str, dict[str, Any]] = {}
    actual_tensor_bytes = 0
    total_shard_tensors = 0

    for sh in all_shards:
        try:
            sh_path = resolve_shard_path(prun_root, sh)
        except ValueError as exc:
            errors.append(str(exc))
            continue
        if not sh_path.is_file():
            errors.append(f"Missing shard file referenced in index: {sh}")
            continue
        try:
            _, meta = parse_safetensors_header(sh_path)
        except Exception as exc:
            errors.append(f"Failed to parse shard header {sh}: {exc}")
            continue
        shard_headers[sh] = meta
        for k, info in meta.items():
            if k == "__metadata__" or not isinstance(info, dict):
                continue
            total_shard_tensors += 1
            s0, s1 = int(info["data_offsets"][0]), int(info["data_offsets"][1])
            actual_tensor_bytes += s1 - s0
            tensor_infos[k] = info
            if weight_map:
                if k not in weight_map:
                    orphaned_keys.append(f"{sh}:{k}")
                    errors.append(f"Orphaned tensor key '{k}' in shard '{sh}' not listed in index")
                elif weight_map[k] != sh:
                    orphaned_keys.append(f"{sh}:{k}")
                    errors.append(
                        f"Tensor key '{k}' found in shard '{sh}' but index maps it to '{weight_map[k]}'"
                    )

    for k, sh in sorted(weight_map.items()):
        hdr = shard_headers.get(sh)
        if hdr is None or k not in hdr:
            missing_keys.append(f"{sh}:{k}")
            errors.append(f"Index key '{k}' missing from shard '{sh}'")

    if meta_total is not None and meta_total != actual_tensor_bytes:
        errors.append(
            f"Index metadata.total_size ({meta_total}) does not match actual shard tensor bytes ({actual_tensor_bytes})"
        )

    cfg: dict[str, Any] = {}
    cfg_path = prun_root / "config.json"
    if cfg_path.exists():
        try:
            cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        except Exception as exc:
            errors.append(f"Invalid config.json: {exc}")
    elif layout == "uniform":
        errors.append("Missing config.json for uniform checkpoint")

    expected_w: int | None = None
    config_width_checked = False

    def _check_mlp_group_width(
        label: str,
        target_w: int,
        hidden_size: int | None,
        dk: str | None,
        uk: str | None,
        gk: str | None,
        guk: str | None,
    ) -> None:
        if dk is not None and dk in tensor_infos:
            dw = _logical_down_width(tensor_infos[dk], hidden_size)
            if dw != target_w:
                msg = f"{label} down_proj '{dk}' intermediate width {dw} != expected {target_w}"
                shape_mismatches.append(msg)
                errors.append(msg)
        if uk is not None and uk in tensor_infos:
            uw = int(tensor_infos[uk]["shape"][-2])
            if uw != target_w:
                msg = f"{label} up_proj '{uk}' intermediate width {uw} != expected {target_w}"
                shape_mismatches.append(msg)
                errors.append(msg)
        if gk is not None and gk in tensor_infos:
            gw = int(tensor_infos[gk]["shape"][-2])
            if gw != target_w:
                msg = f"{label} gate_proj '{gk}' intermediate width {gw} != expected {target_w}"
                shape_mismatches.append(msg)
                errors.append(msg)
        if guk is not None and guk in tensor_infos:
            guw = int(tensor_infos[guk]["shape"][-2])
            if guw != 2 * target_w:
                msg = f"{label} gate_up_proj '{guk}' intermediate width {guw} != expected 2 * {target_w} ({2 * target_w})"
                shape_mismatches.append(msg)
                errors.append(msg)

    if weight_map and not missing_keys:
        plan = detect_model_plan(weight_map, cfg)
        lc = cfg.get("llm_config") or cfg.get("text_config") or cfg

        if layout == "uniform" and plan.kind in ("dense", "moe_2d", "moe_3d"):
            if plan.kind in ("moe_2d", "moe_3d"):
                raw_exp = lc.get("moe_intermediate_size")
                if raw_exp is None:
                    raw_exp = lc.get("intermediate_size")
            else:
                raw_exp = lc.get("intermediate_size")

            if raw_exp is None:
                errors.append("config.json is missing intermediate_size / moe_intermediate_size")
            else:
                expected_w = int(raw_exp)
                config_width_checked = True
                if plan.kind == "dense":
                    for L in plan.layer_ids:
                        _check_mlp_group_width(
                            f"L{L}",
                            expected_w,
                            plan.hidden_size,
                            plan.dense_down.get(L),
                            plan.dense_up.get(L),
                            plan.dense_gate.get(L),
                            plan.dense_gate_up.get(L),
                        )
                elif plan.kind == "moe_2d":
                    for L in plan.layer_ids:
                        for E in sorted(plan.routed_down[L]):
                            _check_mlp_group_width(
                                f"L{L}.E{E}",
                                expected_w,
                                plan.hidden_size,
                                plan.routed_down[L].get(E),
                                plan.routed_up.get((L, E)),
                                plan.routed_gate.get((L, E)),
                                plan.routed_gate_up.get((L, E)),
                            )
                elif plan.kind == "moe_3d":
                    for L in plan.layer_ids:
                        _check_mlp_group_width(
                            f"L{L}",
                            expected_w,
                            plan.hidden_size,
                            plan.fused_down.get(L),
                            plan.fused_up.get(L),
                            plan.fused_gate.get(L),
                            plan.fused_gate_up.get(L),
                        )

                # If config specifies an explicit shared expert intermediate size, verify it too
                shared_cfg_w = lc.get("shared_expert_intermediate_size")
                if shared_cfg_w is None:
                    shared_cfg_w = lc.get("moe_shared_expert_intermediate_size")
                if shared_cfg_w is not None and plan.shared_down:
                    sw = int(shared_cfg_w)
                    for L in sorted(plan.shared_down):
                        _check_mlp_group_width(
                            f"L{L}.shared",
                            sw,
                            plan.hidden_size,
                            plan.shared_down.get(L),
                            plan.shared_up.get(L),
                            plan.shared_gate.get(L),
                            plan.shared_gate_up.get(L),
                        )

        elif layout == "per-layer":
            try:
                mf = json.loads(per_layer_mf_path.read_text(encoding="utf-8"))
                mf_layers = mf.get("layers") or {}
                for L in plan.layer_ids:
                    lm = mf_layers.get(str(L))
                    if lm is None:
                        errors.append(f"Per-layer manifest missing layer {L}")
                        continue
                    lw = int(lm["uniform_width"])
                    if plan.kind == "dense":
                        _check_mlp_group_width(
                            f"L{L}",
                            lw,
                            plan.hidden_size,
                            plan.dense_down.get(L),
                            plan.dense_up.get(L),
                            plan.dense_gate.get(L),
                            plan.dense_gate_up.get(L),
                        )
                    elif plan.kind == "moe_2d":
                        for E in sorted(plan.routed_down[L]):
                            _check_mlp_group_width(
                                f"L{L}.E{E}",
                                lw,
                                plan.hidden_size,
                                plan.routed_down[L].get(E),
                                plan.routed_up.get((L, E)),
                                plan.routed_gate.get((L, E)),
                                plan.routed_gate_up.get((L, E)),
                            )
                    elif plan.kind == "moe_3d":
                        _check_mlp_group_width(
                            f"L{L}",
                            lw,
                            plan.hidden_size,
                            plan.fused_down.get(L),
                            plan.fused_up.get(L),
                            plan.fused_gate.get(L),
                            plan.fused_gate_up.get(L),
                        )
                mf_shared = mf.get("shared_experts") or {}
                for L_str, sm in mf_shared.items():
                    L_int = int(L_str)
                    _check_mlp_group_width(
                        f"L{L_int}.shared",
                        int(sm["uniform_width"]),
                        plan.hidden_size,
                        plan.shared_down.get(L_int),
                        plan.shared_up.get(L_int),
                        plan.shared_gate.get(L_int),
                        plan.shared_gate_up.get(L_int),
                    )
            except Exception as exc:
                errors.append(f"Invalid weight_xray_per_layer_manifest.json: {exc}")

        elif layout == "ragged":
            try:
                mf = json.loads(ragged_mf_path.read_text(encoding="utf-8"))
                for L_str, lm in (mf.get("layers") or {}).items():
                    offsets = lm.get("offsets") or []
                    if not offsets:
                        continue
                    total_i = int(offsets[-1])
                    d_key = f"layers.{L_str}.experts_ragged.down_proj_t"
                    if d_key in tensor_infos:
                        actual_i = int(tensor_infos[d_key]["shape"][0])
                        if actual_i != total_i:
                            msg = f"L{L_str} ragged down_proj_t rows {actual_i} != manifest total {total_i}"
                            shape_mismatches.append(msg)
                            errors.append(msg)
                    for sub in ("up_proj", "gate_proj"):
                        sk = f"layers.{L_str}.experts_ragged.{sub}"
                        if sk in tensor_infos:
                            actual_i = int(tensor_infos[sk]["shape"][0])
                            if actual_i != total_i:
                                msg = f"L{L_str} ragged {sub} rows {actual_i} != manifest total {total_i}"
                                shape_mismatches.append(msg)
                                errors.append(msg)
            except Exception as exc:
                errors.append(f"Invalid weight_xray_ragged_manifest.json: {exc}")

    return {
        "passed": len(errors) == 0,
        "layout": layout,
        "shards_checked": len(shard_headers),
        "tensors_indexed": len(weight_map),
        "tensors_in_shards": total_shard_tensors,
        "missing_keys": missing_keys,
        "orphaned_keys": orphaned_keys,
        "orphaned_shards": orphaned_shards,
        "total_size_index": meta_total,
        "total_size_actual": actual_tensor_bytes,
        "config_width_checked": config_width_checked,
        "expected_intermediate_size": expected_w,
        "shape_mismatches": shape_mismatches,
        "errors": errors,
    }


def _run_full_logits_check(
    orig_root: Path,
    prun_root: Path,
    seed: int,
) -> dict[str, Any]:
    """Optional full-model CausalLM logit parity check on CPU using torch + transformers."""
    try:
        import torch  # type: ignore[import-not-found]
        from transformers import AutoModelForCausalLM  # type: ignore[import-not-found]
    except ImportError as exc:
        raise RuntimeError(
            "--full-logits requires optional dependencies 'torch' and 'transformers' to be installed."
        ) from exc

    m_orig = AutoModelForCausalLM.from_pretrained(
        str(orig_root),
        torch_dtype=torch.float32,
        low_cpu_mem_usage=True,
    )
    m_prun = AutoModelForCausalLM.from_pretrained(
        str(prun_root),
        torch_dtype=torch.float32,
        low_cpu_mem_usage=True,
    )
    m_orig.eval()
    m_prun.eval()

    vocab_size = int(getattr(m_orig.config, "vocab_size", 32000))
    rng = np.random.default_rng(seed)
    token_ids = rng.integers(0, max(2, vocab_size), size=(1, 16), dtype=np.int64)
    input_ids = torch.from_numpy(token_ids)

    with torch.no_grad():
        ref_logits = m_orig(input_ids=input_ids).logits.float().cpu().numpy()
        cand_logits = m_prun(input_ids=input_ids).logits.float().cpu().numpy()

    ref64 = ref_logits.astype(np.float64)
    cand64 = cand_logits.astype(np.float64)
    diff = cand64 - ref64
    max_abs = float(np.max(np.abs(diff)))
    ref_norm = max(float(np.linalg.norm(ref64)), 1e-12)
    rel_l2 = float(np.linalg.norm(diff) / ref_norm)
    r_flat = ref64.reshape(-1)
    c_flat = cand64.reshape(-1)
    r_norm = float(np.linalg.norm(r_flat))
    c_norm = float(np.linalg.norm(c_flat))
    if r_norm == 0.0 and c_norm == 0.0:
        cos = 1.0
    else:
        denom = max(r_norm * c_norm, 1e-24)
        cos = float(np.dot(r_flat, c_flat) / denom)
    log_p = _log_softmax(ref64)
    log_q = _log_softmax(cand64)
    p = np.exp(log_p)
    kl = float(np.mean(np.sum(p * (log_p - log_q), axis=-1)))

    passed = bool(cos >= 0.99999 and rel_l2 <= 1e-4)
    return {
        "passed": passed,
        "seq_len": int(token_ids.shape[1]),
        "vocab_size": vocab_size,
        "max_abs_err": max_abs,
        "rel_l2": rel_l2,
        "cosine_sim": cos,
        "kl_div": kl,
    }


def verify_pruned_model(
    orig_dir: str | Path,
    pruned_dir: str | Path,
    samples: int = 32,
    seed: int = 0,
    json_path: str | Path | None = None,
    full_logits: bool = False,
) -> dict[str, Any]:
    """
    Verify structural compatibility and numerical parity between original and pruned
    safetensors directories. Auto-detects uniform, per-layer, and ragged layouts.
    """
    orig_root, orig_wm, orig_cfg = load_local_safetensors_index(orig_dir)
    prun_root, prun_wm, prun_cfg = load_local_safetensors_index(pruned_dir)
    orig_plan = detect_model_plan(orig_wm, orig_cfg)

    structure_check = verify_checkpoint_structure(prun_root)
    layout = str(structure_check["layout"])
    is_ragged = layout == "ragged"
    manifest_path = prun_root / "weight_xray_ragged_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if is_ragged else None

    if full_logits and layout != "uniform":
        raise ValueError("--full-logits requires a stock-HF-loadable --layout uniform checkpoint.")

    orig_hdrs: dict[str, tuple[int, dict[str, Any]]] = {}
    prun_hdrs: dict[str, tuple[int, dict[str, Any]]] = {}

    def read_f32(root: Path, wm: dict[str, str], hdrs: dict[str, Any], key: str) -> np.ndarray:
        raw, dt, shape = read_tensor_raw(resolve_shard_path(root, wm[key]), key, header_cache=hdrs)
        if dt in ("U8", "I8", "F8_E4M3", "F8_E5M2"):
            scale_key = find_scale_key(wm, key)
            if scale_key is None and f"{key}_scale" in wm:
                scale_key = f"{key}_scale"
            if scale_key is None:
                if dt in ("F8_E4M3", "F8_E5M2"):
                    return raw_to_f32(raw, dt, shape)
                raise ValueError(
                    f"Packed tensor '{key}' ({dt}) has no sibling scale tensor; cannot verify parity."
                )
            sraw, sdt, sshape = read_tensor_raw(
                resolve_shard_path(root, wm[scale_key]), scale_key, header_cache=hdrs
            )
            from .health import decode_tensor_to_f32

            decoded = decode_tensor_to_f32(
                raw, dt, shape, scale_raw=sraw, scale_dtype=sdt, scale_shape=sshape
            )
            if decoded is None:
                raise ValueError(f"Could not decode packed tensor '{key}' ({dt}) for verification.")
            return decoded
        return raw_to_f32(raw, dt, shape)

    def normalize_down(d: np.ndarray) -> np.ndarray:
        if orig_plan.hidden_size is not None and d.shape[0] != orig_plan.hidden_size and d.shape[1] == orig_plan.hidden_size:
            return d.T
        return d

    rng = np.random.default_rng(seed)
    checks: list[dict[str, Any]] = []

    def make_inputs(hidden_dim: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        t = 8
        x_gauss = _rms_norm(rng.standard_normal((t, hidden_dim), dtype=np.float32))
        u = rng.random((t, hidden_dim), dtype=np.float32) - 0.5
        x_lap = -np.sign(u) * np.log1p(-2.0 * np.abs(u) + 1e-6)
        outliers = (rng.random((t, hidden_dim), dtype=np.float32) < 0.02).astype(np.float32)
        x_lap = _rms_norm(x_lap + outliers * rng.standard_normal((t, hidden_dim), dtype=np.float32) * 8.0)
        proj_head = rng.standard_normal((hidden_dim, 64), dtype=np.float32) / np.sqrt(float(hidden_dim))
        return x_gauss, x_lap, proj_head

    # Build list of (kind_tag, layer, expert_or_none) targets up to `samples`
    targets: list[tuple[str, int, int | None]] = []
    if orig_plan.kind == "dense":
        targets = [("dense", L, None) for L in orig_plan.layer_ids]
    elif orig_plan.kind == "moe_2d":
        for L in orig_plan.layer_ids:
            for E in sorted(orig_plan.routed_down[L]):
                targets.append(("moe_2d", L, E))
    elif orig_plan.kind == "moe_3d":
        for L in orig_plan.layer_ids:
            dk = orig_plan.fused_down[L]
            sh_path = str(resolve_shard_path(orig_root, orig_wm[dk]))
            if sh_path not in orig_hdrs:
                orig_hdrs[sh_path] = parse_safetensors_header(sh_path)
            e_tot = int(orig_hdrs[sh_path][1][dk]["shape"][0])
            for E in range(e_tot):
                targets.append(("moe_3d", L, E))

    if len(targets) > samples:
        idx = sorted(set(np.linspace(0, len(targets) - 1, samples, dtype=int).tolist()))
        targets = [targets[i] for i in idx]

    # Also verify shared experts if present in both original and pruned checkpoints
    for L in sorted(orig_plan.shared_down):
        sdk = orig_plan.shared_down[L]
        if sdk in prun_wm:
            targets.append(("shared", L, None))

    cached_inputs: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}

    for kind_tag, L, E in targets:
        if kind_tag == "dense":
            dk = orig_plan.dense_down[L]
            uk = orig_plan.dense_up.get(L)
            gk = orig_plan.dense_gate.get(L)
            guk = orig_plan.dense_gate_up.get(L)
            d_orig = normalize_down(read_f32(orig_root, orig_wm, orig_hdrs, dk))
            if guk is not None and uk is None and gk is None:
                g_orig, u_orig = _split_gate_up_f32(read_f32(orig_root, orig_wm, orig_hdrs, guk), guk)
            else:
                u_orig = read_f32(orig_root, orig_wm, orig_hdrs, uk) if uk else None
                g_orig = read_f32(orig_root, orig_wm, orig_hdrs, gk) if gk else None

            d_prun = normalize_down(read_f32(prun_root, prun_wm, prun_hdrs, dk))
            if guk is not None and uk is None and gk is None and guk in prun_wm:
                g_prun, u_prun = _split_gate_up_f32(read_f32(prun_root, prun_wm, prun_hdrs, guk), guk)
            else:
                u_prun = read_f32(prun_root, prun_wm, prun_hdrs, uk) if uk and uk in prun_wm else None
                g_prun = read_f32(prun_root, prun_wm, prun_hdrs, gk) if gk and gk in prun_wm else None
            label = f"L{L}"

        elif kind_tag == "shared":
            dk = orig_plan.shared_down[L]
            uk = orig_plan.shared_up.get(L)
            gk = orig_plan.shared_gate.get(L)
            guk = orig_plan.shared_gate_up.get(L)
            d_orig = normalize_down(read_f32(orig_root, orig_wm, orig_hdrs, dk))
            if guk is not None and uk is None and gk is None:
                g_orig, u_orig = _split_gate_up_f32(read_f32(orig_root, orig_wm, orig_hdrs, guk), guk)
            else:
                u_orig = read_f32(orig_root, orig_wm, orig_hdrs, uk) if uk else None
                g_orig = read_f32(orig_root, orig_wm, orig_hdrs, gk) if gk else None

            d_prun = normalize_down(read_f32(prun_root, prun_wm, prun_hdrs, dk))
            if guk is not None and uk is None and gk is None and guk in prun_wm:
                g_prun, u_prun = _split_gate_up_f32(read_f32(prun_root, prun_wm, prun_hdrs, guk), guk)
            else:
                u_prun = read_f32(prun_root, prun_wm, prun_hdrs, uk) if uk and uk in prun_wm else None
                g_prun = read_f32(prun_root, prun_wm, prun_hdrs, gk) if gk and gk in prun_wm else None
            label = f"L{L}.shared"

        elif kind_tag == "moe_2d":
            assert E is not None
            dk = orig_plan.routed_down[L][E]
            uk = orig_plan.routed_up.get((L, E))
            gk = orig_plan.routed_gate.get((L, E))
            guk = orig_plan.routed_gate_up.get((L, E))
            d_orig = normalize_down(read_f32(orig_root, orig_wm, orig_hdrs, dk))
            if guk is not None and uk is None and gk is None:
                g_orig, u_orig = _split_gate_up_f32(read_f32(orig_root, orig_wm, orig_hdrs, guk), guk)
            else:
                u_orig = read_f32(orig_root, orig_wm, orig_hdrs, uk) if uk else None
                g_orig = read_f32(orig_root, orig_wm, orig_hdrs, gk) if gk else None

            if is_ragged:
                assert manifest is not None
                lm = manifest["layers"][str(L)]
                pos = lm["experts"].index(E)
                o0 = int(lm["offsets"][pos])
                o1 = int(lm["offsets"][pos + 1])
                w2t_p = read_f32(prun_root, prun_wm, prun_hdrs, f"layers.{L}.experts_ragged.down_proj_t")
                d_prun = w2t_p[o0:o1].T
                u_key_p = f"layers.{L}.experts_ragged.up_proj"
                g_key_p = f"layers.{L}.experts_ragged.gate_proj"
                u_prun = read_f32(prun_root, prun_wm, prun_hdrs, u_key_p)[o0:o1] if u_key_p in prun_wm else None
                g_prun = read_f32(prun_root, prun_wm, prun_hdrs, g_key_p)[o0:o1] if g_key_p in prun_wm else None
            else:
                d_prun = normalize_down(read_f32(prun_root, prun_wm, prun_hdrs, dk))
                if guk is not None and uk is None and gk is None and guk in prun_wm:
                    g_prun, u_prun = _split_gate_up_f32(read_f32(prun_root, prun_wm, prun_hdrs, guk), guk)
                else:
                    u_prun = read_f32(prun_root, prun_wm, prun_hdrs, uk) if uk and uk in prun_wm else None
                    g_prun = read_f32(prun_root, prun_wm, prun_hdrs, gk) if gk and gk in prun_wm else None
            label = f"L{L}.E{E}"

        else:  # moe_3d
            assert E is not None
            dk = orig_plan.fused_down[L]
            uk = orig_plan.fused_up.get(L)
            gk = orig_plan.fused_gate.get(L)
            guk = orig_plan.fused_gate_up.get(L)
            d_orig = normalize_down(read_f32(orig_root, orig_wm, orig_hdrs, dk)[E])
            if guk is not None and uk is None and gk is None:
                g_orig, u_orig = _split_gate_up_f32(read_f32(orig_root, orig_wm, orig_hdrs, guk)[E], guk)
            else:
                u_orig = read_f32(orig_root, orig_wm, orig_hdrs, uk)[E] if uk else None
                g_orig = read_f32(orig_root, orig_wm, orig_hdrs, gk)[E] if gk else None

            if is_ragged:
                assert manifest is not None
                lm = manifest["layers"][str(L)]
                o0 = int(lm["offsets"][E])
                o1 = int(lm["offsets"][E + 1])
                w2t_p = read_f32(prun_root, prun_wm, prun_hdrs, f"layers.{L}.experts_ragged.down_proj_t")
                d_prun = w2t_p[o0:o1].T
                u_key_p = f"layers.{L}.experts_ragged.up_proj"
                g_key_p = f"layers.{L}.experts_ragged.gate_proj"
                u_prun = read_f32(prun_root, prun_wm, prun_hdrs, u_key_p)[o0:o1] if u_key_p in prun_wm else None
                g_prun = read_f32(prun_root, prun_wm, prun_hdrs, g_key_p)[o0:o1] if g_key_p in prun_wm else None
            else:
                d_prun = normalize_down(read_f32(prun_root, prun_wm, prun_hdrs, dk)[E])
                if guk is not None and uk is None and gk is None and guk in prun_wm:
                    g_prun, u_prun = _split_gate_up_f32(read_f32(prun_root, prun_wm, prun_hdrs, guk)[E], guk)
                else:
                    u_prun = read_f32(prun_root, prun_wm, prun_hdrs, uk)[E] if uk and uk in prun_wm else None
                    g_prun = read_f32(prun_root, prun_wm, prun_hdrs, gk)[E] if gk and gk in prun_wm else None
            label = f"L{L}.E{E}"

        hidden_dim = int(d_orig.shape[0])
        if hidden_dim not in cached_inputs:
            cached_inputs[hidden_dim] = make_inputs(hidden_dim)
        x_gauss, x_lap, proj_head = cached_inputs[hidden_dim]

        for dist_name, x in (("gaussian", x_gauss), ("laplace_sparse", x_lap)):
            ref = _block_forward(x, d_orig, u_orig, g_orig, orig_plan.activation)
            cand = _block_forward(x, d_prun, u_prun, g_prun, orig_plan.activation)
            m = _error_metrics(ref, cand, proj_head)
            checks.append({"block": label, "input_dist": dist_name, **m})

    max_abs_err = max((c["max_abs_err"] for c in checks), default=0.0)
    max_rel_l2 = max((c["rel_l2"] for c in checks), default=0.0)
    min_cos = min((c["cosine_sim"] for c in checks), default=1.0)
    max_kl = max((abs(c["projected_kl_proxy"]) for c in checks), default=0.0)
    numeric_passed = bool(min_cos >= 0.999999 and max_rel_l2 <= 1e-5)

    full_logits_metrics: dict[str, Any] | None = None
    full_logits_checked = False
    if full_logits:
        full_logits_metrics = _run_full_logits_check(orig_root, prun_root, seed=seed)
        full_logits_checked = True

    passed = bool(
        numeric_passed
        and structure_check["passed"]
        and (True if full_logits_metrics is None else full_logits_metrics["passed"])
    )

    result: dict[str, Any] = {
        "schema_version": "weight-xray-verify/v0.2",
        "orig_dir": str(orig_root),
        "pruned_dir": str(prun_root),
        "layout": layout,
        "samples_checked": len(targets),
        "passed": passed,
        "verification_scope": (
            "mlp_block_and_full_model_logits"
            if full_logits_checked
            else "mlp_block_forward_synthetic_probes"
        ),
        "full_model_logits_checked": full_logits_checked,
        "notes": (
            "Verifies checkpoint shard/index/config structure and compares sampled MLP/MoE expert "
            "blocks on synthetic Gaussian and sparse-Laplace probes"
            + (
                " plus CPU CausalLM logit parity."
                if full_logits_checked
                else "; pass --full-logits (with torch + transformers installed) for end-to-end CausalLM logits."
            )
        ),
        "gate": {"min_cosine_sim": 0.999999, "max_rel_l2": 1e-5},
        "max_abs_err": max_abs_err,
        "max_rel_l2": max_rel_l2,
        "min_cosine_sim": min_cos,
        "max_abs_kl_proxy": max_kl,
        "structure_check": structure_check,
        "full_logits_metrics": full_logits_metrics,
        "checks": checks,
    }

    if json_path is not None:
        jp = Path(json_path)
        jp.parent.mkdir(parents=True, exist_ok=True)
        jp.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")

    return result
