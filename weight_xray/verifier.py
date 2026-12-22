"""
Deterministic forward-pass parity verifier for pruned Dense/MoE models.

Tests pruned vs original blocks on both:
  1. RMSNorm Gaussian inputs
  2. RMSNorm heavy-tailed sparse Laplace inputs

Reports max_abs_err, rel_l2, cosine_sim, and projected_kl_proxy.
Pass gate (exact BF16/FP16/FP32 pruning): cos >= 0.999999 and rel_l2 <= 1e-5.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from .arch import detect_model_plan, find_scale_key
from .formats import raw_to_f32
from .safetensors_io import load_local_safetensors_index, read_tensor_raw, resolve_shard_path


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
    denom = max(float(np.linalg.norm(r_flat) * np.linalg.norm(c_flat)), 1e-24)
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


def verify_pruned_model(
    orig_dir: str | Path,
    pruned_dir: str | Path,
    samples: int = 32,
    seed: int = 0,
    json_path: str | Path | None = None,
) -> dict[str, Any]:
    """
    Verify numerical parity between original and pruned safetensors directories.
    Auto-detects uniform vs ragged layout via weight_xray_ragged_manifest.json.
    """
    orig_root, orig_wm, orig_cfg = load_local_safetensors_index(orig_dir)
    prun_root, prun_wm, prun_cfg = load_local_safetensors_index(pruned_dir)
    orig_plan = detect_model_plan(orig_wm, orig_cfg)
    prun_plan = detect_model_plan(prun_wm, prun_cfg)

    manifest_path = prun_root / "weight_xray_ragged_manifest.json"
    is_ragged = manifest_path.exists()
    manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if is_ragged else None

    orig_hdrs: dict[str, tuple[int, dict[str, Any]]] = {}
    prun_hdrs: dict[str, tuple[int, dict[str, Any]]] = {}

    def read_f32(root: Path, wm: dict[str, str], hdrs: dict[str, Any], key: str) -> np.ndarray:
        raw, dt, shape = read_tensor_raw(resolve_shard_path(root, wm[key]), key, header_cache=hdrs)
        if dt in ("U8", "I8"):
            scale_key = find_scale_key(wm, key)
            if scale_key is None and f"{key}_scale" in wm:
                scale_key = f"{key}_scale"
            if scale_key is None:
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

    # Build list of (layer, expert_or_none) targets up to `samples`
    targets: list[tuple[int, int | None]] = []
    if orig_plan.kind == "dense":
        targets = [(L, None) for L in orig_plan.layer_ids]
    elif orig_plan.kind == "moe_2d":
        for L in orig_plan.layer_ids:
            for E in sorted(orig_plan.routed_down[L]):
                targets.append((L, E))
    elif orig_plan.kind == "moe_3d":
        for L in orig_plan.layer_ids:
            # Sample up to a few experts per layer
            d_orig = read_f32(orig_root, orig_wm, orig_hdrs, orig_plan.fused_down[L])
            for E in range(d_orig.shape[0]):
                targets.append((L, E))

    if len(targets) > samples:
        idx = sorted(set(np.linspace(0, len(targets) - 1, samples, dtype=int).tolist()))
        targets = [targets[i] for i in idx]

    cached_inputs: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}

    for L, E in targets:
        if orig_plan.kind == "dense":
            dk = orig_plan.dense_down[L]
            uk = orig_plan.dense_up.get(L)
            gk = orig_plan.dense_gate.get(L)
            d_orig = read_f32(orig_root, orig_wm, orig_hdrs, dk)
            u_orig = read_f32(orig_root, orig_wm, orig_hdrs, uk) if uk else None
            g_orig = read_f32(orig_root, orig_wm, orig_hdrs, gk) if gk else None

            d_prun = read_f32(prun_root, prun_wm, prun_hdrs, dk)
            u_prun = read_f32(prun_root, prun_wm, prun_hdrs, uk) if uk and uk in prun_wm else None
            g_prun = read_f32(prun_root, prun_wm, prun_hdrs, gk) if gk and gk in prun_wm else None
            label = f"L{L}"

        elif orig_plan.kind == "moe_2d":
            assert E is not None
            dk = orig_plan.routed_down[L][E]
            uk = orig_plan.routed_up.get((L, E))
            gk = orig_plan.routed_gate.get((L, E))
            d_orig = read_f32(orig_root, orig_wm, orig_hdrs, dk)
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
                d_prun = read_f32(prun_root, prun_wm, prun_hdrs, dk)
                u_prun = read_f32(prun_root, prun_wm, prun_hdrs, uk) if uk and uk in prun_wm else None
                g_prun = read_f32(prun_root, prun_wm, prun_hdrs, gk) if gk and gk in prun_wm else None
            label = f"L{L}.E{E}"

        else:  # moe_3d
            assert E is not None
            dk = orig_plan.fused_down[L]
            uk = orig_plan.fused_up.get(L)
            gk = orig_plan.fused_gate.get(L)
            d_orig = read_f32(orig_root, orig_wm, orig_hdrs, dk)[E]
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
                d_prun = read_f32(prun_root, prun_wm, prun_hdrs, dk)[E]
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
    passed = bool(min_cos >= 0.999999 and max_rel_l2 <= 1e-5)

    result = {
        "schema_version": "weight-xray-verify/v0.1",
        "orig_dir": str(orig_root),
        "pruned_dir": str(prun_root),
        "layout": "ragged" if is_ragged else "uniform",
        "samples_checked": len(targets),
        "passed": passed,
        "verification_scope": "mlp_block_forward_synthetic_probes",
        "full_model_logits_checked": False,
        "notes": (
            "Compares sampled MLP/MoE expert blocks on synthetic Gaussian and sparse-Laplace probes; "
            "does not load the full causal LM or verify end-to-end Hugging Face logits."
        ),
        "gate": {"min_cosine_sim": 0.999999, "max_rel_l2": 1e-5},
        "max_abs_err": max_abs_err,
        "max_rel_l2": max_rel_l2,
        "min_cosine_sim": min_cos,
        "max_abs_kl_proxy": max_kl,
        "checks": checks,
    }

    if json_path is not None:
        jp = Path(json_path)
        jp.parent.mkdir(parents=True, exist_ok=True)
        jp.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")

    return result
