"""Comprehensive CPU-only tests for weight-xray v0.4.0 streaming pruner, fused gate_up_proj,
global uniform vs per-layer layouts, --prune-shared, and structural verification."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from weight_xray import __version__, verify_checkpoint_structure
from weight_xray.arch import detect_model_plan
from weight_xray.cli import main as cli_main
from weight_xray.formats import f32_to_bf16_u16
from weight_xray.pruner import prune_model
from weight_xray.safetensors_io import (
    load_local_safetensors_index,
    read_tensor_numpy,
    write_safetensors_file,
)
from weight_xray.verifier import verify_pruned_model


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _make_dense_gate_up_model(
    root: Path,
    layer_alive: list[int],
    orig_w: int = 64,
    hidden: int = 16,
    mode_near_zero: bool = False,
) -> None:
    root.mkdir(parents=True, exist_ok=True)
    cfg = {
        "model_type": "qwen2",
        "hidden_size": hidden,
        "intermediate_size": orig_w,
        "hidden_act": "silu",
    }
    (root / "config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    rng = np.random.default_rng(101)
    tensors: dict[str, tuple[np.ndarray, str]] = {
        "model.embed_tokens.weight": (f32_to_bf16_u16(rng.standard_normal((32, hidden)).astype(np.float32) * 0.1), "BF16"),
        "model.norm.weight": (np.ones((hidden,), dtype=np.float32), "F32"),
    }
    for L, n_alive in enumerate(layer_alive):
        d = rng.standard_normal((hidden, orig_w)).astype(np.float32) * 0.2
        g = rng.standard_normal((orig_w, hidden)).astype(np.float32) * 0.2
        u = rng.standard_normal((orig_w, hidden)).astype(np.float32) * 0.2
        if mode_near_zero:
            # Columns n_alive..orig_w-1 are near-zero in down_proj.
            # Keep 4 of them active in up half to prove paired check protects sparse-but-active neurons!
            d[:, n_alive:] = 1e-16
            u[n_alive + 4 :, :] = 1e-16
        else:
            d[:, n_alive:] = 0.0
            d[0::2, n_alive:] = -0.0
        gu = np.concatenate([g, u], axis=0)
        tensors[f"model.layers.{L}.mlp.down_proj.weight"] = (f32_to_bf16_u16(d), "BF16")
        tensors[f"model.layers.{L}.mlp.gate_up_proj.weight"] = (f32_to_bf16_u16(gu), "BF16")
    write_safetensors_file(root / "model.safetensors", tensors)


def _make_moe3d_gate_up_model(
    root: Path,
    layer_expert_alive: list[list[int]],
    orig_w: int = 64,
    hidden: int = 16,
    with_shared: bool = False,
    shared_orig_w: int = 64,
    shared_alive: list[int] | None = None,
    include_shared_cfg_key: bool = True,
    mode_near_zero: bool = False,
) -> None:
    root.mkdir(parents=True, exist_ok=True)
    cfg: dict[str, object] = {
        "model_type": "qwen3_5_moe",
        "hidden_size": hidden,
        "moe_intermediate_size": orig_w,
        "hidden_act": "silu",
    }
    if with_shared and include_shared_cfg_key:
        cfg["shared_expert_intermediate_size"] = shared_orig_w
    (root / "config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")

    rng = np.random.default_rng(202)
    tensors: dict[str, tuple[np.ndarray, str]] = {
        "model.embed_tokens.weight": (f32_to_bf16_u16(rng.standard_normal((24, hidden)).astype(np.float32) * 0.1), "BF16"),
        "lm_head.weight": (f32_to_bf16_u16(rng.standard_normal((24, hidden)).astype(np.float32) * 0.1), "BF16"),
    }
    for L, exp_alives in enumerate(layer_expert_alive):
        E_tot = len(exp_alives)
        d_all = np.zeros((E_tot, hidden, orig_w), dtype=np.float32)
        gu_all = np.zeros((E_tot, 2 * orig_w, hidden), dtype=np.float32)
        for e, n_alive in enumerate(exp_alives):
            d = rng.standard_normal((hidden, orig_w)).astype(np.float32) * 0.2
            g = rng.standard_normal((orig_w, hidden)).astype(np.float32) * 0.2
            u = rng.standard_normal((orig_w, hidden)).astype(np.float32) * 0.2
            if mode_near_zero:
                d[:, n_alive:] = 1e-16
                u[n_alive + 2 :, :] = 1e-16
            else:
                d[:, n_alive:] = 0.0
                d[1::2, n_alive:] = -0.0
            d_all[e] = d
            gu_all[e] = np.concatenate([g, u], axis=0)
        tensors[f"model.layers.{L}.mlp.experts.down_proj"] = (f32_to_bf16_u16(d_all), "BF16")
        tensors[f"model.layers.{L}.mlp.experts.gate_up_proj"] = (f32_to_bf16_u16(gu_all), "BF16")
        tensors[f"model.layers.{L}.mlp.gate.weight"] = (
            f32_to_bf16_u16(rng.standard_normal((E_tot, hidden)).astype(np.float32) * 0.1),
            "BF16",
        )

        if with_shared:
            sa = shared_alive[L] if shared_alive is not None else shared_orig_w // 2
            sd = rng.standard_normal((hidden, shared_orig_w)).astype(np.float32) * 0.2
            sg = rng.standard_normal((shared_orig_w, hidden)).astype(np.float32) * 0.2
            su = rng.standard_normal((shared_orig_w, hidden)).astype(np.float32) * 0.2
            sd[:, sa:] = 0.0
            sd[0::2, sa:] = -0.0
            sgu = np.concatenate([sg, su], axis=0)
            tensors[f"model.layers.{L}.mlp.shared_expert.down_proj.weight"] = (f32_to_bf16_u16(sd), "BF16")
            tensors[f"model.layers.{L}.mlp.shared_expert.gate_up_proj.weight"] = (f32_to_bf16_u16(sgu), "BF16")

    write_safetensors_file(root / "model.safetensors", tensors)


def test_version_is_at_least_040():
    parts = tuple(int(x) for x in __version__.split(".")[:2])
    assert parts >= (0, 4)


def test_arch_detection_fused_gate_up_no_misclassification():
    wm_dense = {
        "model.layers.0.mlp.down_proj.weight": "s.safetensors",
        "model.layers.0.mlp.gate_up_proj.weight": "s.safetensors",
    }
    p_dense = detect_model_plan(wm_dense, {"hidden_size": 16})
    assert p_dense.kind == "dense"
    assert p_dense.dense_gate_up == {0: "model.layers.0.mlp.gate_up_proj.weight"}
    assert p_dense.dense_up == {}
    assert p_dense.dense_gate == {}

    wm_3d = {
        "model.layers.0.mlp.experts.down_proj": "s.safetensors",
        "model.layers.0.mlp.experts.gate_up_proj": "s.safetensors",
        "model.layers.0.mlp.shared_expert.down_proj.weight": "s.safetensors",
        "model.layers.0.mlp.shared_expert.gate_up_proj.weight": "s.safetensors",
    }
    p_3d = detect_model_plan(wm_3d, {"model_type": "qwen3_5_moe", "hidden_size": 16})
    assert p_3d.kind == "moe_3d"
    assert p_3d.fused_gate_up == {0: "model.layers.0.mlp.experts.gate_up_proj"}
    assert p_3d.fused_up == {}
    assert p_3d.fused_gate == {}
    assert p_3d.shared_down == {0: "model.layers.0.mlp.shared_expert.down_proj.weight"}
    assert p_3d.shared_gate_up == {0: "model.layers.0.mlp.shared_expert.gate_up_proj.weight"}

    wm_2d = {
        "model.layers.0.mlp.experts.0.down_proj.weight": "s.safetensors",
        "model.layers.0.mlp.experts.0.gate_up_proj.weight": "s.safetensors",
    }
    p_2d = detect_model_plan(wm_2d, {"hidden_size": 16})
    assert p_2d.kind == "moe_2d"
    assert p_2d.routed_gate_up == {(0, 0): "model.layers.0.mlp.experts.0.gate_up_proj.weight"}
    assert p_2d.routed_up == {}
    assert p_2d.routed_gate == {}


def test_dense_fused_gate_up_exact_and_near_zero_and_validation(tmp_path: Path):
    # 1. Exact pruning with differing layer widths -> global uniform width = 48
    src = tmp_path / "dense_gu_exact"
    _make_dense_gate_up_model(src, layer_alive=[16, 44], orig_w=64, hidden=16)

    out_uni = tmp_path / "dense_gu_uni"
    rec = prune_model(src, out_uni, mode="exact", layout="uniform", align=16)
    assert rec["global_uniform_width"] == 48
    assert [l["uniform_width"] for l in rec["layers"]] == [16, 48]
    assert [l["global_uniform_width"] for l in rec["layers"]] == [48, 48]

    cfg = json.loads((out_uni / "config.json").read_text(encoding="utf-8"))
    assert cfg["intermediate_size"] == 48

    shard = out_uni / "model-00001-of-00001.safetensors"
    for L in (0, 1):
        d_arr, _ = read_tensor_numpy(shard, f"model.layers.{L}.mlp.down_proj.weight")
        gu_arr, _ = read_tensor_numpy(shard, f"model.layers.{L}.mlp.gate_up_proj.weight")
        assert d_arr.shape == (16, 48)
        assert gu_arr.shape == (96, 16)

    v = verify_pruned_model(src, out_uni, samples=16, seed=0)
    assert v["passed"] is True
    assert v["structure_check"]["passed"] is True
    assert v["max_abs_err"] <= 1e-6
    assert v["min_cosine_sim"] == pytest.approx(1.0, abs=1e-6)

    # 2. Near-zero pruning protects neurons active in the up half of gate_up_proj
    src_nz = tmp_path / "dense_gu_nz"
    _make_dense_gate_up_model(src_nz, layer_alive=[16], orig_w=64, hidden=16, mode_near_zero=True)
    out_nz = tmp_path / "dense_gu_nz_out"
    rec_nz = prune_model(src_nz, out_nz, mode="near-zero", layout="uniform", align=16)
    # 16 fully alive + 4 protected by up half = 20 alive -> aligned to 32!
    assert rec_nz["layers"][0]["alive_max"] == 20
    assert rec_nz["global_uniform_width"] == 32
    v_nz = verify_pruned_model(src_nz, out_nz, samples=8, seed=0)
    assert v_nz["passed"] is True

    # 3. Odd / mismatched gate_up_proj intermediate dim must be rejected cleanly
    bad_src = tmp_path / "dense_gu_bad"
    bad_src.mkdir()
    (bad_src / "config.json").write_text(json.dumps({"hidden_size": 16, "intermediate_size": 32}), encoding="utf-8")
    write_safetensors_file(
        bad_src / "model.safetensors",
        {
            "model.layers.0.mlp.down_proj.weight": (np.ones((16, 32), dtype=np.float32), "F32"),
            "model.layers.0.mlp.gate_up_proj.weight": (np.ones((63, 16), dtype=np.float32), "F32"),
        },
    )
    with pytest.raises(ValueError, match="expected even 2 \\* 32"):
        prune_model(bad_src, tmp_path / "bad_out", layout="uniform", align=16, dry_run=True)

    # 4. FP8 fused gate_up_proj must be refused
    fp8_src = tmp_path / "dense_gu_fp8"
    fp8_src.mkdir()
    (fp8_src / "config.json").write_text(json.dumps({"hidden_size": 16, "intermediate_size": 32}), encoding="utf-8")
    write_safetensors_file(
        fp8_src / "model.safetensors",
        {
            "model.layers.0.mlp.down_proj.weight": (np.ones((16, 32), dtype=np.uint16), "BF16"),
            "model.layers.0.mlp.gate_up_proj.weight": (np.full((64, 16), 0x38, dtype=np.uint8), "F8_E4M3"),
        },
    )
    with pytest.raises(ValueError, match="FP8-quantized"):
        prune_model(fp8_src, tmp_path / "fp8_gu_out", layout="uniform", align=16, dry_run=True)


def test_moe3d_fused_gate_up_uniform_per_layer_ragged_and_near_zero(tmp_path: Path):
    # Layer 0 has max 16 alive across 3 experts; Layer 1 has max 48 alive across 3 experts
    src = tmp_path / "moe3d_gu"
    _make_moe3d_gate_up_model(
        src,
        layer_expert_alive=[[8, 16, 12], [16, 48, 24]],
        orig_w=64,
        hidden=16,
    )

    # 1. Global uniform layout (zero crash on differing layer widths!)
    out_uni = tmp_path / "moe3d_uni"
    rec_uni = prune_model(src, out_uni, mode="exact", layout="uniform", align=16)
    assert rec_uni["global_uniform_width"] == 48
    assert [l["uniform_width"] for l in rec_uni["layers"]] == [16, 48]
    cfg_uni = json.loads((out_uni / "config.json").read_text(encoding="utf-8"))
    assert cfg_uni["moe_intermediate_size"] == 48
    shard = out_uni / "model-00001-of-00001.safetensors"
    for L in (0, 1):
        d_arr, _ = read_tensor_numpy(shard, f"model.layers.{L}.mlp.experts.down_proj")
        gu_arr, _ = read_tensor_numpy(shard, f"model.layers.{L}.mlp.experts.gate_up_proj")
        assert d_arr.shape == (3, 16, 48)
        assert gu_arr.shape == (3, 96, 16)

    v_uni = verify_pruned_model(src, out_uni, samples=16, seed=0)
    assert v_uni["passed"] is True
    assert v_uni["layout"] == "uniform"
    assert v_uni["structure_check"]["passed"] is True
    assert v_uni["max_abs_err"] <= 1e-6

    # 2. Per-layer layout (layer 0 -> 16, layer 1 -> 48)
    out_pl = tmp_path / "moe3d_per_layer"
    rec_pl = prune_model(src, out_pl, mode="exact", layout="per-layer", align=16)
    assert rec_pl["layout"] == "per-layer"
    assert rec_pl["per_layer_saved_gib"] > rec_pl["uniform_saved_gib"]
    mf_pl = json.loads((out_pl / "weight_xray_per_layer_manifest.json").read_text(encoding="utf-8"))
    assert mf_pl["layers"]["0"]["uniform_width"] == 16
    assert mf_pl["layers"]["1"]["uniform_width"] == 48
    pl_shard = out_pl / "model-00001-of-00001.safetensors"
    assert read_tensor_numpy(pl_shard, "model.layers.0.mlp.experts.down_proj")[0].shape == (3, 16, 16)
    assert read_tensor_numpy(pl_shard, "model.layers.0.mlp.experts.gate_up_proj")[0].shape == (3, 32, 16)
    assert read_tensor_numpy(pl_shard, "model.layers.1.mlp.experts.down_proj")[0].shape == (3, 16, 48)
    assert read_tensor_numpy(pl_shard, "model.layers.1.mlp.experts.gate_up_proj")[0].shape == (3, 96, 16)

    v_pl = verify_pruned_model(src, out_pl, samples=16, seed=0)
    assert v_pl["passed"] is True
    assert v_pl["layout"] == "per-layer"
    assert v_pl["structure_check"]["passed"] is True
    assert v_pl["max_abs_err"] <= 1e-6

    # 3. Ragged layout with fused gate_up_proj
    out_rag = tmp_path / "moe3d_rag"
    rec_rag = prune_model(src, out_rag, mode="exact", layout="ragged", align=16)
    assert rec_rag["layout"] == "ragged"
    v_rag = verify_pruned_model(src, out_rag, samples=16, seed=0)
    assert v_rag["passed"] is True
    assert v_rag["layout"] == "ragged"
    assert v_rag["structure_check"]["passed"] is True
    assert v_rag["max_abs_err"] <= 1e-5

    # 4. Near-zero paired check on 3D MoE gate_up_proj protects up-active neurons
    src_nz = tmp_path / "moe3d_gu_nz"
    _make_moe3d_gate_up_model(
        src_nz,
        layer_expert_alive=[[16, 16]],
        orig_w=64,
        hidden=16,
        mode_near_zero=True,
    )
    out_nz = tmp_path / "moe3d_gu_nz_out"
    rec_nz = prune_model(src_nz, out_nz, mode="near-zero", layout="uniform", align=16)
    # 16 + 2 protected = 18 alive -> aligned to 32
    assert rec_nz["layers"][0]["alive_max"] == 18
    assert rec_nz["global_uniform_width"] == 32
    v_nz = verify_pruned_model(src_nz, out_nz, samples=8, seed=0)
    assert v_nz["passed"] is True


def test_moe2d_routed_gate_up_uniform_and_ragged(tmp_path: Path):
    src = tmp_path / "moe2d_gu"
    src.mkdir()
    (src / "config.json").write_text(
        json.dumps({"model_type": "qwen2_moe", "hidden_size": 16, "moe_intermediate_size": 64, "hidden_act": "silu"}),
        encoding="utf-8",
    )
    rng = np.random.default_rng(303)
    tensors = {}
    for e, n_alive in enumerate([16, 32]):
        d = rng.standard_normal((16, 64)).astype(np.float32) * 0.2
        d[:, n_alive:] = 0.0
        g = rng.standard_normal((64, 16)).astype(np.float32) * 0.2
        u = rng.standard_normal((64, 16)).astype(np.float32) * 0.2
        gu = np.concatenate([g, u], axis=0)
        tensors[f"model.layers.0.mlp.experts.{e}.down_proj.weight"] = (f32_to_bf16_u16(d), "BF16")
        tensors[f"model.layers.0.mlp.experts.{e}.gate_up_proj.weight"] = (f32_to_bf16_u16(gu), "BF16")
    write_safetensors_file(src / "model.safetensors", tensors)

    for lay in ("uniform", "ragged"):
        out = tmp_path / f"moe2d_gu_{lay}"
        prune_model(src, out, mode="exact", layout=lay, align=16)
        v = verify_pruned_model(src, out, samples=8, seed=0)
        assert v["passed"] is True
        assert v["structure_check"]["passed"] is True
        assert v["max_abs_err"] <= 1e-5


def test_streaming_multi_shard_output_receipts_and_unhandled_preservation(tmp_path: Path):
    src = tmp_path / "multi_shard_src"
    _make_moe3d_gate_up_model(
        src,
        layer_expert_alive=[[16, 32], [32, 48], [16, 48]],
        orig_w=64,
        hidden=16,
    )
    # Use a tiny max_shard_gb (~4 KiB) to force multiple shards
    tiny_gb = 4096 / float(1024 ** 3)
    out = tmp_path / "multi_shard_out"
    rec = prune_model(src, out, mode="exact", layout="uniform", align=16, max_shard_gb=tiny_gb)

    assert rec["shard_count"] >= 3
    shard_entries = [f for f in rec["files_written"] if f["path"].endswith(".safetensors")]
    assert len(shard_entries) == rec["shard_count"]

    n_shards = rec["shard_count"]
    for i, entry in enumerate(shard_entries, start=1):
        expected_name = f"model-{i:05d}-of-{n_shards:05d}.safetensors"
        assert entry["path"] == expected_name
        sp = out / expected_name
        assert sp.is_file()
        assert sp.stat().st_size == entry["bytes"]
        assert _sha256(sp) == entry["sha256"]

    # Check index, receipt SHA-256, and zero temporary shard leftovers
    assert not list(out.glob("*.tmp"))
    idx_data = json.loads((out / "model.safetensors.index.json").read_text(encoding="utf-8"))
    assert len(set(idx_data["weight_map"].values())) == n_shards

    # Unhandled tensors preserved bit-for-bit across shards
    _, orig_wm, _ = load_local_safetensors_index(src)
    _, prun_wm, _ = load_local_safetensors_index(out)
    for k in ("model.embed_tokens.weight", "lm_head.weight", "model.layers.0.mlp.gate.weight"):
        assert k in prun_wm
        orig_arr, orig_dt = read_tensor_numpy(src / orig_wm[k], k)
        prun_arr, prun_dt = read_tensor_numpy(out / prun_wm[k], k)
        assert orig_dt == prun_dt
        assert np.array_equal(orig_arr, prun_arr)

    # Structural & numerical verification pass across all shards
    v = verify_pruned_model(src, out, samples=32, seed=0)
    assert v["passed"] is True
    assert v["structure_check"]["passed"] is True
    assert v["structure_check"]["shards_checked"] == n_shards
    assert v["structure_check"]["missing_keys"] == []
    assert v["structure_check"]["orphaned_keys"] == []
    assert v["structure_check"]["total_size_index"] == v["structure_check"]["total_size_actual"]

    # Invalid --max-shard-gb rejected
    for bad_gb in (0.0, -1.0, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="max-shard-gb"):
            prune_model(src, tmp_path / "bad_gb_out", max_shard_gb=bad_gb, dry_run=True)


def test_prune_shared_default_off_and_opt_in_config_safety(tmp_path: Path):
    # Case 1: Model WITH shared_expert_intermediate_size in config.json
    src = tmp_path / "shared_with_cfg"
    _make_moe3d_gate_up_model(
        src,
        layer_expert_alive=[[16, 48], [32, 48]],
        orig_w=64,
        hidden=16,
        with_shared=True,
        shared_orig_w=64,
        shared_alive=[16, 32],
        include_shared_cfg_key=True,
    )

    # Default off: shared experts untouched verbatim
    out_off = tmp_path / "shared_off"
    rec_off = prune_model(src, out_off, mode="exact", layout="uniform", align=16, prune_shared=False)
    assert rec_off["prune_shared"] is False
    assert rec_off["shared_experts"] == []
    shard_off = out_off / "model-00001-of-00001.safetensors"
    sd_off, _ = read_tensor_numpy(shard_off, "model.layers.0.mlp.shared_expert.down_proj.weight")
    assert sd_off.shape == (16, 64)
    v_off = verify_pruned_model(src, out_off, samples=16, seed=0)
    assert v_off["passed"] is True
    assert v_off["structure_check"]["passed"] is True

    # Opt-in on: shared experts pruned to global shared width 32, config updated cleanly
    out_on = tmp_path / "shared_on"
    rec_on = prune_model(src, out_on, mode="exact", layout="uniform", align=16, prune_shared=True)
    assert rec_on["prune_shared"] is True
    assert rec_on["shared_global_uniform_width"] == 32
    cfg_on = json.loads((out_on / "config.json").read_text(encoding="utf-8"))
    assert cfg_on["moe_intermediate_size"] == 48
    assert cfg_on["shared_expert_intermediate_size"] == 32
    shard_on = out_on / "model-00001-of-00001.safetensors"
    for L in (0, 1):
        assert read_tensor_numpy(shard_on, f"model.layers.{L}.mlp.shared_expert.down_proj.weight")[0].shape == (16, 32)
        assert read_tensor_numpy(shard_on, f"model.layers.{L}.mlp.shared_expert.gate_up_proj.weight")[0].shape == (64, 16)
    v_on = verify_pruned_model(src, out_on, samples=16, seed=0)
    assert v_on["passed"] is True
    assert v_on["structure_check"]["passed"] is True
    assert v_on["max_abs_err"] <= 1e-6

    # Case 2: Model WITHOUT shared_expert_intermediate_size and mismatched shared width
    src_no_key = tmp_path / "shared_no_cfg_key"
    _make_moe3d_gate_up_model(
        src_no_key,
        layer_expert_alive=[[16, 48], [32, 48]],
        orig_w=64,
        hidden=16,
        with_shared=True,
        shared_orig_w=64,
        shared_alive=[16, 32],
        include_shared_cfg_key=False,
    )
    out_refused = tmp_path / "shared_refused"
    with pytest.raises(ValueError, match="shared_expert_intermediate_size"):
        prune_model(src_no_key, out_refused, mode="exact", layout="uniform", align=16, prune_shared=True)
    assert not out_refused.exists()

    # Per-layer layout handles differing shared widths cleanly via manifest
    out_pl = tmp_path / "shared_per_layer"
    rec_pl = prune_model(src_no_key, out_pl, mode="exact", layout="per-layer", align=16, prune_shared=True)
    assert rec_pl["shared_experts"][0]["uniform_width"] == 16
    assert rec_pl["shared_experts"][1]["uniform_width"] == 32
    v_pl = verify_pruned_model(src_no_key, out_pl, samples=16, seed=0)
    assert v_pl["passed"] is True
    assert v_pl["structure_check"]["passed"] is True


def test_verify_checkpoint_structure_catches_corruption(tmp_path: Path):
    src = tmp_path / "struct_src"
    _make_dense_gate_up_model(src, layer_alive=[16, 32], orig_w=64, hidden=16)
    out = tmp_path / "struct_out"
    prune_model(src, out, mode="exact", layout="uniform", align=16)

    # Clean checkpoint passes
    ok = verify_checkpoint_structure(out)
    assert ok["passed"] is True
    assert ok["expected_intermediate_size"] == 32

    # 1. Tamper config.json intermediate_size -> must fail structure check
    cfg_path = out / "config.json"
    orig_cfg_text = cfg_path.read_text(encoding="utf-8")
    bad_cfg = json.loads(orig_cfg_text)
    bad_cfg["intermediate_size"] = 64
    cfg_path.write_text(json.dumps(bad_cfg), encoding="utf-8")
    bad_s = verify_checkpoint_structure(out)
    assert bad_s["passed"] is False
    assert len(bad_s["shape_mismatches"]) >= 4
    cfg_path.write_text(orig_cfg_text, encoding="utf-8")

    # 2. Tamper model.safetensors.index.json (drop a key) -> orphaned key detected
    idx_path = out / "model.safetensors.index.json"
    orig_idx_text = idx_path.read_text(encoding="utf-8")
    bad_idx = json.loads(orig_idx_text)
    bad_idx["weight_map"].pop("model.norm.weight")
    idx_path.write_text(json.dumps(bad_idx), encoding="utf-8")
    bad_s2 = verify_checkpoint_structure(out)
    assert bad_s2["passed"] is False
    assert any("model.norm.weight" in k for k in bad_s2["orphaned_keys"])
    idx_path.write_text(orig_idx_text, encoding="utf-8")


def test_cli_prune_v040_flags_and_verify(tmp_path: Path, capsys):
    src = tmp_path / "cli_src"
    _make_moe3d_gate_up_model(
        src,
        layer_expert_alive=[[16, 32], [32, 48]],
        orig_w=64,
        hidden=16,
        with_shared=True,
        shared_orig_w=64,
        shared_alive=[16, 32],
        include_shared_cfg_key=True,
    )
    out = tmp_path / "cli_out"
    vjson = tmp_path / "verify.json"

    rc_p = cli_main(
        [
            "prune",
            str(src),
            "--out",
            str(out),
            "--layout",
            "uniform",
            "--align",
            "16",
            "--max-shard-gb",
            "0.00001",
            "--prune-shared",
        ]
    )
    assert rc_p == 0
    prune_out = capsys.readouterr().out
    assert "global_uniform_width=48" in prune_out
    assert "shards" in prune_out

    rc_v = cli_main(["verify", str(src), str(out), "--samples", "16", "--json", str(vjson)])
    assert rc_v == 0
    ver_out = capsys.readouterr().out
    assert "structure=PASS" in ver_out
    vdata = json.loads(vjson.read_text(encoding="utf-8"))
    assert vdata["passed"] is True
    assert vdata["structure_check"]["passed"] is True
    assert vdata["full_model_logits_checked"] is False

    # --full-logits on per-layer layout refuses cleanly via CLI (exit 1)
    out_pl = tmp_path / "cli_pl"
    assert cli_main(["prune", str(src), "--out", str(out_pl), "--layout", "per-layer", "--align", "16"]) == 0
    capsys.readouterr()
    rc_fl = cli_main(["verify", str(src), str(out_pl), "--full-logits"])
    assert rc_fl == 1
    err_txt = capsys.readouterr().err
    assert "uniform" in err_txt


def test_deepseek_implicit_shared_expert_width_guard(tmp_path: Path):
    # DeepSeek-style config: n_shared_experts=2, moe_intermediate_size=64, no explicit
    # shared_expert_intermediate_size or moe_shared_expert_intermediate_size key.
    def _make_deepseek(root: Path, routed_alive: list[int]) -> None:
        root.mkdir(parents=True, exist_ok=True)
        cfg = {
            "model_type": "deepseek_v3",
            "hidden_size": 16,
            "moe_intermediate_size": 64,
            "n_shared_experts": 2,
            "hidden_act": "silu",
        }
        (root / "config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")
        rng = np.random.default_rng(404)
        tensors = {}
        for e, n_alive in enumerate(routed_alive):
            d = rng.standard_normal((16, 64)).astype(np.float32) * 0.2
            d[:, n_alive:] = 0.0
            u = rng.standard_normal((64, 16)).astype(np.float32) * 0.2
            g = rng.standard_normal((64, 16)).astype(np.float32) * 0.2
            tensors[f"model.layers.0.mlp.experts.{e}.down_proj.weight"] = (f32_to_bf16_u16(d), "BF16")
            tensors[f"model.layers.0.mlp.experts.{e}.up_proj.weight"] = (f32_to_bf16_u16(u), "BF16")
            tensors[f"model.layers.0.mlp.experts.{e}.gate_proj.weight"] = (f32_to_bf16_u16(g), "BF16")
        sd = rng.standard_normal((16, 128)).astype(np.float32) * 0.2
        su = rng.standard_normal((128, 16)).astype(np.float32) * 0.2
        sg = rng.standard_normal((128, 16)).astype(np.float32) * 0.2
        tensors["model.layers.0.mlp.shared_experts.down_proj.weight"] = (f32_to_bf16_u16(sd), "BF16")
        tensors["model.layers.0.mlp.shared_experts.up_proj.weight"] = (f32_to_bf16_u16(su), "BF16")
        tensors["model.layers.0.mlp.shared_experts.gate_proj.weight"] = (f32_to_bf16_u16(sg), "BF16")
        write_safetensors_file(root / "model.safetensors", tensors)

    # 1. Reducing moe_intermediate_size (64 -> 32) with prune_shared=False must refuse before creating --out
    src_shrink = tmp_path / "ds_shrink"
    _make_deepseek(src_shrink, routed_alive=[16, 32])
    out_refused = tmp_path / "ds_uniform_refused"
    with pytest.raises(ValueError, match="n_shared_experts"):
        prune_model(src_shrink, out_refused, mode="exact", layout="uniform", align=16, prune_shared=False)
    assert not out_refused.exists()

    # 2. Ragged layout still succeeds cleanly when prune_shared=False
    out_rag = tmp_path / "ds_ragged"
    prune_model(src_shrink, out_rag, mode="exact", layout="ragged", align=16, prune_shared=False)
    v_rag = verify_pruned_model(src_shrink, out_rag, samples=8, seed=0)
    assert v_rag["passed"] is True

    # 3. When global_u_w == orig_w (no width reduction), uniform layout does not false-refuse
    src_same = tmp_path / "ds_same"
    _make_deepseek(src_same, routed_alive=[64, 64])
    out_same = tmp_path / "ds_same_out"
    prune_model(src_same, out_same, mode="exact", layout="uniform", align=16, prune_shared=False)
    v_same = verify_pruned_model(src_same, out_same, samples=8, seed=0)
    assert v_same["passed"] is True


def test_streaming_shard_writer_mid_write_cleanup_and_atomic_index(tmp_path: Path, monkeypatch):
    import os
    import weight_xray.safetensors_io as st_io

    # 1. Mid-write I/O failure in _flush_shard unlinks the in-flight .tmp file
    fail_dir = tmp_path / "fail_mid_write"
    orig_write = st_io._write_safetensors_entries

    def _boom_write(path, entries, metadata=None):
        Path(path).write_bytes(b"partial shard bytes")
        raise OSError("simulated disk full")

    monkeypatch.setattr(st_io, "_write_safetensors_entries", _boom_write)
    with pytest.raises(OSError, match="simulated disk full"):
        with st_io.StreamingShardWriter(fail_dir, max_shard_gb=1e-6) as writer:
            writer.add("t0", np.ones((64, 16), dtype=np.float32), "F32")
    assert list(fail_dir.glob("*.tmp")) == []
    assert list(fail_dir.glob("*.safetensors")) == []
    monkeypatch.setattr(st_io, "_write_safetensors_entries", orig_write)

    # 2. Atomic model.safetensors.index.json write via os.replace from temp file
    ok_dir = tmp_path / "atomic_idx_ok"
    replaced_pairs: list[tuple[str, str]] = []
    real_replace = os.replace

    def _spy_replace(src, dst):
        replaced_pairs.append((Path(src).name, Path(dst).name))
        return real_replace(src, dst)

    monkeypatch.setattr(st_io.os, "replace", _spy_replace)
    with st_io.StreamingShardWriter(ok_dir, max_shard_gb=5.0) as writer:
        writer.add("w", np.ones((4, 4), dtype=np.float32), "F32")
        writer.finalize()
    assert (".model.safetensors.index.json.tmp", "model.safetensors.index.json") in replaced_pairs
    assert list(ok_dir.glob("*.tmp")) == []
    assert (ok_dir / "model.safetensors.index.json").is_file()

    # 3. Failed index replace cleans up .model.safetensors.index.json.tmp
    bad_idx_dir = tmp_path / "atomic_idx_fail"

    def _fail_idx_replace(src, dst):
        if Path(dst).name == "model.safetensors.index.json":
            raise OSError("simulated index replace error")
        return real_replace(src, dst)

    monkeypatch.setattr(st_io.os, "replace", _fail_idx_replace)
    with pytest.raises(OSError, match="simulated index replace error"):
        with st_io.StreamingShardWriter(bad_idx_dir, max_shard_gb=5.0) as writer:
            writer.add("w", np.ones((4, 4), dtype=np.float32), "F32")
            writer.finalize()
    assert not (bad_idx_dir / ".model.safetensors.index.json.tmp").exists()


def test_verify_checkpoint_structure_rejects_empty_weight_map(tmp_path: Path):
    src = tmp_path / "empty_wm_src"
    _make_dense_gate_up_model(src, layer_alive=[16], orig_w=32, hidden=16)
    out = tmp_path / "empty_wm_out"
    prune_model(src, out, mode="exact", layout="uniform", align=16)

    # Overwrite index with empty weight_map and no metadata.total_size
    (out / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {}}), encoding="utf-8")
    res = verify_checkpoint_structure(out)
    assert res["passed"] is False
    assert any("empty weight_map" in e for e in res["errors"])


def test_error_metrics_all_zero_parity_and_fully_dead_expert(tmp_path: Path):
    from weight_xray.verifier import _error_metrics

    rng = np.random.default_rng(505)
    proj = rng.standard_normal((16, 32)).astype(np.float32)
    z = np.zeros((4, 16), dtype=np.float32)
    nz = np.ones((4, 16), dtype=np.float32) * 0.5

    m_zero = _error_metrics(z, z, proj)
    assert m_zero["max_abs_err"] == 0.0
    assert m_zero["rel_l2"] == 0.0
    assert m_zero["cosine_sim"] == 1.0

    m_mismatch = _error_metrics(z, nz, proj)
    assert m_mismatch["max_abs_err"] > 0.0
    assert m_mismatch["cosine_sim"] == 0.0

    # End-to-end: 100%-dead expert (0 alive neurons) must verify as PASS
    src = tmp_path / "all_dead_exp_src"
    _make_moe3d_gate_up_model(src, layer_expert_alive=[[0, 16]], orig_w=32, hidden=16)
    out = tmp_path / "all_dead_exp_out"
    prune_model(src, out, mode="exact", layout="uniform", align=16)
    v = verify_pruned_model(src, out, samples=8, seed=0)
    assert v["passed"] is True
    assert v["min_cosine_sim"] >= 0.999999


def test_moe3d_verify_discovers_e_tot_header_only(tmp_path: Path, monkeypatch):
    import weight_xray.verifier as verifier_mod

    src = tmp_path / "moe3d_hdr_only_src"
    # 4 layers x 4 experts = 16 total experts
    _make_moe3d_gate_up_model(
        src,
        layer_expert_alive=[[16, 16, 16, 16]] * 4,
        orig_w=32,
        hidden=16,
    )
    out = tmp_path / "moe3d_hdr_only_out"
    prune_model(src, out, mode="exact", layout="uniform", align=16)

    read_orig_down_keys: list[str] = []
    real_read_raw = verifier_mod.read_tensor_raw

    def _spy_read_raw(path, key, header_cache=None):
        if Path(path).parent == src and key.endswith(".experts.down_proj"):
            read_orig_down_keys.append(key)
        return real_read_raw(path, key, header_cache=header_cache)

    monkeypatch.setattr(verifier_mod, "read_tensor_raw", _spy_read_raw)
    # samples=2 across 16 targets picks indices [0, 15] -> only Layer 0 and Layer 3!
    v = verify_pruned_model(src, out, samples=2, seed=0)
    assert v["passed"] is True
    assert v["samples_checked"] == 2
    assert set(read_orig_down_keys) == {
        "model.layers.0.mlp.experts.down_proj",
        "model.layers.3.mlp.experts.down_proj",
    }
