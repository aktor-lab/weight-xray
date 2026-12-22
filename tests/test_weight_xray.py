"""Comprehensive CPU-only pytest suite for weight-xray v0.1 MVP."""

from __future__ import annotations

import json
from pathlib import Path
import struct
import threading
import urllib.request

import numpy as np
import pytest

from weight_xray.formats import (
    analyze_tensor,
    compute_layer_weighted_summary,
    compute_savings_breakdown,
    f32_to_bf16_u16,
)
from weight_xray.pruner import prune_model
from weight_xray.render import render_html, render_svg
from weight_xray.safetensors_io import inspect_gguf, write_safetensors_file
from weight_xray.scanner import scan_target
from weight_xray.verifier import verify_pruned_model
from weight_xray.web_ui import create_server


def test_bit_exact_signed_zeros_all_formats():
    # BF16: mix +0.0 (0x0000) and -0.0 (0x8000) in column 0; column 1 non-zero
    bf = np.array([[0x0000, 0x3F80], [0x8000, 0x3F80], [0x0000, 0x4000], [0x8000, 0x4000]], dtype=np.uint16)
    rec = analyze_tensor(bf.tobytes(), "BF16", bf.shape, out_axis=0)
    assert rec["dead_neurons"] == 1
    assert rec["pos_zero_elems"] == 2
    assert rec["neg_zero_elems"] == 2

    # F16: same layout
    f16 = np.array([[0x0000, 0x3C00], [0x8000, 0x3C00]], dtype=np.uint16)
    rec16 = analyze_tensor(f16.tobytes(), "F16", f16.shape, out_axis=0)
    assert rec16["dead_neurons"] == 1
    assert rec16["pos_zero_elems"] == 1
    assert rec16["neg_zero_elems"] == 1

    # F32: +0.0 and -0.0
    f32 = np.array([[0.0, 1.0], [-0.0, 2.0]], dtype=np.float32)
    rec32 = analyze_tensor(f32.tobytes(), "F32", f32.shape, out_axis=0)
    assert rec32["dead_neurons"] == 1
    assert rec32["pos_zero_elems"] == 1
    assert rec32["neg_zero_elems"] == 1

    # FP8 E4M3 and E5M2: 0x00 (+0) and 0x80 (-0)
    for dt in ("F8_E4M3", "F8_E5M2"):
        fp8 = np.array([[0x00, 0x38], [0x80, 0x3C]], dtype=np.uint8)
        r = analyze_tensor(fp8.tobytes(), dt, fp8.shape, out_axis=0)
        assert r["dead_neurons"] == 1
        assert r["pos_zero_elems"] == 1
        assert r["neg_zero_elems"] == 1

    # Packed MXFP4/NVFP4 (U8 & I8): nibble 0x0 (+0) and 0x8 (-0)
    # Byte 0x80 -> lo=0x0 (+0), hi=0x8 (-0); Byte 0x21 -> lo=0x1, hi=0x2
    packed = np.array([[0x80, 0x21], [0x08, 0x34]], dtype=np.uint8)
    for dt in ("U8", "I8"):
        r = analyze_tensor(packed.tobytes(), dt, packed.shape, out_axis=0)
        assert r["eff_shape"] == [2, 4]
        assert r["dead_neurons"] == 2
        assert r["pos_zero_elems"] == 2
        assert r["neg_zero_elems"] == 2


def test_nvfp4_zero_scale_effective_dead():
    # All non-zero nibbles (0x11 = 0.5, 0.5), 2 rows x 32 logical cols (16 bytes)
    w = np.full((2, 16), 0x11, dtype=np.uint8)
    # Two FP8 scale blocks along cols: block 0 is -0.0 (0x80), block 1 is non-zero (0x38)
    s = np.array([[0x80, 0x38], [0x00, 0x38]], dtype=np.uint8)
    r = analyze_tensor(
        w.tobytes(),
        "U8",
        w.shape,
        out_axis=0,
        scale_raw=s.tobytes(),
        scale_dtype="F8_E4M3",
        scale_shape=s.shape,
    )
    assert r["dead_neurons"] == 0
    assert r["effective_dead_neurons"] == 16
    assert r["scale_stats"]["zero_scale_blocks"] == 2


def test_mxfp4_ue8m0_scale_0x80_alive_and_0x00_zero():
    # Live MXFP4 nibbles (0x11 -> E2M1 0.5), 2 rows x 64 logical cols (32 bytes, 2 UE8M0 blocks/row)
    w = np.full((2, 32), 0x11, dtype=np.uint8)

    # Case 1: UE8M0 0x80 (128 -> 2^(128-127) = 2.0) is completely alive, NOT -0.0
    s_alive = np.full((2, 2), 0x80, dtype=np.uint8)
    r_alive = analyze_tensor(
        w.tobytes(),
        "U8",
        w.shape,
        out_axis=0,
        scale_raw=s_alive.tobytes(),
        scale_dtype="U8",
        scale_shape=s_alive.shape,
    )
    assert r_alive["dead_neurons"] == 0
    assert r_alive["effective_dead_neurons"] == 0
    assert r_alive["scale_stats"]["zero_scale_blocks"] == 0

    # Case 2: UE8M0 0x00 is flagged zero-scale while 0x80 stays alive
    s_mixed = np.array([[0x00, 0x80], [0x00, 0x80]], dtype=np.uint8)
    r_mixed = analyze_tensor(
        w.tobytes(),
        "U8",
        w.shape,
        out_axis=0,
        scale_raw=s_mixed.tobytes(),
        scale_dtype="U8",
        scale_shape=s_mixed.shape,
    )
    assert r_mixed["dead_neurons"] == 0
    assert r_mixed["effective_dead_neurons"] == 32
    assert r_mixed["scale_stats"]["zero_scale_blocks"] == 2


def test_near_zero_relu2_and_paired_overlap():
    rng = np.random.default_rng(7)
    # 16 hidden x 32 inter; columns 0..7 are near-zero (1e-16)
    down = rng.standard_normal((16, 32)).astype(np.float32) * 0.1
    down[:, :8] = 1e-16
    down_bf = f32_to_bf16_u16(down)

    up = rng.standard_normal((32, 16)).astype(np.float32) * 0.1
    up[:6, :] = 1e-16  # 6 of 8 overlap
    up_bf = f32_to_bf16_u16(up)

    rd = analyze_tensor(down_bf.tobytes(), "BF16", down_bf.shape, out_axis=0, rms_thresh=1e-4)
    ru = analyze_tensor(up_bf.tobytes(), "BF16", up_bf.shape, out_axis=1, rms_thresh=1e-4)

    assert rd["dead_neurons"] == 0
    assert rd["near_stats"]["rms_lt_thresh"] == 8
    overlap = int(np.count_nonzero(rd["near_stats"]["near_thresh_mask"] & ru["near_stats"]["near_thresh_mask"]))
    assert overlap == 6


def test_layer_weighted_unbiased_aggregation():
    # Layer 0 (hot, escalated 8x: 16 sampled of 16): 50% dead
    # Layers 1..3 (cold: 2 sampled of 16): 0% dead
    # True layer-weighted average across 4 equal layers = 12.5%
    # Naive pooled = (800 / (1600 + 200 + 200 + 200)) = 36.36%
    per_layer = [
        {"layer": 0, "sampled_experts": 16, "total_experts": 16, "neurons": 1600, "dead_neurons": 800, "dead_neuron_pct": 50.0, "effective_dead_neuron_pct": 50.0, "zero_elem_pct": 50.0},
        {"layer": 1, "sampled_experts": 2, "total_experts": 16, "neurons": 200, "dead_neurons": 0, "dead_neuron_pct": 0.0, "effective_dead_neuron_pct": 0.0, "zero_elem_pct": 0.0},
        {"layer": 2, "sampled_experts": 2, "total_experts": 16, "neurons": 200, "dead_neurons": 0, "dead_neuron_pct": 0.0, "effective_dead_neuron_pct": 0.0, "zero_elem_pct": 0.0},
        {"layer": 3, "sampled_experts": 2, "total_experts": 16, "neurons": 200, "dead_neurons": 0, "dead_neuron_pct": 0.0, "effective_dead_neuron_pct": 0.0, "zero_elem_pct": 0.0},
    ]
    res = compute_layer_weighted_summary(per_layer)
    assert res["dead_neuron_pct"] == pytest.approx(12.5, abs=1e-4)
    assert res["naive_pooled_dead_pct"] > 35.0
    assert res["sampling_bias_pp"] > 20.0


def test_savings_outlier_warning():
    # 3 experts at 128 alive, 1 outlier at 1024 alive out of 1024
    sav = compute_savings_breakdown(
        [{"layer": 0, "total_width": 1024, "alive_widths": [128, 128, 128, 1024], "bytes_per_neuron": 1024.0}]
    )
    assert sav["ragged_128_bytes"] > 0
    assert sav["uniform_128_bytes"] == 0
    assert sav["outlier_warning"] is not None
    assert sav["extrapolated"] is False
    assert sav["scope"] == "exact_down_proj"

    # Extrapolation when sampling 1/16 experts and 1/4 layers
    sav_ext = compute_savings_breakdown(
        [{"layer": 0, "total_width": 1024, "alive_widths": [512], "bytes_per_neuron": 1024.0, "total_experts": 16}],
        layers_total=4,
    )
    assert sav_ext["extrapolated"] is True
    assert sav_ext["scope"] == "extrapolated_down_proj"
    assert sav_ext["unaligned_bytes"] == 512 * 1024 * 16 * 4


def test_mxfp4_and_nvfp4_format_refinement(tmp_path: Path):
    for label, scale_dt, expected_fmt in (("mx", "U8", "mxfp4"), ("nv", "F8_E4M3", "nvfp4")):
        src = tmp_path / f"{label}_src"
        src.mkdir()
        (src / "config.json").write_text(json.dumps({"model_type": "mistral", "hidden_size": 16}), encoding="utf-8")
        w = np.full((16, 32), 0x11, dtype=np.uint8)
        w[:, :4] = 0x80
        sc = np.full((16, 2), 0x38, dtype=np.uint8)
        write_safetensors_file(
            src / "model.safetensors",
            {
                "model.layers.0.block_sparse_moe.experts.0.w2.weight": (w, "U8"),
                "model.layers.0.block_sparse_moe.experts.0.w2.weight_scale": (sc, scale_dt),
            },
        )
        rep = scan_target(src, mode="exhaustive")
        assert rep["format"] == expected_fmt
        assert expected_fmt.upper() in rep["weight_dtype"]


def _make_synthetic_moe(root: Path, dtype: str = "BF16") -> None:
    root.mkdir(parents=True, exist_ok=True)
    cfg = {
        "model_type": "nemotron_h",
        "hidden_size": 16,
        "moe_intermediate_size": 64,
        "mlp_hidden_act": "relu2",
    }
    (root / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
    rng = np.random.default_rng(123)
    tensors = {}
    # 1 layer, 3 experts: E0 has 16 alive, E1 has 12 alive, E2 has 48 alive (outlier!)
    alive_counts = [16, 12, 48]
    for e, n_alive in enumerate(alive_counts):
        d = rng.standard_normal((16, 64)).astype(np.float32) * 0.25
        u = rng.standard_normal((64, 16)).astype(np.float32) * 0.25
        # Mix +0.0 and -0.0 in dead columns
        d[:, n_alive:] = 0.0
        d[0::2, n_alive:] = -0.0
        if dtype == "BF16":
            tensors[f"layers.0.mixer.experts.{e}.down_proj.weight"] = (f32_to_bf16_u16(d), "BF16")
            tensors[f"layers.0.mixer.experts.{e}.up_proj.weight"] = (f32_to_bf16_u16(u), "BF16")
        else:
            tensors[f"layers.0.mixer.experts.{e}.down_proj.weight"] = (d, "F32")
            tensors[f"layers.0.mixer.experts.{e}.up_proj.weight"] = (u, "F32")
    write_safetensors_file(root / "model.safetensors", tensors)


def test_end_to_end_moe_roundtrip_uniform_and_ragged(tmp_path: Path):
    src = tmp_path / "src_moe"
    _make_synthetic_moe(src, dtype="BF16")

    # 1. Scan
    rep = scan_target(src, mode="exhaustive")
    assert rep["coverage"] == "exhaustive"
    assert rep["summary"]["dead_neurons"] == (64 - 16) + (64 - 12) + (64 - 48)
    assert rep["summary"]["neg_zero_elems"] > 0

    # 2. Dry run writes nothing
    dry_out = tmp_path / "dry_out"
    dry = prune_model(src, dry_out, mode="exact", layout="uniform", align=16, dry_run=True)
    assert dry["dry_run"] is True
    assert not dry_out.exists()
    assert dry["ragged_saved_gib"] > dry["uniform_saved_gib"]

    # 3. Uniform prune + verify
    uni_out = tmp_path / "uni_out"
    prune_model(src, uni_out, mode="exact", layout="uniform", align=16)
    uni_cfg = json.loads((uni_out / "config.json").read_text(encoding="utf-8"))
    assert uni_cfg["moe_intermediate_size"] == 48
    v_uni = verify_pruned_model(src, uni_out, samples=16, seed=0)
    assert v_uni["passed"] is True
    assert v_uni["max_abs_err"] == 0.0
    assert v_uni["min_cosine_sim"] == pytest.approx(1.0, abs=1e-9)

    # 4. Ragged prune + verify
    rag_out = tmp_path / "rag_out"
    prune_model(src, rag_out, mode="exact", layout="ragged", align=16)
    manifest = json.loads((rag_out / "weight_xray_ragged_manifest.json").read_text(encoding="utf-8"))
    assert manifest["layers"]["0"]["widths"] == [16, 16, 48]
    v_rag = verify_pruned_model(src, rag_out, samples=16, seed=0)
    assert v_rag["passed"] is True
    assert v_rag["min_cosine_sim"] >= 0.999999
    assert v_rag["max_rel_l2"] <= 1e-5
    assert v_rag["max_abs_err"] <= 1e-5


def test_mxfp4_safety_refusal(tmp_path: Path):
    src = tmp_path / "mxfp4_src"
    src.mkdir()
    w = np.full((16, 32), 0x11, dtype=np.uint8)
    write_safetensors_file(src / "model.safetensors", {"layers.0.mlp.down_proj.weight": (w, "U8")})
    with pytest.raises(ValueError, match="allow-reblock"):
        prune_model(src, tmp_path / "out", layout="uniform", dry_run=True)


def test_near_zero_safety_refusal_without_paired_up(tmp_path: Path):
    src = tmp_path / "dense_no_up"
    src.mkdir()
    d = np.ones((16, 32), dtype=np.float32) * 0.1
    d[:, :4] = 1e-16
    write_safetensors_file(src / "model.safetensors", {"layers.0.mlp.down_proj.weight": (d, "F32")})
    with pytest.raises(ValueError, match="paired up_proj/w1"):
        prune_model(src, tmp_path / "out", mode="near-zero", layout="uniform", dry_run=True)


def _write_synthetic_gguf(path: Path) -> None:
    def gguf_str(s: str) -> bytes:
        b = s.encode("utf-8")
        return struct.pack("<Q", len(b)) + b

    # GGUF v3, 1 tensor, 1 KV ("general.architecture" = "llama")
    buf = bytearray()
    buf += b"GGUF"
    buf += struct.pack("<IQQ", 3, 1, 1)
    buf += gguf_str("general.architecture") + struct.pack("<I", 8) + gguf_str("llama")
    buf += gguf_str("blk.0.ffn_down.weight")
    buf += struct.pack("<I", 2) + struct.pack("<QQ", 64, 32)
    buf += struct.pack("<IQ", 12, 0)  # Q4_K, offset 0
    path.write_bytes(bytes(buf))


def test_gguf_metadata_reader(tmp_path: Path):
    gpath = tmp_path / "tiny.gguf"
    _write_synthetic_gguf(gpath)
    info = inspect_gguf(gpath)
    assert info["architecture"] == "llama"
    assert info["tensor_count"] == 1
    assert info["type_counts"] == {"Q4_K": 1}
    rep = scan_target(gpath)
    assert rep["kind"] == "gguf"
    assert rep["format"] == "gguf"
    assert "Q4_K" in rep["gguf"]["note"]


def test_gguf_block_decoding_and_split_grouping():
    from weight_xray.gguf import decode_gguf_blocks, group_split_ggufs

    # Q8_0: 2 blocks (34B each). Block 0 has d=0.0 (dead), Block 1 has d=1.0 with qs=2
    blk0 = struct.pack("<e", 0.0) + bytes([0] * 32)
    blk1 = struct.pack("<e", 1.0) + bytes([2] * 32)
    st_q8 = decode_gguf_blocks(blk0 + blk1, "Q8_0")
    assert st_q8["total_blocks"] == 2
    assert st_q8["zero_scale_blocks"] == 1
    assert st_q8["zero_blocks"] == 1

    # Q4_K: 1 block (144B) all zeros
    st_q4k = decode_gguf_blocks(bytes(144), "Q4_K")
    assert st_q4k["total_blocks"] == 1
    assert st_q4k["zero_scale_blocks"] == 1
    assert st_q4k["zero_blocks"] == 1

    # Q6_K: 1 block (210B) all zeros
    st_q6k = decode_gguf_blocks(bytes(210), "Q6_K")
    assert st_q6k["total_blocks"] == 1
    assert st_q6k["zero_scale_blocks"] == 1
    assert st_q6k["zero_blocks"] == 1

    # IQ4_NL: 1 block (18B) zero scale
    st_iq4nl = decode_gguf_blocks(bytes(18), "IQ4_NL")
    assert st_iq4nl["total_blocks"] == 1
    assert st_iq4nl["zero_scale_blocks"] == 1

    # IQ4_XS: 1 block (136B) zero scale
    st_iq4xs = decode_gguf_blocks(bytes(136), "IQ4_XS")
    assert st_iq4xs["total_blocks"] == 1
    assert st_iq4xs["zero_scale_blocks"] == 1

    # MXFP4: 2 blocks (17B each): block 0 e=0 (dead), block 1 e=127 (scale=1.0) nibbles=0x11
    m0 = bytes([0]) + bytes([0] * 16)
    m1 = bytes([127]) + bytes([0x11] * 16)
    st_mx = decode_gguf_blocks(m0 + m1, "MXFP4")
    assert st_mx["total_blocks"] == 2
    assert st_mx["zero_scale_blocks"] == 1
    assert st_mx["zero_blocks"] == 1

    # Split grouping
    groups = group_split_ggufs([
        "model-00002-of-00003.gguf",
        "model-00001-of-00003.gguf",
        "model-00003-of-00003.gguf",
        "single.gguf",
    ])
    assert groups == [
        ["single.gguf"],
        ["model-00001-of-00003.gguf", "model-00002-of-00003.gguf", "model-00003-of-00003.gguf"],
    ]


def test_exl3_fitq_trellis_inspection(tmp_path: Path):
    src = tmp_path / "exl3_model"
    src.mkdir()
    (src / "config.json").write_text(json.dumps({"model_type": "mistral", "quantization_config": {"quant_method": "exl3"}}), encoding="utf-8")
    # 4 blocks x 16 words; blocks 0 and 2 all zero
    trellis = np.ones((4, 16), dtype=np.uint16) * 123
    trellis[0, :] = 0
    trellis[2, :] = 0
    svh = np.array([0.0, 1.0, 0.0, 0.5, 1.0, 1.0, 1.0, 1.0], dtype=np.float16)
    suh = np.array([1.0, 0.0, 1.0, 1.0], dtype=np.float16)
    write_safetensors_file(
        src / "model.safetensors",
        {
            "model.layers.0.mlp.down_proj.trellis": (trellis, "U16"),
            "model.layers.0.mlp.down_proj.svh": (svh, "F16"),
            "model.layers.0.mlp.down_proj.suh": (suh, "F16"),
        },
    )
    rep = scan_target(src, mode="exhaustive")
    assert rep["kind"] == "trellis"
    assert rep["format"] == "exl3"
    assert rep["dead_neurons_measurable"] is False
    assert rep["summary"]["dead_neurons"] is None
    ts = rep["per_layer"][0]["trellis_stats"]
    assert ts["dead_blocks"] == 2
    assert ts["total_blocks"] == 4
    assert ts["svh_zero_channels"] == 2
    assert ts["suh_zero_channels"] == 1


def test_exl3_dead_neurons_are_not_measurable(tmp_path: Path):
    from weight_xray.cli import _build_audit_summary, _format_audit_stdout, _render_audit_markdown
    from weight_xray.dot_matrix import render_dot_matrix_svg, render_timeline_dot_matrix_svg
    from weight_xray.render import format_terminal_report

    src = tmp_path / "exl3_model"
    src.mkdir()
    (src / "config.json").write_text(json.dumps({"quantization_config": {"quant_method": "exl3"}}), encoding="utf-8")
    # Neither an svh zero nor an all-zero tile may be turned into a dead-neuron count.
    for svh_first in (0.0, 1.0):
        trellis = np.ones((4, 16), dtype=np.uint16)
        svh = np.array([svh_first] + [1.0] * 7, dtype=np.float16)
        suh = np.ones(4, dtype=np.float16)
        write_safetensors_file(
            src / "model.safetensors",
            {
                "model.layers.0.mlp.down_proj.trellis": (trellis, "U16"),
                "model.layers.0.mlp.down_proj.svh": (svh, "F16"),
                "model.layers.0.mlp.down_proj.suh": (suh, "F16"),
            },
        )
        rep = scan_target(src, mode="exhaustive")
        assert rep["dead_neurons_measurable"] is False
        for part in (rep["summary"], rep["unbiased"], rep["per_layer"][0]):
            assert part["dead_neuron_pct"] is None
            assert part["effective_dead_neuron_pct"] is None
        assert rep["savings"]["scope"] == "not_measurable"
        assert rep["savings"]["ragged_128_gib"] is None
        assert any("NOT MEASURABLE" in c for c in rep["honest_catches"])
        assert not any("Clean checkpoint" in c for c in rep["honest_catches"])

        summary = _build_audit_summary(rep)
        assert summary["dead_neurons_measurable"] is False
        assert summary["exact_dead_pct"] is None
        assert summary["effective_dead_pct"] is None
        markdown = _render_audit_markdown(summary)
        assert "| Exact Dead Neurons | not measurable |" in markdown
        assert "| Estimated Pruning Savings (ragged-128) | not measurable |" in markdown
        stdout_txt = _format_audit_stdout(summary, tmp_path / "out", png_ok=False)
        assert "exact dead not measurable" in stdout_txt
        assert "eff. dead not measurable" in stdout_txt
        assert "ragged-128 not measurable" in stdout_txt
        assert "Exact dead neurons:     not measurable" in format_terminal_report(rep, ansi=False)
        assert "DEAD NEURONS NOT MEASURABLE" in render_svg(rep)
        assert ">0.00%</text>" not in render_dot_matrix_svg(rep).split("NEAR-ZERO (RMS")[0]
        render_html(rep)
        timeline = render_timeline_dot_matrix_svg([summary])
        assert "NOT MEASURABLE" in timeline
        assert "dead 0.00%" not in timeline


def test_format_alignment_guards_and_kl_zero_verify(tmp_path: Path):
    from weight_xray.pruner import validate_format_alignment

    assert validate_format_alignment("nvfp4", 16)["min_align"] == 16
    assert validate_format_alignment("gguf-q4_k", 256)["min_align"] == 256
    assert validate_format_alignment("gguf-q8_0", 32)["min_align"] == 32
    assert validate_format_alignment("exl3", 128)["min_align"] == 16
    assert validate_format_alignment("fitq", 128)["min_align"] == 16

    with pytest.raises(ValueError, match="multiple of 16"):
        validate_format_alignment("nvfp4", 8)
    with pytest.raises(ValueError, match="multiple of 256"):
        validate_format_alignment("gguf-q4_k", 128)
    with pytest.raises(ValueError, match="multiple of 32"):
        validate_format_alignment("gguf-q8_0", 16)

    # Exact F32 lossless prune -> max_abs_err <= 1e-6 and KL == 0.0
    src = tmp_path / "f32_moe"
    _make_synthetic_moe(src, dtype="F32")
    out = tmp_path / "f32_pruned"
    rec = prune_model(src, out, mode="exact", layout="uniform", align=16, target_format="nvfp4")
    assert rec["format_alignment"]["target_format"] == "nvfp4"
    v = verify_pruned_model(src, out, samples=16, seed=0)
    assert v["passed"] is True
    assert v["max_abs_err"] <= 1e-6
    assert v["max_abs_kl_proxy"] == 0.0


def test_dot_matrix_cli_doctor_and_audit_e2e(tmp_path: Path, capsys):
    from weight_xray.cli import main as cli_main
    from weight_xray.dot_matrix import render_dot_matrix_svg, render_timeline_dot_matrix_svg

    # Doctor
    assert cli_main(["doctor"]) == 0
    doc_out = capsys.readouterr().out
    assert "weight-xray doctor" in doc_out
    assert "HF_TOKEN configured" in doc_out

    # Audit E2E on local synthetic MoE
    src = tmp_path / "audit_src"
    _make_synthetic_moe(src, dtype="BF16")
    out = tmp_path / "audit_out"
    assert cli_main(["audit", str(src), "--out", str(out), "--mode", "quick"]) == 0

    for fn in ("summary.json", "REPORT.md", "report.html", "dot_matrix.svg"):
        p = out / fn
        assert p.exists(), f"Missing {fn}"
        txt = p.read_text(encoding="utf-8")
        assert "\u2014" not in txt and "\u2013" not in txt

    summ = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    assert summ["status"] == "ok"
    assert "exact_dead_pct" in summ
    assert "worst_layers" in summ
    assert "pruning_estimate" in summ

    # Timeline SVG helper
    tl_svg = render_timeline_dot_matrix_svg([
        {"short_name": "Mistral-7B", "format": "bf16", "status": "ok", "effective_dead_pct": 0.0, "near_zero_pct": 0.1},
        {"short_name": "Gated-Model", "format": "gated", "status": "gated"},
    ])
    assert "<svg" in tl_svg and "GATED" in tl_svg
    assert "\u2014" not in tl_svg and "\u2013" not in tl_svg

    # Also test single dot-matrix helper directly
    rep = json.loads((out / "scan.json").read_text(encoding="utf-8"))
    dm = render_dot_matrix_svg(rep)
    assert "#FF4D00" in dm and "#F4F4F6" in dm


def test_html_svg_and_web_ui_smoke(tmp_path: Path):
    src = tmp_path / "src_moe"
    _make_synthetic_moe(src, dtype="BF16")
    rep = scan_target(src, mode="quick")

    html = render_html(rep)
    assert "<!DOCTYPE html>" in html
    assert "#FF4D00" in html
    assert "#F4F4F6" in html
    assert "@lasse_ai" in html and "@niklaslenz_ai" in html and "@AktorLab" in html
    assert "cdn." not in html.lower()

    svg = render_svg(rep)
    assert svg.startswith("<svg") and svg.strip().endswith("</svg>")
    assert "@lasse_ai" in svg and "@niklaslenz_ai" in svg and "@AktorLab" in svg

    srv = create_server(host="127.0.0.1", port=0)
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/health", timeout=5) as r:
            health = json.loads(r.read().decode("utf-8"))
            assert health["status"] == "ok"
            assert health["gpu_used"] is False
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/", timeout=5) as r:
            spa = r.read().decode("utf-8")
            assert "Dead-Weight Scanner" in spa
            assert "function escHtml(" in spa
    finally:
        srv.shutdown()
        srv.server_close()


def test_trellis_dtype_validation_and_report_html_xss():
    from weight_xray.formats import analyze_trellis_tensor

    with pytest.raises(ValueError, match="Unsupported trellis_dtype"):
        analyze_trellis_tensor(
            bytes(64),
            '<img src=x onerror="alert(1)">',
            (2, 16),
        )

    malicious_report = {
        "tool_version": "0.2.0",
        "target": '<script>alert("t")</script>',
        "arch_family": "mistral",
        "kind": "trellis",
        "mode": "quick",
        "coverage": "sampled",
        "source": "hf_http_range",
        "elapsed_sec": 0.1,
        "summary": {"dead_neurons": 0, "neurons": 16, "zero_elem_pct": 0.0, "neg_zero_share_pct": 0.0},
        "unbiased": {"dead_neuron_pct": 0.0, "effective_dead_neuron_pct": 0.0, "near_zero_rms_pct": None},
        "savings": {"ragged_128_gib": 0.0, "uniform_128_gib": 0.0},
        "honest_catches": ['<img src=x onerror="alert(2)"> & \'quote\''],
        "per_layer": [
            {
                "layer": 0,
                "dtype": '<img src=x onerror=alert(3)>',
                "sampled_experts": 1,
                "total_experts": 1,
                "dead_neuron_pct": 0.0,
                "effective_dead_neuron_pct": 0.0,
                "zero_elem_pct": 0.0,
                "min_alive": 16,
                "max_alive": 16,
            }
        ],
    }
    html = render_html(malicious_report)
    assert "<img src=x" not in html
    assert "<script>alert(" not in html
    assert "function escHtml(" in html
    assert "escHtml(l.dtype)" in html
    assert "escHtml(c)" in html


def test_mxfp4_allow_reblock_pruning_and_nvfp4_not_implemented(tmp_path: Path):
    from weight_xray.formats import dequant_mxfp4, quant_mxfp4_rows
    from weight_xray.safetensors_io import read_tensor_numpy

    # Build a synthetic MXFP4 MoE with surviving neurons in the UPPER half (indices >= 64)
    # to catch any packed-vs-unpacked axis indexing bugs.
    src = tmp_path / "mxfp4_moe"
    src.mkdir()
    (src / "config.json").write_text(
        json.dumps({"model_type": "mistral", "hidden_size": 32, "moe_intermediate_size": 128}),
        encoding="utf-8",
    )
    rng = np.random.default_rng(42)
    tensors = {}
    orig_down_f32 = {}
    orig_up_f32 = {}
    # E0: 32 alive in upper half [96:128]; E1: 64 alive in [0:32] and [96:128]
    alive_slices = {
        0: list(range(96, 128)),
        1: list(range(0, 32)) + list(range(96, 128)),
    }
    for e, alive_cols in alive_slices.items():
        d_f32 = np.zeros((32, 128), dtype=np.float32)
        d_f32[:, alive_cols] = rng.standard_normal((32, len(alive_cols))).astype(np.float32) * 0.5
        u_f32 = rng.standard_normal((128, 32)).astype(np.float32) * 0.5
        d_u8, d_sc = quant_mxfp4_rows(d_f32)
        u_u8, u_sc = quant_mxfp4_rows(u_f32)
        orig_down_f32[e] = dequant_mxfp4(d_u8, d_sc)
        orig_up_f32[e] = dequant_mxfp4(u_u8, u_sc)
        tensors[f"layers.0.block_sparse_moe.experts.{e}.w2.weight"] = (d_u8, "U8")
        tensors[f"layers.0.block_sparse_moe.experts.{e}.w2.weight_scale"] = (d_sc, "U8")
        tensors[f"layers.0.block_sparse_moe.experts.{e}.w1.weight"] = (u_u8, "U8")
        tensors[f"layers.0.block_sparse_moe.experts.{e}.w1.weight_scale"] = (u_sc, "U8")
    write_safetensors_file(src / "model.safetensors", tensors)

    # Without --allow-reblock: must refuse
    with pytest.raises(ValueError, match="allow-reblock"):
        prune_model(src, tmp_path / "refused", layout="uniform", align=32, allow_reblock=False)

    # With --allow-reblock (uniform, align=32): must succeed with aligned shapes and parity
    uni_out = tmp_path / "mxfp4_uni"
    rec = prune_model(src, uni_out, layout="uniform", align=32, allow_reblock=True)
    assert rec["layers"][0]["uniform_width"] == 64
    shard = uni_out / "model-00001-of-00001.safetensors"
    x = rng.standard_normal((4, 32)).astype(np.float32)
    for e in (0, 1):
        pw, pdt = read_tensor_numpy(shard, f"layers.0.block_sparse_moe.experts.{e}.w2.weight")
        ps, psdt = read_tensor_numpy(shard, f"layers.0.block_sparse_moe.experts.{e}.w2.weight_scale")
        uw, udt = read_tensor_numpy(shard, f"layers.0.block_sparse_moe.experts.{e}.w1.weight")
        us, usdt = read_tensor_numpy(shard, f"layers.0.block_sparse_moe.experts.{e}.w1.weight_scale")
        assert pdt == "U8" and psdt == "U8" and udt == "U8" and usdt == "U8"
        assert pw.shape == (32, 32)
        assert ps.shape == (32, 2)
        assert uw.shape == (64, 16)
        assert us.shape == (64, 1)

        d_prun = dequant_mxfp4(pw, ps)
        u_prun = dequant_mxfp4(uw, us)
        y_orig = np.square(np.maximum(0.0, x @ orig_up_f32[e].T)) @ orig_down_f32[e].T
        y_prun = np.square(np.maximum(0.0, x @ u_prun.T)) @ d_prun.T
        assert np.allclose(y_orig, y_prun, atol=1e-5)

    v_uni = verify_pruned_model(src, uni_out, samples=8, seed=0)
    assert v_uni["passed"] is True
    assert v_uni["max_abs_err"] <= 1e-5

    # With --allow-reblock (ragged, align=32): must write packed weights + scales cleanly
    rag_out = tmp_path / "mxfp4_rag"
    prune_model(src, rag_out, layout="ragged", align=32, allow_reblock=True)
    rag_shard = rag_out / "model-00001-of-00001.safetensors"
    w2t, _ = read_tensor_numpy(rag_shard, "layers.0.experts_ragged.down_proj_t")
    w2ts, _ = read_tensor_numpy(rag_shard, "layers.0.experts_ragged.down_proj_t_scale")
    assert w2t.shape == (96, 16)
    assert w2ts.shape == (96, 1)

    v_rag = verify_pruned_model(src, rag_out, samples=8, seed=0)
    assert v_rag["full_model_logits_checked"] is False
    assert v_rag["min_cosine_sim"] > 0.999
    assert v_rag["max_rel_l2"] < 0.05

    # NVFP4 (F8_E4M3 scales) with --allow-reblock must raise NotImplementedError
    nv_src = tmp_path / "nvfp4_src"
    nv_src.mkdir()
    w = np.full((16, 32), 0x11, dtype=np.uint8)
    s_fp8 = np.full((16, 4), 0x38, dtype=np.uint8)
    write_safetensors_file(
        nv_src / "model.safetensors",
        {
            "layers.0.mlp.down_proj.weight": (w, "U8"),
            "layers.0.mlp.down_proj.weight_scale": (s_fp8, "F8_E4M3"),
        },
    )
    with pytest.raises(NotImplementedError, match="OCP MXFP4"):
        prune_model(nv_src, tmp_path / "nv_out", layout="uniform", align=32, allow_reblock=True)


def test_prune_refuses_fp8_weights_with_scales(tmp_path: Path):
    src = tmp_path / "fp8_src"
    src.mkdir()
    (src / "config.json").write_text(
        json.dumps({"model_type": "llama", "hidden_size": 16, "intermediate_size": 256}),
        encoding="utf-8",
    )
    down = np.full((16, 256), 0x38, dtype=np.uint8)
    down[:, :64] = 0
    up = np.full((256, 16), 0x38, dtype=np.uint8)
    gate = np.full((256, 16), 0x38, dtype=np.uint8)
    down_scale = np.ones((16, 2), dtype=np.float32)
    up_scale = np.ones((256, 1), dtype=np.float32)
    gate_scale = np.ones((256, 1), dtype=np.float32)
    write_safetensors_file(
        src / "model.safetensors",
        {
            "model.layers.0.mlp.down_proj.weight": (down, "F8_E4M3"),
            "model.layers.0.mlp.down_proj.weight_scale": (down_scale, "F32"),
            "model.layers.0.mlp.up_proj.weight": (up, "F8_E4M3"),
            "model.layers.0.mlp.up_proj.weight_scale": (up_scale, "F32"),
            "model.layers.0.mlp.gate_proj.weight": (gate, "F8_E4M3"),
            "model.layers.0.mlp.gate_proj.weight_scale": (gate_scale, "F32"),
        },
    )
    out = tmp_path / "fp8_out"
    with pytest.raises(ValueError, match="FP8-quantized"):
        prune_model(src, out, layout="uniform", align=16)
    assert not out.exists()


def test_p1_safety_caps_and_path_traversal(tmp_path: Path):
    from weight_xray.safetensors_io import load_local_safetensors_index, parse_safetensors_header

    # 1. Oversized safetensors hdr_len (> 256 MiB) must raise ValueError
    bad_st = tmp_path / "huge_hdr.safetensors"
    bad_st.write_bytes(struct.pack("<Q", 512 * 1024 * 1024))
    with pytest.raises(ValueError, match="header too large"):
        parse_safetensors_header(bad_st)

    # 2. Local weight_map path traversal must raise ValueError
    trav_dir = tmp_path / "trav_model"
    trav_dir.mkdir()
    (trav_dir / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {"layers.0.mlp.down_proj.weight": "../escape.safetensors"}}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Unsafe shard path"):
        load_local_safetensors_index(trav_dir)

    # 3. Negative Content-Length on web_ui POST /api/scan is clamped safely (HTTP 400)
    srv = create_server(host="127.0.0.1", port=0)
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        req = urllib.request.Request(
            f"http://127.0.0.1:{port}/api/scan",
            data=b"",
            headers={"Content-Type": "application/json", "Content-Length": "-5"},
            method="POST",
        )
        with pytest.raises(urllib.error.HTTPError) as exc_info:
            urllib.request.urlopen(req, timeout=5)
        assert exc_info.value.code == 400
    finally:
        srv.shutdown()
        srv.server_close()


def test_gguf_mxfp4_split_half_nibble_order():
    from weight_xray.formats import E2M1_LUT
    from weight_xray.gguf import decode_gguf_blocks, decode_gguf_to_f32

    # Craft 1 MXFP4 block (17B): e=127 (scale=1.0), 16 bytes where low nibbles are
    # positive E2M1 codes [1..7] and high nibbles are negative E2M1 codes [9..15].
    lo_nibs = np.array([(j % 7) + 1 for j in range(16)], dtype=np.uint8)
    hi_nibs = np.array([(j % 7) + 9 for j in range(16)], dtype=np.uint8)
    qs = lo_nibs | (hi_nibs << 4)
    blk_normal = bytes([127]) + qs.tobytes()

    vals, meta = decode_gguf_to_f32(blk_normal, "MXFP4")
    assert vals.shape == (32,)
    assert meta == {"total_blocks": 1, "zero_scale_blocks": 0, "nonfinite_scale_blocks": 0}
    # ggml split-half order: elements 0..15 come from low nibbles, 16..31 from high nibbles
    assert np.array_equal(vals[0:16], E2M1_LUT[lo_nibs])
    assert np.array_equal(vals[16:32], E2M1_LUT[hi_nibs])
    assert np.all(vals[0:16] > 0.0)
    assert np.all(vals[16:32] < 0.0)

    # Also verify UE8M0 0x80 (scale=2.0) alive, 0x00 zero-scale, 0xFF NaN-scale
    blk_alive2 = bytes([0x80]) + qs.tobytes()
    vals2, meta2 = decode_gguf_to_f32(blk_alive2, "MXFP4")
    assert meta2 == {"total_blocks": 1, "zero_scale_blocks": 0, "nonfinite_scale_blocks": 0}
    assert np.allclose(vals2[0:16], E2M1_LUT[lo_nibs] * 2.0)
    assert np.allclose(vals2[16:32], E2M1_LUT[hi_nibs] * 2.0)

    blk_zero = bytes([0x00]) + qs.tobytes()
    blk_nan = bytes([0xFF]) + qs.tobytes()
    vals_zn, meta_zn = decode_gguf_to_f32(blk_zero + blk_nan, "MXFP4")
    assert meta_zn == {"total_blocks": 2, "zero_scale_blocks": 1, "nonfinite_scale_blocks": 1}
    assert np.all(np.isnan(vals_zn[32:64]))

    st = decode_gguf_blocks(blk_normal, "MXFP4")
    assert st["total_blocks"] == 1
    assert st["zero_scale_blocks"] == 0
    assert st["rms"] == pytest.approx(float(np.sqrt(np.mean(vals * vals))), rel=1e-5)


def test_dot_matrix_trace_ring_and_dynamic_version_footer(tmp_path: Path):
    from weight_xray import __version__
    from weight_xray.dot_matrix import (
        FOOTER_TEXT,
        TRACE_THRESHOLD,
        _build_grid_cells,
        render_dot_matrix_png,
        render_dot_matrix_svg,
    )

    assert f"weight-xray v{__version__}" in FOOTER_TEXT
    assert "v0.2" not in FOOTER_TEXT

    rep = {
        "target": "org/trace-scale-demo",
        "status": "ok",
        "format": "mxfp4",
        "arch_family": "mixtral",
        "layers_scanned": 4,
        "layers_total": 4,
        "network_mb_downloaded": 12.34,
        "summary": {"zero_elem_pct": 11.2},
        "unbiased": {"effective_dead_neuron_pct": 4.28, "near_zero_rms_pct": None},
        "per_layer": [
            {"layer": 0, "dead_neuron_pct": 0.0, "effective_dead_neuron_pct": 0.0, "zero_elem_pct": 9.41},
            {"layer": 1, "dead_neuron_pct": 0.02, "effective_dead_neuron_pct": 0.02, "zero_elem_pct": 9.5},
            {"layer": 2, "dead_neuron_pct": 3.125, "effective_dead_neuron_pct": 3.125, "zero_elem_pct": 12.0},
            {"layer": 3, "dead_neuron_pct": 14.0, "effective_dead_neuron_pct": 14.0, "zero_elem_pct": 24.0},
        ],
    }
    grid, labels, _ = _build_grid_cells(rep)
    assert labels == ["L00", "L01", "L02", "L03"]
    # L00: 0% -> all dark live
    assert all(v == 0.0 for v in grid[0])
    # L01: 0.02% -> strictly 1 trace ring cell (< TRACE_THRESHOLD), zero solid cells
    assert 0.0 < grid[1][0] < TRACE_THRESHOLD
    assert all(v == 0.0 for v in grid[1][1:])
    # L02: 3.125% -> 1 solid orange dot (>= TRACE_THRESHOLD)
    assert grid[2][0] >= TRACE_THRESHOLD
    assert all(v == 0.0 for v in grid[2][1:])
    # L03: 14% -> round(0.14 * 16) = 2 solid orange dots
    assert sum(1 for v in grid[3] if v >= TRACE_THRESHOLD) == 2

    svg = render_dot_matrix_svg(rep)
    assert f"weight-xray v{__version__}" in svg
    assert "solid = ~6.25%" in svg
    assert "ring = trace &lt;3%" in svg
    assert "dark = live" in svg
    assert 'fill="#FFFFFF" stroke="#FF4D00"' in svg
    assert "\u2014" not in svg and "\u2013" not in svg

    png_path = tmp_path / "dot_preview.png"
    assert render_dot_matrix_png(rep, png_path) is True
    assert png_path.exists() and png_path.stat().st_size > 1000


def test_audit_cli_stdout_summary_and_quiet(tmp_path: Path, capsys):
    from weight_xray.cli import main as cli_main

    src = tmp_path / "audit_cli_src"
    _make_synthetic_moe(src, dtype="BF16")

    # Default verbose terminal summary
    out_v = tmp_path / "audit_out_verbose"
    assert cli_main(["audit", str(src), "--out", str(out_v), "--mode", "quick"]) == 0
    stdout_v = capsys.readouterr().out
    lines_v = [ln for ln in stdout_v.splitlines() if ln.strip()]
    assert len(lines_v) >= 6
    assert "weight-xray audit [OK]" in lines_v[0]
    assert "exact dead" in stdout_v and "eff. dead" in stdout_v and "-0 share" in stdout_v
    assert "worst layers" in stdout_v
    assert "down_proj only" in stdout_v
    assert "REPORT.md" in stdout_v and "summary.json" in stdout_v and "report.html" in stdout_v
    assert "\u2014" not in stdout_v and "\u2013" not in stdout_v

    # --quiet restores compact 1-line output
    out_q = tmp_path / "audit_out_quiet"
    assert cli_main(["audit", str(src), "--out", str(out_q), "--mode", "quick", "--quiet"]) == 0
    stdout_q = capsys.readouterr().out
    lines_q = [ln for ln in stdout_q.splitlines() if ln.strip()]
    assert len(lines_q) == 1
    assert lines_q[0].startswith("weight-xray audit [OK]")
    assert "dead=" in lines_q[0] and "png=" in lines_q[0]


def _write_q8_gguf_with_dead_columns(path: Path, rows: int = 8, cols: int = 64) -> None:
    def gguf_str(s: str) -> bytes:
        b = s.encode("utf-8")
        return struct.pack("<Q", len(b)) + b

    payload = bytearray()
    for _ in range(rows):
        for b in range(cols // 32):
            qs = np.full(32, 2, dtype=np.int8)
            if b in (0, 1):
                qs[0] = 0  # dead columns 0 and 32 across every row
            payload += struct.pack("<e", 1.0) + qs.tobytes()
    hdr = bytearray()
    hdr += b"GGUF" + struct.pack("<IQQ", 3, 1, 0)
    hdr += gguf_str("blk.0.ffn_down.weight")
    hdr += struct.pack("<I", 2) + struct.pack("<QQ", cols, rows)
    hdr += struct.pack("<IQ", 8, 0)  # Q8_0, offset 0
    hdr += bytes((32 - (len(hdr) % 32)) % 32)
    path.write_bytes(bytes(hdr) + bytes(payload))


def test_gguf_dead_columns_not_quant_blocks(tmp_path: Path):
    gpath = tmp_path / "dead_cols.gguf"
    _write_q8_gguf_with_dead_columns(gpath)
    rep = scan_target(gpath, mode="quick")
    assert rep["format"] == "gguf"
    assert rep["layers_scanned"] == 1
    # 2 dead output-channel columns out of 64; zero quant blocks must stay 0.
    assert rep["summary"]["dead_neurons"] == 2
    assert rep["summary"]["neurons"] == 64
    assert rep["summary"]["dead_neuron_pct"] == pytest.approx(3.125)
    assert rep["summary"]["zero_quant_blocks"] == 0
    assert rep["summary"]["total_quant_blocks"] == 16
    assert any("zero_quant_blocks" in c for c in rep["honest_catches"])


def test_byte_budget_strict_and_http_cap(monkeypatch):
    from http.server import BaseHTTPRequestHandler, HTTPServer
    from weight_xray.hf_range import (
        BudgetExceededError,
        ByteTracker,
        HFRangeClient,
        gb_to_cap_bytes,
    )

    tracker = ByteTracker(100)
    assert tracker.reserve(60)
    assert not tracker.reserve(50)  # strict: no allow_first bypass
    tracker.release(60)
    assert tracker.reserve(100)
    tracker.commit(100, 10)
    assert tracker.get() == 10
    assert not tracker.add_checked(91)
    assert tracker.add_checked(90)
    assert tracker.get() == 100
    with pytest.raises(ValueError):
        gb_to_cap_bytes(0)
    with pytest.raises(ValueError):
        gb_to_cap_bytes(float("nan"))
    assert gb_to_cap_bytes(0.001) == int(0.001 * (1024 ** 3))

    class _BigHandler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            body = b"x" * 1024
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format: str, *args: object) -> None:
            return

    srv = HTTPServer(("127.0.0.1", 0), _BigHandler)
    port = srv.server_address[1]
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        client = HFRangeClient("fake/repo", cap_bytes=100)
        url = f"http://127.0.0.1:{port}/weights"
        with pytest.raises(BudgetExceededError):
            client.http_get(url)
        assert client.tracker.get() == 0
        with pytest.raises(BudgetExceededError):
            client.http_get(url, 0, 199)
        assert client.tracker.get() == 0
    finally:
        srv.shutdown()
        srv.server_close()


def test_redirect_handler_strips_auth_cross_origin():
    import urllib.request
    from http.server import BaseHTTPRequestHandler, HTTPServer
    from weight_xray.hf_range import _SafeRedirectHandler

    seen: dict[str, str | None] = {}

    class _Target(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            if self.path == "/redir":
                self.send_response(302)
                self.send_header("Location", "/final_same")
                self.end_headers()
                return
            if self.path.startswith("/final"):
                seen[self.path] = self.headers.get("Authorization")
                self.send_response(200)
                self.send_header("Content-Length", "2")
                self.end_headers()
                self.wfile.write(b"ok")
                return
            self.send_response(404)
            self.end_headers()

        def log_message(self, format: str, *args: object) -> None:
            return

    target = HTTPServer(("127.0.0.1", 0), _Target)
    tport = target.server_address[1]
    threading.Thread(target=target.serve_forever, daemon=True).start()

    class _Origin(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            self.send_response(302)
            self.send_header("Location", f"http://127.0.0.1:{tport}/final_cross")
            self.end_headers()

        def log_message(self, format: str, *args: object) -> None:
            return

    origin = HTTPServer(("127.0.0.1", 0), _Origin)
    oport = origin.server_address[1]
    threading.Thread(target=origin.serve_forever, daemon=True).start()
    opener = urllib.request.build_opener(_SafeRedirectHandler())
    try:
        req = urllib.request.Request(
            f"http://127.0.0.1:{tport}/redir", headers={"Authorization": "Bearer SECRET"}
        )
        with opener.open(req, timeout=5) as r:
            assert r.read() == b"ok"
        assert seen["/final_same"] == "Bearer SECRET"

        req = urllib.request.Request(
            f"http://127.0.0.1:{oport}/cross", headers={"Authorization": "Bearer SECRET"}
        )
        with opener.open(req, timeout=5) as r:
            assert r.read() == b"ok"
        assert seen["/final_cross"] is None
    finally:
        for srv in (origin, target):
            srv.shutdown()
            srv.server_close()


def test_web_ui_rejects_csrf_and_invalid_scan_params():
    srv = create_server(host="127.0.0.1", port=0)
    port = srv.server_address[1]
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{port}/api/scan"

    def _post(body: bytes, headers: dict[str, str]) -> int:
        req = urllib.request.Request(base, data=body, headers=headers, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=5):
                return 200
        except urllib.error.HTTPError as exc:
            return int(exc.code)

    try:
        assert _post(b'{"target":"x"}', {"Content-Type": "text/plain"}) == 415
        assert (
            _post(
                b'{"target":"x"}',
                {"Content-Type": "application/json", "Origin": "http://evil.example"},
            )
            == 403
        )
        assert (
            _post(b'{"target":"x","mode":"bad"}', {"Content-Type": "application/json"})
            == 400
        )
        assert (
            _post(b'{"target":"x","max_gb":9999}', {"Content-Type": "application/json"})
            == 400
        )
        assert (
            _post(b'{"target":"x","max_gb":-1}', {"Content-Type": "application/json"})
            == 400
        )
        assert (
            _post(b'{"target":"x","max_gb":1.5}', {"Content-Type": "application/json"})
            == 200
        )
        req = urllib.request.Request(
            f"http://127.0.0.1:{port}/api/health", headers={"Host": "evil.example"}
        )
        try:
            urllib.request.urlopen(req, timeout=5)
            raise AssertionError("Expected 403 for non-loopback Host header")
        except urllib.error.HTTPError as exc:
            assert exc.code == 403
    finally:
        srv.shutdown()
        srv.server_close()


def test_prune_guard_aux_copy_and_verify_scope(tmp_path: Path):
    src = tmp_path / "src_guard"
    _make_synthetic_moe(src, dtype="BF16")
    (src / "tokenizer.json").write_text('{"version":"1"}', encoding="utf-8")
    (src / "generation_config.json").write_text('{"max_new_tokens":8}', encoding="utf-8")
    (src / "sub").mkdir()
    (src / "sub" / "chat_template.jinja").write_text("{{ messages }}", encoding="utf-8")
    (src / "pytorch_model.bin").write_bytes(b"old weights must not be copied")

    with pytest.raises(ValueError, match="same directory"):
        prune_model(src, src, mode="exact", layout="uniform", align=16)
    with pytest.raises(ValueError, match="inside the source"):
        prune_model(src, src / "out", mode="exact", layout="uniform", align=16)
    with pytest.raises(ValueError, match="parent directory"):
        prune_model(src, tmp_path, mode="exact", layout="uniform", align=16)

    out = tmp_path / "pruned_guard"
    rec = prune_model(src, out, mode="exact", layout="uniform", align=16)
    assert (out / "tokenizer.json").read_text(encoding="utf-8") == '{"version":"1"}'
    assert (out / "generation_config.json").exists()
    assert (out / "sub" / "chat_template.jinja").read_text(encoding="utf-8") == "{{ messages }}"
    assert not (out / "pytorch_model.bin").exists()
    copied_paths = {f["path"] for f in rec["copied_files"]}
    assert {"tokenizer.json", "generation_config.json", "sub/chat_template.jinja"} <= copied_paths
    assert "pytorch_model.bin" not in copied_paths

    ver = verify_pruned_model(src, out, samples=8, seed=0)
    assert ver["verification_scope"] == "mlp_block_forward_synthetic_probes"
    assert ver["full_model_logits_checked"] is False


def test_remote_quick_row_slice_preserves_axis_and_pairs(monkeypatch):
    import weight_xray.scanner as scanner_mod
    from weight_xray.hf_range import ByteTracker

    hidden, inter = 128, 128
    rng = np.random.default_rng(7)
    d = rng.standard_normal((hidden, inter)).astype(np.float32) * 0.1
    d[:, 0] = 0.0
    u = rng.standard_normal((inter, hidden)).astype(np.float32) * 0.1
    u[0, :] = 0.0
    db = f32_to_bf16_u16(d).tobytes()
    ub = f32_to_bf16_u16(u).tobytes()
    payload = db + ub
    down_key = "layers.0.mixer.experts.0.down_proj.weight"
    up_key = "layers.0.mixer.experts.0.up_proj.weight"
    meta = {
        down_key: {"dtype": "BF16", "shape": [hidden, inter], "data_offsets": [0, len(db)]},
        up_key: {"dtype": "BF16", "shape": [inter, hidden], "data_offsets": [len(db), len(db) + len(ub)]},
    }
    wm = {k: "model.safetensors" for k in meta}
    cfg = {
        "model_type": "nemotron_h",
        "hidden_size": hidden,
        "moe_intermediate_size": inter,
        "mlp_hidden_act": "relu2",
    }

    class _FakeClient:
        def __init__(self, repo_id: str, revision: str = "main", cap_bytes: int = 0, workers: int = 8, tracker=None):
            self.tracker = tracker if tracker is not None else ByteTracker(cap_bytes)
            self.workers = workers

        def fetch_index(self):
            return dict(wm), dict(cfg)

        def ensure_headers(self, shards):
            return {"model.safetensors": (0, meta)}

        def fetch_tensor_raw(self, shard, info, reserved=False):
            s0, s1 = info["data_offsets"]
            data = payload[s0:s1]
            assert self.tracker.add_checked(len(data))
            return data

        def fetch_tensor_slice_raw(self, shard, info, rel_start, rel_end, reserved=False):
            s0, _ = info["data_offsets"]
            data = payload[s0 + rel_start : s0 + rel_end]
            assert self.tracker.add_checked(len(data))
            return data

    monkeypatch.setattr(scanner_mod, "HFRangeClient", _FakeClient)
    monkeypatch.setattr(scanner_mod, "_QUICK_REMOTE_TENSOR_CAP_BYTES", 4096)
    rep = scanner_mod.scan_target("fake-org/fake-model", mode="quick", max_gb=0.01)
    assert rep["kind"] == "moe_2d"
    assert rep["row_sliced_tensors"] == 1
    assert rep["partial_row_sampling"] is True
    assert any("Row-sliced sampling" in c for c in rep["honest_catches"])
    pairs = rep["paired_up_proj_checks"]
    assert len(pairs) == 1
    pair = pairs[0]
    assert pair["up_row_sliced"] is True
    assert pair["pair_compared_over"] == "sampled_prefix_rows"
    assert pair["down_exact_dead"] == 1
    assert pair["up_exact_dead"] == 1
    assert pair["both_exact_dead"] == 1


def test_hf_token_is_not_sent_to_redirect_targets(monkeypatch):
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    from weight_xray.hf_range import HFRangeClient
    from weight_xray.net import _SafeRedirectHandler, _origin

    # Default port normalization: http://example.com == http://example.com:80
    assert _origin("http://Example.COM/a") == _origin("http://example.com:80/b")
    assert _origin("https://example.com/a") == _origin("https://example.com:443/b")
    assert _origin("https://example.com:8443/a") != _origin("https://example.com/b")

    # Verify Authorization, Proxy-Authorization, and Cookie are stripped from both headers and unredirected_hdrs.
    handler = _SafeRedirectHandler()
    orig_req = urllib.request.Request(
        "https://huggingface.co/org/repo/resolve/main/a.bin",
        headers={
            "Authorization": "Bearer secret",
            "Proxy-Authorization": "Basic proxy",
            "Cookie": "sid=123",
            "User-Agent": "weight-xray",
        },
    )
    orig_req.add_unredirected_header("Authorization", "Bearer unredir")
    orig_req.add_unredirected_header("Cookie", "u=1")
    cross = handler.redirect_request(orig_req, None, 302, "Found", {}, "https://cdn.example.invalid/blob")
    assert cross is not None
    for hdrs in (cross.headers, cross.unredirected_hdrs):
        lower_keys = {k.lower() for k in hdrs}
        assert "authorization" not in lower_keys
        assert "proxy-authorization" not in lower_keys
        assert "cookie" not in lower_keys

    same_default_port = handler.redirect_request(
        orig_req, None, 302, "Found", {}, "https://huggingface.co:443/org/repo2/resolve/main/a.bin"
    )
    assert same_default_port is not None
    assert same_default_port.get_header("Authorization") == "Bearer secret"

    seen: list[tuple[str, str, str | None]] = []

    def serve(name: str, redirects: dict[str, str]) -> ThreadingHTTPServer:
        class Handler(BaseHTTPRequestHandler):
            def do_GET(self):
                seen.append((name, self.path, self.headers.get("Authorization")))
                if self.path in redirects:
                    self.send_response(302)
                    self.send_header("Location", redirects[self.path])
                    self.end_headers()
                    return
                self.send_response(200)
                self.send_header("Content-Length", "2")
                self.end_headers()
                self.wfile.write(b"ok")

            def log_message(self, *args):
                pass

        server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        return server

    monkeypatch.setenv("HF_TOKEN", "test-token")
    for var in ("http_proxy", "HTTP_PROXY", "all_proxy", "ALL_PROXY"):
        monkeypatch.delenv(var, raising=False)
    cdn = serve("cdn", {})
    hub_redirects = {"/moved": "/same", "/file": f"http://127.0.0.1:{cdn.server_address[1]}/blob"}
    hub = serve("hub", hub_redirects)
    try:
        base = f"http://127.0.0.1:{hub.server_address[1]}"
        client = HFRangeClient("org/model", retries=1)
        assert client.http_get(base + "/moved") == b"ok"
        assert client.http_get(base + "/file") == b"ok"
    finally:
        hub.shutdown()
        cdn.shutdown()
    assert seen == [
        ("hub", "/moved", "Bearer test-token"),
        ("hub", "/same", "Bearer test-token"),
        ("hub", "/file", "Bearer test-token"),
        ("cdn", "/blob", None),
    ]


def test_silent_ipv6_route_falls_back_to_ipv4(monkeypatch):
    import socket

    from weight_xray import net

    attempts: list[tuple[int, float]] = []

    class FakeSocket:
        def __init__(self, family, kind, proto):
            self.family = family
            self.timeout = None

        def settimeout(self, value):
            self.timeout = value

        def connect(self, sockaddr):
            attempts.append((self.family, self.timeout))
            if self.family == socket.AF_INET6:
                raise TimeoutError("timed out")

        def close(self):
            pass

    v6 = (socket.AF_INET6, socket.SOCK_STREAM, 6, "", ("2001:db8::1", 443, 0, 0))
    v4 = (socket.AF_INET, socket.SOCK_STREAM, 6, "", ("192.0.2.1", 443))
    monkeypatch.setattr(net.socket, "getaddrinfo", lambda *a, **k: [v6, v6, v6, v4])
    monkeypatch.setattr(net.socket, "socket", FakeSocket)
    monkeypatch.setattr(net, "_prefer_ipv4", False)

    sock = net._connect(("example.invalid", 443), timeout=60)
    assert sock.family == socket.AF_INET
    assert sock.timeout == 60  # the read timeout is restored after connecting
    assert attempts == [(socket.AF_INET6, net.CONNECT_TIMEOUT_SEC), (socket.AF_INET, net.CONNECT_TIMEOUT_SEC)]

    attempts.clear()
    net._connect(("example.invalid", 443), timeout=60)
    assert [family for family, _ in attempts] == [socket.AF_INET]


def test_sampled_scan_states_read_share_and_uncertainty():
    from weight_xray.sampling import describe_sampling, sampling_note

    def layer(dead, sampled, total, experts=None):
        return {
            "effective_dead_neuron_pct": dead,
            "sampled_experts": sampled,
            "total_experts": total,
            "neurons": 100 * sampled,
            "expert_dead_pcts": experts or [dead] * sampled,
        }

    # 4 of 36 layers, one of 512 experts each: range from the spread between layers.
    quick = describe_sampling([layer(v, 1, 512) for v in (0.0, 10.0, 20.0, 70.0)], 36, 25.0)
    assert quick["complete"] is False
    assert quick["read_share_pct"] == round(100 * 4 / (36 * 512), 4)
    low, high = quick["dead_pct_range_95"]
    assert 0.0 <= low < 25.0 < high <= 100.0
    assert "rough 95% range" in sampling_note(quick, 25.0)

    # No spread in the sample must not turn into a certain "0.00-0.00".
    flat = describe_sampling([layer(0.0, 1, 512) for _ in range(4)], 36, 0.0)
    assert flat["dead_pct_range_95"] is None
    assert "unread part is unknown" in sampling_note(flat, 0.0)

    # All layers read, some experts each: only the spread inside layers counts.
    deep = describe_sampling([layer(v, 4, 512, [v - 1, v, v, v + 1]) for v in (0.0 + 1, 60.0)], 2, 30.5)
    assert deep["range_method"].startswith("spread between read experts")
    low, high = deep["dead_pct_range_95"]
    assert high - low < 2.0

    full = describe_sampling([layer(5.0, 8, 8), layer(7.0, 8, 8)], 2, 6.0)
    assert full["complete"] is True and full["dead_pct_range_95"] is None


def test_quick_scan_report_carries_the_sample_note(tmp_path: Path):
    from weight_xray.cli import _build_audit_summary, _render_audit_markdown

    src = tmp_path / "moe"
    src.mkdir()
    (src / "config.json").write_text(json.dumps({"model_type": "mixtral", "hidden_size": 8}), encoding="utf-8")
    tensors = {}
    for layer in range(20):
        mat = np.full((8, 16), 0x3F80, dtype=np.uint16)
        mat[:, : layer % 4] = 0
        for expert in range(6):
            tensors[f"model.layers.{layer}.block_sparse_moe.experts.{expert}.w2.weight"] = (mat, "BF16")
    write_safetensors_file(src / "model.safetensors", tensors)

    rep = scan_target(src, mode="quick")
    assert rep["sampling"]["complete"] is False
    assert rep["sampling"]["layers_total"] == 20
    assert rep["honest_catches"][0].startswith("Sample, not a full count:")
    markdown = _render_audit_markdown(_build_audit_summary(rep))
    assert "| Read Share (sample) |" in markdown
    assert "rough 95% range" in markdown

    exact = scan_target(src, mode="exhaustive")
    assert exact["sampling"]["complete"] is True
    assert not any("Sample, not a full count" in c for c in exact["honest_catches"])


def _write_q8_gguf_custom(path: Path, rows: int, cols: int, partial_zero_col: bool = False) -> None:
    def gguf_str(s: str) -> bytes:
        b = s.encode("utf-8")
        return struct.pack("<Q", len(b)) + b

    n_blocks_row = cols // 32
    # Build one reusable live block and row payload via numpy for speed
    base_row = np.empty((n_blocks_row, 34), dtype=np.uint8)
    base_row[:, 0:2] = np.frombuffer(struct.pack("<e", 1.0), dtype=np.uint8)
    base_row[:, 2:] = 2  # int8(2)
    payload = bytearray()
    for r in range(rows):
        row_buf = base_row.copy()
        row_buf[0, 2] = 0  # col 0 dead across all rows
        if partial_zero_col and r < rows // 2:
            row_buf[0, 3] = 0  # col 1 zero only in first half of rows
        payload += row_buf.tobytes()

    hdr = bytearray()
    hdr += b"GGUF" + struct.pack("<IQQ", 3, 1, 0)
    hdr += gguf_str("blk.0.ffn_down.weight")
    hdr += struct.pack("<I", 2) + struct.pack("<QQ", cols, rows)
    hdr += struct.pack("<IQ", 8, 0)  # Q8_0, offset 0
    hdr += bytes((32 - (len(hdr) % 32)) % 32)
    path.write_bytes(bytes(hdr) + bytes(payload))


def test_gguf_quick_mode_8_row_floor_and_low_row_catch(tmp_path: Path):
    # 1. Wide layer (row_bytes = 34,816 B > 32 KiB): quick mode must sample 8 rows (not 1-2).
    p_wide = tmp_path / "wide_32k.gguf"
    _write_q8_gguf_custom(p_wide, rows=12, cols=32768, partial_zero_col=True)
    rep_wide = scan_target(p_wide, mode="quick")
    assert rep_wide["layers_scanned"] == 1
    assert rep_wide["per_layer"][0]["sampled_rows"] == 8
    assert rep_wide["summary"]["dead_neurons"] == 1
    assert not any("Low GGUF row coverage" in c for c in rep_wide["honest_catches"])

    # 2. Extra-wide row > 64 KiB (row_bytes = 69,632 B): must NOT be skipped and must sample 8 rows.
    p_gt64k = tmp_path / "wide_64k.gguf"
    _write_q8_gguf_custom(p_gt64k, rows=10, cols=65536)
    rep_gt64k = scan_target(p_gt64k, mode="quick")
    assert rep_gt64k["layers_scanned"] == 1
    assert rep_gt64k["per_layer"][0]["sampled_rows"] == 8
    assert rep_gt64k["summary"]["dead_neurons"] == 1

    # 3. Ultra-wide row > 128 KiB (row_bytes = 278,528 B): 1 MiB ceiling caps to 3 rows (< 8) -> honest catch.
    p_giant = tmp_path / "giant_256k.gguf"
    _write_q8_gguf_custom(p_giant, rows=10, cols=262144)
    rep_giant = scan_target(p_giant, mode="quick")
    assert rep_giant["layers_scanned"] == 1
    assert rep_giant["per_layer"][0]["sampled_rows"] == 3
    assert any("Low GGUF row coverage" in c for c in rep_giant["honest_catches"])


def test_pruner_hardening_git_symlinks_file_overlap_and_mixed_fp8(tmp_path: Path):
    # 1. Auxiliary copy skips .git/ and external symlinks, but allows HF cache blobs/ symlinks.
    hf_repo = tmp_path / "models--org--demo"
    blobs = hf_repo / "blobs"
    blobs.mkdir(parents=True)
    blob_tok = blobs / "sha256_tokenizer"
    blob_tok.write_text('{"hf_blob": true}', encoding="utf-8")

    outside = tmp_path / "outside_secret.txt"
    outside.write_text("TOP_SECRET", encoding="utf-8")

    snap = hf_repo / "snapshots" / "rev1"
    _make_synthetic_moe(snap, dtype="BF16")
    (snap / ".git").mkdir()
    (snap / ".git" / "config").write_text("[core]\n", encoding="utf-8")
    (snap / "tokenizer.json").symlink_to(blob_tok)
    (snap / "leak.txt").symlink_to(outside)

    # 2. --out overlap checked against Path(root).resolve() even when passed a .safetensors file path.
    st_file = snap / "model.safetensors"
    with pytest.raises(ValueError, match="same directory"):
        prune_model(st_file, snap, mode="exact", layout="uniform", align=16)
    with pytest.raises(ValueError, match="inside the source"):
        prune_model(st_file, snap / "nested_out", mode="exact", layout="uniform", align=16)
    with pytest.raises(ValueError, match="parent directory"):
        prune_model(st_file, hf_repo, mode="exact", layout="uniform", align=16)

    out = tmp_path / "pruned_clean"
    rec = prune_model(st_file, out, mode="exact", layout="uniform", align=16)
    copied = {f["path"] for f in rec["copied_files"]}
    assert "tokenizer.json" in copied
    assert (out / "tokenizer.json").read_text(encoding="utf-8") == '{"hf_blob": true}'
    assert not (out / ".git").exists()
    assert not (out / "leak.txt").exists()
    assert ".git/config" not in copied
    assert "leak.txt" not in copied

    # 3. Per-layer FP8 refusal on layer 1 (layer 0 is BF16) for dense, moe_2d, and moe_3d.
    bf_d = np.full((16, 32), 0x3F80, dtype=np.uint16)
    fp8_d = np.full((16, 32), 0x38, dtype=np.uint8)

    dense_mix = tmp_path / "dense_mixed_fp8"
    dense_mix.mkdir()
    (dense_mix / "config.json").write_text(json.dumps({"model_type": "llama", "hidden_size": 16}), encoding="utf-8")
    write_safetensors_file(
        dense_mix / "model.safetensors",
        {
            "model.layers.0.mlp.down_proj.weight": (bf_d, "BF16"),
            "model.layers.1.mlp.down_proj.weight": (fp8_d, "F8_E4M3"),
        },
    )
    with pytest.raises(ValueError, match="FP8-quantized"):
        prune_model(dense_mix, tmp_path / "dense_mix_out", layout="uniform", align=16, dry_run=True)

    moe2d_mix = tmp_path / "moe2d_mixed_fp8"
    moe2d_mix.mkdir()
    (moe2d_mix / "config.json").write_text(json.dumps({"model_type": "mixtral", "hidden_size": 16}), encoding="utf-8")
    write_safetensors_file(
        moe2d_mix / "model.safetensors",
        {
            "model.layers.0.block_sparse_moe.experts.0.w2.weight": (bf_d, "BF16"),
            "model.layers.1.block_sparse_moe.experts.0.w2.weight": (fp8_d, "F8_E5M2"),
        },
    )
    with pytest.raises(ValueError, match="FP8-quantized"):
        prune_model(moe2d_mix, tmp_path / "moe2d_mix_out", layout="uniform", align=16, dry_run=True)

    moe3d_mix = tmp_path / "moe3d_mixed_fp8"
    moe3d_mix.mkdir()
    (moe3d_mix / "config.json").write_text(json.dumps({"model_type": "qwen2_moe", "hidden_size": 16}), encoding="utf-8")
    write_safetensors_file(
        moe3d_mix / "model.safetensors",
        {
            "model.layers.0.mlp.experts.down_proj.weight": (np.stack([bf_d, bf_d], axis=0), "BF16"),
            "model.layers.1.mlp.experts.down_proj.weight": (np.stack([fp8_d, fp8_d], axis=0), "F8_E4M3"),
        },
    )
    with pytest.raises(ValueError, match="FP8-quantized"):
        prune_model(moe3d_mix, tmp_path / "moe3d_mix_out", layout="uniform", align=16, dry_run=True)


def test_web_ui_host_allowed_rejects_at_and_slash():
    import http.client

    srv = create_server(host="127.0.0.1", port=0)
    port = srv.server_address[1]
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        for bad_host in (
            f"evil.example@127.0.0.1:{port}",
            f"127.0.0.1:{port}/evil",
            "127.0.0.1\\evil",
            "evil.example",
        ):
            conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
            conn.putrequest("GET", "/api/health", skip_host=True)
            conn.putheader("Host", bad_host)
            conn.endheaders()
            resp = conn.getresponse()
            resp.read()
            conn.close()
            assert resp.status == 403, f"Expected 403 for Host={bad_host!r}, got {resp.status}"

        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
        conn.putrequest("GET", "/api/health", skip_host=True)
        conn.putheader("Host", f"127.0.0.1:{port}")
        conn.endheaders()
        resp = conn.getresponse()
        resp.read()
        conn.close()
        assert resp.status == 200
    finally:
        srv.shutdown()
        srv.server_close()


def test_cli_audit_handles_budget_exceeded_cleanly(tmp_path: Path, monkeypatch, capsys):
    import weight_xray.cli as cli_mod
    from weight_xray.hf_range import BudgetExceededError

    def _boom(**kwargs):
        raise BudgetExceededError(cap_bytes=1024, requested=4096)

    monkeypatch.setattr(cli_mod, "scan_target", _boom)
    out = tmp_path / "audit_budget"
    rc = cli_mod.main(["audit", "org/huge-model", "--out", str(out), "--max-gb", "0.001"])
    assert rc == 0
    stdout = capsys.readouterr().out
    assert "BUDGET_EXCEEDED" in stdout
    summary = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    assert summary["status"] == "budget_exceeded"
    assert "budget exceeded" in (summary["error"] or "").lower()
    assert (out / "REPORT.md").exists()
    assert (out / "report.html").exists()
    assert (out / "dot_matrix.svg").exists()


def test_trellis_sibling_fetches_respect_byte_tracker(monkeypatch):
    import weight_xray.scanner as scanner_mod
    from weight_xray.hf_range import BudgetExceededError, ByteTracker

    trellis = np.ones((4, 16), dtype=np.uint16).tobytes()  # 128 B
    svh = np.ones(64, dtype=np.float16).tobytes()          # 128 B
    suh = np.ones(64, dtype=np.float16).tobytes()          # 128 B
    scale = np.ones(64, dtype=np.float16).tobytes()        # 128 B
    blobs = {
        "model.layers.0.mlp.down_proj.trellis": (trellis, "U16", [4, 16]),
        "model.layers.0.mlp.down_proj.svh": (svh, "F16", [64]),
        "model.layers.0.mlp.down_proj.suh": (suh, "F16", [64]),
        "model.layers.0.mlp.down_proj.scale": (scale, "F16", [64]),
    }
    payload = bytearray()
    meta: dict[str, dict[str, object]] = {}
    for k, (raw, dt, shp) in blobs.items():
        s0 = len(payload)
        payload += raw
        meta[k] = {"dtype": dt, "shape": shp, "data_offsets": [s0, len(payload)]}
    wm = {k: "model.safetensors" for k in meta}
    cfg = {"quantization_config": {"quant_method": "exl3"}}
    fetched: list[str] = []

    class _FakeTrellisClient:
        def __init__(self, repo_id: str, revision: str = "main", cap_bytes: int = 0, workers: int = 8, tracker=None):
            # Strict 200-byte cap: fits .trellis alone (128 B), NOT .trellis + siblings (512 B)
            self.tracker = tracker if tracker is not None else ByteTracker(200)
            self.workers = workers

        def fetch_index(self):
            return dict(wm), dict(cfg)

        def ensure_headers(self, shards):
            return {"model.safetensors": (0, meta)}

        def fetch_tensor_raw(self, shard, info, reserved=False):
            s0, s1 = info["data_offsets"]
            data = bytes(payload[s0:s1])
            if not self.tracker.add_checked(len(data)):
                raise BudgetExceededError(self.tracker.cap, len(data))
            fetched.append(f"{s0}:{s1}")
            return data

    monkeypatch.setattr(scanner_mod, "HFRangeClient", _FakeTrellisClient)
    with pytest.raises(BudgetExceededError):
        scanner_mod.scan_target("fake-org/exl3-tight", mode="quick", max_gb=0.001)
    assert fetched == []
