"""Deterministic CPU unit tests for U8/I8/F8_E8M0 UE8M0 FP8 block-scale decoding."""

from __future__ import annotations

import json
from pathlib import Path
import struct
import warnings

import numpy as np
import pytest

from weight_xray.formats import (
    analyze_tensor,
    decode_scale_array,
    decode_ue8m0_to_f32,
    dequant_mxfp4,
    f32_to_bf16_u16,
    quant_mxfp4_rows,
)
from weight_xray.gguf import decode_gguf_blocks, decode_gguf_to_f32
from weight_xray.health import (
    _decode_scale_array,
    decode_fp8_exact,
    decode_tensor_to_f32,
    inspect_raw_corruption,
    run_health_suite,
)
from weight_xray.safetensors_io import write_safetensors_file
from weight_xray.scanner import scan_target


def test_ue8m0_exponent_edges_and_zero_overflow_warnings():
    """Verify exact OCP UE8M0 mapping across 0, 127, 128, 254, and 255 (0xFF -> NaN) with no warnings."""
    edge_u8 = np.array([0, 1, 114, 127, 128, 254, 255], dtype=np.uint8)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        sc = decode_ue8m0_to_f32(edge_u8)
        sc_u8 = decode_scale_array(edge_u8.tobytes(), "U8", edge_u8.shape)
        sc_i8 = decode_scale_array(edge_u8.view(np.int8).tobytes(), "I8", edge_u8.shape)
        sc_e8m0 = decode_scale_array(edge_u8.tobytes(), "F8_E8M0", edge_u8.shape)
        sc_health = _decode_scale_array(edge_u8.tobytes(), "U8", edge_u8.shape)
    assert caught == [], f"Unexpected runtime warnings: {[str(w.message) for w in caught]}"

    assert sc_u8 is not None and sc_i8 is not None and sc_e8m0 is not None and sc_health is not None
    for arr in (sc, sc_u8, sc_i8, sc_e8m0, sc_health):
        assert arr.dtype == np.float32
        assert arr[0] == np.ldexp(np.float32(1.0), -127)
        assert arr[0] > 0.0  # Exact float32 subnormal 2^-127, not flushed to 0
        assert arr[1] == np.ldexp(np.float32(1.0), -126)
        assert arr[2] == pytest.approx(2.0 ** -13, rel=0, abs=0)
        assert arr[3] == 1.0
        assert arr[4] == 2.0
        assert arr[5] == np.ldexp(np.float32(1.0), 127)
        assert np.isfinite(arr[5])
        assert np.isnan(arr[6])


def test_fp8_u8_ue8m0_block_scales_1x32_and_128x128_e4m3_and_e5m2():
    """Verify F8_E4M3 and F8_E5M2 dequantization with U8/I8/F8_E8M0 [1, 32] and [128, 128] scales."""
    # [1, 32] layout (GLM-5.4 / OCP MXFP8): shape [4, 64], scale shape [4, 2]
    # E4M3 0x38 = 1.0, 0x40 = 2.0; E5M2 0x3C = 1.0, 0x40 = 2.0
    for fp8_dt, code_one, code_two in (("F8_E4M3", 0x38, 0x40), ("F8_E5M2", 0x3C, 0x40)):
        w_u8 = np.full((4, 64), code_one, dtype=np.uint8)
        w_u8[:3, 32:] = code_two
        # Block 0 scale: 2^-13 (u8=114, matches GLM-5.4 ~1/8192); Block 1 scale: 2^-10 (u8=117)
        # Row 3 tests exact UE8M0 edges 0 (2^-127) and 254 (2^127) multiplied by 1.0 (no overflow).
        sc_u8 = np.array([[114, 117], [127, 128], [126, 129], [0, 254]], dtype=np.uint8)

        for sc_dt in ("U8", "I8", "F8_E8M0"):
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                dec = decode_tensor_to_f32(
                    w_u8.tobytes(),
                    fp8_dt,
                    w_u8.shape,
                    scale_raw=sc_u8.tobytes(),
                    scale_dtype=sc_dt,
                    scale_shape=sc_u8.shape,
                )
            assert caught == []
            assert dec is not None
            assert dec.shape == (4, 64)
            # Verify dequantization direction is w_fp8 * scale (multiplier)
            assert np.allclose(dec[0, :32], 1.0 * (2.0 ** -13), rtol=0, atol=0)
            assert np.allclose(dec[0, 32:], 2.0 * (2.0 ** -10), rtol=0, atol=0)
            assert np.allclose(dec[1, :32], 1.0, rtol=0, atol=0)
            assert np.allclose(dec[1, 32:], 4.0, rtol=0, atol=0)
            assert np.allclose(dec[2, :32], 0.5, rtol=0, atol=0)
            assert np.allclose(dec[2, 32:], 8.0, rtol=0, atol=0)
            assert np.all(dec[3, :32] == np.ldexp(np.float32(1.0), -127))
            assert np.all(dec[3, 32:] == np.ldexp(np.float32(1.0), 127))
            assert np.all(np.isfinite(dec[3]))

    # [128, 128] layout (DeepSeek-style 2D block): shape [256, 256], scale shape [2, 2]
    w_ds = np.full((256, 256), 0x38, dtype=np.uint8)  # 1.0 in F8_E4M3
    sc_ds = np.array([[120, 121], [122, 123]], dtype=np.uint8)
    dec_ds = decode_tensor_to_f32(
        w_ds.tobytes(),
        "F8_E4M3",
        w_ds.shape,
        scale_raw=sc_ds.tobytes(),
        scale_dtype="U8",
        scale_shape=sc_ds.shape,
    )
    assert dec_ds is not None
    assert np.allclose(dec_ds[:128, :128], 2.0 ** -7)
    assert np.allclose(dec_ds[:128, 128:], 2.0 ** -6)
    assert np.allclose(dec_ds[128:, :128], 2.0 ** -5)
    assert np.allclose(dec_ds[128:, 128:], 2.0 ** -4)


def test_fp8_ue8m0_non_divisible_dimensions_and_1d_per_tensor_scales():
    """Verify block broadcasting + slicing on non-divisible shapes, plus 1D row/col and scalar scales."""
    # Non-divisible [1, 32] layout: 50 cols (even, divisible by 2 -> must still use 32-col blocks!)
    w_50 = np.full((4, 50), 0x38, dtype=np.uint8)  # 1.0
    sc_50 = np.array([[126, 128]] * 4, dtype=np.uint8)  # 0.5 for cols 0..31, 2.0 for cols 32..49
    dec_50 = decode_tensor_to_f32(
        w_50.tobytes(), "F8_E4M3", w_50.shape, sc_50.tobytes(), "U8", sc_50.shape
    )
    assert dec_50 is not None
    assert np.allclose(dec_50[:, :32], 0.5)
    assert np.allclose(dec_50[:, 32:], 2.0)

    # Non-divisible [1, 32] layout: 45 cols (odd, not divisible by 2)
    w_45 = np.full((3, 45), 0x38, dtype=np.uint8)
    sc_45 = np.array([[125, 129]] * 3, dtype=np.uint8)  # 0.25 for cols 0..31, 4.0 for cols 32..44
    dec_45 = decode_tensor_to_f32(
        w_45.tobytes(), "F8_E4M3", w_45.shape, sc_45.tobytes(), "U8", sc_45.shape
    )
    assert dec_45 is not None
    assert np.allclose(dec_45[:, :32], 0.25)
    assert np.allclose(dec_45[:, 32:], 4.0)

    # Non-divisible [128, 128] layout: [150, 150] with [2, 2] scales
    w_150 = np.full((150, 150), 0x38, dtype=np.uint8)
    sc_150 = np.array([[126, 127], [128, 129]], dtype=np.uint8)
    dec_150 = decode_tensor_to_f32(
        w_150.tobytes(), "F8_E4M3", w_150.shape, sc_150.tobytes(), "U8", sc_150.shape
    )
    assert dec_150 is not None
    assert np.allclose(dec_150[:128, :128], 0.5)
    assert np.allclose(dec_150[:128, 128:], 1.0)
    assert np.allclose(dec_150[128:, :128], 2.0)
    assert np.allclose(dec_150[128:, 128:], 4.0)

    # 1D row scale, 1D col scale, and scalar per-tensor scale
    w_rect = np.full((4, 6), 0x38, dtype=np.uint8)
    row_sc = np.array([126, 127, 128, 129], dtype=np.uint8)
    dec_row = decode_tensor_to_f32(
        w_rect.tobytes(), "F8_E4M3", w_rect.shape, row_sc.tobytes(), "U8", row_sc.shape
    )
    assert dec_row is not None
    assert np.allclose(dec_row[:, 0], [0.5, 1.0, 2.0, 4.0])

    col_sc = np.array([125, 126, 127, 128, 129, 130], dtype=np.uint8)
    dec_col = decode_tensor_to_f32(
        w_rect.tobytes(), "F8_E4M3", w_rect.shape, col_sc.tobytes(), "U8", col_sc.shape
    )
    assert dec_col is not None
    assert np.allclose(dec_col[0, :], [0.25, 0.5, 1.0, 2.0, 4.0, 8.0])

    scalar_sc = np.array([124], dtype=np.uint8)  # 2^-3 = 0.125
    dec_scalar = decode_tensor_to_f32(
        w_rect.tobytes(), "F8_E4M3", w_rect.shape, scalar_sc.tobytes(), "U8", ()
    )
    assert dec_scalar is not None
    assert np.allclose(dec_scalar, 0.125)


def test_fp8_mismatched_and_missing_scales_graceful():
    """Verify mismatched scale shapes, truncated scale buffers, and missing scales never crash."""
    w = np.full((8, 32), 0x38, dtype=np.uint8)  # 1.0 in F8_E4M3
    raw_ref = decode_fp8_exact(w, "F8_E4M3")

    # Missing scale -> raw decoded FP8
    dec_none = decode_tensor_to_f32(w.tobytes(), "F8_E4M3", w.shape)
    assert dec_none is not None and np.array_equal(dec_none, raw_ref)

    # Mismatched larger scale dim (scale cols 64 > weight cols 32) -> graceful fallback
    sc_too_big = np.full((8, 64), 120, dtype=np.uint8)
    dec_big = decode_tensor_to_f32(
        w.tobytes(), "F8_E4M3", w.shape, sc_too_big.tobytes(), "U8", sc_too_big.shape
    )
    assert dec_big is not None and np.array_equal(dec_big, raw_ref)

    # Impossible block ratio (weight dim 5, scale dim 4 -> no integer B has ceil(5/B) == 4)
    w_5 = np.full((5, 32), 0x38, dtype=np.uint8)
    sc_4 = np.full((4, 1), 120, dtype=np.uint8)
    dec_imp = decode_tensor_to_f32(
        w_5.tobytes(), "F8_E4M3", w_5.shape, sc_4.tobytes(), "U8", sc_4.shape
    )
    assert dec_imp is not None and np.array_equal(dec_imp, decode_fp8_exact(w_5, "F8_E4M3"))

    # Truncated scale buffer -> graceful fallback
    dec_trunc = decode_tensor_to_f32(
        w.tobytes(), "F8_E4M3", w.shape, b"\x7f\x7f", "U8", (8, 2)
    )
    assert dec_trunc is not None and np.array_equal(dec_trunc, raw_ref)

    # analyze_tensor with mismatched scale shape sets matched_shape=False and does not crash
    rec_mis = analyze_tensor(
        w.tobytes(),
        "F8_E4M3",
        w.shape,
        out_axis=0,
        scale_raw=sc_too_big.tobytes(),
        scale_dtype="U8",
        scale_shape=sc_too_big.shape,
    )
    assert rec_mis["scale_stats"]["matched_shape"] is False
    assert "near_stats" not in rec_mis


def test_fp8_audit_and_health_e2e_with_u8_ue8m0_scales(tmp_path: Path):
    """Verify both audit (formats/scanner) and health apply U8 UE8M0 scales on MXFP8 checkpoints."""
    # Construct a GLM-5.4-like MXFP8 tensor: raw FP8 ~128..192, UE8M0 scale = 2^-13 (u8=114) -> ~0.0156..0.0234
    # E4M3 codes: 0x70 = 128.0, 0x74 = 192.0, 0xF0 = -128.0, 0xF4 = -192.0
    rng = np.random.default_rng(42)
    fp8_pool = np.array([0x70, 0x72, 0x74, 0xF0, 0xF2, 0xF4], dtype=np.uint8)
    w_proj = rng.choice(fp8_pool, size=(64, 64))
    sc_proj = np.full((64, 2), 114, dtype=np.uint8)  # 2^-13 = 1/8192

    # 1. Verify raw vs scaled RMS mirrors GLM-5.4 (~143 -> ~0.018)
    raw_f32 = decode_fp8_exact(w_proj, "F8_E4M3")
    dec_f32 = decode_tensor_to_f32(
        w_proj.tobytes(), "F8_E4M3", w_proj.shape, sc_proj.tobytes(), "U8", sc_proj.shape
    )
    assert dec_f32 is not None
    raw_rms = float(np.sqrt(np.mean(raw_f32 * raw_f32)))
    dec_rms = float(np.sqrt(np.mean(dec_f32 * dec_f32)))
    assert 100.0 < raw_rms < 200.0
    assert dec_rms == pytest.approx(raw_rms * (2.0 ** -13), rel=1e-6)
    assert 0.01 < dec_rms < 0.03

    # 2. Verify analyze_tensor zero-scale effective-dead + dequantized near_stats on FP8+U8
    w_down = rng.choice(fp8_pool, size=(64, 64))
    sc_down = np.full((64, 2), 114, dtype=np.uint8)
    sc_down[:, 0] = 0x00  # First 32 cols have zero-scale block (2^-127)
    rec = analyze_tensor(
        w_down.tobytes(),
        "F8_E4M3",
        w_down.shape,
        out_axis=0,
        scale_raw=sc_down.tobytes(),
        scale_dtype="U8",
        scale_shape=sc_down.shape,
    )
    assert rec["dead_neurons"] == 0
    assert rec["effective_dead_neurons"] == 32
    assert rec["scale_stats"]["matched_shape"] is True
    assert rec["scale_stats"]["zero_scale_blocks"] == 64
    assert "near_stats" in rec
    assert rec["near_stats"]["rms_lt_thresh"] == 32

    # 3. Verify 0xFF NaN scale in inspect_raw_corruption and analyze_tensor with zero warnings
    sc_nan = np.full((64, 2), 114, dtype=np.uint8)
    sc_nan[0, 1] = 0xFF
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        corr = inspect_raw_corruption(
            w_down.tobytes(), "F8_E4M3", w_down.shape, sc_nan.tobytes(), "U8", sc_nan.shape
        )
        rec_nan = analyze_tensor(
            w_down.tobytes(),
            "F8_E4M3",
            w_down.shape,
            out_axis=0,
            scale_raw=sc_nan.tobytes(),
            scale_dtype="U8",
            scale_shape=sc_nan.shape,
        )
    assert caught == []
    assert corr["nonfinite_scale_blocks"] == 1
    assert rec_nan["near_stats"]["rms_lt_thresh"] == 0

    # 4. End-to-end local MXFP8 checkpoint: both scan_model (audit) and run_health_suite
    ckpt = tmp_path / "mxfp8_ckpt"
    ckpt.mkdir()
    cfg = {
        "model_type": "llama",
        "hidden_size": 64,
        "intermediate_size": 64,
        "num_hidden_layers": 1,
        "num_attention_heads": 4,
        "num_key_value_heads": 4,
        "quantization_config": {
            "quant_method": "mxfp8",
            "fmt": "e4m3",
            "scale_fmt": "ue8m0",
            "weight_block_size": [1, 32],
        },
    }
    (ckpt / "config.json").write_text(json.dumps(cfg), encoding="utf-8")

    # Inject a scale-driven outlier in block 0 of row 0 of o_proj:
    # Unscaled FP8 values are uniform (~160), so unscaled spike ratio is ~1.2x.
    # Setting sc_o[0, 0] = 123 (2^-4 = 0.0625, 512x larger than 2^-13) creates a real
    # scale-driven outlier channel that is ONLY visible when U8 UE8M0 scales are applied!
    w_o = rng.choice(fp8_pool, size=(64, 64))
    sc_o = np.full((64, 2), 114, dtype=np.uint8)
    sc_o[0, 0] = 123  # 512x scale spike on row 0, cols 0..31

    write_safetensors_file(
        ckpt / "model.safetensors",
        {
            "model.embed_tokens.weight": (f32_to_bf16_u16(rng.standard_normal((128, 64)).astype(np.float32) * 0.05), "BF16"),
            "lm_head.weight": (f32_to_bf16_u16(rng.standard_normal((128, 64)).astype(np.float32) * 0.05), "BF16"),
            "model.norm.weight": (f32_to_bf16_u16(np.ones(64, dtype=np.float32)), "BF16"),
            "model.layers.0.input_layernorm.weight": (f32_to_bf16_u16(np.ones(64, dtype=np.float32)), "BF16"),
            "model.layers.0.self_attn.o_proj.weight": (w_o, "F8_E4M3"),
            "model.layers.0.self_attn.o_proj.weight_scale_inv": (sc_o, "U8"),
            "model.layers.0.mlp.down_proj.weight": (w_down, "F8_E4M3"),
            "model.layers.0.mlp.down_proj.weight_scale_inv": (np.full((64, 2), 114, dtype=np.uint8), "U8"),
        },
    )

    hrep = run_health_suite(ckpt, mode="quick")
    assert hrep["status"] == "ok"
    assert hrep["format"] == "mxfp8"
    # With U8 UE8M0 scales applied, o_proj's 512x scale spike is detected by both
    # outliers (FAIL, spike > 100x) and effective_rank (FAIL, stable_rank collapses to ~1.0),
    # whereas unscaled raw FP8 would falsely report PASS (~1.2x spike, high rank).
    assert hrep["checks"]["outliers"]["status"] == "FAIL"
    assert hrep["checks"]["outliers"]["metrics"]["max_spike_ratio"] > 100.0
    assert hrep["checks"]["effective_rank"]["status"] == "FAIL"
    assert hrep["checks"]["effective_rank"]["metrics"]["min_stable_rank"] < 2.0
    assert hrep["checks"]["quant_corruption"]["status"] == "PASS"

    # Also verify a clean uniformly scaled MXFP8 checkpoint passes all active health checks
    ckpt_ok = tmp_path / "mxfp8_ckpt_ok"
    ckpt_ok.mkdir()
    (ckpt_ok / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
    write_safetensors_file(
        ckpt_ok / "model.safetensors",
        {
            "model.embed_tokens.weight": (f32_to_bf16_u16(rng.standard_normal((128, 64)).astype(np.float32) * 0.05), "BF16"),
            "lm_head.weight": (f32_to_bf16_u16(rng.standard_normal((128, 64)).astype(np.float32) * 0.05), "BF16"),
            "model.norm.weight": (f32_to_bf16_u16(np.ones(64, dtype=np.float32)), "BF16"),
            "model.layers.0.input_layernorm.weight": (f32_to_bf16_u16(np.ones(64, dtype=np.float32)), "BF16"),
            "model.layers.0.self_attn.o_proj.weight": (w_o, "F8_E4M3"),
            "model.layers.0.self_attn.o_proj.weight_scale_inv": (np.full((64, 2), 114, dtype=np.uint8), "U8"),
            "model.layers.0.mlp.down_proj.weight": (w_down, "F8_E4M3"),
            "model.layers.0.mlp.down_proj.weight_scale_inv": (np.full((64, 2), 114, dtype=np.uint8), "U8"),
        },
    )
    hrep_ok = run_health_suite(ckpt_ok, mode="quick")
    assert hrep_ok["format"] == "mxfp8"
    assert hrep_ok["checks"]["outliers"]["status"] == "PASS"
    assert hrep_ok["checks"]["effective_rank"]["status"] == "PASS"
    assert hrep_ok["checks"]["quant_corruption"]["status"] == "PASS"
    assert hrep_ok["overall_status"] == "PASS"

    arep = scan_target(ckpt, mode="quick")
    assert arep["format"] == "mxfp8"
    assert arep["weight_dtype"] == "MXFP8 (F8_E4M3+UE8M0)"
    assert arep["unbiased"]["near_zero_rms_pct"] == 0.0
    assert arep["summary"]["scale_stats"]["sample_scale_dtype"] == "U8"


def test_regression_f32_bf16_f16_f8_e8m0_gguf_mxfp4_unchanged():
    """Confirm zero regressions on F32, BF16, F16, F8_E8M0, GGUF MXFP4, and safetensors MXFP4."""
    w_fp8 = np.full((4, 32), 0x38, dtype=np.uint8)  # 1.0 in F8_E4M3

    # F32, F16, BF16, F8_E8M0 scales on FP8
    sc_f32 = np.array([[0.25], [0.5], [1.0], [2.0]], dtype=np.float32)
    sc_f16 = sc_f32.astype(np.float16)
    sc_bf16 = f32_to_bf16_u16(sc_f32)
    sc_e8m0 = np.array([[125], [126], [127], [128]], dtype=np.uint8)

    for raw_s, sdt in (
        (sc_f32.tobytes(), "F32"),
        (sc_f16.tobytes(), "F16"),
        (sc_bf16.tobytes(), "BF16"),
        (sc_e8m0.tobytes(), "F8_E8M0"),
    ):
        dec = decode_tensor_to_f32(w_fp8.tobytes(), "F8_E4M3", w_fp8.shape, raw_s, sdt, (4, 1))
        assert dec is not None
        assert np.allclose(dec[:, 0], [0.25, 0.5, 1.0, 2.0])

    # Safetensors MXFP4 round-trip + 0xFF NaN guard without warnings
    rng = np.random.default_rng(77)
    mat = rng.standard_normal((4, 64)).astype(np.float32) * 0.25
    packed, s_u8 = quant_mxfp4_rows(mat)
    deq = dequant_mxfp4(packed, s_u8)
    dec_mx = decode_tensor_to_f32(
        packed.tobytes(), "U8", packed.shape, s_u8.tobytes(), "U8", s_u8.shape
    )
    assert dec_mx is not None
    assert np.allclose(dec_mx, deq, rtol=1e-6, atol=1e-6)

    s_with_ff = s_u8.copy()
    s_with_ff[0, 0] = 0xFF
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        deq_ff = dequant_mxfp4(packed, s_with_ff)
        dec_ff = decode_tensor_to_f32(
            packed.tobytes(), "U8", packed.shape, s_with_ff.tobytes(), "U8", s_with_ff.shape
        )
    assert caught == []
    assert dec_ff is not None
    assert np.all(np.isnan(deq_ff[0, :32]))
    assert np.all(np.isnan(dec_ff[0, :32]))
    assert np.all(np.isfinite(dec_ff[0, 32:]))

    # GGUF MXFP4 with 0xFF block: decode_gguf_to_f32 and decode_gguf_blocks emit zero warnings
    qs = np.full((16,), 0x22, dtype=np.uint8)
    blk_ok = bytes([127]) + qs.tobytes()
    blk_ff = bytes([0xFF]) + qs.tobytes()
    with warnings.catch_warnings(record=True) as caught_g:
        warnings.simplefilter("always")
        gvals, gmeta = decode_gguf_to_f32(blk_ok + blk_ff, "MXFP4")
        gblk = decode_gguf_blocks(blk_ok + blk_ff, "MXFP4")
    assert caught_g == []
    assert gmeta == {"total_blocks": 2, "zero_scale_blocks": 0, "nonfinite_scale_blocks": 1}
    assert np.all(np.isfinite(gvals[:32]))
    assert np.all(np.isnan(gvals[32:]))
    assert gblk["total_blocks"] == 2
