"""Comprehensive CPU-only unit tests for weight-xray v0.3 7-scan forensic health suite."""

from __future__ import annotations

import json
from pathlib import Path
import struct

import numpy as np
import pytest

from weight_xray.cli import main as cli_main
from weight_xray.formats import f32_to_bf16_u16, quant_mxfp4_rows
from weight_xray.health import (
    CARD_CLASSES_GB,
    analyze_norm_gamma_vector,
    analyze_outliers_matrix,
    analyze_router_matrix,
    compute_vram_fit_receipt,
    decode_fp8_exact,
    inspect_raw_corruption,
    randomized_svd_rank,
    render_health_markdown,
    run_health_suite,
)
from weight_xray.safetensors_io import write_safetensors_file


def _make_healthy_moe_checkpoint(root: Path, include_aux: bool = False) -> None:
    root.mkdir(parents=True, exist_ok=True)
    cfg = {
        "model_type": "mixtral",
        "hidden_size": 64,
        "intermediate_size": 128,
        "num_hidden_layers": 2,
        "num_attention_heads": 8,
        "num_key_value_heads": 2,
        "head_dim": 8,
        "num_local_experts": 4,
    }
    (root / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
    rng = np.random.default_rng(101)
    tensors: dict[str, tuple[np.ndarray, str]] = {}
    tensors["model.embed_tokens.weight"] = (f32_to_bf16_u16(rng.standard_normal((256, 64)).astype(np.float32) * 0.05), "BF16")
    tensors["lm_head.weight"] = (f32_to_bf16_u16(rng.standard_normal((256, 64)).astype(np.float32) * 0.05), "BF16")
    tensors["model.norm.weight"] = (f32_to_bf16_u16(np.ones((64,), dtype=np.float32)), "BF16")

    for lid in range(2):
        tensors[f"model.layers.{lid}.input_layernorm.weight"] = (
            f32_to_bf16_u16(np.ones((64,), dtype=np.float32) + rng.standard_normal(64).astype(np.float32) * 0.05),
            "BF16",
        )
        tensors[f"model.layers.{lid}.post_attention_layernorm.weight"] = (
            f32_to_bf16_u16(np.ones((64,), dtype=np.float32) + rng.standard_normal(64).astype(np.float32) * 0.05),
            "BF16",
        )
        tensors[f"model.layers.{lid}.self_attn.q_proj.weight"] = (
            f32_to_bf16_u16(rng.standard_normal((64, 64)).astype(np.float32) * 0.1),
            "BF16",
        )
        tensors[f"model.layers.{lid}.self_attn.o_proj.weight"] = (
            f32_to_bf16_u16(rng.standard_normal((64, 64)).astype(np.float32) * 0.1),
            "BF16",
        )
        # Orthogonal-ish router rows [4, 64]
        q_mat, _ = np.linalg.qr(rng.standard_normal((64, 4)).astype(np.float32))
        tensors[f"model.layers.{lid}.block_sparse_moe.gate.weight"] = (
            f32_to_bf16_u16(q_mat.T.copy()),
            "BF16",
        )
        for e in range(4):
            tensors[f"model.layers.{lid}.block_sparse_moe.experts.{e}.w2.weight"] = (
                f32_to_bf16_u16(rng.standard_normal((64, 128)).astype(np.float32) * 0.1),
                "BF16",
            )
            tensors[f"model.layers.{lid}.block_sparse_moe.experts.{e}.w1.weight"] = (
                f32_to_bf16_u16(rng.standard_normal((128, 64)).astype(np.float32) * 0.1),
                "BF16",
            )
    if include_aux:
        tensors["vision_tower.encoder.layers.0.proj.weight"] = (
            f32_to_bf16_u16(rng.standard_normal((32, 32)).astype(np.float32) * 0.1),
            "BF16",
        )
        tensors["mtp.layers.0.fc.weight"] = (
            f32_to_bf16_u16(rng.standard_normal((64, 64)).astype(np.float32) * 0.1),
            "BF16",
        )
    write_safetensors_file(root / "model.safetensors", tensors)


def test_outliers_healthy_vs_quant_killer():
    rng = np.random.default_rng(7)
    clean = rng.standard_normal((128, 128)).astype(np.float32) * 0.1
    st_clean = analyze_outliers_matrix(clean)
    assert st_clean["valid"] is True
    assert st_clean["max_spike_ratio"] < 15.0
    assert st_clean["outlier_channel_count"] == 0

    # Inject severe quant-killer outlier channel (150x median RMS)
    killer = clean.copy()
    killer[3, 5] = 15.0
    st_killer = analyze_outliers_matrix(killer)
    assert st_killer["max_spike_ratio"] > 100.0
    assert st_killer["max_channel_excess_kurtosis"] > 100.0
    assert st_killer["outlier_channel_count"] >= 1

    # Zero channels must NOT cause divide-by-zero false alarm
    sparse = clean.copy()
    sparse[:, :100] = 0.0
    st_sparse = analyze_outliers_matrix(sparse)
    assert st_sparse["valid"] is True
    assert st_sparse["max_spike_ratio"] < 15.0


def test_moe_routers_healthy_collinear_starved_and_dense_skip(tmp_path: Path):
    rng = np.random.default_rng(11)
    q, _ = np.linalg.qr(rng.standard_normal((64, 8)).astype(np.float32))
    r_ok = analyze_router_matrix(q.T.copy())
    assert r_ok["near_zero_experts"] == 0
    assert r_ok["max_pairwise_cosine"] < 0.05
    assert r_ok["norm_skew"] == pytest.approx(1.0, abs=1e-2)

    # Collinear experts (row 1 == row 0 * 1.001) + starved expert (row 7 == 0)
    r_bad_mat = q.T.copy()
    r_bad_mat[1] = r_bad_mat[0] * 1.001
    r_bad_mat[7] = 0.0
    r_bad = analyze_router_matrix(r_bad_mat)
    assert r_bad["near_zero_experts"] == 1
    assert r_bad["max_pairwise_cosine"] > 0.999
    assert r_bad["worst_pair"] in ([0, 1], [1, 0])

    # Dense model must SKIP moe_routers cleanly
    dense_dir = tmp_path / "dense_model"
    dense_dir.mkdir()
    (dense_dir / "config.json").write_text(
        json.dumps({"model_type": "llama", "hidden_size": 32, "num_hidden_layers": 1, "num_attention_heads": 4, "num_key_value_heads": 4}),
        encoding="utf-8",
    )
    write_safetensors_file(
        dense_dir / "model.safetensors",
        {
            "model.layers.0.input_layernorm.weight": (np.ones(32, dtype=np.float32), "F32"),
            "model.layers.0.mlp.down_proj.weight": (rng.standard_normal((32, 64)).astype(np.float32) * 0.1, "F32"),
        },
    )
    rep = run_health_suite(dense_dir, mode="quick")
    assert rep["checks"]["moe_routers"]["status"] == "SKIP"
    assert rep["checks"]["aux_modules"]["status"] == "SKIP"


def test_quant_corruption_nan_inf_subnormal_ue8m0_and_sensitive_headers(tmp_path: Path):
    # 1. BF16 NaN and Inf
    bf_bad = np.array([0x3F80, 0x7FC0, 0x7F80, 0x0001], dtype=np.uint16)  # 1.0, NaN, +Inf, subnormal
    c_bf = inspect_raw_corruption(bf_bad.tobytes(), "BF16", (4,))
    assert c_bf["nan_count"] == 1
    assert c_bf["inf_count"] == 1
    assert c_bf["subnormal_count"] == 1

    # 2. FP8 E4M3 NaN (0x7F) & saturated (0x7E)
    fp8 = np.array([0x38, 0x7F, 0x7E, 0xFE], dtype=np.uint8)
    c_fp8 = inspect_raw_corruption(fp8.tobytes(), "F8_E4M3", (4,))
    assert c_fp8["nan_count"] == 1
    assert c_fp8["saturated_count"] == 2
    dec_fp8 = decode_fp8_exact(fp8, "F8_E4M3")
    assert np.isnan(dec_fp8[1])
    assert dec_fp8[2] == pytest.approx(448.0)

    # 3. UE8M0 0x80 MUST be alive (NOT zero, NOT nonfinite); 0x00 is zero; 0xFF is NaN
    w_mx = np.full((2, 32), 0x11, dtype=np.uint8)
    sc_alive = np.full((2, 2), 0x80, dtype=np.uint8)
    c_mx_ok = inspect_raw_corruption(w_mx.tobytes(), "U8", w_mx.shape, sc_alive.tobytes(), "U8", sc_alive.shape)
    assert c_mx_ok["zero_scale_blocks"] == 0
    assert c_mx_ok["nonfinite_scale_blocks"] == 0
    assert c_mx_ok["saturated_blocks"] == 0

    sc_bad = np.array([[0x00, 0x80], [0xFF, 0x80]], dtype=np.uint8)
    c_mx_bad = inspect_raw_corruption(w_mx.tobytes(), "U8", w_mx.shape, sc_bad.tobytes(), "U8", sc_bad.shape)
    assert c_mx_bad["zero_scale_blocks"] == 1
    assert c_mx_bad["nonfinite_scale_blocks"] == 1

    # 3b. Safetensors F8_E8M0 scale dtype (DeepSeek-V4.1 style): 0x80 alive, 0x00 zero, 0xFF NaN, 32-nibble blocks
    c_e8m0 = inspect_raw_corruption(w_mx.tobytes(), "U8", w_mx.shape, sc_bad.tobytes(), "F8_E8M0", sc_bad.shape)
    assert c_e8m0["zero_scale_blocks"] == 1
    assert c_e8m0["nonfinite_scale_blocks"] == 1
    assert c_e8m0["total_blocks"] == 4  # 2 * 32 bytes = 128 nibbles / 32 per MXFP4 block

    # 3c. Truncated raw bytes must not raise ValueError
    c_trunc = inspect_raw_corruption(b"\x00\x01\x02", "F32", (1,))
    assert c_trunc["total_elems"] == 0

    # 4. Saturated FP4 block (all +/-6.0 nibbles = 0x77)
    w_sat = np.full((2, 16), 0x77, dtype=np.uint8)
    c_sat = inspect_raw_corruption(w_sat.tobytes(), "U8", w_sat.shape, np.full((2, 2), 0x38, dtype=np.uint8).tobytes(), "F8_E4M3", (2, 2))
    assert c_sat["saturated_blocks"] == c_sat["total_blocks"]
    assert c_sat["saturated_block_pct"] == 100.0

    # 5. Low-bit sensitive headers (quantized lm_head and norm -> FAIL)
    bad_dir = tmp_path / "bad_sensitive"
    bad_dir.mkdir()
    (bad_dir / "config.json").write_text(json.dumps({"model_type": "llama", "hidden_size": 32, "num_hidden_layers": 1, "num_attention_heads": 4}), encoding="utf-8")
    write_safetensors_file(
        bad_dir / "model.safetensors",
        {
            "lm_head.weight": (np.full((64, 16), 0x11, dtype=np.uint8), "U8"),
            "model.layers.0.input_layernorm.weight": (np.full((32,), 0x38, dtype=np.uint8), "F8_E4M3"),
            "model.layers.0.mlp.down_proj.weight": (np.ones((32, 64), dtype=np.float32) * 0.1, "F32"),
        },
    )
    rep = run_health_suite(bad_dir, mode="quick")
    qc = rep["checks"]["quant_corruption"]
    assert qc["status"] == "FAIL"
    assert qc["metrics"]["low_bit_sensitive_fail"] == 2
    assert rep["overall_status"] == "FAIL"


def test_norm_gammas_explosion_dead_negative_and_gemma_shift():
    rng = np.random.default_rng(19)
    # Standard healthy norm around 1.0
    ok = analyze_norm_gamma_vector(np.ones(256, dtype=np.float32) + rng.standard_normal(256).astype(np.float32) * 0.1, model_type="llama")
    assert ok["gemma_shift_applied"] is False
    assert ok["max_abs_gamma"] < 5.0
    assert ok["dead_count"] == 0
    assert ok["negative_count"] == 0

    # Gemma-style zero-centered norm (stored around 0.0 -> effective 1+w around 1.0)
    gemma_w = rng.standard_normal(256).astype(np.float32) * 0.08
    g_res = analyze_norm_gamma_vector(gemma_w, model_type="gemma2")
    assert g_res["gemma_shift_applied"] is True
    assert g_res["median_gamma"] == pytest.approx(1.0, abs=0.1)
    assert g_res["dead_count"] == 0
    assert g_res["negative_count"] == 0

    # Empirical zero-centered norm without gemma model_type (e.g. Qwen4 zero-centered RMSNorm)
    q_res = analyze_norm_gamma_vector(gemma_w, model_type="qwen4_moe")
    assert q_res["gemma_shift_applied"] is True
    assert q_res["dead_count"] == 0

    # Dead all-zero standard norm MUST NOT be masked by 1+w!
    dead_res = analyze_norm_gamma_vector(np.zeros(256, dtype=np.float32), model_type="llama")
    assert dead_res["gemma_shift_applied"] is False
    assert dead_res["dead_count"] == 256
    assert dead_res["dead_pct"] == 100.0

    # Explosion (> 50) + negative gamma
    exp_w = np.ones(256, dtype=np.float32)
    exp_w[0] = 88.5
    exp_w[1] = -3.2
    e_res = analyze_norm_gamma_vector(exp_w, model_type="llama")
    assert e_res["max_abs_gamma"] == pytest.approx(88.5, abs=0.01)
    assert e_res["min_gamma"] == pytest.approx(-3.2, abs=0.01)
    assert e_res["negative_count"] == 1


def test_norm_gammas_attributes_exact_exploding_and_dead_tensors(tmp_path: Path):
    """When one norm explodes and a different norm has dead channels, reason must name each tensor accurately."""
    d = tmp_path / "split_norm_anomalies"
    d.mkdir()
    (d / "config.json").write_text(
        json.dumps({"model_type": "llama", "hidden_size": 32, "num_hidden_layers": 2, "num_attention_heads": 4}),
        encoding="utf-8",
    )
    dead_norm = np.ones(32, dtype=np.float32)
    dead_norm[:8] = 0.0  # 25% dead
    exploding_norm = np.ones(32, dtype=np.float32)
    exploding_norm[0] = 120.0  # > 50 explosion
    healthy_norm = np.ones(32, dtype=np.float32)
    write_safetensors_file(
        d / "model.safetensors",
        {
            "model.layers.0.input_layernorm.weight": (dead_norm, "F32"),
            "model.layers.1.post_attention_layernorm.weight": (exploding_norm, "F32"),
            "model.norm.weight": (healthy_norm, "F32"),
            "model.layers.0.mlp.down_proj.weight": (np.ones((32, 64), dtype=np.float32) * 0.1, "F32"),
        },
    )
    rep = run_health_suite(d, mode="quick")
    ng = rep["checks"]["norm_gammas"]
    assert ng["status"] == "FAIL"
    assert "at model.layers.1.post_attention_layernorm.weight" in ng["reason"]
    assert "at model.layers.0.input_layernorm.weight" in ng["reason"]
    worst_names = [w["tensor"] for w in ng["worst_layers"]]
    assert "model.layers.1.post_attention_layernorm.weight" in worst_names
    assert "model.layers.0.input_layernorm.weight" in worst_names


def test_effective_rank_healthy_vs_collapsed_and_submatrix():
    rng = np.random.default_rng(23)
    # Full-rank 128x128 matrix
    full = rng.standard_normal((128, 128)).astype(np.float32)
    r_full = randomized_svd_rank(full, max_block=512)
    assert r_full["sampled_submatrix"] is False
    assert r_full["stable_rank"] > 20.0
    assert r_full["rank_99_ratio"] > 0.70

    # Strictly rank-2 matrix (severe low-rank collapse)
    u = rng.standard_normal((128, 2)).astype(np.float32)
    v = rng.standard_normal((2, 128)).astype(np.float32)
    low_rank = u @ v
    r_low = randomized_svd_rank(low_rank, max_block=512)
    assert r_low["stable_rank"] <= 2.05
    assert r_low["rank_99"] == 2
    assert r_low["rank_99_ratio"] < 0.05

    # Huge matrix (> max_block) clearly labeled sampled_submatrix=True
    big = rng.standard_normal((600, 600)).astype(np.float32)
    r_big = randomized_svd_rank(big, max_block=256)
    assert r_big["sampled_submatrix"] is True
    assert r_big["orig_shape"] == [600, 600]
    assert r_big["submatrix_shape"] == [256, 256]
    assert r_big["stable_rank"] > 30.0


def test_vram_fit_gqa_hybrid_mla_and_card_matrix():
    # 1. Hybrid linear + full attention (Qwen4-style: 30 linear, 10 full, 2 kv heads, head_dim 256)
    qwen4_cfg = {
        "text_config": {
            "model_type": "qwen4_moe_text",
            "num_hidden_layers": 40,
            "num_attention_heads": 16,
            "num_key_value_heads": 2,
            "head_dim": 256,
            "layer_types": ["linear_attention", "linear_attention", "linear_attention", "full_attention"] * 10,
        }
    }
    vf = compute_vram_fit_receipt(qwen4_cfg, weight_bytes=int(20 * 1024**3), dtype_bytes={"U8": int(20 * 1024**3)})
    m = vf["metrics"]
    assert m["full_attention_layers"] == 10
    assert m["non_kv_layers"] == 30
    # 10 layers * 2 (K+V) * 2 kv_heads * 256 dim * 2 bytes * 131072 tokens / 2^30 = 2.50 GiB
    assert m["kv_cache_gib"]["bf16"]["128k"] == pytest.approx(2.5, abs=1e-3)
    assert m["kv_cache_gib"]["fp8"]["128k"] == pytest.approx(1.25, abs=1e-3)
    assert set(m["cards"].keys()) == {f"{c}GB" for c in CARD_CLASSES_GB}
    assert m["cards"]["16GB"]["fits"] is False
    assert m["cards"]["24GB"]["fits"] is True
    assert m["cards"]["32GB"]["fits"] is True
    assert vf["status"] == "PASS"

    # 2. DeepSeek MLA (kv_lora_rank=512, qk_rope_head_dim=64, 60 layers)
    mla_cfg = {
        "model_type": "deepseek_v3",
        "num_hidden_layers": 60,
        "num_attention_heads": 128,
        "kv_lora_rank": 512,
        "qk_rope_head_dim": 64,
    }
    vf_mla = compute_vram_fit_receipt(mla_cfg, weight_bytes=int(180 * 1024**3), dtype_bytes={"F8_E4M3": int(180 * 1024**3)})
    assert vf_mla["metrics"]["kv_mode"] == "mla"
    # 60 * 576 * 2 * 131072 / 2^30 = 8.4375 GiB BF16, 4.21875 GiB FP8
    assert vf_mla["metrics"]["kv_cache_gib"]["bf16"]["128k"] == pytest.approx(8.4375, abs=1e-3)
    assert vf_mla["metrics"]["kv_cache_gib"]["fp8"]["128k"] == pytest.approx(4.2188, abs=1e-3)
    assert vf_mla["metrics"]["cards"]["128GB"]["fits"] is False
    assert vf_mla["status"] == "WARN"  # Multi-GPU required

    # 3. Nemotron hybrid_override_pattern (M-M-*-...)
    nem_cfg = {
        "model_type": "nemotron_h",
        "num_hidden_layers": 10,
        "num_attention_heads": 32,
        "num_key_value_heads": 4,
        "head_dim": 128,
        "hybrid_override_pattern": "MMMM*MMMM*",
    }
    vf_nem = compute_vram_fit_receipt(nem_cfg, weight_bytes=int(10 * 1024**3), dtype_bytes={"U8": int(10 * 1024**3)})
    assert vf_nem["metrics"]["full_attention_layers"] == 2
    assert vf_nem["metrics"]["non_kv_layers"] == 8
    assert vf_nem["metrics"]["cards"]["16GB"]["fits"] is True


def test_health_cli_e2e_healthy_triggered_aux_and_xss_hygiene(tmp_path: Path, capsys):
    # 1. Healthy MoE with aux modules -> PASS across all 7 checks
    ok_dir = tmp_path / "healthy_moe"
    _make_healthy_moe_checkpoint(ok_dir, include_aux=True)
    out_ok = tmp_path / "out_ok"
    rc = cli_main(["health", str(ok_dir), "--out", str(out_ok), "--mode", "quick", "--max-gb", "0.5"])
    assert rc == 0
    stdout = capsys.readouterr().out
    assert "weight-xray health [PASS]" in stdout

    summ = json.loads((out_ok / "health_summary.json").read_text(encoding="utf-8"))
    md = (out_ok / "HEALTH_REPORT.md").read_text(encoding="utf-8")
    assert summ["overall_status"] == "PASS"
    assert summ["flags"] == []
    assert set(summ["checks"].keys()) == {
        "outliers",
        "moe_routers",
        "quant_corruption",
        "norm_gammas",
        "effective_rank",
        "aux_modules",
        "vram_fit",
    }
    for cname, cval in summ["checks"].items():
        assert cval["status"] == "PASS", f"Expected {cname} PASS, got {cval}"
    assert "\u2014" not in md and "\u2013" not in md

    # 2. Triggered checkpoint: outlier + router collinearity + norm explosion + NaN in aux + low-rank
    bad_dir = tmp_path / "bad_moe"
    _make_healthy_moe_checkpoint(bad_dir, include_aux=True)
    rng = np.random.default_rng(99)
    # Overwrite with triggered weights
    bad_down = rng.standard_normal((64, 128)).astype(np.float32) * 0.05
    bad_down[0, 0] = 20.0  # outlier spike
    u = rng.standard_normal((64, 1)).astype(np.float32)
    v = rng.standard_normal((1, 64)).astype(np.float32)
    bad_o = u @ v  # rank-1 collapse
    bad_norm = np.ones(64, dtype=np.float32)
    bad_norm[3] = 75.0  # gamma explosion > 50
    bad_router = rng.standard_normal((4, 64)).astype(np.float32)
    bad_router[1] = bad_router[0]  # cosine == 1.0
    bad_aux = np.ones((32, 32), dtype=np.float32)
    bad_aux[0, 0] = np.nan
    write_safetensors_file(
        bad_dir / "model.safetensors",
        {
            "model.embed_tokens.weight": (f32_to_bf16_u16(rng.standard_normal((256, 64)).astype(np.float32) * 0.05), "BF16"),
            "lm_head.weight": (f32_to_bf16_u16(rng.standard_normal((256, 64)).astype(np.float32) * 0.05), "BF16"),
            "model.layers.0.input_layernorm.weight": (bad_norm, "F32"),
            "model.layers.0.self_attn.o_proj.weight": (bad_o, "F32"),
            "model.layers.0.block_sparse_moe.gate.weight": (bad_router, "F32"),
            "model.layers.0.block_sparse_moe.experts.0.w2.weight": (bad_down, "F32"),
            "vision_tower.encoder.layers.0.proj.weight": (bad_aux, "F32"),
        },
    )
    rep_bad = run_health_suite(bad_dir, mode="quick")
    assert rep_bad["overall_status"] == "FAIL"
    assert rep_bad["checks"]["outliers"]["status"] == "FAIL"
    assert rep_bad["checks"]["moe_routers"]["status"] == "FAIL"
    assert rep_bad["checks"]["norm_gammas"]["status"] == "FAIL"
    assert rep_bad["checks"]["effective_rank"]["status"] == "FAIL"
    assert rep_bad["checks"]["aux_modules"]["status"] == "FAIL"
    assert len(rep_bad["flags"]) >= 5

    # 3. XSS neutralization in HEALTH_REPORT.md
    xss_rep = dict(rep_bad)
    xss_rep["target"] = '<script>alert("xss")</script>'
    xss_rep["flags"] = ['outliers:FAIL: <img src=x onerror="alert(1)">']
    xss_md = render_health_markdown(xss_rep)
    assert "<script>" not in xss_md
    assert "<img src=x" not in xss_md
    assert "&lt;script&gt;" in xss_md
    assert "\u2014" not in xss_md and "\u2013" not in xss_md


def test_gguf_health_end_to_end(tmp_path: Path):
    def gguf_str(s: str) -> bytes:
        b = s.encode("utf-8")
        return struct.pack("<Q", len(b)) + b

    # Build a valid GGUF v3 file with F32 norm + Q8_0 ffn_down (32x32 -> 32 blocks of 34 bytes = 1088 bytes)
    rng = np.random.default_rng(55)
    norm_f32 = np.ones(32, dtype=np.float32)
    norm_bytes = norm_f32.tobytes()

    # 32 rows x 32 cols in Q8_0: 32 blocks of (f16 scale + 32 int8)
    q8_buf = bytearray()
    for _ in range(32):
        q8_buf += struct.pack("<e", 0.05)
        qs = rng.integers(-80, 80, size=32, dtype=np.int8)
        q8_buf += qs.tobytes()

    hdr = bytearray()
    hdr += b"GGUF"
    hdr += struct.pack("<IQQ", 3, 2, 5)  # version=3, 2 tensors, 5 KVs
    hdr += gguf_str("general.architecture") + struct.pack("<I", 8) + gguf_str("llama")
    hdr += gguf_str("llama.block_count") + struct.pack("<II", 4, 1)
    hdr += gguf_str("llama.embedding_length") + struct.pack("<II", 4, 32)
    hdr += gguf_str("llama.attention.head_count") + struct.pack("<II", 4, 4)
    hdr += gguf_str("llama.attention.head_count_kv") + struct.pack("<II", 4, 2)

    # Tensor 0: blk.0.attn_norm.weight (F32, 1D [32], offset 0)
    hdr += gguf_str("blk.0.attn_norm.weight") + struct.pack("<IQ", 1, 32) + struct.pack("<IQ", 0, 0)
    # Tensor 1: blk.0.ffn_down.weight (Q8_0, 2D [32, 32], offset 128)
    hdr += gguf_str("blk.0.ffn_down.weight") + struct.pack("<IQQ", 2, 32, 32) + struct.pack("<IQ", 8, 128)

    pad = (32 - (len(hdr) % 32)) % 32
    hdr += bytes(pad)
    payload = norm_bytes + bytes(128 - len(norm_bytes)) + bytes(q8_buf)
    gpath = tmp_path / "tiny_q8.gguf"
    gpath.write_bytes(bytes(hdr) + payload)

    rep = run_health_suite(gpath, mode="quick")
    assert rep["status"] == "ok"
    assert rep["format"] == "gguf"
    assert rep["checks"]["norm_gammas"]["status"] == "PASS"
    assert rep["checks"]["outliers"]["status"] == "PASS"
    assert rep["checks"]["effective_rank"]["status"] == "PASS"
    assert rep["checks"]["quant_corruption"]["status"] == "PASS"
    assert rep["checks"]["vram_fit"]["status"] == "PASS"
    assert rep["checks"]["vram_fit"]["metrics"]["kv_estimated"] is True
    assert rep["overall_status"] == "PASS"


def test_inspect_raw_corruption_truncated_scale_raw_guards():
    raw_u8 = bytes([0x11] * 16)

    # F32 scale_raw: 1 valid float32 (0.0) + 3 trailing truncated bytes -> 1 zero block, no ValueError
    sc_f32 = struct.pack("<f", 0.0) + b"\xaa\xbb\xcc"
    res_f32 = inspect_raw_corruption(raw_u8, "U8", (1, 16), scale_raw=sc_f32, scale_dtype="F32")
    assert res_f32["total_scale_blocks"] == 1
    assert res_f32["zero_scale_blocks"] == 1
    assert res_f32["nonfinite_scale_blocks"] == 0

    # F32 scale_raw < 4 bytes -> 0 blocks, no ValueError
    res_f32_short = inspect_raw_corruption(raw_u8, "U8", (1, 16), scale_raw=b"\x00\x01\x02", scale_dtype="F32")
    assert res_f32_short["total_scale_blocks"] == 0

    # BF16 scale_raw: 1 valid NaN (0x7FC0) + 1 trailing byte -> 1 nonfinite block, no ValueError
    sc_bf16 = struct.pack("<H", 0x7FC0) + b"\xff"
    res_bf16 = inspect_raw_corruption(raw_u8, "U8", (1, 16), scale_raw=sc_bf16, scale_dtype="BF16")
    assert res_bf16["total_scale_blocks"] == 1
    assert res_bf16["nonfinite_scale_blocks"] == 1

    # F16 scale_raw: 1 valid 0.0 + 1 valid +Inf (0x7C00) + 1 trailing byte -> 2 blocks, 1 zero, 1 nonfinite
    sc_f16 = struct.pack("<HH", 0x0000, 0x7C00) + b"\x42"
    res_f16 = inspect_raw_corruption(raw_u8, "U8", (1, 16), scale_raw=sc_f16, scale_dtype="F16")
    assert res_f16["total_scale_blocks"] == 2
    assert res_f16["zero_scale_blocks"] == 1
    assert res_f16["nonfinite_scale_blocks"] == 1


def test_health_cli_stdout_summary_and_quiet(tmp_path: Path, capsys):
    ok_dir = tmp_path / "healthy_cli_moe"
    _make_healthy_moe_checkpoint(ok_dir, include_aux=True)

    # Default multi-line human-readable terminal summary
    out_v = tmp_path / "health_verbose"
    rc = cli_main(["health", str(ok_dir), "--out", str(out_v), "--mode", "quick", "--max-gb", "0.5"])
    assert rc == 0
    stdout_v = capsys.readouterr().out
    lines_v = [ln for ln in stdout_v.splitlines() if ln.strip()]
    assert 8 <= len(lines_v) <= 15
    assert lines_v[0].startswith("weight-xray health [PASS]")
    for chk in ("outliers", "moe_routers", "quant_corruption", "norm_gammas", "effective_rank", "aux_modules", "vram_fit"):
        assert chk in stdout_v
    assert "min card @ 128K FP8 KV:" in stdout_v
    assert "HEALTH_REPORT.md" in stdout_v and "health_summary.json" in stdout_v
    assert "\u2014" not in stdout_v and "\u2013" not in stdout_v

    # --quiet restores compact 1-line status output
    out_q = tmp_path / "health_quiet"
    rc_q = cli_main(["health", str(ok_dir), "--out", str(out_q), "--mode", "quick", "--max-gb", "0.5", "--quiet"])
    assert rc_q == 0
    stdout_q = capsys.readouterr().out
    lines_q = [ln for ln in stdout_q.splitlines() if ln.strip()]
    assert len(lines_q) == 1
    assert lines_q[0].startswith("weight-xray health [PASS]")
    assert "outliers=PASS" in lines_q[0] and "vram_fit=PASS" in lines_q[0]
