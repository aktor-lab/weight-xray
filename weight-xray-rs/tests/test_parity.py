"""Run from the repository root after cargo build --release."""

import json
import struct
import subprocess
from pathlib import Path

import numpy as np
import pytest

from reference import matrices, reference
from weight_xray.formats import f32_to_bf16_u16
from weight_xray.health import decode_tensor_to_f32
from weight_xray.safetensors_io import parse_safetensors_header, write_safetensors_file

BIN = Path(__file__).resolve().parents[1] / "target/release/weight-xray-rs"


def run(*args):
    return subprocess.check_output([BIN, *args])


def assert_equal(actual, expected, path="report"):
    if isinstance(expected, dict):
        assert actual.keys() == expected.keys(), path
        for key in expected:
            assert_equal(actual[key], expected[key], f"{path}.{key}")
    elif isinstance(expected, list):
        assert len(actual) == len(expected), path
        for i, value in enumerate(expected):
            assert_equal(actual[i], value, f"{path}[{i}]")
    elif isinstance(expected, float):
        assert actual == pytest.approx(expected, rel=1e-10, abs=1e-15), path
    else:
        assert type(actual) is type(expected) and actual == expected, path


def check_decoded(path):
    for name, weight, scale in matrices(path):
        actual = np.frombuffer(run("decode", path, "--tensor", name), dtype="<f4")
        expected = decode_tensor_to_f32(*weight, *scale).ravel()
        # Compare NaN locations, then every other bit including the sign of zero.
        np.testing.assert_array_equal(np.isnan(actual), np.isnan(expected), err_msg=name)
        keep = ~np.isnan(expected)
        np.testing.assert_array_equal(actual[keep].view("u4"), expected[keep].view("u4"), err_msg=name)


def check(path, max_block=512):
    assert json.loads(run("header", path)) == parse_safetensors_header(path)[1]
    with np.errstate(over="ignore", invalid="ignore"):
        check_decoded(path)
        got = json.loads(run("scan", path, "--max-block", str(max_block)))
        expected = reference(path, max_block)
        assert_equal(got, expected)
    return got


def test_all_fp16_bf16_fp8_and_scale_codes(tmp_path):
    words = np.arange(65536, dtype="<u2").reshape(16, 4096)
    codes = np.arange(256, dtype="u1").reshape(8, 32)
    tensors = {
        "bf.weight": (words, "BF16"),
        "half.weight": (words.view("<f2"), "F16"),
        "e4.weight": (codes, "F8_E4M3"),
        "e5.weight": (codes, "F8_E5M2"),
    }
    for dtype in ("I8", "U8", "F8_E8M0"):
        tensors[f"{dtype}.weight"] = (np.full_like(codes, 0x38), "F8_E4M3")
        tensors[f"{dtype}.weight_scale_inv"] = (codes, dtype)
    path = tmp_path / "exhaustive.safetensors"
    write_safetensors_file(path, tensors, metadata={"format": "pt"})
    check(path, max_block=8)


@pytest.mark.parametrize("dtype", ["F8_E4M3", "F8_E5M2"])
@pytest.mark.parametrize("scale_dtype", ["U8", "I8", "F8_E8M0", "F16", "BF16", "F32", "F8_E4M3", "F8_E5M2"])
def test_scales(tmp_path, dtype, scale_dtype):
    rng = np.random.default_rng(42)
    tensors = {}
    cases = [
        ((4, 50), (4, 2)), ((3, 45), (3, 2)), ((150, 150), (2, 2)),
        ((7, 9), (7,)), ((7, 9), (9,)), ((6, 6), (6,)), ((6, 7), (1,)),
        ((5, 33), (4, 1)), ((5, 33), (5, 34)), ((17, 81), (1, 3)),
        ((13, 27), (13, 27)), ((11, 23), (3, 6)), ((16, 64), (1, 2)),
    ]
    for i, (shape, scale_shape) in enumerate(cases):
        w = rng.integers(0, 256, size=shape, dtype="u1")
        w[0] = 128
        w[:, -1] = 0
        if scale_dtype in ("U8", "I8", "F8_E8M0"):
            s = np.resize(np.array([0, 128, 127, 255, 114, 125, 129], dtype="u1"), scale_shape)
        elif scale_dtype.startswith("F8"):
            s = np.resize(np.array([0, 128, 0x38, 0x7C, 255, 0x40], dtype="u1"), scale_shape)
        else:
            s = np.resize(np.array([0, -0.0, 2.0, 0.5, np.inf, np.nan], dtype="f4"), scale_shape)
            if scale_dtype == "BF16":
                s = f32_to_bf16_u16(s)
        tensors[f"layer.{i}.weight"] = (w, dtype)
        tensors[f"layer.{i}.weight_scale_inv"] = (s, scale_dtype)
    path = tmp_path / "scales.safetensors"
    write_safetensors_file(path, tensors)
    report = check(path)
    assert len(report) == len(cases)


def test_scalar_and_sibling_precedence(tmp_path):
    path = tmp_path / "scalar.safetensors"
    entries = {
        "layer.qweight": {"dtype": "F8_E4M3", "shape": [2, 3], "data_offsets": [0, 6]},
        "layer.weight_scale": {"dtype": "U8", "shape": [], "data_offsets": [6, 7]},
        "layer.weight_scale_inv": {"dtype": "U8", "shape": [], "data_offsets": [7, 8]},
    }
    header = json.dumps(entries).encode()
    path.write_bytes(struct.pack("<Q", len(header)) + header + bytes([0x38] * 6 + [128, 127]))
    result = check(path)["layer.qweight"]
    assert result["rows"]["near_stats"]["rms_values"] == [2.0, 2.0]


def test_dense_degeneracy_and_full_masks(tmp_path):
    rng = np.random.default_rng(13)
    w = rng.standard_normal((67, 99)).astype("f4")
    w[32:64, :] = -0.0
    w[:, :33] = 0.0
    w[0, -3:] = [np.inf, -np.inf, np.nan]
    path = tmp_path / "dense.safetensors"
    write_safetensors_file(path, {
        "dense.weight": (w, "F32"),
        "dense.half": (w, "F16"),
        "dense.bf": (f32_to_bf16_u16(w), "BF16"),
        "zero": (np.zeros((11, 17)), "F32"),
        "vector": (np.ones(7), "F16"),
        "cube": (np.ones((2, 3, 4)), "F16"),
        "one.row": (np.ones((1, 513)), "F32"),
        "one.col": (np.ones((513, 1)), "F16"),
        "tiny": (np.full((6, 8), 1e-30), "F32"),
        "collapsed": (np.ones((23, 71)), "F32"),
    })
    result = check(path, 16)
    assert result["dense.weight"]["rows"]["dead_neurons"] == 32
    assert result["dense.weight"]["columns"]["dead_neurons"] == 33
    assert result["dense.weight"]["rank"]["sampled_submatrix"]
    assert len(result) == 8
    out = tmp_path / "result.json"
    assert run("scan", path, "--tensor", "collapsed", "--exact", "--json", out) == b""
    assert json.loads(out.read_text())["collapsed"]["rank"]["stable_rank"] == 1.0


@pytest.mark.parametrize("shape", [(257, 259), (345, 283), (301, 417), (517, 519)])
def test_randomized_and_exact_svd(tmp_path, shape):
    w = np.random.default_rng(12).standard_normal(shape).astype("f4")
    path = tmp_path / "sketch.safetensors"
    write_safetensors_file(path, {"a": (w, "F32")})
    check(path)
    rank = json.loads(run("scan", path, "--exact"))["a"]["rank"]
    top = float(np.linalg.svd(w, compute_uv=False)[0])
    fro_sq = float(np.sum(w.astype("f8") ** 2))
    assert rank["top_sv"] == round(top, 6)
    assert rank["stable_rank"] == round(fro_sq / top**2, 3)
    assert rank["sampled_submatrix"] is False


def test_header_only_and_invalid_payload(tmp_path):
    path = tmp_path / "bad.safetensors"
    for offsets in ([0, 8], [0, 7], [5, 2], [0, 2**64 - 1]):
        info = {"w": {"dtype": "F16", "shape": [2, 2], "data_offsets": offsets}}
        header = json.dumps(info).encode()
        path.write_bytes(struct.pack("<Q", len(header)) + header + bytes(7))
        assert json.loads(run("header", path)) == info
        proc = subprocess.run([BIN, "scan", path], capture_output=True)
        assert proc.returncode != 0 and b"panicked" not in proc.stderr


def test_selected_ranges_skip_unrelated_truncated_tensor(tmp_path):
    path = tmp_path / "select.safetensors"
    write_safetensors_file(path, {
        "a": (np.eye(3, dtype="f4"), "F32"),
        "b": (np.ones((4, 4), dtype="f4"), "F32"),
    })
    path.write_bytes(path.read_bytes()[:-1])
    assert len(json.loads(run("header", path))) == 2
    selected = json.loads(run("scan", path, "--tensor", "a"))
    assert selected["a"]["rank"]["stable_rank"] == 3.0
    for name in ("b", "missing"):
        proc = subprocess.run([BIN, "scan", path, "--tensor", name], capture_output=True)
        assert proc.returncode != 0 and b"panicked" not in proc.stderr


def test_extreme_scales_and_nonfinite_channels(tmp_path):
    path = tmp_path / "extreme.safetensors"
    w = np.array([[0, 0x38, 0x40, 0x38, 0x80], [0x38, 0, 0x38, 0, 0x80]], dtype="u1")
    write_safetensors_file(path, {
        "w": (w, "F8_E4M3"),
        "w_scale_inv": (np.array([0, 254, 254, 255, 255], dtype="u1"), "U8"),
    })
    report = check(path)["w"]
    assert report["corruption"]["nonfinite_scale_blocks"] == 2
    assert report["columns"]["dead_mask"] == [False, False, False, False, True]
    assert report["columns"]["effective_dead_mask"] == [True, False, False, False, True]
    assert report["columns"]["near_stats"]["rms_values"] == [0.0, None, None, None, None]
