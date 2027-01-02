"""Comprehensive CPU-only unit and CLI tests for weight-xray v0.6.0: native FITQ audit and 2x Spark 128 GB UMA profile."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import struct
from typing import Any

import pytest

import weight_xray
from weight_xray.cli import main as cli_main
from weight_xray.fitq import (
    FITQ_CODE_TYPES,
    FITQ_MAGIC,
    FitqFormatError,
    audit_fitq,
    parse_fitq_header,
    render_fitq_markdown,
)
from weight_xray.health import (
    CARD_CLASSES_GB,
    compute_2x_spark_uma_profile,
    compute_vram_fit_receipt,
    render_health_markdown,
)


def _canonical_bytes(obj: Any) -> bytes:
    return json.dumps(
        obj,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        allow_nan=False,
    ).encode("ascii")


def _ceil64(n: int) -> int:
    return ((n + 63) // 64) * 64


def _build_synthetic_fitq(
    out_path: Path,
    *,
    include_stats_sidecar: bool = True,
    include_config_sidecar: bool = True,
    include_ple: bool = True,
    extra_meta: dict[str, Any] | None = None,
    unknown_record: bool = False,
) -> Path:
    """Build a spec-conforming FITQ v1.0 container file (and optional verified sidecars)."""
    out_path.parent.mkdir(parents=True, exist_ok=True)

    cfg = {
        "model_type": "qwen4_exp",
        "num_hidden_layers": 2,
        "hidden_size": 64,
        "num_attention_heads": 8,
        "num_key_value_heads": 2,
        "head_dim": 32,
        "vocab_size": 32,
    }

    # Define tensors covering all 6 storage kinds + multiple code types + PLE/norms/embedding/head
    raw_specs: list[tuple[str, dict[str, Any], dict[str, bytes]]] = []

    # Input signs for rotated matrices (K=64, block=64 -> 2 u32 words = 8 bytes)
    raw_specs.append(
        (
            "L0.in.self_attn.q_proj",
            {"kind": "signs", "layer": 0, "role": "signs", "shape": [64], "n": 64, "block": 64},
            {"bits": b"\x00" * 8},
        )
    )
    raw_specs.append(
        (
            "L1.in.mlp.gate_up",
            {"kind": "signs", "layer": 1, "role": "signs", "shape": [64], "n": 64, "block": 64},
            {"bits": b"\x00" * 8},
        )
    )
    raw_specs.append(
        (
            "HEAD.in.lm_head",
            {"kind": "signs", "layer": -1, "role": "signs", "shape": [64], "n": 64, "block": 64},
            {"bits": b"\x00" * 8},
        )
    )

    # Layer 0: packed t4 attention projection [32, 64] -> 2*4 tiles * 32 words * 4 = 1024 bytes streams
    t4_spec = FITQ_CODE_TYPES["t4"]
    t4_unit = float(struct.unpack("<f", struct.pack("<f", 0.12019884))[0])
    raw_specs.append(
        (
            "model.language_model.layers.0.self_attn.q_proj.weight",
            {
                "kind": "packed",
                "layer": 0,
                "role": "attn",
                "shape": [32, 64],
                "code": "t4",
                "effort": "e=1",
                "unit": t4_unit,
                "centre": t4_spec["centre"],
                "L": t4_spec["L"],
                "kS": t4_spec["kS"],
                "V": t4_spec["V"],
                "rot_in": 64,
                "rot_out": 32,
                "sign_in": "L0.in.self_attn.q_proj",
            },
            {
                "out_signs": b"\x00" * 4,
                "s_row": struct.pack("<H", 0x3C00) * 32,
                "streams": b"\x11" * ((32 // 16) * (64 // 16) * t4_spec["W"] * 4),
            },
        )
    )

    # Layer 0: exact RMSNorm [64] BF16 -> 128 bytes
    raw_specs.append(
        (
            "model.language_model.layers.0.input_layernorm.weight",
            {"kind": "exact", "layer": 0, "role": "norms", "shape": [64], "dtype": "BF16"},
            {"data": struct.pack("<H", 0x3F80) * 64},
        )
    )

    # Layer 1: packed t2p5 routed expert [32, 64]
    t2p5_spec = FITQ_CODE_TYPES["t2p5"]
    t2p5_unit = float(struct.unpack("<f", struct.pack("<f", 0.020539405))[0])
    raw_specs.append(
        (
            "model.language_model.layers.1.mlp.experts.0.gate_up",
            {
                "kind": "packed",
                "layer": 1,
                "role": "experts",
                "shape": [32, 64],
                "code": "t2p5",
                "effort": "1x",
                "unit": t2p5_unit,
                "centre": t2p5_spec["centre"],
                "L": t2p5_spec["L"],
                "kS": t2p5_spec["kS"],
                "V": t2p5_spec["V"],
                "rot_in": 64,
                "rot_out": 1,
                "sign_in": "L1.in.mlp.gate_up",
            },
            {
                "s_row": struct.pack("<H", 0x3C00) * 32,
                "streams": b"\x22" * ((32 // 16) * (64 // 16) * t2p5_spec["W"] * 4),
            },
        )
    )

    # Embedding: int8row [32, 64]
    raw_specs.append(
        (
            "model.language_model.embed_tokens.weight",
            {"kind": "int8row", "layer": -1, "role": "embedding", "shape": [32, 64]},
            {
                "scale": struct.pack("<H", 0x3C00) * 32,
                "u8": bytes([128]) * (32 * 64),
            },
        )
    )

    # LM Head: plain8 [32, 64], rot_out=1
    raw_specs.append(
        (
            "lm_head.weight",
            {
                "kind": "plain8",
                "layer": -1,
                "role": "head",
                "shape": [32, 64],
                "rot_in": 64,
                "rot_out": 1,
                "sign_in": "HEAD.in.lm_head",
            },
            {
                "s_row": struct.pack("<H", 0x3C00) * 32,
                "u8": bytes([128]) * (32 * 64),
            },
        )
    )

    # PLE lookup table: packedrow t3p5 [8, 160] (tail ring 160 -> 18 words/row -> 576 bytes)
    if include_ple:
        t3p5_spec = FITQ_CODE_TYPES["t3p5"]
        t3p5_unit = float(struct.unpack("<f", struct.pack("<f", 0.14546478))[0])
        # d=160 -> 0 full pieces + tail 160 (40 steps * 14 bits = 560 bits -> ceil(560/32)=18 words)
        raw_specs.append(
            (
                "ple.ple_embedding.ngram_embedding.shard_0.weight",
                {
                    "kind": "packedrow",
                    "layer": -1,
                    "role": "table",
                    "shape": [8, 160],
                    "code": "t3p5",
                    "effort": "e=1",
                    "unit": t3p5_unit,
                    "centre": t3p5_spec["centre"],
                    "L": t3p5_spec["L"],
                    "kS": t3p5_spec["kS"],
                    "V": t3p5_spec["V"],
                },
                {
                    "scale": struct.pack("<H", 0x3C00) * 8,
                    "streams": b"\x00" * (4 * 8 * 18),
                },
            )
        )

    if unknown_record:
        raw_specs.append(
            (
                "z.future_experimental.weight",
                {"kind": "future_kind_v2", "layer": -1, "role": "exact_misc", "shape": [4]},
                {"blob": b"\xaa\xbb\xcc\xdd"},
            )
        )

    # Lay out parts in Unicode code-point order of tensor names, then part names
    payload = bytearray()
    tensors_hdr: dict[str, dict[str, Any]] = {}
    tensor_sha256: dict[str, str] = {}

    for tname, rec_base, part_bytes in sorted(raw_specs, key=lambda x: x[0]):
        rec = dict(rec_base)
        parts_hdr: dict[str, list[int]] = {}
        h = hashlib.sha256()
        for pname in sorted(part_bytes.keys()):
            data = part_bytes[pname]
            if len(payload) > 0:
                aligned = _ceil64(len(payload))
                if aligned > len(payload):
                    payload.extend(b"\x00" * (aligned - len(payload)))
            off = len(payload)
            payload.extend(data)
            parts_hdr[pname] = [off, len(data)]
            h.update(data)
        rec["parts"] = parts_hdr
        tensors_hdr[tname] = rec
        tensor_sha256[tname] = h.hexdigest()

    # Optional sidecars
    source_files: dict[str, dict[str, Any]] = {}
    if include_stats_sidecar:
        stats_obj = {
            "stats": {
                "model.language_model.layers.0.self_attn.q_proj.weight": {
                    "excess_kurtosis": 3.25,
                    "snr_db": 24.1,
                },
                "model.language_model.layers.1.mlp.experts.0.gate_up": {
                    "excess_kurtosis": 14.75,
                    "snr_db": 18.4,
                },
            }
        }
        sb = _canonical_bytes(stats_obj)
        (out_path.parent / "fitq_stats.json").write_bytes(sb)
        source_files["fitq_stats.json"] = {
            "bytes": len(sb),
            "sha256": hashlib.sha256(sb).hexdigest(),
        }

    if include_config_sidecar:
        cb = _canonical_bytes(cfg)
        (out_path.parent / "config.json").write_bytes(cb)
        source_files["config.json"] = {
            "bytes": len(cb),
            "sha256": hashlib.sha256(cb).hexdigest(),
        }

    weights_sha = hashlib.sha256(
        _canonical_bytes({"tensor_sha256": tensor_sha256, "tensors": tensors_hdr})
    ).hexdigest()

    meta: dict[str, Any] = {
        "activation_route": "a8",
        "model": {"model_type": "qwen4_exp", "config": cfg},
        "names": {
            "embedding": "model.language_model.embed_tokens.weight",
            "experts": "mlp.experts",
            "head": "lm_head.weight",
            "layers": "model.language_model.layers.",
        },
        "partial": None,
        "signature": "0" * 64,
        "snapshot": "1.0",
        "tensor_sha256": tensor_sha256,
        "weights_sha256": weights_sha,
    }
    if source_files:
        meta["source_files"] = source_files
    if extra_meta:
        meta.update(extra_meta)

    header_obj = {
        "format": "FITQ",
        "meta": meta,
        "tensors": tensors_hdr,
        "version": 1,
    }
    zero_json = _canonical_bytes(header_obj)
    sig = hashlib.sha256(zero_json).hexdigest()
    meta["signature"] = sig
    final_json = _canonical_bytes(header_obj)
    total_hdr_end = _ceil64(16 + len(final_json))
    pad_len = total_hdr_end - 16 - len(final_json)
    header_bytes = final_json + (b" " * pad_len)
    assert (16 + len(header_bytes)) % 64 == 0

    preamble = FITQ_MAGIC + struct.pack("<IQ", 1, len(header_bytes))
    out_path.write_bytes(preamble + header_bytes + bytes(payload))
    return out_path


def test_fitq_synthetic_file_and_dir_audit_full_contract(tmp_path: Path, capsys):
    model_dir = tmp_path / "synthetic_fitq_model"
    fitq_file = _build_synthetic_fitq(model_dir / "model.fitq", include_stats_sidecar=True, include_config_sidecar=True)

    # Audit both direct file and containing directory
    rep_file = audit_fitq(fitq_file, verify_payload=True)
    rep_dir = audit_fitq(model_dir, verify_payload=True)
    assert rep_file["header"]["weights_sha256"] == rep_dir["header"]["weights_sha256"]
    assert rep_file["header"]["container_version"] == 1
    assert rep_file["header"]["header_version"] == 1
    assert rep_file["header"]["snapshot"] == "1.0"
    assert rep_file["header"]["payload_verified"] is True

    # Layer table & BPW
    by_layer = {row["label"]: row for row in rep_file["layer_table"]}
    assert set(by_layer.keys()) == {"non_layer", "L00", "L01"}
    # L00 has packed t4 + BF16 norm + signs -> eff BPW between 4 and 6
    assert 4.0 < by_layer["L00"]["effective_bpw"] < 6.0
    # L01 has packed t2p5 + signs -> eff BPW near 2.5-3.0
    assert 2.5 <= by_layer["L01"]["effective_bpw"] <= 3.2
    assert rep_file["summary"]["packed_only_bpw"] is not None
    assert 3.0 < rep_file["summary"]["packed_only_bpw"] < 4.0

    # Bit budget & size breakdown exact byte accounting
    ov = rep_file["bit_budget"]["overhead"]
    total_reconstructed = (
        ov["data_and_streams_bytes"]
        + ov["scale_bytes"]
        + ov["signs_bytes"]
        + ov["header_bytes"]
        + ov["gap_bytes"]
    )
    assert total_reconstructed == rep_file["summary"]["file_bytes"]
    assert set(rep_file["size_breakdown"]["by_kind"].keys()) == {
        "packed",
        "plain8",
        "int8row",
        "packedrow",
        "exact",
        "signs",
    }

    # TP=2 replication breakdown: embeddings + PLE + norms + lm_head replicated
    tp2_rep = rep_file["size_breakdown"]["tp2_replication"]
    buckets = tp2_rep["replicated_buckets_bytes"]
    assert buckets["embeddings"] > 0
    assert buckets["ple"] > 0
    assert buckets["norms"] > 0
    assert buckets["lm_head"] > 0
    assert tp2_rep["sharded_total_bytes"] > 0

    # Kurtosis extracted from verified fitq_stats.json
    kurt = rep_file["kurtosis"]
    assert kurt["kurtosis_present"] is True
    assert kurt["sources"] == ["fitq_stats.json"]
    assert kurt["kurtosis_summary"]["count"] == 2
    assert kurt["kurtosis_summary"]["min"] == pytest.approx(3.25)
    assert kurt["kurtosis_summary"]["max"] == pytest.approx(14.75)
    assert rep_file["metadata"]["fitq_stats_verified"] is True
    assert rep_file["metadata"]["config_json_verified"] is True

    # CLI `weight-xray fitq` and `weight-xray health` on directory
    out_fitq = tmp_path / "out_fitq"
    rc = cli_main(["fitq", str(model_dir), "--out", str(out_fitq)])
    assert rc == 0
    stdout = capsys.readouterr().out
    assert "weight-xray fitq [OK]" in stdout
    md = (out_fitq / "FITQ_REPORT.md").read_text(encoding="utf-8")
    assert "Bit Budget by Code / Storage Type" in md
    assert "Per-Layer BPW Table" in md
    assert "2x DGX Spark" in md
    assert all(ord(ch) < 128 for ch in md)

    out_health = tmp_path / "out_health"
    rc_h = cli_main(["health", str(model_dir), "--out", str(out_health), "--quiet"])
    assert rc_h == 0
    h_summ = json.loads((out_health / "health_summary.json").read_text(encoding="utf-8"))
    assert h_summ["format"] == "fitq"
    assert h_summ["checks"]["vram_fit"]["metrics"]["spark_2x_uma"]["profile"] == "2x128gb_spark_uma"
    assert "2x128gb_spark_uma" in h_summ["checks"]["vram_fit"]["metrics"]["multi_node_profiles"]
    h_md = (out_health / "HEALTH_REPORT.md").read_text(encoding="utf-8")
    assert "2x DGX Spark" in h_md

    # Per-role BPW, worst errors, scale health, honest dead_neurons=not measurable, io_stats < 2MB
    assert len(rep_file["bit_budget"]["by_role"]) >= 4
    assert all("effective_bpw" in v for v in rep_file["size_breakdown"]["by_role"].values())
    assert rep_file["worst_errors"]["errors_present"] is True
    assert rep_file["worst_errors"]["metric"] == "snr_db"
    assert rep_file["worst_errors"]["top_tensors"][0]["tensor"] == "model.language_model.layers.1.mlp.experts.0.gate_up"
    assert rep_file["scale_health"]["status"] == "PASS"
    assert rep_file["scale_health"]["measurable"] is True
    assert rep_file["scale_health"]["nonfinite_count"] == 0
    assert rep_file["scale_health"]["zero_count"] == 0
    assert rep_file["dead_neurons"]["measurable"] is False
    assert rep_file["dead_neurons"]["value"] == "not measurable"
    assert rep_file["io_stats"]["under_2mb_budget"] is True
    assert rep_file["io_stats"]["header_and_stats_bytes"] < 2 * 1024 * 1024


def test_fitq_absent_kurtosis_not_fabricated(tmp_path: Path):
    fitq_file = _build_synthetic_fitq(
        tmp_path / "no_stats" / "model.fitq",
        include_stats_sidecar=False,
        include_config_sidecar=False,
    )
    rep = audit_fitq(fitq_file)
    assert rep["kurtosis"]["kurtosis_present"] is False
    assert rep["kurtosis"]["kurtosis_summary"] is None
    assert rep["kurtosis"]["per_tensor_kurtosis"] == {}


def test_fitq_fail_closed_malformed_and_truncated_files(tmp_path: Path):
    good = _build_synthetic_fitq(tmp_path / "good" / "model.fitq")
    raw = good.read_bytes()

    # 1. Truncated preamble
    p_short = tmp_path / "short.fitq"
    p_short.write_bytes(b"FITQ\x01\x00")
    with pytest.raises(FitqFormatError, match="Truncated"):
        audit_fitq(p_short)

    # 2. Wrong magic
    p_magic = tmp_path / "magic.fitq"
    p_magic.write_bytes(b"BAD!" + raw[4:])
    with pytest.raises(FitqFormatError, match="magic"):
        audit_fitq(p_magic)

    # 3. Wrong container version
    p_ver = tmp_path / "ver.fitq"
    p_ver.write_bytes(raw[:4] + struct.pack("<I", 2) + raw[8:])
    with pytest.raises(FitqFormatError, match="container version"):
        audit_fitq(p_ver)

    # 4. Misaligned header length
    p_align = tmp_path / "align.fitq"
    ver, hlen = struct.unpack("<IQ", raw[4:16])
    p_align.write_bytes(raw[:8] + struct.pack("<Q", hlen + 1) + raw[16:])
    with pytest.raises(FitqFormatError, match="Misaligned"):
        audit_fitq(p_align)

    # 5. Truncated payload
    p_trunc = tmp_path / "trunc.fitq"
    p_trunc.write_bytes(raw[:-16])
    with pytest.raises(FitqFormatError, match="Truncated FITQ payload"):
        audit_fitq(p_trunc)

    # 6. Trailing bytes after last part
    p_trail = tmp_path / "trail.fitq"
    p_trail.write_bytes(raw + b"\x00\x00\x00\x00")
    with pytest.raises(FitqFormatError, match="trailing bytes"):
        audit_fitq(p_trail)

    # 7. Tampered header byte (signature mismatch)
    p_sig = tmp_path / "sig.fitq"
    hdr_bytes = bytearray(raw[16 : 16 + hlen])
    idx = hdr_bytes.find(b'"effort":"e=1"')
    assert idx > 0
    hdr_bytes[idx + 10 : idx + 13] = b"e=2"
    p_sig.write_bytes(raw[:16] + bytes(hdr_bytes) + raw[16 + hlen :])
    with pytest.raises(FitqFormatError, match="signature mismatch"):
        audit_fitq(p_sig)

    # 8. Tampered payload byte (tensor_sha256 mismatch)
    p_pay = tmp_path / "pay.fitq"
    tampered = bytearray(raw)
    tampered[-1] ^= 0xFF
    p_pay.write_bytes(bytes(tampered))
    with pytest.raises(FitqFormatError, match="sha256 mismatch"):
        audit_fitq(p_pay, verify_payload=True)

    # 9. Non-zero gap byte between parts
    p_gap = tmp_path / "gap.fitq"
    gap_buf = bytearray(raw)
    # First part is 8 bytes at payload offset 0, followed by 56 zero gap bytes before offset 64
    gap_buf[16 + hlen + 10] = 0x55
    p_gap.write_bytes(bytes(gap_buf))
    with pytest.raises(FitqFormatError, match="Non-zero gap bytes"):
        audit_fitq(p_gap, verify_payload=True)

    # 10. Forbidden meta.sizes in 1.0 header
    p_forbid = _build_synthetic_fitq(tmp_path / "forbid" / "model.fitq", extra_meta={"sizes": {"total": 1}})
    with pytest.raises(FitqFormatError, match="forbidden"):
        audit_fitq(p_forbid)

    # 11. Ambiguous directory with 2 *.fitq files
    amb_dir = tmp_path / "ambiguous"
    amb_dir.mkdir()
    (amb_dir / "a.fitq").write_bytes(raw)
    (amb_dir / "b.fitq").write_bytes(raw)
    with pytest.raises(FitqFormatError, match="Ambiguous FITQ folder"):
        audit_fitq(amb_dir)

    # 12. Tampered sidecar listed in meta.source_files
    tamper_dir = tmp_path / "tamper_sidecar"
    _build_synthetic_fitq(tamper_dir / "model.fitq", include_stats_sidecar=True)
    (tamper_dir / "fitq_stats.json").write_text('{"stats":{}}', encoding="utf-8")
    with pytest.raises(FitqFormatError, match="integrity mismatch"):
        audit_fitq(tamper_dir)

    # 13. Unknown record: skipped by default, rejected with strict_unknown=True
    p_unk = _build_synthetic_fitq(tmp_path / "unk" / "model.fitq", unknown_record=True)
    rep_unk = audit_fitq(p_unk, strict_unknown=False)
    assert len(rep_unk["header"]["unknown_records"]) == 1
    assert rep_unk["header"]["unknown_records"][0]["name"] == "z.future_experimental.weight"
    with pytest.raises(FitqFormatError, match="Unknown FITQ record"):
        audit_fitq(p_unk, strict_unknown=True)

    # 14. CLI returns exit code 1 on malformed file
    assert cli_main(["fitq", str(p_magic)]) == 1


def test_fitq_real_local_conformance_vectors_when_present():
    """Verify against real local read-only FITQ conformance vectors when WEIGHT_XRAY_FITQ_VECTORS_DIR is set."""
    vec_env = os.environ.get("WEIGHT_XRAY_FITQ_VECTORS_DIR", "").strip()
    if not vec_env:
        return
    vec_dir = Path(vec_env)
    if not vec_dir.is_dir():
        return
    checked = 0
    for name, min_tensors in (("rows.fitq", 10), ("ends.fitq", 12), ("drafter.fitq", 8)):
        fp = vec_dir / name
        if not fp.is_file():
            continue
        rep = audit_fitq(fp, verify_payload=True)
        assert rep["status"] == "ok"
        assert rep["header"]["container_version"] == 1
        assert rep["header"]["payload_verified"] is True
        assert rep["summary"]["tensor_count"] >= min_tensors
        assert rep["summary"]["overall_bpw"] > 0.0
        md = render_fitq_markdown(rep)
        assert all(ord(ch) < 128 for ch in md)
        checked += 1
    assert checked >= 1

    # Cross-check 100% header/signature parity against fitq_read.py when present beside vectors/
    reader2_dir = vec_dir.parent / "reader2"
    if (reader2_dir / "fitq_read.py").is_file():
        import sys

        added = str(reader2_dir) not in sys.path
        if added:
            sys.path.insert(0, str(reader2_dir))
        try:
            import fitq_read  # type: ignore

            for name in ("rows.fitq", "ends.fitq", "drafter.fitq"):
                fp = vec_dir / name
                if not fp.is_file():
                    continue
                ref = fitq_read.FitqFile(str(fp), verify_hashes=True)
                got = audit_fitq(fp, verify_payload=True)
                assert got["header"]["weights_sha256"] == ref.weights_sha256
                assert got["header"]["signature"] == ref.meta["signature"]
                assert got["header"]["header_bytes"] == ref.H
                assert got["summary"]["file_bytes"] == ref.size
                assert {r["name"] for r in got["tensor_table"]} == set(ref.tensors.keys())
        finally:
            if added and str(reader2_dir) in sys.path:
                sys.path.remove(str(reader2_dir))


def test_2x_spark_uma_replication_tp_sharding_asymmetric_and_boundary_cases():
    gib = 1024 ** 3
    cfg_even = {
        "model_type": "qwen4_exp",
        "num_hidden_layers": 32,
        "hidden_size": 4096,
        "num_attention_heads": 32,
        "num_key_value_heads": 4,
        "head_dim": 128,
    }

    # 1. Exact replication of embeddings/PLE/norms/LM head vs TP-sharded other weights
    tensors = {
        "model.embed_tokens.weight": 10 * gib,
        "ple.ple_embedding.ngram_embedding.shard_0.weight": 30 * gib,
        "model.layers.0.input_layernorm.weight": 1 * gib,
        "lm_head.weight": 9 * gib,
        "model.layers.0.self_attn.q_proj.weight": 40 * gib,
        "model.layers.0.mlp.experts.0.gate_up": 60 * gib,
    }
    total_w = sum(tensors.values())  # 150 GiB total: 50 GiB replicated + 100 GiB sharded
    vf = compute_vram_fit_receipt(
        cfg_even,
        weight_bytes=total_w,
        dtype_bytes={"t4": total_w},
        tensor_bytes_by_name=tensors,
    )
    # Generic single-GPU profiles preserved
    assert set(vf["metrics"]["cards"].keys()) == {f"{c}GB" for c in CARD_CLASSES_GB}
    assert vf["metrics"]["cards"]["128GB"]["fits"] is False
    assert vf["status"] == "WARN"  # single-GPU status preserved

    sp = vf["metrics"]["spark_2x_uma"]
    assert sp["profile"] == "2x128gb_spark_uma"
    assert sp["profile_alias"] == "2x_spark_128gb_uma"
    assert sp["node_usable_uma_gib"] == [121.0, 121.0]
    assert sp["node_roce_staging_gib"] == [2.0, 2.0]
    assert sp["breakdown_source"] == "tensor_exact"
    assert sp["replicated_total_gib"] == pytest.approx(50.0)
    assert sp["sharded_total_gib"] == pytest.approx(100.0)
    assert sp["asymmetric"] is False
    # Each node gets 50 GiB replicated + 50 GiB sharded = 100 GiB weights
    for nd in sp["nodes"]:
        assert nd["uma_capacity_gb"] == 128.0
        assert nd["usable_uma_gib"] == 121.0
        assert nd["roce_staging_gib"] == 2.0
        assert nd["replicated_weights_gib"] == pytest.approx(50.0)
        assert nd["sharded_weights_gib"] == pytest.approx(50.0)
        assert nd["total_weights_gib"] == pytest.approx(100.0)
        assert nd["kv_heads"] == 2
        assert nd["kv_share"] == pytest.approx(0.5)
    assert sp["fits_128k_fp8"] is True

    # 2. Per-node failure even when total weights (155 GiB) << 256 GB pooled UMA!
    heavy_rep_tensors = {
        "model.embed_tokens.weight": 15 * gib,
        "ple.ple_embedding.ngram_embedding.shard_0.weight": 70 * gib,
        "model.norm.weight": 1 * gib,
        "lm_head.weight": 9 * gib,
        "model.layers.0.mlp.down_proj.weight": 60 * gib,
    }
    sp_fail = compute_2x_spark_uma_profile(
        cfg_even,
        weight_bytes=sum(heavy_rep_tensors.values()),  # 155 GiB total, 95 GiB replicated + 60 GiB sharded
        kv_cache_gib={"bf16": {"8k": 0.5, "32k": 2.0, "128k": 8.0}, "fp8": {"8k": 0.25, "32k": 1.0, "128k": 4.0}},
        kv_estimated=True,
        n_kv_heads=4,
        tensor_bytes_by_name=heavy_rep_tensors,
    )
    # Per node: 95 + 30 = 125 GiB weights + 2 GiB RoCE + 4 GiB overhead + 2 GiB KV = 133 GiB > 121 GiB usable
    assert sp_fail["nodes"][0]["total_weights_gib"] == pytest.approx(125.0)
    assert sp_fail["fits_weights_only"] is False
    assert sp_fail["fits_128k_fp8"] is False

    # 3. Exact boundary case at 121.0 GiB usable UMA (with 2.0 GiB RoCE staging)
    kv_exact = {"bf16": {"8k": 1.0, "32k": 2.0, "128k": 8.0}, "fp8": {"8k": 0.5, "32k": 1.0, "128k": 4.0}}
    # Replicated 20 GiB + sharded 182 GiB (91/node) = 111 GiB/node + 2 GiB KV + 2 GiB RoCE + 6 GiB overhead = 121.000 GiB
    boundary_tensors = {
        "model.embed_tokens.weight": 20 * gib,
        "model.layers.0.mlp.down_proj.weight": 182 * gib,
    }
    sp_exact = compute_2x_spark_uma_profile(
        cfg_even,
        weight_bytes=202 * gib,
        kv_cache_gib=kv_exact,
        kv_estimated=True,
        n_kv_heads=4,
        tensor_bytes_by_name=boundary_tensors,
        node_overheads_gib=(6.0, 6.0),
    )
    assert sp_exact["fits_128k_fp8"] is True
    assert sp_exact["min_headroom_128k_fp8_gib"] == pytest.approx(0.0, abs=1e-6)

    sp_over = compute_2x_spark_uma_profile(
        cfg_even,
        weight_bytes=202 * gib,
        kv_cache_gib=kv_exact,
        kv_estimated=True,
        n_kv_heads=4,
        tensor_bytes_by_name=boundary_tensors,
        node_overheads_gib=(6.01, 6.0),
    )
    assert sp_over["asymmetric"] is True
    assert sp_over["nodes"][0]["fits_128k_fp8"] is False
    assert sp_over["nodes"][1]["fits_128k_fp8"] is True
    assert sp_over["fits_128k_fp8"] is False
    assert sp_over["bottleneck_node"] == "spark-0"

    # 4. Asymmetric odd KV heads (n_kv_heads=3 -> spark-0 gets 2/3, spark-1 gets 1/3)
    kv_odd = {"bf16": {"8k": 1.5, "32k": 6.0, "128k": 24.0}, "fp8": {"8k": 0.75, "32k": 3.0, "128k": 12.0}}
    # 109 GiB weights/node + 2 GiB RoCE + 4 GiB overhead = 115 GiB; spark-0 KV = 8 GiB -> 123 (NO); spark-1 KV = 4 GiB -> 119 (YES)
    odd_tensors = {"model.layers.0.mlp.down_proj.weight": 218 * gib}
    sp_odd = compute_2x_spark_uma_profile(
        cfg_even,
        weight_bytes=218 * gib,
        kv_cache_gib=kv_odd,
        kv_estimated=True,
        n_kv_heads=3,
        tensor_bytes_by_name=odd_tensors,
        node_overheads_gib=(4.0, 4.0),
    )
    assert sp_odd["kv_sharding_mode"] == "tp2_asymmetric_kv_heads"
    assert sp_odd["asymmetric"] is True
    assert sp_odd["nodes"][0]["kv_heads"] == 2
    assert sp_odd["nodes"][1]["kv_heads"] == 1
    assert sp_odd["nodes"][0]["fits_128k_fp8"] is False
    assert sp_odd["nodes"][1]["fits_128k_fp8"] is True
    assert sp_odd["fits_128k_fp8"] is False
    assert sp_odd["bottleneck_node"] == "spark-0"

    # 5. Single KV head MQA (n_kv_heads=1 -> replicated KV on both nodes)
    sp_mqa = compute_2x_spark_uma_profile(
        cfg_even,
        weight_bytes=100 * gib,
        kv_cache_gib=kv_exact,
        kv_estimated=True,
        n_kv_heads=1,
        tensor_bytes_by_name={"model.layers.0.mlp.down_proj.weight": 100 * gib},
    )
    assert sp_mqa["kv_sharding_mode"] == "replicated_single_kv_head"
    assert sp_mqa["nodes"][0]["kv_share"] == pytest.approx(1.0)
    assert sp_mqa["nodes"][1]["kv_share"] == pytest.approx(1.0)
    assert sp_mqa["nodes"][0]["kv_cache_gib"]["fp8"]["128k"] == pytest.approx(4.0)

    # 6. Asymmetric TP weight split (0.62 / 0.38) -> spark-0 overflows, spark-1 fits
    sp_asym_w = compute_2x_spark_uma_profile(
        cfg_even,
        weight_bytes=200 * gib,
        kv_cache_gib=kv_exact,
        kv_estimated=True,
        n_kv_heads=4,
        tensor_bytes_by_name={"model.layers.0.mlp.down_proj.weight": 200 * gib},
        tp_weight_split=(0.62, 0.38),
        node_overheads_gib=(4.0, 4.0),
    )
    assert sp_asym_w["asymmetric"] is True
    assert sp_asym_w["nodes"][0]["total_weights_gib"] == pytest.approx(124.0)
    assert sp_asym_w["nodes"][1]["total_weights_gib"] == pytest.approx(76.0)
    assert sp_asym_w["nodes"][0]["fits_128k_fp8"] is False
    assert sp_asym_w["nodes"][1]["fits_128k_fp8"] is True
    assert sp_asym_w["fits_128k_fp8"] is False
    assert sp_asym_w["bottleneck_node"] == "spark-0"

    # 7. Markdown rendering includes both single-GPU and 2x Spark sections
    md = render_health_markdown(
        {
            "target": "synthetic-qwen4",
            "status": "ok",
            "overall_status": "WARN",
            "format": "fitq",
            "arch_family": "qwen4_exp",
            "source": "local_fitq",
            "mode": "quick",
            "network_mb_downloaded": 0.0,
            "elapsed_sec": 0.01,
            "flags": [],
            "checks": {"vram_fit": vf},
        }
    )
    assert "| 128 GB |" in md
    assert "### 2x DGX Spark (2x 128 GB UMA, TP=2 Per-Node Fit)" in md
    assert "| `spark-0` |" in md and "| `spark-1` |" in md


def test_version_060_and_exports():
    assert weight_xray.__version__ == "0.6.0"
    assert hasattr(weight_xray, "audit_fitq")
    assert hasattr(weight_xray, "parse_fitq_header")
    assert hasattr(weight_xray, "compute_2x_spark_uma_profile")


def test_2x128gb_spark_uma_240_53_vs_206_26_boundary_fixtures():
    """
    Brief P0-2 L4 boundary fixture:
      - Unpruned 240.53 GiB checkpoint overflows separate 121 GiB/node usable UMA -> FAIL.
      - Ragged-pruned 206.26 GiB checkpoint fits each 121 GiB/node usable UMA with RoCE staging + KV -> PASS.
    """
    gib = 1024 ** 3
    hybrid_422b_cfg = {
        "model_type": "qwen4_moe_text",
        "num_hidden_layers": 36,
        "hidden_size": 5120,
        "num_attention_heads": 32,
        "num_key_value_heads": 4,
        "head_dim": 128,
        "layer_types": ["linear_attention", "linear_attention", "linear_attention", "full_attention"] * 9,
    }
    # Replicated embeddings + norms + lm_head = 10.0 GiB/node; remainder TP-sharded across 2 nodes
    rep_bytes = int(round(10.0 * gib))
    unpruned_total = int(round(240.53 * gib))
    pruned_total = int(round(206.26 * gib))

    unpruned_tensors = {
        "model.embed_tokens.weight": int(round(4.5 * gib)),
        "lm_head.weight": int(round(4.5 * gib)),
        "model.norm.weight": int(round(1.0 * gib)),
        "model.layers.0.mlp.experts.0.gate_up": unpruned_total - rep_bytes,
    }
    pruned_tensors = {
        "model.embed_tokens.weight": int(round(4.5 * gib)),
        "lm_head.weight": int(round(4.5 * gib)),
        "model.norm.weight": int(round(1.0 * gib)),
        "model.layers.0.mlp.experts.0.gate_up": pruned_total - rep_bytes,
    }

    vf_unpruned = compute_vram_fit_receipt(
        hybrid_422b_cfg,
        weight_bytes=unpruned_total,
        dtype_bytes={"U8": unpruned_total},
        tensor_bytes_by_name=unpruned_tensors,
    )
    sp_unpruned = vf_unpruned["metrics"]["multi_node_profiles"]["2x128gb_spark_uma"]
    # Per node: 10.0 + (230.53 / 2) = 125.265 GiB weights alone > 121.0 GiB usable UMA -> FAIL
    assert sp_unpruned["nodes"][0]["total_weights_gib"] > 121.0
    assert sp_unpruned["fits_weights_only"] is False
    assert sp_unpruned["fits_128k_fp8"] is False

    vf_pruned = compute_vram_fit_receipt(
        hybrid_422b_cfg,
        weight_bytes=pruned_total,
        dtype_bytes={"U8": pruned_total},
        tensor_bytes_by_name=pruned_tensors,
    )
    sp_pruned = vf_pruned["metrics"]["multi_node_profiles"]["2x128gb_spark_uma"]
    # Per node: 10.0 + (196.26 / 2) = 108.13 GiB weights + 2.0 GiB RoCE + 4.0 GiB overhead + 0.5625 GiB FP8 KV = 114.69 GiB <= 121.0 GiB -> PASS
    assert sp_pruned["nodes"][0]["total_weights_gib"] == pytest.approx(108.13, abs=0.02)
    assert sp_pruned["fits_weights_only"] is True
    assert sp_pruned["fits_128k_fp8"] is True
    assert sp_pruned["min_headroom_128k_fp8_gib"] > 5.0


def test_fitq_http_range_offline_mock_under_2mb_and_scale_health(tmp_path: Path, monkeypatch):
    """Offline mock of bounded HTTP Range FITQ header + fitq_stats.json + scale health (< 2 MB)."""
    from weight_xray.health import ByteTracker, run_health_suite

    model_dir = tmp_path / "remote_fitq_src"
    fitq_file = _build_synthetic_fitq(model_dir / "model.fitq", include_stats_sidecar=True, include_config_sidecar=True)
    file_blobs = {
        "model.fitq": fitq_file.read_bytes(),
        "fitq_stats.json": (model_dir / "fitq_stats.json").read_bytes(),
        "config.json": (model_dir / "config.json").read_bytes(),
    }

    class _MockRangeClient:
        def __init__(self, repo_id: str, blobs: dict[str, bytes]):
            self.repo_id = repo_id
            self.blobs = blobs
            self.tracker = ByteTracker(2 * 1024 * 1024)
            self.workers = 2

        def list_repo_files_with_sizes(self, recursive: bool = False):
            return [(k, len(v)) for k, v in sorted(self.blobs.items())]

        def http_get_range_prefix(self, filename: str, offset: int, length: int, reserved: bool = False) -> bytes:
            data = self.blobs[filename][offset : offset + length]
            assert self.tracker.add_checked(len(data))
            return data

    mock_client = _MockRangeClient("aktor-lab/mock-fitq-model", file_blobs)
    rep = audit_fitq("aktor-lab/mock-fitq-model", range_client=mock_client, verify_payload=False)
    assert rep["status"] == "ok"
    assert rep["source"] == "remote_fitq_http_range"
    assert rep["io_stats"]["under_2mb_budget"] is True
    assert rep["io_stats"]["header_and_stats_bytes"] < 2 * 1024 * 1024
    assert mock_client.tracker.get() < 2 * 1024 * 1024
    assert rep["metadata"]["fitq_stats_verified"] is True
    assert rep["scale_health"]["status"] == "PASS"
    assert rep["dead_neurons"]["measurable"] is False
    assert rep["dead_neurons"]["value"] == "not measurable"

    # Remote health suite using monkeypatched HFRangeClient
    monkeypatch.setattr(
        "weight_xray.health.HFRangeClient",
        lambda repo_id, **kwargs: _MockRangeClient(repo_id, file_blobs),
    )
    hrep = run_health_suite("aktor-lab/mock-fitq-model", mode="quick", max_gb=0.05)
    assert hrep["status"] == "ok"
    assert hrep["source"] == "remote_fitq"
    assert hrep["format"] == "fitq"
    assert hrep["network_bytes_downloaded"] < 2 * 1024 * 1024
    assert "2x128gb_spark_uma" in hrep["checks"]["vram_fit"]["metrics"]["multi_node_profiles"]

    # Ambiguous remote repo with 2 *.fitq files fails closed
    amb_client = _MockRangeClient(
        "aktor-lab/amb-fitq",
        {"a.fitq": file_blobs["model.fitq"], "b.fitq": file_blobs["model.fitq"]},
    )
    with pytest.raises(FitqFormatError, match="Ambiguous remote FITQ repo"):
        audit_fitq("aktor-lab/amb-fitq", range_client=amb_client)

    # Corrupted fp16 scale (NaN + zero in s_row) is caught by scale_health -> FAIL
    bad_src = _build_synthetic_fitq(
        tmp_path / "bad_scale_dir" / "model.fitq",
        include_stats_sidecar=False,
        include_config_sidecar=False,
    )
    bad_raw = bytearray(bad_src.read_bytes())
    parsed_hdr = parse_fitq_header(bad_src, verify_payload=False)
    pay_off = parsed_hdr["payload_offset"]
    srow_off, _ = parsed_hdr["header"]["tensors"]["lm_head.weight"]["parts"]["s_row"]
    # Inject fp16 NaN (0x7E00) and fp16 +0.0 (0x0000) into s_row
    bad_raw[pay_off + srow_off : pay_off + srow_off + 4] = struct.pack("<HH", 0x7E00, 0x0000)
    bad_file = tmp_path / "bad_scale.fitq"
    bad_file.write_bytes(bytes(bad_raw))
    rep_bad_scale = audit_fitq(bad_file, verify_payload=False, inspect_scales=True)
    assert rep_bad_scale["scale_health"]["status"] == "FAIL"
    assert rep_bad_scale["scale_health"]["nonfinite_count"] == 1
    assert rep_bad_scale["scale_health"]["zero_count"] == 1
