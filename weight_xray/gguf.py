"""
First-class GGUF (v2/v3) metadata parser and quantized block dead-weight decoder.

Supports:
  - Local single-file and split multi-shard GGUFs (model-00001-of-0000N.gguf).
  - Remote Hugging Face HTTP Range streaming (zero full shard downloads).
  - Block decoding for Q4_K, Q6_K, Q8_0, IQ4_NL, IQ4_XS, MXFP4, BF16, F16, F32.
  - Pure NumPy + Python stdlib (zero mandatory llama-cpp-python or gguf package).
"""

from __future__ import annotations

from pathlib import Path
import re
import struct
from typing import Any, Callable

import numpy as np

from .formats import E2M1_LUT, bf16_u16_to_f32
from .hf_range import HFRangeClient
from .safetensors_io import (
    MAX_GGUF_ARRAY_COUNT,
    MAX_GGUF_HEADER_BYTES,
    MAX_GGUF_KV_COUNT,
    MAX_GGUF_NDIMS,
    MAX_GGUF_TENSOR_COUNT,
)

GGML_TYPE_NAMES: dict[int, str] = {
    0: "F32",
    1: "F16",
    2: "Q4_0",
    3: "Q4_1",
    6: "Q5_0",
    7: "Q5_1",
    8: "Q8_0",
    9: "Q8_1",
    10: "Q2_K",
    11: "Q3_K",
    12: "Q4_K",
    13: "Q5_K",
    14: "Q6_K",
    15: "Q8_K",
    16: "IQ2_XXS",
    17: "IQ2_XS",
    18: "IQ3_XXS",
    19: "IQ1_S",
    20: "IQ4_NL",
    21: "IQ3_S",
    22: "IQ2_S",
    23: "IQ4_XS",
    24: "I8",
    25: "I16",
    26: "I32",
    27: "I64",
    28: "F64",
    29: "IQ1_M",
    30: "BF16",
    34: "TQ1_0",
    35: "TQ2_0",
    39: "MXFP4",
}

GGML_BLOCK_INFO: dict[str, tuple[int, int]] = {
    "F32": (1, 4),
    "F16": (1, 2),
    "BF16": (1, 2),
    "F64": (1, 8),
    "I8": (1, 1),
    "I16": (1, 2),
    "I32": (1, 4),
    "I64": (1, 8),
    "Q4_0": (32, 18),
    "Q4_1": (32, 20),
    "Q5_0": (32, 22),
    "Q5_1": (32, 24),
    "Q8_0": (32, 34),
    "Q8_1": (32, 36),
    "Q2_K": (256, 84),
    "Q3_K": (256, 110),
    "Q4_K": (256, 144),
    "Q5_K": (256, 176),
    "Q6_K": (256, 210),
    "Q8_K": (256, 292),
    "IQ4_NL": (32, 18),
    "IQ4_XS": (256, 136),
    "MXFP4": (32, 17),
}

DECODABLE_GGUF_TYPES = frozenset(
    {"Q4_K", "Q6_K", "Q8_0", "IQ4_NL", "IQ4_XS", "MXFP4", "BF16", "F16", "F32"}
)

# Non-linear 4-bit lookup table used by IQ4_NL and IQ4_XS (from ggml)
KVALUES_IQ4NL = np.array(
    [-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113],
    dtype=np.float32,
)

_GGUF_SCALAR_FMT: dict[int, tuple[str, int]] = {
    0: ("<B", 1),
    1: ("<b", 1),
    2: ("<H", 2),
    3: ("<h", 2),
    4: ("<I", 4),
    5: ("<i", 4),
    6: ("<f", 4),
    7: ("<?", 1),
    10: ("<Q", 8),
    11: ("<q", 8),
    12: ("<d", 8),
}

_SPLIT_RE = re.compile(r"^(.*?)-(\d+)-of-(\d+)\.gguf$", re.IGNORECASE)
_BLK_DOWN_RE = re.compile(r"^blk\.(\d+)\.ffn_down(?:_exps)?\.weight$")


class _BufferedByteReader:
    """Minimal seekable-forward reader backed by a fetch(start, length) callback."""

    def __init__(self, fetch_fn: Callable[[int, int], bytes], chunk_size: int = 256 * 1024) -> None:
        self._fetch = fetch_fn
        self._chunk = max(4096, int(chunk_size))
        self._buf = bytearray()
        self._base = 0
        self._pos = 0
        self._eof = False

    def tell(self) -> int:
        return self._pos

    def _ensure(self, n: int) -> None:
        need = (self._pos - self._base) + n
        while len(self._buf) < need and not self._eof:
            fetch_start = self._base + len(self._buf)
            to_read = max(self._chunk, need - len(self._buf))
            chunk = self._fetch(fetch_start, to_read)
            if not chunk:
                self._eof = True
                break
            self._buf.extend(chunk)
            if len(chunk) < to_read:
                self._eof = True

    def read(self, n: int) -> bytes:
        if n <= 0:
            return b""
        self._ensure(n)
        off = self._pos - self._base
        out = bytes(self._buf[off : off + n])
        self._pos += len(out)
        return out

    def skip(self, n: int) -> None:
        if n <= 0:
            return
        buf_end = self._base + len(self._buf)
        if self._pos + n <= buf_end:
            self._pos += n
            return
        # Drop buffer and jump directly without downloading skipped array bytes
        self._pos += n
        self._base = self._pos
        self._buf.clear()


def _read_str(r: _BufferedByteReader) -> str:
    lb = r.read(8)
    if len(lb) != 8:
        raise ValueError("Truncated GGUF string length")
    length = struct.unpack("<Q", lb)[0]
    if length > 64 * 1024 * 1024:
        raise ValueError(f"Unreasonable GGUF string length: {length}")
    raw = r.read(length)
    if len(raw) != length:
        raise ValueError("Truncated GGUF string body")
    return raw.decode("utf-8", errors="replace")


def _read_value(r: _BufferedByteReader, vtype: int) -> Any:
    if vtype in _GGUF_SCALAR_FMT:
        fmt, sz = _GGUF_SCALAR_FMT[vtype]
        raw = r.read(sz)
        if len(raw) != sz:
            raise ValueError("Truncated GGUF scalar value")
        return struct.unpack(fmt, raw)[0]
    if vtype == 8:
        return _read_str(r)
    if vtype == 9:
        hdr = r.read(12)
        if len(hdr) != 12:
            raise ValueError("Truncated GGUF array header")
        elem_type, count = struct.unpack("<IQ", hdr)
        if count > MAX_GGUF_ARRAY_COUNT:
            raise ValueError(f"Unreasonable GGUF array length: {count}")
        if elem_type in _GGUF_SCALAR_FMT:
            _, sz = _GGUF_SCALAR_FMT[elem_type]
            r.skip(sz * count)
            return f"<array[{count}]>"
        for _ in range(count):
            _read_value(r, elem_type)
        return f"<array[{count}]>"
    raise ValueError(f"Unknown GGUF value type: {vtype}")


def _align_up(val: int, alignment: int) -> int:
    if alignment <= 1:
        return val
    return ((val + alignment - 1) // alignment) * alignment


def parse_gguf_header_from_reader(
    reader: _BufferedByteReader,
    name: str,
    file_size_bytes: int | None = None,
) -> dict[str, Any]:
    """Parse a GGUF v2/v3 header, KV metadata, and tensor directory from a forward reader."""
    magic = reader.read(4)
    if magic != b"GGUF":
        raise ValueError(f"Not a GGUF file (magic={magic!r}): {name}")
    hdr = reader.read(20)
    if len(hdr) != 20:
        raise ValueError("Truncated GGUF header")
    version, tensor_count, kv_count = struct.unpack("<IQQ", hdr)
    if version not in (2, 3):
        raise ValueError(f"Unsupported GGUF version {version}")
    if kv_count > MAX_GGUF_KV_COUNT:
        raise ValueError(f"Unreasonable GGUF kv_count: {kv_count}")
    if tensor_count > MAX_GGUF_TENSOR_COUNT:
        raise ValueError(f"Unreasonable GGUF tensor_count: {tensor_count}")

    metadata: dict[str, Any] = {}
    for _ in range(kv_count):
        if reader.tell() > MAX_GGUF_HEADER_BYTES:
            raise ValueError(f"GGUF metadata exceeded {MAX_GGUF_HEADER_BYTES} bytes cap")
        key = _read_str(reader)
        vt_raw = reader.read(4)
        if len(vt_raw) != 4:
            raise ValueError("Truncated GGUF value type")
        vtype = struct.unpack("<I", vt_raw)[0]
        val = _read_value(reader, vtype)
        if not (isinstance(val, str) and val.startswith("<array[")):
            metadata[key] = val

    tensors: list[dict[str, Any]] = []
    type_counts: dict[str, int] = {}
    total_est_bytes = 0
    for _ in range(tensor_count):
        if reader.tell() > MAX_GGUF_HEADER_BYTES:
            raise ValueError(f"GGUF header exceeded {MAX_GGUF_HEADER_BYTES} bytes cap")
        tname_str = _read_str(reader)
        nd_raw = reader.read(4)
        if len(nd_raw) != 4:
            raise ValueError("Truncated GGUF tensor ndims")
        ndims = struct.unpack("<I", nd_raw)[0]
        if ndims > MAX_GGUF_NDIMS:
            raise ValueError(f"Unreasonable GGUF tensor ndims: {ndims}")
        dims_raw = reader.read(8 * ndims)
        if len(dims_raw) != 8 * ndims:
            raise ValueError("Truncated GGUF tensor dims")
        # GGUF dims are ordered fastest-changing first (ne[0], ne[1], ...)
        dims = list(struct.unpack(f"<{ndims}Q", dims_raw))
        tail = reader.read(12)
        if len(tail) != 12:
            raise ValueError("Truncated GGUF tensor tail")
        ggml_type, offset = struct.unpack("<IQ", tail)
        tname = GGML_TYPE_NAMES.get(ggml_type, f"TYPE_{ggml_type}")
        type_counts[tname] = type_counts.get(tname, 0) + 1
        n_elems = 1
        for d in dims:
            n_elems *= max(1, int(d))
        blk_info = GGML_BLOCK_INFO.get(tname)
        est_bytes = (n_elems // blk_info[0]) * blk_info[1] if blk_info else 0
        total_est_bytes += est_bytes
        tensors.append(
            {
                "name": tname_str,
                "shape": dims,
                "type": tname,
                "offset": int(offset),
                "est_bytes": int(est_bytes),
                "shard": name,
            }
        )

    alignment = int(metadata.get("general.alignment", 32) or 32)
    data_offset = _align_up(reader.tell(), alignment)
    for t in tensors:
        t["abs_offset"] = data_offset + t["offset"]

    arch = str(metadata.get("general.architecture", "unknown"))
    quantized_types = sorted(t for t in type_counts if t not in ("F32", "F16", "BF16", "F64"))
    return {
        "format": "gguf",
        "path": name,
        "file_size_bytes": file_size_bytes or 0,
        "gguf_version": version,
        "architecture": arch,
        "model_name": str(metadata.get("general.name", name)),
        "alignment": alignment,
        "data_offset": data_offset,
        "tensor_count": tensor_count,
        "kv_count": kv_count,
        "metadata": metadata,
        "type_counts": type_counts,
        "quantized_types": quantized_types,
        "total_est_tensor_bytes": total_est_bytes,
        "tensors_sample": tensors[:40],
        "tensors": tensors,
        "note": (
            "GGUF sampling inspects exact zeros, zero-scale quant blocks, dequantized reconstruction RMS, "
            "and row-distributed sampled neuron columns for Q4_K, Q6_K, Q8_0, IQ4_NL, IQ4_XS, MXFP4, BF16, F16, and F32. "
            "Quant-block zero counts are reported separately and are not dead neurons."
        ),
    }


def parse_gguf_local(path: str | Path) -> dict[str, Any]:
    p = Path(path)
    size = p.stat().st_size
    with open(p, "rb") as f:
        def _fetch(start: int, length: int) -> bytes:
            f.seek(start)
            return f.read(length)

        r = _BufferedByteReader(_fetch, chunk_size=256 * 1024)
        return parse_gguf_header_from_reader(r, name=str(p), file_size_bytes=size)


def parse_gguf_remote(client: HFRangeClient, filename: str) -> dict[str, Any]:
    def _fetch(start: int, length: int) -> bytes:
        return client.http_get_range_prefix(filename, start, length)

    r = _BufferedByteReader(_fetch, chunk_size=256 * 1024)
    return parse_gguf_header_from_reader(r, name=filename, file_size_bytes=0)


def group_split_ggufs(filenames: list[str]) -> list[list[str]]:
    """Group split GGUF files (e.g. X-00001-of-00004.gguf) sorted by shard index."""
    groups: dict[str, list[tuple[int, str]]] = {}
    singles: list[list[str]] = []
    for fn in sorted(filenames):
        if not fn.lower().endswith(".gguf"):
            continue
        m = _SPLIT_RE.match(Path(fn).name)
        if m:
            stem = str(Path(fn).parent / m.group(1)) if str(Path(fn).parent) != "." else m.group(1)
            groups.setdefault(stem, []).append((int(m.group(2)), fn))
        else:
            singles.append([fn])
    out = singles + [[fn for _, fn in sorted(items)] for items in groups.values()]
    return out


def merge_gguf_headers(headers: list[dict[str, Any]]) -> dict[str, Any]:
    """Merge one or more split GGUF shard headers into a unified view."""
    if len(headers) == 1:
        h = dict(headers[0])
        h["shards"] = [h["path"]]
        h["is_split"] = False
        return h
    base = dict(headers[0])
    tensors: list[dict[str, Any]] = []
    type_counts: dict[str, int] = {}
    total_est_bytes = 0
    total_size = 0
    shards: list[str] = []
    shard_data_offsets: dict[str, int] = {}
    for h in headers:
        shards.append(h["path"])
        shard_data_offsets[h["path"]] = int(h["data_offset"])
        total_size += int(h.get("file_size_bytes", 0))
        total_est_bytes += int(h.get("total_est_tensor_bytes", 0))
        tensors.extend(h["tensors"])
        for k, v in h["type_counts"].items():
            type_counts[k] = type_counts.get(k, 0) + int(v)
    base["shards"] = shards
    base["shard_data_offsets"] = shard_data_offsets
    base["is_split"] = True
    base["file_size_bytes"] = total_size
    base["tensor_count"] = len(tensors)
    base["type_counts"] = type_counts
    base["quantized_types"] = sorted(t for t in type_counts if t not in ("F32", "F16", "BF16", "F64"))
    base["total_est_tensor_bytes"] = total_est_bytes
    base["tensors"] = tensors
    base["tensors_sample"] = tensors[:40]
    return base


# =====================================================================
# Quantized Block Decoding
# =====================================================================

def _decode_scale_min_k4(scales: np.ndarray, j: int) -> tuple[np.ndarray, np.ndarray]:
    """Decode Q4_K 6-bit scale and min for sub-block j in [0..7]. scales: [n_blk, 12] u8."""
    if j < 4:
        d = scales[:, j] & 63
        m = scales[:, j + 4] & 63
    else:
        d = (scales[:, j + 4] & 0x0F) | ((scales[:, j - 4] >> 6) << 4)
        m = (scales[:, j + 4] >> 4) | ((scales[:, j] >> 6) << 4)
    return d.astype(np.float32), m.astype(np.float32)


def decode_gguf_blocks(raw: bytes, ggml_type: str) -> dict[str, Any]:
    """
    Decode raw GGUF tensor block bytes and compute dead/zero/near-zero block metrics.
    Returns structured stats without inflating giant arrays beyond the sampled bytes.
    """
    if ggml_type not in DECODABLE_GGUF_TYPES:
        return {
            "type": ggml_type,
            "supported": False,
            "total_elems": 0,
            "zero_elems": 0,
            "zero_blocks": 0,
            "total_blocks": 0,
            "zero_scale_blocks": 0,
            "dead_elems": 0,
            "rms": None,
        }

    if ggml_type == "F32":
        u = np.frombuffer(raw, dtype=np.uint32)
        f = np.frombuffer(raw, dtype=np.float32)
        pos_z = int(np.count_nonzero(u == 0x00000000))
        neg_z = int(np.count_nonzero(u == 0x80000000))
        return _summarize_float_block(f, pos_z, neg_z, "F32")

    if ggml_type == "F16":
        u = np.frombuffer(raw, dtype=np.uint16)
        f = np.frombuffer(raw, dtype=np.float16).astype(np.float32)
        pos_z = int(np.count_nonzero(u == 0x0000))
        neg_z = int(np.count_nonzero(u == 0x8000))
        return _summarize_float_block(f, pos_z, neg_z, "F16")

    if ggml_type == "BF16":
        u = np.frombuffer(raw, dtype=np.uint16)
        f = bf16_u16_to_f32(u)
        pos_z = int(np.count_nonzero(u == 0x0000))
        neg_z = int(np.count_nonzero(u == 0x8000))
        return _summarize_float_block(f, pos_z, neg_z, "BF16")

    elems_per_blk, bytes_per_blk = GGML_BLOCK_INFO[ggml_type]
    n_blk = len(raw) // bytes_per_blk
    if n_blk == 0:
        return {
            "type": ggml_type,
            "supported": True,
            "total_elems": 0,
            "zero_elems": 0,
            "pos_zero_elems": 0,
            "neg_zero_elems": 0,
            "zero_blocks": 0,
            "total_blocks": 0,
            "zero_scale_blocks": 0,
            "near_zero_blocks": 0,
            "rms": 0.0,
        }

    buf = np.frombuffer(raw[: n_blk * bytes_per_blk], dtype=np.uint8).reshape(n_blk, bytes_per_blk)

    if ggml_type == "Q8_0":
        # [d: f16 (2B), qs: i8 (32B)]
        d = buf[:, :2].copy().view(np.float16).reshape(n_blk).astype(np.float32)
        qs = buf[:, 2:].view(np.int8).astype(np.float32)
        d_zero = np.isnan(d) | (d == 0.0)
        vals = qs * d[:, None]
        z_elem = (vals == 0.0)
        zero_blk = np.all(z_elem, axis=1)
        blk_rms = np.sqrt(np.mean(vals * vals, axis=1))
        return _pack_block_stats(ggml_type, n_blk, elems_per_blk, z_elem, d_zero, zero_blk, blk_rms, vals)

    if ggml_type == "Q4_K":
        # [d: f16 (2B), dmin: f16 (2B), scales: u8 (12B), qs: u8 (128B)]
        d = buf[:, 0:2].copy().view(np.float16).reshape(n_blk).astype(np.float32)
        dmin = buf[:, 2:4].copy().view(np.float16).reshape(n_blk).astype(np.float32)
        scales = buf[:, 4:16]
        qs = buf[:, 16:144]
        d_zero = (d == 0.0) & (dmin == 0.0)
        vals = np.empty((n_blk, 256), dtype=np.float32)
        for j in range(4):
            sc1, m1 = _decode_scale_min_k4(scales, 2 * j)
            sc2, m2 = _decode_scale_min_k4(scales, 2 * j + 1)
            q_chunk = qs[:, j * 32 : (j + 1) * 32]
            lo = (q_chunk & 0x0F).astype(np.float32)
            hi = (q_chunk >> 4).astype(np.float32)
            vals[:, j * 64 : j * 64 + 32] = (d * sc1)[:, None] * lo - (dmin * m1)[:, None]
            vals[:, j * 64 + 32 : (j + 1) * 64] = (d * sc2)[:, None] * hi - (dmin * m2)[:, None]
        z_elem = vals == 0.0
        zero_blk = np.all(z_elem, axis=1)
        blk_rms = np.sqrt(np.mean(vals * vals, axis=1))
        return _pack_block_stats(ggml_type, n_blk, elems_per_blk, z_elem, d_zero, zero_blk, blk_rms, vals)

    if ggml_type == "Q6_K":
        # [ql: u8 (128B), qh: u8 (64B), scales: i8 (16B), d: f16 (2B)]
        ql = buf[:, 0:128]
        qh = buf[:, 128:192]
        sc = buf[:, 192:208].view(np.int8).astype(np.float32)
        d = buf[:, 208:210].copy().view(np.float16).reshape(n_blk).astype(np.float32)
        d_zero = d == 0.0
        vals = np.empty((n_blk, 256), dtype=np.float32)
        for h_idx in range(2):
            ql_h = ql[:, h_idx * 64 : (h_idx + 1) * 64]
            qh_h = qh[:, h_idx * 32 : (h_idx + 1) * 32]
            sc_h = sc[:, h_idx * 8 : (h_idx + 1) * 8]
            q1 = ((ql_h[:, 0:32] & 0x0F) | (((qh_h >> 0) & 3) << 4)).astype(np.int16) - 32
            q2 = ((ql_h[:, 32:64] & 0x0F) | (((qh_h >> 2) & 3) << 4)).astype(np.int16) - 32
            q3 = ((ql_h[:, 0:32] >> 4) | (((qh_h >> 4) & 3) << 4)).astype(np.int16) - 32
            q4 = ((ql_h[:, 32:64] >> 4) | (((qh_h >> 6) & 3) << 4)).astype(np.int16) - 32
            base = h_idx * 128
            vals[:, base + 0 : base + 16] = (d * sc_h[:, 0])[:, None] * q1[:, :16]
            vals[:, base + 16 : base + 32] = (d * sc_h[:, 1])[:, None] * q1[:, 16:]
            vals[:, base + 32 : base + 48] = (d * sc_h[:, 2])[:, None] * q2[:, :16]
            vals[:, base + 48 : base + 64] = (d * sc_h[:, 3])[:, None] * q2[:, 16:]
            vals[:, base + 64 : base + 80] = (d * sc_h[:, 4])[:, None] * q3[:, :16]
            vals[:, base + 80 : base + 96] = (d * sc_h[:, 5])[:, None] * q3[:, 16:]
            vals[:, base + 96 : base + 112] = (d * sc_h[:, 6])[:, None] * q4[:, :16]
            vals[:, base + 112 : base + 128] = (d * sc_h[:, 7])[:, None] * q4[:, 16:]
        z_elem = vals == 0.0
        zero_blk = np.all(z_elem, axis=1)
        blk_rms = np.sqrt(np.mean(vals * vals, axis=1))
        return _pack_block_stats(ggml_type, n_blk, elems_per_blk, z_elem, d_zero, zero_blk, blk_rms, vals)

    if ggml_type == "IQ4_NL":
        # [d: f16 (2B), qs: u8 (16B)]
        d = buf[:, 0:2].copy().view(np.float16).reshape(n_blk).astype(np.float32)
        qs = buf[:, 2:18]
        d_zero = d == 0.0
        lo = KVALUES_IQ4NL[qs & 0x0F]
        hi = KVALUES_IQ4NL[qs >> 4]
        vals = np.concatenate([lo, hi], axis=1) * d[:, None]
        z_elem = vals == 0.0
        zero_blk = np.all(z_elem, axis=1)
        blk_rms = np.sqrt(np.mean(vals * vals, axis=1))
        return _pack_block_stats(ggml_type, n_blk, elems_per_blk, z_elem, d_zero, zero_blk, blk_rms, vals)

    if ggml_type == "IQ4_XS":
        # [d: f16 (2B), scales_h: u16 (2B), scales_l: u8 (4B), qs: u8 (128B)]
        d = buf[:, 0:2].copy().view(np.float16).reshape(n_blk).astype(np.float32)
        scales_h = buf[:, 2:4].copy().view(np.uint16).reshape(n_blk)
        scales_l = buf[:, 4:8]
        qs = buf[:, 8:136]
        d_zero = d == 0.0
        vals = np.empty((n_blk, 256), dtype=np.float32)
        for ib in range(8):
            ls = ((scales_l[:, ib // 2] >> (4 * (ib % 2))) & 0x0F) | (((scales_h >> (2 * ib)) & 3) << 4)
            dl = d * (ls.astype(np.float32) - 32.0)
            q_chunk = qs[:, ib * 16 : (ib + 1) * 16]
            lo = KVALUES_IQ4NL[q_chunk & 0x0F]
            hi = KVALUES_IQ4NL[q_chunk >> 4]
            vals[:, ib * 32 : ib * 32 + 16] = lo * dl[:, None]
            vals[:, ib * 32 + 16 : (ib + 1) * 32] = hi * dl[:, None]
        z_elem = vals == 0.0
        zero_blk = np.all(z_elem, axis=1)
        blk_rms = np.sqrt(np.mean(vals * vals, axis=1))
        return _pack_block_stats(ggml_type, n_blk, elems_per_blk, z_elem, d_zero, zero_blk, blk_rms, vals)

    # MXFP4: [e: u8 (1B UE8M0), qs: u8 (16B E2M1)]
    # ggml block_mxfp4 stores low nibbles in elements 0..15 and high nibbles in 16..31.
    e = buf[:, 0].astype(np.int32)
    qs = buf[:, 1:17]
    d_zero = e == 0
    scale = np.ldexp(np.float32(1.0), e - 127).astype(np.float32)
    lo = E2M1_LUT[qs & 0x0F]
    hi = E2M1_LUT[qs >> 4]
    vals = np.empty((n_blk, 32), dtype=np.float32)
    vals[:, 0:16] = lo
    vals[:, 16:32] = hi
    vals *= scale[:, None]
    # Also catch raw zero nibbles regardless of scale
    z_nib = ((qs & 0x07) == 0).sum() + (((qs >> 4) & 0x07) == 0).sum()
    z_elem = vals == 0.0
    zero_blk = np.all(z_elem, axis=1)
    blk_rms = np.sqrt(np.mean(vals * vals, axis=1))
    res = _pack_block_stats(ggml_type, n_blk, elems_per_blk, z_elem, d_zero, zero_blk, blk_rms, vals)
    res["raw_zero_nibbles"] = int(z_nib)
    return res


def _summarize_float_block(f: np.ndarray, pos_z: int, neg_z: int, ggml_type: str) -> dict[str, Any]:
    n = int(f.size)
    rms = float(np.sqrt(np.mean(f * f, dtype=np.float64))) if n else 0.0
    n_blk = n // 32
    zero_blk = 0
    near_blk = 0
    if n_blk > 0:
        b = f[: n_blk * 32].reshape(n_blk, 32)
        zero_blk = int(np.count_nonzero(np.all(b == 0.0, axis=1)))
        brms = np.sqrt(np.mean(b * b, axis=1))
        near_blk = int(np.count_nonzero(brms < 1e-4))
    return {
        "type": ggml_type,
        "supported": True,
        "total_elems": n,
        "pos_zero_elems": pos_z,
        "neg_zero_elems": neg_z,
        "zero_elems": pos_z + neg_z,
        "zero_blocks": zero_blk,
        "total_blocks": n_blk,
        "zero_scale_blocks": 0,
        "near_zero_blocks": near_blk,
        "rms": rms,
    }


def _pack_block_stats(
    ggml_type: str,
    n_blk: int,
    elems_per_blk: int,
    z_elem: np.ndarray,
    d_zero: np.ndarray,
    zero_blk: np.ndarray,
    blk_rms: np.ndarray,
    vals: np.ndarray,
) -> dict[str, Any]:
    return {
        "type": ggml_type,
        "supported": True,
        "total_elems": int(n_blk * elems_per_blk),
        "pos_zero_elems": int(np.count_nonzero(z_elem)),
        "neg_zero_elems": 0,
        "zero_elems": int(np.count_nonzero(z_elem)),
        "zero_blocks": int(np.count_nonzero(zero_blk)),
        "total_blocks": int(n_blk),
        "zero_scale_blocks": int(np.count_nonzero(d_zero)),
        "near_zero_blocks": int(np.count_nonzero(blk_rms < 1e-4)),
        "rms": float(np.sqrt(np.mean(vals * vals, dtype=np.float64))) if vals.size else 0.0,
    }


def decode_gguf_to_f32(raw: bytes, ggml_type: str) -> tuple[np.ndarray, dict[str, int]] | None:
    """
    Decode raw GGUF tensor block bytes into a flat float32 numpy array plus
    block-level corruption telemetry (nonfinite scales, zero scales, total blocks).
    Returns None if ggml_type is not in DECODABLE_GGUF_TYPES.
    """
    if ggml_type not in DECODABLE_GGUF_TYPES:
        return None
    if ggml_type == "F32":
        n = (len(raw) // 4) * 4
        f = np.frombuffer(raw[:n], dtype=np.float32).copy()
        return f, {"total_blocks": int(f.size // 32), "zero_scale_blocks": 0, "nonfinite_scale_blocks": 0}
    if ggml_type == "F16":
        n = (len(raw) // 2) * 2
        f = np.frombuffer(raw[:n], dtype=np.float16).astype(np.float32)
        return f, {"total_blocks": int(f.size // 32), "zero_scale_blocks": 0, "nonfinite_scale_blocks": 0}
    if ggml_type == "BF16":
        n = (len(raw) // 2) * 2
        f = bf16_u16_to_f32(np.frombuffer(raw[:n], dtype=np.uint16))
        return f, {"total_blocks": int(f.size // 32), "zero_scale_blocks": 0, "nonfinite_scale_blocks": 0}

    elems_per_blk, bytes_per_blk = GGML_BLOCK_INFO[ggml_type]
    n_blk = len(raw) // bytes_per_blk
    if n_blk == 0:
        return np.empty((0,), dtype=np.float32), {"total_blocks": 0, "zero_scale_blocks": 0, "nonfinite_scale_blocks": 0}

    buf = np.frombuffer(raw[: n_blk * bytes_per_blk], dtype=np.uint8).reshape(n_blk, bytes_per_blk)

    if ggml_type == "Q8_0":
        d = buf[:, :2].copy().view(np.float16).reshape(n_blk).astype(np.float32)
        qs = buf[:, 2:].view(np.int8).astype(np.float32)
        nf = int(np.count_nonzero(~np.isfinite(d)))
        zs = int(np.count_nonzero(d == 0.0))
        vals = (qs * d[:, None]).reshape(-1)
        return vals, {"total_blocks": n_blk, "zero_scale_blocks": zs, "nonfinite_scale_blocks": nf}

    if ggml_type == "Q4_K":
        d = buf[:, 0:2].copy().view(np.float16).reshape(n_blk).astype(np.float32)
        dmin = buf[:, 2:4].copy().view(np.float16).reshape(n_blk).astype(np.float32)
        scales = buf[:, 4:16]
        qs = buf[:, 16:144]
        nf = int(np.count_nonzero(~np.isfinite(d) | ~np.isfinite(dmin)))
        zs = int(np.count_nonzero((d == 0.0) & (dmin == 0.0)))
        vals = np.empty((n_blk, 256), dtype=np.float32)
        for j in range(4):
            sc1, m1 = _decode_scale_min_k4(scales, 2 * j)
            sc2, m2 = _decode_scale_min_k4(scales, 2 * j + 1)
            q_chunk = qs[:, j * 32 : (j + 1) * 32]
            lo = (q_chunk & 0x0F).astype(np.float32)
            hi = (q_chunk >> 4).astype(np.float32)
            vals[:, j * 64 : j * 64 + 32] = (d * sc1)[:, None] * lo - (dmin * m1)[:, None]
            vals[:, j * 64 + 32 : (j + 1) * 64] = (d * sc2)[:, None] * hi - (dmin * m2)[:, None]
        return vals.reshape(-1), {"total_blocks": n_blk, "zero_scale_blocks": zs, "nonfinite_scale_blocks": nf}

    if ggml_type == "Q6_K":
        ql = buf[:, 0:128]
        qh = buf[:, 128:192]
        sc = buf[:, 192:208].view(np.int8).astype(np.float32)
        d = buf[:, 208:210].copy().view(np.float16).reshape(n_blk).astype(np.float32)
        nf = int(np.count_nonzero(~np.isfinite(d)))
        zs = int(np.count_nonzero(d == 0.0))
        vals = np.empty((n_blk, 256), dtype=np.float32)
        for h_idx in range(2):
            ql_h = ql[:, h_idx * 64 : (h_idx + 1) * 64]
            qh_h = qh[:, h_idx * 32 : (h_idx + 1) * 32]
            sc_h = sc[:, h_idx * 8 : (h_idx + 1) * 8]
            q1 = ((ql_h[:, 0:32] & 0x0F) | (((qh_h >> 0) & 3) << 4)).astype(np.int16) - 32
            q2 = ((ql_h[:, 32:64] & 0x0F) | (((qh_h >> 2) & 3) << 4)).astype(np.int16) - 32
            q3 = ((ql_h[:, 0:32] >> 4) | (((qh_h >> 4) & 3) << 4)).astype(np.int16) - 32
            q4 = ((ql_h[:, 32:64] >> 4) | (((qh_h >> 6) & 3) << 4)).astype(np.int16) - 32
            base = h_idx * 128
            vals[:, base + 0 : base + 16] = (d * sc_h[:, 0])[:, None] * q1[:, :16]
            vals[:, base + 16 : base + 32] = (d * sc_h[:, 1])[:, None] * q1[:, 16:]
            vals[:, base + 32 : base + 48] = (d * sc_h[:, 2])[:, None] * q2[:, :16]
            vals[:, base + 48 : base + 64] = (d * sc_h[:, 3])[:, None] * q2[:, 16:]
            vals[:, base + 64 : base + 80] = (d * sc_h[:, 4])[:, None] * q3[:, :16]
            vals[:, base + 80 : base + 96] = (d * sc_h[:, 5])[:, None] * q3[:, 16:]
            vals[:, base + 96 : base + 112] = (d * sc_h[:, 6])[:, None] * q4[:, :16]
            vals[:, base + 112 : base + 128] = (d * sc_h[:, 7])[:, None] * q4[:, 16:]
        return vals.reshape(-1), {"total_blocks": n_blk, "zero_scale_blocks": zs, "nonfinite_scale_blocks": nf}

    if ggml_type == "IQ4_NL":
        d = buf[:, 0:2].copy().view(np.float16).reshape(n_blk).astype(np.float32)
        qs = buf[:, 2:18]
        nf = int(np.count_nonzero(~np.isfinite(d)))
        zs = int(np.count_nonzero(d == 0.0))
        lo = KVALUES_IQ4NL[qs & 0x0F]
        hi = KVALUES_IQ4NL[qs >> 4]
        vals = (np.concatenate([lo, hi], axis=1) * d[:, None]).reshape(-1)
        return vals, {"total_blocks": n_blk, "zero_scale_blocks": zs, "nonfinite_scale_blocks": nf}

    if ggml_type == "IQ4_XS":
        d = buf[:, 0:2].copy().view(np.float16).reshape(n_blk).astype(np.float32)
        scales_h = buf[:, 2:4].copy().view(np.uint16).reshape(n_blk)
        scales_l = buf[:, 4:8]
        qs = buf[:, 8:136]
        nf = int(np.count_nonzero(~np.isfinite(d)))
        zs = int(np.count_nonzero(d == 0.0))
        vals = np.empty((n_blk, 256), dtype=np.float32)
        for ib in range(8):
            ls = ((scales_l[:, ib // 2] >> (4 * (ib % 2))) & 0x0F) | (((scales_h >> (2 * ib)) & 3) << 4)
            dl = d * (ls.astype(np.float32) - 32.0)
            q_chunk = qs[:, ib * 16 : (ib + 1) * 16]
            lo = KVALUES_IQ4NL[q_chunk & 0x0F]
            hi = KVALUES_IQ4NL[q_chunk >> 4]
            vals[:, ib * 32 : ib * 32 + 16] = lo * dl[:, None]
            vals[:, ib * 32 + 16 : (ib + 1) * 32] = hi * dl[:, None]
        return vals.reshape(-1), {"total_blocks": n_blk, "zero_scale_blocks": zs, "nonfinite_scale_blocks": nf}

    # MXFP4: [e: u8 (1B UE8M0), qs: u8 (16B E2M1)]
    # ggml block_mxfp4 stores low nibbles in elements 0..15 and high nibbles in 16..31.
    e = buf[:, 0]
    qs = buf[:, 1:17]
    nf = int(np.count_nonzero(e == 0xFF))
    zs = int(np.count_nonzero(e == 0x00))
    safe_exp = np.where(e == 0xFF, 0, e.astype(np.int32) - 127)
    scale = np.where(e == 0xFF, np.float32(np.nan), np.ldexp(np.float32(1.0), safe_exp).astype(np.float32))
    lo = E2M1_LUT[qs & 0x0F]
    hi = E2M1_LUT[qs >> 4]
    vals = np.empty((n_blk, 32), dtype=np.float32)
    vals[:, 0:16] = lo
    vals[:, 16:32] = hi
    vals *= scale[:, None]
    return vals.reshape(-1), {"total_blocks": n_blk, "zero_scale_blocks": zs, "nonfinite_scale_blocks": nf}


def find_gguf_down_tensors(tensors: list[dict[str, Any]]) -> list[tuple[int, dict[str, Any]]]:
    """Return sorted (layer_id, tensor_info) for ffn_down / ffn_down_exps tensors."""
    out: list[tuple[int, dict[str, Any]]] = []
    for t in tensors:
        m = _BLK_DOWN_RE.match(t["name"])
        if m:
            out.append((int(m.group(1)), t))
    out.sort(key=lambda x: x[0])
    return out
