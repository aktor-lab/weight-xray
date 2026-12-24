"""
Pure-Python + NumPy .safetensors reader/writer and .gguf metadata inspector.

Zero mandatory dependency on safetensors or torch.
Low-RAM design: parses only headers first and reads requested tensor byte ranges
using seek/read (or memmap slices) so 100+ GB models stay lightweight.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import struct
from pathlib import Path
from typing import Any

import numpy as np

MAX_SAFETENSORS_HEADER_BYTES = 256 * 1024 * 1024
MAX_GGUF_HEADER_BYTES = 256 * 1024 * 1024
MAX_GGUF_KV_COUNT = 1_000_000
MAX_GGUF_TENSOR_COUNT = 1_000_000
MAX_GGUF_NDIMS = 16
MAX_GGUF_ARRAY_COUNT = 10_000_000

# Map safetensors dtype string -> numpy dtype for raw byte storage
_SAFETENSORS_TO_NP: dict[str, np.dtype] = {
    "F32": np.dtype("<f4"),
    "F16": np.dtype("<f2"),
    "BF16": np.dtype("<u2"),
    "F64": np.dtype("<f8"),
    "I8": np.dtype("i1"),
    "U8": np.dtype("u1"),
    "I16": np.dtype("<i2"),
    "U16": np.dtype("<u2"),
    "I32": np.dtype("<i4"),
    "U32": np.dtype("<u4"),
    "I64": np.dtype("<i8"),
    "U64": np.dtype("<u8"),
    "BOOL": np.dtype("u1"),
    "F8_E4M3": np.dtype("u1"),
    "F8_E5M2": np.dtype("u1"),
    "F8_E8M0": np.dtype("u1"),
}

_GGML_TYPE_NAMES: dict[int, str] = {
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

# Approximate block (elements_per_block, bytes_per_block) for byte size estimates
_GGML_BLOCK_INFO: dict[str, tuple[int, int]] = {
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


def resolve_shard_path(root: Path, shard: str) -> Path:
    """Resolve a shard filename from a local weight_map and verify it stays inside root."""
    root_res = root.resolve()
    cand = (root_res / shard).resolve()
    if not cand.is_relative_to(root_res):
        raise ValueError(f"Unsafe shard path escapes model directory: {shard!r}")
    return cand


def parse_safetensors_header(path: str | Path) -> tuple[int, dict[str, Any]]:
    """Parse header length + JSON metadata from a local .safetensors file."""
    with open(path, "rb") as f:
        hdr_bytes = f.read(8)
        if len(hdr_bytes) != 8:
            raise ValueError(f"Invalid safetensors file (too short): {path}")
        hdr_len = struct.unpack("<Q", hdr_bytes)[0]
        if hdr_len > MAX_SAFETENSORS_HEADER_BYTES:
            raise ValueError(
                f"Safetensors header too large ({hdr_len} bytes > {MAX_SAFETENSORS_HEADER_BYTES}): {path}"
            )
        meta_bytes = f.read(hdr_len)
        if len(meta_bytes) != hdr_len:
            raise ValueError(f"Truncated safetensors header in {path}")
        meta = json.loads(meta_bytes.decode("utf-8"))
    return 8 + hdr_len, meta


def read_tensor_slice_raw(
    path: str | Path,
    data_start: int,
    offset_start: int,
    offset_end: int,
) -> bytes:
    """Read an exact byte slice from a local .safetensors file."""
    nbytes = offset_end - offset_start
    with open(path, "rb") as f:
        f.seek(data_start + offset_start)
        raw = f.read(nbytes)
    if len(raw) != nbytes:
        raise IOError(f"Short read in {path}: expected {nbytes}, got {len(raw)}")
    return raw


def read_tensor_raw(
    path: str | Path,
    key: str,
    header_cache: dict[str, tuple[int, dict[str, Any]]] | None = None,
) -> tuple[bytes, str, tuple[int, ...]]:
    """Read a named tensor's raw bytes, dtype string, and shape."""
    p = str(path)
    if header_cache is not None and p in header_cache:
        data_start, meta = header_cache[p]
    else:
        data_start, meta = parse_safetensors_header(p)
        if header_cache is not None:
            header_cache[p] = (data_start, meta)
    info = meta[key]
    s0, s1 = info["data_offsets"]
    raw = read_tensor_slice_raw(p, data_start, s0, s1)
    return raw, info["dtype"], tuple(int(s) for s in info["shape"])


def read_tensor_numpy(
    path: str | Path,
    key: str,
    header_cache: dict[str, tuple[int, dict[str, Any]]] | None = None,
) -> tuple[np.ndarray, str]:
    """Read a tensor as a contiguous NumPy array along with its safetensors dtype."""
    raw, st_dtype, shape = read_tensor_raw(path, key, header_cache=header_cache)
    np_dt = _SAFETENSORS_TO_NP.get(st_dtype)
    if np_dt is None:
        raise ValueError(f"Unsupported safetensors dtype for numpy read: {st_dtype}")
    arr = np.frombuffer(raw, dtype=np_dt).reshape(shape).copy()
    return arr, st_dtype


def load_local_safetensors_index(target: str | Path) -> tuple[Path, dict[str, str], dict[str, Any]]:
    """
    Locate config.json (if present) and build weight_map -> shard filename
    for a local directory or single .safetensors file.
    """
    p = Path(target)
    if p.is_file():
        _, meta = parse_safetensors_header(p)
        wm = {k: p.name for k in meta if k != "__metadata__"}
        cfg_path = p.parent / "config.json"
        cfg = json.loads(cfg_path.read_text(encoding="utf-8")) if cfg_path.exists() else {}
        return p.parent, wm, cfg

    if not p.is_dir():
        raise FileNotFoundError(f"Local path does not exist: {p}")

    cfg: dict[str, Any] = {}
    for cfg_name in ("config.json", "params.json"):
        cfg_path = p / cfg_name
        if cfg_path.exists():
            try:
                cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
                break
            except json.JSONDecodeError:
                pass

    for idx_name in ("model.safetensors.index.json", "consolidated.safetensors.index.json"):
        idx_path = p / idx_name
        if idx_path.exists():
            idx_data = json.loads(idx_path.read_text(encoding="utf-8"))
            wm = idx_data.get("weight_map", {})
            for sh in sorted(set(wm.values())):
                resolve_shard_path(p, sh)
            return p, wm, cfg

    # Fallback: discover all .safetensors files in directory
    shards = sorted(f for f in p.glob("*.safetensors") if f.is_file())
    if not shards:
        raise FileNotFoundError(f"No .safetensors files found in {p}")
    wm = {}
    for sh in shards:
        _, meta = parse_safetensors_header(sh)
        for k in meta:
            if k != "__metadata__":
                wm[k] = sh.name
    return p, wm, cfg


def _write_safetensors_entries(
    path: str | Path,
    entries: dict[str, tuple[np.ndarray | bytes, str, tuple[int, ...]]],
    metadata: dict[str, str] | None = None,
) -> tuple[int, int, str]:
    """
    Write prepared tensor entries to a .safetensors file while streaming bytes
    directly to disk and computing SHA-256 on the fly.

    Returns (file_bytes, payload_bytes, sha256_hex).
    """
    header: dict[str, Any] = {}
    if metadata:
        header["__metadata__"] = {str(k): str(v) for k, v in metadata.items()}

    ordered = sorted(entries.keys())
    offset = 0
    for name in ordered:
        data, st_dtype, shape = entries[name]
        nbytes = len(data) if isinstance(data, (bytes, bytearray, memoryview)) else int(data.nbytes)
        header[name] = {
            "dtype": st_dtype,
            "shape": [int(s) for s in shape],
            "data_offsets": [offset, offset + nbytes],
        }
        offset += nbytes

    hdr_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    pad = (8 - (len(hdr_bytes) % 8)) % 8
    if pad:
        hdr_bytes += b" " * pad
    hdr_len_bytes = struct.pack("<Q", len(hdr_bytes))

    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    hasher = hashlib.sha256()
    with open(out_path, "wb") as f:
        f.write(hdr_len_bytes)
        hasher.update(hdr_len_bytes)
        f.write(hdr_bytes)
        hasher.update(hdr_bytes)
        for name in ordered:
            data, _, _ = entries[name]
            if isinstance(data, (bytes, bytearray, memoryview)):
                mv = memoryview(data).cast("B")
            else:
                mv = memoryview(data.reshape(-1)).cast("B")
            f.write(mv)
            hasher.update(mv)

    file_bytes = 8 + len(hdr_bytes) + offset
    return file_bytes, offset, hasher.hexdigest()


def write_safetensors_file(
    path: str | Path,
    tensors: dict[str, tuple[np.ndarray, str]],
    metadata: dict[str, str] | None = None,
) -> int:
    """
    Write a pure-Python/NumPy .safetensors file.

    tensors maps tensor_name -> (numpy_array, safetensors_dtype_str).
    For BF16, pass a uint16 numpy array with safetensors_dtype_str="BF16".
    For F8_E4M3 / F8_E5M2, pass a uint8 numpy array with the FP8 dtype string.
    Returns total bytes written.
    """
    entries: dict[str, tuple[np.ndarray | bytes, str, tuple[int, ...]]] = {}
    for name in sorted(tensors.keys()):
        arr, st_dtype = tensors[name]
        if st_dtype not in _SAFETENSORS_TO_NP:
            raise ValueError(f"Unsupported safetensors write dtype: {st_dtype}")
        expected_np = _SAFETENSORS_TO_NP[st_dtype]
        if arr.dtype != expected_np:
            arr = np.ascontiguousarray(arr.astype(expected_np, copy=False))
        else:
            arr = np.ascontiguousarray(arr)
        entries[name] = (arr, st_dtype, tuple(int(s) for s in arr.shape))
    file_bytes, _, _ = _write_safetensors_entries(path, entries, metadata=metadata)
    return file_bytes


class StreamingShardWriter:
    """
    Bounded-RAM streaming writer for sharded Hugging Face .safetensors checkpoints.

    Buffers tensors up to max_shard_gb, flushes each shard to disk and drops
    pending arrays immediately, then atomically renames shards to
    model-00001-of-000NN.safetensors and writes model.safetensors.index.json.
    """

    def __init__(
        self,
        out_dir: str | Path,
        max_shard_gb: float = 5.0,
        metadata: dict[str, str] | None = None,
    ) -> None:
        if not isinstance(max_shard_gb, (int, float)) or not math.isfinite(max_shard_gb) or max_shard_gb <= 0:
            raise ValueError(f"--max-shard-gb must be a finite number > 0, got {max_shard_gb!r}")
        self.out_dir = Path(out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.max_shard_gb = float(max_shard_gb)
        self.max_shard_bytes = max(1, int(self.max_shard_gb * (1024 ** 3)))
        self.metadata = dict(metadata) if metadata else None
        self._pending: dict[str, tuple[np.ndarray | bytes, str, tuple[int, ...]]] = {}
        self._pending_bytes = 0
        self._seen_keys: set[str] = set()
        self._tmp_shards: list[dict[str, Any]] = []
        self._finalized = False

    def __enter__(self) -> "StreamingShardWriter":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        if exc_type is not None and not self._finalized:
            self.cleanup()

    def add(self, name: str, arr: np.ndarray, st_dtype: str) -> None:
        """Queue a NumPy tensor for the current shard, flushing if needed."""
        if self._finalized:
            raise RuntimeError("StreamingShardWriter has already been finalized")
        if name in self._seen_keys:
            raise ValueError(f"Duplicate tensor key in shard stream: {name!r}")
        if st_dtype not in _SAFETENSORS_TO_NP:
            raise ValueError(f"Unsupported safetensors write dtype: {st_dtype}")
        expected_np = _SAFETENSORS_TO_NP[st_dtype]
        if arr.dtype != expected_np:
            arr = np.ascontiguousarray(arr.astype(expected_np, copy=False))
        else:
            arr = np.ascontiguousarray(arr)
        nbytes = int(arr.nbytes)
        if self._pending and (self._pending_bytes + nbytes) > self.max_shard_bytes:
            self._flush_shard()
        self._pending[name] = (arr, st_dtype, tuple(int(s) for s in arr.shape))
        self._pending_bytes += nbytes
        self._seen_keys.add(name)
        if self._pending_bytes >= self.max_shard_bytes:
            self._flush_shard()

    def add_raw(self, name: str, raw: bytes, st_dtype: str, shape: tuple[int, ...]) -> None:
        """Queue a raw byte payload verbatim without NumPy conversion."""
        if self._finalized:
            raise RuntimeError("StreamingShardWriter has already been finalized")
        if name in self._seen_keys:
            raise ValueError(f"Duplicate tensor key in shard stream: {name!r}")
        nbytes = len(raw)
        if self._pending and (self._pending_bytes + nbytes) > self.max_shard_bytes:
            self._flush_shard()
        self._pending[name] = (raw, st_dtype, tuple(int(s) for s in shape))
        self._pending_bytes += nbytes
        self._seen_keys.add(name)
        if self._pending_bytes >= self.max_shard_bytes:
            self._flush_shard()

    def _flush_shard(self) -> None:
        if not self._pending:
            return
        idx = len(self._tmp_shards) + 1
        tmp_path = self.out_dir / f".model-shard-{idx:05d}.safetensors.tmp"
        keys = sorted(self._pending.keys())
        try:
            file_bytes, payload_bytes, sha256_hex = _write_safetensors_entries(
                tmp_path,
                self._pending,
                metadata=self.metadata,
            )
        except Exception:
            if tmp_path.exists():
                try:
                    tmp_path.unlink()
                except OSError:
                    pass
            raise
        self._tmp_shards.append(
            {
                "tmp_path": tmp_path,
                "keys": keys,
                "file_bytes": file_bytes,
                "payload_bytes": payload_bytes,
                "sha256": sha256_hex,
            }
        )
        self._pending.clear()
        self._pending_bytes = 0

    def finalize(self) -> dict[str, Any]:
        """Flush final shard, rename shards to HF naming, and write index JSON."""
        if self._finalized:
            raise RuntimeError("StreamingShardWriter has already been finalized")
        if self._pending:
            self._flush_shard()
        if not self._tmp_shards:
            tmp_path = self.out_dir / ".model-shard-00001.safetensors.tmp"
            try:
                file_bytes, payload_bytes, sha256_hex = _write_safetensors_entries(
                    tmp_path, {}, metadata=self.metadata
                )
            except Exception:
                if tmp_path.exists():
                    try:
                        tmp_path.unlink()
                    except OSError:
                        pass
                raise
            self._tmp_shards.append(
                {
                    "tmp_path": tmp_path,
                    "keys": [],
                    "file_bytes": file_bytes,
                    "payload_bytes": payload_bytes,
                    "sha256": sha256_hex,
                }
            )

        total_shards = len(self._tmp_shards)
        weight_map: dict[str, str] = {}
        shard_files: list[dict[str, Any]] = []
        total_tensor_bytes = 0

        for i, rec in enumerate(self._tmp_shards, start=1):
            shard_name = f"model-{i:05d}-of-{total_shards:05d}.safetensors"
            final_path = self.out_dir / shard_name
            os.replace(rec["tmp_path"], final_path)
            for k in rec["keys"]:
                weight_map[k] = shard_name
            total_tensor_bytes += int(rec["payload_bytes"])
            shard_files.append(
                {
                    "path": shard_name,
                    "bytes": int(rec["file_bytes"]),
                    "sha256": str(rec["sha256"]),
                }
            )

        sorted_weight_map = {k: weight_map[k] for k in sorted(weight_map)}
        index_data = {
            "metadata": {"total_size": total_tensor_bytes},
            "weight_map": sorted_weight_map,
        }
        idx_path = self.out_dir / "model.safetensors.index.json"
        idx_tmp = self.out_dir / ".model.safetensors.index.json.tmp"
        idx_bytes_raw = (json.dumps(index_data, indent=2) + "\n").encode("utf-8")
        try:
            idx_tmp.write_bytes(idx_bytes_raw)
            os.replace(idx_tmp, idx_path)
        except Exception:
            if idx_tmp.exists():
                try:
                    idx_tmp.unlink()
                except OSError:
                    pass
            raise
        idx_sha256 = hashlib.sha256(idx_bytes_raw).hexdigest()

        self._finalized = True
        self._tmp_shards.clear()
        return {
            "shard_count": total_shards,
            "shards": shard_files,
            "weight_map": sorted_weight_map,
            "total_size": total_tensor_bytes,
            "index_file": {
                "path": "model.safetensors.index.json",
                "bytes": len(idx_bytes_raw),
                "sha256": idx_sha256,
            },
        }

    def cleanup(self) -> None:
        """Remove any temporary shard files after an aborted stream."""
        self._pending.clear()
        self._pending_bytes = 0
        for rec in self._tmp_shards:
            p = Path(rec["tmp_path"])
            if p.exists():
                try:
                    p.unlink()
                except OSError:
                    pass
        self._tmp_shards.clear()


# =====================================================================
# Basic GGUF Metadata Inspector
# =====================================================================
def _read_gguf_string(f) -> str:
    n_bytes = f.read(8)
    if len(n_bytes) != 8:
        raise ValueError("Truncated GGUF string length")
    length = struct.unpack("<Q", n_bytes)[0]
    if length > 64 * 1024 * 1024:
        raise ValueError(f"Unreasonable GGUF string length: {length}")
    raw = f.read(length)
    if len(raw) != length:
        raise ValueError("Truncated GGUF string body")
    return raw.decode("utf-8", errors="replace")


def _skip_gguf_value(f, vtype: int) -> Any:
    """Read primitive GGUF KV value or skip arrays cleanly."""
    # GGUF metadata value types
    fmt_map = {
        0: ("<B", 1),   # uint8
        1: ("<b", 1),   # int8
        2: ("<H", 2),   # uint16
        3: ("<h", 2),   # int16
        4: ("<I", 4),   # uint32
        5: ("<i", 4),   # int32
        6: ("<f", 4),   # float32
        7: ("<?", 1),   # bool
        10: ("<Q", 8),  # uint64
        11: ("<q", 8),  # int64
        12: ("<d", 8),  # float64
    }
    if vtype in fmt_map:
        fmt, sz = fmt_map[vtype]
        raw = f.read(sz)
        if len(raw) != sz:
            raise ValueError("Truncated GGUF scalar value")
        return struct.unpack(fmt, raw)[0]
    if vtype == 8:  # string
        return _read_gguf_string(f)
    if vtype == 9:  # array
        meta = f.read(12)
        if len(meta) != 12:
            raise ValueError("Truncated GGUF array header")
        elem_type, count = struct.unpack("<IQ", meta)
        if count > MAX_GGUF_ARRAY_COUNT:
            raise ValueError(f"Unreasonable GGUF array length: {count}")
        if elem_type in fmt_map:
            _, sz = fmt_map[elem_type]
            f.seek(sz * count, 1)
            return f"<array[{count}]>"
        for _ in range(count):
            _skip_gguf_value(f, elem_type)
        return f"<array[{count}]>"
    raise ValueError(f"Unknown GGUF value type: {vtype}")


def inspect_gguf(path: str | Path) -> dict[str, Any]:
    """
    Parse GGUF header + KV metadata + tensor directory without loading tensor data.
    Returns structured metadata and a clear note about quantized block formats.
    """
    p = Path(path)
    file_size = p.stat().st_size
    with open(p, "rb") as f:
        magic = f.read(4)
        if magic != b"GGUF":
            raise ValueError(f"Not a GGUF file (magic={magic!r}): {p}")
        hdr = f.read(20)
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
            if f.tell() > MAX_GGUF_HEADER_BYTES:
                raise ValueError(f"GGUF metadata exceeded {MAX_GGUF_HEADER_BYTES} bytes cap")
            key = _read_gguf_string(f)
            vt_raw = f.read(4)
            if len(vt_raw) != 4:
                raise ValueError("Truncated GGUF value type")
            vtype = struct.unpack("<I", vt_raw)[0]
            val = _skip_gguf_value(f, vtype)
            if not (isinstance(val, str) and val.startswith("<array[")):
                metadata[key] = val

        tensors: list[dict[str, Any]] = []
        type_counts: dict[str, int] = {}
        total_est_bytes = 0
        for _ in range(tensor_count):
            if f.tell() > MAX_GGUF_HEADER_BYTES:
                raise ValueError(f"GGUF header exceeded {MAX_GGUF_HEADER_BYTES} bytes cap")
            name = _read_gguf_string(f)
            nd_raw = f.read(4)
            if len(nd_raw) != 4:
                raise ValueError("Truncated GGUF tensor ndims")
            ndims = struct.unpack("<I", nd_raw)[0]
            if ndims > MAX_GGUF_NDIMS:
                raise ValueError(f"Unreasonable GGUF tensor ndims: {ndims}")
            dims_raw = f.read(8 * ndims)
            if len(dims_raw) != 8 * ndims:
                raise ValueError("Truncated GGUF tensor dims")
            dims = list(struct.unpack(f"<{ndims}Q", dims_raw))
            tail = f.read(12)
            if len(tail) != 12:
                raise ValueError("Truncated GGUF tensor tail")
            ggml_type, offset = struct.unpack("<IQ", tail)
            tname = _GGML_TYPE_NAMES.get(ggml_type, f"TYPE_{ggml_type}")
            type_counts[tname] = type_counts.get(tname, 0) + 1
            n_elems = 1
            for d in dims:
                n_elems *= max(1, int(d))
            blk_info = _GGML_BLOCK_INFO.get(tname)
            est_bytes = (n_elems // blk_info[0]) * blk_info[1] if blk_info else 0
            total_est_bytes += est_bytes
            tensors.append(
                {
                    "name": name,
                    "shape": dims,
                    "type": tname,
                    "offset": offset,
                    "est_bytes": est_bytes,
                }
            )

    arch = metadata.get("general.architecture", "unknown")
    quantized_types = sorted(t for t in type_counts if t not in ("F32", "F16", "BF16", "F64"))
    return {
        "format": "gguf",
        "path": str(p),
        "file_size_bytes": file_size,
        "gguf_version": version,
        "architecture": arch,
        "model_name": metadata.get("general.name", p.name),
        "tensor_count": tensor_count,
        "kv_count": kv_count,
        "type_counts": type_counts,
        "quantized_types": quantized_types,
        "total_est_tensor_bytes": total_est_bytes,
        "tensors_sample": tensors[:40],
        "tensors": tensors,
        "note": (
            "Quantized GGUF block formats (such as Q4_K, Q6_K, Q8_0, IQ4_XS, MXFP4) "
            "require block dequantization before bit-exact dead-neuron inspection. "
            "Convert or inspect the source BF16/FP16/safetensors checkpoint for exact neuron pruning."
        ),
    }
