"""
Native FITQ (.fitq) container reader and forensic auditor (pure Python + NumPy, zero torch).

Implements FITQ container v1 (meta.snapshot 1.0) per FORMAT.md:
  - Fail-closed container, header, canonical integrity (signature, weights_sha256, tensor_sha256),
    part alignment/gap/size validation, and sidecar source_files checks.
  - Supports single .fitq files and model directories holding exactly one *.fitq file.
  - Emits header/version summary, tensor & per-layer tables, exact layer/model BPW,
    bit budget breakdown (by code type, kind, role, and overhead), size breakdown,
    kurtosis/metadata extraction (from fitq_stats.json and header metadata when present),
    and per-node 2x Spark 128 GB UMA replication/TP-sharding classification.
"""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import re
import struct
from typing import Any

import numpy as np

from . import __version__
from .formats import NOT_MEASURABLE

FITQ_MAGIC = b"FITQ"
FITQ_CONTAINER_VERSION = 1
FITQ_MAX_HEADER_BYTES = 128 * 1024 * 1024  # 128 MiB safety cap
FITQ_BOUNDED_HEADER_BUDGET_BYTES = 2 * 1024 * 1024  # 2 MiB header + stats budget target
_JSON_DEC = json.JSONDecoder()

_HEX64_RE = re.compile(r"^[0-9a-f]{64}$")
_SAFE_SOURCE_FILENAME_RE = re.compile(r"^[A-Za-z0-9_.-]+$")

# Code type constants per FORMAT.md section 6.1
FITQ_CODE_TYPES: dict[str, dict[str, Any]] = {
    "t2":   {"bits": 2.0, "V": 4, "L": 32, "kS": 8,  "W": 16, "centre": 32347.0 / 256.0, "family": "SyAv"},
    "t2p5": {"bits": 2.5, "V": 4, "L": 32, "kS": 10, "W": 20, "centre": 32347.0 / 256.0, "family": "SyAv"},
    "t3":   {"bits": 3.0, "V": 4, "L": 32, "kS": 12, "W": 24, "centre": 32347.0 / 256.0, "family": "SyAv"},
    "t3p5": {"bits": 3.5, "V": 4, "L": 24, "kS": 14, "W": 28, "centre": 5376.0 / 256.0,  "family": "split-Q2"},
    "t4":   {"bits": 4.0, "V": 4, "L": 32, "kS": 16, "W": 32, "centre": 7296.0 / 256.0,  "family": "split-Q3"},
    "t5":   {"bits": 5.0, "V": 4, "L": 32, "kS": 20, "W": 40, "centre": 29312.0 / 256.0, "family": "split-Q3"},
    "t6":   {"bits": 6.0, "V": 4, "L": 32, "kS": 24, "W": 48, "centre": 28800.0 / 256.0, "family": "split-Q3"},
}

FITQ_EXACT_DTYPE_BYTES: dict[str, int] = {
    "BOOL": 1,
    "U8": 1,
    "I8": 1,
    "U16": 2,
    "I16": 2,
    "U32": 4,
    "I32": 4,
    "U64": 8,
    "I64": 8,
    "F16": 2,
    "BF16": 2,
    "F32": 4,
    "F64": 8,
    "F8_E4M3": 1,
    "F8_E5M2": 1,
}

FITQ_KNOWN_KINDS = frozenset({"packed", "plain8", "int8row", "packedrow", "exact", "signs"})
FITQ_REQUIRED_TOP_KEYS = frozenset({"format", "meta", "tensors", "version"})
FITQ_REQUIRED_NAME_KEYS = frozenset({"embedding", "experts", "head", "layers"})

# Roles that are replicated per node in 2x Spark TP=2 (embeddings, PLE, norms, LM head)
FITQ_REPLICATED_ROLES = frozenset({"embedding", "table", "table_const", "ple_proj", "norms", "head"})


class FitqFormatError(ValueError):
    """Raised on any malformed, truncated, corrupted, or non-conforming FITQ file or directory."""


def _is_int(val: Any) -> bool:
    return isinstance(val, int) and not isinstance(val, bool)


def _is_real(val: Any) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(float(val))


def _is_power_of_two(n: int) -> bool:
    return n > 0 and (n & (n - 1)) == 0


def _ceil64(offset: int) -> int:
    return ((offset + 63) // 64) * 64


def _parse_json_no_duplicates(text: str) -> Any:
    def _reject_dups(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        obj: dict[str, Any] = {}
        for k, v in pairs:
            if k in obj:
                raise FitqFormatError(f"FITQ header contains duplicate JSON key: {k!r}")
            obj[k] = v
        return obj

    def _reject_const(val: str) -> Any:
        raise FitqFormatError(f"FITQ header contains non-finite JSON constant: {val!r}")

    try:
        return json.loads(
            text,
            object_pairs_hook=_reject_dups,
            parse_constant=_reject_const,
        )
    except FitqFormatError:
        raise
    except Exception as exc:
        raise FitqFormatError(f"FITQ header is not valid JSON: {exc}") from exc


def _canonical_json_bytes(obj: Any) -> bytes:
    return json.dumps(
        obj,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        allow_nan=False,
    ).encode("ascii")


def _ws(s: str, i: int) -> int:
    while i < len(s) and s[i] in " \t\n\r":
        i += 1
    return i


def _object_spans(s: str, i: int) -> dict[str, tuple[int, int]]:
    """
    Return {key: (start, end)} byte spans of member values of the JSON object at s[i]
    (s decoded as latin-1 so character indices equal exact byte offsets).
    Matches fitq-lab/reader2/fitq_read.py object_spans() for exact signature and weights_sha256 parity.
    """
    if i >= len(s) or s[i] != "{":
        raise FitqFormatError("FITQ header span parser expected JSON object '{'")
    out: dict[str, tuple[int, int]] = {}
    i = _ws(s, i + 1)
    if i < len(s) and s[i] == "}":
        return out
    while True:
        key, i = _JSON_DEC.raw_decode(s, i)
        i = _ws(s, i)
        if i >= len(s) or s[i] != ":":
            raise FitqFormatError("FITQ header span parser expected ':'")
        a = _ws(s, i + 1)
        _, b = _JSON_DEC.raw_decode(s, a)
        out[str(key)] = (a, b)
        i = _ws(s, b)
        if i < len(s) and s[i] == "}":
            return out
        if i >= len(s) or s[i] != ",":
            raise FitqFormatError("FITQ header span parser expected ',' or '}'")
        i = _ws(s, i + 1)


def resolve_fitq_target(target: str | Path) -> tuple[Path, Path | None]:
    """
    Resolve a .fitq file or a model folder containing exactly one *.fitq file.
    Returns (fitq_file_path, folder_path_or_none). Fails closed on 0 or >=2 *.fitq files.
    """
    p = Path(target)
    if not p.exists():
        raise FileNotFoundError(f"FITQ target does not exist: {p}")
    if p.is_file():
        if p.suffix.lower() != ".fitq":
            raise FitqFormatError(f"Expected a .fitq file, got: {p.name}")
        return p, p.parent
    if p.is_dir():
        fitq_files = sorted(f for f in p.iterdir() if f.is_file() and f.suffix.lower() == ".fitq")
        if len(fitq_files) == 0:
            raise FitqFormatError(f"No .fitq file found in directory: {p}")
        if len(fitq_files) > 1:
            names = [f.name for f in fitq_files]
            raise FitqFormatError(
                f"Ambiguous FITQ folder '{p}': found {len(fitq_files)} *.fitq files ({names}); "
                "FORMAT.md section 2 requires exactly one *.fitq file per folder."
            )
        return fitq_files[0], p
    raise FitqFormatError(f"Unsupported FITQ target path: {p}")


def is_fitq_target(target: str | Path) -> bool:
    """Return True if target is a .fitq file or a directory containing at least one *.fitq file."""
    p = Path(target)
    if not p.exists():
        return False
    if p.is_file():
        return p.suffix.lower() == ".fitq"
    if p.is_dir():
        return any(f.is_file() and f.suffix.lower() == ".fitq" for f in p.iterdir())
    return False


def _expected_part_sizes(
    name: str,
    rec: dict[str, Any],
    all_tensors: dict[str, Any],
) -> tuple[dict[str, int] | None, str | None]:
    """
    Validate kind-specific keys and compute expected part sizes for known FITQ kinds.
    Returns (expected_parts_dict, unknown_reason_or_none).
    Raises FitqFormatError for invalid fields in known kinds.
    """
    kind = rec["kind"]
    shape = rec["shape"]

    if kind not in FITQ_KNOWN_KINDS:
        return None, f"unknown kind {kind!r}"

    if kind == "packed":
        code = rec.get("code")
        if not isinstance(code, str):
            raise FitqFormatError(f"Tensor '{name}': packed record missing string 'code'")
        if code not in FITQ_CODE_TYPES:
            return None, f"unknown packed code {code!r}"
        spec = FITQ_CODE_TYPES[code]
        allowed_keys = {"kind", "layer", "role", "shape", "parts", "code", "effort", "unit", "centre", "L", "kS", "V", "rot_in", "rot_out", "sign_in"}
        extra = set(rec.keys()) - allowed_keys
        if extra:
            return None, f"unknown packed record keys {sorted(extra)}"
        for req in ("effort", "unit", "centre", "L", "kS", "V", "rot_in", "rot_out", "sign_in"):
            if req not in rec:
                raise FitqFormatError(f"Tensor '{name}': packed record missing required key '{req}'")
        if not isinstance(rec["effort"], str):
            raise FitqFormatError(f"Tensor '{name}': packed 'effort' must be string")
        unit = rec["unit"]
        if not _is_real(unit) or float(unit) <= 0.0:
            raise FitqFormatError(f"Tensor '{name}': packed 'unit' must be positive finite real")
        if float(struct.unpack("<f", struct.pack("<f", float(unit)))[0]) != float(unit):
            raise FitqFormatError(f"Tensor '{name}': packed 'unit' is not exactly representable in fp32")
        if not _is_real(rec["centre"]) or float(rec["centre"]) != float(spec["centre"]):
            raise FitqFormatError(f"Tensor '{name}': packed 'centre' mismatch for code {code!r}")
        for k_int in ("L", "kS", "V"):
            if not _is_int(rec[k_int]) or int(rec[k_int]) != int(spec[k_int]):
                raise FitqFormatError(f"Tensor '{name}': packed '{k_int}' mismatch for code {code!r}")
        if len(shape) != 2 or shape[0] <= 0 or shape[1] <= 0 or (shape[0] % 16) != 0 or (shape[1] % 16) != 0:
            raise FitqFormatError(f"Tensor '{name}': packed shape {shape} must be [N, K] positive multiples of 16")
        n_rows, k_cols = shape[0], shape[1]
        rot_in, rot_out = rec["rot_in"], rec["rot_out"]
        if not _is_int(rot_in) or not _is_power_of_two(rot_in) or (k_cols % rot_in) != 0:
            raise FitqFormatError(f"Tensor '{name}': invalid rot_in={rot_in!r} for K={k_cols}")
        if not _is_int(rot_out) or not _is_power_of_two(rot_out) or (n_rows % rot_out) != 0:
            raise FitqFormatError(f"Tensor '{name}': invalid rot_out={rot_out!r} for N={n_rows}")
        _validate_sign_in(name, rec["sign_in"], rot_in, k_cols, all_tensors)

        expected: dict[str, int] = {
            "streams": (n_rows // 16) * (k_cols // 16) * int(spec["W"]) * 4,
            "s_row": 2 * n_rows,
        }
        if rot_out > 1:
            expected["out_signs"] = 4 * ((n_rows + 31) // 32)
        return expected, None

    if kind == "plain8":
        allowed_keys = {"kind", "layer", "role", "shape", "parts", "rot_in", "rot_out", "sign_in"}
        extra = set(rec.keys()) - allowed_keys
        if extra:
            return None, f"unknown plain8 record keys {sorted(extra)}"
        for req in ("rot_in", "rot_out", "sign_in"):
            if req not in rec:
                raise FitqFormatError(f"Tensor '{name}': plain8 record missing required key '{req}'")
        if len(shape) != 2 or shape[0] <= 0 or shape[1] <= 0 or (shape[0] % 16) != 0 or (shape[1] % 16) != 0:
            raise FitqFormatError(f"Tensor '{name}': plain8 shape {shape} must be [N, K] positive multiples of 16")
        n_rows, k_cols = shape[0], shape[1]
        rot_in, rot_out = rec["rot_in"], rec["rot_out"]
        if not _is_int(rot_in) or not _is_power_of_two(rot_in) or (k_cols % rot_in) != 0:
            raise FitqFormatError(f"Tensor '{name}': invalid rot_in={rot_in!r} for K={k_cols}")
        if not _is_int(rot_out) or not _is_power_of_two(rot_out) or (n_rows % rot_out) != 0:
            raise FitqFormatError(f"Tensor '{name}': invalid rot_out={rot_out!r} for N={n_rows}")
        _validate_sign_in(name, rec["sign_in"], rot_in, k_cols, all_tensors)

        expected = {
            "u8": n_rows * k_cols,
            "s_row": 2 * n_rows,
        }
        if rot_out > 1:
            expected["out_signs"] = 4 * ((n_rows + 31) // 32)
        return expected, None

    if kind == "int8row":
        allowed_keys = {"kind", "layer", "role", "shape", "parts"}
        extra = set(rec.keys()) - allowed_keys
        if extra:
            return None, f"unknown int8row record keys {sorted(extra)}"
        if len(shape) != 2 or shape[0] <= 0 or shape[1] <= 0:
            raise FitqFormatError(f"Tensor '{name}': int8row shape {shape} must be [R, d] positive")
        r_rows, d_cols = shape[0], shape[1]
        return {"scale": 2 * r_rows, "u8": r_rows * d_cols}, None

    if kind == "packedrow":
        code = rec.get("code")
        if not isinstance(code, str):
            raise FitqFormatError(f"Tensor '{name}': packedrow record missing string 'code'")
        if code not in FITQ_CODE_TYPES:
            return None, f"unknown packedrow code {code!r}"
        spec = FITQ_CODE_TYPES[code]
        allowed_keys = {"kind", "layer", "role", "shape", "parts", "code", "effort", "unit", "centre", "L", "kS", "V"}
        extra = set(rec.keys()) - allowed_keys
        if extra:
            return None, f"unknown packedrow record keys {sorted(extra)}"
        for req in ("effort", "unit", "centre", "L", "kS", "V"):
            if req not in rec:
                raise FitqFormatError(f"Tensor '{name}': packedrow record missing required key '{req}'")
        if not isinstance(rec["effort"], str):
            raise FitqFormatError(f"Tensor '{name}': packedrow 'effort' must be string")
        unit = rec["unit"]
        if not _is_real(unit) or float(unit) <= 0.0:
            raise FitqFormatError(f"Tensor '{name}': packedrow 'unit' must be positive finite real")
        if float(struct.unpack("<f", struct.pack("<f", float(unit)))[0]) != float(unit):
            raise FitqFormatError(f"Tensor '{name}': packedrow 'unit' is not exactly representable in fp32")
        if not _is_real(rec["centre"]) or float(rec["centre"]) != float(spec["centre"]):
            raise FitqFormatError(f"Tensor '{name}': packedrow 'centre' mismatch for code {code!r}")
        for k_int in ("L", "kS", "V"):
            if not _is_int(rec[k_int]) or int(rec[k_int]) != int(spec[k_int]):
                raise FitqFormatError(f"Tensor '{name}': packedrow '{k_int}' mismatch for code {code!r}")
        if len(shape) != 2 or shape[0] <= 0 or shape[1] <= 0 or (shape[1] % 32) != 0:
            raise FitqFormatError(
                f"Tensor '{name}': packedrow shape {shape} must be [R, d] with R > 0 and d a positive multiple of 32"
            )
        r_rows, d_cols = shape[0], shape[1]
        n_full = d_cols // 256
        rem = d_cols % 256
        w_tail = ((rem // 4) * int(spec["kS"]) + 31) // 32 if rem > 0 else 0
        row_stride_words = n_full * int(spec["W"]) + w_tail
        return {"scale": 2 * r_rows, "streams": 4 * r_rows * row_stride_words}, None

    if kind == "exact":
        dtype = rec.get("dtype")
        if not isinstance(dtype, str):
            raise FitqFormatError(f"Tensor '{name}': exact record missing string 'dtype'")
        if dtype not in FITQ_EXACT_DTYPE_BYTES:
            return None, f"unknown exact dtype {dtype!r}"
        allowed_keys = {"kind", "layer", "role", "shape", "parts", "dtype"}
        extra = set(rec.keys()) - allowed_keys
        if extra:
            return None, f"unknown exact record keys {sorted(extra)}"
        elem_count = 1
        for dim in shape:
            if dim <= 0:
                raise FitqFormatError(f"Tensor '{name}': exact shape {shape} contains non-positive dim")
            elem_count *= dim
        return {"data": elem_count * FITQ_EXACT_DTYPE_BYTES[dtype]}, None

    if kind == "signs":
        allowed_keys = {"kind", "layer", "role", "shape", "parts", "n", "block"}
        extra = set(rec.keys()) - allowed_keys
        if extra:
            return None, f"unknown signs record keys {sorted(extra)}"
        for req in ("n", "block"):
            if req not in rec:
                raise FitqFormatError(f"Tensor '{name}': signs record missing required key '{req}'")
        n_val, block = rec["n"], rec["block"]
        if len(shape) != 1 or not _is_int(n_val) or n_val < 1 or shape[0] != n_val:
            raise FitqFormatError(f"Tensor '{name}': signs shape {shape} / n={n_val!r} invalid")
        if not _is_int(block) or not _is_power_of_two(block) or (n_val % block) != 0:
            raise FitqFormatError(f"Tensor '{name}': signs block={block!r} must be power of two dividing n={n_val}")
        return {"bits": 4 * ((n_val + 31) // 32)}, None

    return None, f"unknown kind {kind!r}"


def _validate_sign_in(
    name: str,
    sign_in: Any,
    rot_in: int,
    k_cols: int,
    all_tensors: dict[str, Any],
) -> None:
    if rot_in == 1:
        if sign_in is not None:
            raise FitqFormatError(f"Tensor '{name}': sign_in must be null when rot_in == 1")
        return
    if not isinstance(sign_in, str) or not sign_in:
        raise FitqFormatError(f"Tensor '{name}': sign_in must be non-empty string when rot_in == {rot_in}")
    srec = all_tensors.get(sign_in)
    if not isinstance(srec, dict) or srec.get("kind") != "signs":
        raise FitqFormatError(f"Tensor '{name}': sign_in {sign_in!r} does not reference a valid 'signs' record")
    if srec.get("n") != k_cols or srec.get("block") != rot_in:
        raise FitqFormatError(
            f"Tensor '{name}': sign_in {sign_in!r} has (n={srec.get('n')}, block={srec.get('block')}), "
            f"expected (n={k_cols}, block={rot_in})"
        )


def parse_fitq_header_bytes(
    preamble: bytes,
    header_raw: bytes,
    file_size: int,
    *,
    label: str = "model.fitq",
    strict_unknown: bool = False,
) -> dict[str, Any]:
    """
    Parse and fail-closed validate a FITQ v1 container preamble + header buffer.
    Shared by both local files and remote HTTP Range streams; matches fitq_read.py
    object_spans signature and weights_sha256 rules byte-for-byte.
    """
    if len(preamble) < 16:
        raise FitqFormatError(f"Truncated FITQ preamble in '{label}'")
    magic = preamble[:4]
    if magic != FITQ_MAGIC:
        raise FitqFormatError(f"Invalid FITQ magic in '{label}': got {magic!r}, expected {FITQ_MAGIC!r}")
    container_ver, header_len = struct.unpack("<IQ", preamble[4:16])
    if container_ver != FITQ_CONTAINER_VERSION:
        raise FitqFormatError(
            f"Unsupported FITQ container version {container_ver} in '{label}' (expected {FITQ_CONTAINER_VERSION})"
        )
    if header_len < 2 or header_len > FITQ_MAX_HEADER_BYTES:
        raise FitqFormatError(f"Invalid FITQ header length {header_len} in '{label}'")
    if (16 + header_len) % 64 != 0:
        raise FitqFormatError(
            f"Misaligned FITQ header length {header_len}: 16 + H = {16 + header_len} is not a multiple of 64"
        )
    if 16 + header_len > file_size:
        raise FitqFormatError(
            f"Truncated FITQ header in '{label}': need {16 + header_len} bytes, file has {file_size}"
        )
    if len(header_raw) != header_len:
        raise FitqFormatError(f"Truncated FITQ header read in '{label}': got {len(header_raw)}, expected {header_len}")

    # Minimal ASCII-space padding check (FORMAT.md section 3.1 / 3.2; fitq_read.py parity)
    json_raw = header_raw.rstrip(b" ")
    pad_len = header_len - len(json_raw)
    if _ceil64(16 + len(json_raw)) - 16 != header_len:
        raise FitqFormatError(
            f"Non-minimal FITQ header padding in '{label}': {pad_len} trailing spaces for {len(json_raw)}-byte JSON"
        )
    if not json_raw or not json_raw.endswith(b"}"):
        raise FitqFormatError(f"Malformed FITQ header in '{label}': JSON payload does not end with '}}'")

    try:
        header_text = json_raw.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise FitqFormatError(f"FITQ header is not valid UTF-8: {exc}") from exc

    header = _parse_json_no_duplicates(header_text)
    if not isinstance(header, dict):
        raise FitqFormatError("FITQ header root must be a JSON object")

    top_keys = set(header.keys())
    if top_keys != FITQ_REQUIRED_TOP_KEYS:
        raise FitqFormatError(
            f"Invalid FITQ top-level keys: got {sorted(top_keys)}, expected {sorted(FITQ_REQUIRED_TOP_KEYS)}"
        )
    if header["format"] != "FITQ":
        raise FitqFormatError(f"Invalid FITQ header format: {header['format']!r}")
    if not _is_int(header["version"]) or header["version"] != FITQ_CONTAINER_VERSION:
        raise FitqFormatError(f"Invalid FITQ header version: {header['version']!r}")

    meta = header["meta"]
    tensors = header["tensors"]
    if not isinstance(meta, dict):
        raise FitqFormatError("FITQ header 'meta' must be an object")
    if not isinstance(tensors, dict) or len(tensors) == 0:
        raise FitqFormatError("FITQ header 'tensors' must be a non-empty object")

    # 1.0 header form must not carry meta.sizes or meta.stats
    if "sizes" in meta or "stats" in meta:
        raise FitqFormatError("FITQ 1.0 header must not carry forbidden 'meta.sizes' or 'meta.stats'")

    # meta.names validation (FORMAT.md section 4.2.3)
    names = meta.get("names")
    if not isinstance(names, dict) or set(names.keys()) != FITQ_REQUIRED_NAME_KEYS:
        raise FitqFormatError(
            f"Invalid or missing 'meta.names': expected exact keys {sorted(FITQ_REQUIRED_NAME_KEYS)}"
        )
    for nk, nv in names.items():
        if not isinstance(nv, str) or not nv:
            raise FitqFormatError(f"Invalid 'meta.names.{nk}': must be non-empty string")

    # Integrity keys (FORMAT.md section 4.2.1; exact object_spans parity with fitq_read.py)
    sig = meta.get("signature")
    if not isinstance(sig, str) or not _HEX64_RE.match(sig):
        raise FitqFormatError("Missing or malformed 'meta.signature' (expected 64 lowercase hex digits)")
    wsha = meta.get("weights_sha256")
    if not isinstance(wsha, str) or not _HEX64_RE.match(wsha):
        raise FitqFormatError("Missing or malformed 'meta.weights_sha256' (expected 64 lowercase hex digits)")
    tsha = meta.get("tensor_sha256")
    if not isinstance(tsha, dict):
        raise FitqFormatError("Missing or malformed 'meta.tensor_sha256'")
    if set(tsha.keys()) != set(tensors.keys()):
        raise FitqFormatError("Mismatch between 'meta.tensor_sha256' keys and 'tensors' keys")
    for tk, hv in tsha.items():
        if not isinstance(hv, str) or not _HEX64_RE.match(hv):
            raise FitqFormatError(f"Malformed 'meta.tensor_sha256[{tk!r}]': expected 64 lowercase hex digits")

    s_latin1 = json_raw.decode("latin-1")
    top_spans = _object_spans(s_latin1, _ws(s_latin1, 0))
    meta_spans = _object_spans(s_latin1, top_spans["meta"][0])
    sig_a, sig_b = meta_spans["signature"]
    if not re.fullmatch(r'"[0-9a-f]{64}"', s_latin1[sig_a:sig_b]):
        raise FitqFormatError("FITQ header 'meta.signature' token is not 64 lowercase hex digits")
    zeroed = json_raw[: sig_a + 1] + (b"0" * 64) + json_raw[sig_b - 1 :]
    computed_sig = hashlib.sha256(zeroed).hexdigest()
    if computed_sig != sig:
        raise FitqFormatError(
            f"FITQ header signature mismatch: expected {sig}, computed {computed_sig}"
        )

    (t0, t1), (r0, r1) = meta_spans["tensor_sha256"], top_spans["tensors"]
    w_preimage = b'{"tensor_sha256":' + json_raw[t0:t1] + b',"tensors":' + json_raw[r0:r1] + b"}"
    computed_wsha = hashlib.sha256(w_preimage).hexdigest()
    if computed_wsha != wsha:
        raise FitqFormatError(
            f"FITQ 'meta.weights_sha256' mismatch: expected {wsha}, computed {computed_wsha}"
        )

    # Validate meta.source_files structure if present
    src_files = meta.get("source_files")
    if src_files is not None:
        if not isinstance(src_files, dict):
            raise FitqFormatError("FITQ 'meta.source_files' must be an object")
        for fn, finfo in src_files.items():
            if (
                not isinstance(fn, str)
                or fn in (".", "..")
                or fn.lower().endswith(".fitq")
                or not _SAFE_SOURCE_FILENAME_RE.match(fn)
            ):
                raise FitqFormatError(f"Invalid filename in 'meta.source_files': {fn!r}")
            if not isinstance(finfo, dict) or set(finfo.keys()) != {"bytes", "sha256"}:
                raise FitqFormatError(f"Malformed 'meta.source_files[{fn!r}]' entry")
            if not _is_int(finfo["bytes"]) or finfo["bytes"] < 0:
                raise FitqFormatError(f"Invalid byte size in 'meta.source_files[{fn!r}]'")
            if not isinstance(finfo["sha256"], str) or not _HEX64_RE.match(finfo["sha256"]):
                raise FitqFormatError(f"Invalid sha256 in 'meta.source_files[{fn!r}]'")

    # Validate records, part layout, alignment, and exact file size
    payload_offset = 16 + header_len
    payload_size = file_size - payload_offset
    cursor = 0
    gap_bytes = 0
    unknown_records: list[dict[str, str]] = []
    ordered_parts: list[tuple[str, str, int, int]] = []  # (tensor_name, part_name, offset, nbytes)

    for tname in sorted(tensors.keys()):
        rec = tensors[tname]
        if not isinstance(rec, dict):
            raise FitqFormatError(f"Tensor record '{tname}' must be an object")
        for common_k in ("kind", "layer", "role", "shape", "parts"):
            if common_k not in rec:
                raise FitqFormatError(f"Tensor '{tname}' missing required key '{common_k}'")
        if not isinstance(rec["kind"], str) or not rec["kind"]:
            raise FitqFormatError(f"Tensor '{tname}': 'kind' must be non-empty string")
        if not _is_int(rec["layer"]):
            raise FitqFormatError(f"Tensor '{tname}': 'layer' must be an integer")
        if not isinstance(rec["role"], str):
            raise FitqFormatError(f"Tensor '{tname}': 'role' must be a string")
        shape = rec["shape"]
        if not isinstance(shape, list) or not all(_is_int(d) and d >= 0 for d in shape):
            raise FitqFormatError(f"Tensor '{tname}': 'shape' must be a list of non-negative integers")
        parts = rec["parts"]
        if not isinstance(parts, dict) or len(parts) == 0:
            raise FitqFormatError(f"Tensor '{tname}': 'parts' must be a non-empty object")

        expected_parts, unknown_reason = _expected_part_sizes(tname, rec, tensors)
        if unknown_reason is not None:
            unknown_records.append({"name": tname, "reason": unknown_reason})
            if strict_unknown:
                raise FitqFormatError(f"Unknown FITQ record '{tname}': {unknown_reason}")
        else:
            assert expected_parts is not None
            if set(parts.keys()) != set(expected_parts.keys()):
                raise FitqFormatError(
                    f"Tensor '{tname}' ({rec['kind']}): parts mismatch: got {sorted(parts.keys())}, "
                    f"expected {sorted(expected_parts.keys())}"
                )

        for pname in sorted(parts.keys()):
            pval = parts[pname]
            if (
                not isinstance(pval, list)
                or len(pval) != 2
                or not _is_int(pval[0])
                or not _is_int(pval[1])
                or pval[0] < 0
                or pval[1] <= 0
            ):
                raise FitqFormatError(f"Tensor '{tname}' part '{pname}': invalid [offset, nbytes] = {pval!r}")
            off, nbytes = int(pval[0]), int(pval[1])
            expected_off = 0 if not ordered_parts else _ceil64(cursor)
            if off != expected_off:
                raise FitqFormatError(
                    f"Tensor '{tname}' part '{pname}': misaligned or out-of-order offset {off} "
                    f"(expected {expected_off})"
                )
            if expected_parts is not None and nbytes != expected_parts[pname]:
                raise FitqFormatError(
                    f"Tensor '{tname}' part '{pname}': nbytes={nbytes} does not match spec size {expected_parts[pname]}"
                )
            if off + nbytes > payload_size:
                raise FitqFormatError(
                    f"Truncated FITQ payload at tensor '{tname}' part '{pname}': "
                    f"needs payload end {off + nbytes}, file payload is {payload_size} bytes"
                )
            gap_bytes += off - cursor
            cursor = off + nbytes
            ordered_parts.append((tname, pname, off, nbytes))

    if cursor != payload_size:
        raise FitqFormatError(
            f"FITQ payload size mismatch in '{label}': last part ends at {cursor}, "
            f"but payload is {payload_size} bytes ({payload_size - cursor} trailing bytes)"
        )

    return {
        "file_path": label,
        "file_bytes": file_size,
        "container_version": container_ver,
        "header_bytes": header_len,
        "header_json_bytes": len(json_raw),
        "header_pad_bytes": pad_len,
        "payload_offset": payload_offset,
        "payload_bytes": payload_size,
        "gap_bytes": gap_bytes,
        "header": header,
        "unknown_records": unknown_records,
        "ordered_parts": ordered_parts,
        "payload_verified": False,
        "bytes_read": 16 + header_len,
    }


def parse_fitq_header(
    path: str | Path,
    *,
    verify_payload: bool = False,
    strict_unknown: bool = False,
) -> dict[str, Any]:
    """
    Parse and fail-closed validate a local FITQ container header (and optionally full payload).
    """
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"FITQ file does not exist: {p}")

    file_size = p.stat().st_size
    if file_size < 16:
        raise FitqFormatError(f"Truncated FITQ file '{p.name}': size {file_size} < 16-byte preamble")

    with open(p, "rb") as f:
        preamble = f.read(16)
        if len(preamble) < 16:
            raise FitqFormatError(f"Truncated FITQ preamble in '{p.name}'")
        magic = preamble[:4]
        if magic != FITQ_MAGIC:
            raise FitqFormatError(f"Invalid FITQ magic in '{p.name}': got {magic!r}, expected {FITQ_MAGIC!r}")
        container_ver, header_len = struct.unpack("<IQ", preamble[4:16])
        if container_ver != FITQ_CONTAINER_VERSION:
            raise FitqFormatError(
                f"Unsupported FITQ container version {container_ver} in '{p.name}' (expected {FITQ_CONTAINER_VERSION})"
            )
        if header_len < 2 or header_len > FITQ_MAX_HEADER_BYTES:
            raise FitqFormatError(f"Invalid FITQ header length {header_len} in '{p.name}'")
        if (16 + header_len) % 64 != 0:
            raise FitqFormatError(
                f"Misaligned FITQ header length {header_len}: 16 + H = {16 + header_len} is not a multiple of 64"
            )
        if 16 + header_len > file_size:
            raise FitqFormatError(
                f"Truncated FITQ header in '{p.name}': need {16 + header_len} bytes, file has {file_size}"
            )
        header_raw = f.read(header_len)

    parsed = parse_fitq_header_bytes(
        preamble,
        header_raw,
        file_size,
        label=str(p),
        strict_unknown=strict_unknown,
    )
    if verify_payload:
        _verify_fitq_payload_integrity(
            p,
            parsed["payload_offset"],
            parsed["ordered_parts"],
            parsed["header"]["meta"]["tensor_sha256"],
        )
        parsed["payload_verified"] = True
        parsed["bytes_read"] = file_size
    return parsed


def parse_fitq_remote(
    client: Any,
    fitq_filename: str,
    file_size: int,
    *,
    strict_unknown: bool = False,
    max_header_bytes: int = FITQ_BOUNDED_HEADER_BUDGET_BYTES,
) -> dict[str, Any]:
    """
    Parse and fail-closed validate a remote FITQ container header over HTTP Range.
    Reads ONLY bytes 0..16 and 16..16+H (strictly bounded under max_header_bytes and client.tracker).
    """
    if file_size < 16:
        raise FitqFormatError(f"Truncated remote FITQ file '{fitq_filename}': size {file_size} < 16 bytes")
    preamble = client.http_get_range_prefix(fitq_filename, 0, 16)
    if len(preamble) < 16:
        raise FitqFormatError(f"Truncated remote FITQ preamble in '{fitq_filename}'")
    magic = preamble[:4]
    if magic != FITQ_MAGIC:
        raise FitqFormatError(f"Invalid FITQ magic in '{fitq_filename}': got {magic!r}, expected {FITQ_MAGIC!r}")
    container_ver, header_len = struct.unpack("<IQ", preamble[4:16])
    if container_ver != FITQ_CONTAINER_VERSION:
        raise FitqFormatError(
            f"Unsupported FITQ container version {container_ver} in '{fitq_filename}' (expected {FITQ_CONTAINER_VERSION})"
        )
    if header_len < 2 or header_len > min(FITQ_MAX_HEADER_BYTES, max_header_bytes):
        raise FitqFormatError(
            f"Remote FITQ header length {header_len} exceeds bounded cap {min(FITQ_MAX_HEADER_BYTES, max_header_bytes)}"
        )
    if (16 + header_len) % 64 != 0:
        raise FitqFormatError(
            f"Misaligned FITQ header length {header_len}: 16 + H = {16 + header_len} is not a multiple of 64"
        )
    if 16 + header_len > file_size:
        raise FitqFormatError(
            f"Truncated remote FITQ header in '{fitq_filename}': need {16 + header_len} bytes, file has {file_size}"
        )
    header_raw = client.http_get_range_prefix(fitq_filename, 16, header_len)
    return parse_fitq_header_bytes(
        preamble,
        header_raw,
        file_size,
        label=f"{client.repo_id}/{fitq_filename}",
        strict_unknown=strict_unknown,
    )


def _verify_fitq_payload_integrity(
    path: Path,
    payload_offset: int,
    ordered_parts: list[tuple[str, str, int, int]],
    expected_tensor_sha256: dict[str, str],
) -> None:
    """Stream-verify all inter-part gap bytes are zero and every tensor's sha256 matches."""
    chunk_size = 4 * 1024 * 1024
    hashers: dict[str, Any] = {}
    cursor = 0
    with open(path, "rb") as f:
        f.seek(payload_offset)
        for tname, pname, off, nbytes in ordered_parts:
            gap = off - cursor
            if gap > 0:
                gap_data = f.read(gap)
                if len(gap_data) != gap:
                    raise FitqFormatError(f"Truncated FITQ gap before '{tname}.{pname}'")
                if any(gap_data):
                    raise FitqFormatError(
                        f"Non-zero gap bytes before tensor '{tname}' part '{pname}' at payload offset {cursor}"
                    )
                cursor += gap
            h = hashers.get(tname)
            if h is None:
                h = hashlib.sha256()
                hashers[tname] = h
            rem = nbytes
            while rem > 0:
                blk = f.read(min(chunk_size, rem))
                if not blk:
                    raise FitqFormatError(f"Truncated FITQ payload reading '{tname}.{pname}'")
                h.update(blk)
                rem -= len(blk)
            cursor += nbytes

    for tname, expected_hex in expected_tensor_sha256.items():
        h = hashers.get(tname)
        if h is None:
            raise FitqFormatError(f"Missing payload hash for tensor '{tname}'")
        got_hex = h.hexdigest()
        if got_hex != expected_hex:
            raise FitqFormatError(
                f"FITQ payload sha256 mismatch for tensor '{tname}': expected {expected_hex}, got {got_hex}"
            )


def _sha256_file(path: Path) -> tuple[int, str]:
    h = hashlib.sha256()
    total = 0
    with open(path, "rb") as f:
        while True:
            chunk = f.read(1024 * 1024)
            if not chunk:
                break
            total += len(chunk)
            h.update(chunk)
    return total, h.hexdigest()


def _load_verified_sidecar_json(
    folder: Path | None,
    filename: str,
    source_files: dict[str, Any] | None,
) -> tuple[dict[str, Any] | None, bool, int]:
    """
    Load an optional sidecar JSON file beside a .fitq file.
    If listed in meta.source_files, fail closed on missing/mismatched size or sha256.
    Returns (parsed_json_or_none, verified_against_source_files, bytes_read).
    """
    if folder is None:
        return None, False, 0
    p = folder / filename
    listed = source_files.get(filename) if isinstance(source_files, dict) else None
    if listed is not None:
        if not p.is_file():
            raise FitqFormatError(
                f"FITQ source_files lists '{filename}', but it is missing beside the .fitq file in '{folder}'"
            )
        raw = p.read_bytes()
        fsize = len(raw)
        fsha = hashlib.sha256(raw).hexdigest()
        if fsize != int(listed["bytes"]) or fsha != str(listed["sha256"]):
            raise FitqFormatError(
                f"FITQ sidecar '{filename}' integrity mismatch: expected "
                f"(bytes={listed['bytes']}, sha256={listed['sha256']}), "
                f"got (bytes={fsize}, sha256={fsha})"
            )
        try:
            data = json.loads(raw.decode("utf-8"))
        except Exception as exc:
            raise FitqFormatError(f"Malformed JSON in FITQ sidecar '{filename}': {exc}") from exc
        return (data if isinstance(data, dict) else None), True, fsize

    if not p.is_file():
        return None, False, 0
    try:
        raw = p.read_bytes()
        data = json.loads(raw.decode("utf-8"))
        return (data if isinstance(data, dict) else None), False, len(raw)
    except Exception:
        return None, False, 0


def _load_verified_remote_sidecar_json(
    client: Any,
    filename: str,
    repo_sizes: dict[str, int],
    source_files: dict[str, Any] | None,
    max_sidecar_bytes: int = FITQ_BOUNDED_HEADER_BUDGET_BYTES,
) -> tuple[dict[str, Any] | None, bool, int]:
    """
    Load an optional sidecar JSON file from a remote HF repo over bounded HTTP Range.
    Fails closed if listed in meta.source_files and missing or sha256/size mismatched.
    """
    listed = source_files.get(filename) if isinstance(source_files, dict) else None
    present = filename in repo_sizes
    if listed is not None and not present:
        raise FitqFormatError(
            f"FITQ source_files lists '{filename}', but it is missing in remote repo '{client.repo_id}'"
        )
    if not present:
        return None, False, 0

    fsize = int(repo_sizes[filename])
    if fsize <= 0 or fsize > max_sidecar_bytes:
        if listed is not None and fsize != int(listed["bytes"]):
            raise FitqFormatError(
                f"FITQ remote sidecar '{filename}' size mismatch: expected {listed['bytes']}, got {fsize}"
            )
        return None, False, 0

    raw = client.http_get_range_prefix(filename, 0, fsize)
    if listed is not None:
        got_sha = hashlib.sha256(raw).hexdigest()
        if len(raw) != int(listed["bytes"]) or got_sha != str(listed["sha256"]):
            raise FitqFormatError(
                f"FITQ remote sidecar '{filename}' integrity mismatch: expected "
                f"(bytes={listed['bytes']}, sha256={listed['sha256']}), "
                f"got (bytes={len(raw)}, sha256={got_sha})"
            )
        try:
            data = json.loads(raw.decode("utf-8"))
        except Exception as exc:
            raise FitqFormatError(f"Malformed JSON in remote FITQ sidecar '{filename}': {exc}") from exc
        return (data if isinstance(data, dict) else None), True, len(raw)

    try:
        data = json.loads(raw.decode("utf-8"))
        return (data if isinstance(data, dict) else None), False, len(raw)
    except Exception:
        return None, False, len(raw)


def _inspect_fitq_scale_health(
    tensors: dict[str, dict[str, Any]],
    payload_offset: int,
    *,
    local_path: Path | None = None,
    range_client: Any = None,
    remote_filename: str | None = None,
    max_scale_bytes: int = 256 * 1024,
) -> dict[str, Any]:
    """
    Bounded inspection of fp16 row scales (`s_row` for packed/plain8, `scale` for int8row/packedrow).
    Detects NaN/Inf, exact zeros, subnormals, and extreme max/median ratios without full payload download.
    """
    candidates: list[tuple[str, str, int, int]] = []
    for tname in sorted(tensors.keys()):
        rec = tensors[tname]
        parts = rec.get("parts") or {}
        for pn in ("s_row", "scale"):
            if pn in parts:
                off, nb = int(parts[pn][0]), int(parts[pn][1])
                if nb >= 2 and (nb % 2) == 0:
                    candidates.append((tname, pn, off, nb))

    if not candidates:
        return {
            "status": "SKIP",
            "measurable": False,
            "tensors_checked": 0,
            "tensors_total_with_scales": 0,
            "scales_checked": 0,
            "nonfinite_count": 0,
            "zero_count": 0,
            "subnormal_count": 0,
            "max_to_median_ratio": None,
            "worst_tensors": [],
            "bytes_read": 0,
            "reason": "No s_row or scale parts present in FITQ container.",
        }

    if local_path is None and (range_client is None or not remote_filename):
        return {
            "status": "SKIP",
            "measurable": False,
            "tensors_checked": 0,
            "tensors_total_with_scales": len(candidates),
            "scales_checked": 0,
            "nonfinite_count": 0,
            "zero_count": 0,
            "subnormal_count": 0,
            "max_to_median_ratio": None,
            "worst_tensors": [],
            "bytes_read": 0,
            "reason": "Scale health skipped (no local file or HTTP Range client provided).",
        }

    bytes_read = 0
    tensors_checked = 0
    scales_checked = 0
    nonfinite_count = 0
    zero_count = 0
    subnormal_count = 0
    peak_ratio = 0.0
    per_tensor_findings: list[dict[str, Any]] = []

    fh = open(local_path, "rb") if local_path is not None else None
    try:
        for tname, pn, off, nb in candidates:
            if bytes_read + nb > max_scale_bytes:
                continue
            if range_client is not None and not range_client.tracker.can_fit(nb):
                continue
            if fh is not None:
                fh.seek(payload_offset + off)
                raw = fh.read(nb)
            else:
                assert range_client is not None and remote_filename is not None
                raw = range_client.http_get_range_prefix(remote_filename, payload_offset + off, nb)
            if len(raw) != nb:
                continue
            bytes_read += len(raw)
            tensors_checked += 1

            u16 = np.frombuffer(raw, dtype="<u2")
            scales_checked += int(u16.size)
            nf_mask = (u16 & 0x7C00) == 0x7C00
            z_mask = (u16 & 0x7FFF) == 0
            sub_mask = ((u16 & 0x7C00) == 0) & ((u16 & 0x03FF) != 0)
            n_nf = int(np.count_nonzero(nf_mask))
            n_z = int(np.count_nonzero(z_mask))
            n_sub = int(np.count_nonzero(sub_mask))
            nonfinite_count += n_nf
            zero_count += n_z
            subnormal_count += n_sub

            f32 = np.frombuffer(raw, dtype="<f2").astype(np.float32)
            finite_nz = np.abs(f32[np.isfinite(f32) & (f32 != 0.0)])
            ratio: float | None = None
            if finite_nz.size > 0:
                med = float(np.median(finite_nz))
                mx = float(np.max(finite_nz))
                if med > 0.0:
                    ratio = mx / med
                    if ratio > peak_ratio:
                        peak_ratio = ratio

            if n_nf > 0 or n_z > 0 or n_sub > 0 or (ratio is not None and ratio >= 50.0):
                per_tensor_findings.append(
                    {
                        "tensor": tname,
                        "part": pn,
                        "nonfinite": n_nf,
                        "zero": n_z,
                        "subnormal": n_sub,
                        "max_to_median_ratio": round(ratio, 3) if ratio is not None else None,
                    }
                )
    finally:
        if fh is not None:
            fh.close()

    if tensors_checked == 0:
        return {
            "status": "SKIP",
            "measurable": False,
            "tensors_checked": 0,
            "tensors_total_with_scales": len(candidates),
            "scales_checked": 0,
            "nonfinite_count": 0,
            "zero_count": 0,
            "subnormal_count": 0,
            "max_to_median_ratio": None,
            "worst_tensors": [],
            "bytes_read": 0,
            "reason": "No s_row/scale parts fit within bounded scale inspection budget.",
        }

    per_tensor_findings.sort(
        key=lambda x: (x["nonfinite"], x["zero"], x["max_to_median_ratio"] or 0.0),
        reverse=True,
    )
    if nonfinite_count > 0 or zero_count > 0:
        status = "FAIL"
        reason = (
            f"Scale corruption detected across {tensors_checked}/{len(candidates)} tensors: "
            f"nonfinite={nonfinite_count}, zero={zero_count} (FORMAT.md forbids zero/non-finite row scales)."
        )
    elif peak_ratio >= 100.0 or subnormal_count > 0:
        status = "WARN"
        reason = (
            f"Inspected {tensors_checked}/{len(candidates)} scale parts ({scales_checked} fp16 scales): "
            f"0 nonfinite/zero, subnormals={subnormal_count}, peak max/median={peak_ratio:.2f}x."
        )
    else:
        status = "PASS"
        reason = (
            f"All {scales_checked} fp16 scales across {tensors_checked}/{len(candidates)} tensors are finite "
            f"and non-zero (peak max/median={peak_ratio:.2f}x)."
        )

    return {
        "status": status,
        "measurable": True,
        "tensors_checked": tensors_checked,
        "tensors_total_with_scales": len(candidates),
        "scales_checked": scales_checked,
        "nonfinite_count": nonfinite_count,
        "zero_count": zero_count,
        "subnormal_count": subnormal_count,
        "max_to_median_ratio": round(peak_ratio, 3) if peak_ratio > 0.0 else None,
        "worst_tensors": per_tensor_findings[:10],
        "bytes_read": bytes_read,
        "reason": reason,
    }


def _extract_kurtosis_and_stats(
    meta: dict[str, Any],
    stats_sidecar: dict[str, Any] | None,
) -> dict[str, Any]:
    """
    Extract kurtosis and per-tensor statistics when present in fitq_stats.json or header metadata.
    Never fabricates values when absent.
    """
    per_tensor_kurtosis: dict[str, float] = {}
    per_tensor_stats: dict[str, dict[str, Any]] = {}
    sources: list[str] = []

    def _scan_stats_map(mapping: dict[str, Any], src_label: str) -> None:
        found_any = False
        for tname, entry in mapping.items():
            if not isinstance(entry, dict):
                continue
            cleaned: dict[str, Any] = {}
            for k, v in entry.items():
                if _is_real(v):
                    cleaned[k] = float(v)
                elif isinstance(v, (str, bool)):
                    cleaned[k] = v
            if cleaned:
                per_tensor_stats[tname] = cleaned
                found_any = True
            for kk in ("excess_kurtosis", "kurtosis", "kurt", "weight_kurtosis"):
                if kk in entry and _is_real(entry[kk]):
                    per_tensor_kurtosis[tname] = float(entry[kk])
                    found_any = True
                    break
        if found_any and src_label not in sources:
            sources.append(src_label)

    if isinstance(stats_sidecar, dict):
        inner = stats_sidecar.get("stats")
        if isinstance(inner, dict):
            _scan_stats_map(inner, "fitq_stats.json")
        else:
            _scan_stats_map(stats_sidecar, "fitq_stats.json")

    # Also inspect drafter.statistics or meta-level kurtosis/statistics if present
    drafter = meta.get("drafter")
    if isinstance(drafter, dict) and isinstance(drafter.get("statistics"), dict):
        _scan_stats_map(drafter["statistics"], "meta.drafter.statistics")
    if isinstance(meta.get("kurtosis"), dict):
        for tname, val in meta["kurtosis"].items():
            if _is_real(val):
                per_tensor_kurtosis[tname] = float(val)
        if meta["kurtosis"] and "meta.kurtosis" not in sources:
            sources.append("meta.kurtosis")

    kurt_vals = sorted(per_tensor_kurtosis.values())
    top_kurtosis = sorted(
        ({"tensor": k, "kurtosis": round(v, 4)} for k, v in per_tensor_kurtosis.items()),
        key=lambda x: x["kurtosis"],
        reverse=True,
    )[:10]

    kurt_summary: dict[str, Any] | None = None
    if kurt_vals:
        n = len(kurt_vals)
        mid = kurt_vals[n // 2] if (n % 2 == 1) else 0.5 * (kurt_vals[n // 2 - 1] + kurt_vals[n // 2])
        kurt_summary = {
            "count": n,
            "min": round(kurt_vals[0], 4),
            "median": round(mid, 4),
            "max": round(kurt_vals[-1], 4),
            "top_tensors": top_kurtosis,
        }

    # Extract worst quantization errors when present in fitq_stats.json / statistics
    error_keys = ("rel_err", "rmse", "mse", "max_abs_err", "kl", "cos_err", "err", "l2_err")
    err_records: list[dict[str, Any]] = []
    chosen_err_metric: str | None = None
    for ek in error_keys:
        found = [
            {"tensor": tn, "metric": ek, "value": round(float(st[ek]), 6)}
            for tn, st in per_tensor_stats.items()
            if ek in st and _is_real(st[ek])
        ]
        if found:
            found.sort(key=lambda x: x["value"], reverse=True)
            err_records = found[:10]
            chosen_err_metric = ek
            break
    if not err_records:
        # Fallback: lowest SNR (dB) indicates worst quantization error
        snr_found = [
            {"tensor": tn, "metric": "snr_db", "value": round(float(st["snr_db"]), 4)}
            for tn, st in per_tensor_stats.items()
            if "snr_db" in st and _is_real(st["snr_db"])
        ]
        if snr_found:
            snr_found.sort(key=lambda x: x["value"])
            err_records = snr_found[:10]
            chosen_err_metric = "snr_db"

    worst_errors = {
        "errors_present": bool(err_records),
        "metric": chosen_err_metric,
        "count": len(err_records),
        "top_tensors": err_records,
    }

    return {
        "kurtosis_present": bool(kurt_vals),
        "stats_present": bool(per_tensor_stats) or bool(kurt_vals),
        "sources": sources,
        "kurtosis_summary": kurt_summary,
        "per_tensor_kurtosis": {k: round(v, 4) for k, v in sorted(per_tensor_kurtosis.items())},
        "per_tensor_stats_count": len(per_tensor_stats),
        "worst_errors": worst_errors,
    }


def _classify_fitq_replication_bucket(name: str, role: str) -> str | None:
    """
    Classify a FITQ tensor into a 2x Spark per-node replication bucket or None (TP-sharded).
    Replicates: embeddings, PLE (table / table_const / ple_proj), norms, LM head.
    """
    r = role.lower()
    nl = name.lower()
    if r == "embedding" or "embed_tokens" in nl or nl.endswith(".embed.weight") or "tok_embeddings" in nl:
        return "embeddings"
    if r in ("table", "table_const", "ple_proj") or "ple." in nl or "ple_" in nl or "ngram_embedding" in nl:
        return "ple"
    if r == "norms" or "layernorm" in nl or "rmsnorm" in nl or nl.endswith("_norm.weight") or nl.endswith(".norm.weight"):
        return "norms"
    if r == "head" or "lm_head" in nl or nl.endswith(".unembed.weight"):
        return "lm_head"
    return None


def _is_remote_fitq_repo(target: str | Path) -> bool:
    s = str(target)
    p = Path(s)
    if p.exists():
        return False
    if s.startswith(("/", ".", "~", "\\")) or "\\" in s:
        return False
    if s.lower().endswith((".fitq", ".gguf", ".safetensors", ".json")):
        return False
    parts = [part for part in s.split("/") if part]
    return len(parts) == 2 and all(part not in (".", "..") for part in parts)


def audit_fitq(
    target: str | Path,
    *,
    verify_payload: bool = True,
    strict_unknown: bool = False,
    inspect_scales: bool = True,
    max_gb: float = 0.5,
    revision: str = "main",
    range_client: Any = None,
    shared_tracker: Any = None,
) -> dict[str, Any]:
    """
    Perform a complete native CPU-only forensic audit of a local .fitq file/folder
    or a remote HF repo holding a single *.fitq file over bounded HTTP Range (< 2 MB header + stats).
    Zero torch conversion; validates integrity and computes tensor/layer tables,
    layer & per-role BPW, bit budget, size breakdown, worst errors, scale health,
    kurtosis/metadata, honest NOT_MEASURABLE dead neurons, and 2x Spark UMA fit.
    """
    remote_mode = range_client is not None or _is_remote_fitq_repo(target)
    fitq_path: Path | None = None
    folder: Path | None = None
    remote_filename: str | None = None
    source_label = "local_fitq"
    header_and_stats_bytes = 0
    total_bytes_read = 0

    if remote_mode:
        from .health import HFRangeClient, gb_to_cap_bytes

        source_label = "remote_fitq_http_range"
        cap_bytes = shared_tracker.cap if shared_tracker is not None else gb_to_cap_bytes(max_gb)
        client = range_client if range_client is not None else HFRangeClient(
            str(target),
            revision=revision,
            cap_bytes=cap_bytes,
            tracker=shared_tracker,
        )
        files_with_sizes = client.list_repo_files_with_sizes(recursive=False)
        size_map = {fn: int(sz) for fn, sz in files_with_sizes}
        fitq_files = sorted(fn for fn in size_map if fn.lower().endswith(".fitq"))
        if len(fitq_files) == 0:
            raise FitqFormatError(f"No .fitq file found in remote repo '{client.repo_id}'")
        if len(fitq_files) > 1:
            raise FitqFormatError(
                f"Ambiguous remote FITQ repo '{client.repo_id}': found {len(fitq_files)} *.fitq files ({fitq_files})"
            )
        remote_filename = fitq_files[0]
        parsed = parse_fitq_remote(
            client,
            remote_filename,
            size_map[remote_filename],
            strict_unknown=strict_unknown,
        )
        header = parsed["header"]
        meta = header["meta"]
        source_files = meta.get("source_files") if isinstance(meta.get("source_files"), dict) else None
        stats_sidecar, stats_verified, stats_nb = _load_verified_remote_sidecar_json(
            client, "fitq_stats.json", size_map, source_files
        )
        config_sidecar, config_verified, cfg_nb = _load_verified_remote_sidecar_json(
            client, "config.json", size_map, source_files
        )
        header_and_stats_bytes = int(parsed["bytes_read"]) + stats_nb + cfg_nb
        scale_health = (
            _inspect_fitq_scale_health(
                header["tensors"],
                int(parsed["payload_offset"]),
                range_client=client,
                remote_filename=remote_filename,
            )
            if inspect_scales
            else _inspect_fitq_scale_health(header["tensors"], int(parsed["payload_offset"]))
        )
        total_bytes_read = header_and_stats_bytes + int(scale_health.get("bytes_read", 0))
        file_path_str = parsed["file_path"]
    else:
        fitq_path, folder = resolve_fitq_target(target)
        parsed = parse_fitq_header(fitq_path, verify_payload=verify_payload, strict_unknown=strict_unknown)
        header = parsed["header"]
        meta = header["meta"]
        source_files = meta.get("source_files") if isinstance(meta.get("source_files"), dict) else None
        stats_sidecar, stats_verified, stats_nb = _load_verified_sidecar_json(
            folder, "fitq_stats.json", source_files
        )
        config_sidecar, config_verified, cfg_nb = _load_verified_sidecar_json(
            folder, "config.json", source_files
        )
        header_and_stats_bytes = 16 + int(parsed["header_bytes"]) + stats_nb + cfg_nb
        scale_health = (
            _inspect_fitq_scale_health(
                header["tensors"],
                int(parsed["payload_offset"]),
                local_path=fitq_path,
            )
            if inspect_scales
            else _inspect_fitq_scale_health(header["tensors"], int(parsed["payload_offset"]))
        )
        total_bytes_read = int(parsed["bytes_read"]) + stats_nb + cfg_nb + (
            0 if verify_payload else int(scale_health.get("bytes_read", 0))
        )
        file_path_str = str(fitq_path)

    tensors: dict[str, dict[str, Any]] = header["tensors"]

    model_meta = meta.get("model") if isinstance(meta.get("model"), dict) else {}
    cfg = model_meta.get("config") if isinstance(model_meta.get("config"), dict) else (config_sidecar or {})

    kurt_info = _extract_kurtosis_and_stats(meta, stats_sidecar)
    per_tensor_kurt = kurt_info["per_tensor_kurtosis"]

    gib = float(1024 ** 3)
    tensor_rows: list[dict[str, Any]] = []
    by_layer_acc: dict[int, dict[str, Any]] = {}
    by_kind_bytes: dict[str, int] = {}
    by_kind_elems: dict[str, int] = {}
    by_kind_count: dict[str, int] = {}
    by_role_bytes: dict[str, int] = {}
    by_role_elems: dict[str, int] = {}
    by_role_count: dict[str, int] = {}
    by_code_bytes: dict[str, int] = {}
    by_code_elems: dict[str, int] = {}
    by_code_count: dict[str, int] = {}

    # Overhead breakdown
    part_streams_or_data_bytes = 0
    part_scale_bytes = 0
    part_signs_bytes = 0

    # Packed-only BPW counters (FORMAT.md section 10)
    packed_bytes_total = 0
    packed_elems_total = 0

    # Replication vs TP-sharding byte breakdown (for 2x Spark 128 GB UMA)
    replicated_breakdown = {"embeddings": 0, "ple": 0, "norms": 0, "lm_head": 0}
    sharded_weight_bytes = 0
    tensor_bytes_by_name: dict[str, int] = {}
    tensor_roles_by_name: dict[str, str] = {}

    total_tensor_bytes = 0
    total_elements = 0
    total_weight_elements = 0  # excludes signs records

    for tname in sorted(tensors.keys()):
        rec = tensors[tname]
        kind = str(rec["kind"])
        layer = int(rec["layer"])
        role = str(rec["role"])
        shape = [int(d) for d in rec["shape"]]
        parts: dict[str, list[int]] = rec["parts"]

        stored_bytes = sum(int(v[1]) for v in parts.values())
        elems = 1
        for d in shape:
            elems *= d

        code_label = str(rec.get("code")) if "code" in rec else (
            str(rec.get("dtype")) if kind == "exact" else kind
        )
        if kind == "packedrow" and "code" in rec:
            budget_bucket = f"packedrow:{rec['code']}"
        elif kind == "exact" and "dtype" in rec:
            budget_bucket = f"exact:{rec['dtype']}"
        else:
            budget_bucket = code_label

        nominal_bpw: float | None = None
        if kind in ("packed", "packedrow") and rec.get("code") in FITQ_CODE_TYPES:
            nominal_bpw = float(FITQ_CODE_TYPES[rec["code"]]["bits"])
        elif kind in ("plain8", "int8row"):
            nominal_bpw = 8.0
        elif kind == "exact" and rec.get("dtype") in FITQ_EXACT_DTYPE_BYTES:
            nominal_bpw = float(FITQ_EXACT_DTYPE_BYTES[rec["dtype"]] * 8)
        elif kind == "signs":
            nominal_bpw = 1.0

        eff_bpw = (stored_bytes * 8.0 / elems) if elems > 0 else 0.0

        for pname, (_, nb) in parts.items():
            nb_i = int(nb)
            if pname in ("s_row", "scale"):
                part_scale_bytes += nb_i
            elif pname in ("bits", "out_signs"):
                part_signs_bytes += nb_i
            else:
                part_streams_or_data_bytes += nb_i

        total_tensor_bytes += stored_bytes
        total_elements += elems
        if kind != "signs":
            total_weight_elements += elems
        if kind == "packed":
            packed_bytes_total += stored_bytes
            packed_elems_total += elems

        by_kind_bytes[kind] = by_kind_bytes.get(kind, 0) + stored_bytes
        by_kind_elems[kind] = by_kind_elems.get(kind, 0) + elems
        by_kind_count[kind] = by_kind_count.get(kind, 0) + 1

        by_role_bytes[role] = by_role_bytes.get(role, 0) + stored_bytes
        by_role_elems[role] = by_role_elems.get(role, 0) + elems
        by_role_count[role] = by_role_count.get(role, 0) + 1

        by_code_bytes[budget_bucket] = by_code_bytes.get(budget_bucket, 0) + stored_bytes
        by_code_elems[budget_bucket] = by_code_elems.get(budget_bucket, 0) + elems
        by_code_count[budget_bucket] = by_code_count.get(budget_bucket, 0) + 1

        tensor_bytes_by_name[tname] = stored_bytes
        tensor_roles_by_name[tname] = role
        rep_bucket = _classify_fitq_replication_bucket(tname, role)
        if rep_bucket is not None:
            replicated_breakdown[rep_bucket] += stored_bytes
        else:
            sharded_weight_bytes += stored_bytes

        row_entry: dict[str, Any] = {
            "name": tname,
            "layer": layer,
            "role": role,
            "kind": kind,
            "code": rec.get("code"),
            "dtype": rec.get("dtype"),
            "shape": shape,
            "elements": elems,
            "stored_bytes": stored_bytes,
            "nominal_bpw": nominal_bpw,
            "effective_bpw": round(eff_bpw, 4),
            "rot_in": rec.get("rot_in"),
            "rot_out": rec.get("rot_out"),
            "effort": rec.get("effort"),
            "unit": rec.get("unit"),
        }
        if tname in per_tensor_kurt:
            row_entry["kurtosis"] = per_tensor_kurt[tname]
        tensor_rows.append(row_entry)

        lacc = by_layer_acc.get(layer)
        if lacc is None:
            lacc = {
                "layer": layer,
                "tensor_count": 0,
                "elements": 0,
                "weight_elements": 0,
                "stored_bytes": 0,
                "weight_bytes": 0,
                "signs_bytes": 0,
                "codes": {},
                "roles_bytes": {},
            }
            by_layer_acc[layer] = lacc
        lacc["tensor_count"] += 1
        lacc["elements"] += elems
        lacc["stored_bytes"] += stored_bytes
        if kind == "signs":
            lacc["signs_bytes"] += stored_bytes
        else:
            lacc["weight_elements"] += elems
            lacc["weight_bytes"] += stored_bytes
        lacc["codes"][budget_bucket] = lacc["codes"].get(budget_bucket, 0) + 1
        lacc["roles_bytes"][role] = lacc["roles_bytes"].get(role, 0) + stored_bytes

    layer_table: list[dict[str, Any]] = []
    for lid in sorted(by_layer_acc.keys()):
        la = by_layer_acc[lid]
        w_elems = la["weight_elements"]
        w_bpw = (la["stored_bytes"] * 8.0 / w_elems) if w_elems > 0 else (
            (la["stored_bytes"] * 8.0 / la["elements"]) if la["elements"] > 0 else 0.0
        )
        layer_table.append(
            {
                "layer": lid,
                "label": f"L{lid:02d}" if lid >= 0 else "non_layer",
                "tensor_count": la["tensor_count"],
                "elements": la["elements"],
                "weight_elements": w_elems,
                "stored_bytes": la["stored_bytes"],
                "stored_gib": round(la["stored_bytes"] / gib, 6),
                "effective_bpw": round(w_bpw, 4),
                "signs_bytes": la["signs_bytes"],
                "codes": dict(sorted(la["codes"].items())),
                "roles_bytes": dict(sorted(la["roles_bytes"].items())),
            }
        )

    file_bytes = int(parsed["file_bytes"])
    header_total_bytes = 16 + int(parsed["header_bytes"])
    gap_bytes = int(parsed["gap_bytes"])

    overall_bpw_all_file = (file_bytes * 8.0 / total_weight_elements) if total_weight_elements > 0 else (
        (file_bytes * 8.0 / total_elements) if total_elements > 0 else 0.0
    )
    packed_only_bpw = (packed_bytes_total * 8.0 / packed_elems_total) if packed_elems_total > 0 else None

    bit_budget_by_code = []
    for bname, bbytes in sorted(by_code_bytes.items(), key=lambda kv: kv[1], reverse=True):
        belems = by_code_elems.get(bname, 0)
        bit_budget_by_code.append(
            {
                "code": bname,
                "tensor_count": by_code_count.get(bname, 0),
                "elements": belems,
                "stored_bytes": bbytes,
                "stored_gib": round(bbytes / gib, 6),
                "share_pct": round((bbytes / max(1, file_bytes)) * 100.0, 3),
                "effective_bpw": round((bbytes * 8.0 / belems), 4) if belems > 0 else 0.0,
            }
        )

    bit_budget_by_role = []
    for rname, rbytes in sorted(by_role_bytes.items(), key=lambda kv: kv[1], reverse=True):
        relems = by_role_elems.get(rname, 0)
        bit_budget_by_role.append(
            {
                "role": rname,
                "tensor_count": by_role_count.get(rname, 0),
                "elements": relems,
                "stored_bytes": rbytes,
                "stored_gib": round(rbytes / gib, 6),
                "share_pct": round((rbytes / max(1, file_bytes)) * 100.0, 3),
                "effective_bpw": round((rbytes * 8.0 / relems), 4) if relems > 0 else 0.0,
            }
        )

    size_by_role = {
        r: {
            "bytes": b,
            "gib": round(b / gib, 6),
            "share_pct": round((b / max(1, file_bytes)) * 100.0, 3),
            "elements": by_role_elems.get(r, 0),
            "effective_bpw": round((b * 8.0 / by_role_elems[r]), 4) if by_role_elems.get(r, 0) > 0 else 0.0,
        }
        for r, b in sorted(by_role_bytes.items(), key=lambda kv: kv[1], reverse=True)
    }
    size_by_kind = {
        k: {
            "bytes": b,
            "gib": round(b / gib, 6),
            "share_pct": round((b / max(1, file_bytes)) * 100.0, 3),
            "tensor_count": by_kind_count.get(k, 0),
            "elements": by_kind_elems.get(k, 0),
        }
        for k, b in sorted(by_kind_bytes.items(), key=lambda kv: kv[1], reverse=True)
    }

    replicated_total_bytes = sum(replicated_breakdown.values())

    # Compute 2x Spark 128 GB UMA profile via health.py helper (lazy import avoids circular import)
    from .health import compute_2x_spark_uma_profile, compute_vram_fit_receipt

    dtype_bytes_for_vram = {k: v for k, v in by_code_bytes.items()}
    vram_fit = compute_vram_fit_receipt(
        cfg=cfg,
        weight_bytes=file_bytes,
        dtype_bytes=dtype_bytes_for_vram,
        weight_source="fitq_container_exact",
        tensor_bytes_by_name=tensor_bytes_by_name,
        tensor_roles_by_name=tensor_roles_by_name,
    )
    spark_2x = (vram_fit.get("metrics") or {}).get("spark_2x_uma") or compute_2x_spark_uma_profile(
        cfg=cfg,
        weight_bytes=file_bytes,
        tensor_bytes_by_name=tensor_bytes_by_name,
        tensor_roles_by_name=tensor_roles_by_name,
    )

    provenance_meta = {
        "snapshot": meta.get("snapshot"),
        "activation_route": meta.get("activation_route"),
        "converter": meta.get("converter"),
        "default_code": meta.get("code"),
        "recipe": meta.get("recipe"),
        "model_type": model_meta.get("model_type") or cfg.get("model_type"),
        "num_experts": meta.get("num_experts"),
        "experts_per_token": meta.get("experts_per_token"),
        "partial": meta.get("partial"),
        "cut": meta.get("cut"),
        "drafter": meta.get("drafter"),
        "rotation": meta.get("rotation"),
        "seeds": meta.get("seeds"),
        "source_files_count": len(source_files) if source_files is not None else 0,
        "fitq_stats_verified": stats_verified,
        "config_json_verified": config_verified,
    }

    return {
        "schema_version": "weight-xray-fitq-audit/v0.1",
        "tool_version": __version__,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "status": "ok",
        "source": source_label,
        "target": str(target),
        "file_path": file_path_str,
        "folder_path": str(folder) if folder is not None else None,
        "format": "fitq",
        "io_stats": {
            "source": source_label,
            "bytes_read": int(total_bytes_read),
            "header_and_stats_bytes": int(header_and_stats_bytes),
            "scale_sample_bytes": int(scale_health.get("bytes_read", 0)),
            "under_2mb_budget": bool(header_and_stats_bytes < FITQ_BOUNDED_HEADER_BUDGET_BYTES),
        },
        "dead_neurons": {
            "measurable": False,
            "value": NOT_MEASURABLE,
            "reason": (
                "Dead neurons are not measurable from FITQ packed trellis streams or row scales; "
                "scan source BF16/F16/F32 weights instead."
            ),
        },
        "header": {
            "format": header["format"],
            "container_version": parsed["container_version"],
            "header_version": header["version"],
            "snapshot": meta.get("snapshot"),
            "header_bytes": parsed["header_bytes"],
            "header_json_bytes": parsed["header_json_bytes"],
            "header_pad_bytes": parsed["header_pad_bytes"],
            "weights_sha256": meta["weights_sha256"],
            "signature": meta["signature"],
            "names": meta["names"],
            "payload_verified": parsed["payload_verified"],
            "unknown_records": parsed["unknown_records"],
        },
        "summary": {
            "tensor_count": len(tensor_rows),
            "layer_count": sum(1 for row in layer_table if row["layer"] >= 0),
            "total_elements": total_elements,
            "total_weight_elements": total_weight_elements,
            "file_bytes": file_bytes,
            "file_gib": round(file_bytes / gib, 6),
            "overall_bpw": round(overall_bpw_all_file, 4),
            "packed_only_bpw": round(packed_only_bpw, 4) if packed_only_bpw is not None else None,
            "packed_elements": packed_elems_total,
            "packed_bytes": packed_bytes_total,
            "replicated_bytes": replicated_total_bytes,
            "sharded_bytes": sharded_weight_bytes,
        },
        "bit_budget": {
            "overall_bpw": round(overall_bpw_all_file, 4),
            "packed_only_bpw": round(packed_only_bpw, 4) if packed_only_bpw is not None else None,
            "by_code": bit_budget_by_code,
            "by_role": bit_budget_by_role,
            "overhead": {
                "header_bytes": header_total_bytes,
                "gap_bytes": gap_bytes,
                "scale_bytes": part_scale_bytes,
                "signs_bytes": part_signs_bytes,
                "data_and_streams_bytes": part_streams_or_data_bytes,
                "overhead_total_bytes": header_total_bytes + gap_bytes + part_scale_bytes + part_signs_bytes,
                "overhead_share_pct": round(
                    ((header_total_bytes + gap_bytes + part_scale_bytes + part_signs_bytes) / max(1, file_bytes)) * 100.0,
                    3,
                ),
            },
        },
        "size_breakdown": {
            "file_bytes": file_bytes,
            "file_gib": round(file_bytes / gib, 6),
            "header_bytes": header_total_bytes,
            "payload_bytes": int(parsed["payload_bytes"]),
            "gap_bytes": gap_bytes,
            "tensor_parts_bytes": total_tensor_bytes,
            "by_kind": size_by_kind,
            "by_role": size_by_role,
            "tp2_replication": {
                "replicated_total_bytes": replicated_total_bytes,
                "replicated_total_gib": round(replicated_total_bytes / gib, 6),
                "sharded_total_bytes": sharded_weight_bytes,
                "sharded_total_gib": round(sharded_weight_bytes / gib, 6),
                "replicated_buckets_bytes": replicated_breakdown,
            },
        },
        "layer_table": layer_table,
        "tensor_table": tensor_rows,
        "kurtosis": kurt_info,
        "worst_errors": kurt_info["worst_errors"],
        "scale_health": scale_health,
        "metadata": provenance_meta,
        "vram_fit": vram_fit,
        "spark_2x_uma": spark_2x,
    }


def render_fitq_markdown(report: dict[str, Any]) -> str:
    """Render deterministic Markdown report for native FITQ audit (ASCII-clean)."""
    hdr = report["header"]
    summ = report["summary"]
    bb = report["bit_budget"]
    sb = report["size_breakdown"]
    kurt = report["kurtosis"]
    md_meta = report["metadata"]
    spark = report.get("spark_2x_uma") or {}

    lines = [
        f"# weight-xray FITQ Audit: {report['target']}",
        "",
        f"- **Format:** `FITQ` container v{hdr['container_version']} (header v{hdr['header_version']}, snapshot `{hdr.get('snapshot')}`)",
        f"- **File:** `{report['file_path']}` ({summ['file_bytes']:,} bytes / {summ['file_gib']:.4f} GiB)",
        f"- **Integrity:** `signature` verified, `weights_sha256={hdr['weights_sha256'][:16]}...`, payload_verified=`{hdr['payload_verified']}`",
        f"- **Tensors / Layers:** {summ['tensor_count']} tensors across {summ['layer_count']} decoder layers",
        f"- **Bit Budget:** overall `{summ['overall_bpw']:.4f} bpw`"
        + (
            f" | packed-only `{summ['packed_only_bpw']:.4f} bpw`"
            if summ.get("packed_only_bpw") is not None
            else ""
        ),
        f"- **Model Type:** `{md_meta.get('model_type') or 'unknown'}` | **Partial:** `{md_meta.get('partial')}`",
        "",
        "## Bit Budget by Code / Storage Type",
        "",
        "| Code / Kind | Tensors | Elements | Stored Bytes | Share % | Eff. BPW |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for row in bb["by_code"]:
        lines.append(
            f"| `{row['code']}` | {row['tensor_count']} | {row['elements']:,} | "
            f"{row['stored_bytes']:,} | {row['share_pct']:.2f}% | {row['effective_bpw']:.4f} |"
        )
    ov = bb["overhead"]
    lines.extend(
        [
            "",
            "## Size Breakdown",
            "",
            f"- **Data / Streams:** {ov['data_and_streams_bytes']:,} bytes",
            f"- **Row Scales (`s_row`/`scale`):** {ov['scale_bytes']:,} bytes",
            f"- **Sign Vectors (`signs`/`out_signs`):** {ov['signs_bytes']:,} bytes",
            f"- **Header + Alignment Gaps:** {ov['header_bytes']:,} + {ov['gap_bytes']:,} bytes "
            f"(total overhead {ov['overhead_share_pct']:.2f}%)",
            "",
            "| Role | Bytes | GiB | Share % | Eff. BPW |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    for rname, rinfo in sb["by_role"].items():
        lines.append(
            f"| `{rname}` | {rinfo['bytes']:,} | {rinfo['gib']:.4f} | {rinfo['share_pct']:.2f}% | {rinfo.get('effective_bpw', 0.0):.4f} |"
        )

    lines.extend(
        [
            "",
            "## Per-Layer BPW Table",
            "",
            "| Layer | Tensors | Weight Elements | Stored Bytes | Eff. BPW | Codes |",
            "|---|---:|---:|---:|---:|---|",
        ]
    )
    for lr in report["layer_table"]:
        codes_s = ", ".join(f"{k}:{v}" for k, v in lr["codes"].items())
        lines.append(
            f"| `{lr['label']}` | {lr['tensor_count']} | {lr['weight_elements']:,} | "
            f"{lr['stored_bytes']:,} | {lr['effective_bpw']:.4f} | {codes_s} |"
        )

    lines.extend(["", "## Kurtosis & Converter Metadata", ""])
    if kurt.get("kurtosis_present") and kurt.get("kurtosis_summary"):
        ks = kurt["kurtosis_summary"]
        lines.append(
            f"- **Kurtosis:** present ({ks['count']} tensors from {', '.join(kurt['sources'])}); "
            f"min={ks['min']:.4f}, median={ks['median']:.4f}, max={ks['max']:.4f}"
        )
        for item in ks.get("top_tensors", [])[:5]:
            lines.append(f"  - `{item['tensor']}`: kurtosis={item['kurtosis']:.4f}")
    else:
        lines.append("- **Kurtosis:** not present in header or sidecar `fitq_stats.json`.")

    we = report.get("worst_errors") or {}
    if we.get("errors_present") and we.get("top_tensors"):
        lines.append(f"- **Worst Quantization Errors (`{we.get('metric')}`):**")
        for item in we["top_tensors"][:5]:
            lines.append(f"  - `{item['tensor']}`: {item['metric']}={item['value']}")
    else:
        lines.append("- **Worst Quantization Errors:** not present in header or sidecar `fitq_stats.json`.")

    sh = report.get("scale_health") or {}
    if sh:
        lines.append(f"- **Scale Health (`s_row`/`scale`):** `{sh.get('status')}` - {sh.get('reason')}")
    dn = report.get("dead_neurons") or {}
    if dn:
        lines.append(f"- **Dead Neurons:** `{dn.get('value')}` ({dn.get('reason')})")

    if spark and spark.get("nodes"):
        lines.extend(
            [
                "",
                "## 2x DGX Spark (2x 128 GB UMA, TP=2) Per-Node Fit",
                "",
                f"- **Cluster Fit (128K FP8 KV):** `{'YES' if spark.get('fits_128k_fp8') else 'NO'}` | "
                f"**Bottleneck:** `{spark.get('bottleneck_node')}` | "
                f"**Asymmetric:** `{spark.get('asymmetric')}`",
                "",
                "| Node | UMA Cap | Replicated Wt | Sharded Wt | Total Wt | 128K FP8 KV | Overhead | 128K FP8 Fit | Headroom |",
                "|---|---:|---:|---:|---:|---:|---:|---|---:|",
            ]
        )
        for nd in spark["nodes"]:
            kv128 = ((nd.get("kv_cache_gib") or {}).get("fp8") or {}).get("128k")
            kv_s = f"{kv128:.2f} GiB" if kv128 is not None else "n/a"
            hr = nd.get("headroom_128k_fp8_gib")
            hr_s = f"{hr:+.2f} GiB" if hr is not None else "n/a"
            fit_s = "YES" if nd.get("fits_128k_fp8") else ("n/a" if nd.get("fits_128k_fp8") is None else "NO")
            lines.append(
                f"| `{nd['node_id']}` | {nd['uma_capacity_gb']:.0f} GB | {nd['replicated_weights_gib']:.2f} GiB | "
                f"{nd['sharded_weights_gib']:.2f} GiB | {nd['total_weights_gib']:.2f} GiB | {kv_s} | "
                f"{nd['overhead_gib']:.2f} GiB | {fit_s} | {hr_s} |"
            )

    return "\n".join(lines) + "\n"


def format_fitq_terminal(report: dict[str, Any], out_dir: Path | None = None) -> str:
    """Crisp plain-text terminal summary for `weight-xray fitq`."""
    hdr = report["header"]
    summ = report["summary"]
    kurt = report["kurtosis"]
    lines = [
        f"weight-xray fitq [OK] {report['target']}",
        f"  container: FITQ v{hdr['container_version']} (snapshot={hdr.get('snapshot')}, "
        f"payload_verified={hdr['payload_verified']})",
        f"  size:      {summ['file_bytes']:,} bytes ({summ['file_gib']:.4f} GiB) | "
        f"tensors={summ['tensor_count']} | layers={summ['layer_count']}",
        f"  bpw:       overall={summ['overall_bpw']:.4f}"
        + (
            f" | packed_only={summ['packed_only_bpw']:.4f}"
            if summ.get("packed_only_bpw") is not None
            else ""
        ),
        f"  kurtosis:  {'present (' + str(kurt['kurtosis_summary']['count']) + ' tensors, max=' + str(kurt['kurtosis_summary']['max']) + ')' if kurt.get('kurtosis_present') else 'absent'}",
    ]
    spark = report.get("spark_2x_uma") or {}
    if spark.get("nodes"):
        n0, n1 = spark["nodes"][0], spark["nodes"][1]
        lines.append(
            f"  2x spark:  fits_128k_fp8={spark.get('fits_128k_fp8')} "
            f"(spark-0 wt={n0['total_weights_gib']:.2f} GiB, spark-1 wt={n1['total_weights_gib']:.2f} GiB, "
            f"bottleneck={spark.get('bottleneck_node')})"
        )
    if out_dir is not None:
        lines.append(f"  saved:     {out_dir / 'FITQ_REPORT.md'}, {out_dir / 'fitq_summary.json'}")
    return "\n".join(lines)
