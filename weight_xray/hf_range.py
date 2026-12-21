"""
Zero-download Hugging Face HTTP Range streaming client.

Uses only Python stdlib urllib.request + concurrent.futures.
- Never saves model shards to disk.
- Enforces an explicit byte cap (--max-gb) via thread-safe ByteTracker.
- Automatically reads HF_TOKEN env var or ~/.cache/huggingface/token without ever logging it.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os
from pathlib import Path
import struct
import threading
import time
from typing import Any
import urllib.error
import urllib.request

from . import __version__


def _read_hf_token() -> str:
    """Read HF token from env or standard cache file without ever logging it."""
    tok = os.environ.get("HF_TOKEN") or ""
    if tok:
        return tok.strip()
    tok_path = Path(os.path.expanduser("~/.cache/huggingface/token"))
    try:
        if tok_path.is_file():
            return tok_path.read_text(encoding="utf-8").strip()
    except OSError:
        pass
    return ""


def _base_headers() -> dict[str, str]:
    headers = {"User-Agent": f"weight-xray/{__version__}"}
    tok = _read_hf_token()
    if tok:
        headers["Authorization"] = f"Bearer {tok}"
    return headers


class ByteTracker:
    """Thread-safe network byte budget tracker."""

    def __init__(self, cap_bytes: int) -> None:
        self.cap = int(cap_bytes)
        self._bytes = 0
        self._lock = threading.Lock()

    def add(self, n: int) -> int:
        with self._lock:
            self._bytes += int(n)
            return self._bytes

    def get(self) -> int:
        with self._lock:
            return self._bytes

    def remaining(self) -> int:
        with self._lock:
            return max(0, self.cap - self._bytes)

    def can_fit(self, n: int) -> bool:
        with self._lock:
            return (self._bytes + int(n)) <= self.cap


class HFRangeClient:
    """Minimal HTTP Range client for Hugging Face model repositories."""

    def __init__(
        self,
        repo_id: str,
        revision: str = "main",
        cap_bytes: int = int(2.0 * 1024 ** 3),
        workers: int = 8,
        timeout: int = 60,
        retries: int = 4,
    ) -> None:
        self.repo_id = repo_id.strip()
        self.revision = revision
        self.tracker = ByteTracker(cap_bytes)
        self.workers = max(1, int(workers))
        self.timeout = timeout
        self.retries = retries
        self._headers = _base_headers()
        self._hdr_cache: dict[str, tuple[int, dict[str, Any]]] = {}
        self._hdr_lock = threading.Lock()

    def url(self, filename: str) -> str:
        return f"https://huggingface.co/{self.repo_id}/resolve/{self.revision}/{filename}"

    def http_get(self, url: str, start: int | None = None, end: int | None = None) -> bytes:
        headers = dict(self._headers)
        if start is not None and end is not None:
            headers["Range"] = f"bytes={start}-{end}"
        last_exc: Exception | None = None
        for attempt in range(self.retries):
            try:
                req = urllib.request.Request(url, headers=headers)
                with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                    data = resp.read()
                if start is not None and end is not None:
                    expected = end - start + 1
                    if len(data) != expected:
                        raise RuntimeError(
                            f"Short HTTP range read: got {len(data)} bytes, expected {expected}"
                        )
                self.tracker.add(len(data))
                return data
            except urllib.error.HTTPError as exc:
                if exc.code in (401, 403, 404):
                    raise
                last_exc = exc
            except Exception as exc:
                last_exc = exc
            if attempt < self.retries - 1:
                time.sleep(1.2 * (attempt + 1))
        assert last_exc is not None
        raise last_exc

    def fetch_json_optional(self, filename: str) -> dict[str, Any] | None:
        try:
            raw = self.http_get(self.url(filename))
            return json.loads(raw.decode("utf-8"))
        except urllib.error.HTTPError as exc:
            if exc.code == 404:
                return None
            raise

    def fetch_index(self) -> tuple[dict[str, str], dict[str, Any]]:
        """
        Fetch config.json (or params.json) and weight_map from:
          1. model.safetensors.index.json
          2. consolidated.safetensors.index.json
          3. single model.safetensors header
        """
        cfg = self.fetch_json_optional("config.json")
        if cfg is None:
            cfg = self.fetch_json_optional("params.json") or {}

        for idx_name in ("model.safetensors.index.json", "consolidated.safetensors.index.json"):
            idx = self.fetch_json_optional(idx_name)
            if idx and "weight_map" in idx:
                return idx["weight_map"], cfg

        # Single-shard fallback
        _, meta = self.fetch_shard_header("model.safetensors")
        wm = {k: "model.safetensors" for k in meta if k != "__metadata__"}
        return wm, cfg

    def fetch_shard_header(self, shard: str) -> tuple[int, dict[str, Any]]:
        with self._hdr_lock:
            if shard in self._hdr_cache:
                return self._hdr_cache[shard]
        u = self.url(shard)
        b0 = self.http_get(u, 0, 7)
        hdr_len = struct.unpack("<Q", b0)[0]
        hb = self.http_get(u, 8, 8 + hdr_len - 1)
        val = (8 + hdr_len, json.loads(hb.decode("utf-8")))
        with self._hdr_lock:
            self._hdr_cache[shard] = val
        return val

    def ensure_headers(self, shards: list[str]) -> dict[str, tuple[int, dict[str, Any]]]:
        with self._hdr_lock:
            missing = [s for s in sorted(set(shards)) if s not in self._hdr_cache]
        if missing:
            with ThreadPoolExecutor(max_workers=self.workers) as ex:
                futs = {ex.submit(self.fetch_shard_header, sh): sh for sh in missing}
                for fut in as_completed(futs):
                    fut.result()
        with self._hdr_lock:
            return dict(self._hdr_cache)

    def fetch_tensor_raw(self, shard: str, info: dict[str, Any]) -> bytes:
        ds, _ = self.fetch_shard_header(shard)
        s0, s1 = info["data_offsets"]
        return self.http_get(self.url(shard), ds + s0, ds + s1 - 1)

    def fetch_tensor_slice_raw(self, shard: str, info: dict[str, Any], rel_start: int, rel_end: int) -> bytes:
        """Fetch a sub-range within a tensor (used for fused 3D expert tensors)."""
        ds, _ = self.fetch_shard_header(shard)
        s0, _ = info["data_offsets"]
        return self.http_get(self.url(shard), ds + s0 + rel_start, ds + s0 + rel_end - 1)
