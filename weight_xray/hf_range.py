"""
Zero-download Hugging Face HTTP Range streaming client.

Uses only Python stdlib urllib.request + concurrent.futures.
- Never saves model shards to disk.
- Enforces an explicit byte cap (--max-gb) via thread-safe ByteTracker.
- Automatically reads HF_TOKEN env var or ~/.cache/huggingface/token without ever logging it.
- Exponential backoff with jitter on HTTP 429 (honoring Retry-After) and 5xx errors.
- Clean GatedRepoError / RepoNotFoundError handling with actionable hints.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import math
import os
from pathlib import Path
import random
import struct
import threading
import time
from typing import Any
import urllib.error
import urllib.request
from urllib.parse import urlsplit

from . import __version__

MAX_SAFETENSORS_HEADER_BYTES = 256 * 1024 * 1024
MAX_HTTP_GET_BYTES = 64 * 1024 * 1024


class BudgetExceededError(RuntimeError):
    """Raised when a request would exceed the configured --max-gb byte budget."""

    def __init__(self, cap_bytes: int, requested: int | None = None) -> None:
        self.cap_bytes = int(cap_bytes)
        self.requested = int(requested) if requested is not None else None
        detail = (
            f" (requested {self.requested} bytes)" if self.requested is not None else ""
        )
        super().__init__(
            f"Network byte budget exceeded: cap={self.cap_bytes} bytes{detail}. "
            "Increase --max-gb or use a local model directory."
        )


def gb_to_cap_bytes(max_gb: float) -> int:
    """Validate --max-gb and convert it to a strict byte cap."""
    try:
        val = float(max_gb)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"--max-gb must be a positive finite number, got {max_gb!r}") from exc
    if not math.isfinite(val) or val <= 0:
        raise ValueError(f"--max-gb must be a positive finite number, got {max_gb!r}")
    cap = int(val * (1024 ** 3))
    if cap <= 0:
        raise ValueError(f"--max-gb is too small: {max_gb!r}")
    return cap


class _SafeRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Strip credentials when a redirect leaves the original origin."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):  # type: ignore[no-untyped-def]
        new_req = super().redirect_request(req, fp, code, msg, headers, newurl)
        if new_req is None:
            return None
        old = urlsplit(req.full_url)
        dest = urlsplit(new_req.full_url)
        if (old.scheme.lower(), old.netloc.lower()) != (dest.scheme.lower(), dest.netloc.lower()):
            drop = {"authorization", "proxy-authorization", "cookie"}
            new_req.headers = {
                k: v for k, v in new_req.headers.items() if k.lower() not in drop
            }
            new_req.unredirected_hdrs = {
                k: v for k, v in new_req.unredirected_hdrs.items() if k.lower() not in drop
            }
        return new_req


class GatedRepoError(RuntimeError):
    """Raised when a Hugging Face repo is gated or requires authentication (401/403)."""

    def __init__(self, repo_id: str, status_code: int, message: str = "") -> None:
        self.repo_id = repo_id
        self.status_code = status_code
        self.hint = (
            f"Repository '{repo_id}' returned HTTP {status_code} (gated or private). "
            "Request access on Hugging Face and set HF_TOKEN, or record status as 'gated'."
        )
        super().__init__(message or self.hint)


class RepoNotFoundError(FileNotFoundError):
    """Raised when a Hugging Face repo or file does not exist (404)."""

    def __init__(self, repo_id: str, message: str = "") -> None:
        self.repo_id = repo_id
        self.hint = (
            f"Repository or file for '{repo_id}' was not found (HTTP 404). "
            "Check the exact org/repo spelling on Hugging Face."
        )
        super().__init__(message or self.hint)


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


def has_hf_token() -> bool:
    """Return True if an HF token is configured (never exposes the token value)."""
    return bool(_read_hf_token())


def _base_headers() -> dict[str, str]:
    headers = {"User-Agent": f"weight-xray/{__version__}"}
    tok = _read_hf_token()
    if tok:
        headers["Authorization"] = f"Bearer {tok}"
    return headers


class ByteTracker:
    """Thread-safe network byte budget tracker with strict reservations."""

    def __init__(self, cap_bytes: int) -> None:
        self.cap = int(cap_bytes)
        self._bytes = 0
        self._reserved = 0
        self._lock = threading.Lock()

    def add(self, n: int) -> int:
        with self._lock:
            self._bytes += int(n)
            return self._bytes

    def add_checked(self, n: int) -> bool:
        """Atomically add n bytes only if the strict cap is not exceeded."""
        with self._lock:
            n = int(n)
            if n < 0 or (self._bytes + n) > self.cap:
                return False
            self._bytes += n
            return True

    def get(self) -> int:
        with self._lock:
            return self._bytes

    def remaining(self) -> int:
        with self._lock:
            return max(0, self.cap - self._bytes)

    def available_for_unreserved(self) -> int:
        with self._lock:
            return max(0, self.cap - self._bytes - self._reserved)

    def can_fit(self, n: int) -> bool:
        with self._lock:
            return (self._bytes + self._reserved + int(n)) <= self.cap

    def reserve(self, n: int) -> bool:
        """Atomically reserve n bytes; never lets an in-flight request exceed cap."""
        with self._lock:
            n = int(n)
            if n < 0:
                return False
            if (self._bytes + self._reserved + n) <= self.cap:
                self._reserved += n
                return True
            return False

    def release(self, n: int) -> None:
        with self._lock:
            self._reserved = max(0, self._reserved - int(n))

    def commit(self, reserved: int, actual: int) -> None:
        """Convert a finished reservation into counted bytes."""
        with self._lock:
            self._reserved = max(0, self._reserved - int(reserved))
            self._bytes += int(actual)


class HFRangeClient:
    """Minimal HTTP Range client for Hugging Face model repositories."""

    def __init__(
        self,
        repo_id: str,
        revision: str = "main",
        cap_bytes: int = int(2.0 * 1024 ** 3),
        workers: int = 8,
        timeout: int = 60,
        retries: int = 5,
    ) -> None:
        self.repo_id = repo_id.strip()
        self.revision = revision
        self.tracker = ByteTracker(cap_bytes)
        self.workers = max(1, int(workers))
        self.timeout = timeout
        self.retries = max(1, int(retries))
        self._headers = _base_headers()
        self._hdr_cache: dict[str, tuple[int, dict[str, Any]]] = {}
        self._hdr_lock = threading.Lock()
        self._file_list_cache: list[str] | None = None
        self._file_sizes_cache: list[tuple[str, int]] | None = None
        self._opener = urllib.request.build_opener(_SafeRedirectHandler())

    def url(self, filename: str) -> str:
        return f"https://huggingface.co/{self.repo_id}/resolve/{self.revision}/{filename}"

    def _retry_delay(self, attempt: int, retry_after: str | None = None) -> float:
        if retry_after:
            try:
                val = float(retry_after.strip())
                if 0 < val <= 60.0:
                    return val + random.uniform(0.05, 0.35)
            except ValueError:
                pass
        base = min(30.0, 1.0 * (2 ** attempt))
        return base + random.uniform(0.1, 0.6)

    def http_get(
        self,
        url: str,
        start: int | None = None,
        end: int | None = None,
        max_bytes: int = MAX_HTTP_GET_BYTES,
        reserved: bool = False,
    ) -> bytes:
        """GET bytes under the strict byte budget.

        `reserved=True` means the caller already holds a ByteTracker reservation
        covering this request (e.g. a Phase-1 scanner reservation); otherwise
        this method atomically reserves the request size itself.
        """
        headers = dict(self._headers)
        expected: int | None = None
        if start is not None and end is not None:
            headers["Range"] = f"bytes={start}-{end}"
            expected = end - start + 1
            if expected <= 0:
                raise ValueError(f"Invalid HTTP Range {start}-{end}")
        last_exc: Exception | None = None
        for attempt in range(self.retries):
            hold = 0
            try:
                if not reserved:
                    if expected is not None:
                        hold = expected
                    else:
                        hold = min(int(max_bytes), self.tracker.available_for_unreserved())
                        if hold <= 0:
                            raise BudgetExceededError(self.tracker.cap, 1)
                    if not self.tracker.reserve(hold):
                        raise BudgetExceededError(self.tracker.cap, hold)
                req = urllib.request.Request(url, headers=headers)
                with self._opener.open(req, timeout=self.timeout) as resp:
                    if expected is not None:
                        data = resp.read(expected + 1)
                    else:
                        if not reserved:
                            content_length = resp.headers.get("Content-Length") if resp.headers else None
                            if content_length is not None:
                                try:
                                    if int(content_length) > hold:
                                        raise BudgetExceededError(
                                            self.tracker.cap, int(content_length)
                                        )
                                except ValueError:
                                    pass
                        data = resp.read(hold + 1)
                if expected is not None:
                    if len(data) != expected:
                        raise RuntimeError(
                            f"Short or oversized HTTP range read: got {len(data)} bytes, expected {expected}"
                        )
                elif len(data) > hold:
                    raise BudgetExceededError(self.tracker.cap, len(data))
                if reserved:
                    if not self.tracker.add_checked(len(data)):
                        raise BudgetExceededError(self.tracker.cap, len(data))
                else:
                    self.tracker.commit(hold, len(data))
                    hold = 0
                return data
            except BudgetExceededError:
                if hold:
                    self.tracker.release(hold)
                raise
            except urllib.error.HTTPError as exc:
                if hold:
                    self.tracker.release(hold)
                if exc.code in (401, 403):
                    raise GatedRepoError(self.repo_id, exc.code) from exc
                if exc.code == 404:
                    raise
                if exc.code == 429 or 500 <= exc.code < 600:
                    last_exc = exc
                    if attempt < self.retries - 1:
                        ra = exc.headers.get("Retry-After") if exc.headers else None
                        time.sleep(self._retry_delay(attempt, ra))
                        continue
                    raise
                raise
            except Exception as exc:
                if hold:
                    self.tracker.release(hold)
                last_exc = exc
                if attempt < self.retries - 1:
                    time.sleep(self._retry_delay(attempt))
                    continue
        assert last_exc is not None
        raise last_exc

    def http_get_range_prefix(
        self, filename: str, start: int, length: int, reserved: bool = False
    ) -> bytes:
        """Fetch up to `length` bytes starting at `start` (tolerates EOF shorter than length)."""
        if length <= 0:
            return b""
        end = start + length - 1
        headers = dict(self._headers)
        headers["Range"] = f"bytes={start}-{end}"
        u = self.url(filename)
        last_exc: Exception | None = None
        for attempt in range(self.retries):
            hold = 0
            try:
                if not reserved:
                    hold = int(length)
                    if not self.tracker.reserve(hold):
                        raise BudgetExceededError(self.tracker.cap, hold)
                req = urllib.request.Request(u, headers=headers)
                with self._opener.open(req, timeout=self.timeout) as resp:
                    data = resp.read(length + 1)
                if len(data) > length:
                    raise RuntimeError(
                        f"Oversized HTTP range prefix read: got >{length} bytes for {filename}"
                    )
                if reserved:
                    if not self.tracker.add_checked(len(data)):
                        raise BudgetExceededError(self.tracker.cap, len(data))
                else:
                    self.tracker.commit(hold, len(data))
                    hold = 0
                return data
            except BudgetExceededError:
                if hold:
                    self.tracker.release(hold)
                raise
            except urllib.error.HTTPError as exc:
                if hold:
                    self.tracker.release(hold)
                if exc.code in (401, 403):
                    raise GatedRepoError(self.repo_id, exc.code) from exc
                if exc.code == 404:
                    raise
                if exc.code == 416:
                    return b""
                if exc.code == 429 or 500 <= exc.code < 600:
                    last_exc = exc
                    if attempt < self.retries - 1:
                        ra = exc.headers.get("Retry-After") if exc.headers else None
                        time.sleep(self._retry_delay(attempt, ra))
                        continue
                    raise
                raise
            except Exception as exc:
                if hold:
                    self.tracker.release(hold)
                last_exc = exc
                if attempt < self.retries - 1:
                    time.sleep(self._retry_delay(attempt))
                    continue
        assert last_exc is not None
        raise last_exc

    def list_repo_files_with_sizes(self, recursive: bool = False) -> list[tuple[str, int]]:
        """List repository files and exact byte sizes via HF API without downloading weights."""
        if self._file_sizes_cache is not None and not recursive:
            return list(self._file_sizes_cache)
        q = "?recursive=true" if recursive else ""
        api_url = f"https://huggingface.co/api/models/{self.repo_id}/tree/{self.revision}{q}"
        try:
            raw = self.http_get(api_url)
            items = json.loads(raw.decode("utf-8"))
            pairs: list[tuple[str, int]] = []
            for it in items:
                if isinstance(it, dict) and it.get("type") == "file" and "path" in it:
                    sz = int(it.get("size") or (it.get("lfs") or {}).get("size") or 0)
                    pairs.append((str(it["path"]), sz))
            if not recursive:
                self._file_sizes_cache = list(pairs)
                self._file_list_cache = [p for p, _ in pairs]
            return pairs
        except urllib.error.HTTPError as exc:
            if exc.code in (401, 403):
                raise GatedRepoError(self.repo_id, exc.code) from exc
            if exc.code == 404:
                raise RepoNotFoundError(self.repo_id) from exc
            raise

    def list_repo_files(self, recursive: bool = False) -> list[str]:
        """List repository files via Hugging Face API without downloading weights."""
        if self._file_list_cache is not None and not recursive:
            return list(self._file_list_cache)
        pairs = self.list_repo_files_with_sizes(recursive=recursive)
        return [p for p, _ in pairs]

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
          4. fallback discovery of .safetensors files via HF API tree listing
        """
        cfg = self.fetch_json_optional("config.json")
        if cfg is None:
            cfg = self.fetch_json_optional("params.json") or {}

        for idx_name in ("model.safetensors.index.json", "consolidated.safetensors.index.json"):
            idx = self.fetch_json_optional(idx_name)
            if idx and "weight_map" in idx:
                return idx["weight_map"], cfg

        # Single-shard fallback
        try:
            _, meta = self.fetch_shard_header("model.safetensors")
            wm = {k: "model.safetensors" for k in meta if k != "__metadata__"}
            return wm, cfg
        except urllib.error.HTTPError as exc:
            if exc.code != 404:
                raise

        # Multi-shard fallback without index.json (e.g. EXL3/FITQ/custom naming)
        files = self.list_repo_files(recursive=False)
        st_files = sorted(f for f in files if f.endswith(".safetensors"))
        if not st_files:
            raise FileNotFoundError(
                f"No .safetensors files or index found in '{self.repo_id}'. "
                f"Top-level files sample: {files[:10]}"
            )
        hdrs = self.ensure_headers(st_files)
        wm: dict[str, str] = {}
        for sh in st_files:
            _, meta = hdrs[sh]
            for k in meta:
                if k != "__metadata__":
                    wm[k] = sh
        return wm, cfg

    def fetch_shard_header(self, shard: str) -> tuple[int, dict[str, Any]]:
        with self._hdr_lock:
            if shard in self._hdr_cache:
                return self._hdr_cache[shard]
        u = self.url(shard)
        b0 = self.http_get(u, 0, 7)
        hdr_len = struct.unpack("<Q", b0)[0]
        if hdr_len > MAX_SAFETENSORS_HEADER_BYTES:
            raise ValueError(
                f"Remote safetensors header too large ({hdr_len} bytes > {MAX_SAFETENSORS_HEADER_BYTES}): {shard}"
            )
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

    def fetch_tensor_raw(self, shard: str, info: dict[str, Any], reserved: bool = False) -> bytes:
        ds, _ = self.fetch_shard_header(shard)
        s0, s1 = info["data_offsets"]
        return self.http_get(self.url(shard), ds + s0, ds + s1 - 1, reserved=reserved)

    def fetch_tensor_slice_raw(
        self,
        shard: str,
        info: dict[str, Any],
        rel_start: int,
        rel_end: int,
        reserved: bool = False,
    ) -> bytes:
        """Fetch a sub-range within a tensor (used for fused 3D expert tensors)."""
        ds, _ = self.fetch_shard_header(shard)
        s0, _ = info["data_offsets"]
        return self.http_get(
            self.url(shard), ds + s0 + rel_start, ds + s0 + rel_end - 1, reserved=reserved
        )
