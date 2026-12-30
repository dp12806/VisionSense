"""Read individual members of a remote ZIP archive using HTTP range requests.

The INCLUDE dataset is distributed as ~1-2 GB zip parts.  A ZIP file stores its
directory at the *end* of the file, so a seekable HTTP file object lets
:mod:`zipfile` list the archive and extract single members while downloading
only the bytes it needs.  This avoids pulling tens of gigabytes when only a
small, configurable vocabulary is wanted.

Only the standard library is used.
"""

from __future__ import annotations

import io
import time
import urllib.error
import urllib.request
import zipfile
from typing import Optional


class HttpRangeFile(io.RawIOBase):
    """A read-only, seekable file-like object backed by HTTP range requests.

    Args:
        url: URL of a server that supports ``Range`` requests.
        block_size: Read-ahead granularity in bytes; small sequential reads
            are served from a cached block.
        retries: Attempts per range request before giving up.
        timeout: Socket timeout in seconds.
    """

    def __init__(
        self,
        url: str,
        block_size: int = 1 << 20,
        retries: int = 6,
        timeout: float = 60.0,
    ) -> None:
        super().__init__()
        self._url = url
        self._block = block_size
        self._retries = retries
        self._timeout = timeout
        self._pos = 0
        self._cache_start = 0
        self._cache = b""
        self.bytes_downloaded = 0
        self._size = self._probe_size()

    # -- io.RawIOBase interface -------------------------------------------------
    def _probe_size(self) -> int:
        req = urllib.request.Request(self._url, headers={"Range": "bytes=0-0"})
        with urllib.request.urlopen(req, timeout=self._timeout) as resp:  # noqa: S310
            content_range = resp.headers.get("Content-Range", "")
            if "/" not in content_range:
                raise OSError(f"Server does not support range requests: {self._url}")
            return int(content_range.rsplit("/", 1)[1])

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self._pos

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        if whence == io.SEEK_SET:
            self._pos = offset
        elif whence == io.SEEK_CUR:
            self._pos += offset
        elif whence == io.SEEK_END:
            self._pos = self._size + offset
        self._pos = max(0, min(self._pos, self._size))
        return self._pos

    def _fetch(self, start: int, length: int) -> bytes:
        end = min(start + length, self._size) - 1
        last_exc: Optional[Exception] = None
        for attempt in range(self._retries):
            try:
                req = urllib.request.Request(
                    self._url, headers={"Range": f"bytes={start}-{end}"}
                )
                with urllib.request.urlopen(req, timeout=self._timeout) as resp:  # noqa: S310
                    data = resp.read()
                self.bytes_downloaded += len(data)
                return data
            except (urllib.error.URLError, OSError, TimeoutError) as exc:
                last_exc = exc
                time.sleep(min(2 ** attempt, 20))
        raise OSError(f"Range request failed after {self._retries} tries: {last_exc}")

    def readinto(self, buffer: bytearray) -> int:  # type: ignore[override]
        want = len(buffer)
        if want == 0 or self._pos >= self._size:
            return 0
        in_cache = (
            self._cache_start <= self._pos < self._cache_start + len(self._cache)
        )
        if not in_cache or self._pos + want > self._cache_start + len(self._cache):
            fetch_len = max(want, self._block)
            self._cache = self._fetch(self._pos, fetch_len)
            self._cache_start = self._pos
        offset = self._pos - self._cache_start
        chunk = self._cache[offset : offset + want]
        buffer[: len(chunk)] = chunk
        self._pos += len(chunk)
        return len(chunk)


def open_remote_zip(url: str) -> zipfile.ZipFile:
    """Open a remote zip archive for random access (nothing is stored on disk)."""
    return zipfile.ZipFile(io.BufferedReader(HttpRangeFile(url), buffer_size=1 << 20))
