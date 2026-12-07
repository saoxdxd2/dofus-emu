"""Small HTTP parsing guards shared by the local JSON services."""

from __future__ import annotations

import threading
from socketserver import ThreadingMixIn
import urllib.parse
from typing import Any


_SINGLETON_HEADERS = ("Host", "Origin", "Authorization", "Content-Type")
_ALLOWED_ORIGIN_HOSTS = {
    "dofus.local", "dofus.localhost", "127.0.0.1", "localhost", "::1",
}


class BoundedThreadingMixIn(ThreadingMixIn):
    """Bound handler threads and reject overload without blocking acceptance."""

    daemon_threads = True
    # Keep the worst-case handler count below the 160 stalled bodies that
    # previously grew the service from 6 threads to 166.
    max_concurrent_requests = 128

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        self._request_slots = threading.BoundedSemaphore(self.max_concurrent_requests)
        super().__init__(*args, **kwargs)

    def process_request(self, request: Any, client_address: Any) -> None:
        # This runs on the accept loop. Waiting here when all slots are occupied
        # prevents it from accepting later requests even after the backlog fills.
        if not self._request_slots.acquire(blocking=False):
            try:
                request.settimeout(0.1)
                request.sendall(
                    b"HTTP/1.1 503 Service Unavailable\r\n"
                    b"Connection: close\r\nRetry-After: 1\r\n"
                    b"Content-Length: 0\r\n\r\n")
            except OSError:
                pass
            self.shutdown_request(request)
            return
        try:
            super().process_request(request, client_address)
        except BaseException:
            self._request_slots.release()
            raise

    def process_request_thread(self, request: Any, client_address: Any) -> None:
        try:
            super().process_request_thread(request, client_address)
        finally:
            self._request_slots.release()


def security_headers_unambiguous(headers: Any) -> bool:
    """Reject duplicate headers whose interpretation affects auth or routing."""
    return all(len(headers.get_all(name, []) or []) <= 1
               for name in _SINGLETON_HEADERS)


def origin_allowed(origin: str) -> bool:
    """Allow only a bare HTTP(S) origin on the known local application hosts."""
    if not origin:
        return True
    raw = origin.strip()
    try:
        parsed = urllib.parse.urlsplit(raw)
        port = parsed.port
    except ValueError:
        return False
    return (parsed.scheme.lower() in ("http", "https")
            and (parsed.hostname or "").lower() in _ALLOWED_ORIGIN_HOSTS
            and parsed.username is None and parsed.password is None
            and not parsed.path and not parsed.query and not parsed.fragment
            and (port is None or port > 0)
            and not any(ch.isspace() or ord(ch) < 32 for ch in raw))


def host_allowed(host: str, port: int) -> bool:
    """Require the request Host to name this loopback listener exactly."""
    value = (host or "").strip().lower()
    return value in {"127.0.0.1:%d" % port, "localhost:%d" % port,
                     "[::1]:%d" % port}


def bodyless_request(headers: Any) -> bool:
    """Whether a request has no transfer encoding and no non-empty body."""
    if headers.get_all("Transfer-Encoding", []):
        return False
    lengths = headers.get_all("Content-Length", []) or []
    if not lengths:
        return True
    if len(lengths) != 1:
        return False
    raw = lengths[0].strip()
    if not raw or any(char < "0" or char > "9" for char in raw):
        return False
    return not raw.lstrip("0")


def content_length(headers: Any, maximum: int) -> int:
    """Parse one bounded Content-Length, rejecting transfer-encoding ambiguity."""
    if headers.get_all("Transfer-Encoding", []):
        raise ValueError("transfer_encoding_not_supported")
    lengths = headers.get_all("Content-Length", []) or []
    if len(lengths) != 1:
        raise ValueError("invalid_content_length")
    raw = lengths[0].strip()
    if not raw or any(char < "0" or char > "9" for char in raw):
        raise ValueError("invalid_content_length")
    significant = raw.lstrip("0") or "0"
    if len(significant) > len(str(maximum)):
        raise OverflowError("body_too_large")
    length = int(significant)
    if length > maximum:
        raise OverflowError("body_too_large")
    return length
