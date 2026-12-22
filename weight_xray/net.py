"""URL opener used for every Hugging Face request (stdlib only)."""

from __future__ import annotations

import http.client
import socket
import urllib.parse
import urllib.request

# Limit per address for the TCP connect only; reads keep the request timeout.
CONNECT_TIMEOUT_SEC = 5.0
_prefer_ipv4 = False


def _connect_order(infos: list, prefer_ipv4: bool) -> list:
    """Try at most one IPv6 address before the IPv4 ones."""
    v4 = [i for i in infos if i[0] == socket.AF_INET]
    other = [i for i in infos if i[0] != socket.AF_INET]
    if not v4 or not other:
        return list(infos)
    if prefer_ipv4 or infos[0][0] == socket.AF_INET:
        return v4 + other
    return other[:1] + v4 + other[1:]


def _connect(address, timeout=socket._GLOBAL_DEFAULT_TIMEOUT, source_address=None):
    """Like socket.create_connection, but a silent IPv6 route cannot stall the scan."""
    global _prefer_ipv4
    if timeout is socket._GLOBAL_DEFAULT_TIMEOUT:
        timeout = socket.getdefaulttimeout()
    limit = CONNECT_TIMEOUT_SEC if timeout is None else min(CONNECT_TIMEOUT_SEC, timeout)
    host, port = address
    error: OSError | None = None
    ipv6_failed = False
    for family, kind, proto, _, sockaddr in _connect_order(
        socket.getaddrinfo(host, port, 0, socket.SOCK_STREAM), _prefer_ipv4
    ):
        sock = None
        try:
            sock = socket.socket(family, kind, proto)
            sock.settimeout(limit)
            if source_address:
                sock.bind(source_address)
            sock.connect(sockaddr)
            sock.settimeout(timeout)
            if ipv6_failed and family == socket.AF_INET:
                _prefer_ipv4 = True
            return sock
        except OSError as exc:
            error = exc
            ipv6_failed = ipv6_failed or family == socket.AF_INET6
            if sock is not None:
                sock.close()
    raise error or OSError(f"getaddrinfo returns an empty list for {host}")


class _HTTPConnection(http.client.HTTPConnection):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._create_connection = _connect


class _HTTPSConnection(http.client.HTTPSConnection):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._create_connection = _connect


class _HTTPHandler(urllib.request.HTTPHandler):
    def http_open(self, req):
        return self.do_open(_HTTPConnection, req)


class _HTTPSHandler(urllib.request.HTTPSHandler):
    def https_open(self, req):
        return self.do_open(_HTTPSConnection, req, context=self._context)


def _origin(url: str) -> tuple[str, str, int]:
    parts = urllib.parse.urlsplit(url)
    scheme = parts.scheme.lower()
    default_port = 443 if scheme == "https" else (80 if scheme == "http" else 0)
    return scheme, (parts.hostname or "").lower(), parts.port or default_port


class _SafeRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Strip credentials when a redirect leaves the original origin."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):  # type: ignore[no-untyped-def]
        new_req = super().redirect_request(req, fp, code, msg, headers, newurl)
        if new_req is None:
            return None
        try:
            same_origin = _origin(req.full_url) == _origin(new_req.full_url)
        except ValueError:
            same_origin = False
        if not same_origin:
            drop = {"authorization", "proxy-authorization", "cookie"}
            new_req.headers = {
                k: v for k, v in new_req.headers.items() if k.lower() not in drop
            }
            new_req.unredirected_hdrs = {
                k: v for k, v in new_req.unredirected_hdrs.items() if k.lower() not in drop
            }
        return new_req


_OPENER = urllib.request.build_opener(_SafeRedirectHandler, _HTTPHandler, _HTTPSHandler)


def open_url(req: urllib.request.Request, timeout: float):
    return _OPENER.open(req, timeout=timeout)
