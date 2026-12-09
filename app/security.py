"""HTTP hardening, pure-ASGI safeguards, and observability middleware.

* Security headers on every response (strict CSP, HSTS, nosniff, ...), plus
  scoped Swagger/ReDoc CSP and ``Cache-Control: no-store`` on API responses.
* A streaming request body size limit (pure ASGI, handles chunked bodies).
* Cross-origin check for browser state-changing API requests.
* A bounded LRU/TTL sliding-window rate limiter for POST endpoints.
* Request context: a request id, Cloud Trace correlation and one structured
  access-log line per request (method, path, status, latency).
"""

from __future__ import annotations

import ipaddress
import json
import logging
import re
import threading
import time
import uuid
from collections import OrderedDict, deque
from urllib.parse import urlsplit

from starlette.datastructures import Headers, MutableHeaders
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from app.logging_config import current_trace

access_logger = logging.getLogger("app.access")

APP_CSP = (
    "default-src 'self'; script-src 'self'; style-src 'self'; img-src 'self' data:; "
    "connect-src 'self'; frame-ancestors 'none'; base-uri 'self'; form-action 'self'"
)
DOCS_CSP = (
    "default-src 'self'; script-src 'self' 'unsafe-inline' https://cdn.jsdelivr.net; "
    "style-src 'self' 'unsafe-inline' https://cdn.jsdelivr.net; "
    "img-src 'self' data: https://fastapi.tiangolo.com; "
    "connect-src 'self'; frame-ancestors 'none'; base-uri 'self'"
)

SECURITY_HEADERS = {
    "X-Content-Type-Options": "nosniff",
    "X-Frame-Options": "DENY",
    "Referrer-Policy": "strict-origin-when-cross-origin",
    "Permissions-Policy": "geolocation=(), microphone=(), camera=()",
    "Strict-Transport-Security": "max-age=31536000; includeSubDomains",
    "Cross-Origin-Opener-Policy": "same-origin",
    "Cross-Origin-Resource-Policy": "same-origin",
    "X-Permitted-Cross-Domain-Policies": "none",
}

DOCS_PATHS = ("/docs", "/redoc", "/openapi.json")
UNSAFE_METHODS = frozenset({"POST", "PUT", "PATCH", "DELETE"})

_TRACE_RE = re.compile(r"^([0-9a-f]{32})")
_REQUEST_ID_RE = re.compile(r"^[A-Za-z0-9-]{8,64}$")


async def _send_json_error(
    send: Send,
    status_code: int,
    detail: str,
    headers: dict[str, str] | None = None,
) -> None:
    """Send a JSON error response directly at the ASGI layer."""
    body = json.dumps({"detail": detail}).encode("utf-8")
    raw_headers: list[tuple[bytes, bytes]] = [
        (b"content-type", b"application/json"),
        (b"content-length", str(len(body)).encode("ascii")),
        *((k.lower().encode("ascii"), v.encode("ascii")) for k, v in SECURITY_HEADERS.items()),
        (b"cache-control", b"no-store"),
    ]
    if headers:
        raw_headers.extend((k.lower().encode("ascii"), v.encode("ascii")) for k, v in headers.items())
    await send({"type": "http.response.start", "status": status_code, "headers": raw_headers})
    await send({"type": "http.response.body", "body": body})


class SecurityHeadersMiddleware:
    """Attach security headers and appropriate cache directives to every HTTP response."""

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        path = scope.get("path", "")

        async def send_with_headers(message: Message) -> None:
            if message["type"] == "http.response.start":
                headers = MutableHeaders(scope=message)
                csp = DOCS_CSP if path.startswith(DOCS_PATHS) else APP_CSP
                headers.setdefault("Content-Security-Policy", csp)
                for name, value in SECURITY_HEADERS.items():
                    headers.setdefault(name, value)
                if path.startswith("/api/"):
                    headers.setdefault("Cache-Control", "no-store")
                elif path.startswith("/static/"):
                    headers.setdefault("Cache-Control", "public, max-age=300")
            await send(message)

        await self.app(scope, receive, send_with_headers)


def _content_length_error(scope: Scope, max_bytes: int) -> tuple[int, str] | None:
    """Validate an explicit Content-Length header before reading the request stream."""
    raw_length = Headers(scope=scope).get("content-length")
    if raw_length is None:
        return None
    if not raw_length.isdigit():
        return 400, "Invalid Content-Length header."
    if int(raw_length) > max_bytes:
        return 413, "Request body is too large."
    return None


class BodySizeLimitMiddleware:
    """Reject request bodies larger than ``max_bytes`` via Content-Length and live byte counting."""

    def __init__(self, app: ASGIApp, max_bytes: int) -> None:
        self.app = app
        self.max_bytes = max_bytes

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http" or scope.get("method", "GET") not in ("POST", "PUT", "PATCH"):
            await self.app(scope, receive, send)
            return

        err = _content_length_error(scope, self.max_bytes)
        if err is not None:
            await _send_json_error(send, err[0], err[1])
            return

        chunks: list[bytes] = []
        total_bytes = 0
        while True:
            message = await receive()
            if message["type"] != "http.request":
                await self.app(scope, receive, send)
                return
            chunk = message.get("body", b"")
            total_bytes += len(chunk)
            if total_bytes > self.max_bytes:
                await _send_json_error(send, 413, "Request body is too large.")
                return
            chunks.append(chunk)
            if not message.get("more_body", False):
                break

        full_body = b"".join(chunks)
        sent_body = False

        async def replay_receive() -> Message:
            nonlocal sent_body
            if not sent_body:
                sent_body = True
                return {"type": "http.request", "body": full_body, "more_body": False}
            return await receive()

        await self.app(scope, replay_receive, send)


def parse_trace(header: str | None) -> str | None:
    """Trace id from Cloud Run's ``X-Cloud-Trace-Context: TRACE_ID/SPAN_ID;o=1`` header."""
    match = _TRACE_RE.match(header or "")
    return match.group(1) if match else None


class RequestContextMiddleware:
    """Attach a request id and trace id, and write one structured access-log line."""

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        req_headers = Headers(scope=scope)
        incoming = req_headers.get("x-request-id", "")
        request_id = incoming if _REQUEST_ID_RE.match(incoming) else uuid.uuid4().hex
        token = current_trace.set(parse_trace(req_headers.get("x-cloud-trace-context")))
        started = time.perf_counter()
        status_code = 500

        async def send_with_request_id(message: Message) -> None:
            nonlocal status_code
            if message["type"] == "http.response.start":
                status_code = int(message["status"])
                MutableHeaders(scope=message)["X-Request-ID"] = request_id
            await send(message)

        try:
            await self.app(scope, receive, send_with_request_id)
        finally:
            access_logger.info(
                "%s %s %s",
                scope.get("method", "GET"),
                scope.get("path", "/"),
                status_code,
                extra={
                    "request_id": request_id,
                    "status": status_code,
                    "latency_ms": round((time.perf_counter() - started) * 1000, 1),
                },
            )
            current_trace.reset(token)


class RateLimiter:
    """Sliding-window limiter with bounded LRU/expired-key eviction."""

    MAX_TRACKED_CLIENTS = 10_000

    def __init__(self, limit: int, window: float = 60.0) -> None:
        self.limit = limit
        self.window = window
        self._hits: OrderedDict[str, deque[float]] = OrderedDict()
        self._lock = threading.Lock()

    def _evict_if_full(self, key: str, now: float) -> None:
        if key in self._hits or len(self._hits) < self.MAX_TRACKED_CLIENTS:
            return
        expired = [k for k, dq in self._hits.items() if not dq or now - dq[-1] > self.window]
        for k in expired:
            del self._hits[k]
        while len(self._hits) >= self.MAX_TRACKED_CLIENTS:
            self._hits.popitem(last=False)

    def allow(self, key: str, now: float | None = None) -> bool:
        now = time.monotonic() if now is None else now
        with self._lock:
            self._evict_if_full(key, now)
            hits = self._hits.setdefault(key, deque())
            self._hits.move_to_end(key)
            while hits and now - hits[0] > self.window:
                hits.popleft()
            if len(hits) >= self.limit:
                return False
            hits.append(now)
            return True


def _valid_ip(candidate: str) -> str | None:
    try:
        return str(ipaddress.ip_address(candidate.strip()))
    except ValueError:
        return None


def client_key_from_scope(scope: Scope, trust_proxy_headers: bool = True) -> str:
    """Client IP used as the rate-limit key.

    Google's front end *appends* the observed address to X-Forwarded-For, so the
    last valid IP is trustworthy when behind a proxy; earlier client-supplied
    entries are ignored.
    """
    if trust_proxy_headers:
        forwarded = Headers(scope=scope).get("x-forwarded-for")
        if forwarded:
            last = _valid_ip(forwarded.split(",")[-1])
            if last:
                return last
    client = scope.get("client")
    return client[0] if client else "unknown"


def _same_origin_allowed(headers: Headers, trust_proxy_headers: bool) -> bool:
    """Verify Origin matches Host for browser state-changing API requests."""
    origin = headers.get("origin")
    if not origin:
        return True
    parsed = urlsplit(origin)
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        return False
    expected_host = headers.get("x-forwarded-host") if trust_proxy_headers else None
    host = (expected_host or headers.get("host", "")).split(",")[0].strip().lower()
    return bool(host) and parsed.netloc.lower() == host


class RateLimitMiddleware:
    """Applies same-origin checks and sliding-window rate limits to state-changing / LLM calls."""

    def __init__(self, app: ASGIApp, limiter: RateLimiter, trust_proxy_headers: bool = True) -> None:
        self.app = app
        self.limiter = limiter
        self.trust_proxy_headers = trust_proxy_headers

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        method = scope.get("method", "GET")
        path = scope.get("path", "")
        if path.startswith("/api/") and method in UNSAFE_METHODS:
            req_headers = Headers(scope=scope)
            if not _same_origin_allowed(req_headers, self.trust_proxy_headers):
                await _send_json_error(send, 403, "Cross-origin requests are not allowed.")
                return
            if method == "POST" and not self.limiter.allow(client_key_from_scope(scope, self.trust_proxy_headers)):
                await _send_json_error(
                    send,
                    429,
                    "Too many requests. Please wait a minute and try again.",
                    headers={"Retry-After": str(int(self.limiter.window))},
                )
                return

        await self.app(scope, receive, send)
