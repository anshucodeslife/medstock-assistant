"""HTTP hardening and observability middleware.

* Security headers on every response (CSP, HSTS, nosniff, ...), and
  ``Cache-Control: no-store`` on API responses so stock data is never cached.
* A request body size limit, checked before the body is read.
* A per-client sliding-window rate limiter for POST endpoints.
* Request context: a request id, Cloud Trace correlation and one structured
  access-log line per request (method, path, status, latency).
"""

from __future__ import annotations

import logging
import re
import threading
import time
import uuid
from collections import deque

from starlette.middleware.base import BaseHTTPMiddleware, RequestResponseEndpoint
from starlette.requests import Request
from starlette.responses import JSONResponse, Response

from app.logging_config import current_trace

access_logger = logging.getLogger("app.access")

SECURITY_HEADERS = {
    "Content-Security-Policy": (
        "default-src 'self'; script-src 'self'; style-src 'self'; img-src 'self' data:; "
        "connect-src 'self'; frame-ancestors 'none'; base-uri 'self'; form-action 'self'"
    ),
    "X-Content-Type-Options": "nosniff",
    "X-Frame-Options": "DENY",
    "Referrer-Policy": "strict-origin-when-cross-origin",
    "Permissions-Policy": "geolocation=(), microphone=(), camera=()",
    "Strict-Transport-Security": "max-age=31536000; includeSubDomains",
    "Cross-Origin-Opener-Policy": "same-origin",
}

# FastAPI's interactive docs load assets from a CDN; relax CSP only for them.
DOCS_PATHS = ("/docs", "/redoc", "/openapi.json")


class SecurityHeadersMiddleware(BaseHTTPMiddleware):
    async def dispatch(self, request: Request, call_next: RequestResponseEndpoint) -> Response:
        response = await call_next(request)
        for name, value in SECURITY_HEADERS.items():
            if name == "Content-Security-Policy" and request.url.path.startswith(DOCS_PATHS):
                continue
            response.headers.setdefault(name, value)
        if request.url.path.startswith("/api/"):
            response.headers.setdefault("Cache-Control", "no-store")
        return response


class BodySizeLimitMiddleware(BaseHTTPMiddleware):
    """Reject request bodies larger than ``max_bytes`` before reading them."""

    def __init__(self, app, max_bytes: int) -> None:  # type: ignore[no-untyped-def]
        super().__init__(app)
        self.max_bytes = max_bytes

    async def dispatch(self, request: Request, call_next: RequestResponseEndpoint) -> Response:
        if request.method in ("POST", "PUT", "PATCH"):
            length = request.headers.get("content-length")
            if length is None or not length.isdigit():
                return JSONResponse({"detail": "A Content-Length header is required."}, status_code=411)
            if int(length) > self.max_bytes:
                return JSONResponse({"detail": "Request body is too large."}, status_code=413)
        return await call_next(request)


_TRACE_RE = re.compile(r"^([0-9a-f]{32})")
_REQUEST_ID_RE = re.compile(r"^[A-Za-z0-9-]{8,64}$")


def parse_trace(header: str | None) -> str | None:
    """Trace id from Cloud Run's ``X-Cloud-Trace-Context: TRACE_ID/SPAN_ID;o=1`` header."""
    match = _TRACE_RE.match(header or "")
    return match.group(1) if match else None


class RequestContextMiddleware(BaseHTTPMiddleware):
    """Attach a request id and trace id, and write one structured access-log line."""

    async def dispatch(self, request: Request, call_next: RequestResponseEndpoint) -> Response:
        incoming = request.headers.get("x-request-id", "")
        request_id = incoming if _REQUEST_ID_RE.match(incoming) else uuid.uuid4().hex
        token = current_trace.set(parse_trace(request.headers.get("x-cloud-trace-context")))
        started = time.perf_counter()
        try:
            response = await call_next(request)
            response.headers["X-Request-ID"] = request_id
            access_logger.info(
                "%s %s %s",
                request.method,
                request.url.path,
                response.status_code,
                extra={
                    "request_id": request_id,
                    "status": response.status_code,
                    "latency_ms": round((time.perf_counter() - started) * 1000, 1),
                },
            )
            return response
        finally:
            current_trace.reset(token)


class RateLimiter:
    """Sliding-window limiter: at most ``limit`` requests per ``window`` seconds per key."""

    MAX_TRACKED_CLIENTS = 10_000

    def __init__(self, limit: int, window: float = 60.0) -> None:
        self.limit = limit
        self.window = window
        self._hits: dict[str, deque[float]] = {}
        self._lock = threading.Lock()

    def allow(self, key: str, now: float | None = None) -> bool:
        now = time.monotonic() if now is None else now
        with self._lock:
            if len(self._hits) > self.MAX_TRACKED_CLIENTS:
                self._hits.clear()  # bound memory under abuse
            hits = self._hits.setdefault(key, deque())
            while hits and now - hits[0] > self.window:
                hits.popleft()
            if len(hits) >= self.limit:
                return False
            hits.append(now)
            return True


def client_key(request: Request) -> str:
    """Client IP used as the rate-limit key.

    Google's front end *appends* the address it saw to X-Forwarded-For, so the
    last entry is trustworthy. Earlier entries are client-supplied and could be
    forged to dodge the limiter, so they are ignored.
    """
    forwarded = request.headers.get("x-forwarded-for")
    if forwarded:
        return forwarded.split(",")[-1].strip()
    return request.client.host if request.client else "unknown"


class RateLimitMiddleware(BaseHTTPMiddleware):
    """Applies the limiter to state-changing / LLM-backed API calls (POST)."""

    def __init__(self, app, limiter: RateLimiter) -> None:  # type: ignore[no-untyped-def]
        super().__init__(app)
        self.limiter = limiter

    async def dispatch(self, request: Request, call_next: RequestResponseEndpoint) -> Response:
        limited = request.method == "POST" and request.url.path.startswith("/api/")
        if limited and not self.limiter.allow(client_key(request)):
            return JSONResponse(
                {"detail": "Too many requests. Please wait a minute and try again."},
                status_code=429,
                headers={"Retry-After": str(int(self.limiter.window))},
            )
        return await call_next(request)
