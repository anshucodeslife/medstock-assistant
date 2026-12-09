"""Signed session tokens and role-based access helpers."""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import time
from dataclasses import dataclass
from typing import get_args

from app.models import Role

VALID_ROLES = frozenset(get_args(Role))


class AuthError(PermissionError):
    """Raised when a session token is missing, malformed, tampered with, or expired."""


class ForbiddenError(PermissionError):
    """Raised when an authenticated session lacks permission for the target action or facility."""


@dataclass(frozen=True)
class SessionClaims:
    """Verified caller identity extracted from a signed session token."""

    role: Role
    facility_id: str | None
    exp: int


def _b64_encode(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).decode("ascii").rstrip("=")


def _b64_decode(data: str) -> bytes:
    padding = "=" * (-len(data) % 4)
    return base64.urlsafe_b64decode(data + padding)


def extract_bearer(header: str | None) -> str:
    """Extract the bearer token from an Authorization header."""
    if not header:
        raise AuthError("Missing Authorization header.")
    scheme, _, token = header.partition(" ")
    if scheme.lower() != "bearer" or not token.strip():
        raise AuthError("Invalid Authorization header; expected 'Bearer <token>'.")
    return token.strip()


class SessionManager:
    """Issues and verifies compact HMAC-SHA256 signed role tokens."""

    def __init__(self, secret: str, ttl_seconds: int = 3600) -> None:
        self._key = secret.encode("utf-8")
        self.ttl_seconds = ttl_seconds

    def _sign(self, encoded_payload: str) -> str:
        digest = hmac.new(self._key, encoded_payload.encode("ascii"), hashlib.sha256).digest()
        return _b64_encode(digest)

    def issue(self, role: Role, facility_id: str | None, now: float | None = None) -> str:
        """Issue a signed session token bound to the caller's role and facility."""
        current = int(time.time() if now is None else now)
        payload = {"role": role, "facility_id": facility_id, "exp": current + self.ttl_seconds}
        encoded = _b64_encode(json.dumps(payload, separators=(",", ":"), sort_keys=True).encode("utf-8"))
        return f"{encoded}.{self._sign(encoded)}"

    def verify(self, token: str, now: float | None = None) -> SessionClaims:
        """Verify token signature and expiry; raise AuthError on any failure."""
        encoded, sep, signature = token.partition(".")
        if not sep or not encoded or not signature or "." in signature:
            raise AuthError("Malformed session token.")
        expected = self._sign(encoded)
        if not hmac.compare_digest(signature, expected):
            raise AuthError("Invalid session token signature.")
        try:
            data = json.loads(_b64_decode(encoded).decode("utf-8"))
        except (ValueError, UnicodeDecodeError) as exc:
            raise AuthError("Corrupt session token payload.") from exc

        role = data.get("role")
        facility_id = data.get("facility_id")
        exp = data.get("exp")
        if role not in VALID_ROLES or not isinstance(exp, int):
            raise AuthError("Invalid session claims.")
        if facility_id is not None and not isinstance(facility_id, str):
            raise AuthError("Invalid facility claim.")
        current = int(time.time() if now is None else now)
        if exp <= current:
            raise AuthError("Session token has expired. Refresh your role session and retry.")
        return SessionClaims(role=role, facility_id=facility_id, exp=exp)
