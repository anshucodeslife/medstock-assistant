"""Runtime configuration, read once from environment variables.

Secrets (the Gemini API key and session signing secret) are only ever read from
the environment and are never logged, returned by the API or committed to the repo.
"""

from __future__ import annotations

import os
import secrets
from dataclasses import dataclass, field
from functools import lru_cache


def _env_int(name: str, default: int, minimum: int, maximum: int) -> int:
    """Read a bounded integer from the environment, falling back to a default."""
    raw = os.getenv(name)
    if raw is None:
        return default
    try:
        value = int(raw)
    except ValueError:
        return default
    return max(minimum, min(maximum, value))


def _env_bool(name: str, default: bool) -> bool:
    """Read a boolean flag from the environment, falling back to a default."""
    raw = os.getenv(name)
    if raw is None:
        return default
    normalized = raw.strip().lower()
    if normalized in {"1", "true", "yes", "on"}:
        return True
    if normalized in {"0", "false", "no", "off"}:
        return False
    return default


MIN_SECRET_LENGTH = 16


def _env_secret(name: str) -> str:
    """Read a signing secret from the environment or generate a strong per-process secret."""
    raw = os.getenv(name, "").strip()
    return raw if len(raw) >= MIN_SECRET_LENGTH else secrets.token_urlsafe(32)


@dataclass(frozen=True)
class Settings:
    """Immutable application settings."""

    gemini_api_key: str | None
    gemini_model: str
    gemini_timeout_s: float
    review_period_days: int
    rate_limit_per_minute: int
    google_cloud_project: str | None = None
    max_body_bytes: int = 16_384
    auth_secret: str = field(default_factory=lambda: secrets.token_urlsafe(32))
    session_ttl_s: int = 3600
    trust_proxy_headers: bool = True
    enable_docs: bool = True

    @property
    def gemini_enabled(self) -> bool:
        return bool(self.gemini_api_key)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached settings (environment is read only once per process)."""
    key = os.getenv("GEMINI_API_KEY", "").strip() or None
    return Settings(
        gemini_api_key=key,
        gemini_model=os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite").strip(),
        gemini_timeout_s=float(_env_int("GEMINI_TIMEOUT_S", 8, 1, 60)),
        review_period_days=_env_int("REVIEW_PERIOD_DAYS", 14, 1, 90),
        rate_limit_per_minute=_env_int("RATE_LIMIT_PER_MINUTE", 30, 1, 1000),
        google_cloud_project=os.getenv("GOOGLE_CLOUD_PROJECT", "").strip() or None,
        max_body_bytes=_env_int("MAX_BODY_BYTES", 16_384, 1_024, 1_048_576),
        auth_secret=_env_secret("AUTH_SECRET"),
        session_ttl_s=_env_int("SESSION_TTL_S", 3600, 60, 86_400),
        trust_proxy_headers=_env_bool("TRUST_PROXY_HEADERS", True),
        enable_docs=_env_bool("ENABLE_DOCS", True),
    )
