"""Runtime configuration, read once from environment variables.

Secrets (the Gemini API key) are only ever read from the environment and are
never logged, returned by the API or committed to the repository.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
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
    )
