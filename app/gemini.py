"""Minimal async client for the Google Gemini generateContent REST API.

Any failure (no key, timeout, HTTP error, blocked or empty response) returns
None so the caller can fall back to the deterministic rule-based reply. The
assistant never depends on the LLM being up.

Successful answers are kept in a small time-limited cache. The prompt embeds
the current stock facts, so a stock update changes the key and the cached
answer is never stale.
"""

from __future__ import annotations

import hashlib
import logging
import threading
import time
from collections import OrderedDict

import httpx

from app.config import Settings

logger = logging.getLogger(__name__)

API_URL = "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
MAX_OUTPUT_TOKENS = 600
CACHE_SIZE = 256
CACHE_TTL_S = 300.0

# Supply-chain text only; block harmful content at the platform level as well.
SAFETY_SETTINGS = [
    {"category": category, "threshold": "BLOCK_MEDIUM_AND_ABOVE"}
    for category in (
        "HARM_CATEGORY_HARASSMENT",
        "HARM_CATEGORY_HATE_SPEECH",
        "HARM_CATEGORY_SEXUALLY_EXPLICIT",
        "HARM_CATEGORY_DANGEROUS_CONTENT",
    )
]


class TTLCache:
    """Thread-safe LRU cache whose entries expire after ``ttl`` seconds."""

    def __init__(self, maxsize: int = CACHE_SIZE, ttl: float = CACHE_TTL_S) -> None:
        self.maxsize = maxsize
        self.ttl = ttl
        self._data: OrderedDict[str, tuple[float, str]] = OrderedDict()
        self._lock = threading.Lock()

    def get(self, key: str, now: float | None = None) -> str | None:
        now = time.monotonic() if now is None else now
        with self._lock:
            entry = self._data.get(key)
            if entry is None:
                return None
            stored_at, value = entry
            if now - stored_at > self.ttl:
                del self._data[key]
                return None
            self._data.move_to_end(key)
            return value

    def set(self, key: str, value: str, now: float | None = None) -> None:
        now = time.monotonic() if now is None else now
        with self._lock:
            self._data[key] = (now, value)
            self._data.move_to_end(key)
            while len(self._data) > self.maxsize:
                self._data.popitem(last=False)

    def clear(self) -> None:
        with self._lock:
            self._data.clear()

    def __len__(self) -> int:
        return len(self._data)


_cache = TTLCache()


def cache_key(model: str, system_instruction: str, prompt: str) -> str:
    """Stable digest of everything that determines the answer."""
    return hashlib.sha256("\x1f".join((model, system_instruction, prompt)).encode("utf-8")).hexdigest()


def build_payload(system_instruction: str, prompt: str) -> dict[str, object]:
    """Request body for generateContent."""
    return {
        "systemInstruction": {"parts": [{"text": system_instruction}]},
        "contents": [{"role": "user", "parts": [{"text": prompt}]}],
        "generationConfig": {"temperature": 0.2, "maxOutputTokens": MAX_OUTPUT_TOKENS},
        "safetySettings": SAFETY_SETTINGS,
    }


async def generate(system_instruction: str, prompt: str, settings: Settings) -> str | None:
    """Return Gemini's text answer, or None if it is unavailable."""
    if not settings.gemini_enabled:
        return None
    key = cache_key(settings.gemini_model, system_instruction, prompt)
    cached = _cache.get(key)
    if cached is not None:
        return cached

    headers = {"x-goog-api-key": settings.gemini_api_key or "", "Content-Type": "application/json"}
    started = time.perf_counter()
    try:
        async with httpx.AsyncClient(timeout=settings.gemini_timeout_s) as client:
            resp = await client.post(
                API_URL.format(model=settings.gemini_model),
                json=build_payload(system_instruction, prompt),
                headers=headers,
            )
            resp.raise_for_status()
            data = resp.json()
        parts = data["candidates"][0]["content"]["parts"]
        text = "".join(p.get("text", "") for p in parts).strip()
    except httpx.HTTPStatusError as exc:
        # Log only the status code: never the key, prompt or response body.
        logger.warning("Gemini unavailable, using rule-based reply (HTTP %s)", exc.response.status_code)
        return None
    except (httpx.HTTPError, KeyError, IndexError, TypeError, ValueError) as exc:
        logger.warning("Gemini unavailable, using rule-based reply (%s)", type(exc).__name__)
        return None

    logger.info("Gemini answered in %.0f ms", (time.perf_counter() - started) * 1000)
    if not text:
        return None
    _cache.set(key, text)
    return text
