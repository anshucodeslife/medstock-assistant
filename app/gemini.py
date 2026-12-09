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
from typing import Any

import httpx

from app.config import Settings

logger = logging.getLogger(__name__)

API_URL = "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
# Gemini 2.5+ models "think" before answering and thinking tokens count towards
# this limit, so it is set well above the ~150-word answer the prompt asks for.
MAX_OUTPUT_TOKENS = 2048
# Tried in order after the configured model if it is retired (404), overloaded (503),
# rate-limited (429) or times out. The "-latest" aliases follow Google's current models.
FALLBACK_MODELS = ("gemini-flash-lite-latest", "gemini-flash-latest")
RETRYABLE_STATUS = frozenset({404, 429, 500, 503})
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


def _error_status(resp: httpx.Response) -> str:
    """Google's error status (e.g. PERMISSION_DENIED). Safe to log: never contains the key or prompt."""
    try:
        return str(resp.json()["error"]["status"])
    except (ValueError, KeyError, TypeError):
        return "unknown"


def _extract_text(data: dict[str, Any]) -> str:
    """Text of the first candidate; raises KeyError with the finish reason if there is none."""
    candidate: dict[str, Any] = data["candidates"][0]
    parts = candidate.get("content", {}).get("parts")
    if not parts:
        raise KeyError(f"no text (finishReason={candidate.get('finishReason', 'unknown')})")
    return "".join(p.get("text", "") for p in parts).strip()


async def _attempt_model(
    client: httpx.AsyncClient,
    model: str,
    payload: dict[str, object],
    headers: dict[str, str],
    is_last: bool,
) -> tuple[str | None, bool]:
    """Call one Gemini model. Returns ``(text, should_retry_next)``."""
    try:
        resp = await client.post(API_URL.format(model=model), json=payload, headers=headers)
        if resp.status_code >= httpx.codes.BAD_REQUEST:
            # Status code and Google's error status only: never the key, prompt or body.
            retry = resp.status_code in RETRYABLE_STATUS and not is_last
            logger.warning(
                "Gemini model %s failed (HTTP %s %s)%s",
                model,
                resp.status_code,
                _error_status(resp),
                ", trying next model" if retry else "",
            )
            return None, retry
        return _extract_text(resp.json()), False
    except httpx.TimeoutException:
        logger.warning("Gemini model %s timed out%s", model, "" if is_last else ", trying next model")
        return None, not is_last
    except (httpx.HTTPError, KeyError, IndexError, TypeError, ValueError, AttributeError) as exc:
        logger.warning("Gemini unavailable, using rule-based reply (%s: %s)", type(exc).__name__, exc)
        return None, False


async def _run_fallback_chain(
    client: httpx.AsyncClient,
    models: list[str],
    payload: dict[str, object],
    headers: dict[str, str],
) -> str:
    for idx, model in enumerate(models):
        text, should_retry = await _attempt_model(client, model, payload, headers, idx == len(models) - 1)
        if text:
            return text
        if not should_retry:
            return ""
    return ""


async def generate(
    system_instruction: str,
    prompt: str,
    settings: Settings,
    client: httpx.AsyncClient | None = None,
) -> str | None:
    """Return Gemini's text answer, or None if it is unavailable."""
    if not settings.gemini_enabled:
        return None
    key = cache_key(settings.gemini_model, system_instruction, prompt)
    cached = _cache.get(key)
    if cached is not None:
        return cached

    headers = {"x-goog-api-key": settings.gemini_api_key or "", "Content-Type": "application/json"}
    payload = build_payload(system_instruction, prompt)
    models = [settings.gemini_model, *(m for m in FALLBACK_MODELS if m != settings.gemini_model)]
    started = time.perf_counter()

    if client is not None:
        text = await _run_fallback_chain(client, models, payload, headers)
    else:
        async with httpx.AsyncClient(timeout=settings.gemini_timeout_s) as owned:
            text = await _run_fallback_chain(owned, models, payload, headers)

    if not text:
        return None
    logger.info("Gemini answered in %.0f ms", (time.perf_counter() - started) * 1000)
    _cache.set(key, text)
    return text
