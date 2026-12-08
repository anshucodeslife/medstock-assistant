"""Minimal async client for the Gemini generateContent REST API.

Any failure (no key, timeout, HTTP error, blocked or empty response) returns
None so the caller can fall back to the deterministic rule-based reply. The
assistant never depends on the LLM being up.
"""

from __future__ import annotations

import logging

import httpx

from app.config import Settings

logger = logging.getLogger(__name__)

API_URL = "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
MAX_OUTPUT_TOKENS = 600


async def generate(system_instruction: str, prompt: str, settings: Settings) -> str | None:
    """Return Gemini's text answer, or None if it is unavailable."""
    if not settings.gemini_enabled:
        return None
    payload = {
        "systemInstruction": {"parts": [{"text": system_instruction}]},
        "contents": [{"role": "user", "parts": [{"text": prompt}]}],
        "generationConfig": {"temperature": 0.2, "maxOutputTokens": MAX_OUTPUT_TOKENS},
    }
    headers = {"x-goog-api-key": settings.gemini_api_key or "", "Content-Type": "application/json"}
    try:
        async with httpx.AsyncClient(timeout=settings.gemini_timeout_s) as client:
            resp = await client.post(API_URL.format(model=settings.gemini_model), json=payload, headers=headers)
            resp.raise_for_status()
            data = resp.json()
        parts = data["candidates"][0]["content"]["parts"]
        text = "".join(p.get("text", "") for p in parts).strip()
        return text or None
    except (httpx.HTTPError, KeyError, IndexError, TypeError, ValueError) as exc:
        # Log only the exception type: never the key, prompt or response body.
        logger.warning("Gemini unavailable, using rule-based reply (%s)", type(exc).__name__)
        return None
