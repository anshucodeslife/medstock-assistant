import pytest

from app.config import get_settings


def test_defaults_without_key(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in (
        "GEMINI_API_KEY",
        "GEMINI_MODEL",
        "REVIEW_PERIOD_DAYS",
        "RATE_LIMIT_PER_MINUTE",
        "TRUST_PROXY_HEADERS",
        "ENABLE_DOCS",
        "AUTH_SECRET",
    ):
        monkeypatch.delenv(name, raising=False)
    get_settings.cache_clear()
    s = get_settings()
    assert s.gemini_enabled is False
    assert s.review_period_days == 14 and s.rate_limit_per_minute == 30
    assert s.trust_proxy_headers is True and s.enable_docs is True
    assert len(s.auth_secret) >= 16
    get_settings.cache_clear()


def test_env_values_are_parsed_and_bounded(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", "  abc  ")
    monkeypatch.setenv("REVIEW_PERIOD_DAYS", "9999")
    monkeypatch.setenv("RATE_LIMIT_PER_MINUTE", "not-a-number")
    monkeypatch.setenv("TRUST_PROXY_HEADERS", "false")
    monkeypatch.setenv("ENABLE_DOCS", "yes")
    monkeypatch.setenv("AUTH_SECRET", "configured-secret-key-1234")
    get_settings.cache_clear()
    s = get_settings()
    assert s.gemini_enabled and s.gemini_api_key == "abc"
    assert s.review_period_days == 90  # clamped to the maximum
    assert s.rate_limit_per_minute == 30  # invalid value falls back to the default
    assert s.trust_proxy_headers is False
    assert s.enable_docs is True
    assert s.auth_secret == "configured-secret-key-1234"
    monkeypatch.setenv("ENABLE_DOCS", "invalid-bool")
    get_settings.cache_clear()
    assert get_settings().enable_docs is True
    get_settings.cache_clear()
