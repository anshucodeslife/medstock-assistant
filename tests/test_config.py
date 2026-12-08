from app.config import get_settings


def test_defaults_without_key(monkeypatch):
    for name in ("GEMINI_API_KEY", "GEMINI_MODEL", "REVIEW_PERIOD_DAYS", "RATE_LIMIT_PER_MINUTE"):
        monkeypatch.delenv(name, raising=False)
    get_settings.cache_clear()
    s = get_settings()
    assert s.gemini_enabled is False
    assert s.review_period_days == 14 and s.rate_limit_per_minute == 30
    get_settings.cache_clear()


def test_env_values_are_parsed_and_bounded(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "  abc  ")
    monkeypatch.setenv("REVIEW_PERIOD_DAYS", "9999")
    monkeypatch.setenv("RATE_LIMIT_PER_MINUTE", "not-a-number")
    get_settings.cache_clear()
    s = get_settings()
    assert s.gemini_enabled and s.gemini_api_key == "abc"
    assert s.review_period_days == 90  # clamped to the maximum
    assert s.rate_limit_per_minute == 30  # invalid value falls back to the default
    get_settings.cache_clear()
