from datetime import date

import pytest
from fastapi.testclient import TestClient

from app import gemini
from app.config import Settings
from app.main import create_app, get_today
from app.store import InventoryStore

TODAY = date(2026, 12, 8)


def make_settings(**overrides) -> Settings:
    base = {
        "gemini_api_key": None,
        "gemini_model": "gemini-3.5-flash-lite",
        "gemini_timeout_s": 5.0,
        "review_period_days": 14,
        "rate_limit_per_minute": 1000,
    }
    base.update(overrides)
    return Settings(**base)


@pytest.fixture(autouse=True)
def _clear_gemini_cache():
    """Each test starts with an empty Gemini answer cache."""
    gemini._cache.clear()
    yield
    gemini._cache.clear()


@pytest.fixture
def settings() -> Settings:
    return make_settings()


@pytest.fixture
def store() -> InventoryStore:
    return InventoryStore(review_period=14)


@pytest.fixture
def client(store, settings) -> TestClient:
    app = create_app(store=store, settings=settings)
    app.dependency_overrides[get_today] = lambda: TODAY
    return TestClient(app)
