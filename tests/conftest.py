from collections.abc import Iterator
from datetime import date
from typing import Any

import pytest
from fastapi.testclient import TestClient

from app import gemini
from app.config import Settings
from app.main import create_app, get_today
from app.models import Role
from app.store import InventoryStore

TODAY = date(2026, 12, 8)
TEST_AUTH_SECRET = "test-signing-secret-at-least-16-bytes"


def make_settings(**overrides: Any) -> Settings:
    base: dict[str, Any] = {
        "gemini_api_key": None,
        "gemini_model": "gemini-3.5-flash-lite",
        "gemini_timeout_s": 5.0,
        "review_period_days": 14,
        "rate_limit_per_minute": 1000,
        "auth_secret": TEST_AUTH_SECRET,
    }
    base.update(overrides)
    return Settings(**base)


def auth_headers(
    client: TestClient,
    role: Role = "district_officer",
    facility_id: str | None = None,
) -> dict[str, str]:
    """Obtain a real signed Bearer session header via the auth endpoint."""
    res = client.post("/api/auth/session", json={"role": role, "facility_id": facility_id})
    assert res.status_code == 200, res.text
    token = res.json()["token"]
    return {"Authorization": f"Bearer {token}"}


@pytest.fixture(autouse=True)
def _clear_gemini_cache() -> Iterator[None]:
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
def client(store: InventoryStore, settings: Settings) -> Iterator[TestClient]:
    app = create_app(store=store, settings=settings)
    app.dependency_overrides[get_today] = lambda: TODAY
    with TestClient(app) as test_client:
        yield test_client
