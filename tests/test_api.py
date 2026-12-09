from collections.abc import Iterator
from datetime import date

from fastapi.testclient import TestClient

from app.main import create_app, get_today
from app.store import InventoryStore
from tests.conftest import TODAY, auth_headers, make_settings


def test_health(client: TestClient) -> None:
    res = client.get("/healthz")
    assert res.status_code == 200
    assert res.json()["status"] == "ok"
    assert res.json()["ai"] is False


def test_index_served_with_security_headers(client: TestClient) -> None:
    res = client.get("/")
    assert res.status_code == 200
    assert "MedStock Sentinel" in res.text
    assert "default-src 'self'" in res.headers["content-security-policy"]
    assert res.headers["x-content-type-options"] == "nosniff"
    assert res.headers["x-frame-options"] == "DENY"
    assert res.headers["x-permitted-cross-domain-policies"] == "none"
    assert res.headers["cross-origin-resource-policy"] == "same-origin"


def test_static_assets_have_cache_control(client: TestClient) -> None:
    res = client.get("/static/styles.css")
    assert res.status_code == 200
    assert "max-age=300" in res.headers["cache-control"]


def test_lists(client: TestClient) -> None:
    assert len(client.get("/api/facilities").json()) == 4
    assert any(m["id"] == "insulin-r" for m in client.get("/api/medicines").json())


def test_forecast_sorted_by_risk(client: TestClient) -> None:
    data = client.get("/api/forecast").json()
    assert len(data) == 32
    order = {"critical": 0, "high": 1, "medium": 2, "ok": 3}
    ranks = [order[f["risk"]] for f in data]
    assert ranks == sorted(ranks)
    assert data[0]["risk"] == "critical"


def test_forecast_filtered_by_facility(client: TestClient) -> None:
    data = client.get("/api/forecast", params={"facility_id": "sc-kalyani"}).json()
    assert data and all(f["facility_id"] == "sc-kalyani" for f in data)
    ors = next(f for f in data if f["medicine_id"] == "ors")
    assert ors["risk"] == "critical" and ors["stock"] == 0


def test_unknown_facility_404(client: TestClient) -> None:
    assert client.get("/api/forecast", params={"facility_id": "nope"}).status_code == 404


def test_invalid_id_rejected(client: TestClient) -> None:
    assert client.get("/api/forecast", params={"facility_id": "<script>"}).status_code == 422


def test_redistribution_moves_surplus_to_shortage(client: TestClient) -> None:
    transfers = client.get("/api/redistribution").json()
    assert transfers
    ors = [t for t in transfers if t["medicine_id"] == "ors"]
    assert any(t["to_facility_id"] in ("sc-kalyani", "phc-rampur") for t in ors)
    for t in transfers:
        assert t["from_facility_id"] != t["to_facility_id"] and t["quantity"] > 0


def test_stock_update_changes_forecast(client: TestClient) -> None:
    before = next(
        f for f in client.get("/api/forecast", params={"facility_id": "sc-kalyani"}).json() if f["medicine_id"] == "ors"
    )
    headers = auth_headers(client, "pharmacist", "sc-kalyani")
    res = client.post(
        "/api/facilities/sc-kalyani/stock",
        json={"medicine_id": "ors", "received": 500, "consumed": 10},
        headers=headers,
    )
    assert res.status_code == 200
    assert res.json()["stock"] == 490
    after = next(
        f for f in client.get("/api/forecast", params={"facility_id": "sc-kalyani"}).json() if f["medicine_id"] == "ors"
    )
    assert after["stock"] == 490 and after["risk"] != before["risk"]


def test_stock_update_cannot_go_negative(client: TestClient) -> None:
    headers = auth_headers(client, "pharmacist", "sc-kalyani")
    res = client.post("/api/facilities/sc-kalyani/stock", json={"medicine_id": "ors", "consumed": 999}, headers=headers)
    assert res.status_code == 200 and res.json()["stock"] == 0


def test_stock_update_requires_auth_and_scopes_facility(client: TestClient) -> None:
    payload = {"medicine_id": "ors", "consumed": 1}
    assert client.post("/api/facilities/sc-kalyani/stock", json=payload).status_code == 401
    hw_headers = auth_headers(client, "health_worker", "sc-kalyani")
    assert client.post("/api/facilities/sc-kalyani/stock", json=payload, headers=hw_headers).status_code == 403
    other_ph = auth_headers(client, "pharmacist", "phc-rampur")
    assert client.post("/api/facilities/sc-kalyani/stock", json=payload, headers=other_ph).status_code == 403
    do_headers = auth_headers(client, "district_officer")
    assert client.post("/api/facilities/sc-kalyani/stock", json=payload, headers=do_headers).status_code == 200


def test_stock_update_validation(client: TestClient) -> None:
    headers = auth_headers(client, "district_officer")
    bad = {"medicine_id": "ors", "consumed": -5}
    assert client.post("/api/facilities/sc-kalyani/stock", json=bad, headers=headers).status_code == 422
    assert (
        client.post("/api/facilities/sc-kalyani/stock", json={"medicine_id": "xyz"}, headers=headers).status_code == 404
    )
    assert client.post("/api/facilities/nope/stock", json={"medicine_id": "ors"}, headers=headers).status_code == 404


def test_session_endpoint_validates_role_and_facility(client: TestClient) -> None:
    assert client.post("/api/auth/session", json={"role": "pharmacist"}).status_code == 422
    assert client.post("/api/auth/session", json={"role": "pharmacist", "facility_id": "nope"}).status_code == 404
    res = client.post("/api/auth/session", json={"role": "district_officer"})
    assert res.status_code == 200 and res.json()["scheme"] == "Bearer"


def test_assistant_endpoint(client: TestClient) -> None:
    res = client.post("/api/assistant", json={"message": "What will run out soon?", "role": "district_officer"})
    assert res.status_code == 200
    body = res.json()
    assert body["source"] == "rules" and body["intent"] == "overview"
    assert "critical" in body["reply"]


def test_assistant_requires_facility_for_pharmacist(client: TestClient) -> None:
    res = client.post("/api/assistant", json={"message": "status", "role": "pharmacist"})
    assert res.status_code == 422
    assert "facility" in res.json()["detail"]


def test_assistant_rejects_oversized_and_blank_messages(client: TestClient) -> None:
    assert client.post("/api/assistant", json={"message": "x" * 501, "role": "district_officer"}).status_code == 422
    assert client.post("/api/assistant", json={"message": "   \x00  ", "role": "district_officer"}).status_code == 422


def test_assistant_rejects_unknown_role(client: TestClient) -> None:
    res = client.post("/api/assistant", json={"message": "hi", "role": "admin"})
    assert res.status_code == 422


def test_rate_limit_returns_429(store: InventoryStore) -> None:
    app = create_app(store=store, settings=make_settings(rate_limit_per_minute=2))
    app.dependency_overrides[get_today] = lambda: TODAY
    c = TestClient(app)
    payload = {"message": "help", "role": "district_officer"}
    assert c.post("/api/assistant", json=payload).status_code == 200
    assert c.post("/api/assistant", json=payload).status_code == 200
    blocked = c.post("/api/assistant", json=payload)
    assert blocked.status_code == 429 and "Retry-After" in blocked.headers
    assert c.get("/api/forecast").status_code == 200  # reads are not limited


def test_cross_origin_post_rejected_and_same_origin_allowed(client: TestClient) -> None:
    payload = {"message": "help", "role": "district_officer"}
    evil = client.post("/api/assistant", json=payload, headers={"Origin": "https://evil.example"})
    assert evil.status_code == 403
    bad_scheme = client.post("/api/assistant", json=payload, headers={"Origin": "null"})
    assert bad_scheme.status_code == 403
    ok = client.post("/api/assistant", json=payload, headers={"Origin": "http://testserver"})
    assert ok.status_code == 200


def test_api_responses_are_not_cached_and_carry_request_id(client: TestClient) -> None:
    res = client.get("/api/facilities")
    assert res.headers["cache-control"] == "no-store"
    assert len(res.headers["x-request-id"]) == 32


def test_valid_request_id_is_echoed_and_invalid_replaced(client: TestClient) -> None:
    assert client.get("/healthz", headers={"X-Request-ID": "abc-12345678"}).headers["x-request-id"] == "abc-12345678"
    assert client.get("/healthz", headers={"X-Request-ID": "<script>"}).headers["x-request-id"] != "<script>"


def test_oversized_body_rejected_with_413(store: InventoryStore) -> None:
    app = create_app(store=store, settings=make_settings(max_body_bytes=1024))
    res = TestClient(app).post("/api/assistant", content=b"x" * 2048, headers={"Content-Type": "application/json"})
    assert res.status_code == 413


def test_invalid_content_length_rejected_with_400(client: TestClient) -> None:
    res = client.post(
        "/api/assistant", content=b"{}", headers={"Content-Length": "abc", "Content-Type": "application/json"}
    )
    assert res.status_code == 400


def test_chunked_stream_enforces_body_size_limit(store: InventoryStore) -> None:
    app = create_app(store=store, settings=make_settings(max_body_bytes=1024))
    c = TestClient(app)

    def small_body() -> Iterator[bytes]:
        yield b'{"message": "help", "role": "district_officer"}'

    def oversized_body() -> Iterator[bytes]:
        yield b'{"message": "'
        yield b"x" * 2048
        yield b'"}'

    assert (
        c.post("/api/assistant", content=small_body(), headers={"Content-Type": "application/json"}).status_code == 200
    )
    assert (
        c.post("/api/assistant", content=oversized_body(), headers={"Content-Type": "application/json"}).status_code
        == 413
    )


def test_transfers_include_google_maps_directions(client: TestClient) -> None:
    transfers = client.get("/api/redistribution").json()
    assert transfers
    url = transfers[0]["maps_url"]
    assert url.startswith("https://www.google.com/maps/dir/?api=1&origin=")
    assert "travelmode=driving" in url


def test_docs_have_scoped_csp_and_can_be_disabled(store: InventoryStore) -> None:
    app = create_app(store=store, settings=make_settings())
    res = TestClient(app).get("/docs")
    assert res.status_code == 200
    assert "cdn.jsdelivr.net" in res.headers["content-security-policy"]
    assert "frame-ancestors 'none'" in res.headers["content-security-policy"]

    disabled = create_app(store=store, settings=make_settings(enable_docs=False))
    assert TestClient(disabled).get("/docs").status_code == 404


def test_unknown_facility_404_on_redistribution_and_stock(client: TestClient) -> None:
    assert client.get("/api/redistribution", params={"facility_id": "nope"}).status_code == 404
    headers = auth_headers(client, "district_officer")
    res = client.post("/api/facilities/nope/stock", json={"medicine_id": "ors", "consumed": 1}, headers=headers)
    assert res.status_code == 404


def test_assistant_unknown_facility_404(client: TestClient) -> None:
    res = client.post("/api/assistant", json={"message": "status", "role": "pharmacist", "facility_id": "nope"})
    assert res.status_code == 404


def test_rate_limit_ignores_forged_forwarded_for(store: InventoryStore) -> None:
    app = create_app(store=store, settings=make_settings(rate_limit_per_minute=1))
    c = TestClient(app)
    body = {"message": "help", "role": "district_officer"}
    first = c.post("/api/assistant", json=body, headers={"X-Forwarded-For": "1.1.1.1, 9.9.9.9"})
    forged = c.post("/api/assistant", json=body, headers={"X-Forwarded-For": "2.2.2.2, 9.9.9.9"})
    assert first.status_code == 200
    assert forged.status_code == 429  # same real client (last hop), so still limited

    # Invalid X-Forwarded-For entries fall back cleanly to client IP.
    assert c.post("/api/assistant", json=body, headers={"X-Forwarded-For": "not-an-ip"}).status_code == 200


def test_rate_limit_can_disable_proxy_header_trust(store: InventoryStore) -> None:
    app = create_app(store=store, settings=make_settings(rate_limit_per_minute=1, trust_proxy_headers=False))
    c = TestClient(app)
    body = {"message": "help", "role": "district_officer"}
    assert c.post("/api/assistant", json=body, headers={"X-Forwarded-For": "1.1.1.1"}).status_code == 200
    assert c.post("/api/assistant", json=body, headers={"X-Forwarded-For": "2.2.2.2"}).status_code == 429


def test_get_today_is_a_date() -> None:
    assert isinstance(get_today(), date)


def test_head_requests_supported_for_link_checkers(client: TestClient) -> None:
    assert client.head("/").status_code == 200
    assert client.head("/healthz").status_code == 200
