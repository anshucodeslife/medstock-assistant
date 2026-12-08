from fastapi.testclient import TestClient

from app.main import create_app, get_today
from tests.conftest import TODAY, make_settings


def test_health(client):
    res = client.get("/healthz")
    assert res.status_code == 200
    assert res.json()["status"] == "ok"
    assert res.json()["ai"] is False


def test_index_served_with_security_headers(client):
    res = client.get("/")
    assert res.status_code == 200
    assert "MedStock Sentinel" in res.text
    assert "default-src 'self'" in res.headers["content-security-policy"]
    assert res.headers["x-content-type-options"] == "nosniff"
    assert res.headers["x-frame-options"] == "DENY"


def test_lists(client):
    assert len(client.get("/api/facilities").json()) == 4
    assert any(m["id"] == "insulin-r" for m in client.get("/api/medicines").json())


def test_forecast_sorted_by_risk(client):
    data = client.get("/api/forecast").json()
    assert len(data) == 32
    order = {"critical": 0, "high": 1, "medium": 2, "ok": 3}
    ranks = [order[f["risk"]] for f in data]
    assert ranks == sorted(ranks)
    assert data[0]["risk"] == "critical"


def test_forecast_filtered_by_facility(client):
    data = client.get("/api/forecast", params={"facility_id": "sc-kalyani"}).json()
    assert data and all(f["facility_id"] == "sc-kalyani" for f in data)
    ors = next(f for f in data if f["medicine_id"] == "ors")
    assert ors["risk"] == "critical" and ors["stock"] == 0


def test_unknown_facility_404(client):
    assert client.get("/api/forecast", params={"facility_id": "nope"}).status_code == 404


def test_invalid_id_rejected(client):
    assert client.get("/api/forecast", params={"facility_id": "<script>"}).status_code == 422


def test_redistribution_moves_surplus_to_shortage(client):
    transfers = client.get("/api/redistribution").json()
    assert transfers
    ors = [t for t in transfers if t["medicine_id"] == "ors"]
    assert any(t["to_facility_id"] in ("sc-kalyani", "phc-rampur") for t in ors)
    for t in transfers:
        assert t["from_facility_id"] != t["to_facility_id"] and t["quantity"] > 0


def test_stock_update_changes_forecast(client):
    before = next(f for f in client.get("/api/forecast", params={"facility_id": "sc-kalyani"}).json()
                  if f["medicine_id"] == "ors")
    res = client.post("/api/facilities/sc-kalyani/stock", json={"medicine_id": "ors", "received": 500, "consumed": 10})
    assert res.status_code == 200
    assert res.json()["stock"] == 490
    after = next(f for f in client.get("/api/forecast", params={"facility_id": "sc-kalyani"}).json()
                 if f["medicine_id"] == "ors")
    assert after["stock"] == 490 and after["risk"] != before["risk"]


def test_stock_update_cannot_go_negative(client):
    res = client.post("/api/facilities/sc-kalyani/stock", json={"medicine_id": "ors", "consumed": 999})
    assert res.status_code == 200 and res.json()["stock"] == 0


def test_stock_update_validation(client):
    assert client.post("/api/facilities/sc-kalyani/stock", json={"medicine_id": "ors", "consumed": -5}).status_code == 422
    assert client.post("/api/facilities/sc-kalyani/stock", json={"medicine_id": "xyz"}).status_code == 404
    assert client.post("/api/facilities/nope/stock", json={"medicine_id": "ors"}).status_code == 404


def test_assistant_endpoint(client):
    res = client.post("/api/assistant", json={"message": "What will run out soon?", "role": "district_officer"})
    assert res.status_code == 200
    body = res.json()
    assert body["source"] == "rules" and body["intent"] == "overview"
    assert "critical" in body["reply"]


def test_assistant_requires_facility_for_pharmacist(client):
    res = client.post("/api/assistant", json={"message": "status", "role": "pharmacist"})
    assert res.status_code == 422
    assert "facility" in res.json()["detail"]


def test_assistant_rejects_oversized_message(client):
    res = client.post("/api/assistant", json={"message": "x" * 501, "role": "district_officer"})
    assert res.status_code == 422


def test_assistant_rejects_unknown_role(client):
    res = client.post("/api/assistant", json={"message": "hi", "role": "admin"})
    assert res.status_code == 422


def test_rate_limit_returns_429(store):
    app = create_app(store=store, settings=make_settings(rate_limit_per_minute=2))
    app.dependency_overrides[get_today] = lambda: TODAY
    c = TestClient(app)
    payload = {"message": "help", "role": "district_officer"}
    assert c.post("/api/assistant", json=payload).status_code == 200
    assert c.post("/api/assistant", json=payload).status_code == 200
    blocked = c.post("/api/assistant", json=payload)
    assert blocked.status_code == 429 and "Retry-After" in blocked.headers
    assert c.get("/api/forecast").status_code == 200  # reads are not limited
