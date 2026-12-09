"""The worked example from the challenge statement, reproduced end to end.

    Medicine     Facility A   Facility B   Facility C
    Medicine X       5           100           20
    Medicine Y      80            10           15
    Medicine Z      20            15          120

Expected: Facility A may run out of Medicine X in about four days; Facility B
has enough Medicine X, but some of it will expire before it is used. The
platform proposes a transfer from B to A, checks the stock constraints and
puts the proposal in front of an authorised officer, who approves it.
"""

import asyncio
import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app import assistant
from app.main import create_app, get_today
from app.models import AssistantRequest, Forecast, RiskLevel
from app.store import InventoryStore
from tests.conftest import TODAY, auth_headers, make_settings

LEAD_DAYS = 7

# Same inventory as the challenge table: (stock, expiry_days or None, daily usage pattern).
TABLE: dict[str, dict[str, tuple[int, int | None, list[int]]]] = {
    "fac-a": {"med-x": (5, None, [1, 2]), "med-y": (80, None, [2]), "med-z": (20, None, [1])},
    "fac-b": {"med-x": (100, 30, [2]), "med-y": (10, None, [2]), "med-z": (15, None, [1])},
    "fac-c": {"med-x": (20, None, [1]), "med-y": (15, None, [1]), "med-z": (120, None, [2])},
}


@pytest.fixture
def example_store(tmp_path: Path) -> InventoryStore:
    data = {
        "history_days": 28,
        "facilities": [
            {"id": "fac-a", "name": "Facility A", "kind": "PHC", "district": "D", "lat": 20.00, "lon": 73.80},
            {"id": "fac-b", "name": "Facility B", "kind": "PHC", "district": "D", "lat": 20.05, "lon": 73.82},
            {"id": "fac-c", "name": "Facility C", "kind": "PHC", "district": "D", "lat": 20.10, "lon": 73.78},
        ],
        "medicines": [
            {"id": "med-x", "name": "Medicine X", "unit": "unit", "essential": True},
            {"id": "med-y", "name": "Medicine Y", "unit": "unit", "essential": True},
            {"id": "med-z", "name": "Medicine Z", "unit": "unit", "essential": True},
        ],
        "stock": {
            fid: {mid: [stock, 0, LEAD_DAYS, expiry, 1, 0.0] for mid, (stock, expiry, _) in meds.items()}
            for fid, meds in TABLE.items()
        },
    }
    path = tmp_path / "example.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    store = InventoryStore(data_file=path, review_period=14)
    # Replace the synthetic history with exact consumption patterns.
    for fid, meds in TABLE.items():
        for mid, (_, _, pattern) in meds.items():
            item = store._items[(fid, mid)]
            store._items[(fid, mid)] = item.model_copy(update={"daily_usage": (pattern * 28)[:28]})
    return store


def _forecast(store: InventoryStore, fid: str, mid: str) -> Forecast:
    return next(f for f in store.forecasts(TODAY) if f.facility_id == fid and f.medicine_id == mid)


def test_facility_a_runs_out_of_x_in_about_four_days(example_store: InventoryStore) -> None:
    a_x = _forecast(example_store, "fac-a", "med-x")
    assert a_x.days_to_stockout is not None and a_x.days_to_stockout <= 4
    assert a_x.risk is RiskLevel.CRITICAL  # runs out before a new order (7 days) can arrive


def test_facility_b_has_enough_x_but_some_will_expire(example_store: InventoryStore) -> None:
    b_x = _forecast(example_store, "fac-b", "med-x")
    assert b_x.risk is RiskLevel.OK
    assert b_x.expiring_waste > 0  # 100 units, 30 days of shelf life, uses 2 a day
    assert b_x.expiry_action and "transfer the excess" in b_x.expiry_action


def test_platform_proposes_b_to_a_using_expiring_stock(example_store: InventoryStore) -> None:
    x_transfers = [t for t in example_store.transfers(TODAY) if t.medicine_id == "med-x"]
    assert len(x_transfers) == 1
    t = x_transfers[0]
    assert (t.from_facility_id, t.to_facility_id) == ("fac-b", "fac-a")
    # Stock constraints: only units B cannot use itself, and only what A needs.
    b_x = _forecast(example_store, "fac-b", "med-x")
    assert 0 < t.quantity <= b_x.expiring_waste
    assert t.prevents_waste == t.quantity
    assert "would otherwise expire" in t.reason


def test_no_transfer_for_medicine_without_a_shortage(example_store: InventoryStore) -> None:
    assert not [t for t in example_store.transfers(TODAY) if t.medicine_id == "med-z"]


def test_ai_explains_cause_affected_facility_and_action(example_store: InventoryStore) -> None:
    req = AssistantRequest(message="Why might we run short?", role="district_officer")
    res = asyncio.run(assistant.answer(req, example_store, make_settings(), TODAY))
    assert "Medicine X at Facility A" in res.reply
    assert "Best action: Approve the transfer" in res.reply and "from Facility B" in res.reply


def test_authorised_officer_approves_and_stock_moves(example_store: InventoryStore) -> None:
    app = create_app(store=example_store, settings=make_settings())
    app.dependency_overrides[get_today] = lambda: TODAY
    client = TestClient(app)
    proposal = next(t for t in client.get("/api/redistribution").json() if t["medicine_id"] == "med-x")
    body = {"transfer_id": proposal["id"], "approved_by": "Pharmacist"}
    ph_headers = auth_headers(client, "pharmacist", "fac-a")
    assert client.post("/api/transfers/approve", json=body, headers=ph_headers).status_code == 403  # not authorised

    do_headers = auth_headers(client, "district_officer")
    approve_body = {"transfer_id": proposal["id"], "approved_by": "District officer"}
    assert client.post("/api/transfers/approve", json=approve_body, headers=do_headers).status_code == 200
    stock = {f["facility_id"]: f["stock"] for f in client.get("/api/forecast").json() if f["medicine_id"] == "med-x"}
    assert stock["fac-a"] == 5 + proposal["quantity"]
    assert stock["fac-b"] == 100 - proposal["quantity"]
