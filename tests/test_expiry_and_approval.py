import asyncio
from datetime import date

from fastapi.testclient import TestClient

from app import assistant
from app.forecasting import expiring_waste, expiry_action, forecast_item
from app.models import AssistantRequest, AssistantResponse, Facility, Forecast, Medicine, RiskLevel, StockItem
from app.redistribution import (
    _transfer_reason,
    plan_transfers,
    transferable_surplus,
    travel_minutes,
    usable_before_expiry,
)
from app.store import InventoryStore
from tests.conftest import TODAY, auth_headers, make_settings

MED = Medicine(id="amx", name="Amox", unit="capsule", essential=True)
A = Facility(id="a", name="Facility A", kind="PHC", district="D", lat=20.0, lon=73.8)
B = Facility(id="b", name="Facility B", kind="PHC", district="D", lat=20.05, lon=73.8)
C = Facility(id="c", name="Facility C", kind="PHC", district="D", lat=20.02, lon=73.8)
FACS = {f.id: f for f in (A, B, C)}


def fc(fac: Facility, stock: int, use: int = 10, lead: int = 10, expiry: int | None = None) -> Forecast:
    item = StockItem(
        facility_id=fac.id,
        medicine_id=MED.id,
        stock=stock,
        on_order=0,
        lead_time_days=lead,
        expiry_days=expiry,
        daily_usage=[use] * 28,
    )
    return forecast_item(item, MED, fac, TODAY, 14)


# ---------------------------------------------------------------- expiry intelligence
def test_expiring_waste_rules() -> None:
    assert expiring_waste(100, 10, None) == 0
    assert expiring_waste(100, 10, 0) == 100  # already expired
    assert expiring_waste(100, 10, 5) == 50
    assert expiring_waste(100, 0, 5) == 0  # no demand: cannot estimate
    assert expiring_waste(0, 10, 5) == 0


def test_expiry_actions() -> None:
    assert expiry_action(0, 0, 5, "tab") is None
    assert expiry_action(10, 0, None, "tab") is None
    expired = expiry_action(10, 10, 0, "tab")
    assert expired is not None and "Expired" in expired
    fefo = expiry_action(10, 4, 20, "tab")
    assert fefo is not None and "FEFO" in fefo and "transfer" in fefo
    soon = expiry_action(10, 0, 20, "tab")
    assert soon is not None and soon.startswith("Expires within 20 days")
    assert expiry_action(10, 0, 90, "tab") is None


def test_expiring_stock_is_not_counted_as_cover() -> None:
    # 500 units but only 10 days of shelf life at 10/day: just 100 are usable.
    f = fc(A, 500, use=10, lead=10, expiry=10)
    assert f.expiring_waste == 400 and f.usable_stock == 100
    assert f.days_to_stockout == 10.0
    assert f.recommended_order > 0  # procurement plans around the expiring batch
    assert f.expiry_date == date(2026, 12, 18)


# ------------------------------------------------- expiry- and transport-aware transfers
def test_expiring_stock_is_spare_even_for_a_donor_at_risk() -> None:
    f = fc(B, 500, use=10, lead=10, expiry=10)
    assert transferable_surplus(f, 14) == f.expiring_waste == 400


def test_donor_with_expiring_stock_is_preferred_over_nearer_fresh_stock() -> None:
    # Mirrors the challenge example: A will run out; B's stock would expire unused.
    plan = plan_transfers([fc(A, 5), fc(B, 600, expiry=40), fc(C, 2000)], FACS, 14)
    assert plan[0].from_facility_id == "b"
    assert plan[0].prevents_waste == plan[0].quantity
    assert "would otherwise expire" in plan[0].reason
    assert plan[0].id == "amx.b.a"


def test_receiver_never_gets_more_than_it_can_use_before_expiry() -> None:
    receiver = fc(A, 0, use=10)
    donor = fc(B, 900, use=1, expiry=3)
    assert usable_before_expiry(receiver, donor) == 30
    assert usable_before_expiry(receiver, fc(C, 900)) is None
    plan = plan_transfers([receiver, donor], FACS, 14)
    assert plan and plan[0].quantity == 30


def test_travel_time_estimate() -> None:
    assert travel_minutes(0) == 0
    assert 50 <= travel_minutes(25) <= 60


def test_high_risk_reason_wording() -> None:
    receiver = fc(A, 100).model_copy(update={"risk": RiskLevel.HIGH})
    assert "reorder point" in _transfer_reason(receiver, fc(C, 2000), 10, 0)


def test_expired_donor_stock_is_never_sent() -> None:
    # Expired stock counts as spare at the donor but cannot be used by anyone.
    assert plan_transfers([fc(A, 0), fc(B, 500, expiry=0)], FACS, 14) == []


# ------------------------------------------------------------- approval workflow (API)
def _first_transfer(client: TestClient) -> dict[str, object]:
    transfers: list[dict[str, object]] = client.get("/api/redistribution").json()
    return transfers[0]


def test_officer_approves_transfer_and_stock_moves(client: TestClient) -> None:
    t = _first_transfer(client)
    tid = str(t["id"])
    qty = int(str(t["quantity"]))
    before = {
        f["facility_id"]: f["stock"] for f in client.get("/api/forecast").json() if f["medicine_id"] == t["medicine_id"]
    }
    headers = auth_headers(client, "district_officer")
    res = client.post(
        "/api/transfers/approve",
        json={"transfer_id": tid, "approved_by": "Dr Rao"},
        headers=headers,
    )
    assert res.status_code == 200
    assert res.json()["quantity"] == qty and res.json()["approved_by"] == "Dr Rao"
    after = {
        f["facility_id"]: f["stock"] for f in client.get("/api/forecast").json() if f["medicine_id"] == t["medicine_id"]
    }
    assert after[t["from_facility_id"]] == before[t["from_facility_id"]] - qty
    assert after[t["to_facility_id"]] == before[t["to_facility_id"]] + qty
    log = client.get("/api/transfers/approved").json()
    assert log[0]["transfer_id"] == tid
    # The same proposal cannot be applied twice.
    again = client.post(
        "/api/transfers/approve",
        json={"transfer_id": tid, "approved_by": "Dr Rao"},
        headers=headers,
    )
    assert again.status_code == 409


def test_partial_approval_and_over_limit(client: TestClient) -> None:
    t = _first_transfer(client)
    tid = str(t["id"])
    qty = int(str(t["quantity"]))
    headers = auth_headers(client, "district_officer")
    body = {"transfer_id": tid, "approved_by": "Dr Rao"}
    too_many = client.post("/api/transfers/approve", json={**body, "quantity": qty + 1}, headers=headers)
    assert too_many.status_code == 409 and "At most" in too_many.json()["detail"]
    partial = client.post("/api/transfers/approve", json={**body, "quantity": 1}, headers=headers)
    assert partial.status_code == 200 and partial.json()["quantity"] == 1


def test_only_district_officer_can_approve(client: TestClient) -> None:
    t = _first_transfer(client)
    tid = str(t["id"])
    no_auth = client.post("/api/transfers/approve", json={"transfer_id": tid, "approved_by": "X"})
    assert no_auth.status_code == 401
    ph_headers = auth_headers(client, "pharmacist", "phc-rampur")
    res = client.post("/api/transfers/approve", json={"transfer_id": tid, "approved_by": "X"}, headers=ph_headers)
    assert res.status_code == 403


def test_approval_input_validation(client: TestClient) -> None:
    headers = auth_headers(client, "district_officer")
    bad_id = {"transfer_id": "../etc", "approved_by": "X"}
    assert client.post("/api/transfers/approve", json=bad_id, headers=headers).status_code == 422
    bad_name = {"transfer_id": "a.b.c", "approved_by": "<script>"}
    assert client.post("/api/transfers/approve", json=bad_name, headers=headers).status_code == 422
    unknown = {"transfer_id": "a.b.c", "approved_by": "X"}
    assert client.post("/api/transfers/approve", json=unknown, headers=headers).status_code == 409


def test_mixed_batch_keeps_earlier_expiry(store: InventoryStore) -> None:
    t = next(t for t in store.transfers(TODAY) if t.prevents_waste)
    store.approve_transfer(t.id, None, "Dr Rao", TODAY)
    receiver = store._items[(t.to_facility_id, t.medicine_id)]
    donor = store._items[(t.from_facility_id, t.medicine_id)]
    assert receiver.expiry_days == donor.expiry_days


# -------------------------------------------------------------- decision intelligence
def _ask(store: InventoryStore, message: str) -> AssistantResponse:
    req = AssistantRequest(message=message, role="district_officer")
    return asyncio.run(assistant.answer(req, store, make_settings(), TODAY))


def test_explain_intent_gives_cause_and_action(store: InventoryStore) -> None:
    res = _ask(store, "Why might we run short?")
    assert res.intent == "explain"
    assert "Best action:" in res.reply and "usable in stock" in res.reply


def test_expiry_answer_lists_actions_and_rescue_transfers(store: InventoryStore) -> None:
    res = _ask(store, "What is about to expire?")
    assert "FEFO" in res.reply
    assert "Transfers that use up expiring stock" in res.reply


def test_best_action_variants(store: InventoryStore) -> None:
    forecasts = store.forecasts(TODAY)
    f = forecasts[0]
    assert "Order" in assistant._best_action(f, []) or "Monitor" in assistant._best_action(f, [])
    ok = f.model_copy(update={"recommended_order": 0})
    assert assistant._best_action(ok, []) == "Monitor daily usage"


def test_explain_when_nothing_at_risk() -> None:
    ctx = assistant.Context("district_officer", None, "the district", None)
    assert "no action is needed" in assistant.build_facts("explain", ctx, [], [])[0]


# ---------------------------------------------------------------------- cold chain
COLD = Medicine(id="ins", name="Insulin", unit="vial", essential=True, cold_chain=True)


def cold_fc(fac: Facility, stock: int, use: int = 2) -> Forecast:
    item = StockItem(
        facility_id=fac.id,
        medicine_id=COLD.id,
        stock=stock,
        on_order=0,
        lead_time_days=10,
        expiry_days=None,
        daily_usage=[use] * 28,
    )
    return forecast_item(item, COLD, fac, TODAY, 14)


def test_cold_chain_transfer_is_flagged_with_handling_note() -> None:
    plan = plan_transfers([cold_fc(A, 0), cold_fc(B, 500)], FACS, 14)
    assert plan and plan[0].cold_chain
    assert "2-8 °C" in plan[0].reason


def test_cold_chain_medicine_not_sent_beyond_time_limit() -> None:
    far = Facility(id="far", name="Far", kind="PHC", district="D", lat=20.6, lon=73.8)  # ~67 km, ~2.5 h
    facs = {**FACS, "far": far}
    assert travel_minutes(67) > 90
    assert plan_transfers([cold_fc(A, 0), cold_fc(far, 500)], facs, 14) == []
    # A normal medicine can still make the same trip.
    assert plan_transfers([fc(A, 0), fc(far, 2000)], facs, 14)


def test_assistant_mentions_cold_chain_for_transfers(store: InventoryStore) -> None:
    t = next(t for t in store.transfers(TODAY) if t.cold_chain)
    assert "2-8 °C" in assistant._transfer_line(t)
