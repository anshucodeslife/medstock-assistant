from datetime import date

from app.forecasting import forecast_item
from app.models import Facility, Forecast, Medicine, StockItem
from app.redistribution import bridging_need, haversine_km, plan_transfers, transferable_surplus

TODAY = date(2026, 12, 8)
MED = Medicine(id="ors", name="ORS", unit="sachet", essential=True)
NEAR = Facility(id="near", name="Near PHC", kind="PHC", district="D", lat=20.0, lon=73.8)
FAR = Facility(id="far", name="Far PHC", kind="PHC", district="D", lat=20.3, lon=73.8)
NEEDY = Facility(id="needy", name="Needy SC", kind="SC", district="D", lat=20.05, lon=73.8)
REMOTE = Facility(id="remote", name="Remote PHC", kind="PHC", district="D", lat=25.0, lon=80.0)
FACS = {f.id: f for f in (NEAR, FAR, NEEDY, REMOTE)}


def fc(fac: Facility, stock: int, use: int = 10, lead: int = 10) -> Forecast:
    item = StockItem(
        facility_id=fac.id,
        medicine_id=MED.id,
        stock=stock,
        on_order=0,
        lead_time_days=lead,
        expiry_days=None,
        daily_usage=[use] * 28,
    )
    return forecast_item(item, MED, fac, TODAY, 14)


def test_haversine_known_distance() -> None:
    # 0.1 degree of latitude is about 11.1 km
    assert abs(haversine_km(NEAR, NEEDY) - 5.56) < 0.1
    assert haversine_km(NEAR, NEAR) == 0


def test_bridging_need_and_surplus() -> None:
    assert bridging_need(fc(NEEDY, 20)) == 80
    assert transferable_surplus(fc(NEAR, 1000), 14) == 760
    assert transferable_surplus(fc(NEEDY, 20), 14) == 0  # at-risk sites never donate


def test_prefers_nearest_donor() -> None:
    plan = plan_transfers([fc(NEEDY, 20), fc(NEAR, 1000), fc(FAR, 1000)], FACS, 14)
    assert len(plan) == 1
    assert plan[0].from_facility_id == "near" and plan[0].to_facility_id == "needy"
    assert plan[0].quantity == 80


def test_splits_across_donors_when_needed() -> None:
    plan = plan_transfers([fc(NEEDY, 0, use=50), fc(NEAR, 1400, use=50), fc(FAR, 2000, use=10)], FACS, 14)
    assert [t.from_facility_id for t in plan] == ["near", "far"]
    assert sum(t.quantity for t in plan) == 500


def test_respects_max_distance() -> None:
    plan = plan_transfers([fc(NEEDY, 0), fc(REMOTE, 5000)], FACS, 14, max_distance_km=100)
    assert plan == []


def test_no_transfers_when_everyone_is_fine() -> None:
    assert plan_transfers([fc(NEAR, 1000), fc(FAR, 1000)], FACS, 14) == []
