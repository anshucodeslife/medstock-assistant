"""Suggest stock transfers from facilities with surplus to nearby facilities at risk.

Moving stock from a facility that has a surplus closes a gap in hours, while
a new order takes the full lead time. That is the main lever for preventing
last-mile stockouts.
"""

from __future__ import annotations

import math
from collections import defaultdict
from urllib.parse import urlencode

from app.forecasting import priority_key
from app.models import Facility, Forecast, RiskLevel, Transfer

EARTH_RADIUS_KM = 6371.0
DEFAULT_MAX_DISTANCE_KM = 100.0


def haversine_km(a: Facility, b: Facility) -> float:
    """Great-circle distance between two facilities in kilometres."""
    lat1, lon1, lat2, lon2 = map(math.radians, (a.lat, a.lon, b.lat, b.lon))
    h = math.sin((lat2 - lat1) / 2) ** 2 + math.cos(lat1) * math.cos(lat2) * math.sin((lon2 - lon1) / 2) ** 2
    return 2 * EARTH_RADIUS_KM * math.asin(math.sqrt(h))


GOOGLE_MAPS_DIRECTIONS = "https://www.google.com/maps/dir/"


def maps_directions_url(origin: Facility, destination: Facility) -> str:
    """Google Maps driving directions between two facilities (Maps URLs API, no key needed)."""
    query = urlencode(
        {
            "api": "1",
            "origin": f"{origin.lat},{origin.lon}",
            "destination": f"{destination.lat},{destination.lon}",
            "travelmode": "driving",
        }
    )
    return f"{GOOGLE_MAPS_DIRECTIONS}?{query}"


def bridging_need(f: Forecast) -> int:
    """Units needed to cover demand until a new order can arrive."""
    return max(0, math.ceil(f.avg_daily_demand * f.lead_time_days + f.safety_stock - f.stock))


def transferable_surplus(f: Forecast, review_period: int) -> int:
    """Units above the donor's own order-up-to level (it keeps its full cover)."""
    if f.risk is not RiskLevel.OK:
        return 0
    target = f.avg_daily_demand * (f.lead_time_days + review_period) + f.safety_stock
    return max(0, math.floor(f.stock - target))


def plan_transfers(
    forecasts: list[Forecast],
    facilities: dict[str, Facility],
    review_period: int,
    max_distance_km: float = DEFAULT_MAX_DISTANCE_KM,
) -> list[Transfer]:
    """Match each at-risk item with the nearest donors (greedy, most urgent first)."""
    by_medicine: dict[str, list[Forecast]] = defaultdict(list)
    for f in forecasts:
        by_medicine[f.medicine_id].append(f)

    transfers: list[Transfer] = []
    for items in by_medicine.values():
        surplus = {f.facility_id: transferable_surplus(f, review_period) for f in items}
        receivers = sorted(
            (f for f in items if f.risk in (RiskLevel.CRITICAL, RiskLevel.HIGH)),
            key=priority_key,
        )
        for receiver in receivers:
            need = bridging_need(receiver)
            if need == 0:
                continue
            to_fac = facilities[receiver.facility_id]
            donors = sorted(
                (
                    (haversine_km(facilities[fid], to_fac), fid)
                    for fid, qty in surplus.items()
                    if qty > 0 and fid != receiver.facility_id
                ),
            )
            for distance, donor_id in donors:
                if need == 0 or distance > max_distance_km:
                    break
                qty = min(need, surplus[donor_id])
                surplus[donor_id] -= qty
                need -= qty
                transfers.append(
                    Transfer(
                        medicine_id=receiver.medicine_id,
                        medicine_name=receiver.medicine_name,
                        unit=receiver.unit,
                        from_facility_id=donor_id,
                        from_facility_name=facilities[donor_id].name,
                        to_facility_id=receiver.facility_id,
                        to_facility_name=receiver.facility_name,
                        quantity=qty,
                        distance_km=round(distance, 1),
                        maps_url=maps_directions_url(facilities[donor_id], to_fac),
                    )
                )
    return transfers
