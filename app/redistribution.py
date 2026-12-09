"""Suggest stock transfers from facilities with surplus to nearby facilities at risk.

Moving stock from a facility that has a surplus closes a gap in hours, while
a new order takes the full lead time. That is the main lever for preventing
last-mile stockouts.

Constraints checked for every proposal
--------------------------------------
* Stock: a donor gives only units it cannot use (they would expire first) or
  units above its own order-up-to level, so it never puts itself at risk.
* Expiry: donors whose stock would otherwise expire are used first, and the
  receiver is never sent more than it can consume before the batch expires.
* Transport: donors must be within ``max_distance_km``; nearer donors are
  preferred and the road travel time is estimated for the dispatcher.
* Cold chain: medicines that must stay at 2-8 °C (e.g. insulin) are only moved
  if the road trip fits within ``COLD_CHAIN_MAX_MINUTES`` in an insulated carrier.
"""

from __future__ import annotations

import math
from collections import defaultdict
from urllib.parse import urlencode

from app.forecasting import priority_key
from app.models import Facility, Forecast, RiskLevel, Transfer

EARTH_RADIUS_KM = 6371.0
DEFAULT_MAX_DISTANCE_KM = 100.0
ROAD_FACTOR = 1.3  # road distance vs straight line, typical for rural roads
AVG_ROAD_SPEED_KMH = 35.0
# Typical validated hold time of an insulated carrier with ice packs, with a safety margin.
COLD_CHAIN_MAX_MINUTES = 90
COLD_CHAIN_NOTE = "Keep at 2-8 °C: ship in an insulated carrier with ice packs, and do not freeze."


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
    """Units the donor can spare without putting itself at risk.

    Units that would expire before the donor can use them are always spare.
    A donor with OK risk can also give usable stock above its order-up-to level.
    """
    spare_usable = 0
    if f.risk is RiskLevel.OK:
        target = f.avg_daily_demand * (f.lead_time_days + review_period) + f.safety_stock
        spare_usable = max(0, math.floor(f.usable_stock - target))
    return f.expiring_waste + spare_usable


def usable_before_expiry(receiver: Forecast, donor: Forecast) -> int | None:
    """Most units the receiver can consume before the donor's batch expires (None: no limit)."""
    if donor.days_to_expiry is None:
        return None
    return max(0, math.floor(receiver.avg_daily_demand * donor.days_to_expiry))


def travel_minutes(distance_km: float) -> int:
    """Estimated road travel time for a straight-line distance."""
    return math.ceil(distance_km * ROAD_FACTOR / AVG_ROAD_SPEED_KMH * 60)


def transfer_id(medicine_id: str, from_id: str, to_id: str) -> str:
    """Stable identifier of a proposal, used when it is approved."""
    return f"{medicine_id}.{from_id}.{to_id}"


def _transfer_reason(receiver: Forecast, donor: Forecast, qty: int, saved: int) -> str:
    if receiver.days_to_stockout == 0:
        need = f"{receiver.facility_name} is out of {receiver.medicine_name}"
    elif receiver.risk is RiskLevel.CRITICAL:
        need = (
            f"{receiver.facility_name} runs out of {receiver.medicine_name} in about "
            f"{receiver.days_to_stockout:.0f} days, before a new order can arrive "
            f"({receiver.lead_time_days} days)"
        )
    else:
        need = (
            f"{receiver.facility_name} is below its reorder point for {receiver.medicine_name} "
            f"(about {receiver.days_to_stockout:.0f} days left)"
        )
    text = f"{need}. {donor.facility_name} can spare {qty} {receiver.unit}s and keeps its own safe stock."
    if saved:
        text += f" {saved} of these would otherwise expire unused at {donor.facility_name}."
    if receiver.cold_chain:
        text += f" Cold-chain medicine: {COLD_CHAIN_NOTE}"
    return text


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
        by_facility = {f.facility_id: f for f in items}
        surplus = {f.facility_id: transferable_surplus(f, review_period) for f in items}
        expiring = {f.facility_id: f.expiring_waste for f in items}
        receivers = sorted(
            (f for f in items if f.risk in (RiskLevel.CRITICAL, RiskLevel.HIGH)),
            key=priority_key,
        )
        for receiver in receivers:
            need = bridging_need(receiver)
            if need == 0:
                continue
            to_fac = facilities[receiver.facility_id]
            # Expiring stock first (it would otherwise be wasted), then the nearest donor.
            donors = sorted(
                (0 if expiring[fid] > 0 else 1, haversine_km(facilities[fid], to_fac), fid)
                for fid, qty in surplus.items()
                if qty > 0 and fid != receiver.facility_id
            )
            for _, distance, donor_id in donors:
                if need == 0:
                    break
                if distance > max_distance_km:
                    continue
                if receiver.cold_chain and travel_minutes(distance) > COLD_CHAIN_MAX_MINUTES:
                    continue
                donor = by_facility[donor_id]
                qty = min(need, surplus[donor_id])
                limit = usable_before_expiry(receiver, donor)
                if limit is not None:
                    qty = min(qty, limit)
                if qty <= 0:
                    continue
                saved = min(qty, expiring[donor_id])
                expiring[donor_id] -= saved
                surplus[donor_id] -= qty
                need -= qty
                transfers.append(
                    Transfer(
                        id=transfer_id(receiver.medicine_id, donor_id, receiver.facility_id),
                        medicine_id=receiver.medicine_id,
                        medicine_name=receiver.medicine_name,
                        unit=receiver.unit,
                        from_facility_id=donor_id,
                        from_facility_name=facilities[donor_id].name,
                        to_facility_id=receiver.facility_id,
                        to_facility_name=receiver.facility_name,
                        quantity=qty,
                        distance_km=round(distance, 1),
                        travel_minutes=travel_minutes(distance),
                        prevents_waste=saved,
                        cold_chain=receiver.cold_chain,
                        reason=_transfer_reason(receiver, donor, qty, saved),
                        maps_url=maps_directions_url(facilities[donor_id], to_fac),
                    )
                )
    return transfers
