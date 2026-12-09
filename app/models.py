"""Typed domain and API models (validated with Pydantic)."""

from __future__ import annotations

from datetime import date
from enum import StrEnum
from typing import Literal

from pydantic import BaseModel, Field

ID_PATTERN = r"^[a-z0-9-]{1,40}$"

Role = Literal["pharmacist", "district_officer", "health_worker"]


class RiskLevel(StrEnum):
    """Stockout risk, ordered from most to least urgent."""

    CRITICAL = "critical"
    HIGH = "high"
    MEDIUM = "medium"
    OK = "ok"

    @property
    def rank(self) -> int:
        return _RISK_RANK[self]


_RISK_RANK = {RiskLevel.CRITICAL: 0, RiskLevel.HIGH: 1, RiskLevel.MEDIUM: 2, RiskLevel.OK: 3}


class Facility(BaseModel):
    id: str = Field(pattern=ID_PATTERN)
    name: str
    kind: str
    district: str
    lat: float = Field(ge=-90, le=90)
    lon: float = Field(ge=-180, le=180)


class Medicine(BaseModel):
    id: str = Field(pattern=ID_PATTERN)
    name: str
    unit: str
    essential: bool


class StockItem(BaseModel):
    """Current stock position of one medicine at one facility."""

    facility_id: str
    medicine_id: str
    stock: int = Field(ge=0)
    on_order: int = Field(ge=0)
    lead_time_days: int = Field(ge=1, le=120)
    expiry_days: int | None = Field(default=None, ge=0)
    daily_usage: list[int] = Field(default_factory=list)


class Forecast(BaseModel):
    """Computed outlook for a stock item."""

    facility_id: str
    facility_name: str
    medicine_id: str
    medicine_name: str
    unit: str
    essential: bool
    stock: int
    on_order: int
    lead_time_days: int
    avg_daily_demand: float
    trend: Literal["rising", "stable", "falling"]
    days_to_stockout: float | None
    stockout_date: date | None
    safety_stock: int
    reorder_point: int
    recommended_order: int
    expiring_waste: int
    risk: RiskLevel
    reason: str


class Transfer(BaseModel):
    """A suggested stock movement between two nearby facilities."""

    medicine_id: str
    medicine_name: str
    unit: str
    from_facility_id: str
    from_facility_name: str
    to_facility_id: str
    to_facility_name: str
    quantity: int = Field(gt=0)
    distance_km: float
    maps_url: str = Field(description="Google Maps driving directions from donor to receiver")


class StockUpdate(BaseModel):
    """Daily stock register entry submitted by a facility."""

    medicine_id: str = Field(pattern=ID_PATTERN)
    consumed: int = Field(default=0, ge=0, le=1_000_000)
    received: int = Field(default=0, ge=0, le=1_000_000)


class AssistantRequest(BaseModel):
    message: str = Field(min_length=1, max_length=500)
    role: Role = "pharmacist"
    facility_id: str | None = Field(default=None, pattern=ID_PATTERN)


class AssistantResponse(BaseModel):
    reply: str
    intent: str
    source: Literal["gemini", "rules"]
    forecasts: list[Forecast]
    transfers: list[Transfer]
