"""Typed domain and API models (validated with Pydantic)."""

from __future__ import annotations

import re
from datetime import date
from enum import StrEnum
from typing import Literal

from pydantic import BaseModel, Field, field_validator

ID_PATTERN = r"^[a-z0-9-]{1,40}$"
_CONTROL_CHARS_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")

Role = Literal["pharmacist", "district_officer", "health_worker"]


def _clean_text(value: str) -> str:
    """Strip surrounding whitespace and disallow ASCII control characters."""
    cleaned = _CONTROL_CHARS_RE.sub("", value).strip()
    if not cleaned:
        raise ValueError("Text cannot be empty or whitespace only.")
    return cleaned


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
    cold_chain: bool = Field(default=False, description="Must be kept at 2-8 °C, including in transport")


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
    cold_chain: bool = False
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
    usable_stock: int
    days_to_expiry: int | None
    expiry_date: date | None
    expiry_action: str | None
    risk: RiskLevel
    reason: str


class Transfer(BaseModel):
    """A transfer proposal between two nearby facilities, for an authorised officer to approve."""

    id: str
    medicine_id: str
    medicine_name: str
    unit: str
    from_facility_id: str
    from_facility_name: str
    to_facility_id: str
    to_facility_name: str
    quantity: int = Field(gt=0)
    distance_km: float
    travel_minutes: int = Field(description="Estimated road travel time")
    prevents_waste: int = Field(ge=0, description="Units that would otherwise expire unused at the donor")
    cold_chain: bool = Field(default=False, description="Ship at 2-8 °C within the cold-chain time limit")
    reason: str
    maps_url: str = Field(description="Google Maps driving directions from donor to receiver")


class StockUpdate(BaseModel):
    """Daily stock register entry submitted by a facility."""

    medicine_id: str = Field(pattern=ID_PATTERN)
    consumed: int = Field(default=0, ge=0, le=1_000_000)
    received: int = Field(default=0, ge=0, le=1_000_000)


class TransferApproval(BaseModel):
    """Approval request for a proposed transfer (actor role comes from the verified session token)."""

    transfer_id: str = Field(pattern=r"^[a-z0-9-]{1,40}\.[a-z0-9-]{1,40}\.[a-z0-9-]{1,40}$")
    quantity: int | None = Field(default=None, gt=0, le=1_000_000)
    approved_by: str = Field(min_length=1, max_length=80, pattern=r"^[A-Za-z0-9 .,'-]+$")


class TransferRecord(BaseModel):
    """Audit-log entry for an approved transfer."""

    transfer_id: str
    medicine_id: str
    medicine_name: str
    unit: str
    from_facility_id: str
    from_facility_name: str
    to_facility_id: str
    to_facility_name: str
    quantity: int
    approved_by: str
    approved_on: date


class SessionRequest(BaseModel):
    """Request a signed session token for the selected role and facility context."""

    role: Role
    facility_id: str | None = Field(default=None, pattern=ID_PATTERN)


class SessionResponse(BaseModel):
    """Signed bearer token and verified role scope."""

    token: str
    scheme: Literal["Bearer"] = "Bearer"
    role: Role
    facility_id: str | None
    expires_in: int


class AssistantRequest(BaseModel):
    message: str = Field(min_length=1, max_length=500)
    role: Role = "pharmacist"
    facility_id: str | None = Field(default=None, pattern=ID_PATTERN)

    @field_validator("message")
    @classmethod
    def sanitize_message(cls, value: str) -> str:
        return _clean_text(value)


class AssistantResponse(BaseModel):
    reply: str
    intent: str
    source: Literal["gemini", "rules"]
    forecasts: list[Forecast]
    transfers: list[Transfer]
