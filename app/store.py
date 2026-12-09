"""Thread-safe in-memory inventory store with cached forecasts.

The demo ships with synthetic data. In production this class would sit in
front of a database or the state's drug-logistics system (for example a
DVDMS/eAushadhi export). The rest of the app depends only on its methods.
"""

from __future__ import annotations

import json
import random
import threading
from datetime import date
from pathlib import Path

from app.forecasting import forecast_item, priority_key
from app.models import Facility, Forecast, Medicine, StockItem, StockUpdate, Transfer, TransferRecord
from app.redistribution import plan_transfers

DATA_FILE = Path(__file__).parent / "data" / "sample_inventory.json"
MAX_HISTORY_DAYS = 56


class UnknownEntityError(KeyError):
    """Raised when a facility or medicine id does not exist."""


class TransferRejectedError(ValueError):
    """The transfer is no longer proposed, or exceeds what the constraints allow."""


def _synthetic_history(seed: str, base: float, trend: float, days: int) -> list[int]:
    """Deterministic, noisy daily usage with a linear trend."""
    rng = random.Random(seed)  # noqa: S311 - demo data only, not security-sensitive
    span = max(days - 1, 1)
    return [max(0, round(base * (1 + trend * i / span) * rng.uniform(0.75, 1.25))) for i in range(days)]


class InventoryStore:
    """Thread-safe in-memory store holding stock registers, cached snapshots, and transfer logs."""

    def __init__(self, data_file: Path = DATA_FILE, review_period: int = 14) -> None:
        raw = json.loads(data_file.read_text(encoding="utf-8"))
        days = int(raw.get("history_days", 28))
        self.review_period = review_period
        self.facilities: dict[str, Facility] = {f["id"]: Facility(**f) for f in raw["facilities"]}
        self.medicines: dict[str, Medicine] = {m["id"]: Medicine(**m) for m in raw["medicines"]}
        self._items: dict[tuple[str, str], StockItem] = {}
        for fid, rows in raw["stock"].items():
            for mid, (stock, on_order, lead, expiry, base, trend) in rows.items():
                self._items[(fid, mid)] = StockItem(
                    facility_id=fid,
                    medicine_id=mid,
                    stock=stock,
                    on_order=on_order,
                    lead_time_days=lead,
                    expiry_days=expiry,
                    daily_usage=_synthetic_history(f"{fid}:{mid}", base, trend, days),
                )
        self._lock = threading.RLock()
        self._cache: tuple[date, list[Forecast], list[Transfer]] | None = None
        self._approved: list[TransferRecord] = []

    # ------------------------------------------------------------------ reads
    def require_facility(self, facility_id: str) -> Facility:
        try:
            return self.facilities[facility_id]
        except KeyError as exc:
            raise UnknownEntityError(f"Unknown facility '{facility_id}'") from exc

    def _snapshot(self, today: date) -> tuple[list[Forecast], list[Transfer]]:
        """Compute (or reuse) forecasts and transfers; invalidated on every write."""
        with self._lock:
            if self._cache and self._cache[0] == today:
                return self._cache[1], self._cache[2]
            forecasts = sorted(
                (
                    forecast_item(item, self.medicines[mid], self.facilities[fid], today, self.review_period)
                    for (fid, mid), item in self._items.items()
                ),
                key=priority_key,
            )
            transfers = plan_transfers(forecasts, self.facilities, self.review_period)
            self._cache = (today, forecasts, transfers)
            return forecasts, transfers

    def forecasts(self, today: date, facility_id: str | None = None) -> list[Forecast]:
        if facility_id is not None:
            self.require_facility(facility_id)
        forecasts, _ = self._snapshot(today)
        return [f for f in forecasts if facility_id is None or f.facility_id == facility_id]

    def transfers(self, today: date, facility_id: str | None = None) -> list[Transfer]:
        if facility_id is not None:
            self.require_facility(facility_id)
        _, transfers = self._snapshot(today)
        return [t for t in transfers if facility_id is None or facility_id in (t.from_facility_id, t.to_facility_id)]

    def approved_transfers(self) -> list[TransferRecord]:
        """Audit log of approved transfers, newest first."""
        with self._lock:
            return list(reversed(self._approved))

    # ----------------------------------------------------------------- writes
    def approve_transfer(self, transfer_id: str, quantity: int | None, approved_by: str, today: date) -> TransferRecord:
        """Execute a current proposal: re-check its constraints, then move the stock.

        The plan is recomputed from live stock first, so a stale or tampered
        proposal (wrong id, too many units) is rejected rather than applied.
        """
        with self._lock:
            proposal = self._current_proposal(transfer_id, today)
            qty = proposal.quantity if quantity is None else quantity
            if qty > proposal.quantity:
                raise TransferRejectedError(f"At most {proposal.quantity} {proposal.unit}s can be moved safely.")
            self._move_stock(proposal, qty)
            record = TransferRecord(
                transfer_id=proposal.id,
                medicine_id=proposal.medicine_id,
                medicine_name=proposal.medicine_name,
                unit=proposal.unit,
                from_facility_id=proposal.from_facility_id,
                from_facility_name=proposal.from_facility_name,
                to_facility_id=proposal.to_facility_id,
                to_facility_name=proposal.to_facility_name,
                quantity=qty,
                approved_by=approved_by,
                approved_on=today,
            )
            self._approved.append(record)
            self._cache = None
            return record

    def _current_proposal(self, transfer_id: str, today: date) -> Transfer:
        proposal = next((t for t in self._snapshot(today)[1] if t.id == transfer_id), None)
        if proposal is None:
            raise TransferRejectedError("This transfer is no longer proposed. Refresh to see current proposals.")
        return proposal

    def _move_stock(self, proposal: Transfer, qty: int) -> None:
        donor_key = (proposal.from_facility_id, proposal.medicine_id)
        receiver_key = (proposal.to_facility_id, proposal.medicine_id)
        donor, receiver = self._items[donor_key], self._items[receiver_key]
        # The receiver's batch is now mixed; keep the earlier expiry to stay on the safe side.
        expiries = [d for d in (donor.expiry_days, receiver.expiry_days) if d is not None]
        self._items[donor_key] = donor.model_copy(update={"stock": donor.stock - qty})
        self._items[receiver_key] = receiver.model_copy(
            update={"stock": receiver.stock + qty, "expiry_days": min(expiries) if expiries else None}
        )

    def record(self, facility_id: str, update: StockUpdate) -> StockItem:
        """Apply a daily register entry: received stock is added, consumption is subtracted and logged."""
        self.require_facility(facility_id)
        key = (facility_id, update.medicine_id)
        with self._lock:
            item = self._items.get(key)
            if item is None:
                raise UnknownEntityError(f"Medicine '{update.medicine_id}' is not stocked at '{facility_id}'")
            consumed = min(update.consumed, item.stock + update.received)
            history = [*item.daily_usage, consumed][-MAX_HISTORY_DAYS:]
            updated = item.model_copy(
                update={
                    "stock": item.stock + update.received - consumed,
                    "on_order": max(0, item.on_order - update.received),
                    "daily_usage": history,
                }
            )
            self._items[key] = updated
            self._cache = None
            return updated
