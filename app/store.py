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
from app.models import Facility, Forecast, Medicine, StockItem, StockUpdate, Transfer
from app.redistribution import plan_transfers

DATA_FILE = Path(__file__).parent / "data" / "sample_inventory.json"
MAX_HISTORY_DAYS = 56


class UnknownEntityError(KeyError):
    """Raised when a facility or medicine id does not exist."""


def _synthetic_history(seed: str, base: float, trend: float, days: int) -> list[int]:
    """Deterministic, noisy daily usage with a linear trend."""
    rng = random.Random(seed)  # noqa: S311 - demo data only, not security-sensitive
    span = max(days - 1, 1)
    return [max(0, round(base * (1 + trend * i / span) * rng.uniform(0.75, 1.25))) for i in range(days)]


class InventoryStore:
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
        self._lock = threading.Lock()
        self._cache: tuple[date, list[Forecast], list[Transfer]] | None = None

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

    # ----------------------------------------------------------------- writes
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
