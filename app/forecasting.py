"""Demand forecasting and stockout-risk classification.

Pure functions only (no I/O) so the core decision logic is easy to test.

Method
------
* Daily demand: exponentially weighted moving average (EWMA) of recent usage,
  so a sudden rise (e.g. a diarrhoea outbreak) shows up within days.
* Safety stock: ``z * sigma * sqrt(lead_time)``. Essential medicines use a
  98% service level (z = 2.05), others 95% (z = 1.65).
* Reorder point: ``demand * lead_time + safety_stock``.
* Order-up-to level: ``demand * (lead_time + review_period) + safety_stock``.
* Expiry: stock that cannot be consumed before it expires is *not usable*.
  Days of cover, risk and order quantities are all based on usable stock,
  so a shelf full of soon-to-expire medicine is not mistaken for safety.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import date, timedelta
from statistics import fmean, pstdev

from app.models import Facility, Forecast, Medicine, RiskLevel, StockItem

EWMA_ALPHA = 0.3
Z_ESSENTIAL = 2.05
Z_STANDARD = 1.65
TREND_THRESHOLD = 0.15  # +/-15% change between recent and earlier demand
RECENT_WINDOW_DAYS = 7
MIN_TREND_DAYS = 14
EXPIRY_SOON_DAYS = 30


@dataclass(frozen=True)
class _StockPlan:
    avg_demand: float
    safety_stock: int
    reorder_point: int
    recommended_order: int
    expiring_waste: int
    usable_stock: int
    days_left: float | None


def ewma(values: list[int] | list[float], alpha: float = EWMA_ALPHA) -> float:
    """Exponentially weighted moving average; 0.0 for an empty series."""
    if not values:
        return 0.0
    avg = float(values[0])
    for value in values[1:]:
        avg = alpha * value + (1 - alpha) * avg
    return avg


def demand_trend(values: list[int]) -> str:
    """Compare the last 7 days with the period before to label the trend."""
    if len(values) < MIN_TREND_DAYS:
        return "stable"
    recent, earlier = fmean(values[-RECENT_WINDOW_DAYS:]), fmean(values[:-RECENT_WINDOW_DAYS])
    if earlier == 0:
        return "rising" if recent > 0 else "stable"
    change = (recent - earlier) / earlier
    if change > TREND_THRESHOLD:
        return "rising"
    if change < -TREND_THRESHOLD:
        return "falling"
    return "stable"


def classify_risk(
    stock: int,
    on_order: int,
    avg_demand: float,
    days_to_stockout: float | None,
    lead_time: int,
    reorder_point: int,
    review_period: int,
) -> RiskLevel:
    """Decide how urgent the stock position is.

    Pending orders are assumed to arrive at the end of the lead time, so they
    cannot prevent a stockout that happens before then.
    """
    if avg_demand <= 0:
        return RiskLevel.OK
    if stock == 0 or (days_to_stockout is not None and days_to_stockout < lead_time):
        return RiskLevel.CRITICAL
    if stock + on_order <= reorder_point:
        return RiskLevel.HIGH
    if days_to_stockout is not None and days_to_stockout <= lead_time + review_period:
        return RiskLevel.MEDIUM
    return RiskLevel.OK


def _reason(risk: RiskLevel, plan: _StockPlan, lead: int, trend: str, unit: str) -> str:
    days = plan.days_left
    parts: list[str] = []
    if days is None:
        parts.append("No recent demand recorded.")
    elif days == 0:
        parts.append("Out of stock now.")
    else:
        parts.append(f"About {days:.0f} days of stock left; resupply takes {lead} days.")
    if risk is RiskLevel.CRITICAL and days:
        parts.append("Stock runs out before a new order can arrive.")
    elif risk is RiskLevel.HIGH:
        parts.append("Stock including pending orders is below the reorder point.")
    if trend == "rising":
        parts.append("Demand is rising.")
    if plan.expiring_waste:
        parts.append(f"About {plan.expiring_waste} {unit}s may expire before use.")
    return " ".join(parts)


def expiring_waste(stock: int, avg_demand: float, expiry_days: int | None) -> int:
    """Units that will still be on the shelf when the batch expires."""
    if expiry_days is None or stock == 0:
        return 0
    if expiry_days == 0:
        return stock
    if avg_demand <= 0:
        return 0
    return max(0, math.floor(stock - avg_demand * expiry_days))


def expiry_action(stock: int, waste: int, expiry_days: int | None, unit: str) -> str | None:
    """Recommended inventory action to avoid wastage, or None if nothing is needed."""
    if expiry_days is None or stock == 0:
        return None
    if expiry_days == 0:
        return "Expired: remove from use and record as wastage."
    if waste:
        return (
            f"{waste} {unit}s will expire before use: issue this batch first (FEFO), "
            "transfer the excess to a facility that needs it, and reduce the next order."
        )
    if expiry_days <= EXPIRY_SOON_DAYS:
        return f"Expires within {expiry_days} days: issue this batch first (FEFO)."
    return None


def _compute_stock_plan(item: StockItem, essential: bool, review_period: int) -> _StockPlan:
    """Compute demand, expiry-adjusted usable stock, safety stock, and order targets."""
    usage = item.daily_usage
    avg = ewma(usage)
    sigma = pstdev(usage) if len(usage) > 1 else 0.0
    z = Z_ESSENTIAL if essential else Z_STANDARD
    lead = item.lead_time_days

    waste = expiring_waste(item.stock, avg, item.expiry_days)
    usable = item.stock - waste
    safety = math.ceil(z * sigma * math.sqrt(lead)) if avg > 0 else 0
    reorder_point = math.ceil(avg * lead) + safety
    order_up_to = avg * (lead + review_period) + safety
    recommended = max(0, math.ceil(order_up_to - usable - item.on_order)) if avg > 0 else 0
    days = round(usable / avg, 1) if avg > 0 else None
    return _StockPlan(avg, safety, reorder_point, recommended, waste, usable, days)


def forecast_item(
    item: StockItem,
    medicine: Medicine,
    facility: Facility,
    today: date,
    review_period: int,
) -> Forecast:
    """Build the full forecast and recommendation for one stock item."""
    plan = _compute_stock_plan(item, medicine.essential, review_period)
    lead = item.lead_time_days
    stockout_date = today + timedelta(days=math.floor(plan.days_left)) if plan.days_left is not None else None
    expiry_date = today + timedelta(days=item.expiry_days) if item.expiry_days is not None else None
    trend = demand_trend(item.daily_usage)
    risk = classify_risk(
        plan.usable_stock,
        item.on_order,
        plan.avg_demand,
        plan.days_left,
        lead,
        plan.reorder_point,
        review_period,
    )

    return Forecast(
        facility_id=facility.id,
        facility_name=facility.name,
        medicine_id=medicine.id,
        medicine_name=medicine.name,
        unit=medicine.unit,
        essential=medicine.essential,
        cold_chain=medicine.cold_chain,
        stock=item.stock,
        on_order=item.on_order,
        lead_time_days=lead,
        avg_daily_demand=round(plan.avg_demand, 2),
        trend=trend,
        days_to_stockout=plan.days_left,
        stockout_date=stockout_date,
        safety_stock=plan.safety_stock,
        reorder_point=plan.reorder_point,
        recommended_order=plan.recommended_order,
        expiring_waste=plan.expiring_waste,
        usable_stock=plan.usable_stock,
        days_to_expiry=item.expiry_days,
        expiry_date=expiry_date,
        expiry_action=expiry_action(item.stock, plan.expiring_waste, item.expiry_days, medicine.unit),
        risk=risk,
        reason=_reason(risk, plan, lead, trend, medicine.unit),
    )


def priority_key(f: Forecast) -> tuple[int, int, float]:
    """Sort key: most urgent risk first, essential medicines first, then fewest days left."""
    days = f.days_to_stockout if f.days_to_stockout is not None else math.inf
    return (f.risk.rank, 0 if f.essential else 1, days)
