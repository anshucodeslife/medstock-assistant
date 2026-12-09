from datetime import date

import pytest

from app.forecasting import classify_risk, demand_trend, ewma, forecast_item, priority_key
from app.models import Facility, Medicine, RiskLevel, StockItem

TODAY = date(2026, 12, 8)
FAC = Facility(id="f1", name="Test PHC", kind="PHC", district="D", lat=20.0, lon=73.0)
ESSENTIAL = Medicine(id="m1", name="ORS", unit="sachet", essential=True)
NON_ESSENTIAL = Medicine(id="m2", name="Cetirizine 10 mg", unit="tablet", essential=False)


def item(stock: int, usage: list[int], lead: int = 10, on_order: int = 0, expiry: int | None = None) -> StockItem:
    return StockItem(
        facility_id="f1",
        medicine_id="m1",
        stock=stock,
        on_order=on_order,
        lead_time_days=lead,
        expiry_days=expiry,
        daily_usage=usage,
    )


class TestEwma:
    def test_empty_is_zero(self) -> None:
        assert ewma([]) == 0.0

    def test_constant_series(self) -> None:
        assert ewma([10] * 20) == pytest.approx(10)

    def test_reacts_to_recent_spike(self) -> None:
        assert ewma([10] * 20 + [30] * 5) > 20


class TestTrend:
    @pytest.mark.parametrize(
        "usage,expected",
        [
            ([10] * 28, "stable"),
            ([10] * 21 + [20] * 7, "rising"),
            ([20] * 21 + [5] * 7, "falling"),
            ([5] * 5, "stable"),
        ],
    )
    def test_labels(self, usage: list[int], expected: str) -> None:
        assert demand_trend(usage) == expected

    def test_rising_from_zero(self) -> None:
        assert demand_trend([0] * 21 + [3] * 7) == "rising"


class TestClassifyRisk:
    def test_no_demand_is_ok_even_if_empty(self) -> None:
        assert classify_risk(0, 0, 0.0, None, 10, 0, 14) is RiskLevel.OK

    def test_out_of_stock_is_critical(self) -> None:
        assert classify_risk(0, 100, 5.0, 0.0, 10, 60, 14) is RiskLevel.CRITICAL

    def test_runs_out_before_lead_time_is_critical(self) -> None:
        assert classify_risk(40, 500, 10.0, 4.0, 10, 120, 14) is RiskLevel.CRITICAL

    def test_below_reorder_point_is_high(self) -> None:
        assert classify_risk(110, 0, 10.0, 11.0, 10, 120, 14) is RiskLevel.HIGH

    def test_pending_order_lowers_to_medium(self) -> None:
        assert classify_risk(110, 100, 10.0, 11.0, 10, 120, 14) is RiskLevel.MEDIUM

    def test_plenty_is_ok(self) -> None:
        assert classify_risk(1000, 0, 10.0, 100.0, 10, 120, 14) is RiskLevel.OK


class TestForecastItem:
    def test_stable_demand_numbers(self) -> None:
        f = forecast_item(item(300, [10] * 28), ESSENTIAL, FAC, TODAY, 14)
        assert f.avg_daily_demand == pytest.approx(10)
        assert f.days_to_stockout == pytest.approx(30)
        assert f.stockout_date == date(2027, 1, 7)
        assert f.safety_stock == 0  # zero variance
        assert f.reorder_point == 100
        assert f.recommended_order == 0  # 10 * 24 = 240 < 300
        assert f.risk is RiskLevel.OK

    def test_critical_item_gets_order(self) -> None:
        f = forecast_item(item(30, [10] * 28), ESSENTIAL, FAC, TODAY, 14)
        assert f.risk is RiskLevel.CRITICAL
        assert f.recommended_order == 210
        assert "before a new order can arrive" in f.reason

    def test_essential_gets_more_safety_stock(self) -> None:
        usage = [5, 15] * 14
        ess = forecast_item(item(500, usage), ESSENTIAL, FAC, TODAY, 14)
        non = forecast_item(item(500, usage), NON_ESSENTIAL, FAC, TODAY, 14)
        assert ess.safety_stock > non.safety_stock > 0

    def test_on_order_reduces_recommendation(self) -> None:
        base = forecast_item(item(50, [10] * 28), ESSENTIAL, FAC, TODAY, 14)
        pending = forecast_item(item(50, [10] * 28, on_order=100), ESSENTIAL, FAC, TODAY, 14)
        assert base.recommended_order - pending.recommended_order == 100

    def test_expiring_waste(self) -> None:
        f = forecast_item(item(1000, [10] * 28, expiry=30), ESSENTIAL, FAC, TODAY, 14)
        assert f.expiring_waste == 700
        assert "expire" in f.reason

    def test_no_history(self) -> None:
        f = forecast_item(item(100, []), ESSENTIAL, FAC, TODAY, 14)
        assert f.days_to_stockout is None and f.risk is RiskLevel.OK and f.recommended_order == 0

    def test_priority_sorting(self) -> None:
        crit = forecast_item(item(30, [10] * 28), ESSENTIAL, FAC, TODAY, 14)
        ok = forecast_item(item(3000, [10] * 28), ESSENTIAL, FAC, TODAY, 14)
        none = forecast_item(item(10, []), NON_ESSENTIAL, FAC, TODAY, 14)
        assert sorted([ok, none, crit], key=priority_key)[0] is crit
