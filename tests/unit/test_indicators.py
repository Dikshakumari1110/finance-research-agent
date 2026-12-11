from __future__ import annotations

import pytest

from finance_agent.analytics.indicators import (
    annualized_volatility,
    classify_trend,
    compute_price_metrics,
    daily_returns,
    max_drawdown,
    pct_change,
    period_return,
    relative_strength_index,
    simple_moving_average,
)
from tests.fakes import synthetic_series


class TestBasicReturns:
    def test_pct_change(self) -> None:
        assert pct_change(100, 110) == pytest.approx(10.0)
        assert pct_change(100, 90) == pytest.approx(-10.0)

    def test_pct_change_from_zero_is_undefined(self) -> None:
        assert pct_change(0, 10) is None

    def test_period_return_uses_the_last_n_sessions(self) -> None:
        closes = [100, 101, 102, 103, 104, 110]
        assert period_return(closes, 1) == pytest.approx((110 / 104 - 1) * 100)
        assert period_return(closes, 5) == pytest.approx(10.0)

    def test_period_return_requires_enough_history(self) -> None:
        assert period_return([100, 101], 5) is None
        assert period_return([100, 101], 0) is None

    def test_daily_returns(self) -> None:
        assert daily_returns([100, 110, 99]) == pytest.approx([0.1, -0.1])


class TestMovingAverages:
    def test_sma(self) -> None:
        assert simple_moving_average([1, 2, 3, 4, 5], 5) == pytest.approx(3.0)
        assert simple_moving_average([1, 2, 3, 4, 5], 2) == pytest.approx(4.5)

    def test_sma_insufficient_history(self) -> None:
        assert simple_moving_average([1, 2], 3) is None


class TestRSI:
    def test_only_gains_gives_100(self) -> None:
        assert relative_strength_index([float(i) for i in range(1, 30)]) == pytest.approx(100.0)

    def test_only_losses_gives_0(self) -> None:
        assert relative_strength_index([float(i) for i in range(30, 1, -1)]) == pytest.approx(0.0)

    def test_flat_prices_are_neutral(self) -> None:
        assert relative_strength_index([10.0] * 20) == pytest.approx(50.0)

    def test_value_is_bounded(self) -> None:
        closes = [point.close for point in synthetic_series()]
        rsi = relative_strength_index(closes)
        assert rsi is not None
        assert 0 <= rsi <= 100

    def test_insufficient_history(self) -> None:
        assert relative_strength_index([1.0] * 10, period=14) is None


class TestRisk:
    def test_volatility_of_constant_series_is_zero(self) -> None:
        assert annualized_volatility([50.0] * 30) == pytest.approx(0.0)

    def test_volatility_is_annualised(self) -> None:
        closes = [100.0, 101.0] * 20
        daily = daily_returns(closes)
        import math
        import statistics

        expected = statistics.stdev(daily) * math.sqrt(252) * 100
        assert annualized_volatility(closes) == pytest.approx(expected)

    def test_max_drawdown(self) -> None:
        assert max_drawdown([100, 120, 90, 130, 117]) == pytest.approx(-25.0)

    def test_max_drawdown_monotonic_rise_is_zero(self) -> None:
        assert max_drawdown([1, 2, 3, 4]) == pytest.approx(0.0)

    def test_max_drawdown_empty(self) -> None:
        assert max_drawdown([]) is None


class TestTrend:
    @pytest.mark.parametrize(
        ("last", "short", "long", "expected"),
        [
            (110, 105, 100, "uptrend"),
            (90, 95, 100, "downtrend"),
            (100, 105, 100, "sideways"),
            (100, None, 100, "insufficient_data"),
        ],
    )
    def test_classify_trend(
        self, last: float, short: float | None, long: float | None, expected: str
    ) -> None:
        assert classify_trend(last, short, long) == expected


class TestComputePriceMetrics:
    def test_uptrend_series(self) -> None:
        points = synthetic_series(start_price=100, drift=0.004)
        metrics = compute_price_metrics(points)
        assert metrics.observations == 100
        assert metrics.last_date == points[-1].day
        assert metrics.last_close == points[-1].close
        assert metrics.return_3m_pct is not None
        assert metrics.return_3m_pct > 0
        assert metrics.trend == "uptrend"
        assert metrics.period_high >= metrics.last_close >= metrics.period_low
        assert metrics.average_volume_20d is not None

    def test_order_independent(self) -> None:
        points = synthetic_series()
        assert compute_price_metrics(list(reversed(points))) == compute_price_metrics(points)

    def test_short_history_leaves_long_windows_empty(self) -> None:
        metrics = compute_price_metrics(synthetic_series(days=10))
        assert metrics.sma_50 is None
        assert metrics.return_3m_pct is None
        assert metrics.trend == "insufficient_data"

    def test_requires_data(self) -> None:
        with pytest.raises(ValueError, match="At least one"):
            compute_price_metrics([])
