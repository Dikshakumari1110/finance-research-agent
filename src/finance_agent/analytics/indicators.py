"""Deterministic technical indicators.

These functions are pure (no I/O, no randomness), which makes them trivial to
unit test and guarantees the numbers in a report are reproducible. Percentages
are returned in percent units (``12.5`` means 12.5 %).
"""

from __future__ import annotations

import math
import statistics
from collections.abc import Sequence

from finance_agent.schemas.market import PriceMetrics, PricePoint, TrendLabel

TRADING_DAYS_PER_YEAR = 252
WINDOW_1W = 5
WINDOW_1M = 21
WINDOW_3M = 63


def pct_change(start: float, end: float) -> float | None:
    """Percentage change from ``start`` to ``end``; ``None`` if ``start`` is zero."""
    if start == 0:
        return None
    return (end / start - 1.0) * 100.0


def period_return(closes: Sequence[float], periods: int) -> float | None:
    """Return over the last ``periods`` sessions, or ``None`` if history is too short."""
    if periods <= 0 or len(closes) <= periods:
        return None
    return pct_change(closes[-periods - 1], closes[-1])


def simple_moving_average(values: Sequence[float], window: int) -> float | None:
    """Arithmetic mean of the last ``window`` values."""
    if window <= 0 or len(values) < window:
        return None
    return sum(values[-window:]) / window


def relative_strength_index(closes: Sequence[float], period: int = 14) -> float | None:
    """Wilder's RSI over ``period`` sessions (0-100)."""
    if len(closes) <= period:
        return None
    deltas = [closes[i] - closes[i - 1] for i in range(1, len(closes))]
    gains = [max(delta, 0.0) for delta in deltas]
    losses = [max(-delta, 0.0) for delta in deltas]

    avg_gain = sum(gains[:period]) / period
    avg_loss = sum(losses[:period]) / period
    for gain, loss in zip(gains[period:], losses[period:], strict=True):
        avg_gain = (avg_gain * (period - 1) + gain) / period
        avg_loss = (avg_loss * (period - 1) + loss) / period

    if avg_loss == 0:
        return 100.0 if avg_gain > 0 else 50.0
    relative_strength = avg_gain / avg_loss
    return 100.0 - (100.0 / (1.0 + relative_strength))


def daily_returns(closes: Sequence[float]) -> list[float]:
    """Simple daily returns as fractions."""
    return [closes[i] / closes[i - 1] - 1.0 for i in range(1, len(closes)) if closes[i - 1] != 0]


def annualized_volatility(closes: Sequence[float]) -> float | None:
    """Annualised standard deviation of daily returns, in percent."""
    returns = daily_returns(closes)
    if len(returns) < 2:
        return None
    return statistics.stdev(returns) * math.sqrt(TRADING_DAYS_PER_YEAR) * 100.0


def max_drawdown(closes: Sequence[float]) -> float | None:
    """Largest peak-to-trough decline in percent (a negative number, or 0)."""
    if not closes:
        return None
    peak = closes[0]
    worst = 0.0
    for price in closes:
        peak = max(peak, price)
        if peak > 0:
            worst = min(worst, (price / peak - 1.0) * 100.0)
    return worst


def classify_trend(
    last_close: float, sma_short: float | None, sma_long: float | None
) -> TrendLabel:
    """Classify the trend from price vs. short and long moving averages."""
    if sma_short is None or sma_long is None:
        return "insufficient_data"
    if last_close > sma_short > sma_long:
        return "uptrend"
    if last_close < sma_short < sma_long:
        return "downtrend"
    return "sideways"


def compute_price_metrics(points: Sequence[PricePoint]) -> PriceMetrics:
    """Compute every price metric used in reports from chronological daily bars.

    Raises:
        ValueError: if ``points`` is empty.
    """
    if not points:
        raise ValueError("At least one price point is required")

    ordered = sorted(points, key=lambda point: point.day)
    closes = [point.close for point in ordered]
    volumes = [float(point.volume) for point in ordered]
    last = ordered[-1]
    sma_20 = simple_moving_average(closes, 20)
    sma_50 = simple_moving_average(closes, 50)

    return PriceMetrics(
        last_close=last.close,
        last_date=last.day,
        change_1d_pct=_round(period_return(closes, 1)),
        return_1w_pct=_round(period_return(closes, WINDOW_1W)),
        return_1m_pct=_round(period_return(closes, WINDOW_1M)),
        return_3m_pct=_round(period_return(closes, WINDOW_3M)),
        sma_20=_round(sma_20),
        sma_50=_round(sma_50),
        rsi_14=_round(relative_strength_index(closes, 14)),
        volatility_annualized_pct=_round(annualized_volatility(closes)),
        max_drawdown_pct=_round(max_drawdown(closes)),
        period_high=max(point.high for point in ordered),
        period_low=min(point.low for point in ordered),
        average_volume_20d=_round(simple_moving_average(volumes, 20), 0),
        observations=len(ordered),
        trend=classify_trend(last.close, sma_20, sma_50),
    )


def _round(value: float | None, digits: int = 2) -> float | None:
    return None if value is None else round(value, digits)
