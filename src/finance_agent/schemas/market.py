"""Market-data models produced by the Data agent.

Every number in these models comes straight from Alpha Vantage or from the
deterministic indicator functions in :mod:`finance_agent.analytics`. The LLM
never generates figures; it only interprets them.
"""

from __future__ import annotations

from datetime import date, datetime
from typing import Literal

from pydantic import BaseModel, Field

from finance_agent.schemas.common import utc_now

TrendLabel = Literal["uptrend", "downtrend", "sideways", "insufficient_data"]


class PricePoint(BaseModel):
    """One daily OHLCV bar."""

    day: date
    open: float
    high: float
    low: float
    close: float
    volume: int


class PriceMetrics(BaseModel):
    """Technical metrics derived from the daily price history."""

    last_close: float
    last_date: date
    change_1d_pct: float | None = None
    return_1w_pct: float | None = None
    return_1m_pct: float | None = None
    return_3m_pct: float | None = None
    sma_20: float | None = None
    sma_50: float | None = None
    rsi_14: float | None = None
    volatility_annualized_pct: float | None = None
    max_drawdown_pct: float | None = None
    period_high: float
    period_low: float
    average_volume_20d: float | None = None
    observations: int = Field(description="Number of daily bars the metrics were computed from.")
    trend: TrendLabel = "insufficient_data"


class Fundamentals(BaseModel):
    """Company profile and valuation ratios (Alpha Vantage ``OVERVIEW``).

    Ratio-type fields (yields, margins, growth, ROE) are fractions: ``0.25`` = 25 %.
    """

    symbol: str
    name: str | None = None
    description: str | None = None
    exchange: str | None = None
    currency: str | None = None
    country: str | None = None
    sector: str | None = None
    industry: str | None = None
    market_capitalization: float | None = None
    pe_ratio: float | None = None
    forward_pe: float | None = None
    peg_ratio: float | None = None
    price_to_book: float | None = None
    eps: float | None = None
    dividend_yield: float | None = None
    profit_margin: float | None = None
    operating_margin: float | None = None
    return_on_equity: float | None = None
    revenue_ttm: float | None = None
    quarterly_revenue_growth_yoy: float | None = None
    quarterly_earnings_growth_yoy: float | None = None
    beta: float | None = None
    week_52_high: float | None = None
    week_52_low: float | None = None
    analyst_target_price: float | None = None


class Headline(BaseModel):
    title: str
    url: str
    source: str | None = None
    published_at: datetime | None = None
    sentiment_score: float | None = None
    sentiment_label: str | None = None


class NewsSentiment(BaseModel):
    """Aggregated ticker-level news sentiment (Alpha Vantage ``NEWS_SENTIMENT``)."""

    article_count: int
    average_score: float | None = Field(
        default=None, description="Relevance-weighted mean in [-1, 1]; positive is bullish."
    )
    label: str = "Neutral"
    headlines: list[Headline] = Field(default_factory=list)


class MarketSnapshot(BaseModel):
    """Everything the Data agent knows about one ticker."""

    ticker: str
    fetched_at: datetime = Field(default_factory=utc_now)
    price: PriceMetrics | None = None
    fundamentals: Fundamentals | None = None
    news_sentiment: NewsSentiment | None = None
    warnings: list[str] = Field(default_factory=list)

    @property
    def has_data(self) -> bool:
        return self.price is not None or self.fundamentals is not None
