"""Builds :class:`MarketSnapshot` objects from a market-data provider."""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable
from typing import TypeVar

from finance_agent.analytics import compute_price_metrics
from finance_agent.exceptions import FinanceAgentError, RateLimitError, SymbolNotFoundError
from finance_agent.integrations.alpha_vantage import MarketDataProvider
from finance_agent.logging_config import get_logger
from finance_agent.schemas.common import normalize_ticker
from finance_agent.schemas.market import Fundamentals, MarketSnapshot, NewsSentiment, PriceMetrics

logger = get_logger(__name__)

T = TypeVar("T")


class MarketDataService:
    """Fetches and combines price history, fundamentals and news sentiment.

    Partial failures are tolerated: if fundamentals are unavailable but prices
    are, the snapshot is returned with a warning. Only when *nothing* could be
    retrieved is an error raised.
    """

    def __init__(self, provider: MarketDataProvider, *, include_news: bool = False) -> None:
        self._provider = provider
        self._include_news = include_news

    async def get_snapshot(
        self, ticker: str, *, include_news: bool | None = None
    ) -> MarketSnapshot:
        symbol = normalize_ticker(ticker)
        want_news = self._include_news if include_news is None else include_news

        calls: list[Awaitable[object]] = [
            self._price_metrics(symbol),
            self._provider.get_company_overview(symbol),
        ]
        if want_news:
            calls.append(self._provider.get_news_sentiment(symbol))

        results: list[object] = list(await asyncio.gather(*calls, return_exceptions=True))
        price_result, fundamentals_result = results[0], results[1]
        news_result = results[2] if want_news else None

        warnings: list[str] = []
        price = _unwrap(price_result, PriceMetrics, "price history", warnings)
        fundamentals = _unwrap(fundamentals_result, Fundamentals, "fundamentals", warnings)
        news = (
            _unwrap(news_result, NewsSentiment, "news sentiment", warnings) if want_news else None
        )

        if price is None and fundamentals is None:
            errors = [r for r in (price_result, fundamentals_result) if isinstance(r, Exception)]
            if any(isinstance(error, RateLimitError) for error in errors):
                raise next(error for error in errors if isinstance(error, RateLimitError))
            if errors and all(isinstance(error, SymbolNotFoundError) for error in errors):
                raise SymbolNotFoundError(
                    f"No market data found for '{symbol}'", details={"symbol": symbol}
                )
            if errors and isinstance(errors[0], FinanceAgentError):
                raise errors[0]
            raise SymbolNotFoundError(f"No market data found for '{symbol}'")

        snapshot = MarketSnapshot(
            ticker=symbol,
            price=price,
            fundamentals=fundamentals,
            news_sentiment=news,
            warnings=warnings,
        )
        logger.info(
            "Market snapshot built",
            extra={"ticker": symbol, "has_price": price is not None, "warnings": len(warnings)},
        )
        return snapshot

    async def _price_metrics(self, symbol: str) -> PriceMetrics:
        points = await self._provider.get_daily_series(symbol)
        return compute_price_metrics(points)


def _unwrap(result: object, expected: type[T], label: str, warnings: list[str]) -> T | None:
    """Return ``result`` if it is the expected type, otherwise record a warning."""
    if isinstance(result, expected):
        return result
    if isinstance(result, BaseException):
        message = getattr(result, "message", None) or str(result) or type(result).__name__
        warnings.append(f"{label} unavailable: {message}")
        logger.warning("Market data component failed", extra={"component": label, "error": message})
    return None
