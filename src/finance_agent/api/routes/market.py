"""Direct access to the market-data service used by the Data agent."""

from __future__ import annotations

from fastapi import APIRouter, Depends, Query

from finance_agent.api.dependencies import get_market_service
from finance_agent.exceptions import ValidationFailedError
from finance_agent.schemas.common import normalize_ticker
from finance_agent.schemas.market import MarketSnapshot
from finance_agent.services.market_data import MarketDataService

router = APIRouter(prefix="/market", tags=["market data"])


@router.get("/{ticker}", response_model=MarketSnapshot, summary="Market snapshot for a ticker")
async def market_snapshot(
    ticker: str,
    include_news: bool = Query(False, description="Adds one NEWS_SENTIMENT request."),
    service: MarketDataService = Depends(get_market_service),
) -> MarketSnapshot:
    """Price metrics, fundamentals and (optionally) news sentiment.

    Each call uses 2-3 Alpha Vantage requests; results are cached for
    `ALPHA_VANTAGE_CACHE_TTL_SECONDS`.
    """
    try:
        symbol = normalize_ticker(ticker)
    except ValueError as exc:
        raise ValidationFailedError(str(exc), details={"ticker": ticker}) from exc
    return await service.get_snapshot(symbol, include_news=include_news)
