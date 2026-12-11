"""Alpha Vantage market-data client used by the Data agent.

Design notes
------------
* **Quota-aware.** The free tier allows roughly 25 requests per day and a few
  per minute, so responses are cached (TTL) and requests are spaced out.
* **Honest errors.** Alpha Vantage answers HTTP 200 even for errors and signals
  problems through ``"Error Message"``, ``"Note"`` or ``"Information"`` keys.
  These are translated into typed exceptions.
* **Retries** with exponential backoff apply to network failures and 5xx
  responses only; quota errors are never retried.
"""

from __future__ import annotations

from datetime import date, datetime
from typing import Any, Protocol

import httpx
from tenacity import (
    AsyncRetrying,
    retry_if_exception,
    stop_after_attempt,
    wait_exponential,
)

from finance_agent.config import AlphaVantageSettings
from finance_agent.exceptions import (
    ConfigurationError,
    ExternalServiceError,
    RateLimitError,
    SymbolNotFoundError,
)
from finance_agent.integrations.cache import RequestSpacer, TTLCache
from finance_agent.logging_config import get_logger
from finance_agent.schemas.market import Fundamentals, Headline, NewsSentiment, PricePoint

logger = get_logger(__name__)

PROVIDER = "alpha_vantage"
_MISSING = frozenset({"", "none", "-", "n/a", "null"})


class MarketDataProvider(Protocol):
    """Interface the market-data service depends on."""

    async def get_daily_series(self, symbol: str) -> list[PricePoint]: ...

    async def get_company_overview(self, symbol: str) -> Fundamentals: ...

    async def get_news_sentiment(self, symbol: str, *, limit: int = 50) -> NewsSentiment: ...

    async def aclose(self) -> None: ...


def _is_retryable(exc: BaseException) -> bool:
    if isinstance(exc, httpx.TransportError):
        return True
    return isinstance(exc, httpx.HTTPStatusError) and exc.response.status_code >= 500


class AlphaVantageClient:
    """Async client for the subset of Alpha Vantage used by this project."""

    def __init__(
        self,
        settings: AlphaVantageSettings,
        *,
        http_client: httpx.AsyncClient | None = None,
    ) -> None:
        if not settings.is_configured:
            raise ConfigurationError("ALPHA_VANTAGE_API_KEY is not set.")
        assert settings.api_key is not None
        self._settings = settings
        self._api_key = settings.api_key.get_secret_value()
        self._http = http_client or httpx.AsyncClient(timeout=settings.timeout_seconds)
        self._owns_http = http_client is None
        self._cache: TTLCache[dict[str, Any]] = TTLCache(settings.cache_ttl_seconds)
        self._spacer = RequestSpacer(settings.min_request_interval_seconds)

    # ------------------------------------------------------------------ #
    # Public API
    # ------------------------------------------------------------------ #
    async def get_daily_series(self, symbol: str) -> list[PricePoint]:
        """Return daily OHLCV bars in chronological order (oldest first).

        Uses ``outputsize=compact`` (latest ~100 sessions), which the free
        tier supports.
        """
        payload = await self._request(
            {"function": "TIME_SERIES_DAILY", "symbol": symbol, "outputsize": "compact"},
            symbol=symbol,
        )
        series = payload.get("Time Series (Daily)")
        if not isinstance(series, dict) or not series:
            raise SymbolNotFoundError(
                f"No daily price data returned for '{symbol}'", details={"symbol": symbol}
            )
        points = [
            PricePoint(
                day=date.fromisoformat(day),
                open=float(bar["1. open"]),
                high=float(bar["2. high"]),
                low=float(bar["3. low"]),
                close=float(bar["4. close"]),
                volume=int(float(bar["5. volume"])),
            )
            for day, bar in series.items()
        ]
        points.sort(key=lambda point: point.day)
        return points

    async def get_company_overview(self, symbol: str) -> Fundamentals:
        """Return company profile, valuation ratios and margins.

        Ratio-type fields (margins, yields, growth) are fractions, e.g. ``0.25``
        means 25 %.
        """
        data = await self._request({"function": "OVERVIEW", "symbol": symbol}, symbol=symbol)
        if not data.get("Symbol"):
            raise SymbolNotFoundError(
                f"No company overview available for '{symbol}'", details={"symbol": symbol}
            )
        return Fundamentals(
            symbol=data["Symbol"],
            name=_to_str(data.get("Name")),
            description=_to_str(data.get("Description")),
            exchange=_to_str(data.get("Exchange")),
            currency=_to_str(data.get("Currency")),
            country=_to_str(data.get("Country")),
            sector=_to_str(data.get("Sector")),
            industry=_to_str(data.get("Industry")),
            market_capitalization=_to_float(data.get("MarketCapitalization")),
            pe_ratio=_to_float(data.get("PERatio")),
            forward_pe=_to_float(data.get("ForwardPE")),
            peg_ratio=_to_float(data.get("PEGRatio")),
            price_to_book=_to_float(data.get("PriceToBookRatio")),
            eps=_to_float(data.get("EPS")),
            dividend_yield=_to_float(data.get("DividendYield")),
            profit_margin=_to_float(data.get("ProfitMargin")),
            operating_margin=_to_float(data.get("OperatingMarginTTM")),
            return_on_equity=_to_float(data.get("ReturnOnEquityTTM")),
            revenue_ttm=_to_float(data.get("RevenueTTM")),
            quarterly_revenue_growth_yoy=_to_float(data.get("QuarterlyRevenueGrowthYOY")),
            quarterly_earnings_growth_yoy=_to_float(data.get("QuarterlyEarningsGrowthYOY")),
            beta=_to_float(data.get("Beta")),
            week_52_high=_to_float(data.get("52WeekHigh")),
            week_52_low=_to_float(data.get("52WeekLow")),
            analyst_target_price=_to_float(data.get("AnalystTargetPrice")),
        )

    async def get_news_sentiment(self, symbol: str, *, limit: int = 50) -> NewsSentiment:
        """Aggregate ticker-specific news sentiment, weighted by relevance."""
        data = await self._request(
            {"function": "NEWS_SENTIMENT", "tickers": symbol, "limit": str(limit)}, symbol=symbol
        )
        feed = data.get("feed") or []
        weighted_total = 0.0
        weight_sum = 0.0
        headlines: list[Headline] = []
        for article in feed:
            ticker_score = next(
                (
                    entry
                    for entry in article.get("ticker_sentiment", [])
                    if str(entry.get("ticker", "")).upper() == symbol.upper()
                ),
                None,
            )
            score = _to_float(ticker_score.get("ticker_sentiment_score")) if ticker_score else None
            relevance = _to_float(ticker_score.get("relevance_score")) if ticker_score else None
            if score is not None:
                weight = relevance if relevance and relevance > 0 else 0.1
                weighted_total += score * weight
                weight_sum += weight
            if len(headlines) < 5 and article.get("title") and article.get("url"):
                headlines.append(
                    Headline(
                        title=str(article["title"]),
                        url=str(article["url"]),
                        source=_to_str(article.get("source")),
                        published_at=_parse_av_timestamp(article.get("time_published")),
                        sentiment_score=score,
                        sentiment_label=(
                            _to_str(ticker_score.get("ticker_sentiment_label"))
                            if ticker_score
                            else None
                        ),
                    )
                )
        average = round(weighted_total / weight_sum, 4) if weight_sum else None
        return NewsSentiment(
            article_count=len(feed),
            average_score=average,
            label=sentiment_label(average),
            headlines=headlines,
        )

    async def aclose(self) -> None:
        if self._owns_http:
            await self._http.aclose()

    # ------------------------------------------------------------------ #
    # Internals
    # ------------------------------------------------------------------ #
    async def _request(self, params: dict[str, str], *, symbol: str) -> dict[str, Any]:
        cache_key = "&".join(f"{k}={v}" for k, v in sorted(params.items()))
        cached = self._cache.get(cache_key)
        if cached is not None:
            logger.debug("Alpha Vantage cache hit", extra={"key": cache_key})
            return cached

        payload: dict[str, Any] = {}
        async for attempt in AsyncRetrying(
            stop=stop_after_attempt(self._settings.max_retries + 1),
            wait=wait_exponential(multiplier=0.5, min=0.5, max=8),
            retry=retry_if_exception(_is_retryable),
            reraise=True,
        ):
            with attempt:
                await self._spacer.wait()
                response = await self._http.get(
                    self._settings.base_url, params={**params, "apikey": self._api_key}
                )
                response.raise_for_status()
                payload = response.json()

        self._raise_for_payload_errors(payload, params["function"], symbol)
        self._cache.set(cache_key, payload)
        return payload

    @staticmethod
    def _raise_for_payload_errors(payload: Any, function: str, symbol: str) -> None:
        if not isinstance(payload, dict):
            raise ExternalServiceError(f"Unexpected {function} response type", provider=PROVIDER)
        if "Error Message" in payload:
            raise SymbolNotFoundError(
                f"Alpha Vantage does not recognise '{symbol}' for {function}",
                details={"symbol": symbol, "provider_message": payload["Error Message"]},
            )
        notice = payload.get("Note") or payload.get("Information")
        if notice:
            text = str(notice)
            lowered = text.lower()
            if "premium" in lowered and "rate limit" not in lowered:
                raise ExternalServiceError(
                    f"{function} requires a premium Alpha Vantage plan",
                    provider=PROVIDER,
                    details={"provider_message": text},
                )
            raise RateLimitError(
                "Alpha Vantage rate limit or daily quota reached",
                provider=PROVIDER,
                details={"provider_message": text},
            )


# --------------------------------------------------------------------------- #
# Parsing helpers
# --------------------------------------------------------------------------- #
def _to_float(value: Any) -> float | None:
    if value is None:
        return None
    if isinstance(value, int | float):
        return float(value)
    text = str(value).strip()
    if text.lower() in _MISSING:
        return None
    try:
        return float(text.rstrip("%"))
    except ValueError:
        return None


def _to_str(value: Any) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    return None if text.lower() in _MISSING else text


def _parse_av_timestamp(value: Any) -> datetime | None:
    """Parse Alpha Vantage's compact ``YYYYMMDDTHHMMSS`` timestamps."""
    if not value:
        return None
    for fmt in ("%Y%m%dT%H%M%S", "%Y%m%dT%H%M"):
        try:
            return datetime.strptime(str(value), fmt)
        except ValueError:
            continue
    return None


def sentiment_label(score: float | None) -> str:
    """Map a sentiment score to Alpha Vantage's documented label buckets."""
    if score is None:
        return "Neutral"
    if score <= -0.35:
        return "Bearish"
    if score <= -0.15:
        return "Somewhat-Bearish"
    if score < 0.15:
        return "Neutral"
    if score < 0.35:
        return "Somewhat-Bullish"
    return "Bullish"
