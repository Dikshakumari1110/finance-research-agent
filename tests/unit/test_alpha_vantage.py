from __future__ import annotations

from collections.abc import AsyncIterator
from typing import Any

import httpx
import pytest
import respx

from finance_agent.config import AlphaVantageSettings
from finance_agent.exceptions import (
    ConfigurationError,
    ExternalServiceError,
    RateLimitError,
    SymbolNotFoundError,
)
from finance_agent.integrations.alpha_vantage import AlphaVantageClient, sentiment_label

BASE_URL = "https://www.alphavantage.co/query"

DAILY_PAYLOAD: dict[str, Any] = {
    "Meta Data": {"2. Symbol": "ACME"},
    "Time Series (Daily)": {
        "2026-12-09": {
            "1. open": "101.0",
            "2. high": "103.0",
            "3. low": "100.0",
            "4. close": "102.5",
            "5. volume": "1200000",
        },
        "2026-12-08": {
            "1. open": "99.0",
            "2. high": "101.5",
            "3. low": "98.5",
            "4. close": "101.0",
            "5. volume": "1100000",
        },
    },
}

OVERVIEW_PAYLOAD: dict[str, str] = {
    "Symbol": "ACME",
    "Name": "Acme Corporation",
    "Exchange": "NASDAQ",
    "Currency": "USD",
    "Sector": "TECHNOLOGY",
    "Industry": "SOFTWARE",
    "MarketCapitalization": "250000000000",
    "PERatio": "32.5",
    "ForwardPE": "None",
    "PEGRatio": "-",
    "DividendYield": "0.0045",
    "ProfitMargin": "0.24",
    "QuarterlyRevenueGrowthYOY": "0.12",
    "52WeekHigh": "160.0",
    "52WeekLow": "80.0",
    "Beta": "1.1",
}


@pytest.fixture
def av_settings() -> AlphaVantageSettings:
    return AlphaVantageSettings(
        api_key="test-key", min_request_interval_seconds=0, cache_ttl_seconds=60, max_retries=2
    )


@pytest.fixture
async def client(av_settings: AlphaVantageSettings) -> AsyncIterator[AlphaVantageClient]:
    av_client = AlphaVantageClient(av_settings)
    yield av_client
    await av_client.aclose()


def test_requires_api_key() -> None:
    with pytest.raises(ConfigurationError):
        AlphaVantageClient(AlphaVantageSettings(api_key=None))


@respx.mock
async def test_daily_series_is_parsed_and_sorted(client: AlphaVantageClient) -> None:
    route = respx.get(BASE_URL).mock(return_value=httpx.Response(200, json=DAILY_PAYLOAD))
    points = await client.get_daily_series("ACME")

    assert [point.day.isoformat() for point in points] == ["2026-12-08", "2026-12-09"]
    assert points[-1].close == 102.5
    assert points[-1].volume == 1_200_000
    params = route.calls.last.request.url.params
    assert params["function"] == "TIME_SERIES_DAILY"
    assert params["outputsize"] == "compact"
    assert params["apikey"] == "test-key"


@respx.mock
async def test_overview_parses_missing_values_as_none(client: AlphaVantageClient) -> None:
    respx.get(BASE_URL).mock(return_value=httpx.Response(200, json=OVERVIEW_PAYLOAD))
    overview = await client.get_company_overview("ACME")

    assert overview.name == "Acme Corporation"
    assert overview.pe_ratio == 32.5
    assert overview.forward_pe is None
    assert overview.peg_ratio is None
    assert overview.dividend_yield == pytest.approx(0.0045)
    assert overview.week_52_high == 160.0


@respx.mock
async def test_empty_overview_means_unknown_symbol(client: AlphaVantageClient) -> None:
    respx.get(BASE_URL).mock(return_value=httpx.Response(200, json={}))
    with pytest.raises(SymbolNotFoundError):
        await client.get_company_overview("NOPE")


@respx.mock
async def test_error_message_maps_to_symbol_not_found(client: AlphaVantageClient) -> None:
    respx.get(BASE_URL).mock(
        return_value=httpx.Response(200, json={"Error Message": "Invalid API call."})
    )
    with pytest.raises(SymbolNotFoundError):
        await client.get_daily_series("NOPE")


@respx.mock
@pytest.mark.parametrize("key", ["Note", "Information"])
async def test_quota_notice_maps_to_rate_limit(client: AlphaVantageClient, key: str) -> None:
    respx.get(BASE_URL).mock(
        return_value=httpx.Response(
            200, json={key: "Our standard API rate limit is 25 requests per day."}
        )
    )
    with pytest.raises(RateLimitError) as info:
        await client.get_daily_series("ACME")
    assert info.value.status_code == 429


@respx.mock
async def test_premium_notice_is_not_a_rate_limit(client: AlphaVantageClient) -> None:
    respx.get(BASE_URL).mock(
        return_value=httpx.Response(
            200, json={"Information": "This is a premium endpoint. Subscribe to unlock."}
        )
    )
    with pytest.raises(ExternalServiceError) as info:
        await client.get_daily_series("ACME")
    assert not isinstance(info.value, RateLimitError)


@respx.mock
async def test_responses_are_cached(client: AlphaVantageClient) -> None:
    route = respx.get(BASE_URL).mock(return_value=httpx.Response(200, json=DAILY_PAYLOAD))
    await client.get_daily_series("ACME")
    await client.get_daily_series("ACME")
    assert route.call_count == 1


@respx.mock
async def test_server_errors_are_retried(client: AlphaVantageClient) -> None:
    route = respx.get(BASE_URL).mock(
        side_effect=[httpx.Response(503), httpx.Response(200, json=DAILY_PAYLOAD)]
    )
    points = await client.get_daily_series("ACME")
    assert len(points) == 2
    assert route.call_count == 2


@respx.mock
async def test_client_errors_are_not_retried(client: AlphaVantageClient) -> None:
    route = respx.get(BASE_URL).mock(return_value=httpx.Response(400))
    with pytest.raises(httpx.HTTPStatusError):
        await client.get_daily_series("ACME")
    assert route.call_count == 1


@respx.mock
async def test_news_sentiment_is_relevance_weighted(client: AlphaVantageClient) -> None:
    feed = [
        {
            "title": "Acme beats estimates",
            "url": "https://example.com/a",
            "source": "Example News",
            "time_published": "20261209T153000",
            "ticker_sentiment": [
                {"ticker": "ACME", "relevance_score": "0.9", "ticker_sentiment_score": "0.5"},
            ],
        },
        {
            "title": "Market wrap",
            "url": "https://example.com/b",
            "time_published": "20261208T090000",
            "ticker_sentiment": [
                {"ticker": "ACME", "relevance_score": "0.1", "ticker_sentiment_score": "-0.5"},
            ],
        },
    ]
    respx.get(BASE_URL).mock(return_value=httpx.Response(200, json={"feed": feed}))
    sentiment = await client.get_news_sentiment("ACME")

    assert sentiment.article_count == 2
    assert sentiment.average_score == pytest.approx((0.5 * 0.9 - 0.5 * 0.1) / 1.0)
    assert sentiment.label == "Bullish"
    assert sentiment.headlines[0].published_at is not None
    assert sentiment.headlines[0].published_at.hour == 15


@pytest.mark.parametrize(
    ("score", "label"),
    [
        (None, "Neutral"),
        (-0.5, "Bearish"),
        (-0.2, "Somewhat-Bearish"),
        (0.0, "Neutral"),
        (0.2, "Somewhat-Bullish"),
        (0.4, "Bullish"),
    ],
)
def test_sentiment_label_buckets(score: float | None, label: str) -> None:
    assert sentiment_label(score) == label
