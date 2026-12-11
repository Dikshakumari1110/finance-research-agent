from __future__ import annotations

from typing import Any

import pytest
from tavily.errors import InvalidAPIKeyError, UsageLimitExceededError

from finance_agent.config import TavilySettings
from finance_agent.exceptions import ConfigurationError, ExternalServiceError, RateLimitError
from finance_agent.integrations.tavily import TavilySearchClient


class StubTavily:
    """Duck-typed stand-in for ``tavily.AsyncTavilyClient``."""

    def __init__(self, response: dict[str, Any] | None = None, error: Exception | None = None):
        self.response = response or {"results": []}
        self.error = error
        self.kwargs: dict[str, Any] = {}
        self.closed = False

    async def search(self, query: str, **kwargs: Any) -> dict[str, Any]:
        self.kwargs = {"query": query, **kwargs}
        if self.error:
            raise self.error
        return self.response

    async def close(self) -> None:
        self.closed = True


@pytest.fixture
def tavily_settings() -> TavilySettings:
    return TavilySettings(api_key="tvly-test", topic="finance", search_depth="advanced")


def test_requires_api_key() -> None:
    with pytest.raises(ConfigurationError):
        TavilySearchClient(TavilySettings(api_key=None))


async def test_results_are_normalised(tavily_settings: TavilySettings) -> None:
    stub = StubTavily(
        {
            "results": [
                {
                    "title": "Acme earnings",
                    "url": "https://example.com/acme",
                    "content": "Revenue   grew\n12%.",
                    "score": 0.87,
                    "published_date": "2026-12-01",
                },
                {"title": "No URL", "content": "dropped"},
                {"url": "https://example.com/untitled", "content": "x" * 5000},
            ]
        }
    )
    client = TavilySearchClient(tavily_settings, client=stub)  # type: ignore[arg-type]
    hits = await client.search("acme earnings", max_results=3)

    assert len(hits) == 2
    assert hits[0].content == "Revenue grew 12%."
    assert hits[0].score == pytest.approx(0.87)
    assert hits[1].title == "https://example.com/untitled"
    assert len(hits[1].content) < 1600
    assert stub.kwargs["topic"] == "finance"
    assert stub.kwargs["max_results"] == 3
    assert stub.kwargs["include_raw_content"] is False


async def test_usage_limit_maps_to_rate_limit(tavily_settings: TavilySettings) -> None:
    client = TavilySearchClient(
        tavily_settings,
        client=StubTavily(error=UsageLimitExceededError("limit")),  # type: ignore[arg-type]
    )
    with pytest.raises(RateLimitError):
        await client.search("anything")


async def test_invalid_key_maps_to_external_error(tavily_settings: TavilySettings) -> None:
    client = TavilySearchClient(
        tavily_settings,
        client=StubTavily(error=InvalidAPIKeyError("bad key")),  # type: ignore[arg-type]
    )
    with pytest.raises(ExternalServiceError):
        await client.search("anything")


async def test_unexpected_errors_are_wrapped(tavily_settings: TavilySettings) -> None:
    client = TavilySearchClient(
        tavily_settings,
        client=StubTavily(error=RuntimeError("boom")),  # type: ignore[arg-type]
    )
    with pytest.raises(ExternalServiceError, match="boom"):
        await client.search("anything")


async def test_close(tavily_settings: TavilySettings) -> None:
    stub = StubTavily()
    client = TavilySearchClient(tavily_settings, client=stub)  # type: ignore[arg-type]
    await client.aclose()
    assert stub.closed


async def test_real_sdk_request_contract(tavily_settings: TavilySettings) -> None:
    """Drive the real AsyncTavilyClient with a mocked HTTP layer."""
    import json

    import httpx
    import respx

    with respx.mock(assert_all_called=True) as router:
        route = router.post("https://api.tavily.com/search").mock(
            return_value=httpx.Response(
                200,
                json={
                    "query": "acme",
                    "results": [
                        {"title": "Acme", "url": "https://e.com/a", "content": "c", "score": 0.5}
                    ],
                    "response_time": 0.1,
                },
            )
        )
        client = TavilySearchClient(tavily_settings)
        hits = await client.search("acme", max_results=2)
        await client.aclose()

    sent = json.loads(route.calls.last.request.content)
    assert sent["query"] == "acme"
    assert sent["topic"] == "finance"
    assert sent["search_depth"] == "advanced"
    assert sent["max_results"] == 2
    assert route.calls.last.request.headers["authorization"] == "Bearer tvly-test"
    assert [hit.url for hit in hits] == ["https://e.com/a"]
