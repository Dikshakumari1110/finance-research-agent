"""Tavily web-search integration used by the Researcher agent."""

from __future__ import annotations

from typing import Any, Protocol

from pydantic import BaseModel
from tavily import AsyncTavilyClient
from tavily.errors import (
    BadRequestError,
    ForbiddenError,
    InvalidAPIKeyError,
    MissingAPIKeyError,
    UsageLimitExceededError,
)

from finance_agent.config import TavilySettings
from finance_agent.exceptions import ConfigurationError, ExternalServiceError, RateLimitError
from finance_agent.logging_config import get_logger

logger = get_logger(__name__)

PROVIDER = "tavily"
_MAX_CONTENT_CHARS = 1500


class SearchHit(BaseModel):
    """A single normalised web-search result."""

    title: str
    url: str
    content: str
    score: float | None = None
    published_date: str | None = None


class WebSearchClient(Protocol):
    """Interface the Researcher agent depends on (easy to fake in tests)."""

    async def search(self, query: str, *, max_results: int | None = None) -> list[SearchHit]: ...

    async def aclose(self) -> None: ...


class TavilySearchClient:
    """Thin, typed wrapper around :class:`tavily.AsyncTavilyClient`."""

    def __init__(
        self,
        settings: TavilySettings,
        *,
        client: AsyncTavilyClient | None = None,
    ) -> None:
        if client is None:
            if not settings.is_configured:
                raise ConfigurationError("TAVILY_API_KEY is not set.")
            assert settings.api_key is not None
            client = AsyncTavilyClient(api_key=settings.api_key.get_secret_value())
        self._client = client
        self._settings = settings

    async def search(self, query: str, *, max_results: int | None = None) -> list[SearchHit]:
        """Run one search and return de-duplicated, trimmed results."""
        try:
            response: dict[str, Any] = await self._client.search(
                query,
                search_depth=self._settings.search_depth,
                topic=self._settings.topic,
                max_results=max_results or self._settings.max_results,
                include_answer=False,
                include_raw_content=False,
                timeout=self._settings.timeout_seconds,
            )
        except UsageLimitExceededError as exc:
            raise RateLimitError("Tavily usage limit exceeded", provider=PROVIDER) from exc
        except (InvalidAPIKeyError, MissingAPIKeyError, ForbiddenError) as exc:
            raise ExternalServiceError("Tavily rejected the API key", provider=PROVIDER) from exc
        except BadRequestError as exc:
            raise ExternalServiceError(
                f"Tavily rejected the request: {exc}", provider=PROVIDER
            ) from exc
        except Exception as exc:
            raise ExternalServiceError(f"Tavily search failed: {exc}", provider=PROVIDER) from exc

        hits = [self._to_hit(item) for item in response.get("results", []) if item.get("url")]
        logger.debug("Tavily search complete", extra={"query": query, "results": len(hits)})
        return hits

    async def aclose(self) -> None:
        await self._client.close()

    @staticmethod
    def _to_hit(item: dict[str, Any]) -> SearchHit:
        content = " ".join(str(item.get("content") or "").split())
        if len(content) > _MAX_CONTENT_CHARS:
            content = content[:_MAX_CONTENT_CHARS].rsplit(" ", 1)[0] + "..."
        score = item.get("score")
        return SearchHit(
            title=str(item.get("title") or item["url"]),
            url=str(item["url"]),
            content=content,
            score=float(score) if score is not None else None,
            published_date=item.get("published_date"),
        )
