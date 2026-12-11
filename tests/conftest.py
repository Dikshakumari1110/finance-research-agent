"""Shared fixtures. Every test runs offline with deterministic fakes."""

from __future__ import annotations

import os
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from finance_agent.api.app import create_app
from finance_agent.config import (
    AgentSettings,
    AlphaVantageSettings,
    AppSettings,
    EmbeddingSettings,
    LLMSettings,
    PineconeSettings,
    RAGSettings,
    Settings,
    TavilySettings,
    get_settings,
)
from finance_agent.container import AppContainer
from finance_agent.rag.vector_store import InMemoryVectorStore
from tests.fakes import (
    FakeMarketDataProvider,
    FakeSearchClient,
    KeywordEmbeddings,
    ScriptedChatModel,
    scripted_llm,
)

_ENV_PREFIXES = (
    "APP_",
    "LLM_",
    "EMBEDDING_",
    "PINECONE_",
    "RAG_",
    "TAVILY_",
    "ALPHA_VANTAGE_",
    "AGENT_",
)
_ENV_KEYS = ("OPENAI_API_KEY", "ANTHROPIC_API_KEY")

EMBEDDING_DIMENSIONS = 256


@pytest.fixture(autouse=True)
def _isolated_environment(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Iterator[None]:
    """Strip real credentials and run from an empty directory (no stray .env)."""
    for name in list(os.environ):
        if name.startswith(_ENV_PREFIXES) or name in _ENV_KEYS:
            monkeypatch.delenv(name, raising=False)
    monkeypatch.chdir(tmp_path)
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()


def make_settings(**groups: Any) -> Settings:
    """Settings suitable for tests; pass a group object to override it."""
    defaults: dict[str, Any] = {
        "app": AppSettings(env="test", log_level="WARNING"),
        "llm": LLMSettings(openai_api_key="sk-test"),
        "embeddings": EmbeddingSettings(dimensions=EMBEDDING_DIMENSIONS),
        "pinecone": PineconeSettings(),
        "rag": RAGSettings(
            vector_store="memory",
            contextualize_chunks=False,
            chunk_size=400,
            chunk_overlap=50,
            min_score=0.05,
            top_k=4,
            fetch_k=12,
        ),
        "tavily": TavilySettings(api_key="tvly-test", max_queries=3, max_results=3),
        "alpha_vantage": AlphaVantageSettings(
            api_key="av-test", min_request_interval_seconds=0, cache_ttl_seconds=60
        ),
        "agents": AgentSettings(),
    }
    defaults.update(groups)
    return Settings(**defaults)


@pytest.fixture
def settings() -> Settings:
    return make_settings()


@pytest.fixture
def llm() -> ScriptedChatModel:
    return scripted_llm()


@pytest.fixture
def embeddings() -> KeywordEmbeddings:
    return KeywordEmbeddings(EMBEDDING_DIMENSIONS)


@pytest.fixture
def vector_store() -> InMemoryVectorStore:
    return InMemoryVectorStore(dimension=EMBEDDING_DIMENSIONS)


@pytest.fixture
def search_client() -> FakeSearchClient:
    return FakeSearchClient()


@pytest.fixture
def market_provider() -> FakeMarketDataProvider:
    return FakeMarketDataProvider()


@pytest.fixture
def container(
    settings: Settings,
    llm: ScriptedChatModel,
    embeddings: KeywordEmbeddings,
    vector_store: InMemoryVectorStore,
    search_client: FakeSearchClient,
    market_provider: FakeMarketDataProvider,
) -> AppContainer:
    return AppContainer.assemble(
        settings,
        llm=llm,
        embeddings=embeddings,
        vector_store=vector_store,
        search_client=search_client,
        market_client=market_provider,
    )


@pytest.fixture
def client(container: AppContainer) -> Iterator[TestClient]:
    with TestClient(create_app(container=container)) as test_client:
        yield test_client
