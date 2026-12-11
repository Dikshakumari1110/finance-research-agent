"""Provider contract tests: the real LangChain clients against a local stub API.

These tests catch integration breakage that fakes cannot: request shapes for
structured output, response parsing, and provider-specific options.
"""

from __future__ import annotations

import warnings
from collections.abc import Iterator
from typing import Any

import pytest

from finance_agent.config import LLMSettings, RAGSettings
from finance_agent.container import AppContainer
from finance_agent.llm.factory import create_chat_model
from finance_agent.llm.structured import structured_output_options
from finance_agent.rag.vector_store import InMemoryVectorStore
from finance_agent.schemas.documents import DocumentMetadata
from finance_agent.schemas.research import ResearchRequest, ResearchStatus
from tests.conftest import make_settings
from tests.fakes import (
    ACME_NOTE,
    FakeMarketDataProvider,
    FakeSearchClient,
    KeywordEmbeddings,
    ScriptedChatModel,
)
from tests.stub_llm_server import stub_llm_server

pytestmark = pytest.mark.integration


@pytest.fixture
def stub() -> Iterator[tuple[str, list[dict[str, Any]]]]:
    with stub_llm_server() as server:
        yield server


def provider_settings(provider: str, base_url: str) -> LLMSettings:
    return LLMSettings(
        provider=provider,
        openai_api_key="sk-test",
        anthropic_api_key="sk-ant-test",
        base_url=f"{base_url}/v1" if provider == "openai" else base_url,
        max_retries=0,
        timeout_seconds=10,
    )


def test_json_schema_method_is_selected_for_known_providers() -> None:
    llm = create_chat_model(LLMSettings(openai_api_key="sk-test"))
    assert structured_output_options(llm) == {"method": "json_schema"}
    assert structured_output_options(ScriptedChatModel()) == {}


@pytest.mark.parametrize("provider", ["openai", "anthropic"])
async def test_full_workflow_through_real_clients(
    provider: str, stub: tuple[str, list[dict[str, Any]]]
) -> None:
    base_url, requests = stub
    llm_settings = provider_settings(provider, base_url)
    settings = make_settings(
        llm=llm_settings,
        rag=RAGSettings(
            vector_store="memory",
            contextualize_chunks=True,
            chunk_size=400,
            chunk_overlap=50,
            min_score=0.05,
        ),
    )
    container = AppContainer.assemble(
        settings,
        llm=create_chat_model(llm_settings),
        embeddings=KeywordEmbeddings(256),
        vector_store=InMemoryVectorStore(256),
        search_client=FakeSearchClient(),
        market_client=FakeMarketDataProvider(),
    )

    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)  # e.g. unsupported structured-output mode
        assert container.ingestion is not None
        ingested = await container.ingestion.ingest_text(
            ACME_NOTE, DocumentMetadata(title="Acme note", ticker="ACME")
        )
        response = await container.require_research().run(
            ResearchRequest(query="Compare Acme and Initech")
        )

    assert ingested.contextualized is True
    assert response.status is ResearchStatus.COMPLETED
    assert response.report.title == "Acme vs Initech: provider contract test"
    assert [step.action for step in response.trace][-1] == "route -> finish"

    structured = [
        r["body"]
        for r in requests
        if "response_format" in r["body"] or "output_config" in r["body"]
    ]
    assert len(structured) == 4  # plan, routing, findings, narrative
    if provider == "openai":
        assert all(body["response_format"]["type"] == "json_schema" for body in structured)
    else:
        assert all(body["output_config"]["format"]["type"] == "json_schema" for body in structured)
        assert all("tools" not in body for body in structured)
