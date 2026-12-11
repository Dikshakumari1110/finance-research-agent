"""Composition root (real client construction, no network) and logging."""

from __future__ import annotations

import json
import logging

import pytest

from finance_agent.config import (
    EmbeddingSettings,
    PineconeSettings,
    RAGSettings,
    Settings,
)
from finance_agent.container import AppContainer
from finance_agent.exceptions import ServiceUnavailableError
from finance_agent.logging_config import configure_logging, request_id_ctx
from finance_agent.rag.embeddings import PineconeInferenceEmbeddings
from finance_agent.rag.reranker import PineconeReranker
from finance_agent.rag.vector_store import InMemoryVectorStore, PineconeVectorStore
from tests.conftest import make_settings


class TestFromSettings:
    async def test_without_credentials_everything_is_disabled(self) -> None:
        container = AppContainer.from_settings(Settings())
        assert container.capabilities() == {
            "research": False,
            "knowledge_base": False,
            "web_search": False,
            "market_data": False,
        }
        for accessor in (
            container.require_research,
            container.require_ingestion,
            container.require_retriever,
            container.require_vector_store,
            container.require_market_service,
        ):
            with pytest.raises(ServiceUnavailableError):
                accessor()
        await container.aclose()

    async def test_with_credentials_and_memory_store(self) -> None:
        container = AppContainer.from_settings(make_settings())
        assert all(container.capabilities().values())
        assert isinstance(container.vector_store, InMemoryVectorStore)
        await container.aclose()

    async def test_pinecone_backend_embeddings_and_reranker(self) -> None:
        settings = make_settings(
            pinecone=PineconeSettings(api_key="pc-test"),
            embeddings=EmbeddingSettings(provider="pinecone"),
            rag=RAGSettings(vector_store="pinecone", rerank_enabled=True),
        )
        container = AppContainer.from_settings(settings)
        assert isinstance(container.vector_store, PineconeVectorStore)
        assert isinstance(container.embeddings, PineconeInferenceEmbeddings)
        assert container.retriever is not None
        assert isinstance(container.retriever._reranker, PineconeReranker)
        await container.aclose()

    async def test_pinecone_backend_without_key_disables_kb(self) -> None:
        settings = make_settings(rag=RAGSettings(vector_store="pinecone", rerank_enabled=True))
        container = AppContainer.from_settings(settings)
        assert container.vector_store is None
        assert container.capabilities()["knowledge_base"] is False
        assert container.capabilities()["research"] is True
        await container.aclose()


class TestLogging:
    def test_json_format_includes_request_id_and_extras(
        self, capsys: pytest.CaptureFixture[str]
    ) -> None:
        configure_logging("INFO", "json")
        token = request_id_ctx.set("req-42")
        try:
            logging.getLogger("finance_agent.test").info("hello", extra={"ticker": "ACME"})
        finally:
            request_id_ctx.reset(token)
        line = capsys.readouterr().out.strip().splitlines()[-1]
        payload = json.loads(line)
        assert payload["message"] == "hello"
        assert payload["request_id"] == "req-42"
        assert payload["extra"] == {"ticker": "ACME"}
        assert payload["level"] == "INFO"

    def test_json_format_includes_exceptions(self, capsys: pytest.CaptureFixture[str]) -> None:
        configure_logging("INFO", "json")
        try:
            raise ValueError("boom")
        except ValueError:
            logging.getLogger("finance_agent.test").exception("failed")
        payload = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
        assert "ValueError: boom" in payload["exception"]

    def test_text_format(self, capsys: pytest.CaptureFixture[str]) -> None:
        configure_logging("DEBUG", "text")
        logging.getLogger("finance_agent.test").debug("plain message")
        assert "plain message" in capsys.readouterr().out
