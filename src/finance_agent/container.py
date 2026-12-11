"""Dependency container (composition root).

This is the single place where concrete implementations are chosen and wired
together. Everything else receives its collaborators through constructors,
which keeps modules decoupled and makes the whole system testable with fakes:

    container = AppContainer.assemble(settings, llm=fake_llm, search_client=fake_search, ...)

Missing credentials never prevent start-up. The affected capability is
simply disabled (and reported by ``/health/ready``), so you can, for example,
run research without a knowledge base while you are still setting up Pinecone.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from langchain_core.embeddings import Embeddings
from langchain_core.language_models import BaseChatModel
from pinecone import Pinecone

from finance_agent.agents.graph import AgentDependencies, build_research_graph
from finance_agent.config import (
    EmbeddingProvider,
    Settings,
    VectorStoreBackend,
)
from finance_agent.exceptions import ConfigurationError, ServiceUnavailableError
from finance_agent.integrations.alpha_vantage import AlphaVantageClient, MarketDataProvider
from finance_agent.integrations.tavily import TavilySearchClient, WebSearchClient
from finance_agent.llm.factory import create_chat_model, create_embeddings
from finance_agent.logging_config import get_logger
from finance_agent.rag.chunking import DocumentChunker
from finance_agent.rag.contextualizer import ChunkContextualizer
from finance_agent.rag.embeddings import PineconeInferenceEmbeddings
from finance_agent.rag.ingestion import IngestionPipeline
from finance_agent.rag.reranker import PineconeReranker, Reranker
from finance_agent.rag.retriever import KnowledgeRetriever
from finance_agent.rag.vector_store import InMemoryVectorStore, PineconeVectorStore, VectorStore
from finance_agent.services.market_data import MarketDataService
from finance_agent.services.report_store import InMemoryReportStore, ReportStore
from finance_agent.services.research_service import ResearchService

logger = get_logger(__name__)


@dataclass
class AppContainer:
    settings: Settings
    report_store: ReportStore
    llm: BaseChatModel | None = None
    embeddings: Embeddings | None = None
    vector_store: VectorStore | None = None
    retriever: KnowledgeRetriever | None = None
    ingestion: IngestionPipeline | None = None
    search_client: WebSearchClient | None = None
    market_client: MarketDataProvider | None = None
    market_service: MarketDataService | None = None
    research_service: ResearchService | None = None

    # ------------------------------------------------------------------ #
    # Construction
    # ------------------------------------------------------------------ #
    @classmethod
    def from_settings(cls, settings: Settings) -> AppContainer:
        """Build real clients from configuration, skipping unconfigured ones."""
        pinecone_client = (
            Pinecone(api_key=settings.pinecone.api_key.get_secret_value())
            if settings.pinecone.is_configured and settings.pinecone.api_key
            else None
        )

        llm = _optional("LLM", lambda: create_chat_model(settings.llm))
        embeddings = _optional("Embeddings", lambda: _build_embeddings(settings, pinecone_client))
        vector_store = _optional(
            "Vector store", lambda: _build_vector_store(settings, pinecone_client)
        )
        search_client = _optional("Tavily", lambda: TavilySearchClient(settings.tavily))
        market_client = _optional(
            "Alpha Vantage", lambda: AlphaVantageClient(settings.alpha_vantage)
        )
        reranker: Reranker | None = None
        if settings.rag.rerank_enabled:
            if pinecone_client is None:
                logger.warning("RAG_RERANK_ENABLED is true but PINECONE_API_KEY is missing")
            else:
                reranker = PineconeReranker(pinecone_client, model=settings.rag.rerank_model)

        return cls.assemble(
            settings,
            llm=llm,
            embeddings=embeddings,
            vector_store=vector_store,
            search_client=search_client,
            market_client=market_client,
            reranker=reranker,
        )

    @classmethod
    def assemble(
        cls,
        settings: Settings,
        *,
        llm: BaseChatModel | None = None,
        embeddings: Embeddings | None = None,
        vector_store: VectorStore | None = None,
        search_client: WebSearchClient | None = None,
        market_client: MarketDataProvider | None = None,
        reranker: Reranker | None = None,
        report_store: ReportStore | None = None,
    ) -> AppContainer:
        """Wire services and agents from already-constructed components."""
        retriever = ingestion = None
        if embeddings is not None and vector_store is not None:
            retriever = KnowledgeRetriever(
                embeddings, vector_store, settings.rag, reranker=reranker
            )
            contextualizer = (
                ChunkContextualizer(llm, concurrency=settings.rag.contextualize_concurrency)
                if llm is not None and settings.rag.contextualize_chunks
                else None
            )
            ingestion = IngestionPipeline(
                chunker=DocumentChunker(settings.rag.chunk_size, settings.rag.chunk_overlap),
                embeddings=embeddings,
                store=vector_store,
                contextualizer=contextualizer,
                embedding_batch_size=settings.embeddings.batch_size,
            )

        market_service = (
            MarketDataService(
                market_client, include_news=settings.alpha_vantage.include_news_sentiment
            )
            if market_client is not None
            else None
        )

        store = report_store or InMemoryReportStore(settings.app.report_store_max_items)
        research_service = None
        if llm is not None:
            graph = build_research_graph(
                AgentDependencies(
                    llm=llm,
                    settings=settings,
                    search_client=search_client,
                    retriever=retriever,
                    market_service=market_service,
                )
            )
            research_service = ResearchService(graph, store, settings.agents)

        return cls(
            settings=settings,
            report_store=store,
            llm=llm,
            embeddings=embeddings,
            vector_store=vector_store,
            retriever=retriever,
            ingestion=ingestion,
            search_client=search_client,
            market_client=market_client,
            market_service=market_service,
            research_service=research_service,
        )

    # ------------------------------------------------------------------ #
    # Accessors that fail with a helpful message
    # ------------------------------------------------------------------ #
    def require_research(self) -> ResearchService:
        if self.research_service is None:
            raise ServiceUnavailableError(
                "Research is unavailable: configure an LLM provider "
                "(LLM_PROVIDER plus OPENAI_API_KEY or ANTHROPIC_API_KEY)."
            )
        return self.research_service

    def require_ingestion(self) -> IngestionPipeline:
        if self.ingestion is None:
            raise ServiceUnavailableError(
                "The knowledge base is unavailable: configure embeddings and a vector store "
                "(e.g. OPENAI_API_KEY + PINECONE_API_KEY, or RAG_VECTOR_STORE=memory)."
            )
        return self.ingestion

    def require_retriever(self) -> KnowledgeRetriever:
        if self.retriever is None:
            raise ServiceUnavailableError("The knowledge base is unavailable (see /health/ready).")
        return self.retriever

    def require_vector_store(self) -> VectorStore:
        if self.vector_store is None:
            raise ServiceUnavailableError("The vector store is not configured.")
        return self.vector_store

    def require_market_service(self) -> MarketDataService:
        if self.market_service is None:
            raise ServiceUnavailableError("Market data is unavailable: set ALPHA_VANTAGE_API_KEY.")
        return self.market_service

    def capabilities(self) -> dict[str, bool]:
        return {
            "research": self.research_service is not None,
            "knowledge_base": self.ingestion is not None,
            "web_search": self.search_client is not None,
            "market_data": self.market_service is not None,
        }

    async def aclose(self) -> None:
        for client in (self.search_client, self.market_client):
            if client is not None:
                try:
                    await client.aclose()
                except Exception:  # pragma: no cover - best-effort shutdown
                    logger.debug("Error closing client", exc_info=True)


# --------------------------------------------------------------------------- #
# Builders
# --------------------------------------------------------------------------- #
def _optional(label: str, factory: Any) -> Any:
    """Call ``factory`` and return ``None`` (with a warning) on configuration errors."""
    try:
        return factory()
    except ConfigurationError as exc:
        logger.warning("%s disabled: %s", label, exc.message)
        return None


def _build_embeddings(settings: Settings, pinecone_client: Pinecone | None) -> Embeddings:
    if settings.embeddings.provider is EmbeddingProvider.PINECONE and pinecone_client:
        return PineconeInferenceEmbeddings(
            api_key="",  # unused: an authenticated client is injected
            model=settings.embeddings.resolved_model,
            dimensions=settings.embeddings.dimensions,
            batch_size=min(settings.embeddings.batch_size, 96),
            client=pinecone_client,
        )
    return create_embeddings(settings.embeddings, settings.llm, settings.pinecone)


def _build_vector_store(settings: Settings, pinecone_client: Pinecone | None) -> VectorStore:
    dimension = settings.embeddings.resolved_dimensions
    if settings.rag.vector_store is VectorStoreBackend.MEMORY:
        logger.warning("Using the in-memory vector store: documents are lost on restart")
        return InMemoryVectorStore(dimension=dimension)
    if pinecone_client is None:
        raise ConfigurationError("RAG_VECTOR_STORE=pinecone requires PINECONE_API_KEY.")
    return PineconeVectorStore(settings.pinecone, dimension=dimension, client=pinecone_client)
