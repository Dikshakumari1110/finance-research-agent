"""FastAPI dependency providers backed by the application container."""

from __future__ import annotations

from fastapi import Request

from finance_agent.container import AppContainer
from finance_agent.rag.ingestion import IngestionPipeline
from finance_agent.rag.retriever import KnowledgeRetriever
from finance_agent.rag.vector_store import VectorStore
from finance_agent.services.market_data import MarketDataService
from finance_agent.services.report_store import ReportStore
from finance_agent.services.research_service import ResearchService


def get_container(request: Request) -> AppContainer:
    container: AppContainer = request.app.state.container
    return container


def get_research_service(request: Request) -> ResearchService:
    return get_container(request).require_research()


def get_report_store(request: Request) -> ReportStore:
    return get_container(request).report_store


def get_ingestion_pipeline(request: Request) -> IngestionPipeline:
    return get_container(request).require_ingestion()


def get_retriever(request: Request) -> KnowledgeRetriever:
    return get_container(request).require_retriever()


def get_vector_store(request: Request) -> VectorStore:
    return get_container(request).require_vector_store()


def get_market_service(request: Request) -> MarketDataService:
    return get_container(request).require_market_service()
