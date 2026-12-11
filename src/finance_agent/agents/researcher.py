"""The Researcher agent: web research (Tavily) + knowledge base (Pinecone RAG).

Steps:

1. Build search queries from the supervisor's plan.
2. Run web searches and knowledge-base retrieval **concurrently**.
3. De-duplicate and number the evidence (``W1..``, ``K1..``).
4. Ask the LLM for structured, cited :class:`ResearchFindings`.

Every external dependency is optional. A missing API key or a failing
provider degrades the result (with a warning in the trace) instead of failing
the whole run.
"""

from __future__ import annotations

import asyncio
import time
from datetime import date

from langchain_core.language_models import BaseChatModel

from finance_agent.agents.evidence import format_kb_evidence, format_web_evidence
from finance_agent.agents.state import NodeUpdate, ResearchState
from finance_agent.exceptions import LLMResponseError
from finance_agent.integrations.tavily import SearchHit, WebSearchClient
from finance_agent.llm.structured import invoke_structured
from finance_agent.logging_config import get_logger
from finance_agent.prompts import RESEARCHER_SYSTEM, RESEARCHER_USER
from finance_agent.rag.retriever import KnowledgeRetriever
from finance_agent.schemas.common import AgentName, Sentiment
from finance_agent.schemas.documents import RetrievedChunk
from finance_agent.schemas.research import (
    AgentStep,
    KeyFinding,
    ResearchFindings,
    ResearchPlan,
    WebSearchResult,
)

logger = get_logger(__name__)

MAX_WEB_SOURCES = 12
MAX_KB_PASSAGES = 8


def build_queries(plan: ResearchPlan, query: str, max_queries: int) -> list[str]:
    """Plan questions first, then per-company fallbacks, de-duplicated."""
    candidates = list(plan.research_questions)
    names = plan.companies if len(plan.companies) == len(plan.tickers) else plan.tickers
    for ticker, name in zip(plan.tickers, names, strict=False):
        candidates.append(f"{name} ({ticker}) latest earnings, guidance and analyst views")
    if not candidates:
        candidates.append(query)
    unique: dict[str, None] = {}
    for candidate in candidates:
        cleaned = " ".join(candidate.split())
        if cleaned and cleaned.lower() not in {key.lower() for key in unique}:
            unique[cleaned] = None
    return list(unique)[:max_queries]


def number_web_results(
    hits: list[tuple[SearchHit, str]], limit: int = MAX_WEB_SOURCES
) -> list[WebSearchResult]:
    """De-duplicate ``(hit, query)`` pairs by URL (best score wins) and assign ``W`` ids."""
    best: dict[str, tuple[SearchHit, str]] = {}
    for hit, query in hits:
        key = hit.url.rstrip("/").lower()
        current = best.get(key)
        if current is None or (hit.score or 0) > (current[0].score or 0):
            best[key] = (hit, query)
    ranked = sorted(best.values(), key=lambda pair: pair[0].score or 0, reverse=True)[:limit]
    return [
        WebSearchResult(
            id=f"W{position + 1}",
            title=hit.title,
            url=hit.url,
            content=hit.content,
            score=hit.score,
            published_date=hit.published_date,
            query=query,
        )
        for position, (hit, query) in enumerate(ranked)
    ]


class ResearcherAgent:
    """LangGraph node gathering qualitative evidence."""

    def __init__(
        self,
        llm: BaseChatModel,
        *,
        search_client: WebSearchClient | None,
        retriever: KnowledgeRetriever | None,
        max_queries: int = 4,
        results_per_query: int = 5,
    ) -> None:
        self._llm = llm
        self._search = search_client
        self._retriever = retriever
        self._max_queries = max_queries
        self._results_per_query = results_per_query

    async def run(self, state: ResearchState) -> NodeUpdate:
        started = time.perf_counter()
        plan = state["plan"]
        tickers = state.get("tickers", [])
        queries = build_queries(plan, state["query"], self._max_queries)
        warnings: list[str] = []

        want_web = plan.needs_web_research and state.get("include_web_research", True)
        want_kb = plan.needs_knowledge_base and state.get("include_knowledge_base", True)
        if want_web and self._search is None:
            warnings.append("Web research skipped: TAVILY_API_KEY is not configured.")
        if want_kb and self._retriever is None:
            warnings.append("Knowledge-base search skipped: vector store is not configured.")

        (web_results, web_warnings), (kb_results, kb_warnings) = await asyncio.gather(
            self._search_web(queries) if want_web and self._search else _empty_web(),
            self._search_kb(queries, tickers) if want_kb and self._retriever else _empty_kb(),
        )
        warnings.extend(web_warnings + kb_warnings)

        findings, analysis_warning = await self._analyze(state, web_results, kb_results)
        if analysis_warning:
            warnings.append(analysis_warning)

        detail = (
            f"{len(queries)} queries -> {len(web_results)} web sources, "
            f"{len(kb_results)} knowledge-base passages; tone {findings.sentiment.value}"
        )
        logger.info("Researcher finished", extra={"detail": detail})
        return {
            "web_results": web_results,
            "kb_results": kb_results,
            "research": findings,
            "completed_agents": [AgentName.RESEARCHER.value],
            "warnings": warnings,
            "trace": [
                AgentStep(
                    agent=AgentName.RESEARCHER,
                    action="research",
                    detail=detail,
                    duration_ms=int((time.perf_counter() - started) * 1000),
                )
            ],
        }

    # ------------------------------------------------------------------ #
    async def _search_web(self, queries: list[str]) -> tuple[list[WebSearchResult], list[str]]:
        assert self._search is not None
        responses = await asyncio.gather(
            *(self._search.search(q, max_results=self._results_per_query) for q in queries),
            return_exceptions=True,
        )
        hits: list[tuple[SearchHit, str]] = []
        warnings: list[str] = []
        for query, response in zip(queries, responses, strict=True):
            if isinstance(response, BaseException):
                warnings.append(f"Web search failed for '{query}': {response}")
                continue
            hits.extend((hit, query) for hit in response)
        return number_web_results(hits), warnings

    async def _search_kb(
        self, queries: list[str], tickers: list[str]
    ) -> tuple[list[RetrievedChunk], list[str]]:
        assert self._retriever is not None
        try:
            chunks = await self._retriever.retrieve_many(
                queries, tickers=tickers, max_results=MAX_KB_PASSAGES
            )
        except Exception as exc:
            logger.warning("Knowledge-base retrieval failed", extra={"error": str(exc)})
            return [], [f"Knowledge-base retrieval failed: {exc}"]
        return chunks, []

    async def _analyze(
        self,
        state: ResearchState,
        web_results: list[WebSearchResult],
        kb_results: list[RetrievedChunk],
    ) -> tuple[ResearchFindings, str | None]:
        if not web_results and not kb_results:
            return (
                ResearchFindings(
                    summary="No qualitative evidence was retrieved for this request.",
                    information_gaps=["Recent news, analysis and company documents."],
                ),
                None,
            )
        plan = state["plan"]
        try:
            findings = await invoke_structured(
                self._llm,
                ResearchFindings,
                system_prompt=RESEARCHER_SYSTEM,
                user_prompt=RESEARCHER_USER.format(
                    today=date.today().isoformat(),
                    query=state["query"],
                    companies=", ".join(plan.companies or plan.tickers) or "not specified",
                    web_evidence=format_web_evidence(web_results),
                    kb_evidence=format_kb_evidence(kb_results),
                ),
                operation="researcher.analyze",
            )
            return findings, None
        except LLMResponseError as exc:
            logger.warning("Research analysis failed; using extractive fallback", exc_info=exc)
            return _extractive_findings(web_results), (
                "Research analysis LLM call failed; findings are extractive."
            )


def _extractive_findings(web_results: list[WebSearchResult]) -> ResearchFindings:
    findings = [
        KeyFinding(statement=f"{result.title}: {result.content[:240]}", source_ids=[result.id])
        for result in web_results[:5]
    ]
    return ResearchFindings(
        summary="Automated analysis was unavailable; the most relevant sources are listed.",
        key_findings=findings,
        sentiment=Sentiment.NEUTRAL,
    )


async def _empty_web() -> tuple[list[WebSearchResult], list[str]]:
    return [], []


async def _empty_kb() -> tuple[list[RetrievedChunk], list[str]]:
    return [], []
