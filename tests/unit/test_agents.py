"""Researcher, Data analyst and Synthesizer nodes in isolation."""

from __future__ import annotations

from typing import Any

from finance_agent.agents.data_analyst import DataAnalystAgent
from finance_agent.agents.researcher import ResearcherAgent, build_queries, number_web_results
from finance_agent.agents.state import ResearchState, initial_state
from finance_agent.agents.synthesizer import SynthesizerAgent, select_cited_sources
from finance_agent.config import RAGSettings
from finance_agent.exceptions import LLMResponseError
from finance_agent.integrations.tavily import SearchHit
from finance_agent.rag.chunking import DocumentChunker
from finance_agent.rag.ingestion import IngestionPipeline
from finance_agent.rag.retriever import KnowledgeRetriever
from finance_agent.rag.vector_store import InMemoryVectorStore
from finance_agent.schemas.documents import DocumentMetadata
from finance_agent.schemas.report import SourceKind, SourceReference
from finance_agent.schemas.research import ResearchRequest
from finance_agent.services.market_data import MarketDataService
from tests.fakes import (
    ACME_NOTE,
    FakeMarketDataProvider,
    FakeSearchClient,
    KeywordEmbeddings,
    default_findings,
    default_narrative,
    default_plan,
    scripted_llm,
)


def planned_state(**values: Any) -> ResearchState:
    state = initial_state("rpt_test", ResearchRequest(query="Compare Acme and Initech"))
    state.update({"plan": default_plan(), "tickers": ["ACME", "INIT"], **values})  # type: ignore[typeddict-item]
    return state


async def make_retriever() -> KnowledgeRetriever:
    store, embeddings = InMemoryVectorStore(256), KeywordEmbeddings(256)
    settings = RAGSettings(vector_store="memory", chunk_size=300, chunk_overlap=40, min_score=0.05)
    await IngestionPipeline(
        chunker=DocumentChunker(300, 40), embeddings=embeddings, store=store
    ).ingest_text(ACME_NOTE, DocumentMetadata(title="Acme note", ticker="ACME"))
    return KnowledgeRetriever(embeddings, store, settings)


# --------------------------------------------------------------------------- #
# Researcher
# --------------------------------------------------------------------------- #
class TestResearcher:
    def test_build_queries_deduplicates_and_caps(self) -> None:
        plan = default_plan().model_copy(
            update={"research_questions": ["Acme outlook", "acme OUTLOOK", "Initech risks"]}
        )
        queries = build_queries(plan, "fallback", max_queries=3)
        assert queries[:2] == ["Acme outlook", "Initech risks"]
        assert len(queries) == 3

    def test_number_web_results_deduplicates_by_url(self) -> None:
        hits = [
            (SearchHit(title="A", url="https://x.com/a/", content="c", score=0.4), "q1"),
            (SearchHit(title="A2", url="https://x.com/a", content="c", score=0.8), "q2"),
            (SearchHit(title="B", url="https://x.com/b", content="c", score=0.6), "q1"),
        ]
        results = number_web_results(hits)
        assert [(r.id, r.title, r.query) for r in results] == [
            ("W1", "A2", "q2"),
            ("W2", "B", "q1"),
        ]

    async def test_gathers_web_and_kb_evidence(self) -> None:
        llm = scripted_llm()
        search = FakeSearchClient()
        agent = ResearcherAgent(
            llm, search_client=search, retriever=await make_retriever(), max_queries=2
        )
        update = await agent.run(planned_state())

        assert len(search.queries) == 2
        assert update["web_results"][0].id == "W1"
        # the shared "sector outlook" hit appears once despite two queries
        urls = [result.url for result in update["web_results"]]
        assert len(urls) == len(set(urls))
        assert update["kb_results"]
        assert update["research"] == default_findings()
        assert update["completed_agents"] == ["researcher"]
        assert update["warnings"] == []
        prompt = llm.prompts[-1]
        assert "[W1]" in prompt
        assert "[K1]" in prompt

    async def test_missing_clients_produce_warnings_not_errors(self) -> None:
        llm = scripted_llm()
        agent = ResearcherAgent(llm, search_client=None, retriever=None)
        update = await agent.run(planned_state())
        assert update["web_results"] == []
        assert update["kb_results"] == []
        assert len(update["warnings"]) == 2
        assert "ResearchFindings" not in llm.calls  # no evidence -> no LLM call
        assert update["research"].information_gaps

    async def test_partial_search_failures_are_reported(self) -> None:
        agent = ResearcherAgent(
            scripted_llm(),
            search_client=FakeSearchClient(fail_on=["Initech"]),
            retriever=None,
        )
        update = await agent.run(planned_state(include_knowledge_base=False))
        assert update["web_results"]
        assert any("Web search failed" in warning for warning in update["warnings"])

    async def test_llm_failure_uses_extractive_fallback(self) -> None:
        agent = ResearcherAgent(
            scripted_llm(findings=LLMResponseError("down")),
            search_client=FakeSearchClient(),
            retriever=None,
        )
        update = await agent.run(planned_state(include_knowledge_base=False))
        assert update["research"].key_findings[0].source_ids == ["W1"]
        assert any("extractive" in warning for warning in update["warnings"])


# --------------------------------------------------------------------------- #
# Data analyst
# --------------------------------------------------------------------------- #
class TestDataAnalyst:
    async def test_snapshots_for_every_ticker(self) -> None:
        agent = DataAnalystAgent(MarketDataService(FakeMarketDataProvider()))
        update = await agent.run(planned_state())
        assert set(update["market_data"]) == {"ACME", "INIT"}
        assert update["market_data"]["ACME"].price is not None
        assert update["completed_agents"] == ["data_analyst"]
        assert "2/2 tickers" in update["trace"][0].detail

    async def test_unknown_ticker_becomes_a_warning(self) -> None:
        agent = DataAnalystAgent(MarketDataService(FakeMarketDataProvider()))
        update = await agent.run(planned_state(tickers=["ACME", "ZZZZ"]))
        assert set(update["market_data"]) == {"ACME"}
        assert any("ZZZZ" in warning for warning in update["warnings"])

    async def test_without_service(self) -> None:
        update = await DataAnalystAgent(None).run(planned_state())
        assert update["market_data"] == {}
        assert "ALPHA_VANTAGE_API_KEY" in update["warnings"][0]

    async def test_ticker_cap(self) -> None:
        provider = FakeMarketDataProvider()
        agent = DataAnalystAgent(MarketDataService(provider), max_tickers=1)
        update = await agent.run(planned_state())
        assert set(update["market_data"]) == {"ACME"}


# --------------------------------------------------------------------------- #
# Synthesizer
# --------------------------------------------------------------------------- #
class TestSynthesizer:
    async def _evidence_state(self) -> ResearchState:
        researcher = ResearcherAgent(
            scripted_llm(), search_client=FakeSearchClient(), retriever=await make_retriever()
        )
        data = DataAnalystAgent(MarketDataService(FakeMarketDataProvider()))
        state = planned_state()
        state.update(await researcher.run(state))  # type: ignore[typeddict-item]
        state.update(await data.run(state))  # type: ignore[typeddict-item]
        return state

    async def test_writes_report_with_data_tables(self) -> None:
        state = await self._evidence_state()
        update = await SynthesizerAgent(scripted_llm()).run(state)
        report = update["report"]

        assert report.report_id == "rpt_test"
        assert report.title == default_narrative().title
        assert report.research_sentiment == "mixed"
        assert set(report.market_data) == {"ACME", "INIT"}
        assert "## Market Snapshot" in report.markdown
        assert "## Valuation & Fundamentals" in report.markdown
        acme_close = report.market_data["ACME"].price.last_close  # type: ignore[union-attr]
        assert f"${acme_close:,.2f}" in report.markdown
        cited = {source.id for source in report.sources}
        assert cited == {"W1", "W2", "K1", "K3", "M1"}
        assert "W3" not in cited  # gathered but never cited -> excluded
        assert "K2" not in cited

    async def test_no_evidence_means_no_llm_call(self) -> None:
        llm = scripted_llm()
        update = await SynthesizerAgent(llm).run(planned_state())
        assert llm.calls == []
        assert update["report"].title.startswith("Insufficient evidence")
        assert update["warnings"]

    async def test_llm_failure_produces_data_only_report(self) -> None:
        state = await self._evidence_state()
        update = await SynthesizerAgent(scripted_llm(narrative=LLMResponseError("down"))).run(state)
        report = update["report"]
        assert {analysis.ticker for analysis in report.company_analyses} == {"ACME", "INIT"}
        assert "[M1]" in report.company_analyses[0].analysis
        assert any("data-only" in warning for warning in update["warnings"])

    def test_select_cited_sources_falls_back_to_all(self) -> None:
        sources = [SourceReference(id="W1", kind=SourceKind.WEB, title="t", url="https://x")]
        narrative = default_narrative().model_copy(
            update={
                "executive_summary": "No citations here.",
                "key_takeaways": [],
                "company_analyses": [],
                "market_context": "",
                "risks": [],
                "cited_source_ids": [],
            }
        )
        assert select_cited_sources(narrative, sources) == sources
