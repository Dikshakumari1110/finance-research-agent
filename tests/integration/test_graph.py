"""End-to-end runs of the compiled LangGraph workflow (offline, with fakes)."""

from __future__ import annotations

import pytest

from finance_agent.agents.graph import AgentDependencies, build_research_graph
from finance_agent.agents.state import initial_state
from finance_agent.config import AgentSettings, RoutingStrategy, Settings
from finance_agent.container import AppContainer
from finance_agent.schemas.documents import DocumentMetadata, DocumentType
from finance_agent.schemas.research import ResearchRequest, ResearchStatus, RoutingDecision
from tests.conftest import make_settings
from tests.fakes import ACME_NOTE, FakeMarketDataProvider, FakeSearchClient, scripted_llm

pytestmark = pytest.mark.integration


async def seed_knowledge_base(container: AppContainer) -> None:
    assert container.ingestion is not None
    await container.ingestion.ingest_text(
        ACME_NOTE,
        DocumentMetadata(
            title="Acme FY2026 note", ticker="ACME", doc_type=DocumentType.ANALYST_NOTE
        ),
    )


async def test_full_workflow_produces_cited_report(container: AppContainer) -> None:
    await seed_knowledge_base(container)
    response = await container.require_research().run(
        ResearchRequest(query="Compare Acme and Initech on growth, valuation and risks")
    )

    assert response.status is ResearchStatus.COMPLETED
    assert response.warnings == []
    path = [(step.agent.value, step.action) for step in response.trace]
    assert path == [
        ("supervisor", "plan"),
        ("supervisor", "route -> researcher"),
        ("researcher", "research"),
        ("supervisor", "route -> data_analyst"),
        ("data_analyst", "fetch_market_data"),
        ("supervisor", "route -> synthesizer"),
        ("synthesizer", "write_report"),
        ("supervisor", "route -> finish"),
    ]
    report = response.report
    assert report.tickers == ["ACME", "INIT"]
    assert {source.id for source in report.sources} >= {"W1", "K1", "M1"}
    assert "## Market Snapshot" in report.markdown
    assert container.report_store.get(report.report_id) == report


async def test_llm_can_choose_data_first(settings: Settings) -> None:
    llm = scripted_llm(
        routing=RoutingDecision(next_agent="data_analyst", rationale="Numbers first")
    )
    container = AppContainer.assemble(
        settings, llm=llm, search_client=FakeSearchClient(), market_client=FakeMarketDataProvider()
    )
    response = await container.require_research().run(ResearchRequest(query="ACME vs INIT"))
    agents = [step.agent.value for step in response.trace if step.agent.value != "supervisor"]
    assert agents == ["data_analyst", "researcher", "synthesizer"]


async def test_degraded_mode_without_integrations() -> None:
    """Only an LLM configured: the run still completes and explains what is missing."""
    settings = make_settings()
    container = AppContainer.assemble(settings, llm=scripted_llm())
    response = await container.require_research().run(
        ResearchRequest(query="Compare ACME and INIT")
    )

    assert response.status is ResearchStatus.COMPLETED_WITH_WARNINGS
    assert any("TAVILY_API_KEY" in warning for warning in response.warnings)
    assert any("ALPHA_VANTAGE_API_KEY" in warning for warning in response.warnings)
    assert response.report.title.startswith("Insufficient evidence")


async def test_request_toggles_skip_workers(container: AppContainer) -> None:
    response = await container.require_research().run(
        ResearchRequest(
            query="ACME price action only",
            include_web_research=False,
            include_knowledge_base=False,
        )
    )
    agents = [step.agent.value for step in response.trace if step.agent.value != "supervisor"]
    assert agents == ["data_analyst", "synthesizer"]


async def test_iteration_limit_bounds_the_loop() -> None:
    settings = make_settings(agents=AgentSettings(max_iterations=3))
    llm = scripted_llm()
    graph = build_research_graph(
        AgentDependencies(
            llm=llm,
            settings=settings,
            search_client=FakeSearchClient(),
            market_service=None,
        )
    )
    state = initial_state("rpt_limit", ResearchRequest(query="ACME and INIT"))
    final = await graph.ainvoke(state, config={"recursion_limit": 25})
    assert final["report"] is not None
    assert final["iteration"] <= 5


async def test_stream_emits_events_in_order(container: AppContainer) -> None:
    events = [
        event
        async for event in container.require_research().stream(
            ResearchRequest(query="Compare ACME and INIT")
        )
    ]
    kinds = [event.event for event in events]
    assert kinds[0] == "started"
    assert kinds[-2:] == ["report", "completed"]
    steps = [event.data for event in events if event.event == "agent_step"]
    assert steps[0]["node"] == "supervisor"
    assert {step["agent"] for step in steps} == {
        "supervisor",
        "researcher",
        "data_analyst",
        "synthesizer",
    }


async def test_deterministic_routing(settings: Settings) -> None:
    settings = make_settings(agents=AgentSettings(routing_strategy=RoutingStrategy.DETERMINISTIC))
    llm = scripted_llm()
    container = AppContainer.assemble(
        settings, llm=llm, search_client=FakeSearchClient(), market_client=FakeMarketDataProvider()
    )
    await container.require_research().run(ResearchRequest(query="ACME vs INIT"))
    assert "RoutingDecision" not in llm.calls
