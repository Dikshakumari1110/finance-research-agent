"""LangGraph assembly: a hub-and-spoke supervisor workflow.

.. code-block:: text

                         ┌──────────────┐
            START ──────►│  supervisor  │◄─────────────────────┐
                         └──────┬───────┘                      │
                 conditional    │ state["next_agent"]          │
          ┌─────────────────────┼─────────────────────┐        │
          ▼                     ▼                     ▼        │
    ┌───────────┐       ┌──────────────┐       ┌─────────────┐ │
    │ researcher│       │ data_analyst │       │ synthesizer │ │
    └─────┬─────┘       └──────┬───────┘       └──────┬──────┘ │
          └────────────────────┴──────────────────────┴────────┘
                         (every worker reports back)

    supervisor --"finish"--> END
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from langchain_core.language_models import BaseChatModel
from langgraph.graph import END, START, StateGraph

from finance_agent.agents.data_analyst import DataAnalystAgent
from finance_agent.agents.researcher import ResearcherAgent
from finance_agent.agents.state import ResearchState
from finance_agent.agents.supervisor import Supervisor, route_from_supervisor
from finance_agent.agents.synthesizer import SynthesizerAgent
from finance_agent.config import Settings
from finance_agent.integrations.tavily import WebSearchClient
from finance_agent.rag.retriever import KnowledgeRetriever
from finance_agent.reporting.renderer import ReportRenderer
from finance_agent.schemas.common import AgentName
from finance_agent.services.market_data import MarketDataService

GRAPH_NAME = "financial-research"


@dataclass(frozen=True)
class AgentDependencies:
    """Everything the agents need, injected from the application container."""

    llm: BaseChatModel
    settings: Settings
    search_client: WebSearchClient | None = None
    retriever: KnowledgeRetriever | None = None
    market_service: MarketDataService | None = None
    renderer: ReportRenderer | None = None


def build_research_graph(deps: AgentDependencies) -> Any:
    """Build and compile the research workflow.

    Returns a compiled LangGraph (``CompiledStateGraph``) that supports
    ``ainvoke`` and ``astream``.
    """
    settings = deps.settings
    supervisor = Supervisor(deps.llm, settings.agents)
    researcher = ResearcherAgent(
        deps.llm,
        search_client=deps.search_client,
        retriever=deps.retriever,
        max_queries=settings.tavily.max_queries,
        results_per_query=settings.tavily.max_results,
    )
    data_analyst = DataAnalystAgent(deps.market_service, max_tickers=settings.agents.max_tickers)
    synthesizer = SynthesizerAgent(deps.llm, deps.renderer)

    workflow = StateGraph(ResearchState)
    workflow.add_node(AgentName.SUPERVISOR.value, supervisor.run)
    workflow.add_node(AgentName.RESEARCHER.value, researcher.run)
    workflow.add_node(AgentName.DATA_ANALYST.value, data_analyst.run)
    workflow.add_node(AgentName.SYNTHESIZER.value, synthesizer.run)

    workflow.add_edge(START, AgentName.SUPERVISOR.value)
    workflow.add_conditional_edges(
        AgentName.SUPERVISOR.value,
        route_from_supervisor,
        {
            AgentName.RESEARCHER.value: AgentName.RESEARCHER.value,
            AgentName.DATA_ANALYST.value: AgentName.DATA_ANALYST.value,
            AgentName.SYNTHESIZER.value: AgentName.SYNTHESIZER.value,
            AgentName.FINISH.value: END,
        },
    )
    for worker in (AgentName.RESEARCHER, AgentName.DATA_ANALYST, AgentName.SYNTHESIZER):
        workflow.add_edge(worker.value, AgentName.SUPERVISOR.value)

    return workflow.compile(name=GRAPH_NAME)
