"""Shared LangGraph state for the research workflow.

Every node receives the full state and returns a *partial* update. Keys
annotated with ``operator.add`` are reducers: updates are appended instead of
overwritten, which lets every agent contribute to the trace and warnings.
"""

from __future__ import annotations

import operator
from typing import Annotated, Any, TypedDict

from finance_agent.schemas.documents import RetrievedChunk
from finance_agent.schemas.market import MarketSnapshot
from finance_agent.schemas.report import FinancialReport
from finance_agent.schemas.research import (
    AgentStep,
    ResearchFindings,
    ResearchPlan,
    ResearchRequest,
    WebSearchResult,
)


class ResearchState(TypedDict, total=False):
    # ----------------------------- inputs ----------------------------- #
    report_id: str
    query: str
    requested_tickers: list[str]
    include_web_research: bool
    include_knowledge_base: bool
    include_market_data: bool

    # ---------------------------- supervisor --------------------------- #
    plan: ResearchPlan
    tickers: list[str]
    next_agent: str
    iteration: int
    completed_agents: Annotated[list[str], operator.add]

    # ----------------------------- workers ----------------------------- #
    web_results: list[WebSearchResult]
    kb_results: list[RetrievedChunk]
    research: ResearchFindings
    market_data: dict[str, MarketSnapshot]
    report: FinancialReport

    # -------------------------- observability -------------------------- #
    trace: Annotated[list[AgentStep], operator.add]
    warnings: Annotated[list[str], operator.add]


def initial_state(report_id: str, request: ResearchRequest) -> ResearchState:
    """Build the input state for one research run."""
    return ResearchState(
        report_id=report_id,
        query=request.query.strip(),
        requested_tickers=list(request.tickers),
        include_web_research=request.include_web_research,
        include_knowledge_base=request.include_knowledge_base,
        include_market_data=request.include_market_data,
        iteration=0,
        completed_agents=[],
        trace=[],
        warnings=[],
    )


NodeUpdate = dict[str, Any]
"""Partial state returned by a node."""
