"""Models for the research workflow: plans, findings, trace and API payloads."""

from __future__ import annotations

from datetime import datetime
from enum import StrEnum
from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator

from finance_agent.schemas.common import (
    AgentName,
    Sentiment,
    is_valid_ticker,
    normalize_ticker,
    utc_now,
)
from finance_agent.schemas.report import FinancialReport


class ReportType(StrEnum):
    SINGLE_COMPANY = "single_company"
    COMPARISON = "comparison"
    SECTOR = "sector"
    MARKET = "market"
    GENERAL = "general"


# --------------------------------------------------------------------------- #
# Structured LLM outputs
# --------------------------------------------------------------------------- #
class ResearchPlan(BaseModel):
    """Produced by the supervisor on its first turn."""

    objective: str = Field(description="One sentence restating what the user wants to learn.")
    tickers: list[str] = Field(
        default_factory=list,
        description="Exchange ticker symbols in upper case (e.g. NVDA, MSFT). Empty if none apply.",
    )
    companies: list[str] = Field(
        default_factory=list, description="Company names matching the tickers, same order."
    )
    report_type: ReportType = Field(
        default=ReportType.GENERAL, description="The kind of report that best fits the request."
    )
    research_questions: list[str] = Field(
        default_factory=list,
        description="2-4 focused web search queries that would answer the request.",
    )
    needs_market_data: bool = Field(
        default=True, description="True when prices, valuation or fundamentals are relevant."
    )
    needs_web_research: bool = Field(
        default=True, description="True when recent news, analysis or events are relevant."
    )
    needs_knowledge_base: bool = Field(
        default=True,
        description="True when internal documents (filings, transcripts, notes) may help.",
    )

    @field_validator("tickers")
    @classmethod
    def _clean_tickers(cls, value: list[str]) -> list[str]:
        """LLM output is untrusted: keep valid symbols, drop the rest, de-duplicate."""
        seen: dict[str, None] = {}
        for raw in value:
            if is_valid_ticker(raw):
                seen.setdefault(normalize_ticker(raw), None)
        return list(seen)


class RoutingDecision(BaseModel):
    """The supervisor's choice of the next worker."""

    next_agent: Literal["researcher", "data_analyst", "synthesizer", "finish"] = Field(
        description="The worker that should act next, or 'finish' when the report is done."
    )
    rationale: str = Field(description="One short sentence explaining the choice.")


class KeyFinding(BaseModel):
    statement: str = Field(description="A specific, factual finding in one or two sentences.")
    source_ids: list[str] = Field(
        default_factory=list, description="Ids of the sources supporting it, e.g. ['W1', 'K2']."
    )


class ResearchFindings(BaseModel):
    """Produced by the Researcher agent from web and knowledge-base evidence."""

    summary: str = Field(description="A concise synthesis of the evidence (3-5 sentences).")
    key_findings: list[KeyFinding] = Field(default_factory=list)
    sentiment: Sentiment = Field(
        default=Sentiment.NEUTRAL, description="Overall tone of the evidence."
    )
    catalysts: list[str] = Field(default_factory=list, description="Potential positive drivers.")
    risks: list[str] = Field(default_factory=list, description="Material risks or headwinds.")
    information_gaps: list[str] = Field(
        default_factory=list, description="Questions the evidence could not answer."
    )


# --------------------------------------------------------------------------- #
# Evidence & trace
# --------------------------------------------------------------------------- #
class WebSearchResult(BaseModel):
    id: str = Field(description="Citation id, e.g. 'W3'.")
    title: str
    url: str
    content: str
    score: float | None = None
    published_date: str | None = None
    query: str


class AgentStep(BaseModel):
    """One entry of the execution trace returned to clients."""

    agent: AgentName
    action: str
    detail: str = ""
    duration_ms: int | None = None
    timestamp: datetime = Field(default_factory=utc_now)


# --------------------------------------------------------------------------- #
# API payloads
# --------------------------------------------------------------------------- #
class ResearchRequest(BaseModel):
    query: str = Field(
        min_length=5,
        max_length=2000,
        examples=["Compare NVIDIA and AMD on AI data-center growth, valuation and key risks."],
    )
    tickers: list[str] = Field(
        default_factory=list,
        max_length=20,
        description="Optional explicit tickers; otherwise they are inferred from the query.",
        examples=[["NVDA", "AMD"]],
    )
    include_web_research: bool = True
    include_knowledge_base: bool = True
    include_market_data: bool = True

    @field_validator("tickers")
    @classmethod
    def _normalise(cls, value: list[str]) -> list[str]:
        return list(dict.fromkeys(normalize_ticker(t) for t in value))


class ResearchStatus(StrEnum):
    COMPLETED = "completed"
    COMPLETED_WITH_WARNINGS = "completed_with_warnings"


class ResearchResponse(BaseModel):
    report_id: str
    status: ResearchStatus
    duration_ms: int
    report: FinancialReport
    trace: list[AgentStep]
    warnings: list[str] = Field(default_factory=list)


class ResearchEvent(BaseModel):
    """A Server-Sent Event emitted by the streaming endpoint."""

    event: Literal["started", "agent_step", "report", "error", "completed"]
    data: dict[str, Any]
