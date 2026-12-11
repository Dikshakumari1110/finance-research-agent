"""Models for the final financial report."""

from __future__ import annotations

from datetime import datetime
from enum import StrEnum

from pydantic import BaseModel, Field

from finance_agent.schemas.common import utc_now
from finance_agent.schemas.market import MarketSnapshot

DISCLAIMER = (
    "This report was generated automatically by an AI research system from public web "
    "sources, indexed documents and third-party market data. It is provided for "
    "informational and educational purposes only and does not constitute investment, "
    "financial, legal or tax advice. Data may be delayed, incomplete or inaccurate. "
    "Always verify information independently and consult a qualified professional before "
    "making investment decisions."
)


class SourceKind(StrEnum):
    WEB = "web"
    KNOWLEDGE_BASE = "knowledge_base"
    MARKET_DATA = "market_data"


class SourceReference(BaseModel):
    id: str = Field(description="Citation id used inline, e.g. 'W1', 'K2', 'M1'.")
    kind: SourceKind
    title: str
    url: str | None = None
    snippet: str | None = None
    published_date: str | None = None


class CompanyAnalysis(BaseModel):
    ticker: str = Field(description="Ticker symbol this analysis covers.")
    headline: str = Field(description="One-line thesis for the company.")
    analysis: str = Field(
        description="Two short paragraphs interpreting the data and research. Cite as [W1]."
    )
    strengths: list[str] = Field(default_factory=list)
    concerns: list[str] = Field(default_factory=list)


class ReportNarrative(BaseModel):
    """Structured LLM output written by the Synthesizer agent.

    Numbers shown in the report tables are rendered from market data directly;
    the narrative only interprets them.
    """

    title: str = Field(description="A specific, descriptive report title.")
    executive_summary: str = Field(
        description="3-5 sentences answering the user's question directly, with citations."
    )
    key_takeaways: list[str] = Field(
        default_factory=list, description="3-6 bullet-point takeaways, each with a citation."
    )
    company_analyses: list[CompanyAnalysis] = Field(default_factory=list)
    market_context: str = Field(
        default="", description="Relevant macro, sector or competitive context."
    )
    risks: list[str] = Field(default_factory=list, description="The most material risks.")
    outlook: str = Field(default="", description="Balanced forward-looking view. Not advice.")
    cited_source_ids: list[str] = Field(
        default_factory=list, description="Every source id cited anywhere in the narrative."
    )


class FinancialReport(BaseModel):
    """The final artefact returned to the user."""

    report_id: str
    title: str
    query: str
    tickers: list[str]
    report_type: str
    generated_at: datetime = Field(default_factory=utc_now)
    executive_summary: str
    key_takeaways: list[str] = Field(default_factory=list)
    company_analyses: list[CompanyAnalysis] = Field(default_factory=list)
    market_context: str = ""
    risks: list[str] = Field(default_factory=list)
    outlook: str = ""
    research_sentiment: str | None = None
    market_data: dict[str, MarketSnapshot] = Field(default_factory=dict)
    sources: list[SourceReference] = Field(default_factory=list)
    disclaimer: str = DISCLAIMER
    markdown: str = Field(default="", description="The full report rendered as Markdown.")
