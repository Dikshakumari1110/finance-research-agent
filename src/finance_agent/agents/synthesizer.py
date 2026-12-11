"""The Synthesizer agent: writes the final, cited financial report.

The LLM writes the *narrative* (:class:`ReportNarrative`). Everything
quantitative (tables, metrics) and the source list are assembled from data,
then rendered to Markdown by :class:`ReportRenderer`.

Guardrails:

* With no evidence at all, no LLM call is made; an "insufficient evidence"
  report is produced instead of letting the model answer from memory.
* Citations in the narrative are cross-checked against the evidence; the
  source list only contains ids that actually exist.
"""

from __future__ import annotations

import time
from datetime import date

from langchain_core.language_models import BaseChatModel

from finance_agent.agents.evidence import (
    collect_sources,
    extract_citations,
    format_market_data,
    format_research,
)
from finance_agent.agents.state import NodeUpdate, ResearchState
from finance_agent.exceptions import LLMResponseError
from finance_agent.llm.structured import invoke_structured
from finance_agent.logging_config import get_logger
from finance_agent.prompts import SYNTHESIZER_SYSTEM, SYNTHESIZER_USER
from finance_agent.reporting.formatting import fmt_pct, fmt_price
from finance_agent.reporting.renderer import ReportRenderer
from finance_agent.schemas.common import AgentName
from finance_agent.schemas.market import MarketSnapshot
from finance_agent.schemas.report import (
    CompanyAnalysis,
    FinancialReport,
    ReportNarrative,
    SourceReference,
)
from finance_agent.schemas.research import AgentStep, ResearchFindings

logger = get_logger(__name__)


class SynthesizerAgent:
    """LangGraph node producing the :class:`FinancialReport`."""

    def __init__(self, llm: BaseChatModel, renderer: ReportRenderer | None = None) -> None:
        self._llm = llm
        self._renderer = renderer or ReportRenderer()

    async def run(self, state: ResearchState) -> NodeUpdate:
        started = time.perf_counter()
        plan = state["plan"]
        market_data = state.get("market_data", {})
        research = state.get("research")
        web_results = state.get("web_results", [])
        kb_results = state.get("kb_results", [])
        sources = collect_sources(web_results, kb_results, list(market_data))
        warnings: list[str] = []

        has_evidence = bool(market_data or web_results or kb_results)
        if not has_evidence:
            narrative = insufficient_evidence_narrative(state["query"])
            warnings.append("No evidence was gathered; the report states this explicitly.")
        else:
            try:
                narrative = await invoke_structured(
                    self._llm,
                    ReportNarrative,
                    system_prompt=SYNTHESIZER_SYSTEM,
                    user_prompt=SYNTHESIZER_USER.format(
                        today=date.today().isoformat(),
                        query=state["query"],
                        report_type=plan.report_type.value,
                        research=format_research(research),
                        market_data=format_market_data(market_data.values()),
                        sources=_format_source_index(sources),
                    ),
                    operation="synthesizer.write",
                )
            except LLMResponseError as exc:
                logger.warning("Synthesis LLM failed; using fallback narrative", exc_info=exc)
                narrative = fallback_narrative(state["query"], research, market_data)
                warnings.append("Report writer LLM call failed; a data-only report was produced.")

        report = FinancialReport(
            report_id=state["report_id"],
            title=narrative.title,
            query=state["query"],
            tickers=list(state.get("tickers", [])),
            report_type=plan.report_type.value,
            executive_summary=narrative.executive_summary,
            key_takeaways=narrative.key_takeaways,
            company_analyses=narrative.company_analyses,
            market_context=narrative.market_context,
            risks=narrative.risks,
            outlook=narrative.outlook,
            research_sentiment=research.sentiment.value if research else None,
            market_data=market_data,
            sources=select_cited_sources(narrative, sources),
        )
        report = report.model_copy(update={"markdown": self._renderer.render(report)})

        return {
            "report": report,
            "completed_agents": [AgentName.SYNTHESIZER.value],
            "warnings": warnings,
            "trace": [
                AgentStep(
                    agent=AgentName.SYNTHESIZER,
                    action="write_report",
                    detail=(
                        f"'{report.title}' - {len(report.company_analyses)} company analyses, "
                        f"{len(report.sources)} sources"
                    ),
                    duration_ms=int((time.perf_counter() - started) * 1000),
                )
            ],
        }


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def select_cited_sources(
    narrative: ReportNarrative, sources: list[SourceReference]
) -> list[SourceReference]:
    """Keep sources cited in the narrative; fall back to all sources if none are."""
    texts = [
        narrative.executive_summary,
        narrative.market_context,
        narrative.outlook,
        *narrative.key_takeaways,
        *narrative.risks,
        *(analysis.analysis for analysis in narrative.company_analyses),
        *(item for analysis in narrative.company_analyses for item in analysis.strengths),
        *(item for analysis in narrative.company_analyses for item in analysis.concerns),
    ]
    cited = extract_citations(texts) | set(narrative.cited_source_ids)
    selected = [source for source in sources if source.id in cited]
    return selected or sources


def insufficient_evidence_narrative(query: str) -> ReportNarrative:
    return ReportNarrative(
        title="Insufficient evidence to answer the request",
        executive_summary=(
            "No market data, web sources or knowledge-base documents could be retrieved for "
            f"this request ('{query}'). Rather than answer from the model's memory, which may "
            "be outdated or wrong, this report is intentionally empty. Check that the API keys "
            "are configured and that the request names a listed company or ticker."
        ),
        key_takeaways=[],
    )


def fallback_narrative(
    query: str,
    research: ResearchFindings | None,
    market_data: dict[str, MarketSnapshot],
) -> ReportNarrative:
    """A data-only narrative used when the writer LLM fails."""
    analyses = []
    for ticker, snap in market_data.items():
        if snap.price:
            p = snap.price
            body = (
                f"{ticker} last closed at {fmt_price(p.last_close)} on {p.last_date}, "
                f"{fmt_pct(p.return_1m_pct)} over one month and {fmt_pct(p.return_3m_pct)} over "
                f"three months, with annualised volatility of "
                f"{fmt_pct(p.volatility_annualized_pct, signed=False)} [M1]."
            )
        else:
            body = f"Price history for {ticker} was unavailable [M1]."
        analyses.append(CompanyAnalysis(ticker=ticker, headline="Data summary", analysis=body))
    summary = research.summary if research else "Qualitative research was not available."
    return ReportNarrative(
        title=f"Research summary: {query[:80]}",
        executive_summary=summary,
        key_takeaways=[
            finding.statement for finding in (research.key_findings if research else [])
        ][:5],
        company_analyses=analyses,
        risks=research.risks if research else [],
    )


def _format_source_index(sources: list[SourceReference]) -> str:
    if not sources:
        return "(none)"
    return "\n".join(f"[{source.id}] {source.title}" for source in sources)
