"""Turn gathered evidence into compact, citable prompt text and source lists.

Citation ids are stable across the workflow:

* ``W1..Wn`` - web results (Tavily)
* ``K1..Kn`` - knowledge-base passages (Pinecone)
* ``M1``     - market data (Alpha Vantage)
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Sequence

from finance_agent.reporting.formatting import (
    fmt_large,
    fmt_number,
    fmt_pct,
    fmt_price,
    fmt_ratio_pct,
    fmt_volume,
)
from finance_agent.schemas.documents import RetrievedChunk
from finance_agent.schemas.market import MarketSnapshot
from finance_agent.schemas.report import SourceKind, SourceReference
from finance_agent.schemas.research import ResearchFindings, WebSearchResult

MARKET_DATA_SOURCE_ID = "M1"
_CITATION = re.compile(r"\[([WKM]\d{1,3})\]")
_EVIDENCE_CHARS = 1200


def kb_source_id(position: int) -> str:
    """Citation id for the knowledge-base passage at ``position`` (0-based)."""
    return f"K{position + 1}"


def _trim(text: str, limit: int = _EVIDENCE_CHARS) -> str:
    text = " ".join(text.split())
    return text if len(text) <= limit else text[:limit].rsplit(" ", 1)[0] + " ..."


# --------------------------------------------------------------------------- #
# Prompt formatting
# --------------------------------------------------------------------------- #
def format_web_evidence(results: Sequence[WebSearchResult]) -> str:
    if not results:
        return "(no web evidence)"
    blocks = []
    for result in results:
        date = f" ({result.published_date})" if result.published_date else ""
        blocks.append(
            f"[{result.id}] {result.title}{date}\nURL: {result.url}\n{_trim(result.content)}"
        )
    return "\n\n".join(blocks)


def format_kb_evidence(chunks: Sequence[RetrievedChunk]) -> str:
    if not chunks:
        return "(no knowledge-base evidence)"
    blocks = []
    for position, chunk in enumerate(chunks):
        meta = ", ".join(
            part for part in (chunk.ticker, chunk.doc_type, chunk.published_date) if part
        )
        context = f"\nContext: {chunk.context}" if chunk.context else ""
        blocks.append(
            f"[{kb_source_id(position)}] {chunk.citation_label()}"
            f"{f' ({meta})' if meta else ''}{context}\n{_trim(chunk.text)}"
        )
    return "\n\n".join(blocks)


def format_research(findings: ResearchFindings | None) -> str:
    if findings is None:
        return "(no research findings)"
    lines = [f"Summary: {findings.summary}", f"Overall tone: {findings.sentiment.value}"]
    if findings.key_findings:
        lines.append("Key findings:")
        lines.extend(
            f"- {item.statement} [{', '.join(item.source_ids) or 'uncited'}]"
            for item in findings.key_findings
        )
    for label, items in (
        ("Catalysts", findings.catalysts),
        ("Risks", findings.risks),
        ("Information gaps", findings.information_gaps),
    ):
        if items:
            lines.append(f"{label}:")
            lines.extend(f"- {item}" for item in items)
    return "\n".join(lines)


def format_market_data(snapshots: Iterable[MarketSnapshot]) -> str:
    blocks = [_format_snapshot(snapshot) for snapshot in snapshots]
    return "\n\n".join(blocks) if blocks else "(no market data)"


def _format_snapshot(snap: MarketSnapshot) -> str:
    f = snap.fundamentals
    header = snap.ticker
    if f and f.name:
        header += f" - {f.name}"
        if f.sector:
            header += f" ({f.sector}{' / ' + f.industry if f.industry else ''})"
    lines = [header]
    currency = f.currency if f else None

    if snap.price:
        p = snap.price
        lines.append(
            f"  Price: last close {fmt_price(p.last_close, currency)} on {p.last_date}; "
            f"1D {fmt_pct(p.change_1d_pct)}, 1W {fmt_pct(p.return_1w_pct)}, "
            f"1M {fmt_pct(p.return_1m_pct)}, 3M {fmt_pct(p.return_3m_pct)}"
        )
        lines.append(
            f"  Technicals: SMA20 {fmt_number(p.sma_20)}, SMA50 {fmt_number(p.sma_50)}, "
            f"RSI14 {fmt_number(p.rsi_14, 1)}, trend {p.trend}, "
            f"annualised volatility {fmt_pct(p.volatility_annualized_pct, signed=False)}, "
            f"max drawdown {fmt_pct(p.max_drawdown_pct)}, "
            f"range {fmt_price(p.period_low, currency)}-{fmt_price(p.period_high, currency)}, "
            f"avg volume (20d) {fmt_volume(p.average_volume_20d)} "
            f"[{p.observations} sessions]"
        )
    if f:
        lines.append(
            f"  Valuation: market cap {fmt_large(f.market_capitalization, currency)}; "
            f"P/E {fmt_number(f.pe_ratio, 1)}; forward P/E {fmt_number(f.forward_pe, 1)}; "
            f"PEG {fmt_number(f.peg_ratio)}; P/B {fmt_number(f.price_to_book)}; "
            f"EPS {fmt_number(f.eps)}; dividend yield {fmt_ratio_pct(f.dividend_yield, 2)}"
        )
        revenue_growth = fmt_ratio_pct(f.quarterly_revenue_growth_yoy, signed=True)
        earnings_growth = fmt_ratio_pct(f.quarterly_earnings_growth_yoy, signed=True)
        lines.append(
            f"  Profitability & growth: profit margin {fmt_ratio_pct(f.profit_margin)}; "
            f"operating margin {fmt_ratio_pct(f.operating_margin)}; "
            f"ROE {fmt_ratio_pct(f.return_on_equity)}; "
            f"revenue TTM {fmt_large(f.revenue_ttm, currency)}; "
            f"quarterly revenue growth YoY {revenue_growth}; "
            f"quarterly earnings growth YoY {earnings_growth}"
        )
        lines.append(
            f"  Other: beta {fmt_number(f.beta)}; 52-week range "
            f"{fmt_price(f.week_52_low, currency)}-{fmt_price(f.week_52_high, currency)}; "
            f"analyst target {fmt_price(f.analyst_target_price, currency)}"
        )
    if snap.news_sentiment:
        ns = snap.news_sentiment
        lines.append(
            f"  News sentiment: {ns.label} (score {fmt_number(ns.average_score, 3)}, "
            f"{ns.article_count} articles)"
        )
    if snap.warnings:
        lines.append(f"  Data warnings: {'; '.join(snap.warnings)}")
    return "\n".join(lines)


# --------------------------------------------------------------------------- #
# Sources & citations
# --------------------------------------------------------------------------- #
def collect_sources(
    web_results: Sequence[WebSearchResult],
    kb_results: Sequence[RetrievedChunk],
    market_tickers: Sequence[str],
) -> list[SourceReference]:
    sources = [
        SourceReference(
            id=result.id,
            kind=SourceKind.WEB,
            title=result.title,
            url=result.url,
            snippet=_trim(result.content, 280),
            published_date=result.published_date,
        )
        for result in web_results
    ]
    sources.extend(
        SourceReference(
            id=kb_source_id(position),
            kind=SourceKind.KNOWLEDGE_BASE,
            title=chunk.citation_label(),
            url=chunk.source if chunk.source.startswith(("http://", "https://")) else None,
            snippet=_trim(chunk.text, 280),
            published_date=chunk.published_date,
        )
        for position, chunk in enumerate(kb_results)
    )
    if market_tickers:
        sources.append(
            SourceReference(
                id=MARKET_DATA_SOURCE_ID,
                kind=SourceKind.MARKET_DATA,
                title=(
                    "Alpha Vantage market data (daily prices, company overview) for "
                    + ", ".join(market_tickers)
                ),
                url="https://www.alphavantage.co/",
            )
        )
    return sources


def extract_citations(texts: Iterable[str]) -> set[str]:
    """Every ``[W1]``-style citation id that appears in ``texts``."""
    return {match for text in texts for match in _CITATION.findall(text)}
