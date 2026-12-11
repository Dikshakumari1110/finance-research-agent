"""Market-data service, report store, rendering and formatting."""

from __future__ import annotations

import pytest

from finance_agent.exceptions import NotFoundError, RateLimitError, SymbolNotFoundError
from finance_agent.reporting import formatting
from finance_agent.reporting.renderer import ReportRenderer
from finance_agent.schemas.report import FinancialReport, SourceKind, SourceReference
from finance_agent.services.market_data import MarketDataService
from finance_agent.services.report_store import InMemoryReportStore
from tests.fakes import FakeMarketDataProvider


class TestMarketDataService:
    async def test_full_snapshot(self) -> None:
        snapshot = await MarketDataService(FakeMarketDataProvider()).get_snapshot("acme")
        assert snapshot.ticker == "ACME"
        assert snapshot.price is not None
        assert snapshot.fundamentals is not None
        assert snapshot.news_sentiment is None
        assert snapshot.warnings == []
        assert snapshot.has_data

    async def test_news_is_optional(self) -> None:
        service = MarketDataService(FakeMarketDataProvider(), include_news=True)
        snapshot = await service.get_snapshot("ACME")
        assert snapshot.news_sentiment is not None
        snapshot = await service.get_snapshot("ACME", include_news=False)
        assert snapshot.news_sentiment is None

    async def test_partial_failure_is_a_warning(self) -> None:
        provider = FakeMarketDataProvider(overview_unavailable=["ACME"])
        snapshot = await MarketDataService(provider).get_snapshot("ACME")
        assert snapshot.price is not None
        assert snapshot.fundamentals is None
        assert snapshot.warnings
        assert "fundamentals unavailable" in snapshot.warnings[0]

    async def test_unknown_symbol(self) -> None:
        with pytest.raises(SymbolNotFoundError):
            await MarketDataService(FakeMarketDataProvider()).get_snapshot("ZZZZ")

    async def test_rate_limit_propagates(self) -> None:
        with pytest.raises(RateLimitError):
            await MarketDataService(FakeMarketDataProvider(rate_limited=True)).get_snapshot("ACME")

    async def test_invalid_ticker(self) -> None:
        with pytest.raises(ValueError, match="not a valid ticker"):
            await MarketDataService(FakeMarketDataProvider()).get_snapshot("not a ticker!")


def make_report(report_id: str = "rpt_1") -> FinancialReport:
    return FinancialReport(
        report_id=report_id,
        title="Test report",
        query="q",
        tickers=["ACME"],
        report_type="single_company",
        executive_summary="Summary [W1].",
        key_takeaways=["One"],
        risks=["Risk"],
        sources=[
            SourceReference(id="W1", kind=SourceKind.WEB, title="A | B", url="https://x.com"),
            SourceReference(id="K1", kind=SourceKind.KNOWLEDGE_BASE, title="Internal note"),
        ],
    )


class TestReportStore:
    def test_save_get_and_list(self) -> None:
        store = InMemoryReportStore(max_items=2)
        for index in range(3):
            store.save(make_report(f"rpt_{index}"))
        assert [summary.report_id for summary in store.list_recent()] == ["rpt_2", "rpt_1"]
        assert store.get("rpt_2").title == "Test report"
        with pytest.raises(NotFoundError):
            store.get("rpt_0")


class TestRenderer:
    def test_sections_and_escaping(self) -> None:
        markdown = ReportRenderer().render(make_report())
        assert markdown.startswith("# Test report\n")
        assert "## Executive Summary" in markdown
        assert "## Key Takeaways" in markdown
        assert "## Market Snapshot" not in markdown  # no market data -> no table
        assert "[A \\| B](https://x.com)" in markdown
        assert "*(internal knowledge base)*" in markdown
        assert "**Disclaimer:**" in markdown
        assert "\n\n---\n" in markdown  # thematic break is separated from the list


class TestFormatting:
    def test_values(self) -> None:
        assert formatting.fmt_pct(12.345) == "+12.3%"
        assert formatting.fmt_pct(-1.0, signed=False) == "-1.0%"
        assert formatting.fmt_ratio_pct(0.256) == "25.6%"
        assert formatting.fmt_large(2.5e12) == "$2.50T"
        assert formatting.fmt_large(3.4e9, currency="EUR") == "3.40B"
        assert formatting.fmt_large(950) == "$950"
        assert formatting.fmt_price(12.5) == "$12.50"
        assert formatting.fmt_price(12.5, "EUR") == "12.50 EUR"
        assert formatting.fmt_volume(1_500_000) == "1.50M"
        assert formatting.fmt_number(1234.5678) == "1,234.57"

    def test_missing_values(self) -> None:
        for formatter in (
            formatting.fmt_pct,
            formatting.fmt_ratio_pct,
            formatting.fmt_large,
            formatting.fmt_price,
            formatting.fmt_number,
            formatting.fmt_volume,
        ):
            assert formatter(None) == formatting.PLACEHOLDER
