"""Render :class:`FinancialReport` objects to Markdown with Jinja2."""

from __future__ import annotations

from jinja2 import Environment, PackageLoader, StrictUndefined

from finance_agent.reporting import formatting
from finance_agent.schemas.report import FinancialReport, SourceKind


class ReportRenderer:
    """Markdown renderer. Tables are generated from data, never from the LLM."""

    def __init__(self, template_name: str = "report.md.j2") -> None:
        self._env = Environment(
            loader=PackageLoader("finance_agent.reporting", "templates"),
            autoescape=False,  # output is Markdown, not HTML
            trim_blocks=True,
            lstrip_blocks=True,
            keep_trailing_newline=True,
            undefined=StrictUndefined,
        )
        self._env.filters.update(
            {
                "pct": formatting.fmt_pct,
                "ratio_pct": formatting.fmt_ratio_pct,
                "price": formatting.fmt_price,
                "large": formatting.fmt_large,
                "number": formatting.fmt_number,
                "volume": formatting.fmt_volume,
                "md_cell": _escape_table_cell,
            }
        )
        self._template = self._env.get_template(template_name)

    def render(self, report: FinancialReport) -> str:
        snapshots = list(report.market_data.values())
        return (
            self._template.render(
                report=report,
                snapshots=snapshots,
                priced=[snap for snap in snapshots if snap.price is not None],
                fundamentals=[snap for snap in snapshots if snap.fundamentals is not None],
                sentiment=[snap for snap in snapshots if snap.news_sentiment is not None],
                data_warnings=[
                    f"{snap.ticker}: {warning}" for snap in snapshots for warning in snap.warnings
                ],
                web_sources=[s for s in report.sources if s.kind is SourceKind.WEB],
                kb_sources=[s for s in report.sources if s.kind is SourceKind.KNOWLEDGE_BASE],
                data_sources=[s for s in report.sources if s.kind is SourceKind.MARKET_DATA],
                placeholder=formatting.PLACEHOLDER,
            ).strip()
            + "\n"
        )


def _escape_table_cell(value: object) -> str:
    return str(value).replace("|", "\\|").replace("\n", " ")
