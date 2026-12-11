"""Command-line interface: ``finance-agent --help``.

Commands
--------
serve     Start the FastAPI server.
research  Run the multi-agent workflow and save the Markdown report.
ingest    Index files or folders into the knowledge base.
search    Semantic search over the knowledge base.
market    Show a market snapshot for a ticker.
doctor    Show configuration and which integrations are available.
"""

from __future__ import annotations

import asyncio
import json
from collections.abc import Awaitable, Callable
from datetime import date
from pathlib import Path
from typing import Annotated, TypeVar

import typer
from rich.console import Console
from rich.markdown import Markdown
from rich.panel import Panel
from rich.table import Table

from finance_agent import __version__
from finance_agent.config import get_settings
from finance_agent.container import AppContainer
from finance_agent.exceptions import FinanceAgentError
from finance_agent.logging_config import configure_logging
from finance_agent.rag.loaders import SUPPORTED_EXTENSIONS
from finance_agent.reporting.formatting import fmt_large, fmt_pct, fmt_price, fmt_ratio_pct
from finance_agent.schemas.documents import DocumentMetadata, DocumentType
from finance_agent.schemas.research import ResearchRequest

app = typer.Typer(
    name="finance-agent",
    help="Multi-agent financial research system (LangGraph + Pinecone + Tavily + Alpha Vantage).",
    no_args_is_help=True,
    rich_markup_mode="rich",
)
console = Console()

T = TypeVar("T")

_AGENT_COLOURS = {
    "supervisor": "magenta",
    "researcher": "cyan",
    "data_analyst": "green",
    "synthesizer": "yellow",
}


def _run(factory: Callable[[AppContainer], Awaitable[T]]) -> T:
    """Build the container, run an async command, always close clients."""
    settings = get_settings()
    configure_logging("WARNING", settings.app.log_format.value)

    async def runner() -> T:
        container = AppContainer.from_settings(settings)
        try:
            return await factory(container)
        finally:
            await container.aclose()

    try:
        return asyncio.run(runner())
    except FinanceAgentError as exc:
        console.print(f"[bold red]Error:[/] {exc.message}")
        raise typer.Exit(code=1) from exc


@app.callback(invoke_without_command=True)
def main(
    version: Annotated[bool, typer.Option("--version", help="Show the version and exit.")] = False,
) -> None:
    if version:
        console.print(f"finance-research-agent {__version__}")
        raise typer.Exit


# --------------------------------------------------------------------------- #
# serve
# --------------------------------------------------------------------------- #
@app.command()
def serve(
    host: Annotated[str | None, typer.Option(help="Bind address (default: APP_HOST).")] = None,
    port: Annotated[int | None, typer.Option(help="Port (default: APP_PORT).")] = None,
    reload: Annotated[bool, typer.Option(help="Auto-reload on code changes.")] = False,
) -> None:
    """Start the FastAPI server."""
    import uvicorn

    settings = get_settings()
    uvicorn.run(
        "finance_agent.main:app",
        host=host or settings.app.host,
        port=port or settings.app.port,
        reload=reload,
        log_config=None,
    )


# --------------------------------------------------------------------------- #
# research
# --------------------------------------------------------------------------- #
@app.command()
def research(
    query: Annotated[str, typer.Argument(help="What do you want to know?")],
    ticker: Annotated[
        list[str] | None, typer.Option("--ticker", "-t", help="Explicit ticker (repeatable).")
    ] = None,
    output: Annotated[
        Path | None, typer.Option("--output", "-o", help="Write the Markdown report here.")
    ] = None,
    web: Annotated[bool, typer.Option(help="Include Tavily web research.")] = True,
    kb: Annotated[bool, typer.Option(help="Include the knowledge base.")] = True,
    market: Annotated[bool, typer.Option(help="Include Alpha Vantage market data.")] = True,
    as_json: Annotated[bool, typer.Option("--json", help="Print the report as JSON.")] = False,
) -> None:
    """Run the multi-agent workflow and print (or save) the report."""
    request = ResearchRequest(
        query=query,
        tickers=ticker or [],
        include_web_research=web,
        include_knowledge_base=kb,
        include_market_data=market,
    )

    async def command(container: AppContainer) -> None:
        service = container.require_research()
        report = None
        with console.status("[bold]Agents at work...[/]", spinner="dots"):
            async for event in service.stream(request):
                if event.event == "agent_step":
                    agent = str(event.data.get("agent", ""))
                    colour = _AGENT_COLOURS.get(agent, "white")
                    console.print(
                        f"[{colour}]●[/] [bold {colour}]{agent:<12}[/] "
                        f"{event.data.get('action', '')}  [dim]{event.data.get('detail', '')}[/]"
                    )
                elif event.event == "report":
                    report = event.data
                elif event.event == "completed":
                    for warning in event.data.get("warnings", []):
                        console.print(f"[yellow]⚠ {warning}[/]")
                elif event.event == "error":
                    raise FinanceAgentError(str(event.data.get("message")))
        if report is None:
            raise FinanceAgentError("No report was produced")

        if as_json:
            console.print_json(json.dumps(report, default=str))
        else:
            console.print()
            console.print(Markdown(report["markdown"]))
        if output:
            output.parent.mkdir(parents=True, exist_ok=True)
            output.write_text(report["markdown"], encoding="utf-8")
            console.print(f"\n[green]✔ Report saved to {output}[/]")

    _run(command)


# --------------------------------------------------------------------------- #
# ingest
# --------------------------------------------------------------------------- #
@app.command()
def ingest(
    paths: Annotated[list[Path], typer.Argument(help="Files or folders to index.", exists=True)],
    ticker: Annotated[str | None, typer.Option("--ticker", "-t")] = None,
    doc_type: Annotated[DocumentType, typer.Option("--doc-type")] = DocumentType.OTHER,
    title: Annotated[
        str | None, typer.Option(help="Title (single file only; defaults to file name).")
    ] = None,
    published: Annotated[str | None, typer.Option(help="Publication date, YYYY-MM-DD.")] = None,
) -> None:
    """Index documents (PDF, Markdown, text) into the knowledge base."""
    files = _expand_paths(paths)
    if not files:
        console.print("[yellow]No supported files found.[/]")
        raise typer.Exit(code=1)
    published_date = date.fromisoformat(published) if published else None

    async def command(container: AppContainer) -> None:
        pipeline = container.require_ingestion()
        table = Table("File", "Document ID", "Chunks", "Pages", "Contextualised", "Time")
        for path in files:
            metadata = DocumentMetadata(
                title=title if title and len(files) == 1 else path.stem.replace("_", " "),
                source=path.name,
                ticker=ticker,
                doc_type=doc_type,
                published_date=published_date,
            )
            with console.status(f"Indexing {path.name}..."):
                result = await pipeline.ingest_file(path.read_bytes(), path.name, metadata)
            table.add_row(
                path.name,
                result.document_id,
                str(result.chunks_indexed),
                str(result.pages or "—"),
                "yes" if result.contextualized else "no",
                f"{result.duration_ms / 1000:.1f}s",
            )
        console.print(table)

    _run(command)


def _expand_paths(paths: list[Path]) -> list[Path]:
    files: list[Path] = []
    for path in paths:
        if path.is_dir():
            files.extend(
                sorted(p for p in path.rglob("*") if p.suffix.lower() in SUPPORTED_EXTENSIONS)
            )
        elif path.suffix.lower() in SUPPORTED_EXTENSIONS:
            files.append(path)
    return files


# --------------------------------------------------------------------------- #
# search
# --------------------------------------------------------------------------- #
@app.command()
def search(
    query: Annotated[str, typer.Argument()],
    ticker: Annotated[list[str] | None, typer.Option("--ticker", "-t")] = None,
    top_k: Annotated[int, typer.Option("--top-k", "-k", min=1, max=50)] = 5,
) -> None:
    """Semantic search over the knowledge base."""

    async def command(container: AppContainer) -> None:
        retriever = container.require_retriever()
        results = await retriever.retrieve(query, tickers=ticker or [], top_k=top_k)
        if not results:
            console.print("[yellow]No matching passages.[/]")
            return
        for rank, chunk in enumerate(results, start=1):
            score = f"similarity {chunk.score:.3f}"
            if chunk.rerank_score is not None:
                score += f" · rerank {chunk.rerank_score:.3f}"
            console.print(
                Panel(
                    chunk.text[:900],
                    title=f"#{rank} {chunk.citation_label()}",
                    subtitle=score,
                    title_align="left",
                )
            )

    _run(command)


# --------------------------------------------------------------------------- #
# market
# --------------------------------------------------------------------------- #
@app.command()
def market(
    ticker: Annotated[str, typer.Argument(help="Ticker symbol, e.g. MSFT.")],
    news: Annotated[bool, typer.Option(help="Include news sentiment.")] = False,
) -> None:
    """Show a market snapshot (prices, indicators, fundamentals)."""

    async def command(container: AppContainer) -> None:
        snapshot = await container.require_market_service().get_snapshot(ticker, include_news=news)
        table = Table(title=f"{snapshot.ticker} market snapshot", show_header=False)
        table.add_column(style="bold")
        table.add_column(justify="right")
        if snapshot.price:
            p = snapshot.price
            for label, value in (
                ("Last close", f"{fmt_price(p.last_close)} ({p.last_date})"),
                (
                    "1D / 1W / 1M / 3M",
                    " / ".join(
                        fmt_pct(v)
                        for v in (
                            p.change_1d_pct,
                            p.return_1w_pct,
                            p.return_1m_pct,
                            p.return_3m_pct,
                        )
                    ),
                ),
                ("RSI (14)", f"{p.rsi_14 or '—'}"),
                ("Volatility (ann.)", fmt_pct(p.volatility_annualized_pct, signed=False)),
                ("Max drawdown", fmt_pct(p.max_drawdown_pct)),
                ("Trend", p.trend.replace("_", " ")),
            ):
                table.add_row(label, value)
        if snapshot.fundamentals:
            f = snapshot.fundamentals
            for label, value in (
                ("Company", f.name or "—"),
                ("Sector", f.sector or "—"),
                ("Market cap", fmt_large(f.market_capitalization)),
                ("P/E (fwd)", f"{f.pe_ratio or '—'} ({f.forward_pe or '—'})"),
                ("Profit margin", fmt_ratio_pct(f.profit_margin)),
                ("Revenue growth YoY", fmt_ratio_pct(f.quarterly_revenue_growth_yoy, signed=True)),
            ):
                table.add_row(label, value)
        if snapshot.news_sentiment:
            ns = snapshot.news_sentiment
            table.add_row("News sentiment", f"{ns.label} ({ns.article_count} articles)")
        console.print(table)
        for warning in snapshot.warnings:
            console.print(f"[yellow]⚠ {warning}[/]")

    _run(command)


# --------------------------------------------------------------------------- #
# doctor
# --------------------------------------------------------------------------- #
@app.command()
def doctor() -> None:
    """Show the effective configuration and which integrations are available."""
    settings = get_settings()
    table = Table("Integration", "Configured", title="Integrations")
    for name, ok in settings.integration_status().items():
        table.add_row(name, "[green]yes[/]" if ok else "[red]no[/]")
    console.print(table)

    details = Table(show_header=False, title="Settings")
    details.add_column(style="bold")
    details.add_column()
    for label, value in (
        ("LLM", f"{settings.llm.provider.value} / {settings.llm.resolved_model}"),
        (
            "Embeddings",
            f"{settings.embeddings.provider.value} / {settings.embeddings.resolved_model} "
            f"({settings.embeddings.resolved_dimensions}d)",
        ),
        ("Vector store", settings.rag.vector_store.value),
        ("Pinecone index", f"{settings.pinecone.index_name} (ns: {settings.pinecone.namespace})"),
        ("Routing strategy", settings.agents.routing_strategy.value),
        ("Contextual chunks", str(settings.rag.contextualize_chunks)),
        ("Reranking", str(settings.rag.rerank_enabled)),
    ):
        details.add_row(label, value)
    console.print(details)


if __name__ == "__main__":  # pragma: no cover
    app()
