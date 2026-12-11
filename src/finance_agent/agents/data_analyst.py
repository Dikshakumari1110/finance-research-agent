"""The Data agent: quantitative market data for every ticker in the plan.

This agent is intentionally deterministic: it calls Alpha Vantage and computes
indicators in plain Python. No number in the final report passes through an
LLM, which removes an entire class of hallucination.
"""

from __future__ import annotations

import asyncio
import time

from finance_agent.agents.state import NodeUpdate, ResearchState
from finance_agent.logging_config import get_logger
from finance_agent.schemas.common import AgentName
from finance_agent.schemas.market import MarketSnapshot
from finance_agent.schemas.research import AgentStep
from finance_agent.services.market_data import MarketDataService

logger = get_logger(__name__)


class DataAnalystAgent:
    """LangGraph node collecting :class:`MarketSnapshot` objects."""

    def __init__(self, market_service: MarketDataService | None, *, max_tickers: int = 5) -> None:
        self._service = market_service
        self._max_tickers = max_tickers

    async def run(self, state: ResearchState) -> NodeUpdate:
        started = time.perf_counter()
        tickers = state.get("tickers", [])[: self._max_tickers]
        warnings: list[str] = []
        snapshots: dict[str, MarketSnapshot] = {}

        if self._service is None:
            warnings.append("Market data skipped: ALPHA_VANTAGE_API_KEY is not configured.")
        elif tickers:
            results = await asyncio.gather(
                *(self._service.get_snapshot(ticker) for ticker in tickers),
                return_exceptions=True,
            )
            for ticker, result in zip(tickers, results, strict=True):
                if isinstance(result, MarketSnapshot):
                    snapshots[ticker] = result
                else:
                    message = getattr(result, "message", None) or str(result)
                    warnings.append(f"Market data unavailable for {ticker}: {message}")
                    logger.warning("Snapshot failed", extra={"ticker": ticker, "error": message})

        detail = f"{len(snapshots)}/{len(tickers)} tickers with market data"
        if snapshots:
            detail += ": " + ", ".join(
                f"{t} {s.price.last_close:,.2f}" if s.price else t for t, s in snapshots.items()
            )
        return {
            "market_data": snapshots,
            "completed_agents": [AgentName.DATA_ANALYST.value],
            "warnings": warnings,
            "trace": [
                AgentStep(
                    agent=AgentName.DATA_ANALYST,
                    action="fetch_market_data",
                    detail=detail,
                    duration_ms=int((time.perf_counter() - started) * 1000),
                )
            ],
        }
