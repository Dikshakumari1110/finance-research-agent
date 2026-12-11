"""Runs the research graph for API and CLI callers."""

from __future__ import annotations

import time
import uuid
from collections.abc import AsyncIterator
from typing import Any

from finance_agent.agents.graph import GRAPH_NAME
from finance_agent.agents.state import ResearchState, initial_state
from finance_agent.config import AgentSettings
from finance_agent.exceptions import FinanceAgentError
from finance_agent.logging_config import get_logger
from finance_agent.schemas.report import FinancialReport
from finance_agent.schemas.research import (
    AgentStep,
    ResearchEvent,
    ResearchRequest,
    ResearchResponse,
    ResearchStatus,
)
from finance_agent.services.report_store import ReportStore

logger = get_logger(__name__)


def new_report_id() -> str:
    return f"rpt_{uuid.uuid4().hex[:12]}"


class ResearchService:
    """Facade over the compiled LangGraph workflow."""

    def __init__(self, graph: Any, store: ReportStore, settings: AgentSettings) -> None:
        self._graph = graph
        self._store = store
        self._settings = settings

    async def run(self, request: ResearchRequest) -> ResearchResponse:
        """Execute the full workflow and return the finished report."""
        report_id = new_report_id()
        started = time.perf_counter()
        logger.info("Research started", extra={"report_id": report_id, "query": request.query})

        final: ResearchState = await self._graph.ainvoke(
            initial_state(report_id, request), config=self._config(report_id)
        )
        report = final.get("report")
        if report is None:
            raise FinanceAgentError("The workflow finished without producing a report")

        self._store.save(report)
        warnings = _dedupe(final.get("warnings", []))
        duration_ms = int((time.perf_counter() - started) * 1000)
        logger.info(
            "Research completed",
            extra={"report_id": report_id, "duration_ms": duration_ms, "warnings": len(warnings)},
        )
        return ResearchResponse(
            report_id=report_id,
            status=(
                ResearchStatus.COMPLETED_WITH_WARNINGS if warnings else ResearchStatus.COMPLETED
            ),
            duration_ms=duration_ms,
            report=report,
            trace=final.get("trace", []),
            warnings=warnings,
        )

    async def stream(self, request: ResearchRequest) -> AsyncIterator[ResearchEvent]:
        """Execute the workflow, yielding an event for every agent step."""
        report_id = new_report_id()
        started = time.perf_counter()
        report: FinancialReport | None = None
        warnings: list[str] = []

        yield ResearchEvent(event="started", data={"report_id": report_id, "query": request.query})
        try:
            async for chunk in self._graph.astream(
                initial_state(report_id, request),
                config=self._config(report_id),
                stream_mode="updates",
            ):
                for node, update in chunk.items():
                    if not update:
                        continue
                    for step in update.get("trace", []):
                        payload = (
                            step.model_dump(mode="json") if isinstance(step, AgentStep) else step
                        )
                        yield ResearchEvent(event="agent_step", data={"node": node, **payload})
                    warnings.extend(update.get("warnings", []))
                    if update.get("report") is not None:
                        report = update["report"]
        except FinanceAgentError as exc:
            yield ResearchEvent(event="error", data={"code": exc.code, "message": exc.message})
            return
        except Exception as exc:
            logger.exception("Streaming research failed", extra={"report_id": report_id})
            yield ResearchEvent(event="error", data={"code": "internal_error", "message": str(exc)})
            return

        if report is None:
            yield ResearchEvent(
                event="error",
                data={"code": "no_report", "message": "The workflow produced no report"},
            )
            return

        self._store.save(report)
        yield ResearchEvent(event="report", data=report.model_dump(mode="json"))
        yield ResearchEvent(
            event="completed",
            data={
                "report_id": report_id,
                "duration_ms": int((time.perf_counter() - started) * 1000),
                "warnings": _dedupe(warnings),
            },
        )

    def get_report(self, report_id: str) -> FinancialReport:
        return self._store.get(report_id)

    def _config(self, report_id: str) -> dict[str, Any]:
        return {
            "recursion_limit": self._settings.recursion_limit,
            "run_name": GRAPH_NAME,
            "tags": ["finance-research-agent"],
            "metadata": {"report_id": report_id},
        }


def _dedupe(items: list[str]) -> list[str]:
    return list(dict.fromkeys(items))
