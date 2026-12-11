"""Research endpoints: run the multi-agent workflow."""

from __future__ import annotations

from collections.abc import AsyncIterable

from fastapi import APIRouter, Depends
from fastapi.sse import EventSourceResponse, ServerSentEvent

from finance_agent.api.dependencies import get_research_service
from finance_agent.schemas.research import ResearchRequest, ResearchResponse
from finance_agent.services.research_service import ResearchService

router = APIRouter(prefix="/research", tags=["research"])


@router.post(
    "",
    response_model=ResearchResponse,
    summary="Run a research task and wait for the report",
)
async def run_research(
    request: ResearchRequest,
    service: ResearchService = Depends(get_research_service),
) -> ResearchResponse:
    """Run the full supervisor → researcher / data analyst → synthesizer workflow.

    Typical latency is 20-90 seconds depending on the LLM and the number of
    tickers. Use `/research/stream` to receive progress events while it runs.
    """
    return await service.run(request)


@router.post(
    "/stream",
    response_class=EventSourceResponse,
    summary="Run a research task and stream progress as Server-Sent Events",
)
async def stream_research(
    request: ResearchRequest,
    service: ResearchService = Depends(get_research_service),
) -> AsyncIterable[ServerSentEvent]:
    """Stream the workflow as it runs.

    Event types, in order: `started`, `agent_step` (one per agent action),
    `report` (the full report JSON), and `completed`. An `error` event replaces
    `report`/`completed` if the run fails.
    """
    async for event in service.stream(request):
        yield ServerSentEvent(event=event.event, data=event.data)
