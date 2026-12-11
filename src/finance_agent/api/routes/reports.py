"""Retrieve previously generated reports."""

from __future__ import annotations

from fastapi import APIRouter, Depends, Query
from fastapi.responses import PlainTextResponse

from finance_agent.api.dependencies import get_report_store
from finance_agent.schemas.report import FinancialReport
from finance_agent.services.report_store import ReportStore, ReportSummary

router = APIRouter(prefix="/reports", tags=["reports"])


@router.get("", response_model=list[ReportSummary], summary="List recent reports")
async def list_reports(
    limit: int = Query(20, ge=1, le=100),
    store: ReportStore = Depends(get_report_store),
) -> list[ReportSummary]:
    return store.list_recent(limit)


@router.get("/{report_id}", response_model=FinancialReport, summary="Get a report as JSON")
async def get_report(
    report_id: str, store: ReportStore = Depends(get_report_store)
) -> FinancialReport:
    return store.get(report_id)


@router.get(
    "/{report_id}/markdown",
    response_class=PlainTextResponse,
    summary="Get a report as Markdown",
    responses={200: {"content": {"text/markdown": {}}}},
)
async def get_report_markdown(
    report_id: str,
    download: bool = Query(False, description="Send as a file attachment."),
    store: ReportStore = Depends(get_report_store),
) -> PlainTextResponse:
    report = store.get(report_id)
    headers = (
        {"Content-Disposition": f'attachment; filename="{report_id}.md"'} if download else None
    )
    return PlainTextResponse(report.markdown, media_type="text/markdown", headers=headers)
