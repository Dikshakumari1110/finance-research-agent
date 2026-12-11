"""Report persistence.

An in-memory LRU store is used by default. The :class:`ReportStore` protocol
makes it straightforward to swap in Redis, Postgres or S3 later without
touching the API or the research service.
"""

from __future__ import annotations

import threading
from collections import OrderedDict
from typing import Protocol

from pydantic import BaseModel

from finance_agent.exceptions import NotFoundError
from finance_agent.schemas.report import FinancialReport


class ReportSummary(BaseModel):
    report_id: str
    title: str
    query: str
    tickers: list[str]
    generated_at: str


class ReportStore(Protocol):
    def save(self, report: FinancialReport) -> None: ...

    def get(self, report_id: str) -> FinancialReport: ...

    def list_recent(self, limit: int = 20) -> list[ReportSummary]: ...


class InMemoryReportStore:
    """Thread-safe, bounded, most-recent-first report store."""

    def __init__(self, max_items: int = 200) -> None:
        self._max_items = max_items
        self._reports: OrderedDict[str, FinancialReport] = OrderedDict()
        self._lock = threading.Lock()

    def save(self, report: FinancialReport) -> None:
        with self._lock:
            self._reports[report.report_id] = report
            self._reports.move_to_end(report.report_id)
            while len(self._reports) > self._max_items:
                self._reports.popitem(last=False)

    def get(self, report_id: str) -> FinancialReport:
        with self._lock:
            report = self._reports.get(report_id)
        if report is None:
            raise NotFoundError(f"Report '{report_id}' not found", details={"report_id": report_id})
        return report

    def list_recent(self, limit: int = 20) -> list[ReportSummary]:
        with self._lock:
            reports = list(reversed(self._reports.values()))[:limit]
        return [
            ReportSummary(
                report_id=report.report_id,
                title=report.title,
                query=report.query,
                tickers=report.tickers,
                generated_at=report.generated_at.isoformat(),
            )
            for report in reports
        ]
