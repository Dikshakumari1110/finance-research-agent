"""Translate exceptions into a consistent JSON error envelope.

Every error response has the shape::

    {
        "error": {"code": "symbol_not_found", "message": "...", "details": {...}},
        "request_id": "4f0c...",
    }
"""

from __future__ import annotations

from typing import Any

from fastapi import FastAPI, Request
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

from finance_agent.exceptions import FinanceAgentError
from finance_agent.logging_config import get_logger

logger = get_logger(__name__)


def error_body(
    request: Request, code: str, message: str, details: dict[str, Any] | None = None
) -> dict[str, Any]:
    safe_details = jsonable_encoder(details or {}, custom_encoder={BaseException: str})
    return {
        "error": {"code": code, "message": message, "details": safe_details},
        "request_id": getattr(request.state, "request_id", None),
    }


def register_exception_handlers(app: FastAPI) -> None:
    @app.exception_handler(FinanceAgentError)
    async def _domain_error(request: Request, exc: FinanceAgentError) -> JSONResponse:
        log = logger.error if exc.status_code >= 500 else logger.info
        log("Request failed: %s", exc.message, extra={"code": exc.code})
        return JSONResponse(
            status_code=exc.status_code,
            content=error_body(request, exc.code, exc.message, exc.details),
        )

    @app.exception_handler(RequestValidationError)
    async def _validation_error(request: Request, exc: RequestValidationError) -> JSONResponse:
        errors = [
            {"loc": list(err.get("loc", [])), "msg": err.get("msg"), "type": err.get("type")}
            for err in exc.errors()
        ]  # deliberately drops "ctx"/"input", which may hold non-JSON objects
        return JSONResponse(
            status_code=422,
            content=error_body(
                request, "request_validation_error", "Invalid request", {"errors": errors}
            ),
        )

    @app.exception_handler(StarletteHTTPException)
    async def _http_error(request: Request, exc: StarletteHTTPException) -> JSONResponse:
        return JSONResponse(
            status_code=exc.status_code,
            content=error_body(request, f"http_{exc.status_code}", str(exc.detail)),
            headers=getattr(exc, "headers", None),
        )

    @app.exception_handler(Exception)
    async def _unhandled(request: Request, exc: Exception) -> JSONResponse:
        logger.exception("Unhandled error")
        return JSONResponse(
            status_code=500,
            content=error_body(request, "internal_error", "An unexpected error occurred"),
        )
