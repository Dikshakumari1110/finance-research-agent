"""Domain exceptions.

Every error raised intentionally by the application derives from
:class:`FinanceAgentError`. Each subclass carries an HTTP status code and a
stable machine-readable ``code`` so the API layer can translate it into a
consistent JSON error envelope without knowing about individual error types.
"""

from __future__ import annotations

from typing import Any

from pydantic import ValidationError


class FinanceAgentError(Exception):
    """Base class for all application errors."""

    status_code: int = 500
    code: str = "internal_error"

    def __init__(self, message: str, *, details: dict[str, Any] | None = None) -> None:
        super().__init__(message)
        self.message = message
        self.details = details or {}


class ConfigurationError(FinanceAgentError):
    """A required setting or credential is missing or invalid."""

    status_code = 503
    code = "configuration_error"


class ServiceUnavailableError(FinanceAgentError):
    """A capability is disabled because its integration is not configured."""

    status_code = 503
    code = "service_unavailable"


class ValidationFailedError(FinanceAgentError):
    """Input passed schema validation but is semantically invalid."""

    status_code = 422
    code = "validation_failed"


class NotFoundError(FinanceAgentError):
    """A requested resource does not exist."""

    status_code = 404
    code = "not_found"


class ExternalServiceError(FinanceAgentError):
    """An upstream provider returned an error or an unusable response."""

    status_code = 502
    code = "external_service_error"

    def __init__(
        self, message: str, *, provider: str, details: dict[str, Any] | None = None
    ) -> None:
        super().__init__(message, details={"provider": provider, **(details or {})})
        self.provider = provider


class RateLimitError(ExternalServiceError):
    """An upstream provider rejected the call because of rate limits or quota."""

    status_code = 429
    code = "rate_limited"


class SymbolNotFoundError(NotFoundError):
    """The market-data provider does not recognise a ticker symbol."""

    code = "symbol_not_found"


class DocumentProcessingError(FinanceAgentError):
    """A document could not be parsed, chunked or indexed."""

    status_code = 422
    code = "document_processing_error"


class LLMResponseError(FinanceAgentError):
    """The language model failed or returned output that did not match the schema."""

    status_code = 502
    code = "llm_response_error"


def summarize_validation_errors(exc: ValidationError, *, limit: int = 10) -> list[dict[str, Any]]:
    """JSON-safe summary of a Pydantic ``ValidationError`` (no raw exception objects)."""
    return [
        {
            "loc": [str(part) for part in error.get("loc", ())],
            "msg": error.get("msg"),
            "type": error.get("type"),
        }
        for error in exc.errors(include_url=False)[:limit]
    ]
