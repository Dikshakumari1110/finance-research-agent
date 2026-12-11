"""Liveness and readiness probes."""

from __future__ import annotations

from typing import Literal

from fastapi import APIRouter, Depends
from pydantic import BaseModel

from finance_agent import __version__
from finance_agent.api.dependencies import get_container
from finance_agent.container import AppContainer

router = APIRouter(tags=["health"])


class HealthResponse(BaseModel):
    status: Literal["ok"] = "ok"
    version: str
    environment: str


class ReadinessResponse(BaseModel):
    status: Literal["ready", "degraded"]
    capabilities: dict[str, bool]
    integrations: dict[str, bool]
    llm: dict[str, str]
    vector_store: str | None


@router.get("/health", response_model=HealthResponse, summary="Liveness probe")
async def health(container: AppContainer = Depends(get_container)) -> HealthResponse:
    """Returns 200 whenever the process is up."""
    return HealthResponse(version=__version__, environment=container.settings.app.env.value)


@router.get("/health/ready", response_model=ReadinessResponse, summary="Readiness probe")
async def ready(container: AppContainer = Depends(get_container)) -> ReadinessResponse:
    """Reports which capabilities are usable with the current configuration.

    ``ready`` means every capability is available; ``degraded`` means the
    service runs but some features are disabled (e.g. no Tavily key).
    """
    capabilities = container.capabilities()
    settings = container.settings
    return ReadinessResponse(
        status="ready" if all(capabilities.values()) else "degraded",
        capabilities=capabilities,
        integrations=settings.integration_status(),
        llm={"provider": settings.llm.provider.value, "model": settings.llm.resolved_model},
        vector_store=container.vector_store.backend if container.vector_store else None,
    )
