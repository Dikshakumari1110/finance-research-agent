"""FastAPI application factory."""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import APIRouter, Depends, FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import RedirectResponse

from finance_agent import __version__
from finance_agent.api.errors import register_exception_handlers
from finance_agent.api.middleware import REQUEST_ID_HEADER, RequestContextMiddleware
from finance_agent.api.routes import documents, health, market, reports, research
from finance_agent.api.security import require_api_key
from finance_agent.config import Settings, get_settings
from finance_agent.container import AppContainer
from finance_agent.logging_config import configure_logging, get_logger

logger = get_logger(__name__)

API_PREFIX = "/api/v1"

DESCRIPTION = """
Multi-agent financial research API.

A **LangGraph supervisor** plans each request and routes work between three
specialist agents:

* **Researcher** - Tavily web research + contextual semantic retrieval from a
  Pinecone knowledge base.
* **Data analyst** - Alpha Vantage prices and fundamentals, with indicators
  computed deterministically.
* **Synthesizer** - writes a cited report; tables are rendered from data.

Start with `POST /api/v1/research`, or `POST /api/v1/research/stream` to watch
the agents work in real time.
"""

TAGS = [
    {"name": "research", "description": "Run the multi-agent research workflow."},
    {"name": "reports", "description": "Retrieve generated reports (JSON or Markdown)."},
    {"name": "knowledge base", "description": "Ingest and search documents (Pinecone RAG)."},
    {"name": "market data", "description": "Alpha Vantage market snapshots."},
    {"name": "health", "description": "Liveness and readiness probes."},
]


def create_app(
    settings: Settings | None = None,
    *,
    container: AppContainer | None = None,
) -> FastAPI:
    """Create the FastAPI app.

    Args:
        settings: Configuration; defaults to environment variables.
        container: Pre-built dependency container (used by tests to inject fakes).
    """
    settings = settings or (container.settings if container else get_settings())
    configure_logging(settings.app.log_level, settings.app.log_format.value)

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        if getattr(app.state, "container", None) is None:
            app.state.container = AppContainer.from_settings(settings)
        logger.info(
            "Service started",
            extra={"version": __version__, "capabilities": app.state.container.capabilities()},
        )
        yield
        await app.state.container.aclose()
        logger.info("Service stopped")

    app = FastAPI(
        title=settings.app.name,
        version=__version__,
        description=DESCRIPTION,
        openapi_tags=TAGS,
        lifespan=lifespan,
    )
    app.state.container = container

    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.app.cors_origins,
        allow_credentials=False,
        allow_methods=["*"],
        allow_headers=["*"],
        expose_headers=[REQUEST_ID_HEADER],
    )
    app.add_middleware(RequestContextMiddleware)
    register_exception_handlers(app)

    app.include_router(health.router)
    api = APIRouter(prefix=API_PREFIX, dependencies=[Depends(require_api_key)])
    for module in (research, reports, documents, market):
        api.include_router(module.router)
    app.include_router(api)

    @app.get("/", include_in_schema=False)
    async def root() -> RedirectResponse:
        return RedirectResponse(url="/docs")

    return app
