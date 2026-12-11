"""ASGI entry point: ``uvicorn finance_agent.main:app``."""

from finance_agent.api.app import create_app

app = create_app()
