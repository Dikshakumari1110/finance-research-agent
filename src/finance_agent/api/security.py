"""Optional API-key protection for the ``/api/v1`` routes."""

from __future__ import annotations

import secrets

from fastapi import Depends, HTTPException, Request, status
from fastapi.security import APIKeyHeader

_api_key_header = APIKeyHeader(name="X-API-Key", auto_error=False)


async def require_api_key(request: Request, api_key: str | None = Depends(_api_key_header)) -> None:
    """Enforce ``X-API-Key`` when ``APP_API_KEY`` is configured; no-op otherwise."""
    expected = request.app.state.container.settings.app.api_key
    if expected is None:
        return
    if api_key is None or not secrets.compare_digest(api_key, expected.get_secret_value()):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Missing or invalid API key",
            headers={"WWW-Authenticate": "APIKey"},
        )
