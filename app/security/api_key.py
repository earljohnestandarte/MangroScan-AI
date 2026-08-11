from __future__ import annotations

import secrets

from fastapi import Header, Request

from app.core.errors import UnauthorizedError


async def require_api_key(
    request: Request,
    x_api_key: str | None = Header(default=None, alias="X-API-Key"),
) -> str:
    configured_keys = request.app.state.settings.api_key_values
    if not x_api_key or not configured_keys:
        raise UnauthorizedError("A valid X-API-Key header is required")
    if not any(secrets.compare_digest(x_api_key, expected) for expected in configured_keys):
        raise UnauthorizedError("A valid X-API-Key header is required")
    return x_api_key
