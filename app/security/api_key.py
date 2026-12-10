from __future__ import annotations

import secrets

from fastapi import Header, Request

from app.core.errors import UnauthorizedError


def has_valid_api_key(request: Request, value: str | None) -> bool:
    configured_keys = request.app.state.settings.api_key_values
    return bool(
        value
        and configured_keys
        and any(secrets.compare_digest(value, expected) for expected in configured_keys)
    )


async def require_api_key(
    request: Request,
    x_api_key: str | None = Header(default=None, alias="X-API-Key"),
) -> str:
    if not has_valid_api_key(request, x_api_key):
        raise UnauthorizedError("A valid X-API-Key header is required")
    assert x_api_key is not None
    return x_api_key


async def require_spatial_dataset_read_access(
    request: Request,
    dataset_id: str | None = None,
    x_api_key: str | None = Header(default=None, alias="X-API-Key"),
) -> None:
    """Protect uploaded datasets while retaining the explicit public reference dataset."""
    if dataset_id is None:
        return
    if dataset_id in request.app.state.settings.spatial_public_dataset_id_values:
        return
    await require_api_key(request, x_api_key)
