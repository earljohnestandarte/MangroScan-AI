from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Depends, Form, Request

from app.api.inference import execute_source
from app.core.errors import InvalidMediaError
from app.schemas.responses import ERROR_RESPONSES
from app.security.api_key import require_api_key

router = APIRouter(
    prefix="/source",
    tags=["Private source media"],
    dependencies=[Depends(require_api_key)],
)

SUPPORTED_CAPABILITIES = {
    "analysis.image",
    "analysis.video",
    "detection.image",
    "detection.video",
    "classification.image",
    "classification.video",
}


@router.post(
    "",
    responses=ERROR_RESPONSES,
    summary="Run inference from a short-lived private Storage URL",
)
async def infer_from_source(
    request: Request,
    source_url: str = Form(...),
    file_name: str = Form(...),
    content_type: str = Form(...),
    capability: str = Form(...),
) -> Any:
    if capability not in SUPPORTED_CAPABILITIES:
        raise InvalidMediaError("Unsupported source inference capability")
    capability_group, media_type = capability.split(".", maxsplit=1)
    service = getattr(request.app.state.services, capability_group)
    handler = getattr(service, f"process_{media_type}")
    return await execute_source(
        request=request,
        source_url=source_url,
        original_filename=file_name,
        content_type=content_type,
        media_type=media_type,
        capability=capability_group,
        handler=handler,
    )
