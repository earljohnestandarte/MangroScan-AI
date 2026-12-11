from __future__ import annotations

from fastapi import APIRouter, Depends, File, Request, UploadFile

from app.api.inference import execute_upload
from app.schemas.responses import (
    ERROR_RESPONSES,
    DetectionImageResponse,
    DetectionVideoResponse,
)
from app.security.api_key import require_api_key

router = APIRouter(
    prefix="/detection",
    tags=["Detection"],
    dependencies=[Depends(require_api_key)],
)


@router.post(
    "/image",
    response_model=DetectionImageResponse,
    responses=ERROR_RESPONSES,
    summary="Detect and count mangrove trees in an image",
)
async def detect_image(
    request: Request,
    file: UploadFile = File(..., description="A JPG, JPEG, PNG, or TIFF image"),
) -> DetectionImageResponse:
    return await execute_upload(
        request=request,
        upload=file,
        media_type="image",
        capability="detection",
        handler=request.app.state.services.detection.process_image,
    )


@router.post(
    "/video",
    response_model=DetectionVideoResponse,
    responses=ERROR_RESPONSES,
    summary="Detect trees and estimate unique video-local identities",
)
async def detect_video(
    request: Request,
    file: UploadFile = File(..., description="An MP4, MOV, or AVI video"),
) -> DetectionVideoResponse:
    return await execute_upload(
        request=request,
        upload=file,
        media_type="video",
        capability="detection",
        handler=request.app.state.services.detection.process_video,
    )
