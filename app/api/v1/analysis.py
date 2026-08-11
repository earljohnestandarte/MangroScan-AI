from __future__ import annotations

from fastapi import APIRouter, Depends, File, Request, UploadFile

from app.api.inference import execute_upload
from app.schemas.responses import (
    ERROR_RESPONSES,
    ImagePredictionResponse,
    VideoPredictionResponse,
)
from app.security.api_key import require_api_key

router = APIRouter(
    prefix="/analyze",
    tags=["Combined analysis"],
    dependencies=[Depends(require_api_key)],
)


@router.post(
    "/image",
    response_model=ImagePredictionResponse,
    responses=ERROR_RESPONSES,
    summary="Detect, count, and classify mangroves in an image",
)
async def analyze_image(
    request: Request,
    file: UploadFile = File(..., description="A JPG, JPEG, PNG, or TIFF image"),
) -> ImagePredictionResponse:
    return await execute_upload(
        request=request,
        upload=file,
        media_type="image",
        capability="analysis",
        handler=request.app.state.services.analysis.process_image,
    )


@router.post(
    "/video",
    response_model=VideoPredictionResponse,
    responses=ERROR_RESPONSES,
    summary="Detect, count, and classify mangroves frame-by-frame",
)
async def analyze_video(
    request: Request,
    file: UploadFile = File(..., description="An MP4, MOV, or AVI video"),
) -> VideoPredictionResponse:
    return await execute_upload(
        request=request,
        upload=file,
        media_type="video",
        capability="analysis",
        handler=request.app.state.services.analysis.process_video,
    )
