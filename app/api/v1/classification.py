from __future__ import annotations

from fastapi import APIRouter, Depends, File, Request, UploadFile

from app.api.inference import execute_upload
from app.schemas.responses import (
    ERROR_RESPONSES,
    ClassificationImageResponse,
    ClassificationVideoResponse,
)
from app.security.api_key import require_api_key

router = APIRouter(
    prefix="/classification",
    tags=["Classification"],
    dependencies=[Depends(require_api_key)],
)


@router.post(
    "/image",
    response_model=ClassificationImageResponse,
    responses=ERROR_RESPONSES,
    summary="Classify a cropped single-tree image",
    description=(
        "This endpoint applies the species classifier directly to the entire image. "
        "The upload must contain one cropped or clearly isolated mangrove tree. For images "
        "with multiple trees, use POST /api/v1/analyze/image."
    ),
)
async def classify_image(
    request: Request,
    file: UploadFile = File(
        ...,
        description="A JPG, JPEG, PNG, or TIFF image containing one isolated tree",
    ),
) -> ClassificationImageResponse:
    return await execute_upload(
        request=request,
        upload=file,
        media_type="image",
        capability="classification",
        handler=request.app.state.services.classification.process_image,
    )


@router.post(
    "/video",
    response_model=ClassificationVideoResponse,
    responses=ERROR_RESPONSES,
    summary="Classify frames from a single-tree video",
    description=(
        "The classifier is applied to each sampled full frame. The video must keep one tree "
        "isolated in frame. For multi-tree survey video, use POST /api/v1/analyze/video."
    ),
)
async def classify_video(
    request: Request,
    file: UploadFile = File(
        ...,
        description="An MP4, MOV, or AVI video containing one isolated tree",
    ),
) -> ClassificationVideoResponse:
    return await execute_upload(
        request=request,
        upload=file,
        media_type="video",
        capability="classification",
        handler=request.app.state.services.classification.process_video,
    )
