"""Deprecated unversioned compatibility routes.

New integrations should use the versioned routes under /api/v1.
"""

from __future__ import annotations

from fastapi import APIRouter, Depends, File, Request, Response, UploadFile

from app.api.inference import execute_upload
from app.api.system import health_response, models_response
from app.schemas.responses import (
    ERROR_RESPONSES,
    HealthResponse,
    ImagePredictionResponse,
    ModelsResponse,
    VideoPredictionResponse,
)
from app.security.api_key import require_api_key

router = APIRouter(tags=["Legacy compatibility"])


@router.get("/health", response_model=HealthResponse, deprecated=True)
async def health(request: Request, response: Response) -> HealthResponse:
    return health_response(request, response)


@router.get("/models", response_model=ModelsResponse, deprecated=True)
async def models(request: Request) -> ModelsResponse:
    return models_response(request)


@router.post(
    "/predict/image",
    response_model=ImagePredictionResponse,
    responses=ERROR_RESPONSES,
    dependencies=[Depends(require_api_key)],
    deprecated=True,
    summary="Legacy combined image analysis",
    description="Use POST /api/v1/analyze/image for new integrations.",
)
async def predict_image(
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
    "/predict/video",
    response_model=VideoPredictionResponse,
    responses=ERROR_RESPONSES,
    dependencies=[Depends(require_api_key)],
    deprecated=True,
    summary="Legacy combined video analysis",
    description="Use POST /api/v1/analyze/video for new integrations.",
)
async def predict_video(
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
