from __future__ import annotations

from fastapi import APIRouter, Request, Response

from app.api.system import health_response, models_response
from app.schemas.responses import HealthResponse, ModelsResponse

router = APIRouter(tags=["System"])


@router.get("/health", response_model=HealthResponse, summary="Service readiness")
async def health(request: Request, response: Response) -> HealthResponse:
    return health_response(request, response)


@router.get("/models", response_model=ModelsResponse, summary="Loaded model metadata")
async def models(request: Request) -> ModelsResponse:
    return models_response(request)
