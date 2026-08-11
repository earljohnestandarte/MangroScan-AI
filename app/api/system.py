from __future__ import annotations

import time
from datetime import UTC, datetime

from fastapi import Request, Response

from app.schemas.responses import HealthResponse, ModelsResponse


def health_response(request: Request, response: Response) -> HealthResponse:
    models = request.app.state.models
    healthy = models.ready
    if not healthy:
        response.status_code = 503
    return HealthResponse(
        status="healthy" if healthy else "degraded",
        version=request.app.state.settings.app_version,
        uptime_seconds=round(time.monotonic() - request.app.state.started_at, 3),
        timestamp=datetime.now(UTC),
        models_loaded={
            "detection": models.detector is not None,
            "classification": models.classifier is not None,
        },
    )


def models_response(request: Request) -> ModelsResponse:
    information = request.app.state.models.model_information()
    return ModelsResponse(
        **information,
        number_of_supported_species=len(information["classification"]["classes"]),
    )
