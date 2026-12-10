from __future__ import annotations

import asyncio
import logging
import re
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
from starlette.concurrency import run_in_threadpool

from app.api.routes import router
from app.api.v1.router import router as v1_router
from app.core.config import Settings, get_settings
from app.core.errors import MangroScanError
from app.core.logging import configure_logging
from app.middleware.request_context import RequestContextMiddleware
from app.models.manager import ModelManager
from app.security.api_key import require_spatial_dataset_read_access
from app.services.container import ServiceContainer
from app.spatial.trees import SpatialRepository
from app.storage.base import ResultStore
from app.storage.jsonl import JsonLinesResultStore

logger = logging.getLogger(__name__)
GUIDE_PATH = Path(__file__).parent / "web" / "guide.html"
SPATIAL_VIEWER_PATH = Path(__file__).parent / "web" / "spatial.html"
SPATIAL_ASSETS_PATH = SPATIAL_VIEWER_PATH.with_name("spatial-assets")
SPATIAL_PREVIEW = re.compile(r"(?:cubemaps/scan-\d+-[frblud]\.jpg|point-cloud-preview\.ply)")


def create_app(
    settings: Settings | None = None,
    model_manager: ModelManager | None = None,
    result_store: ResultStore | None = None,
) -> FastAPI:
    settings = settings or get_settings()
    settings.ensure_directories()
    configure_logging(settings.log_level)

    @asynccontextmanager
    async def lifespan(application: FastAPI) -> AsyncIterator[None]:
        application.state.started_at = time.monotonic()
        manager = model_manager or ModelManager(settings)
        application.state.models = manager
        if model_manager is None:
            await run_in_threadpool(manager.load)
        store = result_store or JsonLinesResultStore(settings.logs_dir / "inference-results.jsonl")
        services = ServiceContainer.build(settings, manager, store)
        application.state.services = services
        application.state.inference_service = services.analysis
        application.state.inference_semaphore = asyncio.Semaphore(
            settings.max_concurrent_inferences
        )
        if not settings.api_key_values:
            logger.critical(
                "API_KEYS is empty; prediction endpoints will fail closed with HTTP 401"
            )
        logger.info("Application startup complete; models_ready=%s", manager.ready)
        yield
        logger.info("Application shutdown complete")

    application = FastAPI(
        title=settings.app_name,
        version=settings.app_version,
        description=(
            "Secure two-stage inference for mangrove detection, counting, and species "
            "classification. Send API keys in the X-API-Key header."
        ),
        lifespan=lifespan,
        docs_url="/docs",
        redoc_url="/redoc",
        openapi_url="/openapi.json",
    )
    application.state.settings = settings
    application.state.spatial_repository = SpatialRepository(settings.spatial_dir)
    application.add_middleware(RequestContextMiddleware)
    cors_origins = settings.cors_origin_values or [
        "http://localhost:5173",
        "http://127.0.0.1:5173",
        "http://localhost:3000",
        "http://127.0.0.1:3000",
    ]
    application.add_middleware(
        CORSMiddleware,
        allow_origins=cors_origins,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @application.exception_handler(MangroScanError)
    async def mangroscan_error_handler(request: Request, exc: MangroScanError) -> JSONResponse:
        headers = {"WWW-Authenticate": "ApiKey"} if exc.status_code == 401 else None
        return JSONResponse(
            status_code=exc.status_code,
            headers=headers,
            content={
                "success": False,
                "request_id": getattr(request.state, "request_id", "-"),
                "error": {"code": exc.code, "message": str(exc)},
            },
        )

    @application.exception_handler(RequestValidationError)
    async def validation_error_handler(
        request: Request, exc: RequestValidationError
    ) -> JSONResponse:
        return JSONResponse(
            status_code=422,
            content={
                "success": False,
                "request_id": getattr(request.state, "request_id", "-"),
                "error": {
                    "code": "request_validation_error",
                    "message": "The request did not match the expected schema",
                    "details": exc.errors(),
                },
            },
        )

    @application.exception_handler(Exception)
    async def unexpected_error_handler(request: Request, exc: Exception) -> JSONResponse:
        logger.exception("Unhandled request error", exc_info=exc)
        return JSONResponse(
            status_code=500,
            content={
                "success": False,
                "request_id": getattr(request.state, "request_id", "-"),
                "error": {
                    "code": "internal_server_error",
                    "message": "An unexpected server error occurred",
                },
            },
        )

    @application.get("/", include_in_schema=False)
    async def root() -> RedirectResponse:
        return RedirectResponse(url="/guide", status_code=307)

    @application.get("/guide", include_in_schema=False)
    async def guide() -> FileResponse:
        return FileResponse(
            GUIDE_PATH,
            media_type="text/html",
            headers={
                "Cache-Control": "public, max-age=300",
                "Content-Security-Policy": (
                    "default-src 'self'; style-src 'unsafe-inline'; "
                    "script-src 'unsafe-inline'; img-src 'self' data:; "
                    "object-src 'none'; base-uri 'self'; frame-ancestors 'none'"
                ),
                "X-Content-Type-Options": "nosniff",
                "Referrer-Policy": "no-referrer",
            },
        )

    @application.get("/spatial", include_in_schema=False)
    async def spatial_viewer() -> FileResponse:
        return FileResponse(
            SPATIAL_VIEWER_PATH,
            media_type="text/html",
            headers={
                "Cache-Control": "no-cache",
                "Content-Security-Policy": (
                    "default-src 'self'; style-src 'self' 'unsafe-inline'; "
                    "script-src 'self' 'sha256-5UcD3kApz9VRyPNZjOR9fkogmdXi/93Wxx6qd1t+CMA='; "
                    "img-src 'self' data: blob:; connect-src 'self'; worker-src blob:; "
                    "object-src 'none'; base-uri 'self'; frame-ancestors 'none'"
                ),
                "X-Content-Type-Options": "nosniff",
            },
        )

    @application.get(
        "/outputs/spatial/{dataset_id}/{asset:path}",
        include_in_schema=False,
        dependencies=[Depends(require_spatial_dataset_read_access)],
    )
    async def spatial_preview(dataset_id: str, asset: str) -> FileResponse:
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,99}", dataset_id):
            raise HTTPException(404, "Spatial preview not found")
        if not SPATIAL_PREVIEW.fullmatch(asset):
            raise HTTPException(404, "Spatial preview not found")
        root = settings.spatial_dir.resolve()
        try:
            dataset = application.state.spatial_repository.dataset_path(dataset_id).resolve()
        except ValueError:
            raise HTTPException(404, "Spatial preview not found") from None
        path = (dataset / asset).resolve()
        if not dataset.is_relative_to(root) or not path.is_relative_to(dataset):
            raise HTTPException(404, "Spatial preview not found")
        if not path.is_file():
            raise HTTPException(404, "Spatial preview not found")
        return FileResponse(
            path, media_type="image/jpeg" if path.suffix == ".jpg" else "application/octet-stream"
        )

    application.include_router(v1_router)
    application.include_router(router)
    application.mount(
        "/outputs/images",
        StaticFiles(directory=str(settings.images_dir), check_dir=True),
        name="output-images",
    )
    application.mount(
        "/outputs/videos",
        StaticFiles(directory=str(settings.videos_dir), check_dir=True),
        name="output-videos",
    )
    application.mount(
        "/spatial-assets",
        StaticFiles(directory=SPATIAL_ASSETS_PATH),
        name="spatial-assets",
    )
    return application


app = create_app()
