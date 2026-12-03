from fastapi import APIRouter

from app.api.v1.analysis import router as analysis_router
from app.api.v1.classification import router as classification_router
from app.api.v1.detection import router as detection_router
from app.api.v1.source import router as source_router
from app.api.v1.spatial import router as spatial_router
from app.api.v1.system import router as system_router

router = APIRouter(prefix="/api/v1")
router.include_router(system_router)
router.include_router(detection_router)
router.include_router(classification_router)
router.include_router(analysis_router)
router.include_router(source_router)
router.include_router(spatial_router)
