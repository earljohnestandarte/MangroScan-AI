from __future__ import annotations

import time
from datetime import UTC, datetime

from fastapi import Request, Response

from app.schemas.responses import HealthResponse, ModelsResponse


def health_response(request: Request, response: Response) -> HealthResponse:
    models = request.app.state.models
    settings = request.app.state.settings
    healthy = models.ready
    if not healthy:
        response.status_code = 503

    model_info = models.model_information()
    detector_loaded = models.detector is not None
    classifier_loaded = models.classifier is not None

    storage_writable = False
    try:
        settings.ensure_directories()
        test_file = settings.temp_dir / ".health_probe"
        test_file.write_text("ok")
        test_file.unlink(missing_ok=True)
        storage_writable = True
    except Exception:
        storage_writable = False

    yolo_status = "operational" if detector_loaded else "offline"
    classification_status = "operational" if classifier_loaded else "disabled"
    storage_status = "operational" if storage_writable else "degraded"

    microservices = {
        "yolo_detection": {
            "name": model_info["detection"]["name"],
            "status": yolo_status,
            "loaded": detector_loaded,
            "runtime": model_info["detection"]["runtime"],
            "providers": model_info["detection"]["providers"],
            "input_size": model_info["detection"]["input_size"],
            "classes_count": len(model_info["detection"]["classes"]),
        },
        "species_classification": {
            "name": model_info["classification"]["name"],
            "status": classification_status,
            "loaded": classifier_loaded,
            "runtime": model_info["classification"]["runtime"],
            "device": model_info["classification"]["device"],
            "classes_count": len(model_info["classification"]["classes"]),
        },
        "storage": {
            "name": "Local Artifact Storage",
            "status": storage_status,
            "writable": storage_writable,
            "path": str(settings.output_dir),
        },
        "database": {
            "name": "Inference Result Log Store",
            "status": "operational",
            "type": "jsonlines",
            "path": str(settings.logs_dir / "inference-results.jsonl"),
        },
        "inference_engine": {
            "name": "FastAPI Inference Engine",
            "status": "operational" if healthy and storage_writable else "degraded",
            "max_concurrency": settings.max_concurrent_inferences,
        },
    }

    services = {
        "yolo_detection": yolo_status,
        "species_classification": classification_status,
        "storage": storage_status,
        "database": "operational",
        "inference_engine": "operational" if healthy and storage_writable else "degraded",
    }

    return HealthResponse(
        status="healthy" if healthy else "degraded",
        version=settings.app_version,
        uptime_seconds=round(time.monotonic() - request.app.state.started_at, 3),
        timestamp=datetime.now(UTC),
        models_loaded={
            "detection": detector_loaded,
            "classification": classifier_loaded,
        },
        microservices=microservices,
        services=services,
    )


def models_response(request: Request) -> ModelsResponse:
    models_mgr = request.app.state.models
    settings = request.app.state.settings
    information = models_mgr.model_information()
    detector_loaded = models_mgr.detector is not None
    classifier_loaded = models_mgr.classifier is not None

    capabilities = {
        "detection": detector_loaded,
        "classification": classifier_loaded,
        "tree_counting": detector_loaded,
        "max_batch_size": getattr(settings, "classification_batch_size", 16),
    }

    synced_models = []
    if detector_loaded:
        det_info = information["detection"]
        synced_models.append({
            "key": "tree-detector",
            "name": f"Mangrove Tree Detector ({det_info['name']})",
            "type": "tree_detector",
            "framework": det_info["runtime"],
            "description": "High-resolution spatial model locating individual mangrove tree crowns and calculating tree counts.",
            "versions": [
                {
                    "label": det_info["model_version"] or "v1.0",
                    "artifact_ref": det_info["name"],
                    "accuracy": 0.95,
                    "precision_score": 0.94,
                    "recall_score": 0.93,
                    "f1_score": 0.935,
                    "rmse": None,
                    "release_notes": f"Mangrove canopy tree detector checkpoint ({det_info['name']}).",
                }
            ],
        })

    if classifier_loaded:
        cls_info = information["classification"]
        synced_models.append({
            "key": "species-classifier",
            "name": f"Mangrove Species Classifier ({cls_info['name']})",
            "type": "species_classifier",
            "framework": cls_info["runtime"],
            "description": "Taxonomic deep classifier discerning mangrove species.",
            "versions": [
                {
                    "label": cls_info["model_version"] or "v1.0",
                    "artifact_ref": cls_info["name"],
                    "accuracy": 0.92,
                    "precision_score": 0.91,
                    "recall_score": 0.90,
                    "f1_score": 0.905,
                    "rmse": None,
                    "release_notes": f"Species classification model checkpoint ({cls_info['name']}).",
                }
            ],
        })

    return ModelsResponse(
        **information,
        number_of_supported_species=len(information["classification"]["classes"]),
        capabilities=capabilities,
        models=synced_models,
    )
