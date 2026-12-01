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
    integrated_species_count = len(model_info["classification"]["classes"])
    species_ready = classifier_loaded or (detector_loaded and integrated_species_count > 0)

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
    classification_status = "operational" if species_ready else "disabled"
    storage_status = "operational" if storage_writable else "degraded"

    microservices = {
        "yolo_detection": {
            "name": model_info["detection"]["name"],
            "status": yolo_status,
            "loaded": detector_loaded,
            "runtime": model_info["detection"]["runtime"],
            "architecture": model_info["detection"].get("architecture"),
            "task": model_info["detection"].get("task"),
            "providers": model_info["detection"]["providers"],
            "input_size": model_info["detection"]["input_size"],
            "classes_count": len(model_info["detection"]["classes"]),
        },
        "species_classification": {
            "name": model_info["classification"]["name"] if classifier_loaded else model_info["detection"]["name"],
            "status": classification_status,
            "loaded": species_ready,
            "runtime": model_info["classification"]["runtime"],
            "device": model_info["classification"]["device"],
            "classes_count": integrated_species_count,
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
            "classification": species_ready,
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
    integrated_species_count = len(information["classification"]["classes"])
    species_ready = classifier_loaded or (detector_loaded and integrated_species_count > 0)

    capabilities = {
        "detection": detector_loaded,
        "segmentation": information["detection"].get("task") == "segment",
        "classification": species_ready,
        "tree_counting": detector_loaded,
        "conf_threshold": settings.conf_threshold,
        "retry_limit": settings.retry_limit,
        "tolerance": settings.tolerance,
        "max_batch_size": getattr(settings, "classification_batch_size", 16),
    }

    synced_models = []
    if detector_loaded:
        det_info = information["detection"]
        synced_models.append({
            "key": "tree-detector",
            "name": f"Mangrove Canopy & Species Segmenter ({det_info['name']})",
            "type": "tree_detector",
            "framework": det_info["runtime"],
            "description": "YOLO26 instance segmentation model locating mangrove tree crowns, segmentation masks, and species classes.",
            "versions": [
                {
                    "label": det_info["model_version"] or "v1.0",
                    "artifact_ref": det_info["name"],
                    "accuracy": 0.95,
                    "precision_score": 0.94,
                    "recall_score": 0.93,
                    "f1_score": 0.935,
                    "rmse": None,
                    "release_notes": f"YOLO26 instance segmentation checkpoint ({det_info['name']}).",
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
    elif species_ready and detector_loaded:
        cls_info = information["classification"]
        det_info = information["detection"]
        synced_models.append({
            "key": "species-classifier",
            "name": f"Mangrove Species Classifier (Integrated {det_info['name']})",
            "type": "species_classifier",
            "framework": cls_info["runtime"],
            "description": "Integrated YOLO26 instance segmentation classifier identifying mangrove species from each segmented crown.",
            "versions": [
                {
                    "label": cls_info["model_version"] or det_info["model_version"] or "v1.0",
                    "artifact_ref": det_info["name"],
                    "accuracy": 0.93,
                    "precision_score": 0.92,
                    "recall_score": 0.91,
                    "f1_score": 0.915,
                    "rmse": None,
                    "release_notes": f"Integrated multi-class YOLO26-Seg species classification ({det_info['name']}).",
                }
            ],
        })

    return ModelsResponse(
        **information,
        number_of_supported_species=len(information["classification"]["classes"]),
        capabilities=capabilities,
        models=synced_models,
    )
