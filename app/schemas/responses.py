from __future__ import annotations

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field


class BoundingBoxResponse(BaseModel):
    x1: int
    y1: int
    x2: int
    y2: int


class SpeciesResponse(BaseModel):
    name: str
    confidence: float = Field(ge=0.0, le=1.0)


class DetectionResponse(BaseModel):
    id: int
    bbox: BoundingBoxResponse
    bbox_normalized: list[float] | None = None
    segmentation_polygon: list[list[float]] = Field(default_factory=list)
    confidence: float = Field(ge=0.0, le=1.0)
    class_id: int | None = None
    class_name: str | None = None
    is_non_mangrove: bool = False
    species: SpeciesResponse


class TreeDetectionResponse(BaseModel):
    id: int
    bbox: BoundingBoxResponse
    bbox_normalized: list[float] | None = None
    segmentation_polygon: list[list[float]] = Field(default_factory=list)
    confidence: float = Field(ge=0.0, le=1.0)
    class_id: int | None = None
    class_name: str | None = None
    is_non_mangrove: bool = False


class ImagePredictionResponse(BaseModel):
    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "success": True,
                "request_id": "11b810f1-7d5d-451f-b565-e99e42c6f9f9",
                "processing_time_ms": 315.2,
                "tree_count": 1,
                "detections": [
                    {
                        "id": 1,
                        "bbox": {"x1": 120, "y1": 65, "x2": 220, "y2": 170},
                        "confidence": 0.96,
                        "species": {"name": "Rhizophora apiculata", "confidence": 0.98},
                    }
                ],
                "species_summary": {"Rhizophora apiculata": 1},
                "annotated_image": "/outputs/images/image-example.jpg",
            }
        }
    )

    success: Literal[True] = True
    request_id: str
    processing_time_ms: float
    tree_count: int
    frame_width: int | None = None
    frame_height: int | None = None
    detections: list[DetectionResponse]
    species_summary: dict[str, int]
    annotated_image: str


class VideoAnalysisDetection(DetectionResponse):
    track_id: int | None = None
    canonical_track_id: int | None = None


class VideoFrameDetection(TreeDetectionResponse):
    track_id: int | None = None
    canonical_track_id: int | None = None


class FrameStatistics(BaseModel):
    frame_number: int
    timestamp_seconds: float
    tree_count: int
    species_summary: dict[str, int]
    detections: list[VideoAnalysisDetection] = Field(default_factory=list)


class VideoIdentityResponse(BaseModel):
    track_id: int
    canonical_track_id: int | None
    reconciliation_status: Literal["accepted", "merged", "rejected", "unresolved"]
    state: Literal["terminated"] = "terminated"
    first_frame: int
    last_frame: int
    first_timestamp_seconds: float
    last_timestamp_seconds: float
    supporting_detections: int
    recoveries: int
    confidence_min: float
    confidence_mean: float
    confidence_max: float
    bbox_samples: list[dict[str, Any]]


class VideoTreeResponse(TreeDetectionResponse):
    track_id: int
    member_track_ids: list[int]
    frame_number: int
    timestamp_seconds: float
    species: SpeciesResponse
    species_evidence: list[dict[str, Any]]
    representative_jpeg_base64: str | None = None


class TrackedVideoResponse(BaseModel):
    success: Literal[True] = True
    request_id: str
    processing_time_ms: float
    source_frames: int
    frames_processed: int
    frame_interval: int
    frame_width: int
    frame_height: int
    trees_detected: int
    unique_tree_count: int
    raw_prediction_count: int | None
    post_nms_detection_count: int
    total_track_identities: int
    confirmed_track_count: int
    rejected_track_count: int
    merged_track_count: int
    average_detections_per_processed_frame: float
    species_summary: dict[str, int]
    trees: list[VideoTreeResponse]
    track_identities: list[VideoIdentityResponse]
    tracking: dict[str, Any]
    annotated_video: str


class VideoPredictionResponse(TrackedVideoResponse):
    per_frame_statistics: list[FrameStatistics]


class DetectionImageResponse(BaseModel):
    success: Literal[True] = True
    request_id: str
    processing_time_ms: float
    tree_count: int
    frame_width: int | None = None
    frame_height: int | None = None
    detections: list[TreeDetectionResponse]
    annotated_image: str


class DetectionFrameStatistics(BaseModel):
    frame_number: int
    timestamp_seconds: float
    tree_count: int
    detections: list[VideoFrameDetection]


class DetectionVideoResponse(TrackedVideoResponse):
    per_frame_statistics: list[DetectionFrameStatistics]


class ClassificationPredictionResponse(BaseModel):
    species: str
    confidence: float = Field(ge=0.0, le=1.0)


class ClassificationImageResponse(BaseModel):
    success: Literal[True] = True
    request_id: str
    processing_time_ms: float
    prediction: ClassificationPredictionResponse


class ClassificationFrameStatistics(BaseModel):
    frame_number: int
    timestamp_seconds: float
    prediction: ClassificationPredictionResponse


class ClassificationVideoResponse(BaseModel):
    success: Literal[True] = True
    request_id: str
    processing_time_ms: float
    source_frames: int
    frames_processed: int
    frame_interval: int
    species_summary: dict[str, int]
    per_frame_statistics: list[ClassificationFrameStatistics]


class ModelComponentInfo(BaseModel):
    name: str
    loaded: bool
    input_size: list[int] | None
    runtime: str
    architecture: str | None = None
    task: str | None = None
    model_version: str | None
    classes: list[str]
    error: str | None = None
    providers: list[str] | None = None
    device: str | None = None


class ModelsResponse(BaseModel):
    detection: ModelComponentInfo
    classification: ModelComponentInfo
    number_of_supported_species: int
    capabilities: dict[str, Any] = Field(default_factory=dict)
    models: list[dict[str, Any]] = Field(default_factory=list)


class HealthResponse(BaseModel):
    status: Literal["healthy", "degraded"]
    version: str
    uptime_seconds: float
    timestamp: datetime
    models_loaded: dict[str, bool]
    microservices: dict[str, Any] = Field(default_factory=dict)
    services: dict[str, Literal["operational", "degraded", "offline", "disabled"]] = Field(default_factory=dict)


class ErrorBody(BaseModel):
    code: str
    message: str


class ErrorResponse(BaseModel):
    success: Literal[False] = False
    request_id: str
    error: ErrorBody


ERROR_RESPONSES: dict[int | str, dict[str, Any]] = {
    401: {"model": ErrorResponse, "description": "Missing or invalid API key"},
    413: {"model": ErrorResponse, "description": "Upload exceeds the configured size limit"},
    415: {"model": ErrorResponse, "description": "Unsupported file type"},
    422: {"model": ErrorResponse, "description": "Corrupt or invalid media"},
    503: {"model": ErrorResponse, "description": "One or more models are unavailable"},
    504: {"model": ErrorResponse, "description": "Inference exceeded its deadline"},
}
