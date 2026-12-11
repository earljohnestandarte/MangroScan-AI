from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class BoundingBox:
    x1: int
    y1: int
    x2: int
    y2: int


@dataclass(frozen=True, slots=True)
class Detection:
    bbox: BoundingBox
    confidence: float
    class_id: int
    class_name: str
    segmentation_polygon: tuple[tuple[float, float], ...] = ()
    bbox_normalized: tuple[float, float, float, float] | None = None
    is_non_mangrove: bool = False


@dataclass(frozen=True, slots=True)
class VideoDetectionOptions:
    confidence: float
    nms_iou: float
    class_agnostic: bool = False
    min_box_pixels: int = 2


@dataclass(frozen=True, slots=True)
class FrameDetections:
    detections: list[Detection]
    raw_prediction_count: int | None


@dataclass(frozen=True, slots=True)
class SpeciesPrediction:
    name: str
    confidence: float
    class_id: int


@dataclass(frozen=True, slots=True)
class ClassifiedDetection:
    detection: Detection
    species: SpeciesPrediction
