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


@dataclass(frozen=True, slots=True)
class SpeciesPrediction:
    name: str
    confidence: float
    class_id: int


@dataclass(frozen=True, slots=True)
class ClassifiedDetection:
    detection: Detection
    species: SpeciesPrediction
