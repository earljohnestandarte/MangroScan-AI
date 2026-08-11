from __future__ import annotations

from dataclasses import dataclass

from app.core.config import Settings
from app.models.manager import ModelManager
from app.services.base import InferenceRecorder
from app.services.classification import ClassificationService
from app.services.detection import DetectionService
from app.services.pipeline import InferencePipeline
from app.storage.base import ResultStore


@dataclass(frozen=True, slots=True)
class ServiceContainer:
    recorder: InferenceRecorder
    detection: DetectionService
    classification: ClassificationService
    analysis: InferencePipeline

    @classmethod
    def build(
        cls,
        settings: Settings,
        models: ModelManager,
        result_store: ResultStore,
    ) -> ServiceContainer:
        recorder = InferenceRecorder(result_store)
        detection = DetectionService(settings, models, recorder)
        classification = ClassificationService(settings, models, recorder)
        analysis = InferencePipeline(
            settings, detection, classification, recorder
        )
        return cls(
            recorder=recorder,
            detection=detection,
            classification=classification,
            analysis=analysis,
        )
