from __future__ import annotations

import logging
from typing import Any

from app.core.config import Settings
from app.models.classifier import TorchSpeciesClassifier
from app.models.detector import OnnxTreeDetector

logger = logging.getLogger(__name__)


class ModelManager:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.detector: OnnxTreeDetector | None = None
        self.classifier: TorchSpeciesClassifier | None = None
        self.errors: dict[str, str] = {}

    def load(self) -> None:
        self.errors.clear()
        try:
            self.detector = OnnxTreeDetector(
                model_path=self.settings.detection_model_path,
                confidence_threshold=self.settings.detection_confidence_threshold,
                iou_threshold=self.settings.detection_iou_threshold,
                providers=self.settings.onnx_provider_values,
                warmup=self.settings.model_warmup,
            )
            logger.info("Detection model loaded from %s", self.settings.detection_model_path)
        except Exception as exc:
            self.detector = None
            self.errors["detection"] = str(exc)
            logger.exception("Failed to load detection model")

        try:
            self.classifier = TorchSpeciesClassifier(
                model_path=self.settings.classification_model_path,
                input_size=self.settings.classification_input_size,
                batch_size=self.settings.classification_batch_size,
                device=self.settings.torch_device,
                config_dir=self.settings.temp_dir / "ultralytics",
                warmup=self.settings.model_warmup,
            )
            logger.info(
                "Classification model loaded from %s",
                self.settings.classification_model_path,
            )
        except Exception as exc:
            self.classifier = None
            self.errors["classification"] = str(exc)
            logger.exception("Failed to load classification model")

    @property
    def ready(self) -> bool:
        return self.detector is not None and self.classifier is not None

    def model_information(self) -> dict[str, Any]:
        detector = self.detector
        classifier = self.classifier
        return {
            "detection": {
                "name": self.settings.detection_model_path.name,
                "loaded": detector is not None,
                "input_size": detector.input_size if detector else None,
                "runtime": detector.runtime if detector else "ONNX Runtime",
                "model_version": detector.version if detector else None,
                "providers": detector.providers if detector else [],
                "classes": list(detector.names.values()) if detector else [],
                "error": "failed to load" if "detection" in self.errors else None,
            },
            "classification": {
                "name": self.settings.classification_model_path.name,
                "loaded": classifier is not None,
                "input_size": (
                    [classifier.input_size, classifier.input_size] if classifier else None
                ),
                "runtime": classifier.runtime if classifier else "PyTorch (Ultralytics)",
                "model_version": classifier.version if classifier else None,
                "device": classifier.device if classifier else self.settings.torch_device,
                "classes": list(classifier.names.values()) if classifier else [],
                "error": "failed to load" if "classification" in self.errors else None,
            },
        }
