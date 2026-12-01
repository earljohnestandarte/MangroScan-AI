from __future__ import annotations

import logging
from typing import Any

from app.core.config import Settings
from app.models.classifier import TorchSpeciesClassifier
from app.models.detector import OnnxTreeDetector, TorchTreeDetector, create_tree_detector

logger = logging.getLogger(__name__)


class ModelManager:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.detector: OnnxTreeDetector | TorchTreeDetector | None = None
        self.classifier: TorchSpeciesClassifier | None = None
        self.errors: dict[str, str] = {}

    def load(self) -> None:
        self.errors.clear()
        try:
            self.detector = create_tree_detector(
                model_path=self.settings.detection_model_path,
                confidence_threshold=self.settings.detection_confidence_threshold,
                iou_threshold=self.settings.detection_iou_threshold,
                providers=self.settings.onnx_provider_values,
                device=self.settings.torch_device,
                warmup=self.settings.model_warmup,
                seed=self.settings.inference_seed,
            )
            logger.info("Detection model loaded from %s", self.settings.detection_model_path)
        except Exception as exc:
            self.detector = None
            self.errors["detection"] = str(exc)
            logger.exception("Failed to load detection model")

        if (
            self.settings.classification_model_path is not None
            and self.settings.classification_model_path.is_file()
        ):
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
        else:
            self.classifier = None
            logger.info(
                "Classification model not configured or not found; running in tree detection and counting mode."
            )

    @property
    def ready(self) -> bool:
        return self.detector is not None

    def model_information(self) -> dict[str, Any]:
        detector = self.detector
        classifier = self.classifier
        classifier_name = (
            self.settings.classification_model_path.name
            if self.settings.classification_model_path is not None
            else "None"
        )
        return {
            "detection": {
                "name": self.settings.detection_model_path.name,
                "loaded": detector is not None,
                "input_size": detector.input_size if detector else None,
                "runtime": detector.runtime if detector else "PyTorch (YOLO26 Instance Segmentation)",
                "architecture": getattr(detector, "architecture", "YOLO26 Instance Segmentation") if detector else None,
                "task": getattr(detector, "task", "segment") if detector else None,
                "model_version": detector.version if detector else None,
                "providers": getattr(detector, "providers", []) if detector else [],
                "classes": list(detector.names.values()) if detector else [],
                "error": self.errors.get("detection"),
            },
            "classification": {
                "name": classifier_name,
                "loaded": classifier is not None,
                "input_size": (
                    [classifier.input_size, classifier.input_size] if classifier else None
                ),
                "runtime": (
                    classifier.runtime
                    if classifier
                    else (
                        f"Integrated Multi-Class ({self.settings.detection_model_path.name})"
                        if detector and len(getattr(detector, "names", {})) > 1
                        else "Disabled (Tree detection & counting mode)"
                    )
                ),
                "architecture": "Integrated Segmentation Classifier" if detector and len(getattr(detector, "names", {})) > 1 and classifier is None else (getattr(detector, "architecture", None) if classifier else None),
                "task": "classify" if classifier else (getattr(detector, "task", None) if detector and len(getattr(detector, "names", {})) > 1 else None),
                "model_version": classifier.version if classifier else (detector.version if detector and len(getattr(detector, "names", {})) > 1 else None),
                "device": classifier.device if classifier else self.settings.torch_device,
                "classes": list(classifier.names.values()) if classifier else (
                    [name for name in detector.names.values() if "non mangrove" not in name.lower() and "non-mangrove" not in name.lower()]
                    if detector and len(getattr(detector, "names", {})) > 1
                    else []
                ),
                "error": self.errors.get("classification"),
            },
        }

