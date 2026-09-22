from __future__ import annotations

import logging
import os
import threading
from pathlib import Path

import numpy as np

from app.models.types import SpeciesPrediction

logger = logging.getLogger(__name__)


def format_species_name(raw_name: str) -> str:
    words = raw_name.replace("-", "_").split("_")
    return " ".join(
        word.capitalize() if index == 0 else word.lower()
        for index, word in enumerate(words)
    )


class TorchSpeciesClassifier:
    """Batched adapter for Ultralytics classification or species-detection models."""

    runtime = "PyTorch (Ultralytics)"

    def __init__(
        self,
        model_path: Path,
        input_size: int,
        batch_size: int,
        device: str,
        config_dir: Path,
        warmup: bool = True,
    ) -> None:
        if not model_path.is_file():
            raise FileNotFoundError(f"Classification model not found: {model_path}")
        config_dir.mkdir(parents=True, exist_ok=True)
        os.environ.setdefault("YOLO_CONFIG_DIR", str(config_dir.resolve()))
        try:
            import ultralytics
            from ultralytics import YOLO
        except ImportError as exc:
            raise RuntimeError(
                "The ultralytics package is required to load this classification checkpoint"
            ) from exc

        self.model_path = model_path
        self.input_size = input_size
        self.batch_size = batch_size
        self.device = device
        self._lock = threading.RLock()
        self._model = YOLO(str(model_path), task="classify")
        self._task = self._model.task
        if self._task not in {"classify", "detect"}:
            raise RuntimeError(
                "Classification model must be an Ultralytics classification or detection "
                f"checkpoint, got task={self._task!r}"
            )
        raw_names = self._model.names
        self.raw_names = {int(key): str(value) for key, value in raw_names.items()}
        self.names = {key: format_species_name(value) for key, value in self.raw_names.items()}
        self.version = getattr(ultralytics, "__version__", "unknown")
        if self._task == "detect":
            self.runtime = "PyTorch (Ultralytics species detector)"
            logger.warning(
                "Classification checkpoint is a detection model; using its highest-confidence "
                "species detection for each crop"
            )
        if warmup:
            self._warmup()

    def _warmup(self) -> None:
        image = np.zeros((self.input_size, self.input_size, 3), dtype=np.uint8)
        if self._task == "classify":
            self.classify([image])
            return
        with self._lock:
            self._model.predict(
                source=[image],
                imgsz=self.input_size,
                device=self.device,
                verbose=False,
            )

    def classify(self, crops: list[np.ndarray]) -> list[SpeciesPrediction]:
        if not crops:
            return []
        predictions: list[SpeciesPrediction] = []
        with self._lock:
            for start in range(0, len(crops), self.batch_size):
                batch = crops[start : start + self.batch_size]
                results = self._model.predict(
                    source=batch,
                    imgsz=self.input_size,
                    device=self.device,
                    verbose=False,
                )
                for result in results:
                    if self._task == "classify":
                        if result.probs is None:
                            raise RuntimeError("Classification model returned no probabilities")
                        class_id = int(result.probs.top1)
                        confidence = float(result.probs.top1conf.item())
                    else:
                        class_id, confidence = self._species_from_detection(result)
                    predictions.append(
                        SpeciesPrediction(
                            name=self.names.get(class_id, "Unknown"),
                            confidence=round(confidence, 6),
                            class_id=class_id,
                        )
                    )
        if len(predictions) != len(crops):
            raise RuntimeError("Classifier result count did not match crop count")
        return predictions

    @staticmethod
    def _species_from_detection(result: object) -> tuple[int, float]:
        boxes = getattr(result, "boxes", None)
        if boxes is None or len(boxes) == 0:
            return -1, 0.0
        confidences = np.asarray(boxes.conf.cpu().numpy(), dtype=np.float32).reshape(-1)
        class_ids = np.asarray(boxes.cls.cpu().numpy(), dtype=np.int64).reshape(-1)
        if not len(confidences) or len(confidences) != len(class_ids):
            return -1, 0.0
        best_index = int(np.argmax(confidences))
        return int(class_ids[best_index]), float(confidences[best_index])
