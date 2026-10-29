from __future__ import annotations

import ast
import threading
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import onnxruntime as ort

from app.models.types import BoundingBox, Detection


class OnnxTreeDetector:
    """Ultralytics YOLO ONNX adapter with letterboxing and class-aware NMS."""

    runtime = "ONNX Runtime"

    def __init__(
        self,
        model_path: Path,
        confidence_threshold: float,
        iou_threshold: float,
        providers: list[str],
        warmup: bool = True,
    ) -> None:
        if not model_path.is_file():
            raise FileNotFoundError(f"Detection model not found: {model_path}")
        available = set(ort.get_available_providers())
        selected = [provider for provider in providers if provider in available]
        if not selected:
            selected = ["CPUExecutionProvider"]
        self.model_path = model_path
        self.confidence_threshold = confidence_threshold
        self.iou_threshold = iou_threshold
        self.session = ort.InferenceSession(str(model_path), providers=selected)
        self.input = self.session.get_inputs()[0]
        self.output = self.session.get_outputs()[0]
        self.providers = self.session.get_providers()
        self.input_height, self.input_width = self._input_size(self.input.shape)
        metadata = self.session.get_modelmeta()
        self.metadata = metadata.custom_metadata_map
        self.names = self._parse_names(self.metadata.get("names", ""))
        self.version = self.metadata.get("version", "unknown")
        if warmup:
            dummy = np.zeros(
                (1, 3, self.input_height, self.input_width), dtype=np.float32
            )
            self.session.run([self.output.name], {self.input.name: dummy})

    @staticmethod
    def _input_size(shape: list[Any]) -> tuple[int, int]:
        if len(shape) != 4 or not isinstance(shape[2], int) or not isinstance(shape[3], int):
            raise ValueError(f"Expected a fixed NCHW detector input, received {shape}")
        return shape[2], shape[3]

    @staticmethod
    def _parse_names(raw: str) -> dict[int, str]:
        if not raw:
            return {0: "mangrove_tree"}
        parsed = ast.literal_eval(raw)
        if isinstance(parsed, list):
            return dict(enumerate(str(value) for value in parsed))
        if isinstance(parsed, dict):
            return {int(key): str(value) for key, value in parsed.items()}
        raise ValueError("Unsupported detector class metadata")

    def detect(self, image: np.ndarray) -> list[Detection]:
        tensor, ratio, pad_x, pad_y = self._preprocess(image)
        raw = self.session.run([self.output.name], {self.input.name: tensor})[0]
        return self._postprocess(raw, image.shape[:2], ratio, pad_x, pad_y)

    def _preprocess(self, image: np.ndarray) -> tuple[np.ndarray, float, float, float]:
        source_height, source_width = image.shape[:2]
        ratio = min(self.input_width / source_width, self.input_height / source_height)
        resized_width = max(1, round(source_width * ratio))
        resized_height = max(1, round(source_height * ratio))
        resized = cv2.resize(image, (resized_width, resized_height), interpolation=cv2.INTER_LINEAR)
        pad_width = self.input_width - resized_width
        pad_height = self.input_height - resized_height
        left = pad_width // 2
        right = pad_width - left
        top = pad_height // 2
        bottom = pad_height - top
        letterboxed = cv2.copyMakeBorder(
            resized, top, bottom, left, right, cv2.BORDER_CONSTANT, value=(114, 114, 114)
        )
        rgb = cv2.cvtColor(letterboxed, cv2.COLOR_BGR2RGB)
        tensor = np.ascontiguousarray(rgb.transpose(2, 0, 1)[None], dtype=np.float32) / 255.0
        return tensor, ratio, float(left), float(top)

    def _postprocess(
        self,
        raw: np.ndarray,
        source_shape: tuple[int, int],
        ratio: float,
        pad_x: float,
        pad_y: float,
    ) -> list[Detection]:
        predictions = np.squeeze(raw, axis=0)
        if predictions.ndim != 2:
            raise ValueError(f"Unexpected detector output shape: {raw.shape}")
        if predictions.shape[0] < predictions.shape[1]:
            predictions = predictions.T
        if predictions.shape[1] < 5:
            raise ValueError(f"Detector output has no class scores: {raw.shape}")

        class_scores = predictions[:, 4:]
        class_ids = np.argmax(class_scores, axis=1)
        confidences = class_scores[np.arange(len(class_scores)), class_ids]
        keep = confidences >= self.confidence_threshold
        if not np.any(keep):
            return []

        xywh = predictions[keep, :4]
        confidences = confidences[keep]
        class_ids = class_ids[keep]
        boxes = np.empty_like(xywh)
        boxes[:, 0] = xywh[:, 0] - xywh[:, 2] / 2
        boxes[:, 1] = xywh[:, 1] - xywh[:, 3] / 2
        boxes[:, 2] = xywh[:, 0] + xywh[:, 2] / 2
        boxes[:, 3] = xywh[:, 1] + xywh[:, 3] / 2
        boxes[:, [0, 2]] = (boxes[:, [0, 2]] - pad_x) / ratio
        boxes[:, [1, 3]] = (boxes[:, [1, 3]] - pad_y) / ratio
        source_height, source_width = source_shape
        boxes[:, [0, 2]] = boxes[:, [0, 2]].clip(0, source_width)
        boxes[:, [1, 3]] = boxes[:, [1, 3]].clip(0, source_height)

        selected = self._class_aware_nms(boxes, confidences, class_ids)
        detections: list[Detection] = []
        for index in selected:
            x1, y1, x2, y2 = boxes[index]
            bbox = BoundingBox(
                x1=max(0, int(np.floor(x1))),
                y1=max(0, int(np.floor(y1))),
                x2=min(source_width, int(np.ceil(x2))),
                y2=min(source_height, int(np.ceil(y2))),
            )
            if bbox.x2 <= bbox.x1 or bbox.y2 <= bbox.y1:
                continue
            class_id = int(class_ids[index])
            detections.append(
                Detection(
                    bbox=bbox,
                    confidence=round(float(confidences[index]), 6),
                    class_id=class_id,
                    class_name=self.names.get(class_id, str(class_id)),
                )
            )
        return detections

    def _class_aware_nms(
        self, boxes: np.ndarray, scores: np.ndarray, class_ids: np.ndarray
    ) -> list[int]:
        selected: list[int] = []
        for class_id in np.unique(class_ids):
            indices = np.flatnonzero(class_ids == class_id)
            order = indices[np.argsort(scores[indices])[::-1]]
            while order.size:
                current = int(order[0])
                selected.append(current)
                if order.size == 1:
                    break
                remaining = order[1:]
                xx1 = np.maximum(boxes[current, 0], boxes[remaining, 0])
                yy1 = np.maximum(boxes[current, 1], boxes[remaining, 1])
                xx2 = np.minimum(boxes[current, 2], boxes[remaining, 2])
                yy2 = np.minimum(boxes[current, 3], boxes[remaining, 3])
                intersection = np.maximum(0.0, xx2 - xx1) * np.maximum(0.0, yy2 - yy1)
                current_area = max(0.0, boxes[current, 2] - boxes[current, 0]) * max(
                    0.0, boxes[current, 3] - boxes[current, 1]
                )
                remaining_width = np.maximum(
                    0.0, boxes[remaining, 2] - boxes[remaining, 0]
                )
                remaining_height = np.maximum(
                    0.0, boxes[remaining, 3] - boxes[remaining, 1]
                )
                remaining_area = remaining_width * remaining_height
                union = current_area + remaining_area - intersection
                iou = np.divide(
                    intersection,
                    union,
                    out=np.zeros_like(intersection),
                    where=union > 0,
                )
                order = remaining[iou <= self.iou_threshold]
        return sorted(selected, key=lambda index: float(scores[index]), reverse=True)

    @property
    def input_size(self) -> list[int]:
        return [self.input_height, self.input_width]


class TorchTreeDetector:
    """Ultralytics YOLO PyTorch detector adapter for tree detection and counting."""

    runtime = "PyTorch (Ultralytics YOLO)"

    def __init__(
        self,
        model_path: Path,
        confidence_threshold: float,
        iou_threshold: float,
        device: str = "cpu",
        warmup: bool = True,
    ) -> None:
        if not model_path.is_file():
            raise FileNotFoundError(f"Detection model not found: {model_path}")
        try:
            import ultralytics
            from ultralytics import YOLO
        except ImportError as exc:
            raise RuntimeError(
                "The ultralytics package is required to load this PyTorch detection checkpoint"
            ) from exc

        self.model_path = model_path
        self.confidence_threshold = confidence_threshold
        self.iou_threshold = iou_threshold
        self.device = device
        self._lock = threading.RLock()
        self._model = YOLO(str(model_path), task="detect")
        raw_names = getattr(self._model, "names", None) or {0: "mangrove_canopy"}
        self.names = {int(k): str(v) for k, v in raw_names.items()}
        self.version = getattr(ultralytics, "__version__", "unknown")
        self.providers: list[str] = []

        imgsz = getattr(self._model.overrides, "imgsz", 640)
        if isinstance(imgsz, (list, tuple)) and len(imgsz) >= 2:
            self.input_height, self.input_width = int(imgsz[0]), int(imgsz[1])
        else:
            size = int(imgsz) if isinstance(imgsz, (int, float)) else 640
            self.input_height, self.input_width = size, size

        if warmup:
            dummy = np.zeros((self.input_height, self.input_width, 3), dtype=np.uint8)
            with self._lock:
                self._model.predict(
                    source=dummy,
                    conf=self.confidence_threshold,
                    iou=self.iou_threshold,
                    device=self.device,
                    verbose=False,
                )

    @property
    def input_size(self) -> list[int]:
        return [self.input_height, self.input_width]

    def detect(self, image: np.ndarray) -> list[Detection]:
        source_height, source_width = image.shape[:2]
        with self._lock:
            results = self._model.predict(
                source=image,
                conf=self.confidence_threshold,
                iou=self.iou_threshold,
                device=self.device,
                verbose=False,
            )
        if not results or results[0].boxes is None or len(results[0].boxes) == 0:
            return []

        boxes = results[0].boxes
        xyxy = boxes.xyxy.cpu().numpy()
        confidences = boxes.conf.cpu().numpy()
        class_ids = boxes.cls.cpu().numpy()

        detections: list[Detection] = []
        for i in range(len(xyxy)):
            x1, y1, x2, y2 = xyxy[i]
            bbox = BoundingBox(
                x1=max(0, int(np.floor(x1))),
                y1=max(0, int(np.floor(y1))),
                x2=min(source_width, int(np.ceil(x2))),
                y2=min(source_height, int(np.ceil(y2))),
            )
            if bbox.x2 <= bbox.x1 or bbox.y2 <= bbox.y1:
                continue
            cid = int(class_ids[i])
            cname = self.names.get(cid, "mangrove_canopy")
            detections.append(
                Detection(
                    bbox=bbox,
                    confidence=round(float(confidences[i]), 6),
                    class_id=cid,
                    class_name=cname,
                )
            )
        return detections


def create_tree_detector(
    model_path: Path,
    confidence_threshold: float,
    iou_threshold: float,
    providers: list[str],
    device: str = "cpu",
    warmup: bool = True,
) -> OnnxTreeDetector | TorchTreeDetector:
    """Factory to load an ONNX or PyTorch Ultralytics detection model for tree counting."""
    if model_path.suffix.lower() == ".onnx":
        return OnnxTreeDetector(
            model_path=model_path,
            confidence_threshold=confidence_threshold,
            iou_threshold=iou_threshold,
            providers=providers,
            warmup=warmup,
        )
    return TorchTreeDetector(
        model_path=model_path,
        confidence_threshold=confidence_threshold,
        iou_threshold=iou_threshold,
        device=device,
        warmup=warmup,
    )
