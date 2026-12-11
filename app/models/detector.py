from __future__ import annotations

import ast
import threading
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import onnxruntime as ort

from app.models.types import BoundingBox, Detection, FrameDetections, VideoDetectionOptions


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
        try:
            args = ast.literal_eval(self.metadata.get("args") or "{}")
        except (SyntaxError, ValueError):
            args = {}
        self.embedded_nms = isinstance(args, dict) and args.get("nms") is True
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
        return self.detect_frame(image).detections

    def detect_frame(
        self, image: np.ndarray, options: VideoDetectionOptions | None = None,
    ) -> FrameDetections:
        tensor, ratio, pad_x, pad_y = self._preprocess(image)
        raw = self.session.run([self.output.name], {self.input.name: tensor})[0]
        return self._postprocess(raw, image.shape[:2], ratio, pad_x, pad_y, options)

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
        options: VideoDetectionOptions | None = None,
    ) -> FrameDetections:
        video_options = options is not None
        options = options or VideoDetectionOptions(self.confidence_threshold, self.iou_threshold, min_box_pixels=1)
        predictions = np.squeeze(raw, axis=0)
        if predictions.ndim != 2:
            raise ValueError(f"Unexpected detector output shape: {raw.shape}")
        if not self.embedded_nms and predictions.shape[0] == 4 + len(self.names):
            predictions = predictions.T
        raw_count = None if self.embedded_nms else len(predictions)
        if self.embedded_nms:
            if predictions.shape[1] != 6:
                raise ValueError(f"Expected final ONNX xyxy/score/class rows, received {raw.shape}")
            boxes = predictions[:, :4].copy()
            confidences, class_ids = predictions[:, 4], predictions[:, 5]
        else:
            if predictions.shape[1] != 4 + len(self.names):
                raise ValueError(f"Unexpected detector class scores: {raw.shape}")
            class_scores = predictions[:, 4:]
            class_ids = np.argmax(class_scores, axis=1)
            confidences = class_scores[np.arange(len(class_scores)), class_ids]
            xywh = predictions[:, :4]
            boxes = np.concatenate((xywh[:, :2] - xywh[:, 2:] / 2, xywh[:, :2] + xywh[:, 2:] / 2), axis=1)

        keep = (confidences >= options.confidence) & np.isfinite(predictions).all(axis=1)
        boxes = boxes[keep]
        confidences = confidences[keep]
        class_ids = class_ids[keep]
        boxes[:, [0, 2]] = (boxes[:, [0, 2]] - pad_x) / ratio
        boxes[:, [1, 3]] = (boxes[:, [1, 3]] - pad_y) / ratio
        source_height, source_width = source_shape
        boxes[:, [0, 2]] = boxes[:, [0, 2]].clip(0, source_width)
        boxes[:, [1, 3]] = boxes[:, [1, 3]].clip(0, source_height)

        valid = np.all(boxes[:, 2:] - boxes[:, :2] >= options.min_box_pixels, axis=1)
        boxes, confidences, class_ids = boxes[valid], confidences[valid], class_ids[valid]
        selected = (
            np.argsort(-confidences, kind="stable")
            if self.embedded_nms else self._class_aware_nms(
                boxes, confidences, np.zeros_like(class_ids) if options.class_agnostic else class_ids,
                iou_threshold=options.nms_iou,
            )
        )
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
            class_name = self.names.get(class_id, str(class_id))
            detections.append(
                Detection(
                    bbox=bbox,
                    confidence=round(float(confidences[index]), 6),
                    class_id=class_id,
                    class_name=class_name,
                    bbox_normalized=(
                        bbox.x1 / source_width, bbox.y1 / source_height,
                        bbox.x2 / source_width, bbox.y2 / source_height,
                    ) if video_options else None,
                    is_non_mangrove=_is_non_mangrove(class_name),
                )
            )
        return FrameDetections(detections, raw_count)

    def _class_aware_nms(
        self, boxes: np.ndarray, scores: np.ndarray, class_ids: np.ndarray,
        *, iou_threshold: float | None = None,
    ) -> list[int]:
        threshold = self.iou_threshold if iou_threshold is None else iou_threshold
        selected: list[int] = []
        for class_id in np.unique(class_ids):
            indices = np.flatnonzero(class_ids == class_id)
            order = indices[np.argsort(-scores[indices], kind="stable")]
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
                order = remaining[iou <= threshold]
        return sorted(selected, key=lambda index: float(scores[index]), reverse=True)

    @property
    def input_size(self) -> list[int]:
        return [self.input_height, self.input_width]


class TorchTreeDetector:
    """Ultralytics YOLO26 Instance Segmentation & Detection PyTorch adapter."""

    def __init__(
        self,
        model_path: Path,
        confidence_threshold: float,
        iou_threshold: float,
        device: str = "cpu",
        warmup: bool = True,
        seed: int = 42,
    ) -> None:
        if not model_path.is_file():
            raise FileNotFoundError(f"Detection model not found: {model_path}")
        try:
            import torch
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
        self.seed = seed
        self._lock = threading.RLock()

        # AI-004: Deterministic inference environment
        torch.manual_seed(seed)
        np.random.seed(seed)
        if hasattr(torch, "use_deterministic_algorithms"):
            try:
                torch.use_deterministic_algorithms(True, warn_only=True)
            except Exception:
                pass

        # Load without forcing task="detect" so YOLO26-seg checkpoints retain task="segment"
        self._model = YOLO(str(model_path))
        if hasattr(self._model, "model") and hasattr(self._model.model, "eval"):
            self._model.model.eval()

        self.task: str = str(getattr(self._model, "task", "detect") or "detect")
        raw_names = getattr(self._model, "names", None) or {0: "mangrove_canopy"}
        self.names = {int(k): str(v) for k, v in raw_names.items()}
        self.version = getattr(ultralytics, "__version__", "unknown")
        self.providers: list[str] = []

        yaml_meta = getattr(getattr(self._model, "model", None), "yaml", None)
        yaml_file = ""
        if isinstance(yaml_meta, dict):
            yaml_file = str(yaml_meta.get("yaml_file", "") or "")
        if "yolo26" in yaml_file.lower() or "yolo26" in model_path.name.lower():
            arch_base = "YOLO26"
        else:
            arch_base = "Ultralytics YOLO"
        self.architecture = (
            f"{arch_base} Instance Segmentation"
            if self.task == "segment"
            else f"{arch_base} Object Detection"
        )
        self.runtime = f"PyTorch ({self.architecture})"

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
                    seed=self.seed,
                    deterministic=True,
                    verbose=False,
                )

    @property
    def input_size(self) -> list[int]:
        return [self.input_height, self.input_width]

    @staticmethod
    def _simplify_polygon(
        poly_xy: np.ndarray, source_width: int, source_height: int, max_points: int = 120
    ) -> tuple[tuple[float, float], ...]:
        if poly_xy.ndim != 2 or len(poly_xy) < 3:
            return ()
        if len(poly_xy) > max_points:
            step = max(1, len(poly_xy) // max_points)
            poly_xy = poly_xy[::step]
        points: list[tuple[float, float]] = []
        for pt in poly_xy:
            px = min(float(source_width), max(0.0, round(float(pt[0]), 2)))
            py = min(float(source_height), max(0.0, round(float(pt[1]), 2)))
            points.append((px, py))
        return tuple(points)

    def detect(self, image: np.ndarray) -> list[Detection]:
        return self.detect_frame(image).detections

    def detect_frame(
        self, image: np.ndarray, options: VideoDetectionOptions | None = None,
    ) -> FrameDetections:
        import torch

        source_height, source_width = image.shape[:2]
        with self._lock:
            torch.manual_seed(self.seed)
            np.random.seed(self.seed)
            results = self._model.predict(
                source=image,
                conf=options.confidence if options else self.confidence_threshold,
                iou=options.nms_iou if options else self.iou_threshold,
                agnostic_nms=options.class_agnostic if options else False,
                device=self.device,
                seed=self.seed,
                deterministic=True,
                verbose=False,
            )
        if not results or results[0].boxes is None or len(results[0].boxes) == 0:
            return FrameDetections([], None)

        boxes = results[0].boxes
        xyxy = boxes.xyxy.cpu().numpy()
        confidences = boxes.conf.cpu().numpy()
        class_ids = boxes.cls.cpu().numpy()
        masks = getattr(results[0], "masks", None)
        mask_polygons = list(getattr(masks, "xy", []) or []) if masks is not None else []

        detections: list[Detection] = []
        minimum = options.min_box_pixels if options else 1
        for i in range(len(xyxy)):
            x1, y1, x2, y2 = xyxy[i]
            if not np.isfinite([x1, y1, x2, y2, confidences[i]]).all():
                continue
            bbox = BoundingBox(
                x1=max(0, int(np.floor(x1))),
                y1=max(0, int(np.floor(y1))),
                x2=min(source_width, int(np.ceil(x2))),
                y2=min(source_height, int(np.ceil(y2))),
            )
            if bbox.x2 - bbox.x1 < minimum or bbox.y2 - bbox.y1 < minimum:
                continue
            cid = int(class_ids[i])
            cname = self.names.get(cid, "mangrove_canopy")
            is_non_mangrove = _is_non_mangrove(cname)
            conf_value = min(1.0, max(0.0, round(float(confidences[i]), 6)))
            polygon: tuple[tuple[float, float], ...] = ()
            if i < len(mask_polygons):
                polygon = self._simplify_polygon(
                    np.asarray(mask_polygons[i], dtype=np.float32),
                    source_width,
                    source_height,
                )
            norm_box = (
                round(bbox.x1 / max(1, source_width), 6),
                round(bbox.y1 / max(1, source_height), 6),
                round(bbox.x2 / max(1, source_width), 6),
                round(bbox.y2 / max(1, source_height), 6),
            )
            detections.append(
                Detection(
                    bbox=bbox,
                    confidence=conf_value,
                    class_id=cid,
                    class_name=cname,
                    segmentation_polygon=polygon,
                    bbox_normalized=norm_box,
                    is_non_mangrove=is_non_mangrove,
                )
            )
        return FrameDetections(detections, None)


def _is_non_mangrove(name: str) -> bool:
    return "non mangrove" in name.lower().replace("-", " ").replace("_", " ")


def create_tree_detector(
    model_path: Path,
    confidence_threshold: float,
    iou_threshold: float,
    providers: list[str],
    device: str = "cpu",
    warmup: bool = True,
    seed: int = 42,
) -> OnnxTreeDetector | TorchTreeDetector:
    """Factory to load an ONNX or PyTorch Ultralytics model for tree segmentation/counting."""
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
        seed=seed,
    )
