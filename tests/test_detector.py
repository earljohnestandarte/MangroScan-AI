from __future__ import annotations

import numpy as np

from app.models.detector import OnnxTreeDetector


def test_class_aware_nms_suppresses_overlapping_boxes() -> None:
    detector = object.__new__(OnnxTreeDetector)
    detector.iou_threshold = 0.5
    boxes = np.array(
        [[0, 0, 10, 10], [1, 1, 11, 11], [30, 30, 40, 40]], dtype=np.float32
    )
    scores = np.array([0.95, 0.8, 0.7], dtype=np.float32)
    classes = np.array([0, 0, 0], dtype=np.int64)
    assert detector._class_aware_nms(boxes, scores, classes) == [0, 2]


def test_nms_keeps_overlapping_boxes_from_different_classes() -> None:
    detector = object.__new__(OnnxTreeDetector)
    detector.iou_threshold = 0.5
    boxes = np.array([[0, 0, 10, 10], [0, 0, 10, 10]], dtype=np.float32)
    scores = np.array([0.9, 0.8], dtype=np.float32)
    classes = np.array([0, 1], dtype=np.int64)
    assert detector._class_aware_nms(boxes, scores, classes) == [0, 1]
