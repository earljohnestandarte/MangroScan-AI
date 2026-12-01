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


def test_torch_tree_detector_loads_and_detects_deterministically() -> None:
    from pathlib import Path
    import pytest
    from app.models.detector import TorchTreeDetector, create_tree_detector

    model_path = Path(__file__).resolve().parent.parent / "models" / "yolo26_mangrove_seg.pt"
    if not model_path.is_file():
        pytest.skip("models/yolo26_mangrove_seg.pt checkpoint not found")
    detector = create_tree_detector(
        model_path=model_path,
        confidence_threshold=0.25,
        iou_threshold=0.45,
        providers=[],
        device="cpu",
        warmup=False,
        seed=42,
    )
    assert isinstance(detector, TorchTreeDetector)
    assert detector.task == "segment"
    assert "YOLO26" in detector.architecture
    assert len(detector.names) >= 7
    assert "Rhizophora" in detector.names.values()

    # Textured test canvas so AI-004 determinism runs cleanly across repeated passes
    rng = np.random.default_rng(42)
    sample = rng.integers(35, 210, size=(480, 640, 3), dtype=np.uint8)
    first = detector.detect(sample)
    second = detector.detect(sample)
    third = detector.detect(sample)
    assert isinstance(first, list)
    assert first == second == third

