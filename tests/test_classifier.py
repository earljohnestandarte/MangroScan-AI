from __future__ import annotations

import numpy as np
import pytest

from app.models.classifier import TorchSpeciesClassifier


class _Tensor:
    def __init__(self, values: list[float] | list[int]) -> None:
        self.values = np.asarray(values)

    def cpu(self) -> _Tensor:
        return self

    def numpy(self) -> np.ndarray:
        return self.values


class _Boxes:
    def __init__(self, confidences: list[float], class_ids: list[int]) -> None:
        self.conf = _Tensor(confidences)
        self.cls = _Tensor(class_ids)

    def __len__(self) -> int:
        return len(self.conf.values)


class _Result:
    def __init__(self, boxes: _Boxes | None) -> None:
        self.boxes = boxes


def test_species_detector_uses_highest_confidence_detection() -> None:
    result = _Result(_Boxes([0.31, 0.86], [2, 7]))
    class_id, confidence = TorchSpeciesClassifier._species_from_detection(result)
    assert class_id == 7
    assert confidence == pytest.approx(0.86)


def test_species_detector_returns_unknown_when_no_detection_exists() -> None:
    assert TorchSpeciesClassifier._species_from_detection(_Result(None)) == (-1, 0.0)
    assert TorchSpeciesClassifier._species_from_detection(_Result(_Boxes([], []))) == (-1, 0.0)
