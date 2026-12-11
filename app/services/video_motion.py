from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from app.models.types import BoundingBox


@dataclass(frozen=True, slots=True)
class FrameMotion:
    affine: np.ndarray
    reliable: bool
    scene_cut: bool = False


class VideoMotionEstimator:
    """Bounded sparse flow with forward/backward validation and a RANSAC quality gate."""

    def __init__(self, enabled: bool) -> None:
        self.enabled = enabled
        self.previous: np.ndarray | None = None

    def update(self, frame: np.ndarray) -> FrameMotion:
        height, width = frame.shape[:2]
        factor = min(1.0, 640 / max(height, width))
        small = cv2.resize(frame, (max(1, round(width * factor)), max(1, round(height * factor))), interpolation=cv2.INTER_AREA)
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        previous, self.previous = self.previous, gray
        identity = np.eye(2, 3, dtype=np.float64)
        if previous is None:
            return FrameMotion(identity, False)
        if previous.shape != gray.shape:
            return FrameMotion(identity, False, True)
        # A brightness-distribution shift plus large pixel change is a cut candidate.
        # A strong geometric match below can explain it instead.
        before = cv2.calcHist([previous], [0], None, [32], [0, 256])
        after = cv2.calcHist([gray], [0], None, [32], [0, 256])
        change = cv2.compareHist(before, after, cv2.HISTCMP_BHATTACHARYYA)
        cut = change > 0.48 and float(cv2.absdiff(previous, gray).mean()) > 34.0
        if not self.enabled:
            return FrameMotion(identity, False, cut)

        try:
            affine = self._fit(previous, gray)
        except cv2.error:
            affine = None
        if affine is None:
            return FrameMotion(identity, False, cut)
        affine[:, 2] /= factor
        return FrameMotion(affine, True)

    @staticmethod
    def _fit(previous: np.ndarray, gray: np.ndarray) -> np.ndarray | None:
        points = cv2.goodFeaturesToTrack(previous, 220, 0.015, 8)
        if points is None or len(points) < 12:
            return None
        current, forward, _ = cv2.calcOpticalFlowPyrLK(previous, gray, points, None)
        if current is None or forward is None:
            return None
        back, backward, _ = cv2.calcOpticalFlowPyrLK(gray, previous, current, None)
        if back is None or backward is None:
            return None
        consistent = (forward.ravel() == 1) & (backward.ravel() == 1)
        consistent &= np.linalg.norm((points - back).reshape(-1, 2), axis=1) < 1.5
        source, target = points[consistent], current[consistent]
        if len(source) < 12:
            return None
        affine, inliers = cv2.estimateAffinePartial2D(source, target, method=cv2.RANSAC, ransacReprojThreshold=2.0)
        if affine is None or inliers is None or not np.isfinite(affine).all():
            return None
        good = inliers.ravel().astype(bool)
        if int(good.sum()) < 10 or float(good.mean()) < 0.65:
            return None
        height, width = gray.shape
        spread = np.ptp(source[good].reshape(-1, 2), axis=0)
        if np.any(spread < np.array([width, height]) * 0.25):
            return None
        scale = np.linalg.norm(affine[:, 0])
        angle = abs(float(np.arctan2(affine[1, 0], affine[0, 0])))
        translation = np.linalg.norm(affine[:, 2] / np.array([width, height]))
        return affine if 0.85 <= scale <= 1.18 and angle < 0.25 and translation < 0.30 else None


def warp_box(box: BoundingBox, transform: np.ndarray) -> tuple[float, float, float, float]:
    corners = np.array([[box.x1, box.y1, 1], [box.x1, box.y2, 1], [box.x2, box.y1, 1], [box.x2, box.y2, 1]])
    points = corners @ transform[:2].T
    x1, y1 = points.min(axis=0)
    x2, y2 = points.max(axis=0)
    return float(x1), float(y1), float(x2), float(y2)
