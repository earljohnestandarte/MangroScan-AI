from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
import pytest

from app.core.config import Settings
from app.models.types import BoundingBox, Detection
from app.services.tracking import VideoTrackingSession
from app.services.video_motion import VideoMotionEstimator


def detection(x: int, y: int = 40, conf: float = 0.9, non_mangrove: bool = False) -> Detection:
    return Detection(BoundingBox(x, y, x + 22, y + 25), conf, 0, "Mangrove_Trunk", is_non_mangrove=non_mangrove)


def backdrop() -> np.ndarray:
    return np.random.default_rng(812).integers(0, 256, (120, 190, 3), dtype=np.uint8)


@pytest.mark.parametrize("algorithm", ["bytetrack", "botsort"])
def test_unique_ids_survive_a_gap_and_do_not_count_a_singleton(algorithm: str) -> None:
    settings = Settings(video_tracker=algorithm, video_track_min_seconds=0.1, video_frame_interval=1)
    video = VideoTrackingSession(settings, fps=10)
    frame = backdrop()
    for i in range(1, 12):
        boxes = [detection(20), detection(130), detection(95, non_mangrove=True)]
        if i not in (5, 6):
            boxes.append(detection(62))
        if i == 7:
            boxes.append(detection(164, y=65))
        video.update(frame, i, (i - 1) / 10, boxes)
    result = video.finish()
    assert len(result.groups) == 3
    assert len(video.tracks) == 4
    assert sum(track.recoveries for track in video.tracks.values()) == 1
    assert all(track.state == "terminated" for track in video.tracks.values())


def test_bytetrack_candidate_recovery_keeps_a_low_confidence_observation() -> None:
    settings = Settings(video_tracker="bytetrack", video_track_min_seconds=0.1, video_frame_interval=1)
    video = VideoTrackingSession(settings, fps=10)
    frame = backdrop()
    for i, conf in enumerate([0.9, 0.9, 0.18, 0.9], start=1):
        video.update(frame, i, (i - 1) / 10, [detection(20, conf=conf)])
    assert len(video.finish().groups) == 1
    assert video.tracks[1].observations == 4


@pytest.mark.parametrize("algorithm", ["bytetrack", "botsort"])
def test_sequential_trees_count_separately_even_when_only_one_is_visible(algorithm: str) -> None:
    settings = Settings(video_tracker=algorithm)
    video = VideoTrackingSession(settings, fps=10)
    frame = backdrop()
    for step in range(1, 23):
        boxes = [detection(20)] if step <= 5 else [detection(130)] if step >= 18 else []
        video.update(frame, step, (step - 1) / 10, boxes)
    assert len(video.finish().groups) == 2


def test_all_empty_video_frames_produce_no_identities() -> None:
    video = VideoTrackingSession(Settings(), fps=10)
    frame = backdrop()
    for step in range(1, 10):
        assert not video.update(frame, step, (step - 1) / 10, [])
    assert not video.finish().groups
    assert not video.tracks


def test_reconciliation_is_conservative_and_retention_uses_processed_fps() -> None:
    settings = Settings(video_frame_interval=3, video_track_retention_seconds=0.2,
                        video_track_min_seconds=0.1, video_track_reconcile_gap_seconds=1.5)
    frame = backdrop()
    video = VideoTrackingSession(settings, fps=30)
    assert video.retention_steps == 2
    for step in range(1, 17):
        # One fragment disappears for seven processed frames and then re-enters in the
        # same stabilized location. Another confirmed tree stays visible throughout.
        boxes = [detection(75)]
        if step <= 4 or step >= 12:
            boxes.append(detection(20))
        video.update(frame, 1 + (step - 1) * 3, (step - 1) / 10, boxes)
    result = video.finish()
    assert len(video.tracks) == 3
    assert len(result.groups) == 2
    assert sorted(len(group) for group in result.groups.values()) == [1, 2]


def test_motion_handles_translation_and_rejects_low_texture_and_cuts() -> None:
    motion = VideoMotionEstimator(enabled=True)
    rng = np.random.default_rng(812)
    frame = np.full((300, 480, 3), 50, dtype=np.uint8)
    for x, y in rng.integers([15, 15], [465, 285], size=(120, 2)):
        cv2.circle(frame, (int(x), int(y)), 4, (180, 180, 180), -1)
    assert not motion.update(frame).reliable
    shifted = cv2.warpAffine(frame, np.float32([[1, 0, 12], [0, 1, -4]]), (480, 300))
    relative = motion.update(shifted)
    assert relative.reliable
    np.testing.assert_allclose(relative.affine[:, 2], [12, -4], atol=0.5)
    cut = motion.update(np.zeros_like(frame))
    assert cut.scene_cut and not cut.reliable
    assert not motion.update(np.zeros_like(frame)).reliable


def test_sessions_have_independent_id_allocators_under_concurrent_updates() -> None:
    settings = Settings(video_tracker="bytetrack", video_frame_interval=1)
    frame = backdrop()

    def run(_: int) -> list[int]:
        video = VideoTrackingSession(settings, fps=12)
        for i in range(1, 8):
            video.update(frame, i, (i - 1) / 12, [detection(20), detection(62)])
        return list(video.finish().groups)

    with ThreadPoolExecutor(max_workers=2) as pool:
        assert list(pool.map(run, range(4))) == [[1, 2]] * 4
