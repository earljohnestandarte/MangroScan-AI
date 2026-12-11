from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from itertools import count
from math import ceil, sqrt
from types import SimpleNamespace

import cv2
import numpy as np

from app.core.config import Settings
from app.models.types import Detection
from app.services.video_motion import VideoMotionEstimator, warp_box

REPRESENTATIVE_LIMIT = 3
HISTORY_LIMIT = 12


def _create_backend(settings: Settings, retention_steps: int, ids: count):
    # Import only for video tracking. The pinned version provides this result adapter and
    # accepts detector output directly. Neither backend loads weights.
    from ultralytics.trackers.bot_sort import BOTSORT, BOTrack
    from ultralytics.trackers.byte_tracker import BYTETracker, STrack
    from ultralytics.trackers.utils.stracks import parse_bboxes

    class SessionIds:
        def reset_id(self) -> None:
            # Upstream resets a process-global counter. The session owns its allocator,
            # which also remains monotonic across scene cuts within the same video.
            pass

        def init_track(self, results, img=None):
            tracks = []
            for xywh, score, label in zip(parse_bboxes(results), results.conf, results.cls, strict=True):
                track = self.track_class(xywh, score, label)
                track.next_id = ids.__next__
                tracks.append(track)
            return tracks

    class SessionByteTrack(SessionIds, BYTETracker):
        track_class = STrack

    class SessionBoTSort(SessionIds, BOTSORT):
        track_class = BOTrack

    config = SimpleNamespace(
        track_high_thresh=settings.video_track_high_confidence,
        track_low_thresh=settings.video_track_low_confidence,
        new_track_thresh=settings.video_track_new_confidence,
        match_thresh=settings.video_track_match_threshold,
        track_buffer=retention_steps,
        fuse_score=False,
        gmc_method="none",
        with_reid=False,
        model="auto",
        proximity_thresh=0.5,
        appearance_thresh=0.8,
    )
    if settings.video_tracker == "botsort":
        tracker = SessionBoTSort(config)
        tracker.gmc = _MotionBridge()
        return tracker
    return SessionByteTrack(config)


class _MotionBridge:
    """Pass the validated affine map to BoT-SORT's existing Kalman-state warp."""

    def __init__(self) -> None:
        self.reset_params()

    def reset_params(self) -> None:
        self.affine = np.eye(2, 3)

    def apply(self, frame, detections) -> np.ndarray:
        return self.affine


@dataclass(frozen=True, slots=True)
class TrackSample:
    frame: int
    seconds: float
    step: int
    detection: Detection
    coordinate_epoch: int
    stabilized_box: tuple[float, float, float, float]
    appearance: np.ndarray


@dataclass(frozen=True, slots=True)
class Representative:
    sample: TrackSample
    quality: float
    jpeg: bytes


@dataclass(slots=True)
class Track:
    id: int
    first: TrackSample
    last: TrackSample
    samples: list[TrackSample] = field(default_factory=list)
    representatives: list[Representative] = field(default_factory=list)
    observations: int = 0
    confidence_total: float = 0.0
    confidence_min: float = 1.0
    confidence_max: float = 0.0
    confirmed_frame: int | None = None
    recoveries: int = 0
    state: str = "tentative"

    def add(self, sample: TrackSample, frame: np.ndarray, settings: Settings) -> None:
        recovered = self.observations and sample.step > self.last.step + 1
        self.recoveries += int(bool(recovered))
        self.last = sample
        self.observations += 1
        confidence = sample.detection.confidence
        self.confidence_total += confidence
        self.confidence_min = min(self.confidence_min, confidence)
        self.confidence_max = max(self.confidence_max, confidence)
        if len(self.samples) < HISTORY_LIMIT:
            self.samples.append(sample)
        else:
            self.samples[-1] = sample  # keep bounded supporting samples and the latest read
        ratio = self.observations / (sample.step - self.first.step + 1)
        if self.confirmed_frame is None and (
            self.observations >= settings.video_track_min_observations
            and sample.seconds - self.first.seconds + 1e-9 >= settings.video_track_min_seconds
            and ratio >= settings.video_track_min_support_ratio
            and self.confidence_total / self.observations >= settings.video_track_min_mean_confidence
        ):
            self.confirmed_frame = sample.frame
        if self.confirmed_frame is not None:
            self.state = "recovered" if recovered else "confirmed"

        box = sample.detection.bbox
        crop = frame[box.y1:box.y2, box.x1:box.x2]
        if not crop.size:
            return
        width, height = crop.shape[1], crop.shape[0]
        scale = min(1.0, 256 / max(width, height))
        crop = cv2.resize(crop, (max(1, round(width * scale)), max(1, round(height * scale))), interpolation=cv2.INTER_AREA)
        sharpness = float(cv2.Laplacian(cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY), cv2.CV_64F).var())
        area_quality = min(1.0, sqrt(width * height) / 96)
        frame_height, frame_width = frame.shape[:2]
        clipped = box.x1 <= 1 or box.y1 <= 1 or box.x2 >= frame_width - 1 or box.y2 >= frame_height - 1
        quality = confidence * area_quality * (0.5 + 0.5 * min(sharpness / 150, 1)) * (0.65 if clipped else 1)

        # Separate samples in time to avoid a cluster of adjacent frames casting the same vote.
        nearby = [old for old in self.representatives if abs(old.sample.seconds - sample.seconds) < 0.12]
        if nearby and max(old.quality for old in nearby) >= quality:
            return
        if not nearby and len(self.representatives) == REPRESENTATIVE_LIMIT and quality <= self.representatives[-1].quality:
            return
        encoded, jpeg = cv2.imencode(".jpg", crop, [cv2.IMWRITE_JPEG_QUALITY, 85])
        if not encoded:
            return
        self.representatives = [old for old in self.representatives if all(old is not match for match in nearby)]
        self.representatives.append(Representative(sample, quality, jpeg.tobytes()))
        self.representatives.sort(key=lambda observation: (-observation.quality, observation.sample.frame))
        del self.representatives[REPRESENTATIVE_LIMIT:]


@dataclass(slots=True)
class ReconciledTracks:
    groups: dict[int, list[Track]]
    aliases: dict[int, int]
    unresolved: set[int]


class VideoTrackingSession:
    """One independent tracking and confirmation registry per video."""

    def __init__(self, settings: Settings, fps: float) -> None:
        self.settings = settings
        self.effective_fps = fps / settings.video_frame_interval
        self.retention_steps = max(1, ceil(settings.video_track_retention_seconds * self.effective_fps))
        self.backend = _create_backend(settings, self.retention_steps, count(1))
        self.motion = VideoMotionEstimator(enabled=settings.video_track_motion == "sparseOptFlow")
        self.tracks: dict[int, Track] = {}
        self.step = 0
        self.motion_estimates = 0
        self.motion_rejections = 0
        self.scene_cuts = 0
        self.coordinate_epoch = 0
        self.image_from_anchor = np.eye(3)

    def update(self, frame: np.ndarray, frame_number: int, seconds: float, detections: list[Detection]) -> dict[int, int]:
        from ultralytics.engine.results import Boxes

        self.step += 1
        motion = self.motion.update(frame)
        if motion.scene_cut:
            self.scene_cuts += 1
            for track in self.tracks.values():
                track.state = "terminated"
            self.backend.reset()
        if motion.reliable:
            self.motion_estimates += 1
            self.image_from_anchor = np.vstack([motion.affine, [0, 0, 1]]) @ self.image_from_anchor
        elif self.step > 1:
            if self.motion.enabled:
                self.motion_rejections += 1
            self.coordinate_epoch += 1
            self.image_from_anchor = np.eye(3)
        if self.settings.video_tracker == "botsort":
            self.backend.gmc.affine = motion.affine

        eligible = [index for index, detection in enumerate(detections) if not detection.is_non_mangrove]
        rows = np.array([
            [item.bbox.x1, item.bbox.y1, item.bbox.x2, item.bbox.y2, item.confidence, item.class_id]
            for item in (detections[index] for index in eligible)
        ], dtype=np.float32).reshape(-1, 6)
        self.backend.update(Boxes(rows, frame.shape[:2]), frame)
        anchor_from_image = np.linalg.inv(self.image_from_anchor)
        assignments = {}
        visible_tracks = set()
        for backend_track in self.backend.tracked_stracks:
            if backend_track.frame_id != self.backend.frame_id:
                continue
            index = eligible[int(backend_track.idx)]
            identity = int(backend_track.track_id)
            detection = detections[index]
            sample = TrackSample(
                frame_number, seconds, self.step, detection, self.coordinate_epoch,
                warp_box(detection.bbox, anchor_from_image), _appearance(frame, detection),
            )
            if identity not in self.tracks:
                self.tracks[identity] = Track(identity, sample, sample)
            self.tracks[identity].add(sample, frame, self.settings)
            assignments[index] = identity
            visible_tracks.add(identity)

        for backend_track in self.backend.lost_stracks:
            identity = int(backend_track.track_id)
            if identity not in visible_tracks and identity in self.tracks:
                self.tracks[identity].state = "temporarily_lost"
        for backend_track in self.backend.removed_stracks:
            identity = int(backend_track.track_id)
            if identity not in visible_tracks and identity in self.tracks:
                self.tracks[identity].state = "terminated"
        return assignments

    def finish(self) -> ReconciledTracks:
        for track in self.tracks.values():
            track.state = "terminated"
        confirmed = [track for track in self.tracks.values() if track.confirmed_frame is not None]
        return reconcile(confirmed, self.settings)


def _appearance(frame: np.ndarray, detection: Detection) -> np.ndarray:
    box = detection.bbox
    crop = frame[box.y1:box.y2, box.x1:box.x2]
    if not crop.size:
        return np.zeros(64, dtype=np.float32)
    small = cv2.resize(crop, (24, 24), interpolation=cv2.INTER_AREA)
    hist = cv2.calcHist([small], [0, 1, 2], None, [4, 4, 4], [0, 256] * 3)
    return (hist.ravel() / hist.sum()).astype(np.float32)


def box_iou(a: tuple[float, ...], b: tuple[float, ...]) -> float:
    overlap = max(0.0, min(a[2], b[2]) - max(a[0], b[0])) * max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - overlap
    return overlap / union if union > 0 else 0.0


def informative_species(name: str) -> bool:
    label = name.strip().lower().replace("_", " ")
    return bool(label) and label not in {"unknown", "mangrove", "mangrove tree", "mangrove canopy", "mangrove crown", "mangrove trunk"}


def _can_reconcile(older: Track, newer: Track, settings: Settings) -> bool:
    previous, current = older.last, newer.first
    if previous.coordinate_epoch != current.coordinate_epoch:
        return False
    if box_iou(previous.stabilized_box, current.stabilized_box) < settings.video_track_reconcile_iou:
        return False
    if cv2.compareHist(previous.appearance, current.appearance, cv2.HISTCMP_BHATTACHARYYA) > settings.video_track_reconcile_max_appearance_distance:
        return False
    a, b = previous.detection, current.detection
    return not (min(a.confidence, b.confidence) >= 0.65 and informative_species(a.class_name)
                and informative_species(b.class_name) and a.class_name.casefold() != b.class_name.casefold())


def reconcile(tracks: list[Track], settings: Settings) -> ReconciledTracks:
    ordered = sorted(tracks, key=lambda track: (track.first.step, track.id))
    ends = sorted(tracks, key=lambda track: (track.last.step, track.id))
    outgoing: dict[int, list[int]] = defaultdict(list)
    incoming: dict[int, list[int]] = defaultdict(list)
    if settings.video_track_reconcile:
        earliest = 0
        for newer in ordered:
            while earliest < len(ends) and newer.first.seconds - ends[earliest].last.seconds > settings.video_track_reconcile_gap_seconds:
                earliest += 1
            for index in range(earliest, len(ends)):
                older = ends[index]
                if older.last.step >= newer.first.step:
                    break  # overlapping lifetimes may be distinct trees
                if _can_reconcile(older, newer, settings):
                    outgoing[older.id].append(newer.id)
                    incoming[newer.id].append(older.id)

    groups: dict[int, list[Track]] = {}
    aliases = {}
    unresolved = set()
    for track in ordered:
        sources = incoming[track.id]
        if len(sources) == 1 and len(outgoing[sources[0]]) == 1:
            canonical = aliases[sources[0]]
        else:
            canonical = track.id
            if sources:
                unresolved.update([track.id, *sources])
        aliases[track.id] = canonical
        groups.setdefault(canonical, []).append(track)
    return ReconciledTracks(groups, aliases, unresolved)
