from __future__ import annotations

import base64
import time
from collections import Counter
from collections.abc import Callable
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path
from uuid import uuid4

import cv2
import numpy as np

from app.core.config import Settings
from app.core.errors import InferenceError
from app.models.types import Detection, FrameDetections, SpeciesPrediction, VideoDetectionOptions
from app.schemas.responses import (
    DetectionFrameStatistics, DetectionVideoResponse, FrameStatistics, SpeciesResponse,
    VideoAnalysisDetection, VideoFrameDetection, VideoIdentityResponse, VideoPredictionResponse,
    VideoTreeResponse,
)
from app.services.base import InferenceRecorder, check_deadline, elapsed_ms, raise_expected
from app.services.tracking import Track, VideoTrackingSession, informative_species
from app.services.video import AnnotatedVideo, VideoReader
from app.utils.annotations import draw_detection_annotations, draw_label

Detector = Callable[[np.ndarray, VideoDetectionOptions], FrameDetections]
Classifier = Callable[[list[np.ndarray]], list[SpeciesPrediction]]


@dataclass(slots=True)
class ProcessedFrame:
    number: int
    seconds: float
    detections: list[Detection]
    assignments: dict[int, int]


def detection_options(settings: Settings) -> VideoDetectionOptions:
    return VideoDetectionOptions(settings.video_detection_confidence, settings.video_nms_iou,
                                 settings.video_nms_class_agnostic, settings.video_min_box_pixels)


def _detection_fields(detection: Detection, index: int) -> dict:
    return {
        "id": index, "bbox": asdict(detection.bbox), "bbox_normalized": detection.bbox_normalized,
        "segmentation_polygon": detection.segmentation_polygon, "confidence": detection.confidence,
        "class_id": detection.class_id, "class_name": detection.class_name,
        "is_non_mangrove": detection.is_non_mangrove,
    }


def _tree_result(canonical: int, members: list[Track], classifier: Classifier | None) -> VideoTreeResponse:
    observations = sorted(
        (rep for member in members for rep in member.representatives),
        key=lambda rep: (-rep.quality, rep.sample.frame),
    )[:3]
    best = observations[0] if observations else None
    sample = best.sample if best else members[0].first
    evidence = []
    if classifier and observations:
        crops = [cv2.imdecode(np.frombuffer(rep.jpeg, dtype=np.uint8), cv2.IMREAD_COLOR) for rep in observations]
        predictions = classifier(crops)
    else:
        predictions = [SpeciesPrediction(rep.sample.detection.class_name, rep.sample.detection.confidence,
                                         rep.sample.detection.class_id) for rep in observations]
    votes: Counter[str] = Counter()
    potential_weight = 0.0
    for rep, prediction in zip(observations, predictions, strict=True):
        label = prediction.name.replace("_", " ").strip()
        confidence = max(0.0, min(1.0, prediction.confidence))
        weight = max(0.01, rep.quality)
        potential_weight += weight
        if informative_species(label):
            votes[label] += weight * confidence
        evidence.append({"frame_number": rep.sample.frame, "label": label, "confidence": confidence,
                         "source": "validated_crop_classifier" if classifier else "detector_class"})
    species = SpeciesResponse(name="Unknown", confidence=0)
    if votes and potential_weight:
        winner, weight = votes.most_common(1)[0]
        confidence = weight / potential_weight
        if confidence >= 0.55 and weight / votes.total() >= 0.75:
            species = SpeciesResponse(name=winner, confidence=round(confidence, 4))
    return VideoTreeResponse(
        **_detection_fields(sample.detection, canonical), track_id=canonical,
        member_track_ids=[member.id for member in members], frame_number=sample.frame,
        timestamp_seconds=round(sample.seconds, 3), species=species, species_evidence=evidence,
        representative_jpeg_base64=base64.b64encode(best.jpeg).decode("ascii") if best else None,
    )


def _identity(track: Track, canonical: int | None, unresolved: bool) -> VideoIdentityResponse:
    status = "rejected" if canonical is None else "merged" if canonical != track.id else "unresolved" if unresolved else "accepted"
    return VideoIdentityResponse(
        track_id=track.id, canonical_track_id=canonical, reconciliation_status=status,
        first_frame=track.first.frame, last_frame=track.last.frame,
        first_timestamp_seconds=round(track.first.seconds, 3), last_timestamp_seconds=round(track.last.seconds, 3),
        supporting_detections=track.observations, recoveries=track.recoveries,
        confidence_min=track.confidence_min, confidence_mean=round(track.confidence_total / track.observations, 4),
        confidence_max=track.confidence_max,
        bbox_samples=[{"frame_number": sample.frame, "bbox": asdict(sample.detection.bbox)} for sample in track.samples],
    )


def _frame_statistics(
    frame: ProcessedFrame, aliases: dict[int, int], species: dict[int, SpeciesResponse], combined: bool,
) -> FrameStatistics | DetectionFrameStatistics:
    details = []
    labels: Counter[str] = Counter()
    for index, detection in enumerate(frame.detections):
        track_id = frame.assignments.get(index)
        canonical = aliases.get(track_id) if track_id is not None else None
        fields = _detection_fields(detection, index + 1) | {"track_id": track_id, "canonical_track_id": canonical}
        if combined:
            label = species[canonical] if canonical is not None else SpeciesResponse(name="Unknown", confidence=0)
            labels[label.name] += 1
            details.append(VideoAnalysisDetection(**fields, species=label))
        else:
            details.append(VideoFrameDetection(**fields))
    common = {"frame_number": frame.number, "timestamp_seconds": round(frame.seconds, 3),
              "tree_count": len(frame.detections), "detections": details}
    if combined:
        return FrameStatistics(**common, species_summary=dict(labels))
    return DetectionFrameStatistics(**common)


def _render(
    path: Path, output: Path, settings: Settings, deadline: float, frames: dict[int, ProcessedFrame],
    aliases: dict[int, int], species: dict[int, SpeciesResponse], confirmation: dict[int, int], source_frames: int,
) -> None:
    events = iter(sorted(confirmation.values()))
    next_confirmation = next(events, None)
    cumulative = 0
    visible_count = 0
    with AnnotatedVideo(path, output, settings.video_output_codec, settings.video_output_max_width,
                        settings.video_output_max_fps) as video:
        for number, frame in video.frames():
            check_deadline(deadline, "Video annotation timed out")
            while next_confirmation is not None and next_confirmation <= number:
                cumulative += 1
                next_confirmation = next(events, None)
            sampled = frames.get(number)
            if sampled is not None:
                boxes, labels = [], []
                visible = set()
                for index, raw_id in sampled.assignments.items():
                    canonical = aliases.get(raw_id)
                    if canonical is None:
                        continue
                    visible.add(canonical)
                    detection = sampled.detections[index]
                    taxon = species[canonical]
                    label = f"#{canonical} det {detection.confidence:.2f}"
                    if taxon.name != "Unknown":
                        label += f" {taxon.name} {taxon.confidence:.2f}"
                    boxes.append(detection)
                    labels.append((label, canonical))
                visible_count = len(visible)
                annotated = draw_detection_annotations(frame, boxes, f"Visible: {visible_count} | Confirmed unique: {cumulative}", number, labels)
            else:
                annotated = frame.copy()
                draw_label(annotated, f"Last sample visible: {visible_count} | Confirmed unique: {cumulative}",
                           8, 28, (25, 25, 25), 0.55, anchor_above=False)
            video.write(annotated)
        if video.source_frames != source_frames:
            raise InferenceError("Source frame count changed between tracking and annotation")
        video.commit()
        check_deadline(deadline, "Video annotation timed out")


def process_tracked_video(
    *, path: Path, filename: str, request_id: str, settings: Settings, detect: Detector,
    recorder: InferenceRecorder, combined: bool, classify: Classifier | None = None,
) -> VideoPredictionResponse | DetectionVideoResponse:
    started, timestamp = time.perf_counter(), datetime.now(UTC)
    capability = "analysis" if combined else "detection"
    output_name = f"{capability}-video-{timestamp:%Y%m%dT%H%M%S}-{uuid4().hex[:12]}.mp4"
    output = settings.videos_dir / output_name
    try:
        deadline = started + settings.video_timeout_seconds
        options = detection_options(settings)
        frames: dict[int, ProcessedFrame] = {}
        raw_count: int | None = 0
        post_nms_count = 0
        with VideoReader(path) as reader:
            session = VideoTrackingSession(settings, reader.fps)
            for number, image in reader.frames():
                check_deadline(deadline, "Video tracking timed out")
                if (number - 1) % settings.video_frame_interval:
                    continue
                candidates = detect(image, options)
                raw = candidates.raw_prediction_count
                raw_count = raw_count + raw if raw_count is not None and raw is not None else None
                post_nms_count += len(candidates.detections)
                seconds = (number - 1) / reader.fps
                assignment = session.update(image, number, seconds, candidates.detections)
                frames[number] = ProcessedFrame(number, seconds, candidates.detections, assignment)
            source_frames = reader.source_frames

        result = session.finish()
        classifier = classify if settings.video_track_classifier_crops_validated else None
        trees = []
        for key, members in result.groups.items():
            check_deadline(deadline, "Video tree enrichment timed out")
            trees.append(_tree_result(key, members, classifier))
        species = {tree.track_id: tree.species for tree in trees}
        counts = dict(sorted(Counter(tree.species.name for tree in trees).items()))
        confirmation = {key: min(t.confirmed_frame for t in group if t.confirmed_frame is not None)
                        for key, group in result.groups.items()}
        _render(path, output, settings, deadline, frames, result.aliases, species, confirmation, source_frames)

        warnings = [
            "Estimated identities are video-local. Re-entry, occlusion and camera changes can split tracks.",
            "No calibrated tree coordinates are inferred from video or aircraft GPS.",
        ]
        if result.unresolved:
            warnings.append("Ambiguous fragment links were left separate and may inflate the estimate.")
        if classify and classifier is None:
            warnings.append("Crop classification is disabled pending validation for aerial tree crops.")
        if session.motion_rejections:
            warnings.append("Unreliable camera transforms fell back to identity and interrupted spatial reconciliation.")
        summary = {
            "request_id": request_id, "processing_time_ms": elapsed_ms(started),
            "source_frames": source_frames, "frames_processed": len(frames),
            "frame_interval": settings.video_frame_interval, "frame_width": reader.width, "frame_height": reader.height,
            "trees_detected": len(trees), "unique_tree_count": len(trees), "raw_prediction_count": raw_count,
            "post_nms_detection_count": post_nms_count, "total_track_identities": len(session.tracks),
            "confirmed_track_count": len(result.aliases), "merged_track_count": len(result.aliases) - len(trees),
            "rejected_track_count": len(session.tracks) - len(result.aliases),
            "species_summary": counts, "trees": trees, "annotated_video": f"/outputs/videos/{output_name}",
            "average_detections_per_processed_frame": round(post_nms_count / max(1, len(frames)), 3),
            "track_identities": [_identity(track, result.aliases.get(track.id), track.id in result.unresolved)
                                 for track in session.tracks.values()],
            "tracking": {
                "schema_version": 1, "count_semantics": "estimated_unique_video_local_trees",
                "algorithm": settings.video_tracker, "implementation": "ultralytics",
                "version": version("ultralytics"), "effective_fps": round(session.effective_fps, 6),
                "retention_steps": session.retention_steps, "movement_estimates": session.motion_estimates,
                "rejected_movement_estimates": session.motion_rejections, "scene_cuts": session.scene_cuts,
                "configuration": {key: getattr(settings, key) for key in Settings.model_fields
                                  if key.startswith(("video_track", "video_detection", "video_nms", "video_min_box"))},
                "warnings": warnings,
            },
        }
        summary["per_frame_statistics"] = [_frame_statistics(frame, result.aliases, species, combined)
                                           for frame in frames.values()]
        response = (VideoPredictionResponse if combined else DetectionVideoResponse)(**summary)
        check_deadline(deadline, "Video response generation timed out")
        recorder.success(
            started_at=timestamp, request_id=request_id, capability=capability, media_type="video", filename=filename,
            processing_time_ms=response.processing_time_ms, tree_count=response.unique_tree_count,
            species_summary=counts, output_path=response.annotated_video,
            extra={key: summary[key] for key in ("source_frames", "frames_processed", "frame_interval",
                                                 "post_nms_detection_count", "tracking")},
        )
        return response
    except Exception as exc:
        output.unlink(missing_ok=True)
        recorder.failure(started_at=timestamp, request_id=request_id, capability=capability, media_type="video",
                         filename=filename, processing_time_ms=elapsed_ms(started), error=exc)
        raise_expected(exc, f"Video {capability} failed")
