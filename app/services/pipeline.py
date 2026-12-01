from __future__ import annotations

import logging
import time
import uuid
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

from app.core.config import Settings
from app.models.types import ClassifiedDetection, SpeciesPrediction
from app.schemas.responses import (
    BoundingBoxResponse,
    DetectionResponse,
    FrameStatistics,
    ImagePredictionResponse,
    SpeciesResponse,
    VideoPredictionResponse,
)
from app.services.base import (
    InferenceRecorder,
    check_deadline,
    elapsed_ms,
    raise_expected,
)
from app.services.classification import ClassificationService
from app.services.detection import DetectionService
from app.services.video import AnnotatedVideo
from app.utils.annotations import draw_annotations, draw_label
from app.utils.media import decode_image, write_image_atomic

logger = logging.getLogger(__name__)


class InferencePipeline:
    """Orchestrates detection and classification without owning model inference."""

    def __init__(
        self,
        settings: Settings,
        detection: DetectionService,
        classification: ClassificationService,
        recorder: InferenceRecorder,
    ) -> None:
        self.settings = settings
        self.detection = detection
        self.classification = classification
        self.recorder = recorder

    def analyze(self, image: np.ndarray) -> list[ClassifiedDetection]:
        detections = self.detection.detect(image)
        if self.classification.available:
            crops = [
                image[
                    item.bbox.y1 : item.bbox.y2,
                    item.bbox.x1 : item.bbox.x2,
                ].copy()
                for item in detections
            ]
            predictions = self.classification.classify(crops)
            return [
                ClassifiedDetection(detection=detection, species=prediction)
                for detection, prediction in zip(detections, predictions, strict=True)
            ]
        return [
            ClassifiedDetection(
                detection=detection,
                species=SpeciesPrediction(
                    name=(
                        detection.class_name.replace("_", " ").title()
                        if "_" in detection.class_name
                        else detection.class_name
                    )
                    if detection.class_name
                    else "Mangrove Canopy",
                    confidence=min(1.0, max(0.0, float(detection.confidence))),
                    class_id=detection.class_id,
                ),
            )
            for detection in detections
        ]

    def process_image(
        self, path: Path, original_filename: str, request_id: str
    ) -> ImagePredictionResponse:
        started = time.perf_counter()
        timestamp = datetime.now(UTC)
        output_path: Path | None = None
        try:
            image = decode_image(
                path,
                min_width=self.settings.min_image_width,
                min_height=self.settings.min_image_height,
                min_brightness=self.settings.min_image_brightness,
                max_brightness=self.settings.max_image_brightness,
                min_contrast=self.settings.min_image_contrast,
            )
            frame_height, frame_width = image.shape[:2]
            deadline = started + self.settings.image_timeout_seconds
            classified = self.analyze(image)
            check_deadline(deadline, "Image analysis timed out")
            summary = self.species_summary(classified)
            annotated = draw_annotations(
                image, classified, header=f"Trees: {len(classified)}"
            )
            output_name = self._output_name("analysis-image", timestamp, ".jpg")
            output_path = self.settings.images_dir / output_name
            write_image_atomic(output_path, annotated)
            duration = elapsed_ms(started)
            response = ImagePredictionResponse(
                request_id=request_id,
                processing_time_ms=duration,
                tree_count=len(classified),
                frame_width=frame_width,
                frame_height=frame_height,
                detections=self.response_detections(classified),
                species_summary=summary,
                annotated_image=f"/outputs/images/{output_name}",
            )
            self.recorder.success(
                started_at=timestamp,
                request_id=request_id,
                capability="analysis",
                media_type="image",
                filename=original_filename,
                processing_time_ms=duration,
                tree_count=len(classified),
                species_summary=summary,
                output_path=response.annotated_image,
            )
            logger.info(
                "Image analysis completed",
                extra={
                    "media_filename": original_filename,
                    "processing_time_ms": duration,
                    "tree_count": len(classified),
                    "species_summary": summary,
                },
            )
            return response
        except Exception as exc:
            if output_path:
                output_path.unlink(missing_ok=True)
            self.recorder.failure(
                started_at=timestamp,
                request_id=request_id,
                capability="analysis",
                media_type="image",
                filename=original_filename,
                processing_time_ms=elapsed_ms(started),
                error=exc,
            )
            raise_expected(exc, "Image analysis failed")

    def process_video(
        self, path: Path, original_filename: str, request_id: str
    ) -> VideoPredictionResponse:
        started = time.perf_counter()
        timestamp = datetime.now(UTC)
        output_name = self._output_name("analysis-video", timestamp, ".mp4")
        output_path = self.settings.videos_dir / output_name
        try:
            deadline = started + self.settings.video_timeout_seconds
            interval = self.settings.video_frame_interval
            processed_frames = 0
            total_detections = 0
            aggregate: Counter[str] = Counter()
            per_frame: list[FrameStatistics] = []
            with AnnotatedVideo(
                path,
                output_path,
                self.settings.video_output_codec,
                self.settings.video_output_max_width,
                self.settings.video_output_max_fps,
            ) as video:
                for frame_number, frame in video.frames():
                    check_deadline(deadline, "Video analysis timed out")
                    if (frame_number - 1) % interval == 0:
                        classified = self.analyze(frame)
                        processed_frames += 1
                        total_detections += len(classified)
                        frame_summary = self.species_summary(classified)
                        aggregate.update(frame_summary)
                        per_frame.append(
                            FrameStatistics(
                                frame_number=frame_number,
                                timestamp_seconds=round((frame_number - 1) / video.fps, 3),
                                tree_count=len(classified),
                                species_summary=frame_summary,
                                detections=self.response_detections(classified),
                            )
                        )
                        annotated = draw_annotations(
                            frame,
                            classified,
                            header=f"Running detections: {total_detections}",
                            frame_number=frame_number,
                        )
                    else:
                        annotated = frame.copy()
                        draw_label(
                            annotated,
                            f"Running detections: {total_detections} | Frame {frame_number}",
                            8,
                            28,
                            (25, 25, 25),
                            0.55,
                            anchor_above=False,
                        )
                    video.write(annotated)
                    check_deadline(deadline, "Video analysis timed out")
                source_frames = video.source_frames
                video.commit()

            duration = elapsed_ms(started)
            summary = dict(sorted(aggregate.items()))
            response = VideoPredictionResponse(
                request_id=request_id,
                processing_time_ms=duration,
                source_frames=source_frames,
                frames_processed=processed_frames,
                frame_interval=interval,
                trees_detected=total_detections,
                average_detections_per_processed_frame=round(
                    total_detections / processed_frames if processed_frames else 0.0, 3
                ),
                species_summary=summary,
                per_frame_statistics=per_frame,
                annotated_video=f"/outputs/videos/{output_name}",
            )
            self.recorder.success(
                started_at=timestamp,
                request_id=request_id,
                capability="analysis",
                media_type="video",
                filename=original_filename,
                processing_time_ms=duration,
                tree_count=total_detections,
                species_summary=summary,
                output_path=response.annotated_video,
                extra={
                    "source_frames": source_frames,
                    "frames_processed": processed_frames,
                    "frame_interval": interval,
                },
            )
            logger.info(
                "Video analysis completed",
                extra={
                    "media_filename": original_filename,
                    "processing_time_ms": duration,
                    "tree_count": total_detections,
                    "species_summary": summary,
                },
            )
            return response
        except Exception as exc:
            output_path.unlink(missing_ok=True)
            self.recorder.failure(
                started_at=timestamp,
                request_id=request_id,
                capability="analysis",
                media_type="video",
                filename=original_filename,
                processing_time_ms=elapsed_ms(started),
                error=exc,
            )
            raise_expected(exc, "Video analysis failed")

    @staticmethod
    def species_summary(detections: list[ClassifiedDetection]) -> dict[str, int]:
        return dict(sorted(Counter(item.species.name for item in detections).items()))

    @staticmethod
    def response_detections(
        detections: list[ClassifiedDetection],
    ) -> list[DetectionResponse]:
        return [
            DetectionResponse(
                id=index,
                bbox=BoundingBoxResponse(
                    x1=item.detection.bbox.x1,
                    y1=item.detection.bbox.y1,
                    x2=item.detection.bbox.x2,
                    y2=item.detection.bbox.y2,
                ),
                bbox_normalized=list(item.detection.bbox_normalized) if item.detection.bbox_normalized else None,
                segmentation_polygon=[[pt[0], pt[1]] for pt in item.detection.segmentation_polygon],
                confidence=min(1.0, max(0.0, float(item.detection.confidence))),
                class_id=item.detection.class_id,
                class_name=item.detection.class_name,
                is_non_mangrove=item.detection.is_non_mangrove,
                species=SpeciesResponse(
                    name=item.species.name,
                    confidence=min(1.0, max(0.0, float(item.species.confidence))),
                ),
            )
            for index, item in enumerate(detections, start=1)
        ]

    @staticmethod
    def _output_name(prefix: str, timestamp: datetime, suffix: str) -> str:
        return f"{prefix}-{timestamp:%Y%m%dT%H%M%S}-{uuid.uuid4().hex[:12]}{suffix}"
