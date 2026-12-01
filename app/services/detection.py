from __future__ import annotations

import logging
import time
import uuid
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

from app.core.config import Settings
from app.core.errors import ModelUnavailableError
from app.models.manager import ModelManager
from app.models.types import Detection
from app.schemas.responses import (
    BoundingBoxResponse,
    DetectionFrameStatistics,
    DetectionImageResponse,
    DetectionVideoResponse,
    TreeDetectionResponse,
)
from app.services.base import (
    InferenceRecorder,
    check_deadline,
    elapsed_ms,
    raise_expected,
)
from app.services.video import AnnotatedVideo
from app.utils.annotations import draw_detection_annotations, draw_label
from app.utils.media import decode_image, write_image_atomic

logger = logging.getLogger(__name__)


class DetectionService:
    """Reusable mangrove tree detection and counting capability."""

    def __init__(
        self,
        settings: Settings,
        models: ModelManager,
        recorder: InferenceRecorder,
    ) -> None:
        self.settings = settings
        self.models = models
        self.recorder = recorder

    def detect(self, image: np.ndarray) -> list[Detection]:
        if self.models.detector is None:
            raise ModelUnavailableError(
                "The detection model is unavailable; check service logs"
            )
        return self.models.detector.detect(image)

    def process_image(
        self, path: Path, original_filename: str, request_id: str
    ) -> DetectionImageResponse:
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
            detections = self.detect(image)
            check_deadline(deadline, "Image detection timed out")
            annotated = draw_detection_annotations(
                image, detections, header=f"Trees: {len(detections)}"
            )
            output_name = self._output_name("image", timestamp, ".jpg")
            output_path = self.settings.images_dir / output_name
            write_image_atomic(output_path, annotated)
            duration = elapsed_ms(started)
            response = DetectionImageResponse(
                request_id=request_id,
                processing_time_ms=duration,
                tree_count=len(detections),
                frame_width=frame_width,
                frame_height=frame_height,
                detections=self.response_detections(detections),
                annotated_image=f"/outputs/images/{output_name}",
            )
            self.recorder.success(
                started_at=timestamp,
                request_id=request_id,
                capability="detection",
                media_type="image",
                filename=original_filename,
                processing_time_ms=duration,
                tree_count=len(detections),
                output_path=response.annotated_image,
            )
            logger.info(
                "Image detection completed",
                extra={
                    "media_filename": original_filename,
                    "processing_time_ms": duration,
                    "tree_count": len(detections),
                },
            )
            return response
        except Exception as exc:
            if output_path:
                output_path.unlink(missing_ok=True)
            self.recorder.failure(
                started_at=timestamp,
                request_id=request_id,
                capability="detection",
                media_type="image",
                filename=original_filename,
                processing_time_ms=elapsed_ms(started),
                error=exc,
            )
            raise_expected(exc, "Image detection failed")

    def process_video(
        self, path: Path, original_filename: str, request_id: str
    ) -> DetectionVideoResponse:
        started = time.perf_counter()
        timestamp = datetime.now(UTC)
        output_name = self._output_name("detection-video", timestamp, ".mp4")
        output_path = self.settings.videos_dir / output_name
        try:
            deadline = started + self.settings.video_timeout_seconds
            interval = self.settings.video_frame_interval
            processed_frames = 0
            total_detections = 0
            per_frame: list[DetectionFrameStatistics] = []
            with AnnotatedVideo(
                path,
                output_path,
                self.settings.video_output_codec,
                self.settings.video_output_max_width,
                self.settings.video_output_max_fps,
            ) as video:
                for frame_number, frame in video.frames():
                    check_deadline(deadline, "Video detection timed out")
                    if (frame_number - 1) % interval == 0:
                        detections = self.detect(frame)
                        processed_frames += 1
                        total_detections += len(detections)
                        per_frame.append(
                            DetectionFrameStatistics(
                                frame_number=frame_number,
                                timestamp_seconds=round((frame_number - 1) / video.fps, 3),
                                tree_count=len(detections),
                                detections=self.response_detections(detections),
                            )
                        )
                        annotated = draw_detection_annotations(
                            frame,
                            detections,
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
                    check_deadline(deadline, "Video detection timed out")
                source_frames = video.source_frames
                video.commit()

            duration = elapsed_ms(started)
            response = DetectionVideoResponse(
                request_id=request_id,
                processing_time_ms=duration,
                source_frames=source_frames,
                frames_processed=processed_frames,
                frame_interval=interval,
                trees_detected=total_detections,
                average_detections_per_processed_frame=round(
                    total_detections / processed_frames if processed_frames else 0.0, 3
                ),
                per_frame_statistics=per_frame,
                annotated_video=f"/outputs/videos/{output_name}",
            )
            self.recorder.success(
                started_at=timestamp,
                request_id=request_id,
                capability="detection",
                media_type="video",
                filename=original_filename,
                processing_time_ms=duration,
                tree_count=total_detections,
                output_path=response.annotated_video,
                extra={
                    "source_frames": source_frames,
                    "frames_processed": processed_frames,
                    "frame_interval": interval,
                },
            )
            logger.info(
                "Video detection completed",
                extra={
                    "media_filename": original_filename,
                    "processing_time_ms": duration,
                    "tree_count": total_detections,
                },
            )
            return response
        except Exception as exc:
            output_path.unlink(missing_ok=True)
            self.recorder.failure(
                started_at=timestamp,
                request_id=request_id,
                capability="detection",
                media_type="video",
                filename=original_filename,
                processing_time_ms=elapsed_ms(started),
                error=exc,
            )
            raise_expected(exc, "Video detection failed")

    @staticmethod
    def response_detections(
        detections: list[Detection],
    ) -> list[TreeDetectionResponse]:
        return [
            TreeDetectionResponse(
                id=index,
                bbox=BoundingBoxResponse(
                    x1=item.bbox.x1,
                    y1=item.bbox.y1,
                    x2=item.bbox.x2,
                    y2=item.bbox.y2,
                ),
                bbox_normalized=list(item.bbox_normalized) if item.bbox_normalized else None,
                segmentation_polygon=[[pt[0], pt[1]] for pt in item.segmentation_polygon],
                confidence=min(1.0, max(0.0, float(item.confidence))),
                class_id=item.class_id,
                class_name=item.class_name,
                is_non_mangrove=item.is_non_mangrove,
            )
            for index, item in enumerate(detections, start=1)
        ]

    @staticmethod
    def _output_name(prefix: str, timestamp: datetime, suffix: str) -> str:
        return f"{prefix}-{timestamp:%Y%m%dT%H%M%S}-{uuid.uuid4().hex[:12]}{suffix}"
