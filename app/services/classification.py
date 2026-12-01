from __future__ import annotations

import logging
import time
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

from app.core.config import Settings
from app.core.errors import ModelUnavailableError
from app.models.manager import ModelManager
from app.models.types import SpeciesPrediction
from app.schemas.responses import (
    ClassificationFrameStatistics,
    ClassificationImageResponse,
    ClassificationPredictionResponse,
    ClassificationVideoResponse,
)
from app.services.base import (
    InferenceRecorder,
    check_deadline,
    elapsed_ms,
    raise_expected,
)
from app.services.video import VideoReader
from app.utils.media import decode_image

logger = logging.getLogger(__name__)


class ClassificationService:
    """Reusable single-tree species classification capability."""

    def __init__(
        self,
        settings: Settings,
        models: ModelManager,
        recorder: InferenceRecorder,
    ) -> None:
        self.settings = settings
        self.models = models
        self.recorder = recorder

    @property
    def available(self) -> bool:
        return self.models.classifier is not None

    def classify(self, images: list[np.ndarray]) -> list[SpeciesPrediction]:
        if not self.available or self.models.classifier is None:
            model_name = self.settings.detection_model_path.name
            raise ModelUnavailableError(
                f"Standalone species classification checkpoint is disabled; multi-class detection runs via {model_name}."
            )
        return self.models.classifier.classify(images)

    def process_image(
        self, path: Path, original_filename: str, request_id: str
    ) -> ClassificationImageResponse:
        started = time.perf_counter()
        timestamp = datetime.now(UTC)
        try:
            image = decode_image(
                path,
                min_width=self.settings.min_image_width,
                min_height=self.settings.min_image_height,
                min_brightness=self.settings.min_image_brightness,
                max_brightness=self.settings.max_image_brightness,
                min_contrast=self.settings.min_image_contrast,
            )
            deadline = started + self.settings.image_timeout_seconds
            prediction = self.classify([image])[0]
            check_deadline(deadline, "Image classification timed out")
            duration = elapsed_ms(started)
            response = ClassificationImageResponse(
                request_id=request_id,
                processing_time_ms=duration,
                prediction=self.response_prediction(prediction),
            )
            summary = {prediction.name: 1}
            self.recorder.success(
                started_at=timestamp,
                request_id=request_id,
                capability="classification",
                media_type="image",
                filename=original_filename,
                processing_time_ms=duration,
                species_summary=summary,
            )
            logger.info(
                "Image classification completed",
                extra={
                    "media_filename": original_filename,
                    "processing_time_ms": duration,
                    "species_summary": summary,
                },
            )
            return response
        except Exception as exc:
            self.recorder.failure(
                started_at=timestamp,
                request_id=request_id,
                capability="classification",
                media_type="image",
                filename=original_filename,
                processing_time_ms=elapsed_ms(started),
                error=exc,
            )
            raise_expected(exc, "Image classification failed")

    def process_video(
        self, path: Path, original_filename: str, request_id: str
    ) -> ClassificationVideoResponse:
        started = time.perf_counter()
        timestamp = datetime.now(UTC)
        try:
            deadline = started + self.settings.video_timeout_seconds
            interval = self.settings.video_frame_interval
            per_frame: list[ClassificationFrameStatistics] = []
            aggregate: Counter[str] = Counter()
            pending_images: list[np.ndarray] = []
            pending_metadata: list[tuple[int, float]] = []

            def flush() -> None:
                if not pending_images:
                    return
                predictions = self.classify(pending_images)
                for (frame_number, frame_time), prediction in zip(
                    pending_metadata, predictions, strict=True
                ):
                    aggregate[prediction.name] += 1
                    per_frame.append(
                        ClassificationFrameStatistics(
                            frame_number=frame_number,
                            timestamp_seconds=frame_time,
                            prediction=self.response_prediction(prediction),
                        )
                    )
                pending_images.clear()
                pending_metadata.clear()
                check_deadline(deadline, "Video classification timed out")

            with VideoReader(path) as video:
                for frame_number, frame in video.frames():
                    check_deadline(deadline, "Video classification timed out")
                    if (frame_number - 1) % interval != 0:
                        continue
                    pending_images.append(frame.copy())
                    pending_metadata.append(
                        (frame_number, round((frame_number - 1) / video.fps, 3))
                    )
                    if len(pending_images) >= self.settings.classification_batch_size:
                        flush()
                flush()
                source_frames = video.source_frames

            duration = elapsed_ms(started)
            summary = dict(sorted(aggregate.items()))
            response = ClassificationVideoResponse(
                request_id=request_id,
                processing_time_ms=duration,
                source_frames=source_frames,
                frames_processed=len(per_frame),
                frame_interval=interval,
                species_summary=summary,
                per_frame_statistics=per_frame,
            )
            self.recorder.success(
                started_at=timestamp,
                request_id=request_id,
                capability="classification",
                media_type="video",
                filename=original_filename,
                processing_time_ms=duration,
                species_summary=summary,
                extra={
                    "source_frames": source_frames,
                    "frames_processed": len(per_frame),
                    "frame_interval": interval,
                },
            )
            logger.info(
                "Video classification completed",
                extra={
                    "media_filename": original_filename,
                    "processing_time_ms": duration,
                    "species_summary": summary,
                },
            )
            return response
        except Exception as exc:
            self.recorder.failure(
                started_at=timestamp,
                request_id=request_id,
                capability="classification",
                media_type="video",
                filename=original_filename,
                processing_time_ms=elapsed_ms(started),
                error=exc,
            )
            raise_expected(exc, "Video classification failed")

    @staticmethod
    def response_prediction(
        prediction: SpeciesPrediction,
    ) -> ClassificationPredictionResponse:
        return ClassificationPredictionResponse(
            species=prediction.name,
            confidence=prediction.confidence,
        )
