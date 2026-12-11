from __future__ import annotations

import os
import uuid
from collections.abc import Iterator
from pathlib import Path
from types import TracebackType

import cv2
import numpy as np

from app.core.errors import InferenceError, InvalidMediaError


class VideoReader:
    """Validated, streaming OpenCV video reader."""

    def __init__(self, source: Path) -> None:
        self.source = source
        self.capture: cv2.VideoCapture | None = None
        self.width = 0
        self.height = 0
        self.fps = 25.0
        self.source_frames = 0

    def __enter__(self) -> VideoReader:
        self.capture = cv2.VideoCapture(str(self.source))
        if not self.capture.isOpened():
            self.close()
            raise InvalidMediaError("The uploaded video is corrupt or unsupported")
        self.width = int(self.capture.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.height = int(self.capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
        self.fps = float(self.capture.get(cv2.CAP_PROP_FPS))
        if self.width <= 0 or self.height <= 0:
            self.close()
            raise InvalidMediaError("The uploaded video has invalid dimensions")
        if not np.isfinite(self.fps) or self.fps <= 0:
            self.fps = 25.0
        return self

    def frames(self) -> Iterator[tuple[int, np.ndarray]]:
        if self.capture is None:
            raise RuntimeError("VideoReader must be opened before reading")
        while True:
            success, frame = self.capture.read()
            if not success:
                break
            self.source_frames += 1
            yield self.source_frames, frame
        if self.source_frames == 0:
            raise InvalidMediaError("The uploaded video contains no readable frames")

    def close(self) -> None:
        if self.capture is not None:
            self.capture.release()
            self.capture = None

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        self.close()


class AnnotatedVideo(VideoReader):
    """Streaming reader/writer that atomically publishes a completed MP4."""

    def __init__(
        self,
        source: Path,
        destination: Path,
        codec: str,
        max_width: int = 1280,
        max_fps: float = 30.0,
    ) -> None:
        super().__init__(source)
        self.destination = destination
        self.codec = codec
        self.max_width = max_width
        self.max_fps = max_fps
        self.temp_path = destination.with_name(
            f".{destination.stem}-{uuid.uuid4().hex}{destination.suffix}"
        )
        self.writer: cv2.VideoWriter | None = None
        self.committed = False
        self.output_width = 0
        self.output_height = 0
        self.output_fps = 0.0
        self.input_frames_seen = 0
        self.output_frames_written = 0

    def __enter__(self) -> AnnotatedVideo:
        super().__enter__()
        scale = min(1.0, self.max_width / self.width)
        self.output_width = max(2, int(round(self.width * scale / 2)) * 2)
        self.output_height = max(2, int(round(self.height * scale / 2)) * 2)
        self.output_fps = min(self.fps, self.max_fps)
        fourcc = cv2.VideoWriter_fourcc(*self.codec)
        self.writer = cv2.VideoWriter(
            str(self.temp_path),
            fourcc,
            self.output_fps,
            (self.output_width, self.output_height),
        )
        if not self.writer.isOpened():
            self.close()
            raise InferenceError(f"Could not initialize video encoder {self.codec}")
        return self

    def write(self, frame: np.ndarray) -> None:
        if self.writer is None:
            raise RuntimeError("AnnotatedVideo must be opened before writing")
        self.input_frames_seen += 1
        expected_output_frames = int(self.input_frames_seen * (self.output_fps / self.fps))
        if expected_output_frames <= self.output_frames_written:
            return
        if frame.shape[1] != self.output_width or frame.shape[0] != self.output_height:
            frame = cv2.resize(
                frame,
                (self.output_width, self.output_height),
                interpolation=cv2.INTER_AREA,
            )
        self.writer.write(frame)
        self.output_frames_written += 1

    def _convert_to_web_h264(self) -> None:
        """Convert video to browser-compatible H.264 MP4 with faststart if ffmpeg is available."""
        try:
            import imageio_ffmpeg
            import subprocess

            ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
            h264_tmp = self.temp_path.with_name(f"{self.temp_path.stem}-h264.mp4")
            cmd = [
                ffmpeg_exe,
                "-y",
                "-i",
                str(self.temp_path),
                "-c:v",
                "libx264",
                "-pix_fmt",
                "yuv420p",
                "-movflags",
                "+faststart",
                str(h264_tmp),
            ]
            res = subprocess.run(cmd, capture_output=True, timeout=120)
            if res.returncode == 0 and h264_tmp.exists() and h264_tmp.stat().st_size > 0:
                os.replace(h264_tmp, self.temp_path)
            else:
                h264_tmp.unlink(missing_ok=True)
        except Exception:
            pass

    def commit(self) -> None:
        if self.writer is not None:
            self.writer.release()
            self.writer = None
        super().close()
        self._convert_to_web_h264()
        os.replace(self.temp_path, self.destination)
        self.committed = True

    def close(self) -> None:
        if self.writer is not None:
            self.writer.release()
            self.writer = None
        super().close()
        self.temp_path.unlink(missing_ok=True)

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        self.close()
