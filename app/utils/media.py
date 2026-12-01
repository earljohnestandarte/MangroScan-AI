from __future__ import annotations

import os
import uuid
from pathlib import Path

import cv2
import numpy as np
from fastapi import UploadFile

from app.core.errors import (
    InvalidMediaError,
    PayloadTooLargeError,
    UnsupportedMediaError,
)

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".tif", ".tiff"}
VIDEO_EXTENSIONS = {".mp4", ".mov", ".avi"}
IMAGE_CONTENT_TYPES = {"image/jpeg", "image/png", "image/tiff", "application/octet-stream"}
VIDEO_CONTENT_TYPES = {
    "video/mp4",
    "video/quicktime",
    "video/x-msvideo",
    "application/octet-stream",
}


async def save_upload(
    upload: UploadFile,
    temp_dir: Path,
    allowed_extensions: set[str],
    allowed_content_types: set[str],
    max_bytes: int,
) -> Path:
    filename = Path(upload.filename or "").name
    extension = Path(filename).suffix.lower()
    if extension not in allowed_extensions:
        allowed = ", ".join(sorted(allowed_extensions))
        raise UnsupportedMediaError(f"Unsupported file extension; allowed extensions: {allowed}")
    content_type = (upload.content_type or "application/octet-stream").lower()
    if content_type not in allowed_content_types:
        raise UnsupportedMediaError(f"Unsupported Content-Type: {content_type}")

    temp_dir.mkdir(parents=True, exist_ok=True)
    path = temp_dir / f"upload-{uuid.uuid4().hex}{extension}"
    size = 0
    try:
        with path.open("xb") as handle:
            while chunk := await upload.read(1024 * 1024):
                size += len(chunk)
                if size > max_bytes:
                    limit_mb = max_bytes // (1024 * 1024)
                    raise PayloadTooLargeError(
                        f"Upload exceeds the {limit_mb} MB limit"
                    )
                handle.write(chunk)
        if size == 0:
            raise InvalidMediaError("The uploaded file is empty")
        return path
    except Exception:
        path.unlink(missing_ok=True)
        raise
    finally:
        await upload.close()


def decode_image(
    path: Path,
    *,
    min_width: int = 64,
    min_height: int = 64,
    min_brightness: float = 12.0,
    max_brightness: float = 250.0,
    min_contrast: float = 2.5,
) -> np.ndarray:
    try:
        data = np.fromfile(path, dtype=np.uint8)
        image = cv2.imdecode(data, cv2.IMREAD_COLOR)
    except Exception as exc:
        raise InvalidMediaError("Analysis cannot be performed on this image.") from exc
    if image is None or image.size == 0:
        raise InvalidMediaError("Analysis cannot be performed on this image.")

    height, width = image.shape[:2]
    if width < min_width or height < min_height:
        raise InvalidMediaError(
            f"Analysis cannot be performed on this image. Resolution ({width}x{height}) is below minimum {min_width}x{min_height}."
        )

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    mean_luma = float(np.mean(gray))
    std_luma = float(np.std(gray))
    if mean_luma < min_brightness:
        raise InvalidMediaError(
            f"Analysis cannot be performed on this image. Image is too dark (mean brightness {mean_luma:.1f})."
        )
    if mean_luma > max_brightness:
        raise InvalidMediaError(
            f"Analysis cannot be performed on this image. Image is overexposed (mean brightness {mean_luma:.1f})."
        )
    if std_luma < min_contrast:
        raise InvalidMediaError(
            "Analysis cannot be performed on this image. Insufficient visual contrast or uniform blank frame."
        )
    return image


def write_image_atomic(path: Path, image: np.ndarray) -> None:
    temp_path = path.with_name(f".{path.stem}-{uuid.uuid4().hex}{path.suffix}")
    try:
        success, encoded = cv2.imencode(path.suffix, image)
        if not success:
            raise RuntimeError("OpenCV could not encode the annotated image")
        encoded.tofile(temp_path)
        os.replace(temp_path, path)
    finally:
        temp_path.unlink(missing_ok=True)
