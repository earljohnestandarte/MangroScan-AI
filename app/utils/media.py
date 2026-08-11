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


def decode_image(path: Path) -> np.ndarray:
    try:
        data = np.fromfile(path, dtype=np.uint8)
        image = cv2.imdecode(data, cv2.IMREAD_COLOR)
    except Exception as exc:
        raise InvalidMediaError("The uploaded image could not be decoded") from exc
    if image is None or image.size == 0:
        raise InvalidMediaError("The uploaded image is corrupt or invalid")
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
