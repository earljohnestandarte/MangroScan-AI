from __future__ import annotations

import uuid
from collections.abc import Callable
from pathlib import Path
from typing import TypeVar
from urllib.parse import urlparse
from urllib.request import Request as UrlRequest
from urllib.request import urlopen

from fastapi import Request, UploadFile
from starlette.concurrency import run_in_threadpool

from app.core.errors import InvalidMediaError, PayloadTooLargeError, UnsupportedMediaError
from app.utils.media import (
    IMAGE_CONTENT_TYPES,
    IMAGE_EXTENSIONS,
    VIDEO_CONTENT_TYPES,
    VIDEO_EXTENSIONS,
    save_upload,
)

ResponseT = TypeVar("ResponseT")
Handler = Callable[[Path, str, str], ResponseT]
SOURCE_CHUNK_BYTES = 1024 * 1024


def _validate_source_url(source_url: str) -> None:
    parsed = urlparse(source_url)
    if (
        parsed.scheme != "https"
        or not parsed.hostname
        or not parsed.hostname.endswith(".supabase.co")
        or "/storage/v1/object/sign/media-assets/" not in parsed.path
    ):
        raise InvalidMediaError(
            "Source URL must be a signed MangroScan media-assets URL"
        )


def _download_source_sync(
    *,
    source_url: str,
    original_filename: str,
    content_type: str,
    temp_dir: Path,
    allowed_extensions: set[str],
    allowed_content_types: set[str],
    max_bytes: int,
) -> Path:
    _validate_source_url(source_url)
    extension = Path(original_filename).suffix.lower()
    if extension not in allowed_extensions:
        allowed = ", ".join(sorted(allowed_extensions))
        raise UnsupportedMediaError(f"Unsupported file extension; allowed extensions: {allowed}")
    if content_type.lower() not in allowed_content_types:
        raise UnsupportedMediaError(f"Unsupported Content-Type: {content_type}")

    temp_dir.mkdir(parents=True, exist_ok=True)
    path = temp_dir / f"source-{uuid.uuid4().hex}{extension}"
    size = 0
    request = UrlRequest(source_url, headers={"User-Agent": "MangroScan-Inference/1.0"})
    try:
        with urlopen(request, timeout=60) as response, path.open("xb") as handle:
            _validate_source_url(response.geturl())
            declared_size = response.headers.get("Content-Length")
            if declared_size and int(declared_size) > max_bytes:
                raise PayloadTooLargeError(
                    f"Upload exceeds the {max_bytes // (1024 * 1024)} MB limit"
                )
            while chunk := response.read(SOURCE_CHUNK_BYTES):
                size += len(chunk)
                if size > max_bytes:
                    raise PayloadTooLargeError(
                        f"Upload exceeds the {max_bytes // (1024 * 1024)} MB limit"
                    )
                handle.write(chunk)
        if size == 0:
            raise InvalidMediaError("The downloaded source media is empty")
        return path
    except (InvalidMediaError, PayloadTooLargeError, UnsupportedMediaError):
        path.unlink(missing_ok=True)
        raise
    except Exception as exc:
        path.unlink(missing_ok=True)
        raise InvalidMediaError("The signed source media could not be downloaded") from exc


async def execute_upload(
    *,
    request: Request,
    upload: UploadFile,
    media_type: str,
    capability: str,
    handler: Handler[ResponseT],
) -> ResponseT:
    """Apply shared upload validation, auditing, concurrency, and cleanup."""

    settings = request.app.state.settings
    original_filename = Path(upload.filename or "upload").name
    is_image = media_type == "image"
    try:
        temp_path = await save_upload(
            upload,
            settings.temp_dir,
            IMAGE_EXTENSIONS if is_image else VIDEO_EXTENSIONS,
            IMAGE_CONTENT_TYPES if is_image else VIDEO_CONTENT_TYPES,
            settings.max_upload_size_bytes,
        )
    except Exception as exc:
        request.app.state.services.recorder.failure(
            request_id=request.state.request_id,
            capability=capability,
            media_type=media_type,
            filename=original_filename,
            error=exc,
        )
        raise
    try:
        async with request.app.state.inference_semaphore:
            return await run_in_threadpool(
                handler,
                temp_path,
                original_filename,
                request.state.request_id,
            )
    finally:
        temp_path.unlink(missing_ok=True)


async def execute_source(
    *,
    request: Request,
    source_url: str,
    original_filename: str,
    content_type: str,
    media_type: str,
    capability: str,
    handler: Handler[ResponseT],
) -> ResponseT:
    """Stream private Supabase media without forwarding its body through a tunnel."""

    settings = request.app.state.settings
    safe_filename = Path(original_filename or "upload").name
    try:
        temp_path = await run_in_threadpool(
            _download_source_sync,
            source_url=source_url,
            original_filename=safe_filename,
            content_type=content_type,
            temp_dir=settings.temp_dir,
            allowed_extensions=(
                IMAGE_EXTENSIONS if media_type == "image" else VIDEO_EXTENSIONS
            ),
            allowed_content_types=(
                IMAGE_CONTENT_TYPES if media_type == "image" else VIDEO_CONTENT_TYPES
            ),
            max_bytes=settings.max_upload_size_bytes,
        )
    except Exception as exc:
        request.app.state.services.recorder.failure(
            request_id=request.state.request_id,
            capability=capability,
            media_type=media_type,
            filename=safe_filename,
            error=exc,
        )
        raise
    try:
        async with request.app.state.inference_semaphore:
            return await run_in_threadpool(
                handler,
                temp_path,
                safe_filename,
                request.state.request_id,
            )
    finally:
        temp_path.unlink(missing_ok=True)
