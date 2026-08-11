from __future__ import annotations

import logging
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, NoReturn

from app.core.errors import InferenceError, InferenceTimeoutError, MangroScanError
from app.storage.base import ResultStore

logger = logging.getLogger(__name__)


class InferenceRecorder:
    """Shared audit facade used by every AI capability."""

    def __init__(self, store: ResultStore) -> None:
        self.store = store

    def success(
        self,
        *,
        started_at: datetime,
        request_id: str,
        capability: str,
        media_type: str,
        filename: str,
        processing_time_ms: float,
        tree_count: int = 0,
        species_summary: dict[str, int] | None = None,
        output_path: str | None = None,
        extra: dict[str, Any] | None = None,
    ) -> None:
        self._write(
            {
                "timestamp": started_at.isoformat(),
                "request_id": request_id,
                "capability": capability,
                "media_type": media_type,
                "filename": Path(filename).name,
                "processing_time_ms": processing_time_ms,
                "tree_count": tree_count,
                "species_summary": species_summary or {},
                "output_path": output_path,
                "status": "success",
                **(extra or {}),
            }
        )

    def failure(
        self,
        *,
        request_id: str,
        capability: str,
        media_type: str,
        filename: str,
        error: Exception,
        started_at: datetime | None = None,
        processing_time_ms: float = 0.0,
    ) -> None:
        logger.warning(
            "%s %s inference failed: %s",
            capability.capitalize(),
            media_type,
            error,
            extra={
                "media_filename": Path(filename).name,
                "processing_time_ms": processing_time_ms,
            },
        )
        self._write(
            {
                "timestamp": (started_at or datetime.now(UTC)).isoformat(),
                "request_id": request_id,
                "capability": capability,
                "media_type": media_type,
                "filename": Path(filename).name,
                "processing_time_ms": processing_time_ms,
                "tree_count": 0,
                "species_summary": {},
                "output_path": None,
                "status": "failure",
                "error_type": type(error).__name__,
                "error": str(error)[:1000],
            }
        )

    def _write(self, item: dict[str, Any]) -> None:
        try:
            self.store.record(item)
        except Exception:
            logger.exception("Could not persist inference metadata")


def elapsed_ms(started: float) -> float:
    return round((time.perf_counter() - started) * 1000, 2)


def check_deadline(deadline: float, message: str) -> None:
    if time.perf_counter() > deadline:
        raise InferenceTimeoutError(message)


def raise_expected(exc: Exception, fallback_message: str) -> NoReturn:
    if isinstance(exc, MangroScanError):
        raise exc
    logger.error(fallback_message, exc_info=(type(exc), exc, exc.__traceback__))
    raise InferenceError(fallback_message) from exc
