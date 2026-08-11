from __future__ import annotations

import logging
import time
import uuid

from starlette.middleware.base import BaseHTTPMiddleware
from starlette.requests import Request

from app.core.logging import request_id_context

logger = logging.getLogger(__name__)


class RequestContextMiddleware(BaseHTTPMiddleware):
    async def dispatch(self, request: Request, call_next):  # type: ignore[no-untyped-def]
        request_id = request.headers.get("X-Request-ID", "").strip()[:128] or str(uuid.uuid4())
        token = request_id_context.set(request_id)
        request.state.request_id = request_id
        started = time.perf_counter()
        try:
            response = await call_next(request)
            response.headers["X-Request-ID"] = request_id
            return response
        finally:
            duration_ms = round((time.perf_counter() - started) * 1000, 2)
            forwarded = request.headers.get("X-Forwarded-For", "")
            settings = getattr(request.app.state, "settings", None)
            if settings and settings.trust_proxy_headers and forwarded:
                client_ip = forwarded.split(",", 1)[0].strip()
            else:
                client_ip = request.client.host if request.client else None
            logger.info(
                "%s %s completed",
                request.method,
                request.url.path,
                extra={"client_ip": client_ip, "processing_time_ms": duration_ms},
            )
            request_id_context.reset(token)
