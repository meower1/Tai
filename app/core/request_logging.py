"""Middleware utilities for structured request/response logging."""
from __future__ import annotations

import json
import logging
from typing import Callable

from fastapi import Request
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.responses import Response

MAX_BODY_LOG_BYTES = 4096
LOGGING_SKIP_PATHS: set[str] = {"/health", "/docs", "/openapi.json", "/docs/oauth2-redirect"}


def _format_body_preview(body: bytes) -> str:
    if not body:
        return "<empty>"

    truncated = body[:MAX_BODY_LOG_BYTES]
    ellipsis = "..." if len(body) > MAX_BODY_LOG_BYTES else ""

    try:
        parsed = json.loads(truncated)
        formatted = json.dumps(parsed, ensure_ascii=False)
    except Exception:
        try:
            formatted = truncated.decode("utf-8", errors="replace")
        except Exception:  # pragma: no cover - defensive fallback
            formatted = repr(truncated)

    return f"{formatted}{ellipsis}"


class RequestResponseLoggerMiddleware(BaseHTTPMiddleware):
    """Capture and log request/response bodies for debugging purposes."""

    def __init__(self, app) -> None:  # type: ignore[override]
        super().__init__(app)
        self.logger = logging.getLogger("app.request")

    async def dispatch(self, request: Request, call_next: Callable) -> Response:
        if request.url.path in LOGGING_SKIP_PATHS:
            return await call_next(request)

        request_body = await request.body()
        request_preview = _format_body_preview(request_body)

        response = await call_next(request)

        response_body = b""
        async for chunk in response.body_iterator:  # type: ignore[attr-defined]
            if isinstance(chunk, (bytes, bytearray, memoryview)):
                response_body += bytes(chunk)
            elif isinstance(chunk, str):
                response_body += chunk.encode("utf-8")
            else:
                response_body += str(chunk).encode("utf-8")

        response_preview = _format_body_preview(response_body)

        self.logger.info(
            "HTTP %s %s | status=%s | request_body=%s | response_body=%s",
            request.method,
            request.url.path,
            response.status_code,
            request_preview,
            response_preview,
        )

        new_response = Response(
            content=response_body,
            status_code=response.status_code,
            media_type=response.media_type,
            background=response.background,
        )
        new_response.raw_headers = list(response.raw_headers)
        return new_response
