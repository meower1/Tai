"""Middleware utilities for structured request/response logging."""
from __future__ import annotations

import base64
import binascii
import hashlib
import json
import logging
import re
from typing import Any, Callable

from fastapi import Request
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.responses import Response

MAX_BODY_LOG_BYTES = 4096
LOGGING_SKIP_PATHS: set[str] = {"/health", "/docs", "/openapi.json", "/docs/oauth2-redirect"}

_BASE64_DATA_URL_PATTERN = re.compile(r"^data:(?P<mime>[^;]+);base64,(?P<data>.+)$", re.DOTALL)
_BASE64_BODY_PATTERN = re.compile(r"^[A-Za-z0-9+/\s]+={0,2}$")


def _decode_text_if_readable(raw: bytes) -> str | None:
    try:
        decoded_text = raw.decode("utf-8")
    except UnicodeDecodeError:
        return None

    control_chars = {chr(i) for i in range(32)} - {"\n", "\r", "\t"}
    if any(ch in control_chars for ch in decoded_text):
        return None

    return decoded_text


def _summarise_binary_payload(payload: bytes, *, mime: str | None = None) -> str:
    """Return a short stable summary for non-text binary payloads."""

    digest = hashlib.sha256(payload).hexdigest()[:12]
    size = len(payload)

    if mime:
        if mime.startswith("image/"):
            label = f"image:{mime.split('/', 1)[1]}"
        else:
            label = mime
    else:
        label = "binary"

    return f"<{label} len={size}B sha256={digest}>"


def _build_attachment_summary(
    *,
    label: str,
    base64_length: int,
    decoded_length: int | None = None,
    mime: str | None = None,
) -> str:
    payload: dict[str, Any] = {
        "label": label,
        "base64_len": base64_length,
    }

    if decoded_length is not None:
        payload["decoded_len"] = decoded_length

    if mime:
        payload["mime"] = mime

    return json.dumps(payload, ensure_ascii=False)


def _format_base64_string(value: str) -> tuple[str | None, str | None]:
    stripped_value = value.strip()
    data_url_match = _BASE64_DATA_URL_PATTERN.match(stripped_value)
    if data_url_match:
        data = data_url_match.group("data")
        stripped_data = re.sub(r"\s+", "", data)
        try:
            decoded = base64.b64decode(stripped_data, validate=True)
        except (binascii.Error, ValueError):
            return None, None

        decoded_text = _decode_text_if_readable(decoded)
        if decoded_text is not None:
            return decoded_text, None

        mime = data_url_match.group("mime")
        summary = _summarise_binary_payload(decoded, mime=mime)
        attachment = _build_attachment_summary(
            label="data_url",
            base64_length=len(stripped_value),
            decoded_length=len(decoded),
            mime=mime,
        )
        return summary, attachment

    if len(stripped_value) >= 128 and _BASE64_BODY_PATTERN.fullmatch(stripped_value):
        try:
            decoded_bytes = base64.b64decode(stripped_value, validate=True)
        except (binascii.Error, ValueError):
            return None, None

        decoded_text = _decode_text_if_readable(decoded_bytes)
        if decoded_text is not None:
            return decoded_text, None

        summary = _summarise_binary_payload(decoded_bytes)
        attachment = _build_attachment_summary(
            label="base64",
            base64_length=len(stripped_value),
            decoded_length=len(decoded_bytes),
        )

        return summary, attachment

    return None, None


def _sanitize_payload(value: Any, attachments: list[str]) -> Any:
    if isinstance(value, dict):
        return {key: _sanitize_payload(item, attachments) for key, item in value.items()}
    if isinstance(value, list):
        return [_sanitize_payload(item, attachments) for item in value]
    if isinstance(value, str):
        replacement, attachment = _format_base64_string(value)
        if attachment is not None:
            attachments.append(attachment)
        return replacement if replacement is not None else value
    return value


def _format_body_preview(body: bytes) -> tuple[str, list[str]]:
    if not body:
        return "<empty>", []

    try:
        parsed = json.loads(body)
        attachments: list[str] = []
        sanitised = _sanitize_payload(parsed, attachments)
        formatted = json.dumps(sanitised, ensure_ascii=False)
    except Exception:
        truncated = body[:MAX_BODY_LOG_BYTES]
        ellipsis = "..." if len(body) > MAX_BODY_LOG_BYTES else ""
        try:
            formatted = truncated.decode("utf-8", errors="replace")
        except Exception:  # pragma: no cover - defensive fallback
            formatted = repr(truncated)
        return f"{formatted}{ellipsis}", []

    if len(formatted) > MAX_BODY_LOG_BYTES:
        formatted = f"{formatted[:MAX_BODY_LOG_BYTES]}..."
    return formatted, attachments


class RequestResponseLoggerMiddleware(BaseHTTPMiddleware):
    """Capture and log request/response bodies for debugging purposes."""

    def __init__(self, app) -> None:  # type: ignore[override]
        super().__init__(app)
        self.logger = logging.getLogger("app.request")

    async def dispatch(self, request: Request, call_next: Callable) -> Response:
        if request.url.path in LOGGING_SKIP_PATHS:
            return await call_next(request)

        request_body = await request.body()
        request_preview, request_attachments = _format_body_preview(request_body)

        response = await call_next(request)

        response_body = b""
        async for chunk in response.body_iterator:  # type: ignore[attr-defined]
            if isinstance(chunk, (bytes, bytearray, memoryview)):
                response_body += bytes(chunk)
            elif isinstance(chunk, str):
                response_body += chunk.encode("utf-8")
            else:
                response_body += str(chunk).encode("utf-8")

        response_preview, response_attachments = _format_body_preview(response_body)

        self.logger.info(
            "HTTP %s %s | status=%s | request_body=%s | response_body=%s",
            request.method,
            request.url.path,
            response.status_code,
            request_preview,
            response_preview,
        )

        if request_attachments:
            for idx, attachment in enumerate(request_attachments, start=1):
                self.logger.info(
                    "HTTP %s %s | request_base64[%d]=%s",
                    request.method,
                    request.url.path,
                    idx,
                    attachment,
                )

        if response_attachments:
            for idx, attachment in enumerate(response_attachments, start=1):
                self.logger.info(
                    "HTTP %s %s | response_base64[%d]=%s",
                    request.method,
                    request.url.path,
                    idx,
                    attachment,
                )

        new_response = Response(
            content=response_body,
            status_code=response.status_code,
            media_type=response.media_type,
            background=response.background,
        )
        new_response.raw_headers = list(response.raw_headers)
        return new_response
