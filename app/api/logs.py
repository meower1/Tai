from __future__ import annotations

from io import BytesIO
import zipfile

from fastapi import APIRouter, HTTPException
from fastapi.responses import FileResponse, StreamingResponse

from app.core.logging_config import get_log_directory

router = APIRouter(prefix="/logs", tags=["logs"])


@router.get("/")
async def list_logs() -> list[str]:
    log_dir = get_log_directory()
    return sorted(file.name for file in log_dir.glob("*.log"))


@router.get("/{log_name}")
async def download_log(log_name: str) -> FileResponse:
    log_dir = get_log_directory()
    safe_name = log_name.strip()
    if not safe_name:
        raise HTTPException(status_code=400, detail="Log name must be provided")

    resolved = (log_dir / safe_name).resolve()
    try:
        resolved.relative_to(log_dir)
    except ValueError as exc:  # pragma: no cover - defensive guard
        raise HTTPException(status_code=400, detail="Invalid log name") from exc

    if not resolved.exists() or not resolved.is_file():
        raise HTTPException(status_code=404, detail="Log file not found")

    return FileResponse(resolved, media_type="text/plain", filename=resolved.name)


@router.get("/archive")
async def download_all_logs() -> StreamingResponse:
    log_dir = get_log_directory()
    log_files = list(log_dir.glob("*.log"))
    if not log_files:
        raise HTTPException(status_code=404, detail="No log files available")

    buffer = BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
        for file_path in log_files:
            archive.write(file_path, arcname=file_path.name)

    buffer.seek(0)
    return StreamingResponse(
        buffer,
        media_type="application/zip",
        headers={"Content-Disposition": "attachment; filename=tai_logs.zip"},
    )
