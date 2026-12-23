"""Health and readiness endpoints."""

from __future__ import annotations

import os
import shutil
from pathlib import Path

from fastapi import APIRouter

from app.config import get_settings
from app.core import db
from app.core.logging import get_logger
from app.models.schemas import HealthResponse

log = get_logger(__name__)
router = APIRouter(tags=["system"])


def _binary_ok(path_getter) -> bool:  # noqa: ANN001
    try:
        return Path(path_getter).is_file()
    except FileNotFoundError:
        return False


@router.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    """Liveness/readiness probe with dependency diagnostics."""
    settings = get_settings()
    ffmpeg_ok = _binary_ok(settings.ffmpeg)
    ffprobe_ok = _binary_ok(settings.ffprobe)

    db_ok = True
    try:
        with db.connect() as conn:
            conn.execute("SELECT 1").fetchone()
    except Exception as exc:  # noqa: BLE001 - health probe must never raise
        db_ok = False
        log.error("database health check failed: %s", exc)

    storage_ok = True
    try:
        settings.ensure_dirs()
        probe = settings.temp_dir / ".write_probe"
        probe.write_text("ok", encoding="utf-8")
        probe.unlink(missing_ok=True)
    except OSError as exc:
        storage_ok = False
        log.error("storage health check failed: %s", exc)

    details = {
        "ffmpeg_path": settings.ffmpeg_bin or "auto",
        "disk_free_gb": round(shutil.disk_usage(settings.storage_root).free / 1e9, 1)
        if storage_ok
        else None,
        "cpu_count": os.cpu_count(),
        "mock_ai": not settings.groq_configured and settings.allow_mock_ai,
    }
    healthy = ffmpeg_ok and ffprobe_ok and db_ok and storage_ok
    return HealthResponse(
        status="ok" if healthy else "degraded",
        version=settings.app_version,
        environment=settings.app_env,
        ffmpeg=ffmpeg_ok,
        ffprobe=ffprobe_ok,
        groq_configured=settings.groq_configured,
        database=db_ok,
        storage_writable=storage_ok,
        details=details,
    )
