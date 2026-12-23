"""Video acquisition: validated uploads and authorised URL downloads.

Policy: this module only downloads media the user is entitled to process.  It
does not bypass DRM, paywalls, geo-restrictions or any other platform control,
and it surfaces a clear, actionable error when a source cannot be accessed.
"""

from __future__ import annotations

import asyncio
import re
import shutil
import uuid
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from app.config import Settings, get_settings
from app.core.errors import ProcessingFailure, SourceUnavailable, ValidationFailure
from app.core.logging import get_logger
from app.core.security import safe_join, sanitize_filename, validate_extension
from app.services.ffmpeg_runner import MediaInfo, probe

log = get_logger(__name__)

_ALLOWED_SCHEMES = {"http", "https"}
_UPLOAD_CHUNK = 1024 * 1024


def validate_url(url: str) -> str:
    """Validate an http(s) URL and return it normalised."""
    url = (url or "").strip()
    if not url:
        raise ValidationFailure("A video URL is required")
    parsed = urlparse(url)
    if parsed.scheme.lower() not in _ALLOWED_SCHEMES:
        raise ValidationFailure("Only http(s) URLs are supported")
    if not parsed.netloc:
        raise ValidationFailure("The URL is missing a host")
    if len(url) > 2048:
        raise ValidationFailure("The URL is too long")
    return url


def validate_media_file(path: Path, settings: Settings | None = None) -> MediaInfo:
    """Probe a media file and enforce duration/stream requirements."""
    settings = settings or get_settings()
    info = probe(path, settings=settings)
    if not info.has_video:
        raise ValidationFailure("The file contains no video stream")
    if info.duration <= 0:
        raise ValidationFailure("Could not determine the video duration")
    if info.duration > settings.max_video_duration_seconds:
        raise ValidationFailure(
            f"Video is {info.duration / 60:.0f} minutes long; the limit is "
            f"{settings.max_video_duration_seconds / 60:.0f} minutes."
        )
    return info


async def save_upload(
    upload,  # noqa: ANN001 - fastapi.UploadFile
    dest_dir: Path,
    *,
    settings: Settings | None = None,
) -> Path:
    """Stream an uploaded file to disk with size and type validation."""
    settings = settings or get_settings()
    dest_dir = Path(dest_dir)
    dest_dir.mkdir(parents=True, exist_ok=True)

    original = getattr(upload, "filename", "") or "upload.mp4"
    validate_extension(original, kind="video")
    safe_name = sanitize_filename(original)
    stem = Path(safe_name).stem
    suffix = Path(safe_name).suffix or ".mp4"
    target = safe_join(dest_dir, f"{stem}_{uuid.uuid4().hex[:8]}{suffix}")

    max_bytes = settings.max_upload_mb * 1024 * 1024
    written = 0
    try:
        with target.open("wb") as handle:
            while True:
                chunk = await upload.read(_UPLOAD_CHUNK)
                if not chunk:
                    break
                written += len(chunk)
                if written > max_bytes:
                    raise ValidationFailure(f"Upload exceeds the {settings.max_upload_mb} MB limit")
                handle.write(chunk)
    except Exception:
        target.unlink(missing_ok=True)
        raise
    finally:
        close = getattr(upload, "close", None)
        if close is not None:
            await close()

    if written == 0:
        target.unlink(missing_ok=True)
        raise ValidationFailure("The uploaded file is empty")

    log.info("saved upload %s (%.1f MB)", target.name, written / 1024 / 1024)
    return target


def _yt_dlp_options(settings: Settings, dest_dir: Path) -> dict[str, Any]:
    height = settings.yt_dlp_max_height
    options: dict[str, Any] = {
        "outtmpl": str(dest_dir / "%(title).80s_%(id)s.%(ext)s"),
        "format": (
            f"bv*[height<={height}][ext=mp4]+ba[ext=m4a]/"
            f"b[height<={height}]/bv*[height<={height}]+ba/b"
        ),
        "merge_output_format": "mp4",
        "noplaylist": True,
        "quiet": True,
        "no_warnings": True,
        "retries": 3,
        "fragment_retries": 3,
        "socket_timeout": 30,
        "restrictfilenames": True,
        "windowsfilenames": True,
        "overwrites": False,
        "noprogress": True,
    }
    # yt-dlp needs ffmpeg to merge separate video/audio streams. Point it at the
    # same binary the rest of the pipeline uses (bundled in bin/ by default).
    options["ffmpeg_location"] = str(Path(settings.ffmpeg).parent)
    # YouTube's web clients need a JS runtime to solve the nsig challenge. Without
    # one yt-dlp falls back to low-resolution formats and often gets HTTP 403.
    node = shutil.which("node")
    if node:
        options["js_runtimes"] = {"node": {"path": node}}
    if settings.yt_dlp_cookies_file:
        options["cookiefile"] = settings.yt_dlp_cookies_file
    return options


def _download_sync(url: str, dest_dir: Path, settings: Settings) -> Path:
    try:
        import yt_dlp  # imported lazily: optional dependency at runtime
    except ImportError as exc:  # pragma: no cover
        raise ProcessingFailure(
            "yt-dlp is not installed. Install it or upload the video file directly."
        ) from exc

    dest_dir.mkdir(parents=True, exist_ok=True)
    options = _yt_dlp_options(settings, dest_dir)
    try:
        with yt_dlp.YoutubeDL(options) as ydl:
            info = ydl.extract_info(url, download=True)
            if info is None:
                raise SourceUnavailable("The video could not be downloaded")
            if "entries" in info:
                entries = [e for e in info["entries"] if e]
                if not entries:
                    raise SourceUnavailable("No downloadable video found at that URL")
                info = entries[0]
            path = Path(ydl.prepare_filename(info))
    except SourceUnavailable:
        raise
    except Exception as exc:  # noqa: BLE001 - yt-dlp raises many error types
        raise _map_download_error(exc) from exc

    if not path.is_file():
        candidates = sorted(
            dest_dir.glob("*"),
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        )
        if not candidates:
            raise SourceUnavailable("Download finished but no media file was produced")
        path = candidates[0]
    return path


def _map_download_error(exc: Exception) -> SourceUnavailable:
    message = str(exc)
    lowered = message.lower()
    if any(token in lowered for token in ("private video", "login", "sign in", "members-only")):
        return SourceUnavailable(
            "This video is private or requires sign-in, so it cannot be processed. "
            "Please upload an authorised copy of the file instead.",
            details={"reason": "private_or_login_required"},
        )
    if any(token in lowered for token in ("drm", "protected")):
        return SourceUnavailable(
            "This video is DRM-protected. Protected content cannot be processed; "
            "please upload a file you own or are licensed to use.",
            details={"reason": "drm_protected"},
        )
    if "403" in lowered or "forbidden" in lowered:
        return SourceUnavailable(
            "YouTube refused the download (HTTP 403). This usually means the server's IP "
            "is being rate-limited or the video is age/region restricted. Retry later, "
            "set YT_DLP_COOKIES_FILE to a browser cookie export, or upload the file directly.",
            details={"reason": "forbidden"},
        )
    if any(token in lowered for token in ("not available in your country", "geo", "region")):
        return SourceUnavailable(
            "This video is not available in the server's region.",
            details={"reason": "geo_blocked"},
        )
    if any(token in lowered for token in ("age", "confirm your age")):
        return SourceUnavailable(
            "This video is age-restricted and cannot be downloaded automatically.",
            details={"reason": "age_restricted"},
        )
    if any(token in lowered for token in ("unsupported url", "no video formats")):
        return SourceUnavailable(
            "No downloadable video stream was found at that URL.",
            details={"reason": "unsupported_url"},
        )
    return SourceUnavailable(
        "The video could not be downloaded. It may be private, region-locked, or the URL "
        "may be invalid. You can upload an authorised video file instead.",
        details={"reason": "download_failed", "detail": message[:300]},
    )


async def download_video(
    url: str,
    dest_dir: Path,
    *,
    settings: Settings | None = None,
) -> Path:
    """Download a video from an authorised URL (runs yt-dlp off the event loop)."""
    settings = settings or get_settings()
    if not settings.yt_dlp_enabled:
        raise SourceUnavailable(
            "URL downloads are disabled on this deployment. Please upload a video file."
        )
    url = validate_url(url)
    log.info("downloading video from %s", _redact(url))
    path = await asyncio.to_thread(_download_sync, url, Path(dest_dir), settings)
    log.info("downloaded %s (%.1f MB)", path.name, path.stat().st_size / 1024 / 1024)
    return path


def _redact(url: str) -> str:
    """Strip query strings/credentials before logging a URL."""
    parsed = urlparse(url)
    host = parsed.hostname or ""
    path = re.sub(r"[?#].*$", "", parsed.path)
    return f"{parsed.scheme}://{host}{path}"


def acquire_from_url(url: str, dest_dir: Path, *, settings: Settings | None = None) -> Path:
    """Synchronous wrapper used by the worker and the orchestrator."""
    settings = settings or get_settings()
    return asyncio.run(download_video(url, dest_dir, settings=settings))
