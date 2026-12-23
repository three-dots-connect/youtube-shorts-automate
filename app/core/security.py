"""Security helpers: token auth, filename sanitisation, path containment."""

from __future__ import annotations

import hmac
import re
import secrets
import unicodedata
from pathlib import Path

from fastapi import Header, HTTPException, Request, status

from app.config import Settings, get_settings
from app.core.errors import AuthFailure, Forbidden, ValidationFailure

_SAFE_CHARS = re.compile(r"[^A-Za-z0-9._-]+")
_ALLOWED_VIDEO_EXT = {".mp4", ".mov", ".mkv", ".webm", ".m4v", ".avi", ".mpg", ".mpeg", ".flv"}
_ALLOWED_AUDIO_EXT = {".mp3", ".wav", ".m4a", ".aac", ".flac", ".ogg", ".opus"}


def sanitize_filename(name: str, *, max_length: int = 120) -> str:
    """Return a filesystem-safe version of ``name``.

    Strips directory components, unicode tricks, control characters and
    leading dots so the result can never escape its parent directory.
    """
    if not name:
        return "file"
    # Normalise unicode and drop path separators / traversal
    name = unicodedata.normalize("NFKD", name)
    name = name.replace("\\", "/").split("/")[-1]
    name = name.replace("\x00", "")
    stem, dot, suffix = name.rpartition(".")
    if not dot:
        stem, suffix = name, ""
    stem = _SAFE_CHARS.sub("_", stem).strip("._-") or "file"
    suffix = _SAFE_CHARS.sub("", suffix).lower()[:10]
    result = f"{stem[:max_length]}{'.' + suffix if suffix else ''}"
    return result


def safe_join(base: Path, *parts: str) -> Path:
    """Join ``parts`` onto ``base`` and guarantee the result stays inside it."""
    base_resolved = base.resolve()
    candidate = base_resolved.joinpath(*[p for p in parts if p]).resolve()
    if candidate != base_resolved and base_resolved not in candidate.parents:
        raise ValidationFailure("Invalid path: attempted directory traversal")
    return candidate


def validate_extension(filename: str, *, kind: str = "video") -> str:
    """Validate a file extension and return it (lower-case, with dot)."""
    suffix = Path(filename).suffix.lower()
    allowed = _ALLOWED_VIDEO_EXT if kind == "video" else _ALLOWED_AUDIO_EXT
    if suffix not in allowed:
        raise ValidationFailure(
            f"Unsupported {kind} format '{suffix or 'none'}'. Allowed: {sorted(allowed)}"
        )
    return suffix


def new_token(nbytes: int = 32) -> str:
    return secrets.token_urlsafe(nbytes)


def constant_time_equals(a: str | None, b: str | None) -> bool:
    if not a or not b:
        return False
    return hmac.compare_digest(a.encode(), b.encode())


def _extract_token(authorization: str | None, x_api_token: str | None) -> str | None:
    if x_api_token:
        return x_api_token.strip()
    if authorization:
        parts = authorization.split(None, 1)
        if len(parts) == 2 and parts[0].lower() == "bearer":
            return parts[1].strip()
        return authorization.strip()
    return None


def check_token(
    expected: str | None,
    provided: str | None,
    *,
    settings: Settings | None = None,
    scope: str = "api",
) -> None:
    """Validate a shared-secret token.

    When no token is configured the request is allowed only if the app is
    running locally and anonymous local access is enabled.
    """
    settings = settings or get_settings()
    if not expected:
        if settings.is_local and settings.allow_anonymous_local:
            return
        raise Forbidden(
            f"No {scope} token configured on the server; refusing the request. "
            f"Set the corresponding *_TOKEN environment variable."
        )
    if not constant_time_equals(expected, provided):
        raise AuthFailure(f"Invalid {scope} token")


def require_api_token(
    authorization: str | None = Header(default=None),
    x_api_token: str | None = Header(default=None, alias="X-API-Token"),
) -> None:
    """FastAPI dependency protecting general API endpoints."""
    settings = get_settings()
    check_token(settings.api_token, _extract_token(authorization, x_api_token), settings=settings)


def require_worker_token(
    authorization: str | None = Header(default=None),
    x_worker_token: str | None = Header(default=None, alias="X-Worker-Token"),
) -> None:
    """FastAPI dependency protecting worker-only endpoints."""
    settings = get_settings()
    check_token(
        settings.worker_token,
        _extract_token(authorization, x_worker_token),
        settings=settings,
        scope="worker",
    )


def require_cron_token(
    authorization: str | None = Header(default=None),
    x_cron_token: str | None = Header(default=None, alias="X-Cron-Token"),
) -> None:
    """FastAPI dependency protecting scheduled-automation endpoints."""
    settings = get_settings()
    check_token(
        settings.cron_token,
        _extract_token(authorization, x_cron_token),
        settings=settings,
        scope="cron",
    )


def client_ip(request: Request) -> str:
    forwarded = request.headers.get("x-forwarded-for")
    if forwarded:
        return forwarded.split(",")[0].strip()
    return request.client.host if request.client else "unknown"


def http_error(exc: Exception) -> HTTPException:
    """Convert an :class:`AppError` into an ``HTTPException``."""
    from app.core.errors import AppError

    if isinstance(exc, AppError):
        return HTTPException(status_code=exc.http_status, detail=exc.to_dict())
    return HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail=str(exc))
