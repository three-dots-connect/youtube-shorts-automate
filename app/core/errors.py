"""Typed application errors mapped to HTTP responses."""

from __future__ import annotations

from typing import Any


class AppError(Exception):
    """Base class for all expected application failures."""

    code = "app_error"
    http_status = 500

    def __init__(self, message: str, *, details: dict[str, Any] | None = None) -> None:
        super().__init__(message)
        self.message = message
        self.details = details or {}

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {"error": self.code, "message": self.message}
        if self.details:
            payload["details"] = self.details
        return payload


class ValidationFailure(AppError):
    code = "validation_error"
    http_status = 422


class NotFound(AppError):
    code = "not_found"
    http_status = 404


class AuthFailure(AppError):
    code = "unauthorized"
    http_status = 401


class Forbidden(AppError):
    code = "forbidden"
    http_status = 403


class Conflict(AppError):
    code = "conflict"
    http_status = 409


class QuotaExceeded(AppError):
    """Raised when a free-tier budget would be exceeded."""

    code = "quota_exceeded"
    http_status = 429


class RateLimited(AppError):
    code = "rate_limited"
    http_status = 429


class ProcessingFailure(AppError):
    code = "processing_failed"
    http_status = 500


class ExternalServiceError(AppError):
    code = "external_service_error"
    http_status = 502


class SourceUnavailable(AppError):
    """Video could not be acquired (private, geo-blocked, DRM, ...)."""

    code = "source_unavailable"
    http_status = 422
