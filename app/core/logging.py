"""Logging setup with per-job context propagation."""

from __future__ import annotations

import contextvars
import json
import logging
import sys
from typing import Any

_job_id: contextvars.ContextVar[str | None] = contextvars.ContextVar("job_id", default=None)
_stage: contextvars.ContextVar[str | None] = contextvars.ContextVar("stage", default=None)


def set_job_context(job_id: str | None, stage: str | None = None) -> None:
    """Attach a job id / pipeline stage to all log records in this context."""
    _job_id.set(job_id)
    _stage.set(stage)


def set_stage(stage: str | None) -> None:
    _stage.set(stage)


def clear_job_context() -> None:
    _job_id.set(None)
    _stage.set(None)


class ContextFilter(logging.Filter):
    """Inject job/stage context into every record."""

    def filter(self, record: logging.LogRecord) -> bool:  # noqa: A003
        record.job_id = _job_id.get() or "-"
        record.stage = _stage.get() or "-"
        return True


class JsonFormatter(logging.Formatter):
    """Minimal structured formatter (no external dependency)."""

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "ts": self.formatTime(record, "%Y-%m-%dT%H:%M:%S%z"),
            "level": record.levelname,
            "logger": record.name,
            "job_id": getattr(record, "job_id", "-"),
            "stage": getattr(record, "stage", "-"),
            "msg": record.getMessage(),
        }
        if record.exc_info:
            payload["exc"] = self.formatException(record.exc_info)
        return json.dumps(payload, ensure_ascii=False)


class TextFormatter(logging.Formatter):
    default_format = "%(asctime)s %(levelname)-7s [%(job_id)s/%(stage)s] %(name)s: %(message)s"

    def __init__(self) -> None:
        super().__init__(self.default_format, "%H:%M:%S")


def configure_logging(level: str = "INFO", json_logs: bool = False) -> None:
    """Configure the root logger once, idempotently."""
    root = logging.getLogger()
    for handler in list(root.handlers):
        root.removeHandler(handler)

    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(JsonFormatter() if json_logs else TextFormatter())
    handler.addFilter(ContextFilter())
    root.addHandler(handler)
    root.setLevel(level.upper())

    # Third-party noise control
    for noisy in ("httpx", "httpcore", "urllib3", "watchfiles"):
        logging.getLogger(noisy).setLevel(logging.WARNING)


def get_logger(name: str) -> logging.Logger:
    return logging.getLogger(name)
