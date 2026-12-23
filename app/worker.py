"""Background worker process.

Claims queued jobs from SQLite and runs the full pipeline.  Designed to run as
a separate process (systemd unit, docker container, or ``nohup``) so that the
API stays responsive while ffmpeg burns CPU.

Usage::

    python -m app.worker --once
    python -m app.worker --poll-interval 5
"""

from __future__ import annotations

import argparse
import os
import signal
import socket
import sys
import time
import traceback
from typing import Any

from app.config import get_settings
from app.core import db
from app.core.async_utils import run_sync
from app.core.errors import AppError, NotFound, QuotaExceeded, RateLimited
from app.core.logging import clear_job_context, configure_logging, get_logger, set_job_context
from app.services import pipeline
from app.services.llm import get_provider

log = get_logger(__name__)

_STOP = False
_MAX_ATTEMPTS = 3


def _handle_signal(signum: int, _frame: Any) -> None:
    global _STOP
    log.info("received signal %s - finishing current job then exiting", signum)
    _STOP = True


def _default_worker_id() -> str:
    return f"{socket.gethostname()}-{os.getpid()}"


def _transcript_summary(transcript: Any) -> dict[str, Any]:
    return {
        "language": transcript.language,
        "duration": transcript.duration,
        "cached": transcript.cached,
        "segments": [seg.model_dump() for seg in transcript.segments],
        "text": " ".join(seg.text for seg in transcript.segments).strip(),
    }


def process_job(job_id: str, *, settings: Any, provider: Any) -> dict:
    """Run one claimed job, recording progress, logs and the final status."""
    job = db.get_job(job_id)
    if job is None:
        raise NotFound(f"job {job_id} does not exist")
    set_job_context(job_id)
    db.update_job(job_id, status="running", stage="starting", progress=0.0)
    db.add_job_log(job_id, "info", "worker picked up job")

    def on_progress(stage: str, fraction: float) -> None:
        db.update_job(job_id, stage=stage, progress=round(max(0.0, min(1.0, fraction)), 4))

    def on_log(level: str, message: str) -> None:
        db.add_job_log(job_id, level, message)

    started = time.monotonic()
    try:
        result = pipeline.run_job(
            job,
            settings=settings,
            provider=provider,
            on_progress=on_progress,
            on_log=on_log,
        )
        pipeline.persist_clips(job_id, result.clips)
        db.update_job(
            job_id,
            status="completed",
            stage="done",
            progress=1.0,
            finished_at=db.utcnow(),
            error=None,
            result={
                "clip_count": len(result.clips),
                "elapsed_seconds": round(result.elapsed_seconds, 2),
                "transcript": _transcript_summary(result.transcript),
                "media": {
                    "duration": result.media.duration,
                    "width": result.media.width,
                    "height": result.media.height,
                },
            },
        )
        db.add_job_log(job_id, "info", f"completed with {len(result.clips)} clips")
        log.info("job %s completed in %.1fs", job_id, time.monotonic() - started)
    except QuotaExceeded as exc:
        # Not a failure: the job can be resumed once the budget resets.
        db.update_job(
            job_id,
            status="paused",
            stage="quota",
            error=str(exc),
            finished_at=db.utcnow(),
        )
        db.add_job_log(job_id, "warning", f"paused: {exc}")
        log.warning("job %s paused on quota: %s", job_id, exc)
    except RateLimited as exc:
        # Transient upstream throttling: put the job back in the queue.
        attempts = int(job.get("attempts") or 0)
        if attempts >= _MAX_ATTEMPTS:
            db.update_job(
                job_id,
                status="failed",
                stage="error",
                error=f"rate limited {attempts} times: {exc}",
                finished_at=db.utcnow(),
            )
            db.add_job_log(job_id, "error", f"giving up after {attempts} attempts: {exc}")
            log.error("job %s failed after %s rate-limited attempts", job_id, attempts)
        else:
            db.update_job(job_id, status="queued", stage="queued", worker_id=None)
            db.add_job_log(job_id, "warning", f"rate limited, requeued (attempt {attempts})")
            log.warning("job %s rate limited, requeued (attempt %s)", job_id, attempts)
    except AppError as exc:
        db.update_job(
            job_id,
            status="failed",
            stage="error",
            error=str(exc),
            finished_at=db.utcnow(),
        )
        db.add_job_log(job_id, "error", str(exc))
        log.error("job %s failed: %s", job_id, exc)
    except Exception as exc:  # noqa: BLE001 - last-resort guard for the worker loop
        detail = f"{type(exc).__name__}: {exc}"
        db.update_job(
            job_id,
            status="failed",
            stage="error",
            error=detail,
            finished_at=db.utcnow(),
        )
        db.add_job_log(job_id, "error", detail)
        log.error("job %s crashed:\n%s", job_id, traceback.format_exc())
    finally:
        clear_job_context()
    return db.get_job(job_id)


def run(*, once: bool = False, poll_interval: float = 5.0, worker_id: str | None = None) -> int:
    settings = get_settings()
    configure_logging(settings.log_level)
    db.init_db()
    worker_id = worker_id or _default_worker_id()
    provider = get_provider(settings)
    log.info("worker %s started (poll=%.1fs)", worker_id, poll_interval)

    processed = 0
    try:
        while not _STOP:
            job = db.claim_next_job(worker_id)
            if job is None:
                if once:
                    break
                time.sleep(poll_interval)
                continue
            process_job(job["id"], settings=settings, provider=provider)
            processed += 1
            if once:
                break
    finally:
        try:
            run_sync(provider.aclose())
        except Exception:  # noqa: BLE001
            log.warning("failed to close AI provider cleanly", exc_info=True)
        log.info("worker %s stopped after %d job(s)", worker_id, processed)
    return processed


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="vblog background worker")
    parser.add_argument("--once", action="store_true", help="process at most one job and exit")
    parser.add_argument("--poll-interval", type=float, default=5.0, help="seconds between polls")
    parser.add_argument("--worker-id", default=None, help="override the worker identifier")
    args = parser.parse_args(argv)

    signal.signal(signal.SIGINT, _handle_signal)
    signal.signal(signal.SIGTERM, _handle_signal)
    run(once=args.once, poll_interval=args.poll_interval, worker_id=args.worker_id)
    return 0


if __name__ == "__main__":
    sys.exit(main())
