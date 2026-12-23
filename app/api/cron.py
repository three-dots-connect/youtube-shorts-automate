"""Cron / scheduled maintenance endpoints.

Designed to be called by an external scheduler (cron, systemd timer, GitHub
Actions) with a dedicated token.  All operations are idempotent and safe to
run repeatedly.
"""

from __future__ import annotations

import logging

from fastapi import APIRouter, Depends, Query

from app.config import get_settings
from app.core import db
from app.core.security import require_cron_token

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/cron", tags=["cron"])


@router.post("/run", dependencies=[Depends(require_cron_token)])
def run_maintenance(
    requeue_stale: bool = Query(default=True),
    purge: bool = Query(default=True),
) -> dict:
    """Requeue abandoned jobs and purge old finished jobs."""
    settings = get_settings()
    detail: list[str] = []

    requeued = 0
    if requeue_stale:
        requeued = db.requeue_stale_jobs(max_age_minutes=settings.job_stale_minutes)
        if requeued:
            detail.append(f"requeued {requeued} stale job(s)")

    purged = 0
    if purge:
        job_ids = db.purge_old_jobs(older_than_hours=settings.retention_hours)
        purged = len(job_ids)
        for job_id in job_ids:
            _remove_job_files(settings, job_id)
        if purged:
            detail.append(f"purged {purged} old job(s)")

    summary = "; ".join(detail) or "nothing to do"
    db.record_scheduled_run("maintenance", "ok", summary)
    logger.info("cron maintenance: %s", summary)
    return {"status": "ok", "requeued": requeued, "purged": purged, "detail": summary}


@router.get("/runs", dependencies=[Depends(require_cron_token)])
def list_runs(limit: int = Query(default=20, ge=1, le=200)) -> dict:
    return {"runs": db.list_scheduled_runs(limit=limit)}


def _remove_job_files(settings, job_id: str) -> None:
    import shutil

    job_dir = settings.clips_dir / job_id
    if job_dir.exists():
        shutil.rmtree(job_dir, ignore_errors=True)
    upload_dir = settings.uploads_dir / job_id
    if upload_dir.exists():
        shutil.rmtree(upload_dir, ignore_errors=True)
