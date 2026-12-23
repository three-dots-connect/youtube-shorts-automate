"""Job submission, inspection and clip download endpoints."""

from __future__ import annotations

import hashlib
import shutil
import uuid
from pathlib import Path
from typing import Annotated, Any

from fastapi import APIRouter, Depends, File, Form, Query, Response, UploadFile
from fastapi.responses import FileResponse
from pydantic import ValidationError as PydanticValidationError

from app.config import get_settings
from app.core import db
from app.core.errors import Conflict, NotFound, ValidationFailure
from app.core.logging import get_logger
from app.core.security import require_api_token, sanitize_filename, validate_extension
from app.models.schemas import (
    ClipResponse,
    CreateJobRequest,
    JobListResponse,
    JobMode,
    JobResponse,
    JobSettings,
    JobStatus,
    PromptJobRequest,
    TranscriptResponse,
)

router = APIRouter(prefix="/jobs", tags=["jobs"], dependencies=[Depends(require_api_token)])
log = get_logger(__name__)

_UPLOAD_CHUNK = 1024 * 1024


# --------------------------------------------------------------------------- helpers
def _clip_response(clip: dict[str, Any]) -> ClipResponse:
    data = dict(clip)
    data["hashtags"] = data.get("hashtags") or []
    data["download_url"] = f"/api/clips/{clip['id']}/download"
    if clip.get("subtitle_path"):
        data["subtitle_url"] = f"/api/clips/{clip['id']}/subtitle"
    if clip.get("thumbnail_path"):
        data["thumbnail_url"] = f"/api/clips/{clip['id']}/thumbnail"
    return ClipResponse(**data)


def _job_response(job: dict[str, Any], *, with_clips: bool = True) -> JobResponse:
    data = dict(job)
    data.pop("source_path", None)
    data.pop("worker_id", None)
    data.pop("dedupe_key", None)
    data.pop("result", None)
    clips = db.list_clips(job["id"]) if with_clips else []
    data["clips"] = [_clip_response(c) for c in clips]
    data["clip_count"] = len(clips) if with_clips else db.count_clips(job["id"])
    data["attempts"] = int(job.get("attempts") or 0)
    return JobResponse(**data)


def _dedupe_key(*parts: str) -> str:
    return hashlib.sha256("|".join(parts).encode()).hexdigest()


def _settings_payload(settings: JobSettings) -> dict[str, Any]:
    return settings.model_dump(mode="json")


def _format_validation_error(exc: PydanticValidationError) -> str:
    parts = []
    for error in exc.errors():
        field = ".".join(str(item) for item in error.get("loc", ()))
        if error.get("type") == "extra_forbidden":
            parts.append(f"unknown setting '{field}'")
        else:
            parts.append(f"{field}: {error.get('msg', 'invalid value')}")
    return "; ".join(parts) or "invalid job settings"


def _reject_duplicate(dedupe_key: str) -> None:
    existing = db.find_active_job(dedupe_key)
    if existing:
        raise Conflict(
            f"An identical job is already {existing['status']} (id={existing['id']}). "
            "Wait for it to finish or delete it first."
        )


async def _save_upload(upload: UploadFile, dest: Path, *, max_bytes: int) -> tuple[int, str]:
    """Stream an upload to disk, returning (size, sha256)."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256()
    size = 0
    with dest.open("wb") as fh:
        while chunk := await upload.read(_UPLOAD_CHUNK):
            size += len(chunk)
            if size > max_bytes:
                fh.close()
                dest.unlink(missing_ok=True)
                raise ValidationFailure(
                    f"File exceeds the {max_bytes // (1024 * 1024)} MB upload limit"
                )
            digest.update(chunk)
            fh.write(chunk)
    if size == 0:
        dest.unlink(missing_ok=True)
        raise ValidationFailure("Uploaded file is empty")
    return size, digest.hexdigest()


# --------------------------------------------------------------------------- create
@router.post("/upload", response_model=JobResponse, status_code=201)
async def create_job_from_upload(
    file: Annotated[UploadFile, File(description="Source video file")],
    mode: Annotated[JobMode, Form()] = "auto",
    instruction: Annotated[str | None, Form()] = None,
    count: Annotated[int | None, Form()] = None,
    min_duration: Annotated[float | None, Form()] = None,
    max_duration: Annotated[float | None, Form()] = None,
    aspect_ratio: Annotated[str | None, Form()] = None,
    subtitles: Annotated[bool | None, Form()] = None,
    framing_mode: Annotated[str | None, Form()] = None,
    language: Annotated[str | None, Form()] = None,
) -> JobResponse:
    settings = get_settings()
    filename = sanitize_filename(file.filename or "upload.mp4")
    validate_extension(filename)

    if mode == "instruction" and not (instruction or "").strip():
        raise ValidationFailure("instruction is required when mode='instruction'")

    job_id = uuid.uuid4().hex[:16]
    dest = settings.uploads_dir / job_id / filename
    size, digest = await _save_upload(file, dest, max_bytes=settings.max_upload_mb * 1024 * 1024)

    key = _dedupe_key("upload", digest)
    _reject_duplicate(key)

    overrides: dict[str, Any] = {}
    if count is not None:
        overrides["count"] = count
    if min_duration is not None:
        overrides["min_duration"] = min_duration
    if max_duration is not None:
        overrides["max_duration"] = max_duration
    if aspect_ratio is not None:
        overrides["aspect_ratio"] = aspect_ratio
    if subtitles is not None:
        overrides["subtitles"] = {"enabled": subtitles}
    if framing_mode is not None:
        overrides["video"] = {"framing_mode": framing_mode}
    if language is not None:
        overrides["language"] = language
    try:
        job_settings = JobSettings(**overrides)
    except PydanticValidationError as exc:
        raise ValidationFailure(_format_validation_error(exc)) from exc

    job = db.create_job(
        job_id=job_id,
        mode=mode,
        source_type="upload",
        source_path=str(dest),
        instruction=(instruction or None),
        settings=_settings_payload(job_settings),
        dedupe_key=key,
    )
    db.add_job_log(job_id, "info", f"Uploaded {filename} ({size / 1e6:.1f} MB)")
    log.info("job.created", extra={"job_id": job_id, "source": "upload", "size": size})
    return _job_response(job)


@router.post("/url", response_model=JobResponse, status_code=201)
async def create_job_from_url(payload: CreateJobRequest) -> JobResponse:
    settings = get_settings()
    if not settings.yt_dlp_enabled:
        raise ValidationFailure("URL sources are disabled (ALLOW_URL_SOURCES=false)")
    if not payload.confirm_rights:
        raise ValidationFailure(
            "confirm_rights must be true: only submit videos you own or are authorised to process"
        )
    url = payload.url.strip()
    if not url.lower().startswith(("http://", "https://")):
        raise ValidationFailure("Only http(s) URLs are supported")

    key = _dedupe_key("url", url, payload.instruction or "")
    _reject_duplicate(key)

    job_id = uuid.uuid4().hex[:16]
    job = db.create_job(
        job_id=job_id,
        mode=payload.mode,
        source_type="url",
        source_url=url,
        instruction=payload.instruction,
        settings=_settings_payload(payload.settings),
        dedupe_key=key,
    )
    db.add_job_log(job_id, "info", f"Queued download from {url}")
    log.info("job.created", extra={"job_id": job_id, "source": "url"})
    return _job_response(job)


@router.post("/prompt", response_model=JobResponse, status_code=201)
async def create_job_from_prompt(payload: PromptJobRequest) -> JobResponse:
    """Generate a short vertical clip from a written situation (no source video)."""
    situation = payload.situation.strip()
    if len(situation) < 10:
        raise ValidationFailure("situation must be at least 10 characters")
    if len(situation) > 2000:
        raise ValidationFailure("situation must be at most 2000 characters")

    key = _dedupe_key("prompt", situation, "")
    _reject_duplicate(key)

    job_id = uuid.uuid4().hex[:16]
    job = db.create_job(
        job_id=job_id,
        mode="auto",
        source_type="prompt",
        instruction=situation,
        settings=_settings_payload(payload.settings),
        dedupe_key=key,
    )
    db.add_job_log(job_id, "info", "Queued generated clip from prompt")
    log.info("job.created", extra={"job_id": job_id, "source": "prompt"})
    return _job_response(job)


# --------------------------------------------------------------------------- read
@router.get("", response_model=JobListResponse)
async def list_jobs(
    limit: Annotated[int, Query(ge=1, le=200)] = 50,
    status: Annotated[JobStatus | None, Query()] = None,
) -> JobListResponse:
    jobs = db.list_jobs(limit=limit, status=status)
    return JobListResponse(total=len(jobs), jobs=[_job_response(j, with_clips=False) for j in jobs])


@router.get("/{job_id}", response_model=JobResponse)
async def get_job(job_id: str) -> JobResponse:
    job = db.get_job(job_id)
    if not job:
        raise NotFound(f"Job {job_id} not found")
    return _job_response(job)


@router.get("/{job_id}/logs")
async def get_job_logs(
    job_id: str, limit: Annotated[int, Query(ge=1, le=1000)] = 200
) -> dict[str, Any]:
    if not db.get_job(job_id):
        raise NotFound(f"Job {job_id} not found")
    return {"job_id": job_id, "logs": db.list_job_logs(job_id, limit=limit)}


@router.get("/{job_id}/transcript", response_model=TranscriptResponse)
async def get_job_transcript(job_id: str) -> TranscriptResponse:
    job = db.get_job(job_id)
    if not job:
        raise NotFound(f"Job {job_id} not found")
    result = job.get("result") or {}
    transcript = result.get("transcript")
    if not transcript:
        raise NotFound("Transcript not available yet")
    return TranscriptResponse(job_id=job_id, **transcript)


@router.get("/{job_id}/clips", response_model=list[ClipResponse])
async def list_job_clips(job_id: str) -> list[ClipResponse]:
    if not db.get_job(job_id):
        raise NotFound(f"Job {job_id} not found")
    return [_clip_response(c) for c in db.list_clips(job_id)]


@router.delete("/{job_id}", status_code=204)
async def delete_job(job_id: str) -> Response:
    job = db.get_job(job_id)
    if not job:
        raise NotFound(f"Job {job_id} not found")
    if job["status"] in {"claimed", "running"}:
        raise Conflict("Cannot delete a job that is currently being processed")
    settings = get_settings()
    for path in (settings.jobs_dir / job_id, settings.uploads_dir / job_id):
        shutil.rmtree(path, ignore_errors=True)
    db.delete_job(job_id)
    log.info("job.deleted", extra={"job_id": job_id})
    return Response(status_code=204)


# --------------------------------------------------------------------------- clips
def _clip_or_404(clip_id: str) -> dict[str, Any]:
    clip = db.get_clip(clip_id)
    if not clip:
        raise NotFound(f"Clip {clip_id} not found")
    return clip


def _serve(clip: dict[str, Any], field: str, filename: str, media_type: str) -> FileResponse:
    raw = clip.get(field)
    if not raw:
        raise NotFound(f"Clip {clip['id']} has no {field.replace('_path', '')}")
    path = Path(raw)
    if not path.is_file():
        raise NotFound("File is no longer available on disk")
    return FileResponse(path, media_type=media_type, filename=filename)
