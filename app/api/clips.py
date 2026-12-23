"""Clip retrieval and download endpoints."""

from __future__ import annotations

from pathlib import Path

from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import FileResponse

from app.config import get_settings
from app.core import db
from app.core.errors import NotFound
from app.core.security import require_api_token, safe_join
from app.models.schemas import ClipResponse

router = APIRouter(prefix="/clips", tags=["clips"], dependencies=[Depends(require_api_token)])


def _load_clip(clip_id: str) -> dict:
    clip = db.get_clip(clip_id)
    if clip is None:
        raise NotFound(f"clip {clip_id} not found")
    return clip


def _clip_file(clip: dict, key: str) -> Path:
    raw = clip.get(key)
    if not raw:
        raise NotFound(f"clip has no {key}")
    path = Path(raw).resolve()
    root = get_settings().storage_root.resolve()
    if not path.is_relative_to(root):
        raise HTTPException(status_code=400, detail="invalid clip path")
    if not path.is_file():
        raise NotFound(f"{key} file is missing on disk")
    return path


@router.get("/{clip_id}", response_model=ClipResponse)
def get_clip(clip_id: str) -> ClipResponse:
    clip = _load_clip(clip_id)
    payload = {k: v for k, v in clip.items() if k in ClipResponse.model_fields}
    return ClipResponse(**payload)


@router.get("/{clip_id}/download")
def download_clip(clip_id: str) -> FileResponse:
    clip = _load_clip(clip_id)
    path = _clip_file(clip, "file_path")
    filename = f"{clip.get('title') or clip_id}.mp4".replace("/", "-")
    return FileResponse(path, media_type="video/mp4", filename=filename)


@router.get("/{clip_id}/subtitle")
def download_subtitle(clip_id: str) -> FileResponse:
    clip = _load_clip(clip_id)
    path = _clip_file(clip, "subtitle_path")
    return FileResponse(path, media_type="text/plain", filename=f"{clip_id}.ass")


@router.get("/{clip_id}/thumbnail")
def download_thumbnail(clip_id: str) -> FileResponse:
    clip = _load_clip(clip_id)
    path = _clip_file(clip, "thumbnail_path")
    return FileResponse(path, media_type="image/jpeg", filename=f"{clip_id}.jpg")


@router.delete("/{clip_id}")
def delete_clip(clip_id: str) -> dict:
    clip = _load_clip(clip_id)
    for key in ("file_path", "subtitle_path", "thumbnail_path"):
        raw = clip.get(key)
        if not raw:
            continue
        try:
            root = get_settings().storage_root
            path = safe_join(root, str(Path(raw).relative_to(root)))
        except ValueError:
            continue
        if path.is_file():
            path.unlink(missing_ok=True)
    db.update_clip(clip_id, status="deleted")
    return {"deleted": clip_id}
