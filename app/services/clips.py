"""Clip assembly: subtitles + render + metadata sidecar."""

from __future__ import annotations

import json
import re
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

from app.config import Settings, get_settings
from app.core.logging import get_logger
from app.models.schemas import ClipMetadata, ClipSuggestion, TranscriptResult
from app.services import subtitles
from app.services.effective import EffectiveConfig, effective_config
from app.services.ffmpeg_runner import MediaInfo, probe
from app.services.render import RenderRequest, render

log = get_logger(__name__)

_SLUG = re.compile(r"[^a-z0-9]+")


def slugify(text: str, *, max_length: int = 48) -> str:
    slug = _SLUG.sub("-", text.lower()).strip("-")
    return (slug[:max_length].rstrip("-")) or "clip"


@dataclass
class RenderedClip:
    """A finished clip plus everything the API needs to describe it."""

    index: int
    start: float
    end: float
    path: Path
    metadata: ClipMetadata
    duration: float
    width: int
    height: int
    size_bytes: int
    subtitle_path: Path | None = None
    topic: str | None = None
    reason: str | None = None
    hook: str | None = None
    transcript: str | None = None
    extra: dict = field(default_factory=dict)

    def sidecar(self) -> dict:
        return {
            "index": self.index,
            "start": round(self.start, 3),
            "end": round(self.end, 3),
            "duration": round(self.duration, 3),
            "width": self.width,
            "height": self.height,
            "size_bytes": self.size_bytes,
            "file": self.path.name,
            "subtitle": self.subtitle_path.name if self.subtitle_path else None,
            "topic": self.topic,
            "reason": self.reason,
            "hook": self.hook,
            "transcript": self.transcript,
            "metadata": self.metadata.model_dump(),
        }


def build_clip_metadata(
    plan: ClipSuggestion,
    *,
    provider=None,
    settings: Settings | None = None,
    job_id: str | None = None,
) -> ClipMetadata:
    """Generate upload metadata, falling back to the analysis output."""
    from app.services import metadata as metadata_service

    if provider is not None:
        try:
            return metadata_service.generate_metadata_sync(
                plan, provider=provider, settings=settings, job_id=job_id
            )
        except Exception as exc:  # noqa: BLE001 - metadata is best-effort
            log.warning("metadata generation failed, using fallback", extra={"error": str(exc)})
    return metadata_service.fallback_metadata(plan)


def render_plan(
    plan: ClipSuggestion,
    *,
    source: Path,
    media: MediaInfo,
    transcript: TranscriptResult,
    out_dir: Path,
    index: int,
    settings: Settings | None = None,
    cfg: EffectiveConfig | None = None,
    provider=None,
    job_id: str | None = None,
    on_progress: Callable[[float], None] | None = None,
) -> RenderedClip:
    """Render one planned clip into ``out_dir``."""
    settings = settings or get_settings()
    cfg = cfg or effective_config(None, settings)
    out_dir.mkdir(parents=True, exist_ok=True)

    start = max(0.0, float(plan.start_time))
    end = min(media.duration, float(plan.end_time))
    if end - start < 1.0:
        raise ValueError(f"clip {index} is too short to render ({end - start:.2f}s)")

    clip_segments = subtitles.segments_in_window(transcript.segments, start, end)

    subtitle_path: Path | None = None
    if cfg.subtitles is not None:
        subtitle_path = out_dir / f"clip_{index:02d}.ass"
        subtitles.write_ass(
            subtitle_path,
            clip_segments,
            start,
            end,
            width=cfg.width,
            height=cfg.height,
            style=cfg.subtitles,
        )

    metadata = build_clip_metadata(plan, provider=provider, settings=settings, job_id=job_id)
    output = out_dir / f"clip_{index:02d}_{slugify(metadata.title)}.mp4"

    req = RenderRequest(
        source=source,
        output=output,
        start=start,
        end=end,
        media=media,
        width=cfg.width,
        height=cfg.height,
        fps=settings.video.fps,
        preset=cfg.preset,
        crf=cfg.crf,
        video_codec=settings.video.video_codec,
        audio_codec=settings.video.audio_codec,
        audio_bitrate=settings.video.audio_bitrate,
        audio_sample_rate=settings.video.audio_sample_rate,
        framing_mode=cfg.framing_mode,
        speaker_aware=cfg.speaker_aware,
        subtitle_path=subtitle_path,
    )
    render(req, settings=settings, on_progress=on_progress)

    info = probe(output, settings=settings)
    clip = RenderedClip(
        index=index,
        start=start,
        end=end,
        path=output,
        metadata=metadata,
        duration=info.duration,
        width=info.width,
        height=info.height,
        size_bytes=output.stat().st_size,
        subtitle_path=subtitle_path,
        topic=plan.topic,
        reason=plan.reason_for_selection,
        hook=plan.opening_hook,
        transcript=plan.transcript,
    )
    (out_dir / f"clip_{index:02d}.json").write_text(
        json.dumps(clip.sidecar(), indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return clip
