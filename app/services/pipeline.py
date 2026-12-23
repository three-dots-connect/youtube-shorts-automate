"""End-to-end job pipeline: acquire -> transcribe -> analyse -> render -> persist."""

from __future__ import annotations

import shutil
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from app.config import Settings, get_settings
from app.core import db
from app.core.async_utils import run_sync
from app.core.errors import ProcessingFailure, ValidationFailure
from app.core.logging import get_logger
from app.models.schemas import ClipSuggestion, HighlightAnalysis, JobSettings, TranscriptResult
from app.services import acquisition, analysis, clips
from app.services.effective import effective_config
from app.services.ffmpeg_runner import MediaInfo, probe
from app.services.llm.base import LLMProvider
from app.services.transcription import transcribe_video

log = get_logger(__name__)

ProgressFn = Callable[[str, float], None]
LogFn = Callable[[str, str], None]

# Progress budget per stage (start, end) as fractions of the whole job.
STAGE_BUDGET: dict[str, tuple[float, float]] = {
    "acquire": (0.00, 0.04),
    "probe": (0.04, 0.06),
    "transcribe": (0.06, 0.45),
    "analyse": (0.45, 0.55),
    "render": (0.55, 0.98),
    "finalise": (0.98, 1.00),
}


@dataclass
class PipelineResult:
    job_id: str
    media: MediaInfo
    transcript: TranscriptResult
    clips: list[clips.RenderedClip]
    elapsed_seconds: float


def _stage(progress: ProgressFn | None, stage: str, fraction: float) -> None:
    if progress is None:
        return
    start, end = STAGE_BUDGET[stage]
    clamped = max(0.0, min(1.0, fraction))
    progress(stage, round(start + (end - start) * clamped, 4))


def _job_settings(job: dict) -> JobSettings:
    raw = job.get("settings_json") or job.get("settings") or {}
    if isinstance(raw, str):
        import json

        raw = json.loads(raw or "{}")
    return raw if isinstance(raw, JobSettings) else JobSettings.model_validate(raw)


def run_job(
    job: dict,
    *,
    settings: Settings | None = None,
    provider: LLMProvider | None = None,
    on_progress: ProgressFn | None = None,
    on_log: LogFn | None = None,
) -> PipelineResult:
    """Execute a single job end to end. Raises AppError subclasses on failure."""
    settings = settings or get_settings()
    started = time.monotonic()
    job_id = job["id"]

    def note(message: str, level: str = "info") -> None:
        log.info("job %s: %s", job_id, message)
        if on_log:
            on_log(level, message)

    if provider is None:
        from app.services.llm import get_provider

        provider = get_provider(settings)

    cfg = effective_config(_job_settings(job), settings)
    job_dir = settings.clips_dir / job_id
    job_dir.mkdir(parents=True, exist_ok=True)

    if job.get("source_type") == "prompt":
        from app.services.prompt_clip import run_prompt_job

        return run_prompt_job(
            job,
            settings=settings,
            provider=provider,
            on_progress=on_progress,
            on_log=on_log,
        )

    # ---------------------------------------------------------------- acquire
    _stage(on_progress, "acquire", 0.0)
    if job.get("source_type") == "url":
        note(f"downloading source from {job.get('source_url')}")
        source = run_sync(
            acquisition.download_video(job["source_url"], job_dir / "source", settings=settings)
        )
        db.update_job(job_id, source_path=str(source))
    else:
        source = Path(job["source_path"])
        if not source.exists():
            raise ProcessingFailure("Source video is missing from storage.")
    _stage(on_progress, "acquire", 1.0)

    # ------------------------------------------------------------------ probe
    _stage(on_progress, "probe", 0.0)
    media = probe(source, settings=settings)
    if not media.has_video:
        raise ValidationFailure("The uploaded file has no video stream.")
    if media.duration <= 0:
        raise ValidationFailure("The video has no measurable duration.")
    if media.duration > settings.max_video_duration_seconds:
        raise ValidationFailure(
            f"Video is {media.duration / 60:.0f} minutes long; the limit is "
            f"{settings.max_video_duration_seconds / 60:.0f} minutes."
        )
    note(f"source: {media.width}x{media.height}, {media.duration:.1f}s")
    _stage(on_progress, "probe", 1.0)

    # ------------------------------------------------------------ transcribe
    _stage(on_progress, "transcribe", 0.0)
    if not media.has_audio:
        raise ValidationFailure("The video has no audio track, so it cannot be transcribed.")
    transcript = transcribe_video(
        source,
        provider=provider,
        settings=settings,
        job_id=job_id,
        on_progress=lambda f: _stage(on_progress, "transcribe", f),
    )
    if not transcript.segments:
        raise ProcessingFailure("Transcription produced no speech segments.")
    note(f"transcript ready ({len(transcript.segments)} segments, cached={transcript.cached})")
    _stage(on_progress, "transcribe", 1.0)

    # --------------------------------------------------------------- analyse
    _stage(on_progress, "analyse", 0.0)
    mode = job.get("mode", "auto")
    if mode == "instruction":
        instruction = (job.get("instruction") or "").strip()
        if not instruction:
            raise ValidationFailure("Instruction mode requires an instruction.")
        note(f"selecting clip for instruction: {instruction[:120]}")
        selection = analysis.select_from_instruction_sync(
            transcript,
            instruction,
            provider=provider,
            settings=settings,
            min_duration=cfg.min_duration,
            max_duration=cfg.max_duration,
            job_id=job_id,
        )
        if not selection.found:
            raise ProcessingFailure(
                "The instruction did not match anything in the transcript. "
                f"Reason: {selection.reason or 'no matching passage found'}"
            )
        plans = [
            ClipSuggestion(
                start_time=selection.start_time,
                end_time=selection.end_time,
                topic=selection.topic,
                transcript=selection.matched_quote,
                suggested_title=selection.topic,
                reason_for_selection=selection.reason,
            )
        ]
    else:
        note(f"analysing transcript for {cfg.count} highlights")
        result: HighlightAnalysis = analysis.analyze_transcript_sync(
            transcript,
            provider=provider,
            request=analysis.AnalysisRequest(
                count=cfg.count,
                min_duration=cfg.min_duration,
                max_duration=cfg.max_duration,
            ),
            settings=settings,
            job_id=job_id,
        )
        plans = result.clips
        if result.video_summary:
            note(f"summary: {result.video_summary[:200]}")
    if not plans:
        raise ProcessingFailure("No suitable clips were found in this video.")
    _stage(on_progress, "analyse", 1.0)

    # ---------------------------------------------------------------- render
    rendered: list[clips.RenderedClip] = []
    total = len(plans)
    for i, plan in enumerate(plans, start=1):
        note(f"rendering clip {i}/{total} ({plan.start_time:.1f}s - {plan.end_time:.1f}s)")

        def clip_progress(fraction: float, _i: int = i) -> None:
            _stage(on_progress, "render", ((_i - 1) + fraction) / total)

        rendered.append(
            clips.render_plan(
                plan,
                source=source,
                media=media,
                transcript=transcript,
                out_dir=job_dir,
                index=i,
                settings=settings,
                cfg=cfg,
                provider=provider,
                job_id=job_id,
                on_progress=clip_progress,
            )
        )
    _stage(on_progress, "render", 1.0)

    # -------------------------------------------------------------- finalise
    _stage(on_progress, "finalise", 0.0)
    if job.get("source_type") == "url" and not settings.keep_source_video:
        # Reclaim disk: the download is reproducible from the URL.
        shutil.rmtree(source.parent, ignore_errors=True)
    _stage(on_progress, "finalise", 1.0)

    elapsed = time.monotonic() - started
    note(f"done: {len(rendered)} clips in {elapsed:.1f}s")
    return PipelineResult(
        job_id=job_id,
        media=media,
        transcript=transcript,
        clips=rendered,
        elapsed_seconds=elapsed,
    )


def persist_clips(job_id: str, rendered: list[clips.RenderedClip]) -> None:
    """Write rendered clip rows to the database."""
    for clip in rendered:
        db.add_clip(
            {
                "id": f"{job_id}-{clip.index:02d}",
                "job_id": job_id,
                "idx": clip.index,
                "start_time": clip.start,
                "end_time": clip.end,
                "title": clip.metadata.title,
                "description": clip.metadata.description,
                "hashtags": clip.metadata.hashtags,
                "topic": clip.topic,
                "opening_hook": clip.hook,
                "reason": clip.reason,
                "transcript": clip.transcript,
                "file_path": str(clip.path),
                "subtitle_path": str(clip.subtitle_path) if clip.subtitle_path else None,
                "duration": clip.duration,
                "width": clip.width,
                "height": clip.height,
                "size_bytes": clip.size_bytes,
                "status": "ready",
            }
        )
