"""Prompt-to-clip: turn a one-line situation into a narrated vertical short.

Pipeline
--------
1. The LLM writes a short narration, a visual prompt, and post metadata.
2. A background image is generated from the visual prompt.
3. The narration is synthesised to speech (Groq Orpheus).
4. The speech is transcribed so subtitles land on the right words.
5. ffmpeg composites image + audio + burned-in subtitles into a 9:16 clip.
"""

from __future__ import annotations

import asyncio
import math
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from app.config import Settings
from app.core.async_utils import run_sync
from app.core.errors import ProcessingFailure
from app.core.logging import get_logger
from app.models.schemas import StoryScript, TranscriptSegment
from app.services import imagegen, subtitles, tts
from app.services.clips import RenderedClip, slugify
from app.services.ffmpeg_runner import MediaInfo, probe, run_ffmpeg_progress
from app.services.llm.base import LLMError, LLMProvider
from app.services.pipeline import LogFn, ProgressFn
from app.services.story import generate_script
from app.services.transcription import TranscriptResult

log = get_logger(__name__)


@dataclass
class PromptClipResult:
    """Everything produced for a prompt job."""

    rendered: RenderedClip
    script: StoryScript
    image_path: Path
    audio_path: Path
    segments: list[TranscriptSegment] = field(default_factory=list)
    language: str = "en"
    audio_duration: float = 0.0


async def build_prompt_clip(
    *,
    situation: str,
    settings: Settings,
    provider: LLMProvider,
    out_dir: Path,
    job_id: str | None = None,
    on_progress=None,
    on_log=None,
) -> PromptClipResult:
    """Run the whole prompt-to-clip pipeline and return the rendered clip."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    work = out_dir / "work"
    work.mkdir(parents=True, exist_ok=True)

    def progress(stage: str, fraction: float) -> None:
        if on_progress:
            on_progress(stage, fraction)

    def note(level: str, message: str) -> None:
        log.info(message)
        if on_log:
            on_log(level, message)

    # 1. Script ------------------------------------------------------------
    progress("script", 0.05)
    note("info", f"Writing script for: {situation[:120]}")
    script = await generate_script(provider, situation, settings=settings, job_id=job_id)
    note("info", f"Script ready: {script.title}")

    # 2. Background image --------------------------------------------------
    progress("image", 0.25)
    image_path = work / "background.jpg"
    image_path = await asyncio.to_thread(
        imagegen.generate_background,
        script.image_prompt,
        image_path,
        settings=settings,
        accent_color=script.accent_color,
        job_id=job_id,
    )
    note("info", f"Background ready: {image_path.name}")

    # 3. Narration ---------------------------------------------------------
    progress("tts", 0.45)
    audio_path = work / "narration.wav"
    audio_path = await tts.synthesize(
        provider, script.narration, audio_path, settings=settings, job_id=job_id
    )
    duration = probe(audio_path, settings=settings).duration
    if duration <= 0.5:
        raise LLMError("Narration audio is too short to build a clip")
    note("info", f"Narration is {duration:.1f}s")

    # 4. Subtitle timing ---------------------------------------------------
    progress("subtitles", 0.60)
    segments = await _subtitle_segments(
        provider, audio_path, script.narration, duration, settings, job_id=job_id
    )

    # 5. Render ------------------------------------------------------------
    progress("render", 0.70)
    out_path = out_dir / f"clip_01_{slugify(script.title)}.mp4"
    ass_path = work / "clip_01.ass"
    if settings.subtitles.enabled:
        subtitles.write_ass(
            ass_path,
            segments,
            0.0,
            duration,
            width=settings.video.width,
            height=settings.video.height,
            style=subtitles.style_from_settings(settings),
        )
    await _render(
        image_path=image_path,
        audio_path=audio_path,
        ass_path=ass_path if settings.subtitles.enabled else None,
        out_path=out_path,
        duration=duration,
        settings=settings,
        on_progress=on_progress,
    )
    progress("finalise", 0.95)

    info = probe(out_path, settings=settings)
    rendered = RenderedClip(
        index=1,
        start=0.0,
        end=duration,
        path=out_path,
        metadata=script.to_clip_metadata(),
        width=info.width or settings.video.width,
        height=info.height or settings.video.height,
        duration=info.duration,
        size_bytes=info.size_bytes,
    )
    return PromptClipResult(
        rendered=rendered,
        script=script,
        image_path=image_path,
        audio_path=audio_path,
        segments=segments,
        language=settings.whisper_language or "en",
        audio_duration=duration,
    )


async def _subtitle_segments(
    provider: LLMProvider,
    audio_path: Path,
    narration: str,
    duration: float,
    settings: Settings,
    *,
    job_id: str | None,
) -> list[TranscriptSegment]:
    """Prefer real word timings from ASR; fall back to proportional timing."""
    try:
        from app.services.transcription import transcribe_video_async

        result = await transcribe_video_async(
            audio_path,
            settings=settings,
            provider=provider,
            job_id=job_id,
        )
        if result.segments:
            return result.segments
    except Exception as exc:  # noqa: BLE001 - ASR is best-effort here
        log.warning("Subtitle ASR failed, using proportional timing: %s", exc)
    return _proportional_segments(narration, duration)


def _proportional_segments(narration: str, duration: float) -> list[TranscriptSegment]:
    """Split narration into ~6-word cues spread evenly across the audio."""
    words = narration.split()
    if not words:
        return []
    chunk = 6
    groups = [words[i : i + chunk] for i in range(0, len(words), chunk)]
    total_chars = sum(len(" ".join(g)) for g in groups) or 1
    segments: list[TranscriptSegment] = []
    cursor = 0.0
    for i, group in enumerate(groups):
        text = " ".join(group)
        span = duration * (len(text) / total_chars)
        start = cursor
        end = min(duration, cursor + span)
        cursor = end
        segments.append(
            TranscriptSegment(id=i, start=round(start, 3), end=round(end, 3), text=text)
        )
    return segments


async def _render(
    *,
    image_path: Path,
    audio_path: Path,
    ass_path: Path | None,
    out_path: Path,
    duration: float,
    settings: Settings,
    on_progress=None,
) -> None:
    """Composite a still image (with a slow zoom) and narration into a clip."""
    width = settings.video.width
    height = settings.video.height
    fps = settings.video.fps
    frames = max(1, int(math.ceil(duration * fps)))
    # Slow zoom from 1.0 to ~1.12 over the clip.
    zoom_step = 0.12 / frames

    vf = (
        f"scale={width}:{height}:force_original_aspect_ratio=increase,"
        f"crop={width}:{height},"
        f"zoompan=z='min(zoom+{zoom_step:.6f},1.12)':"
        f"x='iw/2-(iw/zoom/2)':y='ih/2-(ih/zoom/2)':"
        f"d=1:s={width}x{height}:fps={fps},"
        "format=yuv420p"
    )
    if ass_path is not None:
        vf += f",subtitles={_escape_filter_path(ass_path)}"

    args = [
        "-y",
        "-loop",
        "1",
        "-framerate",
        str(fps),
        "-i",
        str(image_path),
        "-i",
        str(audio_path),
        "-vf",
        vf,
        "-t",
        f"{duration:.3f}",
        "-c:v",
        "libx264",
        "-preset",
        settings.video.preset,
        "-crf",
        str(settings.video.crf),
        "-pix_fmt",
        "yuv420p",
        "-r",
        str(fps),
        "-c:a",
        "aac",
        "-b:a",
        "128k",
        "-shortest",
        "-movflags",
        "+faststart",
        str(out_path),
    ]

    def _report(fraction: float) -> None:
        if on_progress:
            on_progress("render", 0.85 + 0.15 * fraction)

    try:
        await asyncio.to_thread(
            run_ffmpeg_progress,
            args,
            total_seconds=duration,
            settings=settings,
            on_progress=_report,
        )
    except ProcessingFailure as exc:
        raise ProcessingFailure(f"Could not render the clip: {exc}") from exc


def _escape_filter_path(path: Path) -> str:
    """Escape a path for use inside an ffmpeg filter argument."""
    text = str(path).replace("\\", "/")
    text = text.replace(":", "\\:").replace("'", "\\'")
    return f"'{text}'"


def run_prompt_job(
    job: dict[str, Any],
    *,
    settings: Settings,
    provider: LLMProvider,
    on_progress: ProgressFn | None = None,
    on_log: LogFn | None = None,
) -> Any:
    """Execute a prompt-to-clip job and return a PipelineResult."""
    from app.services import pipeline as _pipeline

    started = time.monotonic()
    job_id = job["id"]
    situation = (job.get("instruction") or "").strip()
    if not situation:
        raise ProcessingFailure("prompt job has no situation text")

    result = run_sync(
        build_prompt_clip(
            situation=situation,
            settings=settings,
            provider=provider,
            out_dir=Path(settings.clips_dir) / job_id,
            job_id=job_id,
            on_progress=on_progress,
            on_log=on_log,
        )
    )

    info = probe(result.rendered.path, settings=settings)
    media = MediaInfo(
        path=result.rendered.path,
        duration=info.duration,
        width=info.width,
        height=info.height,
        fps=info.fps,
        video_codec=info.video_codec,
        audio_codec=info.audio_codec,
        has_video=True,
        has_audio=True,
        size_bytes=info.size_bytes,
        bitrate=info.bitrate,
        raw=info.raw,
    )
    transcript = TranscriptResult(
        language=result.language,
        duration=result.audio_duration,
        segments=result.segments,
        text=result.script.narration,
        model=settings.groq_whisper_model,
    )
    return _pipeline.PipelineResult(
        job_id=job_id,
        media=media,
        transcript=transcript,
        clips=[result.rendered],
        elapsed_seconds=time.monotonic() - started,
    )
