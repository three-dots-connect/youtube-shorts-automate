"""Transcription service: audio extraction, chunked Groq Whisper, caching."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable
from pathlib import Path

from app.config import Settings, get_settings
from app.core import db
from app.core.async_utils import run_sync
from app.core.errors import ProcessingFailure
from app.core.logging import get_logger
from app.models.schemas import TranscriptResult, TranscriptSegment
from app.services import usage
from app.services.audio import AudioChunk, cleanup_chunks, extract_audio, split_audio
from app.services.ffmpeg_runner import probe
from app.services.llm.base import LLMProvider

log = get_logger(__name__)

_HASH_CHUNK = 1024 * 1024

# Whisper reports languages by display name ("English"); the API only accepts
# ISO-639-1 codes. Normalise both directions so cached values stay usable.
_LANGUAGE_CODES = {
    "english": "en",
    "hindi": "hi",
    "spanish": "es",
    "french": "fr",
    "german": "de",
    "portuguese": "pt",
    "italian": "it",
    "japanese": "ja",
    "korean": "ko",
    "chinese": "zh",
    "arabic": "ar",
    "russian": "ru",
    "turkish": "tr",
    "dutch": "nl",
    "polish": "pl",
    "indonesian": "id",
    "vietnamese": "vi",
    "thai": "th",
    "bengali": "bn",
    "tamil": "ta",
    "telugu": "te",
    "marathi": "mr",
    "gujarati": "gu",
    "kannada": "kn",
    "malayalam": "ml",
    "punjabi": "pa",
    "urdu": "ur",
}


def normalize_language(value: str | None) -> str | None:
    """Return an ISO-639-1 code, or ``None`` to let Whisper auto-detect."""
    if not value:
        return None
    cleaned = value.strip().lower()
    if cleaned in _LANGUAGE_CODES:
        return _LANGUAGE_CODES[cleaned]
    if 2 <= len(cleaned) <= 3 and cleaned.isalpha():
        return cleaned
    return None


def file_fingerprint(path: Path) -> str:
    """Stable content hash used as the transcript cache key."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        while block := handle.read(_HASH_CHUNK):
            digest.update(block)
    return digest.hexdigest()


def segments_to_text(
    segments: list[TranscriptSegment], *, timestamps: bool = True, max_chars: int | None = None
) -> str:
    """Render segments as ``[mm:ss] text`` lines for LLM prompts."""
    lines: list[str] = []
    for seg in segments:
        if timestamps:
            lines.append(f"[{_fmt_ts(seg.start)}] {seg.text.strip()}")
        else:
            lines.append(seg.text.strip())
    text = "\n".join(line for line in lines if line)
    if max_chars and len(text) > max_chars:
        text = text[:max_chars]
    return text


def _fmt_ts(seconds: float) -> str:
    seconds = max(0.0, seconds)
    minutes, sec = divmod(int(seconds), 60)
    hours, minutes = divmod(minutes, 60)
    if hours:
        return f"{hours:d}:{minutes:02d}:{sec:02d}"
    return f"{minutes:02d}:{sec:02d}"


def merge_chunk_transcripts(
    parts: list[tuple[float, TranscriptResult]], *, total_duration: float | None = None
) -> list[TranscriptSegment]:
    """Offset chunk segments back onto the source timeline and de-duplicate."""
    merged: list[TranscriptSegment] = []
    for offset, result in parts:
        for seg in result.segments:
            start = round(seg.start + offset, 3)
            end = round(seg.end + offset, 3)
            if total_duration:
                end = min(end, round(total_duration, 3))
            if end <= start:
                continue
            merged.append(TranscriptSegment(start=start, end=end, text=seg.text.strip()))

    merged.sort(key=lambda s: (s.start, s.end))

    deduped: list[TranscriptSegment] = []
    for seg in merged:
        if deduped:
            prev = deduped[-1]
            same_text = prev.text.lower() == seg.text.lower()
            # Chunk boundaries often repeat the last phrase; merge those.
            adjacent = seg.start <= prev.end + 0.5
            if same_text and adjacent:
                # Extend the previous segment instead of duplicating it.
                deduped[-1] = TranscriptSegment(
                    start=prev.start, end=max(prev.end, seg.end), text=prev.text
                )
                continue
        deduped.append(seg)
    return deduped


def transcribe_video(
    video_path: Path,
    *,
    provider: LLMProvider,
    settings: Settings | None = None,
    job_id: str | None = None,
    force: bool = False,
    language: str | None = None,
    on_progress: Callable[[float], None] | None = None,
) -> TranscriptResult:
    """Synchronous wrapper around :func:`transcribe_video_async`."""
    return run_sync(
        transcribe_video_async(
            video_path,
            provider=provider,
            settings=settings,
            job_id=job_id,
            force=force,
            language=language,
            on_progress=on_progress,
        )
    )


async def transcribe_video_async(
    video_path: Path,
    *,
    provider: LLMProvider,
    settings: Settings | None = None,
    job_id: str | None = None,
    force: bool = False,
    language: str | None = None,
    on_progress: Callable[[float], None] | None = None,
) -> TranscriptResult:
    """Transcribe ``video_path``, reusing a cached transcript when possible.

    Async-native so callers that already run on an event loop (the prompt
    pipeline) keep every provider call on the same loop. Mixing loops breaks
    httpx clients with ``RuntimeError: Event loop is closed``.
    """
    settings = settings or get_settings()
    video_path = Path(video_path)
    if not video_path.is_file():
        raise ProcessingFailure(f"Video not found: {video_path.name}")

    source_key = file_fingerprint(video_path)

    if settings.transcript_cache and not force:
        cached = db.get_transcript(source_key)
        if cached and cached.get("segments"):
            log.info("transcript cache hit for %s", video_path.name)
            return TranscriptResult(
                language=normalize_language(cached.get("language")),
                duration=float(cached.get("duration") or 0.0),
                segments=[TranscriptSegment(**s) for s in cached["segments"]],
                text=cached.get("text") or "",
                model=cached.get("model") or "",
                cached=True,
            )

    info = probe(video_path, settings=settings)
    if not info.has_audio:
        raise ProcessingFailure("The video has no audio track to transcribe.")

    usage.ensure_audio_budget(info.duration, settings)

    work_dir = settings.temp_dir / f"transcribe_{source_key[:12]}"
    work_dir.mkdir(parents=True, exist_ok=True)
    audio_path = extract_audio(video_path, work_dir, settings=settings)
    chunks: list[AudioChunk] = []
    try:
        chunks = split_audio(
            audio_path,
            work_dir,
            chunk_seconds=settings.whisper_chunk_seconds,
            max_chunk_mb=settings.whisper_max_chunk_mb,
            settings=settings,
        )
        parts: list[tuple[float, TranscriptResult]] = []
        detected_language = normalize_language(language or settings.whisper_language)
        for index, chunk in enumerate(chunks, start=1):
            log.info(
                "transcribing chunk %s/%s (%.0fs @ %.0fs)",
                index,
                len(chunks),
                chunk.duration,
                chunk.start,
            )
            result = await provider.transcribe(
                chunk.path, language=detected_language, job_id=job_id
            )
            detected_language = detected_language or normalize_language(result.language)
            parts.append((chunk.start, result))
            if on_progress is not None:
                on_progress(index / len(chunks))

        segments = merge_chunk_transcripts(parts, total_duration=info.duration)
        if not segments:
            raise ProcessingFailure(
                "Transcription produced no speech segments. The audio may be silent or "
                "contain no recognisable speech."
            )

        text = " ".join(seg.text for seg in segments).strip()
        model = parts[0][1].model if parts else settings.groq_whisper_model
        result = TranscriptResult(
            language=detected_language,
            duration=info.duration,
            segments=segments,
            text=text,
            model=model,
        )
        _persist(result, source_key=source_key, video_path=video_path, settings=settings)
        return result
    finally:
        cleanup_chunks(chunks, keep_original=audio_path if len(chunks) == 1 else None)
        _cleanup_dir(work_dir)


def _persist(
    result: TranscriptResult,
    *,
    source_key: str,
    video_path: Path,
    settings: Settings,
) -> None:
    db.save_transcript(
        source_key=source_key,
        source_path=str(video_path),
        language=result.language,
        duration=result.duration,
        model=result.model,
        segments=[s.model_dump() for s in result.segments],
        text=result.text,
    )
    try:
        settings.transcripts_dir.mkdir(parents=True, exist_ok=True)
        out = settings.transcripts_dir / f"{source_key[:16]}.json"
        out.write_text(
            json.dumps(
                {
                    "source": video_path.name,
                    "language": result.language,
                    "duration": result.duration,
                    "model": result.model,
                    "segments": [s.model_dump() for s in result.segments],
                },
                indent=2,
            ),
            encoding="utf-8",
        )
    except OSError as exc:  # pragma: no cover
        log.warning("could not write transcript artefact: %s", exc)


def _cleanup_dir(path: Path) -> None:
    try:
        for child in path.iterdir():
            child.unlink(missing_ok=True)
        path.rmdir()
    except OSError:
        pass


def load_cached_transcript(
    video_path: Path, settings: Settings | None = None
) -> TranscriptResult | None:
    """Return a cached transcript for ``video_path`` without any API call."""
    settings = settings or get_settings()
    cached = db.get_transcript(file_fingerprint(Path(video_path)))
    if not cached or not cached.get("segments"):
        return None
    return TranscriptResult(
        language=cached.get("language"),
        duration=float(cached.get("duration") or 0.0),
        segments=[TranscriptSegment(**s) for s in cached["segments"]],
        text=cached.get("text") or "",
        model=cached.get("model") or "",
        cached=True,
    )
