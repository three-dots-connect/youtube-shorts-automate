"""Audio extraction and chunking for transcription."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from app.config import Settings, get_settings
from app.core.errors import ProcessingFailure
from app.core.logging import get_logger
from app.services.ffmpeg_runner import probe, run_ffmpeg

log = get_logger(__name__)

# Whisper works best with 16 kHz mono; 64 kbps MP3 keeps 15 min ≈ 7 MB.
TARGET_SAMPLE_RATE = 16_000
TARGET_CHANNELS = 1
TARGET_BITRATE = "64k"


@dataclass(slots=True)
class AudioChunk:
    """A slice of the extracted audio plus its offset in the source video."""

    path: Path
    start: float
    duration: float

    @property
    def end(self) -> float:
        return round(self.start + self.duration, 3)


def extract_audio(
    video_path: Path,
    out_dir: Path,
    *,
    settings: Settings | None = None,
    filename: str = "audio.mp3",
) -> Path:
    """Extract a mono 16 kHz MP3 track from ``video_path``."""
    settings = settings or get_settings()
    video_path = Path(video_path)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / filename

    info = probe(video_path, settings=settings)
    if not info.has_audio:
        raise ProcessingFailure(
            "The video has no audio track, so it cannot be transcribed. "
            "Upload a video with speech audio."
        )

    run_ffmpeg(
        [
            "-i",
            str(video_path),
            "-vn",
            "-ac",
            str(TARGET_CHANNELS),
            "-ar",
            str(TARGET_SAMPLE_RATE),
            "-c:a",
            "libmp3lame",
            "-b:a",
            TARGET_BITRATE,
            "-map_metadata",
            "-1",
            str(out_path),
        ],
        settings=settings,
        timeout=900,
    )
    if not out_path.is_file() or out_path.stat().st_size == 0:
        raise ProcessingFailure("Audio extraction produced an empty file")
    log.info("extracted audio %s (%.1f KB)", out_path.name, out_path.stat().st_size / 1024)
    return out_path


def split_audio(
    audio_path: Path,
    out_dir: Path,
    *,
    chunk_seconds: int = 900,
    max_chunk_mb: int = 24,
    settings: Settings | None = None,
) -> list[AudioChunk]:
    """Split audio into chunks that respect both duration and size limits.

    Chunks are cut at exact offsets so transcript timestamps can be shifted
    back reliably.
    """
    settings = settings or get_settings()
    audio_path = Path(audio_path)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    info = probe(audio_path, settings=settings)
    total = info.duration
    if total <= 0:
        raise ProcessingFailure("Could not determine audio duration")

    chunk_seconds = max(5, int(chunk_seconds))
    # Guard against oversized uploads: shrink the window if the bitrate implies
    # a chunk larger than the API limit.
    bytes_per_second = (info.bitrate or 64_000) / 8
    if bytes_per_second > 0:
        max_seconds_by_size = int((max_chunk_mb * 1024 * 1024) / bytes_per_second)
        if max_seconds_by_size < chunk_seconds:
            log.info(
                "reducing chunk size to %ss to stay under %s MB", max_seconds_by_size, max_chunk_mb
            )
            chunk_seconds = max(5, max_seconds_by_size)

    if total <= chunk_seconds:
        return [AudioChunk(path=audio_path, start=0.0, duration=round(total, 3))]

    chunks: list[AudioChunk] = []
    start = 0.0
    index = 0
    while start < total:
        duration = min(chunk_seconds, total - start)
        if duration < 1.0:
            break
        chunk_path = out_dir / f"chunk_{index:03d}.mp3"
        run_ffmpeg(
            [
                "-ss",
                f"{start:.3f}",
                "-t",
                f"{duration:.3f}",
                "-i",
                str(audio_path),
                "-ac",
                str(TARGET_CHANNELS),
                "-ar",
                str(TARGET_SAMPLE_RATE),
                "-c:a",
                "libmp3lame",
                "-b:a",
                TARGET_BITRATE,
                str(chunk_path),
            ],
            settings=settings,
            timeout=600,
        )
        chunks.append(
            AudioChunk(path=chunk_path, start=round(start, 3), duration=round(duration, 3))
        )
        start += duration
        index += 1

    log.info("split audio into %s chunk(s) of <= %ss", len(chunks), chunk_seconds)
    return chunks


def cleanup_chunks(chunks: list[AudioChunk], *, keep_original: Path | None = None) -> None:
    """Remove temporary chunk files (never the original audio)."""
    for chunk in chunks:
        if keep_original and chunk.path == keep_original:
            continue
        try:
            chunk.path.unlink(missing_ok=True)
        except OSError as exc:  # pragma: no cover - best effort cleanup
            log.warning("could not delete chunk %s: %s", chunk.path.name, exc)
