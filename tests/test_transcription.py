"""Milestone 2 tests: audio extraction, chunking, transcription, caching."""

from __future__ import annotations

from pathlib import Path

import pytest

from app.config import get_settings
from app.core import db
from app.core.errors import SourceUnavailable, ValidationFailure
from app.models.schemas import TranscriptResult, TranscriptSegment
from app.services import acquisition
from app.services.audio import cleanup_chunks, extract_audio, split_audio
from app.services.ffmpeg_runner import probe
from app.services.llm.mock import MockProvider
from app.services.transcription import (
    file_fingerprint,
    load_cached_transcript,
    merge_chunk_transcripts,
    segments_to_text,
    transcribe_video,
)


def test_probe_reports_streams(sample_video: Path) -> None:
    info = probe(sample_video)
    assert info.has_video and info.has_audio
    assert 11.0 <= info.duration <= 13.0
    assert info.width == 640 and info.height == 360
    assert info.video_codec == "h264"
    assert info.aspect_ratio == pytest.approx(1.7778, abs=1e-3)


def test_probe_rejects_non_media(tmp_path: Path) -> None:
    junk = tmp_path / "junk.mp4"
    junk.write_bytes(b"not a video")
    with pytest.raises(ValidationFailure):
        probe(junk)


def test_extract_audio(sample_video: Path, tmp_path: Path) -> None:
    audio = extract_audio(sample_video, tmp_path / "audio")
    assert audio.is_file() and audio.stat().st_size > 1000
    info = probe(audio)
    assert info.has_audio and not info.has_video
    assert 11.0 <= info.duration <= 13.5


def test_split_audio_offsets(sample_video: Path, tmp_path: Path) -> None:
    audio = extract_audio(sample_video, tmp_path / "audio")
    chunks = split_audio(audio, tmp_path / "chunks", chunk_seconds=5)
    assert len(chunks) == 3
    assert [c.start for c in chunks] == [0.0, 5.0, 10.0]
    assert all(c.path.is_file() for c in chunks)
    assert chunks[-1].end == pytest.approx(12.0, abs=0.5)
    cleanup_chunks(chunks, keep_original=audio)
    assert audio.is_file()


def test_split_audio_single_chunk_when_short(sample_video: Path, tmp_path: Path) -> None:
    audio = extract_audio(sample_video, tmp_path / "audio")
    chunks = split_audio(audio, tmp_path / "chunks", chunk_seconds=900)
    assert len(chunks) == 1
    assert chunks[0].path == audio


def test_merge_chunk_transcripts_offsets_and_dedupes() -> None:
    parts = [
        (
            0.0,
            TranscriptResult(
                segments=[
                    TranscriptSegment(start=0.0, end=4.0, text="hello"),
                    TranscriptSegment(start=4.0, end=8.0, text="world"),
                ]
            ),
        ),
        (
            8.0,
            TranscriptResult(
                segments=[
                    TranscriptSegment(start=0.0, end=2.0, text="world"),  # overlap duplicate
                    TranscriptSegment(start=2.0, end=6.0, text="again"),
                ]
            ),
        ),
    ]
    merged = merge_chunk_transcripts(parts, total_duration=14.0)
    assert [s.text for s in merged] == ["hello", "world", "again"]
    assert merged[1].start == 4.0
    assert merged[1].end == 10.0  # extended by the duplicate
    assert merged[2].start == 10.0


def test_merge_clamps_to_total_duration() -> None:
    parts = [(0.0, TranscriptResult(segments=[TranscriptSegment(start=0, end=99, text="x")]))]
    merged = merge_chunk_transcripts(parts, total_duration=10.0)
    assert merged[0].end == 10.0


def test_segments_to_text() -> None:
    segs = [
        TranscriptSegment(start=0, end=2, text="first"),
        TranscriptSegment(start=65, end=70, text="second"),
        TranscriptSegment(start=3725, end=3730, text="third"),
    ]
    text = segments_to_text(segs)
    assert text.splitlines() == ["[00:00] first", "[01:05] second", "[1:02:05] third"]


def test_transcribe_video_with_mock_and_cache(sample_video: Path) -> None:
    settings = get_settings()
    provider = MockProvider(duration=12.0)

    result = transcribe_video(sample_video, provider=provider, settings=settings)
    assert result.segments
    assert result.duration == pytest.approx(12.0, abs=0.5)
    assert result.text
    assert result.cached is False
    # Segments must be ordered and non-overlapping-ish
    starts = [s.start for s in result.segments]
    assert starts == sorted(starts)

    key = file_fingerprint(sample_video)
    assert db.get_transcript(key) is not None

    # Second call must hit the cache and not touch the provider again.
    calls_before = len(provider.calls)
    cached = transcribe_video(sample_video, provider=provider, settings=settings)
    assert cached.cached is True
    assert len(provider.calls) == calls_before
    assert len(cached.segments) == len(result.segments)


def test_load_cached_transcript_returns_none_for_unknown(tmp_path: Path) -> None:
    other = tmp_path / "other.mp4"
    other.write_bytes(b"different content")
    assert load_cached_transcript(other) is None


# ------------------------------------------------------------------ uploads
class _FakeUpload:
    def __init__(self, filename: str, payload: bytes) -> None:
        self.filename = filename
        self._payload = payload
        self._pos = 0

    async def read(self, size: int = -1) -> bytes:
        if self._pos >= len(self._payload):
            return b""
        end = len(self._payload) if size < 0 else self._pos + size
        chunk = self._payload[self._pos : end]
        self._pos = end
        return chunk

    async def close(self) -> None:
        return None


async def test_save_upload_sanitises_name(tmp_path: Path) -> None:
    payload = b"x" * 2048
    upload = _FakeUpload("../../evil name.mp4", payload)
    path = await acquisition.save_upload(upload, tmp_path)
    assert path.parent == tmp_path.resolve()
    assert path.name.startswith("evil_name_")
    assert path.suffix == ".mp4"
    assert path.stat().st_size == len(payload)


async def test_save_upload_rejects_bad_extension(tmp_path: Path) -> None:
    with pytest.raises(ValidationFailure):
        await acquisition.save_upload(_FakeUpload("payload.exe", b"x"), tmp_path)


async def test_save_upload_enforces_size_limit(tmp_path: Path, monkeypatch) -> None:
    settings = get_settings()
    monkeypatch.setattr(settings, "max_upload_mb", 1)
    big = _FakeUpload("big.mp4", b"x" * (2 * 1024 * 1024))
    with pytest.raises(ValidationFailure):
        await acquisition.save_upload(big, tmp_path, settings=settings)


def test_validate_url() -> None:
    assert acquisition.validate_url("https://youtu.be/abc123") == "https://youtu.be/abc123"
    for bad in ("ftp://x/y", "not-a-url", ""):
        with pytest.raises(ValidationFailure):
            acquisition.validate_url(bad)


def test_download_error_mapping() -> None:
    err = acquisition._map_download_error(Exception("ERROR: Private video. Sign in"))
    assert isinstance(err, SourceUnavailable)
    assert err.details["reason"] == "private_or_login_required"

    err = acquisition._map_download_error(Exception("This video is DRM protected"))
    assert err.details["reason"] == "drm_protected"


def test_redact_url_strips_query() -> None:
    assert acquisition._redact("https://youtu.be/abc?si=secret&t=10") == "https://youtu.be/abc"


class _LoopRecordingProvider:
    """Fake provider that records which event loop served the call."""

    def __init__(self) -> None:
        self.loops: list[int] = []

    async def transcribe(self, audio_path, *, language=None, job_id=None):
        import asyncio

        self.loops.append(id(asyncio.get_running_loop()))
        return TranscriptResult(
            segments=[TranscriptSegment(start=0.0, end=1.0, text="hello")],
            language="en",
            text="hello",
        )


def test_transcribe_video_async_uses_caller_loop(tmp_path: Path) -> None:
    """The async transcription must await on the caller's loop, not a new one.

    Regression guard: running the provider call on a throwaway loop closes the
    shared httpx client's pool and later calls fail with "Event loop is closed".
    """
    import asyncio
    import subprocess

    from app.core.async_utils import run_sync
    from app.services.transcription import transcribe_video_async

    settings = get_settings()
    audio = tmp_path / "tone.wav"
    subprocess.run(  # noqa: S603
        [
            settings.ffmpeg,
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=440:duration=1",
            str(audio),
        ],
        check=True,
        capture_output=True,
    )

    provider = _LoopRecordingProvider()

    async def main() -> int:
        outer = id(asyncio.get_running_loop())
        await transcribe_video_async(
            audio, settings=settings, provider=provider, job_id="loop-test"
        )
        return outer

    outer = run_sync(main())
    assert provider.loops == [outer]


def test_run_sync_nested_calls_reuse_one_loop() -> None:
    """Nested run_sync calls must not create/close a fresh loop each time."""
    import asyncio

    from app.core.async_utils import run_sync

    seen: list[int] = []

    async def record() -> None:
        seen.append(id(asyncio.get_running_loop()))

    async def outer() -> None:
        run_sync(record())
        run_sync(record())

    run_sync(outer())
    assert len(seen) == 2
    assert seen[0] == seen[1]
