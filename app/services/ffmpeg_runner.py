"""Safe FFmpeg/FFprobe process execution.

All media commands are built as explicit argument lists (never shell strings),
validated, and executed with a timeout.  This module knows nothing about AI.
"""

from __future__ import annotations

import json
import subprocess
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from app.config import Settings, get_settings
from app.core.errors import ProcessingFailure, ValidationFailure
from app.core.logging import get_logger

log = get_logger(__name__)

DEFAULT_TIMEOUT = 1800.0


@dataclass(slots=True)
class MediaInfo:
    """Normalised ffprobe output."""

    path: Path
    duration: float
    width: int | None
    height: int | None
    fps: float | None
    video_codec: str | None
    audio_codec: str | None
    has_video: bool
    has_audio: bool
    size_bytes: int
    bitrate: int | None
    raw: dict[str, Any] = field(default_factory=dict)

    @property
    def aspect_ratio(self) -> float | None:
        if self.width and self.height:
            return round(self.width / self.height, 4)
        return None

    def as_dict(self) -> dict[str, Any]:
        return {
            "path": str(self.path),
            "duration": self.duration,
            "width": self.width,
            "height": self.height,
            "fps": self.fps,
            "video_codec": self.video_codec,
            "audio_codec": self.audio_codec,
            "has_video": self.has_video,
            "has_audio": self.has_audio,
            "size_bytes": self.size_bytes,
            "bitrate": self.bitrate,
        }


def _validate_args(args: list[str]) -> None:
    for arg in args:
        if not isinstance(arg, str):
            raise ValidationFailure(f"FFmpeg argument must be a string, got {type(arg).__name__}")
        if "\x00" in arg:
            raise ValidationFailure("FFmpeg argument contains a null byte")


def run_ffmpeg(
    args: list[str],
    *,
    timeout: float = DEFAULT_TIMEOUT,
    settings: Settings | None = None,
) -> subprocess.CompletedProcess[str]:
    """Run FFmpeg with ``args`` (without the binary itself)."""
    settings = settings or get_settings()
    _validate_args(args)
    argv = [settings.ffmpeg, "-hide_banner", "-nostdin", "-y", *args]
    log.debug("ffmpeg %s", " ".join(argv[1:]))
    try:
        result = subprocess.run(  # noqa: S603 - argv list, shell disabled
            argv,
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        raise ProcessingFailure(f"FFmpeg timed out after {timeout:.0f}s") from exc
    except FileNotFoundError as exc:
        raise ProcessingFailure(f"FFmpeg binary not found: {exc}") from exc

    if result.returncode != 0:
        tail = (result.stderr or "").strip().splitlines()[-6:]
        raise ProcessingFailure(
            "FFmpeg failed: " + " | ".join(tail),
            details={"returncode": result.returncode},
        )
    return result


def run_ffmpeg_progress(
    args: list[str],
    *,
    total_seconds: float,
    timeout: float = DEFAULT_TIMEOUT,
    settings: Settings | None = None,
    on_progress: Callable[[float], None] | None = None,
    cwd: Path | None = None,
) -> None:
    """Run FFmpeg and report progress as a 0..1 fraction.

    FFmpeg writes ``-progress`` key/value lines to stdout; stderr is drained on a
    background thread so a chatty encoder can never deadlock the pipe.
    """
    settings = settings or get_settings()
    _validate_args(args)
    argv = [
        settings.ffmpeg,
        "-hide_banner",
        "-nostdin",
        "-y",
        "-nostats",
        "-progress",
        "pipe:1",
        *args,
    ]
    log.debug("ffmpeg %s", " ".join(argv[1:]))

    try:
        proc = subprocess.Popen(  # noqa: S603 - argv list, shell disabled
            argv,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            cwd=str(cwd) if cwd else None,
        )
    except FileNotFoundError as exc:
        raise ProcessingFailure(f"FFmpeg binary not found: {exc}") from exc

    stderr_chunks: list[str] = []

    def _drain() -> None:
        assert proc.stderr is not None
        for line in proc.stderr:
            stderr_chunks.append(line)
            if len(stderr_chunks) > 400:
                del stderr_chunks[:200]

    drainer = threading.Thread(target=_drain, daemon=True)
    drainer.start()

    deadline = time.monotonic() + timeout
    try:
        assert proc.stdout is not None
        for raw in proc.stdout:
            if time.monotonic() > deadline:
                proc.kill()
                raise ProcessingFailure(f"FFmpeg timed out after {timeout:.0f}s")
            key, _, value = raw.strip().partition("=")
            if key in {"out_time_us", "out_time_ms"} and on_progress and total_seconds > 0:
                try:
                    seconds = float(value) / 1_000_000
                except ValueError:
                    continue
                on_progress(max(0.0, min(1.0, seconds / total_seconds)))
        proc.wait(timeout=max(1.0, deadline - time.monotonic()))
    except subprocess.TimeoutExpired as exc:
        proc.kill()
        raise ProcessingFailure(f"FFmpeg timed out after {timeout:.0f}s") from exc
    finally:
        drainer.join(timeout=5)

    if proc.returncode != 0:
        tail = "".join(stderr_chunks).strip().splitlines()[-6:]
        raise ProcessingFailure(
            "FFmpeg failed: " + " | ".join(tail),
            details={"returncode": proc.returncode},
        )


def probe(path: Path, *, settings: Settings | None = None) -> MediaInfo:
    """Inspect a media file with ffprobe."""
    settings = settings or get_settings()
    path = Path(path)
    if not path.is_file():
        raise ValidationFailure(f"Media file not found: {path.name}")

    argv = [
        settings.ffprobe,
        "-v",
        "error",
        "-print_format",
        "json",
        "-show_format",
        "-show_streams",
        str(path),
    ]
    try:
        result = subprocess.run(  # noqa: S603
            argv, capture_output=True, text=True, timeout=120, check=False
        )
    except subprocess.TimeoutExpired as exc:
        raise ProcessingFailure("ffprobe timed out") from exc

    if result.returncode != 0:
        raise ValidationFailure(
            "The file is not a readable media file: "
            + (result.stderr or "").strip().splitlines()[-1][:200]
        )

    try:
        payload = json.loads(result.stdout or "{}")
    except json.JSONDecodeError as exc:
        raise ProcessingFailure("ffprobe returned malformed JSON") from exc

    streams = payload.get("streams") or []
    fmt = payload.get("format") or {}
    video = next((s for s in streams if s.get("codec_type") == "video"), None)
    audio = next((s for s in streams if s.get("codec_type") == "audio"), None)

    duration = _to_float(fmt.get("duration"))
    if duration is None and video is not None:
        duration = _to_float(video.get("duration"))
    if duration is None:
        duration = 0.0

    fps = None
    if video is not None:
        fps = _parse_fraction(video.get("avg_frame_rate")) or _parse_fraction(
            video.get("r_frame_rate")
        )

    return MediaInfo(
        path=path,
        duration=round(duration, 3),
        width=int(video["width"]) if video and video.get("width") else None,
        height=int(video["height"]) if video and video.get("height") else None,
        fps=round(fps, 3) if fps else None,
        video_codec=video.get("codec_name") if video else None,
        audio_codec=audio.get("codec_name") if audio else None,
        has_video=video is not None,
        has_audio=audio is not None,
        size_bytes=int(fmt.get("size") or path.stat().st_size),
        bitrate=int(fmt["bit_rate"]) if fmt.get("bit_rate") else None,
        raw=payload,
    )


def _to_float(value: Any) -> float | None:
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _parse_fraction(value: Any) -> float | None:
    if not value or not isinstance(value, str):
        return None
    if "/" in value:
        num, _, den = value.partition("/")
        try:
            den_f = float(den)
            return float(num) / den_f if den_f else None
        except ValueError:
            return None
    return _to_float(value)
