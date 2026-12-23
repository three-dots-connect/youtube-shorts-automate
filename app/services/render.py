"""Turn a clip plan into a finished vertical short with FFmpeg.

The renderer is deliberately declarative: :func:`build_command` produces a plain
argv list (no shell), which makes the pipeline testable and keeps user-supplied
values out of any shell interpreter.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass, replace
from pathlib import Path

from app.config import Settings, get_settings
from app.core.errors import ProcessingFailure
from app.core.logging import get_logger
from app.services import framing
from app.services.ffmpeg_runner import MediaInfo, run_ffmpeg_progress

log = get_logger(__name__)

LOUDNORM = "loudnorm=I=-14:TP=-1.5:LRA=11"
_SAFE_NAME = re.compile(r"[^A-Za-z0-9._-]+")


@dataclass(frozen=True)
class RenderRequest:
    """Everything needed to render one clip."""

    source: Path
    output: Path
    start: float
    end: float
    media: MediaInfo
    width: int = 1080
    height: int = 1920
    fps: int = 30
    preset: str = "veryfast"
    crf: int = 21
    video_codec: str = "libx264"
    audio_codec: str = "aac"
    audio_bitrate: str = "128k"
    audio_sample_rate: int = 48000
    framing_mode: str = "auto"
    speaker_aware: bool = True
    subtitle_path: Path | None = None
    loudnorm: bool = True

    @property
    def duration(self) -> float:
        return max(0.1, self.end - self.start)


def _escape_filter_path(path: str) -> str:
    """Escape a path for use inside an FFmpeg filter argument."""
    return (
        path.replace("\\", "\\\\")
        .replace(":", "\\:")
        .replace("'", "\\'")
        .replace("[", "\\[")
        .replace("]", "\\]")
        .replace(",", "\\,")
        .replace(";", "\\;")
    )


def _video_chain(req: RenderRequest) -> tuple[str, str]:
    """Return ``(filter_complex, output_label)`` for the video stream."""
    w, h = req.width, req.height
    scale = f"scale={w}:{h}:flags=lanczos"

    if req.framing_mode == "pad":
        graph = (
            f"[0:v]split=2[bg][fg];"
            f"[bg]scale={w}:{h}:force_original_aspect_ratio=increase,"
            f"crop={w}:{h},boxblur=luma_radius=24:luma_power=2[bgb];"
            f"[fg]scale={w}:{h}:force_original_aspect_ratio=decrease:flags=lanczos[fgs];"
            f"[bgb][fgs]overlay=(W-w)/2:(H-h)/2,setsar=1[v0]"
        )
    else:
        plan = framing.build_crop_plan(
            req.source,
            req.start,
            req.end,
            req.media.width,
            req.media.height,
            w,
            h,
            face_tracking=req.speaker_aware,
        )
        log.debug(
            "crop plan",
            extra={
                "mode": plan.mode,
                "x": plan.x,
                "y": plan.y,
                "w": plan.width,
                "h": plan.height,
            },
        )
        if plan.mode == "none":
            graph = f"[0:v]{scale},setsar=1[v0]"
        else:
            graph = (
                f"[0:v]crop={plan.width}:{plan.height}:{plan.x}:{plan.y}," f"{scale},setsar=1[v0]"
            )

    if req.subtitle_path is not None:
        name = _SAFE_NAME.sub("_", req.subtitle_path.name)
        graph += f";[v0]ass={_escape_filter_path(name)}[v]"
    else:
        graph += ";[v0]null[v]"
    return graph, "[v]"


def build_command(req: RenderRequest) -> list[str]:
    """Build the FFmpeg argv (without the binary) for one clip."""
    graph, vlabel = _video_chain(req)
    has_audio = req.media.has_audio

    if has_audio:
        audio_chain = f"[0:a]aresample={req.audio_sample_rate}"
        if req.loudnorm:
            audio_chain += f",{LOUDNORM}"
        graph += f";{audio_chain}[a]"

    args = [
        "-ss",
        f"{req.start:.3f}",
        "-i",
        str(req.source.resolve()),
        "-t",
        f"{req.duration:.3f}",
        "-filter_complex",
        graph,
        "-map",
        vlabel,
    ]
    if has_audio:
        args += ["-map", "[a]"]

    args += [
        "-c:v",
        req.video_codec,
        "-preset",
        req.preset,
        "-crf",
        str(req.crf),
        "-profile:v",
        "high",
        "-pix_fmt",
        "yuv420p",
        "-r",
        str(req.fps),
        "-g",
        str(req.fps * 2),
        "-maxrate",
        "8M",
        "-bufsize",
        "16M",
    ]
    if has_audio:
        args += [
            "-c:a",
            req.audio_codec,
            "-b:a",
            req.audio_bitrate,
            "-ar",
            str(req.audio_sample_rate),
            "-ac",
            "2",
        ]
    else:
        args.append("-an")

    args += [
        "-movflags",
        "+faststart",
        "-shortest",
        "-max_muxing_queue_size",
        "1024",
        str(req.output.resolve()),
    ]
    return args


def render(
    req: RenderRequest,
    *,
    settings: Settings | None = None,
    timeout: float = 1800.0,
    on_progress: Callable[[float], None] | None = None,
) -> Path:
    """Render the clip and return the output path."""
    settings = settings or get_settings()
    req.output.parent.mkdir(parents=True, exist_ok=True)
    if req.output.exists():
        req.output.unlink()

    # Subtitle paths are passed relative to the working directory so that no
    # filter-graph escaping can ever mangle them.  If the file name is not
    # filter-safe we stage a sanitised copy next to it.
    staged: Path | None = None
    if req.subtitle_path is not None:
        safe_name = _SAFE_NAME.sub("_", req.subtitle_path.name)
        if safe_name != req.subtitle_path.name:
            staged = req.subtitle_path.with_name(safe_name)
            staged.write_bytes(req.subtitle_path.read_bytes())
            req = replace(req, subtitle_path=staged)

    args = build_command(req)
    cwd = req.subtitle_path.parent if req.subtitle_path is not None else None

    log.info(
        "rendering clip",
        extra={
            "source": str(req.source),
            "output": str(req.output),
            "start": round(req.start, 2),
            "end": round(req.end, 2),
        },
    )
    try:
        run_ffmpeg_progress(
            args,
            total_seconds=req.duration,
            timeout=timeout,
            settings=settings,
            on_progress=on_progress,
            cwd=cwd,
        )
    finally:
        if staged is not None and staged.exists():
            staged.unlink()

    if not req.output.exists() or req.output.stat().st_size == 0:
        raise ProcessingFailure("FFmpeg reported success but produced no output")

    max_bytes = settings.video.max_output_mb * 1024 * 1024
    size = req.output.stat().st_size
    if size > max_bytes:
        log.warning(
            "rendered clip exceeds size budget",
            extra={"size_mb": round(size / 1e6, 1), "limit_mb": settings.video.max_output_mb},
        )
    log.info("clip rendered", extra={"output": str(req.output), "size_mb": round(size / 1e6, 2)})
    return req.output
