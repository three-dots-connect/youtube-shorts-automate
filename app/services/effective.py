"""Resolve per-job overrides on top of global settings.

A job may carry a :class:`~app.models.schemas.JobSettings` payload with a subset of
overrides (clip count, duration window, aspect ratio, subtitle tweaks).  Everything
that is not overridden falls back to the global configuration so a single deployment
can serve several content styles.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any

from app.models.schemas import JobSettings
from app.services.subtitles import SubtitleStyle, hex_to_ass, style_from_settings

ASPECT_RESOLUTIONS: dict[str, tuple[int, int]] = {
    "9:16": (1080, 1920),
    "1:1": (1080, 1080),
    "16:9": (1920, 1080),
    "4:5": (1080, 1350),
}


@dataclass(frozen=True)
class EffectiveConfig:
    """Concrete render configuration for one job."""

    count: int
    min_duration: float
    max_duration: float
    width: int
    height: int
    aspect: str
    framing_mode: str
    speaker_aware: bool
    crf: int
    preset: str
    subtitles: SubtitleStyle | None


def _clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


def _as_job_settings(job_settings: Any) -> JobSettings:
    if isinstance(job_settings, JobSettings):
        return job_settings
    if isinstance(job_settings, dict):
        return JobSettings.model_validate(job_settings)
    return JobSettings()


def effective_config(job_settings: Any, settings) -> EffectiveConfig:  # noqa: ANN001
    """Merge job overrides into the global settings."""
    js = _as_job_settings(job_settings)
    shorts = settings.shorts
    video = settings.video

    aspect = js.aspect_ratio or video.aspect_ratio
    if aspect not in ASPECT_RESOLUTIONS:
        aspect = "9:16"
    width, height = ASPECT_RESOLUTIONS[aspect]

    count = int(_clamp(js.count or shorts.count, 1, 20))
    min_d = _clamp(float(js.min_duration or shorts.min_duration), 5.0, 180.0)
    max_d = _clamp(float(js.max_duration or shorts.max_duration), min_d + 1.0, 600.0)

    style: SubtitleStyle | None = None
    sub = js.subtitles
    if sub.enabled and settings.subtitles.enabled:
        style = style_from_settings(settings)
        changes: dict[str, Any] = {}
        if sub.font_name:
            changes["font"] = sub.font_name
        if sub.font_size:
            changes["font_size"] = int(sub.font_size)
        if sub.primary_color:
            changes["primary_colour"] = hex_to_ass(sub.primary_color)
        if sub.outline_color:
            changes["outline_colour"] = hex_to_ass(sub.outline_color)
        if sub.outline_width is not None:
            changes["outline_width"] = int(sub.outline_width)
        if sub.margin_v is not None:
            changes["margin_v"] = int(sub.margin_v)
        if sub.uppercase is not None:
            changes["uppercase"] = bool(sub.uppercase)
        if changes:
            style = replace(style, **changes)

    vo = js.video
    framing = vo.framing_mode or video.framing_mode
    if framing == "auto":
        # Smart framing: face-aware crop when the detector finds a face,
        # otherwise a center crop. Never pads.
        framing = "crop"
        speaker_aware = True if vo.speaker_aware is None else bool(vo.speaker_aware)
    else:
        speaker_aware = video.speaker_aware if vo.speaker_aware is None else vo.speaker_aware
    return EffectiveConfig(
        count=count,
        min_duration=min_d,
        max_duration=max_d,
        width=width,
        height=height,
        aspect=aspect,
        framing_mode=framing,
        speaker_aware=speaker_aware,
        crf=int(vo.crf or video.crf),
        preset=vo.preset or video.preset,
        subtitles=style,
    )
