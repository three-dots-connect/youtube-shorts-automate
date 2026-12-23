"""ASS subtitle generation.

We burn subtitles with libass (``ass`` filter) rather than the legacy ``subtitles``
filter so we get full control over styling, safe-area margins and optional
word-level karaoke highlighting.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

from app.models.schemas import TranscriptSegment, WordTiming

ASS_HEADER = """[Script Info]
ScriptType: v4.00+
PlayResX: {width}
PlayResY: {height}
WrapStyle: 2
ScaledBorderAndShadow: yes
YCbCr Matrix: TV.709

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold,
  Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow,
  Alignment, MarginL, MarginR, MarginV, Encoding
Style: Default,{font},{font_size},{primary},{secondary},{outline},{back},{bold},0,0,0,100,100,0,0,1,
  {outline_w},{shadow},2,{margin_lr},{margin_lr},{margin_v},1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""


@dataclass(frozen=True)
class SubtitleStyle:
    font: str = "DejaVu Sans"
    font_size: int = 72
    primary_colour: str = "&H00FFFFFF"  # white
    secondary_colour: str = "&H0000D7FF"  # amber (karaoke fill)
    outline_colour: str = "&H00000000"
    back_colour: str = "&H80000000"
    bold: bool = True
    outline_width: int = 4
    shadow: int = 2
    margin_lr: int = 80
    margin_v: int = 260
    max_chars_per_line: int = 24
    max_lines: int = 2
    karaoke: bool = True
    uppercase: bool = False


@dataclass
class Cue:
    start: float
    end: float
    text: str
    words: list[WordTiming] = field(default_factory=list)


def hex_to_ass(value: str) -> str:
    """Convert ``#RRGGBB`` (or ``RRGGBB``) to an ASS ``&H00BBGGRR`` colour."""
    raw = value.strip().lstrip("#")
    if len(raw) != 6 or any(c not in "0123456789abcdefABCDEF" for c in raw):
        raise ValueError(f"invalid hex colour: {value!r}")
    return f"&H00{raw[4:6]}{raw[2:4]}{raw[0:2]}".upper()


def _escape(text: str) -> str:
    """Escape ASS control characters and collapse whitespace."""
    text = re.sub(r"\s+", " ", text).strip()
    return text.replace("\\", "\\\\").replace("{", "(").replace("}", ")")


def _ass_time(seconds: float) -> str:
    seconds = max(0.0, seconds)
    hours = int(seconds // 3600)
    minutes = int((seconds % 3600) // 60)
    secs = seconds % 60
    return f"{hours:d}:{minutes:02d}:{secs:05.2f}"


def wrap_text(text: str, max_chars: int, max_lines: int) -> list[str]:
    """Greedy word wrap into at most ``max_lines`` lines of ``max_chars``."""
    words = text.split()
    if not words:
        return []
    lines: list[str] = []
    current = ""
    for word in words:
        candidate = f"{current} {word}".strip()
        if len(candidate) <= max_chars or not current:
            current = candidate
        else:
            lines.append(current)
            current = word
    if current:
        lines.append(current)
    if len(lines) <= max_lines:
        return lines
    # Too many lines: re-balance into exactly max_lines chunks.
    joined = " ".join(lines)
    per_line = max(1, len(joined) // max_lines + 1)
    out: list[str] = []
    for i in range(max_lines):
        chunk = joined[i * per_line : (i + 1) * per_line].strip()
        if chunk:
            out.append(chunk)
    return out


def _split_long_cue(cue: Cue, style: SubtitleStyle) -> list[Cue]:
    """Split a cue whose text does not fit into several sequential cues."""
    lines = wrap_text(cue.text, style.max_chars_per_line, style.max_lines)
    if not lines:
        return []
    total_chars = sum(len(line) for line in lines)
    if total_chars <= style.max_chars_per_line * style.max_lines:
        return [Cue(cue.start, cue.end, "\\N".join(lines), cue.words)]

    words = cue.text.split()
    if not words:
        return []
    per_cue = style.max_chars_per_line * style.max_lines
    groups: list[str] = []
    current = ""
    for word in words:
        candidate = f"{current} {word}".strip()
        if len(candidate) <= per_cue or not current:
            current = candidate
        else:
            groups.append(current)
            current = word
    if current:
        groups.append(current)

    duration = max(0.2, cue.end - cue.start)
    weights = [max(1, len(g)) for g in groups]
    total_weight = sum(weights)
    out: list[Cue] = []
    cursor = cue.start
    for group, weight in zip(groups, weights, strict=False):
        span = duration * weight / total_weight
        out.append(
            Cue(
                cursor,
                min(cue.end, cursor + span),
                "\\N".join(wrap_text(group, style.max_chars_per_line, style.max_lines)),
            )
        )
        cursor += span
    return out


def _karaoke_text(cue: Cue) -> str | None:
    """Build a ``\\kf`` karaoke line from word timings, if they line up."""
    if not cue.words:
        return None
    words = [w for w in cue.words if w.start < cue.end and w.end > cue.start]
    if len(words) < 2:
        return None
    parts: list[str] = []
    cursor = cue.start
    for word in words:
        start = max(cue.start, word.start)
        gap = int(round((start - cursor) * 100))
        if gap > 0:
            parts.append(f"{{\\kf{gap}}}")
        duration = int(round((min(cue.end, word.end) - start) * 100))
        parts.append(f"{{\\kf{max(1, duration)}}}{_escape(word.text)} ")
        cursor = min(cue.end, word.end)
    if cursor < cue.end:
        parts.append(f"{{\\kf{int(round((cue.end - cursor) * 100))}}}")
    return "".join(parts).strip()


def segments_in_window(
    segments: list[TranscriptSegment], start: float, end: float, *, pad: float = 0.05
) -> list[TranscriptSegment]:
    """Segments overlapping ``[start, end]``."""
    return [s for s in segments if s.end > start + pad and s.start < end - pad]


def build_cues(
    segments: list[TranscriptSegment],
    clip_start: float,
    clip_end: float,
    style: SubtitleStyle,
) -> list[Cue]:
    """Convert absolute-time segments into clip-relative cues."""
    cues: list[Cue] = []
    for segment in segments:
        start = max(segment.start, clip_start)
        end = min(segment.end, clip_end)
        if end - start < 0.15 or not segment.text.strip():
            continue
        cue = Cue(
            start - clip_start,
            end - clip_start,
            _escape(segment.text),
            list(segment.words or []),
        )
        cues.extend(_split_long_cue(cue, style))
    cues.sort(key=lambda c: c.start)
    # Remove overlaps so libass does not stack two lines on top of each other.
    for i in range(len(cues) - 1):
        if cues[i].end > cues[i + 1].start:
            cues[i].end = max(cues[i].start + 0.1, cues[i + 1].start)
    return [c for c in cues if c.end > c.start]


def render_ass(
    segments: list[TranscriptSegment],
    clip_start: float,
    clip_end: float,
    *,
    width: int,
    height: int,
    style: SubtitleStyle | None = None,
) -> str:
    style = style or SubtitleStyle()
    cues = build_cues(segments, clip_start, clip_end, style)
    lines = [
        ASS_HEADER.format(
            width=width,
            height=height,
            font=style.font,
            font_size=style.font_size,
            primary=style.primary_colour,
            secondary=style.secondary_colour,
            outline=style.outline_colour,
            back=style.back_colour,
            bold=-1 if style.bold else 0,
            outline_w=style.outline_width,
            shadow=style.shadow,
            margin_lr=style.margin_lr,
            margin_v=style.margin_v,
        )
    ]
    for cue in cues:
        text = (_karaoke_text(cue) if style.karaoke else None) or cue.text
        lines.append(
            f"Dialogue: 0,{_ass_time(cue.start)},{_ass_time(cue.end)},Default,,0,0,0,,{text}"
        )
    return "\n".join(lines) + "\n"


def write_ass(
    path: Path,
    segments: list[TranscriptSegment],
    clip_start: float,
    clip_end: float,
    *,
    width: int,
    height: int,
    style: SubtitleStyle | None = None,
) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        render_ass(segments, clip_start, clip_end, width=width, height=height, style=style),
        encoding="utf-8",
    )
    return path


def style_from_settings(settings) -> SubtitleStyle:  # noqa: ANN001 - Settings
    sub = settings.subtitles
    return SubtitleStyle(
        font=sub.font,
        font_size=sub.font_size,
        primary_colour=sub.primary_colour,
        secondary_colour=sub.secondary_colour,
        outline_colour=sub.outline_colour,
        back_colour=sub.back_colour,
        bold=sub.bold,
        outline_width=sub.outline_width,
        shadow=sub.shadow,
        margin_lr=sub.margin_lr,
        margin_v=sub.margin_v,
        max_chars_per_line=sub.max_chars_per_line,
        max_lines=sub.max_lines,
        karaoke=sub.karaoke,
    )
