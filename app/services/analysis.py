"""Content analysis: highlight detection (Mode A) and clip finalisation.

The LLM proposes candidate windows; deterministic code then snaps them to
sentence boundaries, enforces the duration window, removes overlaps and
replaces the model's quoted text with the *real* transcript slice so no
fabricated quotation can ever reach the output.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from app.config import Settings, get_settings
from app.core.async_utils import run_sync
from app.core.logging import get_logger
from app.models.schemas import (
    ClipSuggestion,
    HighlightAnalysis,
    InstructionSelection,
    TranscriptResult,
    TranscriptSegment,
)
from app.services import prompts
from app.services.llm.base import LLMProvider
from app.services.transcription import segments_to_text

log = get_logger(__name__)

# Prompt budget: ~24k chars ≈ 6k tokens, comfortably inside free-tier limits.
MAX_PROMPT_CHARS = 24_000
WINDOW_SECONDS = 600.0
WINDOW_OVERLAP_SECONDS = 20.0
SNAP_TOLERANCE = 6.0
MAX_OVERLAP_RATIO = 0.25


@dataclass(slots=True)
class AnalysisRequest:
    count: int = 5
    min_duration: float = 30.0
    max_duration: float = 60.0


# ------------------------------------------------------------------ geometry
def _clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


def snap_start(
    start: float, segments: list[TranscriptSegment], tolerance: float = SNAP_TOLERANCE
) -> float:
    """Move ``start`` to the nearest segment start within ``tolerance``."""
    if not segments:
        return start
    best = min(segments, key=lambda s: abs(s.start - start))
    return best.start if abs(best.start - start) <= tolerance else start


def snap_end(
    end: float, segments: list[TranscriptSegment], tolerance: float = SNAP_TOLERANCE
) -> float:
    """Move ``end`` to the nearest segment end within ``tolerance``."""
    if not segments:
        return end
    best = min(segments, key=lambda s: abs(s.end - end))
    return best.end if abs(best.end - end) <= tolerance else end


def finalise_window(
    start: float,
    end: float,
    segments: list[TranscriptSegment],
    *,
    min_duration: float,
    max_duration: float,
    total_duration: float,
) -> tuple[float, float]:
    """Snap a proposed window to sentence boundaries and fit the duration window."""
    total = total_duration or (segments[-1].end if segments else end)
    start = _clamp(start, 0.0, max(0.0, total - 1.0))
    end = _clamp(end, start + 1.0, total)

    start = snap_start(start, segments)
    end = snap_end(end, segments)

    # Too long -> trim the tail to the last sentence boundary inside the window.
    if end - start > max_duration:
        limit = start + max_duration
        candidates = [s.end for s in segments if start < s.end <= limit]
        end = max(candidates) if candidates else limit

    # Too short -> extend forward, then backwards.
    if end - start < min_duration:
        forward = [s.end for s in segments if end < s.end <= start + max_duration]
        if forward:
            end = max(forward)
        if end - start < min_duration:
            backward = [
                s.start for s in segments if s.start < start and end - s.start >= min_duration
            ]
            if backward:
                start = max(backward)

    start = _clamp(start, 0.0, max(0.0, total - 1.0))
    end = _clamp(end, start + 1.0, total)
    return round(start, 3), round(end, 3)


def transcript_slice(segments: list[TranscriptSegment], start: float, end: float) -> str:
    """Return the verbatim transcript text between ``start`` and ``end``."""
    parts = [
        seg.text.strip()
        for seg in segments
        if seg.end > start + 0.05 and seg.start < end - 0.05 and seg.text.strip()
    ]
    return " ".join(parts).strip()


def overlap_ratio(a: ClipSuggestion, b: ClipSuggestion) -> float:
    """Fraction of the shorter clip that overlaps the other."""
    inter = max(0.0, min(a.end_time, b.end_time) - max(a.start_time, b.start_time))
    if inter <= 0:
        return 0.0
    shorter = min(a.duration, b.duration) or 1.0
    return inter / shorter


def dedupe_clips(
    clips: list[ClipSuggestion], *, max_overlap: float = MAX_OVERLAP_RATIO
) -> list[ClipSuggestion]:
    """Drop clips that substantially overlap an already-kept clip."""
    kept: list[ClipSuggestion] = []
    for clip in sorted(clips, key=lambda c: c.start_time):
        if any(overlap_ratio(clip, other) > max_overlap for other in kept):
            log.debug("dropping overlapping clip %.1f-%.1f", clip.start_time, clip.end_time)
            continue
        kept.append(clip)
    return kept


def chunk_segments(
    segments: list[TranscriptSegment],
    *,
    window_seconds: float = WINDOW_SECONDS,
    overlap_seconds: float = WINDOW_OVERLAP_SECONDS,
) -> list[list[TranscriptSegment]]:
    """Split segments into overlapping time windows for long transcripts."""
    if not segments:
        return []
    total = segments[-1].end
    if total <= window_seconds:
        return [segments]

    windows: list[list[TranscriptSegment]] = []
    start = 0.0
    while start < total:
        end = min(start + window_seconds, total)
        window = [s for s in segments if s.end > start and s.start < end]
        if window:
            windows.append(window)
        if end >= total:
            break
        start = end - overlap_seconds
    return windows


# ------------------------------------------------------------------- prompts
def _build_highlight_prompt(
    segments: list[TranscriptSegment],
    *,
    duration: float,
    count: int,
    min_duration: float,
    max_duration: float,
    window_note: str = "",
) -> str:
    return prompts.HIGHLIGHT_USER.format(
        duration=duration,
        count=count,
        min_duration=min_duration,
        max_duration=max_duration,
        window_note=window_note,
        transcript=segments_to_text(segments, max_chars=MAX_PROMPT_CHARS),
    )


# ------------------------------------------------------------------ Mode A
async def analyze_transcript(
    transcript: TranscriptResult,
    *,
    provider: LLMProvider,
    request: AnalysisRequest | None = None,
    settings: Settings | None = None,
    job_id: str | None = None,
) -> HighlightAnalysis:
    """Detect highlight clips in a transcript (Mode A)."""
    settings = settings or get_settings()
    request = request or AnalysisRequest(
        count=settings.shorts.count,
        min_duration=settings.shorts.min_duration,
        max_duration=settings.shorts.max_duration,
    )
    segments = transcript.segments
    if not segments:
        raise ValueError("Cannot analyse an empty transcript")

    duration = transcript.duration or segments[-1].end
    windows = chunk_segments(segments)

    if len(windows) == 1:
        result = await provider.chat_json(
            system=prompts.HIGHLIGHT_SYSTEM,
            user=_build_highlight_prompt(
                segments,
                duration=duration,
                count=request.count,
                min_duration=request.min_duration,
                max_duration=request.max_duration,
            ),
            schema=HighlightAnalysis,
            job_id=job_id,
        )
        raw_clips = result.clips
        summary = result.video_summary
        topics = result.main_topics
    else:
        per_window = max(1, math.ceil(request.count * 1.5 / len(windows)))
        per_window_results: list[list[ClipSuggestion]] = []
        summary = ""
        topics: list[str] = []
        for index, window in enumerate(windows, start=1):
            note = (
                f"This is part {index} of {len(windows)} of a longer video; "
                f"the window covers {window[0].start:.0f}s to {window[-1].end:.0f}s."
            )
            log.info("analysing transcript window %s/%s", index, len(windows))
            result = await provider.chat_json(
                system=prompts.HIGHLIGHT_SYSTEM,
                user=_build_highlight_prompt(
                    window,
                    duration=duration,
                    count=per_window,
                    min_duration=request.min_duration,
                    max_duration=request.max_duration,
                    window_note=note,
                ),
                schema=HighlightAnalysis,
                job_id=job_id,
            )
            summary = summary or result.video_summary
            for topic in result.main_topics:
                if topic not in topics:
                    topics.append(topic)
            per_window_results.append(result.clips)

        # Round-robin across windows so early parts of the video do not dominate.
        raw_clips = []
        for rank in range(max((len(c) for c in per_window_results), default=0)):
            for clips in per_window_results:
                if rank < len(clips):
                    raw_clips.append(clips[rank])

    finalised = finalise_clips(
        raw_clips,
        segments=segments,
        total_duration=duration,
        min_duration=request.min_duration,
        max_duration=request.max_duration,
        limit=request.count,
    )
    if not finalised:
        raise ValueError(
            "The model did not return any usable clip. Try a longer video, a wider duration "
            "window, or a different model."
        )
    return HighlightAnalysis(video_summary=summary, main_topics=topics, clips=finalised)


def finalise_clips(
    raw_clips: list[ClipSuggestion],
    *,
    segments: list[TranscriptSegment],
    total_duration: float,
    min_duration: float,
    max_duration: float,
    limit: int,
) -> list[ClipSuggestion]:
    """Snap, fit, de-duplicate and cap the model's raw clip proposals."""
    prepared: list[ClipSuggestion] = []
    for clip in raw_clips:
        start, end = finalise_window(
            clip.start_time,
            clip.end_time,
            segments,
            min_duration=min_duration,
            max_duration=max_duration,
            total_duration=total_duration,
        )
        if end - start < min_duration - 0.5:
            log.debug("discarding clip shorter than min duration: %.1f-%.1f", start, end)
            continue
        verbatim = transcript_slice(segments, start, end)
        if not verbatim:
            continue
        prepared.append(
            ClipSuggestion(
                start_time=start,
                end_time=end,
                topic=clip.topic or "Highlight",
                transcript=verbatim,
                suggested_title=clip.suggested_title or clip.topic or "Highlight",
                opening_hook=clip.opening_hook or verbatim.split(".")[0][:120],
                reason_for_selection=clip.reason_for_selection or "",
                estimated_duration=round(end - start, 2),
            )
        )

    deduped = dedupe_clips(prepared)
    return deduped[:limit]


def analyze_transcript_sync(
    transcript: TranscriptResult,
    *,
    provider: LLMProvider,
    request: AnalysisRequest | None = None,
    settings: Settings | None = None,
    job_id: str | None = None,
) -> HighlightAnalysis:
    """Blocking wrapper around :func:`analyze_transcript`."""
    return run_sync(
        analyze_transcript(
            transcript,
            provider=provider,
            request=request,
            settings=settings,
            job_id=job_id,
        )
    )


# ------------------------------------------------------------------ Mode B
async def select_from_instruction(
    transcript: TranscriptResult,
    instruction: str,
    *,
    provider: LLMProvider,
    min_duration: float = 30.0,
    max_duration: float = 60.0,
    settings: Settings | None = None,
    job_id: str | None = None,
) -> InstructionSelection:
    """Locate the section of the video described by a natural-language instruction."""
    settings = settings or get_settings()
    instruction = (instruction or "").strip()
    if not instruction:
        raise ValueError("An instruction is required for instruction mode")

    segments = transcript.segments
    if not segments:
        raise ValueError("Cannot search an empty transcript")
    duration = transcript.duration or segments[-1].end

    system = prompts.INSTRUCTION_SYSTEM.format(min_duration=min_duration, max_duration=max_duration)
    selection = await provider.chat_json(
        system=system,
        user=prompts.INSTRUCTION_USER.format(
            duration=duration,
            instruction=instruction,
            transcript=segments_to_text(segments, max_chars=MAX_PROMPT_CHARS),
        ),
        schema=InstructionSelection,
        job_id=job_id,
    )

    if not selection.found:
        return selection

    start, end = finalise_window(
        selection.start_time,
        selection.end_time,
        segments,
        min_duration=min_duration,
        max_duration=max_duration,
        total_duration=duration,
    )
    verbatim = transcript_slice(segments, start, end)
    return InstructionSelection(
        found=True,
        start_time=start,
        end_time=end,
        topic=selection.topic or instruction[:80],
        matched_quote=verbatim[:300] or selection.matched_quote,
        reason=selection.reason,
        confidence=selection.confidence,
    )


def select_from_instruction_sync(
    transcript: TranscriptResult,
    instruction: str,
    *,
    provider: LLMProvider,
    min_duration: float = 30.0,
    max_duration: float = 60.0,
    settings: Settings | None = None,
    job_id: str | None = None,
) -> InstructionSelection:
    """Blocking wrapper around :func:`select_from_instruction`."""
    return run_sync(
        select_from_instruction(
            transcript,
            instruction,
            provider=provider,
            min_duration=min_duration,
            max_duration=max_duration,
            settings=settings,
            job_id=job_id,
        )
    )
