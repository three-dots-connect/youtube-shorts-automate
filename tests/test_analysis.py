"""Tests for highlight detection, window finalisation and metadata generation."""

from __future__ import annotations

import pytest

from app.models.schemas import (
    ClipSuggestion,
    HighlightAnalysis,
    InstructionSelection,
    TranscriptResult,
    TranscriptSegment,
)
from app.services import analysis, metadata
from app.services.llm.base import LLMError
from app.services.llm.mock import MockProvider


def make_transcript(duration: float = 600.0, step: float = 6.0) -> TranscriptResult:
    segments: list[TranscriptSegment] = []
    t = 0.0
    i = 0
    while t < duration:
        segments.append(
            TranscriptSegment(
                start=round(t, 2),
                end=round(min(t + step, duration), 2),
                text=f"Sentence number {i} about topic {i % 4}.",
            )
        )
        t += step
        i += 1
    return TranscriptResult(
        language="en",
        duration=duration,
        segments=segments,
        text=" ".join(s.text for s in segments),
        model="mock-whisper",
    )


# ------------------------------------------------------------------ geometry
def test_snap_start_and_end_to_segment_boundaries():
    segments = make_transcript(60, 6).segments
    assert analysis.snap_start(6.4, segments) == pytest.approx(6.0)
    assert analysis.snap_end(29.2, segments) == pytest.approx(30.0)


def test_snap_ignores_far_boundaries():
    segments = make_transcript(600, 30).segments
    assert analysis.snap_start(15.0, segments) == pytest.approx(15.0)
    assert analysis.snap_end(15.0, segments) == pytest.approx(15.0)


def test_finalise_window_trims_overlong_clip_to_sentence_boundary():
    segments = make_transcript(600, 6).segments
    start, end = analysis.finalise_window(
        10, 200, segments, min_duration=30, max_duration=60, total_duration=600
    )
    assert end - start <= 60
    assert start == pytest.approx(12.0)
    assert end == pytest.approx(72.0)


def test_finalise_window_extends_short_clip():
    segments = make_transcript(600, 6).segments
    start, end = analysis.finalise_window(
        100, 110, segments, min_duration=30, max_duration=60, total_duration=600
    )
    assert end - start >= 30
    assert end - start <= 60


def test_finalise_window_clamps_to_video_bounds():
    segments = make_transcript(120, 6).segments
    start, end = analysis.finalise_window(
        110, 500, segments, min_duration=30, max_duration=60, total_duration=120
    )
    assert 0 <= start < end <= 120


def test_transcript_slice_is_verbatim():
    segments = make_transcript(60, 6).segments
    text = analysis.transcript_slice(segments, 6, 18)
    assert text == "Sentence number 1 about topic 1. Sentence number 2 about topic 2."


def test_dedupe_clips_drops_heavy_overlap():
    a = ClipSuggestion(start_time=0, end_time=40, topic="a", transcript="x")
    b = ClipSuggestion(start_time=10, end_time=50, topic="b", transcript="y")
    c = ClipSuggestion(start_time=100, end_time=140, topic="c", transcript="z")
    kept = analysis.dedupe_clips([a, b, c])
    assert [clip.topic for clip in kept] == ["a", "c"]


def test_chunk_segments_splits_long_transcripts():
    segments = make_transcript(1800, 6).segments
    windows = analysis.chunk_segments(segments, window_seconds=600, overlap_seconds=20)
    assert len(windows) == 4
    assert windows[0][0].start == 0
    assert windows[-1][-1].end == pytest.approx(1800)
    assert windows[1][0].start < windows[0][-1].end


def test_chunk_segments_keeps_short_transcript_whole():
    segments = make_transcript(120, 6).segments
    assert len(analysis.chunk_segments(segments)) == 1


# ------------------------------------------------------------------ Mode A
async def test_analyze_transcript_replaces_llm_quotes_with_real_transcript():
    transcript = make_transcript(600)
    provider = MockProvider(duration=600)
    result = await analysis.analyze_transcript(
        transcript,
        provider=provider,
        request=analysis.AnalysisRequest(count=3, min_duration=30, max_duration=60),
    )
    assert isinstance(result, HighlightAnalysis)
    assert len(result.clips) == 3
    for clip in result.clips:
        assert 30 <= clip.duration <= 60
        assert clip.transcript.startswith("Sentence number")
        assert "Welcome back to the channel" not in clip.transcript


async def test_analyze_transcript_rejects_empty_transcript():
    empty = TranscriptResult(language="en", duration=0, segments=[], text="", model="mock")
    with pytest.raises(ValueError):
        await analysis.analyze_transcript(empty, provider=MockProvider())


async def test_analyze_transcript_handles_long_video_in_windows():
    transcript = make_transcript(1800)
    provider = MockProvider(duration=1800)
    result = await analysis.analyze_transcript(
        transcript,
        provider=provider,
        request=analysis.AnalysisRequest(count=4, min_duration=30, max_duration=60),
    )
    assert len(provider.calls) == 4  # one call per window
    assert 1 <= len(result.clips) <= 4


async def test_analyze_transcript_discards_clips_outside_duration_window():
    transcript = make_transcript(600)
    bad = HighlightAnalysis(
        video_summary="s",
        main_topics=[],
        clips=[
            ClipSuggestion(start_time=10, end_time=12, topic="tiny", transcript="x"),
            ClipSuggestion(start_time=100, end_time=400, topic="huge", transcript="y"),
        ],
    )
    provider = MockProvider(responses=[bad])
    result = await analysis.analyze_transcript(
        transcript,
        provider=provider,
        request=analysis.AnalysisRequest(count=5, min_duration=30, max_duration=60),
    )
    # "tiny" is extended to the minimum duration, "huge" is trimmed to the maximum.
    assert len(result.clips) == 2
    for clip in result.clips:
        assert 29.5 <= clip.duration <= 60


# ------------------------------------------------------------------ Mode B
async def test_select_from_instruction_returns_snapped_window():
    transcript = make_transcript(600)
    provider = MockProvider(duration=600)
    selection = await analysis.select_from_instruction(
        transcript, "the part about topic 2", provider=provider
    )
    assert isinstance(selection, InstructionSelection)
    assert selection.found is True
    assert 30 <= selection.end_time - selection.start_time <= 60
    assert selection.matched_quote.startswith("Sentence number")


async def test_select_from_instruction_reports_not_found():
    transcript = make_transcript(120)
    not_found = InstructionSelection(found=False, reason="not present")
    provider = MockProvider(responses=[not_found])
    selection = await analysis.select_from_instruction(
        transcript, "a topic that never appears", provider=provider
    )
    assert selection.found is False


async def test_select_from_instruction_requires_instruction():
    with pytest.raises(ValueError):
        await analysis.select_from_instruction(make_transcript(60), "   ", provider=MockProvider())


# ---------------------------------------------------------------- metadata
async def test_generate_metadata_uses_llm():
    clip = ClipSuggestion(start_time=0, end_time=40, topic="agents", transcript="text")
    result = await metadata.generate_metadata(clip, provider=MockProvider())
    assert result.title
    assert result.hashtags


async def test_generate_metadata_falls_back_on_llm_error():
    clip = ClipSuggestion(
        start_time=0,
        end_time=40,
        topic="agent design",
        transcript="Keep the action surface small and log every tool call.",
        suggested_title="Keep the action surface small",
    )
    result = await metadata.generate_metadata(
        clip, provider=MockProvider(responses=[LLMError("boom")])
    )
    assert result.title == "Keep the action surface small"
    assert "#shorts" in result.hashtags
    assert result.description.startswith("Keep the action surface")


def test_fallback_metadata_truncates_long_title():
    clip = ClipSuggestion(
        start_time=0, end_time=40, topic="x", transcript="y", suggested_title="A" * 100
    )
    result = metadata.fallback_metadata(clip)
    assert len(result.title) <= 70
    assert result.title.endswith("...")
