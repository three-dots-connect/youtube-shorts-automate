"""Rendering pipeline tests: subtitle generation, framing, real ffmpeg render."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest

from app.config import get_settings
from app.models.schemas import ClipSuggestion, TranscriptResult, TranscriptSegment
from app.services import clips, framing, render, subtitles
from app.services.ffmpeg_runner import probe


@pytest.fixture(scope="module")
def sample_video(tmp_path_factory) -> Path:
    """A 12s 640x360 clip with a tone, generated once per module."""
    out = tmp_path_factory.mktemp("media") / "sample.mp4"
    subprocess.run(
        [
            get_settings().ffmpeg,
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-f",
            "lavfi",
            "-i",
            "testsrc2=size=640x360:rate=30:duration=12",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=440:duration=12",
            "-c:v",
            "libx264",
            "-preset",
            "ultrafast",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            "-shortest",
            str(out),
        ],
        check=True,
    )
    return out


def _segments() -> list[TranscriptSegment]:
    return [
        TranscriptSegment(id=0, start=0.0, end=3.0, text="This is the first sentence of the clip."),
        TranscriptSegment(
            id=1, start=3.0, end=6.0, text="Here is the second sentence with more words in it."
        ),
        TranscriptSegment(id=2, start=6.0, end=9.0, text="And the third one closes the thought."),
    ]


# --------------------------------------------------------------------------- subtitles


def test_style_from_settings_uses_configured_font():
    style = subtitles.style_from_settings(get_settings())
    assert style.font
    assert style.font_size > 0
    assert style.primary_colour.startswith("&H")


def test_escape_strips_ass_override_braces():
    assert subtitles._escape("hello {\\an8} world") == "hello (\\\\an8) world"


def test_wrap_text_respects_limits():
    lines = subtitles.wrap_text("one two three four", max_chars=10, max_lines=2)
    assert lines == ["one two", "three four"]
    assert all(len(line) <= 10 for line in lines)


def test_write_ass_produces_relative_cues(tmp_path: Path):
    path = tmp_path / "clip_01.ass"
    subtitles.write_ass(
        path,
        _segments(),
        clip_start=3.0,
        clip_end=9.0,
        width=1080,
        height=1920,
        style=subtitles.style_from_settings(get_settings()),
    )
    text = path.read_text(encoding="utf-8")
    assert "PlayResX: 1080" in text
    assert "PlayResY: 1920" in text
    dialogues = [line for line in text.splitlines() if line.startswith("Dialogue:")]
    assert len(dialogues) == 3  # long middle segment is split into two cues
    assert "0:00:00.00" in dialogues[0]
    assert "0:00:06.00" in dialogues[-1]
    assert "first sentence" not in text  # outside the clip window


def test_segments_in_window_excludes_outside(tmp_path: Path):
    kept = subtitles.segments_in_window(_segments(), 3.0, 9.0)
    assert [s.id for s in kept] == [1, 2]


# --------------------------------------------------------------------------- framing


def test_plan_crop_wide_source_crops_sides():
    plan = framing.plan_crop(1920, 1080, 1080, 1920)
    assert plan.height == 1080
    assert plan.width == pytest.approx(1080 * 1080 / 1920, abs=2)
    assert plan.x == (1920 - plan.width) // 2
    assert plan.mode == "center"


def test_plan_crop_face_anchor_moves_window():
    plan = framing.plan_crop(1920, 1080, 1080, 1920, face_centre=(0.15, 0.5))
    assert plan.x == 0  # clamped to the left edge
    assert plan.mode == "face"


def test_plan_crop_matching_aspect_is_full_frame():
    plan = framing.plan_crop(1080, 1920, 1080, 1920)
    assert plan.is_full_frame


def test_plan_crop_tall_source_crops_top_bottom():
    plan = framing.plan_crop(1080, 1920, 1920, 1080)
    assert plan.width == 1080
    assert plan.height == pytest.approx(1080 * 1080 / 1920, abs=2)


# --------------------------------------------------------------------------- filter graph


def _request(sample_video: Path, **overrides) -> render.RenderRequest:
    media = probe(sample_video)
    kwargs = dict(
        source=sample_video,
        output=sample_video.parent / "out.mp4",
        start=0.0,
        end=6.0,
        media=media,
        subtitle_path=None,
        width=1080,
        height=1920,
        framing_mode="crop",
        speaker_aware=False,
        preset="ultrafast",
        crf=28,
        fps=30,
        audio_bitrate="128k",
        audio_sample_rate=48000,
        loudnorm=True,
    )
    kwargs.update(overrides)
    return render.RenderRequest(**kwargs)


def test_video_chain_crop_mode(sample_video: Path):
    graph, label = render._video_chain(_request(sample_video))
    assert "crop=" in graph
    assert "scale=1080:1920" in graph
    assert label == "[v]"


def test_video_chain_pad_mode_uses_blur_background(sample_video: Path):
    graph, _ = render._video_chain(_request(sample_video, framing_mode="pad"))
    assert "boxblur" in graph
    assert "overlay" in graph


def test_build_command_has_required_flags(sample_video: Path):
    cmd = render.build_command(_request(sample_video))
    joined = " ".join(cmd)
    assert "-c:v libx264" in joined
    assert "-pix_fmt yuv420p" in joined
    assert "+faststart" in joined
    assert "-ss 0.000" in joined


# --------------------------------------------------------------------------- end to end


def test_render_plan_end_to_end(sample_video: Path, tmp_path: Path):
    media = probe(sample_video)
    transcript = TranscriptResult(
        language="en",
        duration=media.duration,
        segments=_segments(),
        model="test",
    )
    plan = ClipSuggestion(
        start_time=0.0,
        end_time=6.0,
        topic="intro",
        transcript="This is the first sentence of the clip.",
        suggested_title="A clean intro",
        opening_hook="This is the first sentence",
        reason_for_selection="Strong opening.",
        estimated_duration=6.0,
    )
    out_dir = tmp_path / "job"
    rendered = clips.render_plan(
        plan,
        source=sample_video,
        media=media,
        transcript=transcript,
        out_dir=out_dir,
        index=1,
        settings=get_settings(),
        provider=None,
    )
    assert rendered.path.exists()
    assert rendered.path.stat().st_size > 10_000
    info = probe(rendered.path)
    assert (info.width, info.height) == (1080, 1920)
    assert info.duration == pytest.approx(6.0, abs=0.4)
    assert info.has_audio
    assert rendered.subtitle_path is not None and rendered.subtitle_path.exists()
    sidecar = json.loads((out_dir / "clip_01.json").read_text())
    assert sidecar["metadata"]["title"] == "A clean intro"
    assert sidecar["start"] == 0.0
