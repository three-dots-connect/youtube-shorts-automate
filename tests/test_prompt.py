"""Tests for the prompt-to-clip feature (story, image, TTS, render)."""

from __future__ import annotations

import asyncio
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.core.errors import ValidationFailure
from app.main import create_app

AUTH = {"Authorization": "Bearer test-token"}


@pytest.fixture()
def client() -> TestClient:
    with TestClient(create_app()) as c:
        yield c


from app.services import imagegen, prompt_clip, story
from app.services.llm.mock import MockProvider


def test_generate_script_returns_story(settings):
    provider = MockProvider(duration=60.0)
    script = asyncio.run(
        story.generate_script(provider, "A missing index took down a flash sale", settings=settings)
    )
    assert script.title
    assert script.narration
    assert script.image_prompt
    assert script.hashtags and all(tag.startswith("#") for tag in script.hashtags)
    assert script.accent_color.startswith("#")


def test_generate_script_rejects_empty_situation(settings):
    provider = MockProvider(duration=60.0)
    with pytest.raises(ValidationFailure):
        asyncio.run(story.generate_script(provider, "   ", settings=settings))


def test_fallback_background_is_vertical(settings, tmp_path: Path):
    out = tmp_path / "bg.jpg"
    imagegen.draw_fallback_background(out, "#E4572E")
    assert out.exists()
    from PIL import Image

    with Image.open(out) as img:
        assert img.size == (imagegen.WIDTH, imagegen.HEIGHT)


def test_proportional_segments_cover_duration():
    segments = prompt_clip._proportional_segments(
        "One two three four five six seven eight nine ten eleven twelve",
        duration=12.0,
    )
    assert segments
    assert segments[0].start == 0.0
    assert segments[-1].end == pytest.approx(12.0, abs=0.01)
    for prev, nxt in zip(segments, segments[1:], strict=False):
        assert nxt.start >= prev.end - 0.01


def test_proportional_segments_handles_empty_text():
    assert prompt_clip._proportional_segments("", duration=10.0) == []


@pytest.mark.asyncio
async def test_build_prompt_clip_end_to_end(settings, tmp_path: Path, monkeypatch):
    provider = MockProvider(duration=30.0)

    def fake_background(prompt, out_path, **kwargs):
        imagegen.draw_fallback_background(Path(out_path), kwargs.get("accent_color") or "#1F6FEB")
        return Path(out_path)

    monkeypatch.setattr(imagegen, "generate_background", fake_background)

    result = await prompt_clip.build_prompt_clip(
        situation="A missing index took down a flash sale",
        settings=settings,
        provider=provider,
        out_dir=tmp_path / "job",
        job_id="testjob",
    )

    assert result.rendered.path.exists()
    assert result.rendered.path.stat().st_size > 0
    assert result.rendered.width == 1080
    assert result.rendered.height == 1920
    assert result.rendered.duration > 0
    assert result.segments
    assert result.script.title
    assert result.rendered.metadata.title == result.script.title


def test_prompt_job_api_creates_queued_job(client):
    response = client.post(
        "/api/jobs/prompt",
        headers=AUTH,
        json={"situation": "A missing database index took down a flash sale"},
    )
    assert response.status_code == 201, response.text
    body = response.json()
    assert body["source_type"] == "prompt"
    assert body["status"] == "queued"
    assert body["instruction"] == "A missing database index took down a flash sale"


def test_prompt_job_api_rejects_blank_situation(client):
    response = client.post("/api/jobs/prompt", headers=AUTH, json={"situation": "   "})
    assert response.status_code == 422
