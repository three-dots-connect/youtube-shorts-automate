"""Milestone 1 tests: config, security, database, health API."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.config import Settings, get_settings, resolve_binary
from app.core import db
from app.core.errors import AuthFailure, Forbidden, ValidationFailure
from app.core.security import (
    check_token,
    constant_time_equals,
    safe_join,
    sanitize_filename,
    validate_extension,
)
from app.main import create_app

AUTH = {"Authorization": "Bearer test-token"}
from app.models.schemas import ClipMetadata, JobSettings


# --------------------------------------------------------------------- config
def test_settings_defaults_are_sane() -> None:
    settings = get_settings()
    assert settings.shorts.count == 5
    assert settings.shorts.min_duration == 30
    assert settings.shorts.max_duration == 60
    assert settings.shorts.aspect_ratio == "9:16"
    assert settings.video.width == 1080
    assert settings.video.height == 1920


def test_ffmpeg_and_ffprobe_resolve() -> None:
    settings = get_settings()
    assert Path(settings.ffmpeg).is_file()
    assert Path(settings.ffprobe).is_file()


def test_resolve_binary_missing_raises() -> None:
    with pytest.raises(FileNotFoundError):
        resolve_binary("definitely-not-a-binary-xyz")


def test_job_settings_rejects_inverted_durations() -> None:
    with pytest.raises(ValueError):
        JobSettings(min_duration=60, max_duration=30)


def test_env_nested_override(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SHORTS__COUNT", "3")
    monkeypatch.setenv("SUBTITLES__FONT_SIZE", "40")
    settings = Settings()
    assert settings.shorts.count == 3
    assert settings.subtitles.font_size == 40


# ------------------------------------------------------------------- security
@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("../../etc/passwd", "passwd"),
        ("my video (final).mp4", "my_video_final.mp4"),
        ("...hidden.mov", "hidden.mov"),
        ("", "file"),
        ("a" * 300 + ".mp4", "a" * 120 + ".mp4"),
    ],
)
def test_sanitize_filename(raw: str, expected: str) -> None:
    assert sanitize_filename(raw) == expected


def test_safe_join_blocks_traversal(tmp_path: Path) -> None:
    ok = safe_join(tmp_path, "sub", "file.mp4")
    assert ok.parent == (tmp_path / "sub").resolve()
    with pytest.raises(ValidationFailure):
        safe_join(tmp_path, "../escape.mp4")


def test_validate_extension() -> None:
    assert validate_extension("clip.MP4") == ".mp4"
    with pytest.raises(ValidationFailure):
        validate_extension("malware.exe")


def test_constant_time_equals() -> None:
    assert constant_time_equals("abc", "abc")
    assert not constant_time_equals("abc", "abd")
    assert not constant_time_equals(None, "abc")


def test_check_token_enforced_when_configured() -> None:
    settings = get_settings()
    with pytest.raises(AuthFailure):
        check_token("secret", "wrong", settings=settings)
    check_token("secret", "secret", settings=settings)


def test_check_token_blocks_anonymous_in_prod() -> None:
    prod = Settings(app_env="prod", allow_anonymous_local=False)
    with pytest.raises(Forbidden):
        check_token(None, None, settings=prod)


# ------------------------------------------------------------------- database
def test_job_lifecycle() -> None:
    job = db.create_job(
        job_id="job-test-1",
        mode="auto",
        source_type="upload",
        settings={"count": 2},
        source_path="/tmp/x.mp4",
        dedupe_key="dedupe-1",
    )
    assert job["status"] == "queued"
    assert job["settings"] == {"count": 2}

    db.update_job("job-test-1", status="running", stage="transcribe", progress=0.4)
    refreshed = db.get_job("job-test-1")
    assert refreshed is not None
    assert refreshed["stage"] == "transcribe"
    assert refreshed["progress"] == 0.4

    assert db.find_active_job("dedupe-1") is not None
    db.update_job("job-test-1", status="completed")
    assert db.find_active_job("dedupe-1") is None


def test_claim_next_job_is_exclusive() -> None:
    db.create_job(job_id="job-claim-1", mode="auto", source_type="upload", settings={})
    claimed = db.claim_next_job("worker-a")
    assert claimed is not None
    assert claimed["status"] == "claimed"
    assert claimed["worker_id"] == "worker-a"
    # A second claim must not return the same job.
    second = db.claim_next_job("worker-b")
    assert second is None or second["id"] != claimed["id"]


def test_clip_roundtrip() -> None:
    db.create_job(job_id="job-clip-1", mode="auto", source_type="upload", settings={})
    db.add_clip(
        {
            "id": "clip-1",
            "job_id": "job-clip-1",
            "idx": 0,
            "start_time": 10.0,
            "end_time": 55.0,
            "duration": 45.0,
            "title": "Test",
            "hashtags": ["#ai", "#shorts"],
        }
    )
    clips = db.list_clips("job-clip-1")
    assert len(clips) == 1
    assert clips[0]["hashtags"] == ["#ai", "#shorts"]


def test_transcript_cache_roundtrip() -> None:
    db.save_transcript(
        source_key="key-1",
        source_path="/tmp/a.mp4",
        language="en",
        duration=12.0,
        model="whisper-large-v3-turbo",
        segments=[{"start": 0.0, "end": 2.0, "text": "hello"}],
        text="hello",
    )
    cached = db.get_transcript("key-1")
    assert cached is not None
    assert cached["segments"][0]["text"] == "hello"


def test_usage_accounting() -> None:
    db.record_usage(provider="groq", kind="llm_tokens", units=100, model="m")
    db.record_usage(provider="groq", kind="audio_seconds", units=30, model="w")
    totals = db.usage_totals(days=1)
    assert totals["llm_tokens"] >= 100
    assert totals["audio_seconds"] >= 30


# ----------------------------------------------------------------------- API
def test_health_endpoint() -> None:
    with TestClient(create_app()) as client:
        response = client.get("/api/health")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["ffmpeg"] is True
    assert body["ffprobe"] is True
    assert body["database"] is True
    assert body["storage_writable"] is True


def test_usage_endpoint() -> None:
    with TestClient(create_app()) as client:
        response = client.get("/api/usage", headers=AUTH)
    assert response.status_code == 200
    body = response.json()
    assert "budget" in body and "totals" in body
    assert body["budget"]["guard_enabled"] is False


# ------------------------------------------------------------------ metadata
def test_clip_metadata_normalises_hashtags() -> None:
    meta = ClipMetadata(title="t", description="d", hashtags="ai, #agents  shorts")
    assert meta.hashtags == ["#ai", "#agents", "#shorts"]


def test_json_helpers_extract_fenced_payload() -> None:
    from app.services.llm.base import extract_json_payload

    assert extract_json_payload('```json\n{"a": 1}\n```') == {"a": 1}
    assert extract_json_payload('Sure! {"a": {"b": 2}} hope that helps') == {"a": {"b": 2}}
    with pytest.raises(Exception):  # noqa: B017
        extract_json_payload("no json here")


def test_mock_provider_returns_valid_schema() -> None:
    import asyncio

    from app.models.schemas import HighlightAnalysis
    from app.services.llm.mock import MockProvider

    provider = MockProvider(duration=300)
    result = asyncio.run(provider.chat_json(system="s", user="u", schema=HighlightAnalysis))
    assert isinstance(result, HighlightAnalysis)
    assert result.clips
    assert all(c.end_time > c.start_time for c in result.clips)
    json.dumps(result.model_dump())  # must be serialisable
