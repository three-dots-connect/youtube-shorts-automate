"""End-to-end API tests: upload -> worker -> clips -> download."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.config import get_settings
from app.core import db
from app.main import create_app
from app.services.llm.mock import MockProvider
from app.worker import process_job

AUTH = {"Authorization": "Bearer test-token"}


@pytest.fixture()
def client() -> TestClient:
    with TestClient(create_app()) as c:
        yield c


def _upload(client: TestClient, video: Path, **fields):
    data = {"mode": "auto", "count": "2", "min_duration": "5", "max_duration": "20"}
    data.update(fields)
    with video.open("rb") as fh:
        return client.post(
            "/api/jobs/upload",
            headers=AUTH,
            files={"file": (video.name, fh, "video/mp4")},
            data=data,
        )


def test_health(client: TestClient):
    r = client.get("/api/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok"
    assert body["ffmpeg"] is True


def test_auth_required(client: TestClient):
    assert client.get("/api/jobs").status_code == 401
    assert client.get("/api/jobs", headers={"Authorization": "Bearer nope"}).status_code == 401


def test_upload_rejects_bad_extension(client: TestClient, tmp_path: Path):
    bad = tmp_path / "notes.txt"
    bad.write_text("hello")
    r = _upload(client, bad)
    assert r.status_code in (400, 422)


def test_upload_creates_queued_job(client: TestClient, sample_video: Path):
    r = _upload(client, sample_video)
    assert r.status_code in (201, 202), r.text
    job = r.json()
    assert job["status"] == "queued"
    assert job["source_type"] == "upload"
    assert job["settings"]["count"] == 2

    listed = client.get("/api/jobs", headers=AUTH).json()
    assert any(j["id"] == job["id"] for j in listed["jobs"])


def test_duplicate_upload_is_deduplicated(client: TestClient, sample_video: Path):
    first = _upload(client, sample_video).json()
    second = _upload(client, sample_video)
    assert second.status_code == 409
    assert first["id"] in second.text


def test_url_job_requires_rights_confirmation(client: TestClient):
    r = client.post(
        "/api/jobs/url",
        headers=AUTH,
        json={"url": "https://example.com/video", "confirm_rights": False},
    )
    assert r.status_code in (400, 422)
    assert "confirm_rights" in r.text


def test_full_pipeline_via_worker(client: TestClient, sample_video: Path):
    job = _upload(client, sample_video, count="2").json()
    settings = get_settings()
    provider = MockProvider(duration=12.0)

    result = process_job(job["id"], settings=settings, provider=provider)

    assert result["status"] == "completed", result
    stored = db.get_job(job["id"])
    assert stored["status"] == "completed"
    assert stored["progress"] == 1.0

    clips = client.get(f"/api/jobs/{job['id']}/clips", headers=AUTH)
    assert clips.status_code == 200
    clip_list = clips.json()
    assert len(clip_list) >= 1
    clip = clip_list[0]
    assert clip["duration"] > 0
    assert clip["width"] == 1080 and clip["height"] == 1920

    dl = client.get(f"/api/clips/{clip['id']}/download", headers=AUTH)
    assert dl.status_code == 200
    assert dl.headers["content-type"].startswith("video/")
    assert len(dl.content) > 10_000

    sub = client.get(f"/api/clips/{clip['id']}/subtitle", headers=AUTH)
    assert sub.status_code == 200
    assert "[Events]" in sub.text

    transcript = client.get(f"/api/jobs/{job['id']}/transcript", headers=AUTH).json()
    assert transcript["segments"]
    assert transcript["duration"] > 0

    logs = client.get(f"/api/jobs/{job['id']}/logs", headers=AUTH).json()
    assert logs


def test_usage_endpoint(client: TestClient):
    r = client.get("/api/usage", headers=AUTH)
    assert r.status_code == 200
    body = r.json()
    assert "totals" in body
    assert "budget" in body


def test_cron_run(client: TestClient):
    r = client.post("/api/cron/run", headers={"Authorization": "Bearer cron-token"})
    assert r.status_code == 200
    assert "requeued" in r.json()
    runs = client.get("/api/cron/runs", headers=AUTH).json()
    assert runs


def test_delete_job(client: TestClient, sample_video: Path):
    job = _upload(client, sample_video).json()
    assert client.delete(f"/api/jobs/{job['id']}", headers=AUTH).status_code == 204
    assert client.get(f"/api/jobs/{job['id']}", headers=AUTH).status_code == 404


def test_instruction_mode_job(client: TestClient, sample_video: Path):
    job = _upload(
        client,
        sample_video,
        mode="instruction",
        instruction="Find the part where the tone changes",
        count="1",
    ).json()
    assert job["mode"] == "instruction"
    assert job["instruction"]


def test_settings_accept_bool_subtitles_and_auto_framing(client, sample_video):
    """Regression: the dashboard sends `subtitles: true` and `framing_mode: "auto"`."""
    payload = {"settings": {"subtitles": True, "video": {"framing_mode": "auto"}}}
    with sample_video.open("rb") as fh:
        response = client.post(
            "/api/jobs/upload",
            headers=AUTH,
            files={"file": ("clip.mp4", fh, "video/mp4")},
            data={"settings": json.dumps(payload["settings"])},
        )
    assert response.status_code == 201, response.text
    body = response.json()
    assert body["status"] == "queued"


def test_url_job_accepts_bool_subtitles_and_auto_framing(client):
    payload = {
        "url": "https://example.com/video.mp4",
        "confirm_rights": True,
        "settings": {"subtitles": True, "video": {"framing_mode": "auto"}},
    }
    response = client.post("/api/jobs/url", headers=AUTH, json=payload)
    assert response.status_code == 201, response.text


def test_list_jobs_includes_attempts_and_clip_count(client, tmp_path):
    from app.core import db

    db.init_db()
    video = tmp_path / "v.mp4"
    video.write_bytes(b"x")
    job = db.create_job(
        job_id="job-attempts-1",
        mode="auto",
        source_type="upload",
        source_path=str(video),
        settings={},
    )
    db.update_job(job["id"], status="completed", attempts=2)
    db.add_clip(
        {
            "job_id": job["id"],
            "idx": 1,
            "start_time": 0.0,
            "end_time": 10.0,
            "file_path": str(tmp_path / "c1.mp4"),
            "title": "t",
            "description": "d",
            "hashtags": ["#a"],
            "transcript": "tr",
            "width": 1080,
            "height": 1920,
            "duration": 10.0,
            "size_bytes": 10,
        }
    )

    resp = client.get("/api/jobs", headers=AUTH)
    assert resp.status_code == 200
    item = next(j for j in resp.json()["jobs"] if j["id"] == job["id"])
    assert item["attempts"] == 2
    assert item["clip_count"] == 1
    assert item["clips"] == []
