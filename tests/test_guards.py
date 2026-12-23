"""Guard-rail tests: quota enforcement, path safety, token separation, worker failures."""

from __future__ import annotations

import uuid

import pytest

from app.config import get_settings
from app.core import db, security
from app.core.errors import AuthFailure, NotFound, QuotaExceeded, ValidationFailure
from app.services import usage
from app.services.llm.mock import MockProvider


def _settings(**overrides):
    return get_settings().model_copy(update=overrides)


def test_llm_budget_guard_blocks_when_exceeded():
    settings = _settings(monthly_llm_token_budget=1000, quota_guard_enabled=True)
    db.record_usage(provider="groq", kind=usage.KIND_LLM_TOKENS, units=900, model="m")
    with pytest.raises(QuotaExceeded) as exc:
        usage.ensure_llm_budget(500, settings=settings)
    assert "budget" in str(exc.value).lower()


def test_audio_budget_guard_blocks_when_exceeded():
    settings = _settings(monthly_audio_second_budget=60, quota_guard_enabled=True)
    db.record_usage(provider="groq", kind=usage.KIND_AUDIO_SECONDS, units=55, model="m")
    with pytest.raises(QuotaExceeded):
        usage.ensure_audio_budget(30, settings=settings)


def test_budget_guard_disabled_when_zero():
    settings = _settings(monthly_llm_token_budget=0, quota_guard_enabled=False)
    usage.ensure_llm_budget(10_000_000, settings=settings)  # must not raise


def test_safe_join_blocks_traversal(tmp_path):
    base = tmp_path / "base"
    base.mkdir()
    assert security.safe_join(base, "a", "b.mp4") == (base / "a" / "b.mp4").resolve()
    with pytest.raises(ValidationFailure):
        security.safe_join(base, "..", "etc", "passwd")


def test_cron_token_is_not_an_api_token():
    settings = _settings(api_token="api-token", cron_token="cron-token")
    with pytest.raises(AuthFailure):
        security.check_token(settings.api_token, "cron-token", settings=settings)
    with pytest.raises(AuthFailure):
        security.check_token(settings.cron_token, "api-token", settings=settings, scope="cron")
    security.check_token(settings.api_token, "api-token", settings=settings)
    security.check_token(settings.cron_token, "cron-token", settings=settings, scope="cron")


def test_worker_pauses_job_on_quota_error(monkeypatch):
    from app import worker
    from app.services import pipeline

    job_id = db.create_job(
        job_id=uuid.uuid4().hex,
        mode="auto",
        source_type="upload",
        source_path="storage/uploads/missing.mp4",
        settings={"count": 1},
    )["id"]

    def _boom(*args, **kwargs):
        raise QuotaExceeded("Monthly LLM token budget exhausted.")

    monkeypatch.setattr(pipeline, "run_job", _boom)
    worker.process_job(job_id, settings=get_settings(), provider=MockProvider())

    job = db.get_job(job_id)
    assert job["status"] == "paused"
    assert "budget" in (job["error"] or "").lower()


def test_worker_marks_job_failed_on_processing_error(monkeypatch):
    from app import worker
    from app.services import pipeline

    job_id = db.create_job(
        job_id=uuid.uuid4().hex,
        mode="auto",
        source_type="upload",
        source_path="storage/uploads/missing.mp4",
        settings={"count": 1},
    )["id"]

    def _boom(*args, **kwargs):
        raise NotFound("Source file is missing.")

    monkeypatch.setattr(pipeline, "run_job", _boom)
    worker.process_job(job_id, settings=get_settings(), provider=MockProvider())

    job = db.get_job(job_id)
    assert job["status"] == "failed"
    assert "missing" in (job["error"] or "").lower()


def test_rate_limited_job_is_requeued_then_fails(tmp_path, monkeypatch):
    from app.core import db
    from app.core.errors import RateLimited
    from app.worker import process_job

    def boom(*args, **kwargs):
        raise RateLimited("groq rate limited")

    monkeypatch.setattr("app.services.pipeline.run_job", boom)
    job = db.create_job(
        job_id="job_rate",
        mode="auto",
        source_type="upload",
        source_path=str(tmp_path / "x.mp4"),
        settings={},
    )
    job_id = job["id"]

    statuses = []
    for _ in range(3):
        claimed = db.claim_next_job("w1")
        assert claimed is not None
        process_job(claimed["id"], settings=get_settings(), provider=object())
        statuses.append(db.get_job(job_id)["status"])

    assert statuses == ["queued", "queued", "failed"]
    assert "rate" in (db.get_job(job_id)["error"] or "").lower()
