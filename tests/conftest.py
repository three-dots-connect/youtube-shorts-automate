"""Shared pytest fixtures.

The environment is configured *before* application modules are imported so the
cached settings singleton points at an isolated temporary storage root.
"""

from __future__ import annotations

import os
import tempfile
from pathlib import Path

_TMP_ROOT = Path(tempfile.mkdtemp(prefix="shorts-agent-tests-"))

os.environ.setdefault("APP_ENV", "local")
os.environ["STORAGE_ROOT"] = str(_TMP_ROOT)
os.environ["GROQ_API_KEY"] = ""
os.environ["ALLOW_MOCK_AI"] = "true"
os.environ["QUOTA_GUARD_ENABLED"] = "false"
os.environ["LOG_LEVEL"] = "WARNING"
os.environ["API_TOKEN"] = "test-token"
os.environ["WORKER_TOKEN"] = "worker-token"
os.environ["CRON_TOKEN"] = "cron-token"

import pytest  # noqa: E402

from app.config import get_settings, reset_settings_cache  # noqa: E402
from app.core import db  # noqa: E402


@pytest.fixture(scope="session", autouse=True)
def _configured() -> None:
    reset_settings_cache()
    settings = get_settings()
    settings.ensure_dirs()
    db.init_db()


@pytest.fixture(autouse=True)
def _clean_state():
    """Give every test an empty database so jobs never leak between tests."""
    db.init_db()
    with db.connect() as conn:
        for table in (
            "clips",
            "job_logs",
            "jobs",
            "transcripts",
            "usage_events",
            "scheduled_runs",
        ):
            conn.execute(f"DELETE FROM {table}")  # noqa: S608 - fixed table names
    yield


@pytest.fixture()
def settings():
    return get_settings()


@pytest.fixture()
def storage_root() -> Path:
    return get_settings().storage_root


@pytest.fixture()
def sample_video(tmp_path: Path) -> Path:
    """Generate a small 12s test video with a tone, using the bundled FFmpeg."""
    import subprocess

    settings = get_settings()
    out = tmp_path / "sample.mp4"
    subprocess.run(  # noqa: S603
        [
            settings.ffmpeg,
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-f",
            "lavfi",
            "-i",
            "testsrc=size=640x360:rate=25:duration=12",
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
        capture_output=True,
    )
    return out
