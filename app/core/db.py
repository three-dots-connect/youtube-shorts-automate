"""SQLite persistence layer.

A thin, explicit repository over the stdlib ``sqlite3`` driver.  No ORM is used
on purpose: the schema is small, queries stay readable, and the app has zero
extra dependencies to install on the free tier.
"""

from __future__ import annotations

import json
import sqlite3
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

from app.config import get_settings
from app.core.logging import get_logger

log = get_logger(__name__)

_SCHEMA = """
CREATE TABLE IF NOT EXISTS jobs (
    id            TEXT PRIMARY KEY,
    mode          TEXT NOT NULL,
    status        TEXT NOT NULL,
    stage         TEXT,
    progress      REAL NOT NULL DEFAULT 0,
    source_type   TEXT NOT NULL,
    source_url    TEXT,
    source_path   TEXT,
    instruction   TEXT,
    settings_json TEXT NOT NULL,
    result_json   TEXT,
    error         TEXT,
    dedupe_key    TEXT,
    attempts      INTEGER NOT NULL DEFAULT 0,
    worker_id     TEXT,
    created_at    TEXT NOT NULL,
    updated_at    TEXT NOT NULL,
    started_at    TEXT,
    finished_at   TEXT
);
CREATE INDEX IF NOT EXISTS idx_jobs_status ON jobs(status);
CREATE INDEX IF NOT EXISTS idx_jobs_dedupe ON jobs(dedupe_key);
CREATE INDEX IF NOT EXISTS idx_jobs_created ON jobs(created_at DESC);

CREATE TABLE IF NOT EXISTS clips (
    id            TEXT PRIMARY KEY,
    job_id        TEXT NOT NULL REFERENCES jobs(id) ON DELETE CASCADE,
    idx           INTEGER NOT NULL,
    start_time    REAL NOT NULL,
    end_time      REAL NOT NULL,
    duration      REAL NOT NULL,
    topic         TEXT,
    title         TEXT,
    description   TEXT,
    hashtags_json TEXT,
    opening_hook  TEXT,
    reason        TEXT,
    transcript    TEXT,
    file_path     TEXT,
    subtitle_path TEXT,
    thumbnail_path TEXT,
    width         INTEGER,
    height        INTEGER,
    size_bytes    INTEGER,
    status        TEXT NOT NULL DEFAULT 'pending',
    error         TEXT,
    created_at    TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_clips_job ON clips(job_id, idx);

CREATE TABLE IF NOT EXISTS transcripts (
    source_key    TEXT PRIMARY KEY,
    source_path   TEXT,
    language      TEXT,
    duration      REAL,
    model         TEXT,
    segments_json TEXT NOT NULL,
    text          TEXT NOT NULL,
    created_at    TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS usage_events (
    id        INTEGER PRIMARY KEY AUTOINCREMENT,
    ts        TEXT NOT NULL,
    provider  TEXT NOT NULL,
    kind      TEXT NOT NULL,
    model     TEXT,
    units     REAL NOT NULL,
    job_id    TEXT,
    meta_json TEXT
);
CREATE INDEX IF NOT EXISTS idx_usage_ts ON usage_events(ts);

CREATE TABLE IF NOT EXISTS job_logs (
    id      INTEGER PRIMARY KEY AUTOINCREMENT,
    job_id  TEXT NOT NULL,
    ts      TEXT NOT NULL,
    level   TEXT NOT NULL,
    message TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_job_logs_job ON job_logs(job_id, id);

CREATE TABLE IF NOT EXISTS scheduled_runs (
    id        INTEGER PRIMARY KEY AUTOINCREMENT,
    name      TEXT NOT NULL,
    ts        TEXT NOT NULL,
    status    TEXT NOT NULL,
    detail    TEXT
);
"""

# Job lifecycle: queued -> claimed -> running -> completed | failed | paused
ACTIVE_STATUSES = ("queued", "claimed", "running")
TERMINAL_STATUSES = ("completed", "failed", "paused", "cancelled")

_init_lock = threading.Lock()
_initialised: set[str] = set()


def utcnow() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def _db_file() -> Path:
    return get_settings().db_path


@contextmanager
def connect() -> Iterator[sqlite3.Connection]:
    """Yield a connection with row access by name and FK enforcement."""
    path = _db_file()
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path, timeout=30.0, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    try:
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA foreign_keys=ON")
        conn.execute("PRAGMA busy_timeout=30000")
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def init_db() -> None:
    """Create the schema once per database file."""
    path = str(_db_file())
    with _init_lock:
        if path in _initialised:
            return
        with connect() as conn:
            conn.executescript(_SCHEMA)
        _initialised.add(path)
        log.info("database initialised at %s", path)


def _row(row: sqlite3.Row | None) -> dict[str, Any] | None:
    return dict(row) if row is not None else None


def _json_load(value: str | None, default: Any) -> Any:
    if not value:
        return default
    try:
        return json.loads(value)
    except json.JSONDecodeError:
        return default


# --------------------------------------------------------------------- jobs
def create_job(
    *,
    job_id: str,
    mode: str,
    source_type: str,
    settings: dict[str, Any],
    source_url: str | None = None,
    source_path: str | None = None,
    instruction: str | None = None,
    dedupe_key: str | None = None,
    status: str = "queued",
) -> dict[str, Any]:
    now = utcnow()
    with connect() as conn:
        conn.execute(
            """INSERT INTO jobs (id, mode, status, progress, source_type, source_url,
                                 source_path, instruction, settings_json, dedupe_key,
                                 created_at, updated_at)
               VALUES (?,?,?,?,?,?,?,?,?,?,?,?)""",
            (
                job_id,
                mode,
                status,
                0.0,
                source_type,
                source_url,
                source_path,
                instruction,
                json.dumps(settings),
                dedupe_key,
                now,
                now,
            ),
        )
    return get_job(job_id)  # type: ignore[return-value]


def get_job(job_id: str) -> dict[str, Any] | None:
    with connect() as conn:
        row = conn.execute("SELECT * FROM jobs WHERE id = ?", (job_id,)).fetchone()
    job = _row(row)
    if job:
        job["settings"] = _json_load(job.pop("settings_json", None), {})
        job["result"] = _json_load(job.pop("result_json", None), None)
    return job


def update_job(job_id: str, **fields: Any) -> None:
    """Patch job columns; ``settings``/``result`` are JSON-encoded automatically."""
    if not fields:
        return
    if "settings" in fields:
        fields["settings_json"] = json.dumps(fields.pop("settings"))
    if "result" in fields:
        fields["result_json"] = json.dumps(fields.pop("result"))
    fields["updated_at"] = utcnow()
    assignments = ", ".join(f"{key} = ?" for key in fields)
    with connect() as conn:
        conn.execute(
            f"UPDATE jobs SET {assignments} WHERE id = ?",  # noqa: S608 - keys are internal
            (*fields.values(), job_id),
        )


def list_jobs(limit: int = 50, status: str | None = None) -> list[dict[str, Any]]:
    query = "SELECT * FROM jobs"
    params: list[Any] = []
    if status:
        query += " WHERE status = ?"
        params.append(status)
    query += " ORDER BY created_at DESC LIMIT ?"
    params.append(limit)
    with connect() as conn:
        rows = conn.execute(query, params).fetchall()
    jobs = []
    for row in rows:
        job = dict(row)
        job["settings"] = _json_load(job.pop("settings_json", None), {})
        job["result"] = _json_load(job.pop("result_json", None), None)
        jobs.append(job)
    return jobs


def find_active_job(dedupe_key: str) -> dict[str, Any] | None:
    placeholders = ",".join("?" for _ in ACTIVE_STATUSES)
    with connect() as conn:
        row = conn.execute(
            f"SELECT * FROM jobs WHERE dedupe_key = ? AND status IN ({placeholders}) "  # noqa: S608
            "ORDER BY created_at DESC LIMIT 1",
            (dedupe_key, *ACTIVE_STATUSES),
        ).fetchone()
    return _row(row)


def claim_next_job(worker_id: str) -> dict[str, Any] | None:
    """Atomically claim the oldest queued job for ``worker_id``."""
    now = utcnow()
    with connect() as conn:
        row = conn.execute(
            "SELECT id FROM jobs WHERE status = 'queued' ORDER BY created_at ASC LIMIT 1"
        ).fetchone()
        if row is None:
            return None
        job_id = row["id"]
        cur = conn.execute(
            "UPDATE jobs SET status='claimed', worker_id=?, started_at=?, updated_at=?, "
            "attempts = attempts + 1 WHERE id=? AND status='queued'",
            (worker_id, now, now, job_id),
        )
        if cur.rowcount != 1:
            return None
    return get_job(job_id)


def requeue_stale_jobs(max_age_minutes: int = 30) -> int:
    """Return jobs stuck in claimed/running back to the queue."""
    cutoff = (datetime.now(UTC) - timedelta(minutes=max_age_minutes)).isoformat(timespec="seconds")
    with connect() as conn:
        cur = conn.execute(
            "UPDATE jobs SET status='queued', worker_id=NULL, updated_at=? "
            "WHERE status IN ('claimed','running') AND updated_at < ?",
            (utcnow(), cutoff),
        )
        return cur.rowcount


def delete_job(job_id: str) -> bool:
    with connect() as conn:
        cur = conn.execute("DELETE FROM jobs WHERE id = ?", (job_id,))
        return cur.rowcount > 0


def purge_old_jobs(older_than_hours: int) -> list[str]:
    """Delete finished jobs older than the TTL and return their ids."""
    cutoff = (datetime.now(UTC) - timedelta(hours=older_than_hours)).isoformat(timespec="seconds")
    placeholders = ",".join("?" for _ in TERMINAL_STATUSES)
    with connect() as conn:
        rows = conn.execute(
            f"SELECT id FROM jobs WHERE status IN ({placeholders}) AND updated_at < ?",  # noqa: S608
            (*TERMINAL_STATUSES, cutoff),
        ).fetchall()
        ids = [r["id"] for r in rows]
        for job_id in ids:
            conn.execute("DELETE FROM jobs WHERE id = ?", (job_id,))
    return ids


# -------------------------------------------------------------------- clips
def add_clip(clip: dict[str, Any]) -> None:
    payload = dict(clip)
    payload["hashtags_json"] = json.dumps(payload.pop("hashtags", []) or [])
    payload.setdefault("created_at", utcnow())
    columns = ", ".join(payload)
    placeholders = ", ".join("?" for _ in payload)
    with connect() as conn:
        conn.execute(
            f"INSERT OR REPLACE INTO clips ({columns}) VALUES ({placeholders})",  # noqa: S608
            tuple(payload.values()),
        )


def update_clip(clip_id: str, **fields: Any) -> None:
    if not fields:
        return
    if "hashtags" in fields:
        fields["hashtags_json"] = json.dumps(fields.pop("hashtags"))
    assignments = ", ".join(f"{key} = ?" for key in fields)
    with connect() as conn:
        conn.execute(
            f"UPDATE clips SET {assignments} WHERE id = ?",  # noqa: S608
            (*fields.values(), clip_id),
        )


def list_clips(job_id: str) -> list[dict[str, Any]]:
    with connect() as conn:
        rows = conn.execute(
            "SELECT * FROM clips WHERE job_id = ? ORDER BY idx ASC", (job_id,)
        ).fetchall()
    clips = []
    for row in rows:
        clip = dict(row)
        clip["hashtags"] = _json_load(clip.pop("hashtags_json", None), [])
        clips.append(clip)
    return clips


def count_clips(job_id: str) -> int:
    with connect() as conn:
        row = conn.execute("SELECT COUNT(*) AS n FROM clips WHERE job_id = ?", (job_id,)).fetchone()
    return int(row["n"]) if row else 0


def get_clip(clip_id: str) -> dict[str, Any] | None:
    with connect() as conn:
        row = conn.execute("SELECT * FROM clips WHERE id = ?", (clip_id,)).fetchone()
    clip = _row(row)
    if clip:
        clip["hashtags"] = _json_load(clip.pop("hashtags_json", None), [])
    return clip


# -------------------------------------------------------------- transcripts
def get_transcript(source_key: str) -> dict[str, Any] | None:
    with connect() as conn:
        row = conn.execute(
            "SELECT * FROM transcripts WHERE source_key = ?", (source_key,)
        ).fetchone()
    data = _row(row)
    if data:
        data["segments"] = _json_load(data.pop("segments_json", None), [])
    return data


def save_transcript(
    *,
    source_key: str,
    source_path: str | None,
    language: str | None,
    duration: float,
    model: str,
    segments: list[dict[str, Any]],
    text: str,
) -> None:
    with connect() as conn:
        conn.execute(
            """INSERT OR REPLACE INTO transcripts
               (source_key, source_path, language, duration, model, segments_json, text, created_at)
               VALUES (?,?,?,?,?,?,?,?)""",
            (
                source_key,
                source_path,
                language,
                duration,
                model,
                json.dumps(segments),
                text,
                utcnow(),
            ),
        )


# -------------------------------------------------------------------- usage
def record_usage(
    *,
    provider: str,
    kind: str,
    units: float,
    model: str | None = None,
    job_id: str | None = None,
    meta: dict[str, Any] | None = None,
) -> None:
    with connect() as conn:
        conn.execute(
            "INSERT INTO usage_events (ts, provider, kind, model, units, job_id, meta_json) "
            "VALUES (?,?,?,?,?,?,?)",
            (utcnow(), provider, kind, model, units, job_id, json.dumps(meta or {})),
        )


def usage_totals(days: int = 30) -> dict[str, float]:
    cutoff = (datetime.now(UTC) - timedelta(days=days)).isoformat(timespec="seconds")
    with connect() as conn:
        rows = conn.execute(
            "SELECT kind, SUM(units) AS total FROM usage_events WHERE ts >= ? GROUP BY kind",
            (cutoff,),
        ).fetchall()
    return {row["kind"]: float(row["total"] or 0.0) for row in rows}


# --------------------------------------------------------------------- logs
def add_job_log(job_id: str, level: str, message: str) -> None:
    with connect() as conn:
        conn.execute(
            "INSERT INTO job_logs (job_id, ts, level, message) VALUES (?,?,?,?)",
            (job_id, utcnow(), level.upper(), message[:2000]),
        )


def list_job_logs(job_id: str, limit: int = 200) -> list[dict[str, Any]]:
    with connect() as conn:
        rows = conn.execute(
            "SELECT * FROM job_logs WHERE job_id = ? ORDER BY id ASC LIMIT ?", (job_id, limit)
        ).fetchall()
    return [dict(r) for r in rows]


# ---------------------------------------------------------- scheduled runs
def record_scheduled_run(name: str, status: str, detail: str | None = None) -> None:
    with connect() as conn:
        conn.execute(
            "INSERT INTO scheduled_runs (name, ts, status, detail) VALUES (?,?,?,?)",
            (name, utcnow(), status, detail),
        )


def list_scheduled_runs(limit: int = 50) -> list[dict[str, Any]]:
    with connect() as conn:
        rows = conn.execute(
            "SELECT * FROM scheduled_runs ORDER BY id DESC LIMIT ?", (limit,)
        ).fetchall()
    return [dict(r) for r in rows]
