#!/usr/bin/env python
"""Scheduled maintenance for the Shorts Agent.

Two modes:

  * HTTP (default) - calls ``POST /api/cron/run`` on a running API instance.
    Use this when the API runs as a separate service (Render, VPS, ...).

        CRON_TOKEN=... python scripts/cron.py --base-url http://127.0.0.1:8000

  * Local (``--local``) - performs the same maintenance directly against the
    SQLite database and storage directory. Use this when the API is not
    reachable (e.g. a plain systemd timer on the same box).

Maintenance performed:
  1. Re-queue jobs whose worker died (claimed/running older than
     JOB_STALE_MINUTES).
  2. Purge jobs older than RETENTION_HOURS (rows + files).
  3. Purge orphaned temp files older than TEMP_TTL_HOURS.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


def _load_dotenv() -> None:
    env_file = Path(__file__).resolve().parent.parent / ".env"
    if not env_file.exists():
        return
    for raw in env_file.read_text().splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        os.environ.setdefault(key.strip(), value.strip())


def run_http(base_url: str, token: str) -> dict:
    import httpx

    response = httpx.post(
        f"{base_url.rstrip('/')}/api/cron/run",
        headers={"Authorization": f"Bearer {token}"},
        timeout=120.0,
    )
    response.raise_for_status()
    return response.json()


def run_local() -> dict:
    from app.config import get_settings
    from app.core import db

    settings = get_settings()
    db.init_db()
    requeued = db.requeue_stale_jobs(settings.job_stale_minutes)
    purged = db.purge_old_jobs(settings.retention_hours)
    removed = _purge_temp(settings)
    detail = {
        "requeued": requeued,
        "purged_jobs": purged,
        "purged_temp_files": removed,
    }
    db.record_scheduled_run("maintenance", "ok", json.dumps(detail))
    return detail


def _purge_temp(settings) -> int:
    import time

    cutoff = time.time() - settings.temp_ttl_hours * 3600
    removed = 0
    tmp_dir = settings.temp_dir
    if not tmp_dir.exists():
        return 0
    for path in tmp_dir.rglob("*"):
        if path.is_file() and path.stat().st_mtime < cutoff:
            path.unlink(missing_ok=True)
            removed += 1
    return removed


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--base-url", default=os.environ.get("API_BASE_URL", "http://127.0.0.1:8000")
    )
    parser.add_argument("--token", default=os.environ.get("CRON_TOKEN", ""))
    parser.add_argument("--local", action="store_true", help="run maintenance in-process")
    args = parser.parse_args(argv)

    _load_dotenv()
    if args.local:
        result = run_local()
    else:
        if not args.token:
            print("CRON_TOKEN is not set", file=sys.stderr)
            return 2
        result = run_http(args.base_url, args.token)

    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
