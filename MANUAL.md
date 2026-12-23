# vblog — Complete Manual

Turn long videos (YouTube URLs or uploads) into short, vertical, subtitled clips
with AI-generated titles, descriptions and hashtags.

---

## 1. What it does

1. **Acquires** a video — from a YouTube/yt-dlp URL or a direct file upload.
2. **Transcribes** it with Groq Whisper (word-level timestamps, 100+ languages).
3. **Analyzes** the transcript with an LLM to pick the best moments.
4. **Renders** each moment as a 9:16 vertical clip with burned-in subtitles.
5. **Generates** a title, description and hashtags per clip.
6. **Serves** everything through a REST API and a Streamlit dashboard.

Everything is stored locally (SQLite + files). The only external services are
Groq (transcription + LLM) and YouTube (optional, for URL jobs).

---

## 2. Architecture

```
┌──────────────┐   HTTP    ┌──────────────┐   SQLite    ┌──────────────┐
│  Dashboard   │ ────────► │   API        │ ◄─────────► │  app.db      │
│ (Streamlit)  │           │ (FastAPI)    │             └──────┬───────┘
└──────────────┘           └──────┬───────┘                    │
                                  │ enqueue job                │ claim job
                                  ▼                            ▼
                           ┌──────────────────────────────────────────┐
                           │  Worker (separate process)               │
                           │  download → transcribe → analyze →       │
                           │  render → persist clips                  │
                           └──────────────────────────────────────────┘
```

**Three processes must run:**

| Process | Command | Port |
|---|---|---|
| API | `uvicorn app.main:app --port 8000` | 8000 |
| Worker | `python -m app.worker` | — |
| Dashboard | `streamlit run dashboard/app.py` | 8501 |

> The API only **queues** jobs. Without the worker, jobs stay `queued` forever.

---

## 3. Requirements

- Python 3.11+
- `ffmpeg` + `ffprobe` (bundled in `bin/`, or on `PATH`)
- `node` (recommended — lets yt-dlp solve YouTube's signature challenge)
- A Groq API key (free tier works): https://console.groq.com/keys

---

## 4. Install

```bash
cd /home/anujkgupta/vblog
uv venv .venv
uv pip install -r requirements.txt
cp .env.example .env
# edit .env and set GROQ_API_KEY
```

Verify the AI setup:

```bash
.venv/bin/python scripts/verify_groq.py
```

---

## 5. Configure (`.env`)

Nested settings use a double underscore: `SUBTITLES__FONT_SIZE=52`.

### Core

| Variable | Default | Meaning |
|---|---|---|
| `GROQ_API_KEY` | — | **Required** for real AI |
| `ALLOW_MOCK_AI` | `true` | Fall back to mock AI when no key |
| `API_TOKEN` | — | Token required by the API (empty = open) |
| `CRON_TOKEN` | — | Token for `/api/cron/*` |
| `ALLOW_ANONYMOUS_LOCAL` | `true` | Allow requests from localhost without a token |
| `STORAGE_ROOT` | `storage` | Where all files live |
| `DATABASE_PATH` | `storage/app.db` | SQLite database |
| `FFMPEG_BIN` / `FFPROBE_BIN` | `bin/ffmpeg` | Binary paths |
| `YT_DLP_ENABLED` | `true` | Allow URL jobs |
| `YT_DLP_COOKIES_FILE` | — | Netscape cookie file (fixes YouTube 403s) |
| `MAX_UPLOAD_MB` | `512` | Upload size limit |
| `MAX_VIDEO_DURATION_SECONDS` | `14400` | Reject longer videos (4 h) |
| `KEEP_SOURCE_VIDEO` | `false` | Keep the downloaded/uploaded source |
| `TRANSCRIPT_CACHE` | `true` | Reuse transcripts by file hash |
| `RETENTION_HOURS` | `168` | Purge finished jobs older than this |
| `JOB_STALE_MINUTES` | `30` | Requeue jobs stuck in `running` |

### AI models

| Variable | Default |
|---|---|
| `GROQ_WHISPER_MODEL` | `whisper-large-v3-turbo` |
| `GROQ_LLM_MODEL` | `openai/gpt-oss-120b` |
| `GROQ_FALLBACK_MODEL` | `openai/gpt-oss-20b` |
| `GROQ_REASONING_EFFORT` | `low` |
| `GROQ_MAX_OUTPUT_TOKENS` | `4096` |
| `LLM_TEMPERATURE` | `0.3` |
| `WHISPER_LANGUAGE` | auto-detect (`en`, `hi`, …) |

### Prompt mode (generated clips)

| Variable | Default | Meaning |
|---|---|---|
| `IMAGE_GEN_ENABLED` | `true` | Fetch an AI background image |
| `IMAGE_GEN_URL` | `https://image.pollinations.ai/prompt` | Image service |
| `IMAGE_GEN_TIMEOUT_SECONDS` | `240` | Per-attempt timeout |
| `IMAGE_GEN_ATTEMPTS` | `3` | Retries (free tier allows 1 / 45 s) |
| `TTS_ENABLED` | `true` | Narrate with Groq TTS |
| `TTS_MODEL` | `canopylabs/orpheus-v1-english` | TTS model |
| `TTS_PROVIDER` | `auto` | `auto` / `groq` / `edge` |
| `TTS_GROQ_VOICE` | `troy` | Groq Orpheus voice |
| `TTS_EDGE_VOICE` | `en-US-AndrewNeural` | Edge TTS voice |
| `TTS_SPEED` | `1.0` | Speaking rate |
| `PROMPT_TARGET_SECONDS` | `30` | Target narration length |

### Defaults for new jobs

| Variable | Default | Meaning |
|---|---|---|
| `SHORTS__COUNT` | `5` | Clips per job |
| `SHORTS__MIN_DURATION` | `30` | Minimum clip length (s) |
| `SHORTS__MAX_DURATION` | `60` | Maximum clip length (s) |
| `SHORTS__ASPECT_RATIO` | `9:16` | Output aspect |
| `VIDEO__FRAMING_MODE` | `auto` | `auto` / `crop` / `pad` |
| `VIDEO__SPEAKER_AWARE` | `true` | Face-tracked crop |
| `VIDEO__CRF` | `20` | Quality (lower = better) |
| `VIDEO__PRESET` | `veryfast` | x264 speed |
| `SUBTITLES__ENABLED` | `true` | Burn subtitles |
| `SUBTITLES__FONT` | `DejaVu Sans` | Font family |
| `SUBTITLES__FONT_SIZE` | `48` | Size |
| `SUBTITLES__KARAOKE` | `true` | Word highlighting |
| `SUBTITLES__MARGIN_V` | `160` | Bottom margin (px) |

### Cost control

| Variable | Default |
|---|---|
| `QUOTA_GUARD_ENABLED` | `true` |
| `MONTHLY_LLM_TOKEN_BUDGET` | `2000000` |
| `MONTHLY_AUDIO_SECOND_BUDGET` | `36000` |

When a budget is exceeded the worker **pauses** the job instead of failing it.

---

## 6. Run

### Development (three terminals)

```bash
# 1. API
.venv/bin/uvicorn app.main:app --host 0.0.0.0 --port 8000

# 2. Worker
.venv/bin/python -m app.worker

# 3. Dashboard
.venv/bin/streamlit run dashboard/app.py --server.port 8501
```

Open http://localhost:8501

### Worker options

```bash
python -m app.worker                 # loop forever
python -m app.worker --once          # process the queue, then exit
python -m app.worker --poll-interval 2
python -m app.worker --worker-id box-1
```

### Production (systemd)

`/etc/systemd/system/vblog-api.service`

```ini
[Unit]
Description=vblog API
After=network.target

[Service]
WorkingDirectory=/home/anujkgupta/vblog
ExecStart=/home/anujkgupta/vblog/.venv/bin/uvicorn app.main:app --host 0.0.0.0 --port 8000
Restart=always

[Install]
WantedBy=multi-user.target
```

`/etc/systemd/system/vblog-worker.service`

```ini
[Unit]
Description=vblog worker
After=network.target

[Service]
WorkingDirectory=/home/anujkgupta/vblog
ExecStart=/home/anujkgupta/vblog/.venv/bin/python -m app.worker
Restart=always
KillSignal=SIGTERM
TimeoutStopSec=600

[Install]
WantedBy=multi-user.target
```

```bash
sudo systemctl daemon-reload
sudo systemctl enable --now vblog-api vblog-worker
```

The worker finishes the current job before exiting on SIGTERM.

---

## 7. Dashboard

Three tabs:

**Jobs** — every job with status, stage, progress, attempts, clip count.
Click a job to see:
- live progress and logs
- transcript (with timestamps)
- clips: video preview, title, description, hashtags, download buttons
- delete job

**New job** — pick a source:
- **Upload file** or **Video URL** — choose mode, clip count, durations,
  aspect ratio, subtitles on/off, framing.
- **Prompt (generate)** — type a short situation description and the app writes,
  narrates and renders a single clip from scratch (see section 7.1).

**Usage** — monthly audio seconds and LLM tokens against budget, per-provider
breakdown, recent jobs.

### 7.1 Prompt mode (generate a clip from a sentence)

Instead of cutting an existing video, you can describe a situation and let the
app build the clip:

> "A production outage caused by a missing database index during a flash sale."

The pipeline:

1. **Script** — the LLM writes a 20–40 s narration (hook → story → takeaway),
   a matching visual description, title, description, hashtags and accent colour.
2. **Background** — an AI-generated image is fetched from
   [pollinations.ai](https://pollinations.ai) (free, no key) using that visual
   description, then normalised to 1080×1920. If the service is unreachable a
   themed gradient is drawn locally instead.
3. **Voice** — the script is narrated by TTS. With `TTS_PROVIDER=auto` (default)
   the app tries Groq Orpheus first and falls back to Microsoft Edge TTS
   (`edge-tts`, free, no key, many neural voices).
4. **Subtitles** — the generated audio is transcribed with Whisper so the
   burned-in captions are word-accurate.
5. **Render** — slow Ken Burns zoom over the image, captions burned in, 9:16.

**TTS providers** (`TTS_PROVIDER`):

| Value | Behaviour |
|-------|-----------|
| `auto` (default) | Try Groq Orpheus, fall back to Edge TTS |
| `groq` | Groq Orpheus only (needs one-time terms acceptance at <https://console.groq.com/playground?model=canopylabs%2Forpheus-v1-english>) |
| `edge` | Microsoft Edge TTS only (no key, no terms) |

Voices: `TTS_GROQ_VOICE` (default `troy`) and `TTS_EDGE_VOICE`
(default `en-US-AndrewNeural`; e.g. `hi-IN-MadhurNeural` for Hindi).

```bash
curl -X POST http://localhost:8000/api/jobs/prompt \
  -H 'Content-Type: application/json' \
  -H "X-API-Token: $API_TOKEN" \
  -d '{"situation": "A production outage caused by a missing database index during a flash sale."}'
```

Optional body fields: `settings` (same object as other jobs; `count`,
`min_duration` and `max_duration` are ignored — one clip is produced).

Knobs: `IMAGE_GEN_ENABLED`, `IMAGE_GEN_URL`, `IMAGE_GEN_TIMEOUT_SECONDS`,
`IMAGE_GEN_ATTEMPTS`, `TTS_ENABLED`, `TTS_PROVIDER`, `TTS_MODEL`,
`TTS_GROQ_VOICE`, `TTS_EDGE_VOICE`, `TTS_SPEED`, `PROMPT_TARGET_SECONDS`.

---

## 8. API reference

All endpoints accept `X-API-Token: <API_TOKEN>` or `Authorization: Bearer <token>`.
From localhost with `ALLOW_ANONYMOUS_LOCAL=true`, no token is needed.

| Method | Path | Purpose |
|---|---|---|
| GET | `/api/health` | Health + dependency diagnostics |
| POST | `/api/jobs/upload` | Upload a file (multipart) |
| POST | `/api/jobs/url` | Create a job from a URL |
| POST | `/api/jobs/prompt` | Generate a clip from a written prompt |
| GET | `/api/jobs` | List jobs (`?status=&limit=`) |
| GET | `/api/jobs/{id}` | Job detail (includes clips) |
| GET | `/api/jobs/{id}/logs` | Job logs |
| GET | `/api/jobs/{id}/transcript` | Transcript segments |
| GET | `/api/jobs/{id}/clips` | Clips for a job |
| DELETE | `/api/jobs/{id}` | Delete job + files |
| GET | `/api/clips/{id}` | Clip metadata |
| GET | `/api/clips/{id}/download` | Download MP4 |
| GET | `/api/clips/{id}/subtitle` | Download SRT |
| GET | `/api/clips/{id}/thumbnail` | Thumbnail JPEG |
| DELETE | `/api/clips/{id}` | Delete clip |
| GET | `/api/usage` | Usage + budget |
| POST | `/api/cron/run` | Maintenance (requeue stale, purge old) |
| GET | `/api/cron/runs` | Maintenance history |

### Create a URL job

```bash
curl -X POST http://localhost:8000/api/jobs/url \
  -H 'Content-Type: application/json' \
  -H "X-API-Token: $API_TOKEN" \
  -d '{
    "url": "https://www.youtube.com/watch?v=V4UYtW8mbdA",
    "mode": "auto",
    "confirm_rights": true,
    "settings": {
      "count": 5,
      "min_duration": 30,
      "max_duration": 60,
      "aspect_ratio": "9:16",
      "subtitles": true,
      "video": {"framing_mode": "auto"}
    }
  }'
```

`confirm_rights` must be `true` — you confirm you have the right to use the video.

### Upload a file

```bash
curl -X POST http://localhost:8000/api/jobs/upload \
  -H "X-API-Token: $API_TOKEN" \
  -F file=@video.mp4 \
  -F count=5 \
  -F min_duration=30 \
  -F max_duration=60 \
  -F aspect_ratio=9:16 \
  -F subtitles=true \
  -F framing_mode=auto
```

### Settings object

```jsonc
{
  "count": 5,                 // clips to produce
  "min_duration": 30,         // seconds
  "max_duration": 60,         // seconds
  "aspect_ratio": "9:16",     // 9:16 | 1:1 | 16:9
  "language": "en",           // optional ISO code
  "instruction": "focus on the demo",  // optional guidance
  "subtitles": true,          // or {"enabled": true, "font_size": 52}
  "video": {
    "framing_mode": "auto",   // auto | crop | pad
    "speaker_aware": true,
    "crf": 20,
    "preset": "veryfast"
  }
}
```

Unknown keys are rejected with a clear 422 — no silent typos.

---

## 9. Job lifecycle

```
queued ──► running ──► completed
   ▲          │
   │          ├──► failed   (error, retryable)
   │          ├──► paused   (quota exceeded)
   └──────────┘  (rate limited → requeued, up to 3 attempts)
```

Stages: `acquire → transcribe → analyze → render → finalize`.

A job that crashes mid-run is requeued by the cron maintenance task after
`JOB_STALE_MINUTES`.

---

## 10. Outputs

```
storage/
├── app.db                     # SQLite
├── uploads/                   # uploaded sources
├── temp/                      # downloads, scratch
├── audio/                     # extracted audio
├── transcripts/               # cached transcripts
├── jobs/<job_id>/             # per-job working files
└── clips/<job_id>/
    ├── clip_01_<slug>.mp4     # vertical clip with burned-in subtitles
    ├── clip_01.ass            # subtitle file used for the burn-in
    └── clip_01.json           # clip metadata
```

Each clip also has a title, description and hashtags in the database.
SRT files and thumbnails are generated on demand by the API.

---

## 11. Costs

Groq pricing (approximate, check current rates):

- Whisper `large-v3-turbo`: ~$0.04 per audio hour
- `gpt-oss-120b`: ~$0.15 / 1M input tokens, ~$0.75 / 1M output tokens

A 12-minute video typically costs **under $0.02** end to end.

Set `QUOTA_GUARD_ENABLED=true` and the monthly budgets to cap spend.

---

## 12. Maintenance

Schedule the cron endpoint (e.g. hourly):

```bash
curl -X POST "http://localhost:8000/api/cron/run?requeue_stale=true&purge=true" \
  -H "X-Cron-Token: $CRON_TOKEN"
```

It requeues stale jobs and purges finished jobs older than `RETENTION_HOURS`.

---

## 13. Troubleshooting

| Symptom | Cause | Fix |
|---|---|---|
| Job stuck in `queued` | Worker not running | Start `python -m app.worker` |
| `HTTP 403` from YouTube | Bot detection / no JS runtime | Install `node`; or set `YT_DLP_COOKIES_FILE` |
| `Requested format is not available` | Old yt-dlp | `uv pip install -U yt-dlp` |
| `ffmpeg not found` in yt-dlp | Bundled ffmpeg not on PATH | Handled automatically (`ffmpeg_location`) |
| `unsupported language: English` | Full name instead of ISO code | Use `en`, `hi`, … (auto-normalized) |
| `model did not return any usable clip` | Video too short for `min_duration` | Lower `min_duration` |
| `quota exceeded` / job `paused` | Monthly budget hit | Raise budget or wait for next month |
| `Invalid api token` | Missing/wrong `X-API-Token` | Send the token or call from localhost |
| `requires terms acceptance` (prompt mode) | Groq TTS not enabled for the org | Set `TTS_PROVIDER=edge` (or `auto`) to use the free Edge TTS fallback, or accept terms at <https://console.groq.com/playground?model=canopylabs%2Forpheus-v1-english> |
| Prompt job has no audio | TTS disabled | Set `TTS_ENABLED=true` |
| Health shows `degraded` | ffmpeg/db/storage problem | Check `/api/health` details |

### Check health

```bash
curl -s http://localhost:8000/api/health | python -m json.tool
```

### Verify AI

```bash
.venv/bin/python scripts/verify_groq.py
```

---

## 14. Tests

```bash
.venv/bin/python -m pytest -q
.venv/bin/ruff check .
```

95 tests cover the API, pipeline, rendering, subtitles, quota, security and
error paths.
