# Shorts Agent

A self-hosted, end-to-end pipeline that turns one long video into a set of
ready-to-post vertical short clips (9:16, burned-in subtitles, loudness-normalised
audio, title/description/hashtags per clip).

It runs entirely on your own machine: FastAPI for the API, a separate worker
process for the heavy lifting, SQLite for state, FFmpeg for rendering, and a
Streamlit dashboard for humans.

```
upload / URL ──► API (FastAPI) ──► SQLite queue ──► worker ──► FFmpeg ──► clips + metadata
                                                      │
                                                      └──► Groq (Whisper + Llama)
```

---

## 1. What it does

| Stage | Detail |
| --- | --- |
| **Ingest** | Local upload (size-capped, extension-checked) or URL download via `yt-dlp` (only for content you own or are licensed to process). |
| **Probe** | `ffprobe` validates the file, reads duration/resolution/streams, rejects non-video and over-long inputs. |
| **Transcribe** | Audio is extracted to mono 16 kHz MP3, split into chunks, transcribed with Groq Whisper, then merged with correct absolute timestamps. Results are cached by file hash, so re-runs cost nothing. |
| **Select** | *Auto mode*: the LLM reads the timestamped transcript and returns self-contained highlights. *Instruction mode*: you describe the clip you want ("the part where she explains pricing") and the LLM maps it to timestamps. |
| **Validate** | Every clip is snapped to sentence boundaries, clamped to your duration window, checked against the video length, and de-duplicated against overlapping picks. Quoted transcript text is always taken from the real transcript — never from the model. |
| **Render** | FFmpeg cuts, crops (speaker-aware face framing or blur-pad), scales to 1080×1920, burns styled ASS subtitles, applies EBU R128 loudness normalisation, and writes a faststart MP4. |
| **Publish** | Each clip gets a JSON sidecar with title, description and hashtags, plus a download endpoint and a dashboard preview. |

---

## 2. Requirements

* Linux (tested on Ubuntu 24.04), Python 3.11+
* FFmpeg + ffprobe (a static build is downloaded into `./bin` by
  `scripts/download_ffmpeg.sh` if you don't have a system install)
* A Groq API key for real transcription/analysis
* ~2 GB disk per hour of source video (source + audio + clips)

---

## 3. Install

```bash
git clone <your-repo> vblog && cd vblog

# Python env
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt

# FFmpeg (skip if `ffmpeg -version` already works)
bash scripts/download_ffmpeg.sh

# Config
cp .env.example .env
# edit .env: set GROQ_API_KEY, API_TOKEN, CRON_TOKEN
```

Generate strong tokens:

```bash
python -c "import secrets; print(secrets.token_urlsafe(32))"
```

---

## 4. Run

Three processes, in this order:

```bash
# 1. API
.venv/bin/uvicorn app.main:app --host 127.0.0.1 --port 8000

# 2. Worker (consumes the queue)
.venv/bin/python -m app.worker --poll-interval 5

# 3. Dashboard
.venv/bin/streamlit run dashboard/app.py
```

Then open <http://localhost:8501>, paste your `API_TOKEN` in the sidebar, and
upload a video.

For production, `deploy/` contains systemd units
(`vblog-api`, `vblog-worker`, `vblog-dashboard`, `vblog-cron.timer`).

---

## 5. Configuration

All settings come from environment variables or `.env` (see `.env.example`).
Nested settings use a double underscore: `SUBTITLES__FONT_SIZE=72`.

Most useful knobs:

| Variable | Default | Meaning |
| --- | --- | --- |
| `GROQ_API_KEY` | – | Required for real AI. Without it the app refuses to run unless `ALLOW_MOCK_AI=true`. |
| `GROQ_LLM_MODEL` | `openai/gpt-oss-120b` | Model used for highlight selection and metadata. |
| `GROQ_WHISPER_MODEL` | `whisper-large-v3-turbo` | Transcription model. |
| `GROQ_REASONING_EFFORT` | `low` | Reasoning effort for gpt-oss models (`low`/`medium`/`high`). |
| `SHORTS__COUNT` | `5` | How many clips to produce per job. |
| `SHORTS__MIN_DURATION` / `MAX_DURATION` | `20` / `60` | Clip length window in seconds. |
| `SHORTS__ASPECT_RATIO` | `9:16` | `9:16`, `1:1` or `16:9`. |
| `VIDEO__FRAMING_MODE` | `auto` | `auto` (face-aware crop, falls back to centre), `crop` (centre crop) or `pad` (blurred background). |
| `VIDEO__SPEAKER_AWARE` | `true` | Face-detected crop centring; falls back to centre crop. |
| `SUBTITLES__ENABLED` | `true` | Burn subtitles. |
| `SUBTITLES__KARAOKE` | `true` | Word-by-word highlight when word timings exist. |
| `MONTHLY_LLM_TOKENS_BUDGET` | `0` | `0` disables the guard; otherwise jobs pause when exceeded. |
| `MONTHLY_AUDIO_SECONDS_BUDGET` | `0` | Same, for transcription seconds. |
| `API_TOKEN` | – | Bearer token for every API call. |
| `CRON_TOKEN` | – | Separate token for `/api/cron/run`. |

---

## 6. API

All endpoints require `Authorization: Bearer $API_TOKEN` (or `X-API-Token`).

Per-job overrides go in `settings` and are forgiving: `"subtitles": true` is shorthand for
`{"enabled": true}`, and `framing_mode` accepts `auto`, `crop` or `pad`.

| Method | Path | Purpose |
| --- | --- | --- |
| `GET` | `/api/health` | Liveness + FFmpeg/DB/AI status. |
| `POST` | `/api/jobs/upload` | Multipart upload: `file`, `mode`, `instruction`, `count`, `min_duration`, `max_duration`, `aspect_ratio`, `subtitles`, `framing_mode`, `language`. |
| `POST` | `/api/jobs/url` | JSON: `{"url": "...", "mode": "auto", "confirm_rights": true, "settings": {...}}`. |
| `GET` | `/api/jobs` | List jobs (`?limit=&status=`). |
| `GET` | `/api/jobs/{id}` | Job status, stage, progress, error. |
| `GET` | `/api/jobs/{id}/clips` | Rendered clips with metadata. |
| `GET` | `/api/jobs/{id}/transcript` | Timestamped transcript. |
| `GET` | `/api/jobs/{id}/logs` | Worker log lines. |
| `DELETE` | `/api/jobs/{id}` | Delete a job and its files. |
| `GET` | `/api/clips/{id}/download` | MP4 download. |
| `GET` | `/api/clips/{id}/subtitle` | ASS subtitle file. |
| `GET` | `/api/usage` | Token/audio usage and remaining budget. |
| `POST` | `/api/cron/run` | Requeue stale jobs, purge old artifacts (cron token). |

Example:

```bash
curl -s -X POST http://127.0.0.1:8000/api/jobs/upload \
  -H "Authorization: Bearer $API_TOKEN" \
  -F file=@podcast.mp4 \
  -F mode=instruction \
  -F instruction="the segment about hiring your first engineer" \
  -F count=3
```

---

## 7. How the AI is used (and constrained)

* **Transcription** — Groq Whisper (`verbose_json`, segment + word timings).
  Long videos are chunked; timestamps are re-based and boundary duplicates merged.
* **Selection** — the model receives the timestamped transcript and must return
  JSON matching a schema. Long transcripts are analysed in overlapping windows
  and the results are merged, de-duplicated and ranked.
* **Guardrails** — the model's quoted text is *discarded*; the clip transcript is
  rebuilt from the real transcript. Timestamps are snapped to sentence
  boundaries and clamped to the configured duration window. Invalid JSON is
  repaired with a bounded retry loop; malformed clips are dropped, not rendered.
* **Metadata** — title/description/hashtags are generated per clip, with a
  deterministic fallback if the model fails, so a job never dies on cosmetics.
* **Quotas** — every call records usage. With budgets configured, jobs pause
  (`status=paused`) instead of burning through your Groq quota.

---

## 8. Tests

```bash
.venv/bin/python -m pytest -q          # 84 tests
.venv/bin/python -m ruff check app tests
```

The suite covers config/security, the queue state machine, transcript chunking
and merging, clip boundary validation, ASS subtitle generation, a real FFmpeg
render, and the full HTTP flow (upload → worker → clips → download) using a
deterministic mock AI provider.

---

## 9. Troubleshooting

| Symptom | Fix |
| --- | --- |
| `ffmpeg not found` | Run `scripts/download_ffmpeg.sh` or install FFmpeg. |
| Job stuck in `queued` | The worker isn't running: `python -m app.worker`. |
| Job `paused` | Monthly budget reached — raise `MONTHLY_*_BUDGET` or wait for the next cycle. |
| `401` from the dashboard | Token in the sidebar doesn't match `API_TOKEN`. |
| Subtitles missing | `SUBTITLES__ENABLED=false`, or the transcript was empty (check job logs). |
| URL download fails | `YT_DLP_ENABLED=false`, or the site needs cookies/auth. |

---

## 10. Limitations & responsible use

* **Only process video you own or are licensed to use.** URL ingestion requires
  `confirm_rights: true` and is disabled by default (`YT_DLP_ENABLED=false`).
  The tool does not bypass DRM or access controls.
* Speaker-aware framing uses Haar-cascade face detection — good for talking-head
  footage, unreliable for heavy motion or unusual angles (it falls back to a
  centre crop).
* Transcription quality depends on audio quality; overlapping speech and heavy
  accents reduce accuracy.
* The queue is SQLite-backed and single-machine. For multi-machine setups, point
  workers at a shared database and storage, or swap the repository layer.
* Clip selection is a model judgement, not a guarantee — always review before
  publishing.
