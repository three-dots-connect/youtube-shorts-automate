"""Central application configuration.

All runtime configuration is read from environment variables (optionally from a
local ``.env`` file).  Nothing in this module performs I/O beyond resolving
paths, so it is safe to import from tests and scripts.
"""

from __future__ import annotations

import shutil
from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parent.parent
LOCAL_BIN_DIR = PROJECT_ROOT / "bin"


def resolve_binary(name: str, override: str | None = None) -> str:
    """Resolve an external binary (ffmpeg/ffprobe).

    Resolution order: explicit override -> project-local ``bin/`` -> ``$PATH``.
    Raises ``FileNotFoundError`` with an actionable message when missing.
    """
    if override:
        candidate = Path(override).expanduser()
        if candidate.is_file():
            return str(candidate)
        raise FileNotFoundError(f"Configured binary does not exist: {candidate}")

    local = LOCAL_BIN_DIR / name
    if local.is_file():
        return str(local)

    found = shutil.which(name)
    if found:
        return found

    raise FileNotFoundError(
        f"'{name}' was not found. Install it system-wide or place a static build "
        f"in {LOCAL_BIN_DIR}/ (see scripts/download_ffmpeg.sh)."
    )


class SubtitleSettings(BaseModel):
    """Styling for burned-in subtitles (mobile friendly defaults)."""

    enabled: bool = True
    font: str = "DejaVu Sans"
    font_size: int = 54
    primary_colour: str = "&H00FFFFFF"  # ASS BGR: white
    secondary_colour: str = "&H0000D7FF"  # karaoke fill (amber)
    outline_colour: str = "&H00000000"  # black
    back_colour: str = "&H80000000"
    outline_width: int = 4
    shadow: int = 1
    bold: bool = True
    margin_v: int = 320  # pixels from bottom -> keeps text above UI overlays
    margin_lr: int = 60
    max_chars_per_line: int = 22
    max_lines: int = 2
    karaoke: bool = True


class VideoSettings(BaseModel):
    """Encoding / framing defaults for generated shorts."""

    width: int = 1080
    height: int = 1920
    fps: int = 30
    video_codec: str = "libx264"
    preset: str = "veryfast"
    crf: int = 21
    audio_codec: str = "aac"
    audio_bitrate: str = "128k"
    audio_sample_rate: int = 48000
    # "auto" = face-aware crop when possible, "crop" = center crop, "pad" = blurred padding
    framing_mode: Literal["auto", "crop", "pad"] = "auto"
    speaker_aware: bool = True
    max_output_mb: int = 200


class ShortsSettings(BaseModel):
    """Defaults for automatic shorts generation (Mode A)."""

    count: int = Field(default=5, ge=1, le=20)
    min_duration: float = Field(default=30.0, ge=5.0, le=180.0)
    max_duration: float = Field(default=60.0, ge=10.0, le=180.0)
    aspect_ratio: Literal["9:16", "1:1", "16:9"] = "9:16"

    @field_validator("max_duration")
    @classmethod
    def _max_gt_min(cls, v: float, info) -> float:  # noqa: ANN001
        min_d = info.data.get("min_duration")
        if min_d is not None and v < min_d:
            raise ValueError("max_duration must be >= min_duration")
        return v


class Settings(BaseSettings):
    """Root settings object (singleton via :func:`get_settings`)."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        env_nested_delimiter="__",
        extra="ignore",
        case_sensitive=False,
    )

    # --- App ---
    app_name: str = "Shorts Agent"
    app_version: str = "1.0.0"
    app_env: Literal["local", "dev", "prod"] = "local"
    log_level: str = "INFO"
    log_json: bool = False

    # --- Storage ---
    storage_root: Path = PROJECT_ROOT / "storage"
    max_upload_mb: int = 2048
    max_video_duration_seconds: int = 14_400  # 4h hard cap (cost/disk guard)
    temp_ttl_hours: int = 24
    keep_source_video: bool = False
    job_stale_minutes: int = 45
    retention_hours: int = 24 * 14
    clip_ttl_hours: int = 168

    # --- Binaries ---
    ffmpeg_bin: str | None = None
    ffprobe_bin: str | None = None

    # --- Groq ---
    groq_api_key: str | None = None
    groq_base_url: str = "https://api.groq.com/openai/v1"
    groq_llm_model: str = "openai/gpt-oss-120b"
    groq_llm_fallback_model: str | None = "openai/gpt-oss-20b"
    groq_whisper_model: str = "whisper-large-v3-turbo"
    # gpt-oss models spend part of max_tokens on reasoning; "low" keeps
    # latency and cost down for structured extraction tasks.
    groq_reasoning_effort: str | None = "low"
    groq_timeout_seconds: float = 120.0
    groq_max_retries: int = 3
    groq_max_output_tokens: int = 4096
    llm_temperature: float = 0.2
    # When no GROQ_API_KEY is present, fall back to the offline mock provider.
    # Must be false in production so misconfiguration fails loudly.
    allow_mock_ai: bool = True

    # --- Transcription ---
    whisper_chunk_seconds: int = 900  # 15 min chunks keep uploads < 25 MB
    whisper_max_chunk_mb: int = 24
    whisper_language: str | None = None
    transcript_cache: bool = True

    # --- Usage budget (free tier guard) ---
    monthly_llm_token_budget: int = 4_000_000
    monthly_audio_second_budget: int = 28_800  # 8h of audio / month
    quota_guard_enabled: bool = True

    # --- Security ---
    api_token: str | None = None
    worker_token: str | None = None
    cron_token: str | None = None
    allow_anonymous_local: bool = True

    # --- Prompt-to-clip (generated shorts) ---
    # A short situation prompt is turned into a narrated vertical clip with an
    # AI-generated background image.  No source video is involved.
    prompt_enabled: bool = True
    prompt_target_seconds: float = 30.0
    image_gen_enabled: bool = True
    image_gen_url: str = "https://image.pollinations.ai/prompt"
    image_gen_timeout_seconds: float = 240.0
    image_gen_attempts: int = 3
    # The free image service allows roughly one render per 45 s per IP.
    image_gen_min_interval_seconds: float = 45.0
    tts_enabled: bool = True
    # auto = try Groq Orpheus first, fall back to edge-tts (free, no key)
    tts_provider: str = "auto"  # auto | groq | edge
    tts_model: str = "canopylabs/orpheus-v1-english"
    tts_groq_voice: str = "troy"
    tts_edge_voice: str = "en-US-AndrewNeural"
    tts_edge_rate: str = "+0%"
    tts_speed: float = 1.0

    # --- Acquisition ---
    yt_dlp_enabled: bool = True
    yt_dlp_max_height: int = 1080
    yt_dlp_cookies_file: str | None = None

    # --- Worker ---
    worker_id: str = "local-worker"
    worker_poll_interval: int = 10
    worker_remote_base_url: str | None = None

    # --- Nested ---
    subtitles: SubtitleSettings = Field(default_factory=SubtitleSettings)
    video: VideoSettings = Field(default_factory=VideoSettings)
    shorts: ShortsSettings = Field(default_factory=ShortsSettings)

    # ------------------------------------------------------------------ paths
    @property
    def uploads_dir(self) -> Path:
        return self.storage_root / "uploads"

    @property
    def audio_dir(self) -> Path:
        return self.storage_root / "audio"

    @property
    def transcripts_dir(self) -> Path:
        return self.storage_root / "transcripts"

    @property
    def jobs_dir(self) -> Path:
        return self.storage_root / "jobs"

    @property
    def clips_dir(self) -> Path:
        return self.storage_root / "clips"

    @property
    def temp_dir(self) -> Path:
        return self.storage_root / "temp"

    @property
    def db_path(self) -> Path:
        return self.storage_root / "app.db"

    def ensure_dirs(self) -> None:
        """Create every storage directory used by the application."""
        for path in (
            self.storage_root,
            self.uploads_dir,
            self.audio_dir,
            self.transcripts_dir,
            self.jobs_dir,
            self.clips_dir,
            self.temp_dir,
        ):
            path.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------- binaries
    @property
    def ffmpeg(self) -> str:
        return resolve_binary("ffmpeg", self.ffmpeg_bin)

    @property
    def ffprobe(self) -> str:
        return resolve_binary("ffprobe", self.ffprobe_bin)

    # ---------------------------------------------------------------- misc
    @property
    def groq_configured(self) -> bool:
        return bool(self.groq_api_key)

    @property
    def is_local(self) -> bool:
        return self.app_env == "local"


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return the process-wide settings singleton."""
    settings = Settings()
    settings.ensure_dirs()
    return settings


def reset_settings_cache() -> None:
    """Clear the settings cache (used by tests)."""
    get_settings.cache_clear()
