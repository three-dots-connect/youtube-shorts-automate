"""Pydantic models shared by the API, the pipeline and the LLM layer."""

from __future__ import annotations

from datetime import datetime
from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

JobMode = Literal["auto", "instruction"]
SourceType = Literal["upload", "url", "prompt"]
JobStatus = Literal["queued", "claimed", "running", "completed", "failed", "paused", "cancelled"]


# --------------------------------------------------------------- transcript
class WordTiming(BaseModel):
    """Word-level timing, when the transcription provider supplies it."""

    start: float = Field(ge=0)
    end: float = Field(ge=0)
    word: str


class TranscriptSegment(BaseModel):
    """A single timestamped transcript segment."""

    id: int | None = None
    start: float = Field(ge=0)
    end: float = Field(ge=0)
    text: str
    words: list[WordTiming] = Field(default_factory=list)

    @model_validator(mode="after")
    def _end_after_start(self) -> TranscriptSegment:
        if self.end < self.start:
            raise ValueError("segment end must be >= start")
        return self


class TranscriptResult(BaseModel):
    language: str | None = None
    duration: float = 0.0
    segments: list[TranscriptSegment] = Field(default_factory=list)
    text: str = ""
    model: str = ""
    cached: bool = False


# ------------------------------------------------------------ LLM: mode A
class ClipSuggestion(BaseModel):
    """One highlight proposed by the LLM for Mode A."""

    model_config = ConfigDict(extra="ignore")

    start_time: float = Field(ge=0, description="Clip start in seconds")
    end_time: float = Field(gt=0, description="Clip end in seconds")
    topic: str = Field(default="", description="Short topic label")
    transcript: str = Field(default="", description="Verbatim transcript of the clip")
    suggested_title: str = Field(default="", description="Catchy title for the short")
    opening_hook: str = Field(default="", description="First line / hook")
    reason_for_selection: str = Field(default="", description="Why this clip works")
    estimated_duration: float | None = Field(default=None, ge=0)

    @model_validator(mode="after")
    def _validate_window(self) -> ClipSuggestion:
        if self.end_time <= self.start_time:
            raise ValueError("end_time must be greater than start_time")
        if self.estimated_duration is None:
            self.estimated_duration = round(self.end_time - self.start_time, 2)
        return self

    @property
    def duration(self) -> float:
        return round(self.end_time - self.start_time, 3)


class HighlightAnalysis(BaseModel):
    """Structured response expected from the highlight-detection prompt."""

    model_config = ConfigDict(extra="ignore")

    video_summary: str = ""
    main_topics: list[str] = Field(default_factory=list)
    clips: list[ClipSuggestion] = Field(default_factory=list)


# ------------------------------------------------------------ LLM: mode B
class InstructionSelection(BaseModel):
    """Structured response for natural-language clip selection (Mode B)."""

    model_config = ConfigDict(extra="ignore")

    found: bool = True
    start_time: float = Field(default=0.0, ge=0)
    end_time: float = Field(default=0.0, ge=0)
    topic: str = ""
    matched_quote: str = ""
    reason: str = ""
    confidence: float = Field(default=0.5, ge=0.0, le=1.0)

    @model_validator(mode="after")
    def _validate_window(self) -> InstructionSelection:
        if self.found and self.end_time <= self.start_time:
            raise ValueError("end_time must be greater than start_time when found=true")
        return self


# ---------------------------------------------------------------- metadata
class ClipMetadata(BaseModel):
    """Generated publishing metadata for a clip."""

    model_config = ConfigDict(extra="ignore")

    title: str = ""
    description: str = ""
    hashtags: list[str] = Field(default_factory=list)

    @field_validator("hashtags", mode="before")
    @classmethod
    def _normalise_hashtags(cls, value: Any) -> list[str]:
        if value is None:
            return []
        if isinstance(value, str):
            value = value.replace(",", " ").split()
        tags: list[str] = []
        for tag in value:
            tag = str(tag).strip()
            if not tag:
                continue
            if not tag.startswith("#"):
                tag = f"#{tag}"
            tag = "#" + "".join(ch for ch in tag[1:] if ch.isalnum() or ch == "_")
            if len(tag) > 1 and tag not in tags:
                tags.append(tag)
        return tags[:12]


class StoryScript(BaseModel):
    """LLM-authored script for a generated (prompt-to-clip) short."""

    model_config = ConfigDict(extra="ignore")

    title: str = ""
    narration: str = ""
    image_prompt: str = ""
    description: str = ""
    hashtags: list[str] = Field(default_factory=list)
    accent_color: str = "#1F6FEB"

    @field_validator("hashtags", mode="before")
    @classmethod
    def _normalise_hashtags(cls, value: Any) -> list[str]:
        return ClipMetadata._normalise_hashtags(value)

    @field_validator("accent_color")
    @classmethod
    def _check_color(cls, value: str) -> str:
        value = (value or "").strip()
        if len(value) == 7 and value.startswith("#"):
            try:
                int(value[1:], 16)
                return value.upper()
            except ValueError:
                pass
        return "#1F6FEB"

    @model_validator(mode="after")
    def _require_content(self) -> StoryScript:
        if not self.narration.strip():
            raise ValueError("narration must not be empty")
        return self

    def to_clip_metadata(self) -> ClipMetadata:
        """Adapt the script to the metadata shape used by rendered clips."""
        return ClipMetadata(
            title=self.title or self.narration[:60],
            description=self.description,
            hashtags=list(self.hashtags),
        )


# ------------------------------------------------------------------ config
class SubtitleOptions(BaseModel):
    model_config = ConfigDict(extra="forbid")

    enabled: bool = True
    font_name: str | None = None
    font_size: int | None = Field(default=None, ge=16, le=140)
    primary_color: str | None = None
    outline_color: str | None = None
    outline_width: int | None = Field(default=None, ge=0, le=12)
    margin_v: int | None = Field(default=None, ge=0, le=1200)
    uppercase: bool | None = None


class VideoOptions(BaseModel):
    model_config = ConfigDict(extra="forbid")

    framing_mode: Literal["auto", "crop", "pad"] | None = None
    speaker_aware: bool | None = None
    crf: int | None = Field(default=None, ge=14, le=32)
    preset: str | None = None


class JobSettings(BaseModel):
    """User-configurable knobs for a single job."""

    model_config = ConfigDict(extra="forbid")

    count: int = Field(default=5, ge=1, le=20)
    min_duration: float = Field(default=30.0, ge=5.0, le=180.0)
    max_duration: float = Field(default=60.0, ge=10.0, le=180.0)
    aspect_ratio: Literal["9:16", "1:1", "16:9"] = "9:16"
    subtitles: bool | SubtitleOptions = Field(default_factory=SubtitleOptions)
    video: VideoOptions = Field(default_factory=VideoOptions)

    @field_validator("subtitles", mode="before")
    @classmethod
    def _coerce_subtitles(cls, value: object) -> object:
        """Accept ``true``/``false`` as shorthand for ``{"enabled": ...}``."""
        if isinstance(value, bool):
            return SubtitleOptions(enabled=value)
        return value

    @model_validator(mode="after")
    def _check_durations(self) -> JobSettings:
        if self.max_duration < self.min_duration:
            raise ValueError("max_duration must be >= min_duration")
        return self


# --------------------------------------------------------------------- API
class CreateJobRequest(BaseModel):
    """Request body for URL-based job creation."""

    url: str = Field(min_length=8, max_length=2048)
    mode: JobMode = "auto"
    instruction: str | None = Field(default=None, max_length=2000)
    settings: JobSettings = Field(default_factory=JobSettings)
    confirm_rights: bool = Field(
        default=False,
        description=(
            "Must be true: you confirm you own the video or have permission to "
            "download and repurpose it."
        ),
    )

    @model_validator(mode="after")
    def _instruction_required(self) -> CreateJobRequest:
        if self.mode == "instruction" and not (self.instruction or "").strip():
            raise ValueError("instruction is required when mode='instruction'")
        return self


class PromptJobRequest(BaseModel):
    """Request body for prompt-to-clip generation.

    No source video is involved: the LLM writes a short narration from
    ``situation``, an image model paints a matching background, and a TTS
    voice reads the script over it.
    """

    model_config = ConfigDict(extra="forbid")

    situation: str = Field(min_length=10, max_length=2000)
    settings: JobSettings = Field(default_factory=JobSettings)
    duration: float = Field(default=30.0, ge=10.0, le=90.0)


class ClipResponse(BaseModel):
    id: str
    idx: int
    start_time: float
    end_time: float
    duration: float
    topic: str | None = None
    title: str | None = None
    description: str | None = None
    hashtags: list[str] = Field(default_factory=list)
    opening_hook: str | None = None
    reason: str | None = None
    transcript: str | None = None
    status: str = "pending"
    error: str | None = None
    width: int | None = None
    height: int | None = None
    size_bytes: int | None = None
    download_url: str | None = None
    subtitle_url: str | None = None
    thumbnail_url: str | None = None


class JobResponse(BaseModel):
    id: str
    mode: JobMode
    status: JobStatus
    stage: str | None = None
    progress: float = 0.0
    source_type: SourceType
    source_url: str | None = None
    instruction: str | None = None
    settings: dict[str, Any] = Field(default_factory=dict)
    error: str | None = None
    attempts: int = 0
    clip_count: int = 0
    created_at: datetime | str | None = None
    updated_at: datetime | str | None = None
    clips: list[ClipResponse] = Field(default_factory=list)


class JobListResponse(BaseModel):
    jobs: list[JobResponse]
    total: int


class JobCreatedResponse(BaseModel):
    job_id: str
    status: JobStatus
    deduplicated: bool = False


class TranscriptResponse(BaseModel):
    job_id: str
    language: str | None = None
    duration: float
    text: str
    segments: list[TranscriptSegment]
    cached: bool = False


class UsageResponse(BaseModel):
    window_days: int
    llm_tokens: float
    audio_seconds: float
    llm_token_budget: int
    audio_second_budget: int
    llm_remaining: float
    audio_remaining: float
    quota_guard_enabled: bool


class HealthResponse(BaseModel):
    status: Literal["ok", "degraded"]
    version: str
    environment: str
    ffmpeg: bool
    ffprobe: bool
    groq_configured: bool
    database: bool
    storage_writable: bool
    details: dict[str, Any] = Field(default_factory=dict)


# ------------------------------------------------------------------ worker
class WorkerClaimRequest(BaseModel):
    worker_id: str = Field(min_length=1, max_length=64)


class WorkerClaimResponse(BaseModel):
    job: dict[str, Any] | None = None


class WorkerProgressRequest(BaseModel):
    worker_id: str
    stage: str | None = None
    progress: Annotated[float, Field(ge=0.0, le=1.0)] | None = None
    message: str | None = Field(default=None, max_length=500)


class WorkerClipReport(BaseModel):
    idx: int
    start_time: float
    end_time: float
    title: str | None = None
    description: str | None = None
    hashtags: list[str] = Field(default_factory=list)
    topic: str | None = None
    opening_hook: str | None = None
    reason: str | None = None
    transcript: str | None = None
    file_path: str | None = None
    subtitle_path: str | None = None
    width: int | None = None
    height: int | None = None
    size_bytes: int | None = None
    status: str = "completed"
    error: str | None = None


class WorkerCompleteRequest(BaseModel):
    worker_id: str
    clips: list[WorkerClipReport] = Field(default_factory=list)
    result: dict[str, Any] = Field(default_factory=dict)


class WorkerFailRequest(BaseModel):
    worker_id: str
    error: str = Field(max_length=2000)
    retryable: bool = False
