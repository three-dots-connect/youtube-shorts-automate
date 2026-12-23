"""Free-tier usage accounting and quota guards.

Every Groq call records its consumption.  Before a call the orchestrator asks
this module whether the monthly budget still allows it; when the budget is
exhausted the job is *paused* (never silently upgraded to a paid tier).
"""

from __future__ import annotations

from dataclasses import dataclass

from app.config import Settings, get_settings
from app.core import db
from app.core.errors import QuotaExceeded
from app.core.logging import get_logger

log = get_logger(__name__)

KIND_LLM_TOKENS = "llm_tokens"
KIND_AUDIO_SECONDS = "audio_seconds"


@dataclass(slots=True)
class UsageSnapshot:
    window_days: int
    llm_tokens: float
    audio_seconds: float
    llm_token_budget: int
    audio_second_budget: int

    @property
    def llm_remaining(self) -> float:
        return max(0.0, self.llm_token_budget - self.llm_tokens)

    @property
    def audio_remaining(self) -> float:
        return max(0.0, self.audio_second_budget - self.audio_seconds)


def snapshot(settings: Settings | None = None, window_days: int = 30) -> UsageSnapshot:
    settings = settings or get_settings()
    totals = db.usage_totals(days=window_days)
    return UsageSnapshot(
        window_days=window_days,
        llm_tokens=totals.get(KIND_LLM_TOKENS, 0.0),
        audio_seconds=totals.get(KIND_AUDIO_SECONDS, 0.0),
        llm_token_budget=settings.monthly_llm_token_budget,
        audio_second_budget=settings.monthly_audio_second_budget,
    )


def record_llm_tokens(tokens: int, *, model: str, job_id: str | None = None) -> None:
    if tokens <= 0:
        return
    db.record_usage(
        provider="groq", kind=KIND_LLM_TOKENS, units=float(tokens), model=model, job_id=job_id
    )


def record_audio_seconds(seconds: float, *, model: str, job_id: str | None = None) -> None:
    if seconds <= 0:
        return
    db.record_usage(
        provider="groq", kind=KIND_AUDIO_SECONDS, units=float(seconds), model=model, job_id=job_id
    )


def ensure_llm_budget(estimated_tokens: int, settings: Settings | None = None) -> None:
    """Raise :class:`QuotaExceeded` when the LLM budget cannot absorb the call."""
    settings = settings or get_settings()
    if not settings.quota_guard_enabled:
        return
    snap = snapshot(settings)
    if snap.llm_remaining < estimated_tokens:
        log.warning(
            "LLM budget exhausted: remaining=%.0f estimated=%s",
            snap.llm_remaining,
            estimated_tokens,
        )
        raise QuotaExceeded(
            "Monthly LLM token budget exhausted. The job was paused instead of switching to a "
            "paid tier. Raise MONTHLY_LLM_TOKEN_BUDGET or wait for the quota window to reset.",
            details={
                "remaining_tokens": snap.llm_remaining,
                "estimated_tokens": estimated_tokens,
                "budget": snap.llm_token_budget,
            },
        )


def ensure_audio_budget(seconds: float, settings: Settings | None = None) -> None:
    """Raise :class:`QuotaExceeded` when the transcription budget is exhausted."""
    settings = settings or get_settings()
    if not settings.quota_guard_enabled:
        return
    snap = snapshot(settings)
    if snap.audio_remaining < seconds:
        log.warning(
            "Audio budget exhausted: remaining=%.0fs requested=%.0fs",
            snap.audio_remaining,
            seconds,
        )
        raise QuotaExceeded(
            "Monthly audio transcription budget exhausted. The job was paused instead of "
            "switching to a paid tier.",
            details={
                "remaining_seconds": snap.audio_remaining,
                "requested_seconds": seconds,
                "budget": snap.audio_second_budget,
            },
        )
