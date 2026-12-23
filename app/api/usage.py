"""Usage and budget reporting endpoints."""

from __future__ import annotations

from fastapi import APIRouter, Depends, Query

from app.config import get_settings
from app.core import db
from app.core.security import require_api_token

router = APIRouter(prefix="/usage", tags=["usage"], dependencies=[Depends(require_api_token)])


@router.get("")
def usage(days: int = Query(default=30, ge=1, le=365)) -> dict:
    settings = get_settings()
    totals = db.usage_totals(days=days)
    llm_tokens = totals.get("llm_tokens", 0.0)
    audio_seconds = totals.get("audio_seconds", 0.0)
    return {
        "window_days": days,
        "totals": totals,
        "budget": {
            "llm_tokens": settings.monthly_llm_token_budget,
            "audio_seconds": settings.monthly_audio_second_budget,
            "llm_tokens_used_pct": round(100 * llm_tokens / settings.monthly_llm_token_budget, 2)
            if settings.monthly_llm_token_budget
            else None,
            "audio_seconds_used_pct": round(
                100 * audio_seconds / settings.monthly_audio_second_budget, 2
            )
            if settings.monthly_audio_second_budget
            else None,
            "guard_enabled": settings.quota_guard_enabled,
        },
        "provider": {
            "llm_model": settings.groq_llm_model,
            "whisper_model": settings.groq_whisper_model,
            "configured": bool(settings.groq_api_key),
        },
    }
