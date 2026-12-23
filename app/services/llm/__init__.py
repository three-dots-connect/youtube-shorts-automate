"""Provider factory for AI services."""

from __future__ import annotations

from app.config import Settings, get_settings
from app.core.errors import ExternalServiceError
from app.core.logging import get_logger
from app.services.llm.base import LLMProvider
from app.services.llm.groq_client import GroqClient
from app.services.llm.mock import MockProvider

log = get_logger(__name__)

__all__ = ["GroqClient", "LLMProvider", "MockProvider", "get_provider"]


def get_provider(settings: Settings | None = None, *, force_mock: bool = False) -> LLMProvider:
    """Return the configured AI provider.

    Uses Groq when an API key is present.  Falls back to the offline mock only
    when ``ALLOW_MOCK_AI`` is enabled (default in local development), so a
    misconfigured production deployment fails loudly instead of silently
    producing fake results.
    """
    settings = settings or get_settings()
    if force_mock:
        return MockProvider()
    if settings.groq_configured:
        return GroqClient(settings)
    if settings.allow_mock_ai:
        log.warning(
            "GROQ_API_KEY is not set - using the offline mock provider. "
            "Results are synthetic and for pipeline testing only."
        )
        return MockProvider()
    raise ExternalServiceError(
        "No AI provider configured: set GROQ_API_KEY (and disable ALLOW_MOCK_AI in production)."
    )
