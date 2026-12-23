"""Publishing metadata generation (titles, descriptions, hashtags)."""

from __future__ import annotations

import re

from app.config import Settings, get_settings
from app.core.async_utils import run_sync
from app.core.logging import get_logger
from app.models.schemas import ClipMetadata, ClipSuggestion
from app.services import prompts
from app.services.llm.base import LLMError, LLMProvider

log = get_logger(__name__)

_STOPWORDS = {
    "the",
    "and",
    "for",
    "that",
    "this",
    "with",
    "you",
    "your",
    "are",
    "was",
    "were",
    "have",
    "has",
    "had",
    "but",
    "not",
    "from",
    "they",
    "them",
    "then",
    "than",
    "into",
    "about",
    "what",
    "when",
    "where",
    "which",
    "will",
    "would",
    "could",
    "should",
    "there",
    "here",
    "just",
    "like",
    "very",
    "really",
    "some",
    "more",
    "most",
    "also",
    "because",
    "been",
    "being",
    "does",
    "did",
    "doing",
    "how",
    "why",
    "who",
    "our",
}


def fallback_metadata(clip: ClipSuggestion) -> ClipMetadata:
    """Deterministic metadata used when the LLM is unavailable."""
    title = (clip.suggested_title or clip.topic or "Highlight").strip()
    if len(title) > 70:
        title = title[:67].rstrip() + "..."
    body = re.sub(r"\s+", " ", clip.transcript or "").strip()
    description = body[:180].rstrip()
    if body and len(body) > 180:
        description += "..."

    tags: list[str] = ["#shorts"]
    for word in re.findall(r"[A-Za-z][A-Za-z0-9]{3,}", f"{clip.topic} {body}"):
        tag = f"#{word.lower()}"
        if word.lower() in _STOPWORDS or tag in tags:
            continue
        tags.append(tag)
        if len(tags) >= 5:
            break
    return ClipMetadata(title=title, description=description, hashtags=tags)


async def generate_metadata(
    clip: ClipSuggestion,
    *,
    provider: LLMProvider,
    settings: Settings | None = None,
    job_id: str | None = None,
) -> ClipMetadata:
    """Generate metadata for one clip, degrading gracefully on LLM failure."""
    settings = settings or get_settings()
    try:
        metadata = await provider.chat_json(
            system=prompts.METADATA_SYSTEM,
            user=prompts.METADATA_USER.format(
                topic=clip.topic or "highlight",
                duration=clip.duration,
                transcript=(clip.transcript or "")[:6000],
            ),
            schema=ClipMetadata,
            max_tokens=600,
            job_id=job_id,
        )
    except LLMError as exc:
        log.warning("metadata generation failed (%s); using fallback", exc)
        return fallback_metadata(clip)

    if not metadata.title.strip():
        metadata.title = fallback_metadata(clip).title
    if not metadata.hashtags:
        metadata.hashtags = fallback_metadata(clip).hashtags
    return metadata


def generate_metadata_sync(
    clip: ClipSuggestion,
    *,
    provider: LLMProvider,
    settings: Settings | None = None,
    job_id: str | None = None,
) -> ClipMetadata:
    """Blocking wrapper around :func:`generate_metadata`."""
    return run_sync(generate_metadata(clip, provider=provider, settings=settings, job_id=job_id))
