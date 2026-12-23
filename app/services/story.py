"""Turn a short situation description into a narrated Short script.

The LLM writes the narration, the illustration prompt and the publishing
metadata in one call. Everything downstream (image, speech, subtitles) is
derived from that single JSON object, so a prompt job is fully reproducible
from its stored script.
"""

from __future__ import annotations

import re

from app.config import Settings, get_settings
from app.core.errors import ValidationFailure
from app.core.logging import get_logger
from app.models.schemas import StoryScript
from app.services import prompts
from app.services.llm.base import LLMProvider

log = get_logger(__name__)

# Roughly 2.6 spoken English words per second at a natural narration pace.
WORDS_PER_SECOND = 2.6
MIN_NARRATION_WORDS = 35
MAX_NARRATION_WORDS = 140

_HEX_RE = re.compile(r"^#(?:[0-9a-fA-F]{6})$")
_TAG_RE = re.compile(r"^#[a-z0-9_]+$")


def target_words(seconds: float) -> int:
    """How many words a narration of ``seconds`` should contain."""
    return max(MIN_NARRATION_WORDS, int(round(seconds * WORDS_PER_SECOND)))


def _clean_text(value: str) -> str:
    text = " ".join(str(value).split())
    return text.strip().strip('"').strip()


def _clean_hashtags(values: list[str]) -> list[str]:
    tags: list[str] = []
    for raw in values or []:
        tag = str(raw).strip().lower().replace(" ", "")
        if not tag:
            continue
        if not tag.startswith("#"):
            tag = "#" + tag
        tag = re.sub(r"[^#a-z0-9_]", "", tag)
        if len(tag) > 1 and _TAG_RE.match(tag) and tag not in tags:
            tags.append(tag)
    return tags[:6]


def _clean_color(value: str | None) -> str:
    candidate = (value or "").strip()
    return candidate.upper() if _HEX_RE.match(candidate) else "#1F6FEB"


def normalize_script(script: StoryScript, *, target_seconds: float) -> StoryScript:
    """Repair the model output so downstream steps can trust it."""
    narration = _clean_text(script.narration)
    words = narration.split()
    limit = MAX_NARRATION_WORDS
    if len(words) > limit:
        # Cut on a sentence boundary when possible so the audio does not stop
        # mid-thought.
        trimmed = " ".join(words[:limit])
        cut = max(trimmed.rfind(". "), trimmed.rfind("! "), trimmed.rfind("? "))
        narration = trimmed[: cut + 1] if cut > limit // 2 else trimmed + "."
    if len(narration.split()) < MIN_NARRATION_WORDS:
        raise ValidationFailure(
            f"narration too short ({len(narration.split())} words); "
            f"expected about {target_words(target_seconds)}"
        )

    image_prompt = _clean_text(script.image_prompt)
    if len(image_prompt) < 20:
        raise ValidationFailure("image_prompt is too short to render a useful illustration")

    title = _clean_text(script.title)[:70] or narration[:60]
    description = _clean_text(script.description) or narration[:160]
    hashtags = _clean_hashtags(script.hashtags) or ["#shorts"]

    return StoryScript(
        title=title,
        narration=narration,
        image_prompt=image_prompt,
        description=description,
        hashtags=hashtags,
        accent_color=_clean_color(script.accent_color),
    )


async def generate_script(
    provider: LLMProvider,
    situation: str,
    *,
    settings: Settings | None = None,
    job_id: str | None = None,
    style_note: str = "",
) -> StoryScript:
    """Ask the LLM for a complete Short script for ``situation``."""
    settings = settings or get_settings()
    situation = " ".join(situation.split())
    if len(situation) < 8:
        raise ValidationFailure("situation is too short; describe it in at least a few words")

    seconds = settings.prompt_target_seconds
    user = prompts.STORY_USER.format(
        situation=situation,
        seconds=seconds,
        words=target_words(seconds),
        style_note=style_note.strip(),
    )
    script = await provider.chat_json(
        system=prompts.STORY_SYSTEM,
        user=user,
        schema=StoryScript,
        job_id=job_id,
    )
    normalized = normalize_script(script, target_seconds=seconds)
    log.info(
        "story written: %d words, %d hashtags",
        len(normalized.narration.split()),
        len(normalized.hashtags),
    )
    return normalized
