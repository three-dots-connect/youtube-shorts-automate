"""Text-to-speech for generated clips.

Two backends are supported:

* **Groq Orpheus** (``tts_provider="groq"``) - high quality, but the Groq
  organisation must accept the model terms once in the console.
* **edge-tts** (``tts_provider="edge"``) - free, keyless Microsoft neural
  voices. No signup, no terms screen.

``tts_provider="auto"`` (the default) tries Groq first and transparently
falls back to edge-tts, so generated clips work out of the box.
"""

from __future__ import annotations

import logging
from pathlib import Path

from app.config import Settings
from app.core.errors import ExternalServiceError, ProcessingFailure
from app.services.llm.base import LLMError, LLMProvider

log = logging.getLogger(__name__)


async def synthesize(
    provider: LLMProvider,
    text: str,
    out_path: Path,
    *,
    settings: Settings,
    job_id: str | None = None,
) -> Path:
    """Render ``text`` to speech at ``out_path`` and return the path."""
    if not settings.tts_enabled:
        raise ProcessingFailure("Text-to-speech is disabled (TTS_ENABLED=false).")

    text = " ".join(text.split())
    if not text:
        raise ProcessingFailure("Nothing to narrate: the generated script is empty.")

    chain = _provider_chain(settings)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    failures: list[str] = []
    for name in chain:
        try:
            if name == "groq":
                await _synthesize_groq(provider, text, out_path, settings=settings, job_id=job_id)
            elif name == "edge":
                await _synthesize_edge(text, out_path, settings=settings)
            else:  # pragma: no cover - guarded by config validation
                raise ProcessingFailure(f"Unknown TTS provider {name!r}.")
        except (LLMError, ExternalServiceError, ProcessingFailure) as exc:
            failures.append(f"{name}: {exc}")
            log.warning("TTS provider %s failed: %s", name, exc)
            continue
        except Exception as exc:  # noqa: BLE001 - edge-tts raises assorted errors
            failures.append(f"{name}: {exc}")
            log.warning("TTS provider %s failed: %s", name, exc)
            continue

        if out_path.exists() and out_path.stat().st_size > 0:
            log.info("TTS via %s -> %s (%s bytes)", name, out_path, out_path.stat().st_size)
            return out_path
        failures.append(f"{name}: produced no audio")

    raise ProcessingFailure("Could not synthesise narration. " + " | ".join(failures))


def _provider_chain(settings: Settings) -> list[str]:
    choice = (settings.tts_provider or "auto").strip().lower()
    if choice == "groq":
        return ["groq"]
    if choice == "edge":
        return ["edge"]
    return ["groq", "edge"]


async def _synthesize_groq(
    provider: LLMProvider,
    text: str,
    out_path: Path,
    *,
    settings: Settings,
    job_id: str | None,
) -> None:
    log.info("Synthesising %s chars with Groq %s", len(text), settings.tts_model)
    try:
        await provider.speech(
            text,
            out_path=out_path,
            voice=settings.tts_groq_voice,
            model=settings.tts_model,
            speed=settings.tts_speed,
            job_id=job_id,
        )
    except (LLMError, ExternalServiceError) as exc:
        message = str(exc)
        if "terms" in message.lower() or "accept" in message.lower():
            raise ProcessingFailure(
                "Groq TTS needs a one-time terms acceptance for this organisation. "
                "Open https://console.groq.com/playground?model=canopylabs%2Forpheus-v1-english "
                "and accept the model terms, or set TTS_PROVIDER=edge to use the free "
                "edge-tts voices instead."
            ) from exc
        raise


async def _synthesize_edge(text: str, out_path: Path, *, settings: Settings) -> None:
    try:
        import edge_tts
    except ImportError as exc:  # pragma: no cover - dependency is declared
        raise ProcessingFailure("edge-tts is not installed. Run: uv pip install edge-tts") from exc

    log.info("Synthesising %s chars with edge-tts %s", len(text), settings.tts_edge_voice)
    communicate = edge_tts.Communicate(
        text,
        settings.tts_edge_voice,
        rate=settings.tts_edge_rate,
    )
    await communicate.save(str(out_path))
