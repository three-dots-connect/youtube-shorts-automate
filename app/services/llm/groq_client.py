"""Groq REST client: chat completions (JSON mode) and Whisper transcription.

Implemented directly on ``httpx`` so that retry policy, rate-limit handling and
free-tier accounting stay explicit and testable.
"""

from __future__ import annotations

import asyncio
import json
import random
from pathlib import Path
from typing import Any, TypeVar

import httpx
from pydantic import BaseModel

from app.config import Settings, get_settings
from app.core.errors import ExternalServiceError, QuotaExceeded, RateLimited
from app.core.logging import get_logger
from app.models.schemas import TranscriptResult, TranscriptSegment
from app.services import usage
from app.services.llm.base import (
    LLMError,
    LLMJsonError,
    estimate_tokens,
    parse_model,
)

log = get_logger(__name__)

T = TypeVar("T", bound=BaseModel)

_RETRYABLE_STATUS = {408, 409, 425, 429, 500, 502, 503, 504}
_JSON_REPAIR_ATTEMPTS = 2


class GroqClient:
    """Async Groq API client with retries, JSON repair and usage accounting."""

    name = "groq"

    def __init__(
        self,
        settings: Settings | None = None,
        *,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self._client = client
        self._owns_client = client is None

    # ------------------------------------------------------------- plumbing
    def _http(self) -> httpx.AsyncClient:
        if self._client is None:
            self._client = httpx.AsyncClient(
                base_url=self.settings.groq_base_url.rstrip("/"),
                timeout=httpx.Timeout(self.settings.groq_timeout_seconds, connect=15.0),
                headers={
                    "Authorization": f"Bearer {self.settings.groq_api_key or ''}",
                    "User-Agent": "shorts-agent/1.0",
                },
            )
        return self._client

    async def aclose(self) -> None:
        if self._client is not None and self._owns_client:
            await self._client.aclose()
            self._client = None

    def _require_key(self) -> None:
        if not self.settings.groq_api_key:
            raise ExternalServiceError(
                "GROQ_API_KEY is not configured. Add it to your .env file to enable "
                "transcription and content analysis."
            )

    async def _request(self, method: str, url: str, **kwargs: Any) -> httpx.Response:
        """Execute a request with exponential backoff on retryable failures."""
        attempts = max(1, self.settings.groq_max_retries)
        last_error: Exception | None = None
        for attempt in range(1, attempts + 1):
            try:
                response = await self._http().request(method, url, **kwargs)
            except httpx.TimeoutException as exc:
                last_error = exc
                log.warning("Groq request timed out (attempt %s/%s)", attempt, attempts)
            except httpx.HTTPError as exc:
                last_error = exc
                log.warning("Groq transport error (attempt %s/%s): %s", attempt, attempts, exc)
            else:
                if response.status_code < 400:
                    return response
                if response.status_code == 429:
                    retry_after = _retry_after_seconds(response)
                    if attempt == attempts:
                        raise RateLimited(
                            "Groq rate limit reached. The job will be retried later.",
                            details={"retry_after": retry_after},
                        )
                    log.warning("Groq 429, sleeping %.1fs", retry_after)
                    await asyncio.sleep(retry_after)
                    continue
                if response.status_code == 413:
                    raise ExternalServiceError(
                        "Groq rejected the upload as too large (HTTP 413). Lower "
                        "TRANSCRIBE_CHUNK_SECONDS or AUDIO_BITRATE.",
                        details={"status": 413},
                    )
                if response.status_code in _RETRYABLE_STATUS and attempt < attempts:
                    await asyncio.sleep(_backoff(attempt))
                    continue
                raise ExternalServiceError(
                    f"Groq API error {response.status_code}: {_short_body(response)}",
                    details={"status": response.status_code},
                )
            if attempt < attempts:
                await asyncio.sleep(_backoff(attempt))
        raise ExternalServiceError(f"Groq request failed after {attempts} attempts: {last_error}")

    # ------------------------------------------------------------ chat/json
    async def chat_json(
        self,
        *,
        system: str,
        user: str,
        schema: type[T],
        max_tokens: int | None = None,
        temperature: float | None = None,
        job_id: str | None = None,
    ) -> T:
        self._require_key()
        max_tokens = max_tokens or self.settings.groq_max_output_tokens
        temperature = self.settings.llm_temperature if temperature is None else temperature

        usage.ensure_llm_budget(estimate_tokens(system + user) + max_tokens, self.settings)

        messages: list[dict[str, str]] = [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ]
        last_error: LLMJsonError | None = None

        for attempt in range(_JSON_REPAIR_ATTEMPTS + 1):
            raw, tokens = await self._chat(
                messages, max_tokens=max_tokens, temperature=temperature, job_id=job_id
            )
            try:
                return parse_model(raw, schema)
            except LLMJsonError as exc:
                last_error = exc
                log.warning(
                    "Invalid JSON from model (attempt %s/%s): %s",
                    attempt + 1,
                    _JSON_REPAIR_ATTEMPTS + 1,
                    exc,
                )
                if attempt == _JSON_REPAIR_ATTEMPTS:
                    break
                messages = [
                    *messages,
                    {"role": "assistant", "content": raw[:6000]},
                    {
                        "role": "user",
                        "content": (
                            "Your previous answer was not valid JSON for the required schema. "
                            f"Validation error: {exc}. Reply with ONLY a corrected JSON object. "
                            "No markdown, no commentary."
                        ),
                    },
                ]
        raise LLMJsonError(
            "The model repeatedly returned invalid JSON. Try again or reduce the transcript "
            "chunk size.",
            raw=(last_error.raw if last_error else ""),
            attempts=_JSON_REPAIR_ATTEMPTS + 1,
        )

    async def _chat(
        self,
        messages: list[dict[str, str]],
        *,
        max_tokens: int,
        temperature: float,
        job_id: str | None,
    ) -> tuple[str, int]:
        payload = {
            "model": self.settings.groq_llm_model,
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "response_format": {"type": "json_object"},
        }
        if self.settings.groq_reasoning_effort:
            payload["reasoning_effort"] = self.settings.groq_reasoning_effort
        try:
            response = await self._request("POST", "/chat/completions", json=payload)
        except ExternalServiceError as exc:
            fallback = self.settings.groq_llm_fallback_model
            if not fallback or fallback == payload["model"]:
                raise
            log.warning("Primary model failed (%s); retrying with %s", exc, fallback)
            payload["model"] = fallback
            response = await self._request("POST", "/chat/completions", json=payload)

        data = response.json()
        choices = data.get("choices") or []
        if not choices:
            raise LLMError("Groq returned no choices")
        content = (choices[0].get("message") or {}).get("content") or ""
        total_tokens = int((data.get("usage") or {}).get("total_tokens") or 0)
        usage.record_llm_tokens(
            total_tokens, model=data.get("model", payload["model"]), job_id=job_id
        )
        log.debug("chat ok model=%s tokens=%s", data.get("model"), total_tokens)
        return content, total_tokens

    # --------------------------------------------------------- transcription
    async def transcribe(
        self,
        audio_path: Path,
        *,
        language: str | None = None,
        prompt: str | None = None,
        job_id: str | None = None,
    ) -> TranscriptResult:
        self._require_key()
        audio_path = Path(audio_path)
        if not audio_path.is_file():
            raise LLMError(f"Audio file not found: {audio_path}")

        size_mb = audio_path.stat().st_size / (1024 * 1024)
        if size_mb > self.settings.whisper_max_chunk_mb:
            raise LLMError(
                f"Audio chunk is {size_mb:.1f} MB which exceeds the "
                f"{self.settings.whisper_max_chunk_mb} MB limit; reduce WHISPER_CHUNK_SECONDS."
            )

        data: dict[str, Any] = {
            "model": self.settings.groq_whisper_model,
            "response_format": "verbose_json",
            "temperature": "0",
        }
        if language:
            data["language"] = language
        if prompt:
            data["prompt"] = prompt[:900]

        audio_bytes = await asyncio.to_thread(audio_path.read_bytes)
        files = {"file": (audio_path.name, audio_bytes, "audio/mpeg")}
        response = await self._request("POST", "/audio/transcriptions", data=data, files=files)

        payload = response.json()
        segments = [
            TranscriptSegment(
                start=float(seg.get("start", 0.0)),
                end=float(seg.get("end", seg.get("start", 0.0))),
                text=str(seg.get("text", "")).strip(),
            )
            for seg in payload.get("segments") or []
            if str(seg.get("text", "")).strip()
        ]
        duration = float(payload.get("duration") or (segments[-1].end if segments else 0.0))
        usage.record_audio_seconds(duration, model=self.settings.groq_whisper_model, job_id=job_id)
        return TranscriptResult(
            language=payload.get("language"),
            duration=duration,
            segments=segments,
            text=str(payload.get("text", "")).strip(),
            model=self.settings.groq_whisper_model,
        )

    # ---------------------------------------------------------------- speech
    async def speech(
        self,
        text: str,
        *,
        out_path: Path,
        voice: str | None = None,
        model: str | None = None,
        speed: float | None = None,
        job_id: str | None = None,
    ) -> Path:
        """Synthesise speech with Groq TTS and write it to ``out_path``."""
        self._require_key()
        text = text.strip()
        if not text:
            raise LLMError("Cannot synthesise speech from empty text")
        payload: dict[str, Any] = {
            "model": model or self.settings.tts_model,
            "input": text,
            "voice": voice or self.settings.tts_voice,
            "response_format": "wav",
        }
        if speed and speed != 1.0:
            payload["speed"] = speed
        response = await self._request("POST", "/audio/speech", json=payload)
        out_path = Path(out_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        await asyncio.to_thread(out_path.write_bytes, response.content)
        if out_path.stat().st_size == 0:
            raise LLMError("Groq TTS returned an empty audio file")
        log.info("Synthesised %s chars of speech -> %s", len(text), out_path.name)
        return out_path

    # --------------------------------------------------------------- models
    async def list_models(self) -> list[dict[str, Any]]:
        """Return the model catalogue (used by scripts/verify_groq.py)."""
        self._require_key()
        response = await self._request("GET", "/models")
        return list(response.json().get("data") or [])


def _backoff(attempt: int) -> float:
    jitter = random.uniform(0, 0.5)  # noqa: S311 - jitter, not security sensitive
    return min(30.0, (2 ** (attempt - 1)) + jitter)


def _retry_after_seconds(response: httpx.Response) -> float:
    header = response.headers.get("retry-after")
    if header:
        try:
            return min(60.0, max(1.0, float(header)))
        except ValueError:
            pass
    try:
        body = response.json()
        if isinstance(body, dict) and "retry_after" in body:
            return min(60.0, max(1.0, float(body["retry_after"])))
    except (json.JSONDecodeError, ValueError, TypeError):
        pass
    return 5.0


def _short_body(response: httpx.Response, limit: int = 300) -> str:
    try:
        return str(response.json())[:limit]
    except (json.JSONDecodeError, ValueError):
        return response.text[:limit]


__all__ = ["GroqClient", "QuotaExceeded"]
