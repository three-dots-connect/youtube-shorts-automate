"""Provider-agnostic LLM/transcription interface plus JSON helpers."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Protocol, TypeVar, runtime_checkable

from pydantic import BaseModel, ValidationError

from app.models.schemas import TranscriptResult

T = TypeVar("T", bound=BaseModel)

_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)```", re.DOTALL | re.IGNORECASE)


class LLMError(Exception):
    """Raised when the provider cannot produce a usable answer."""


class LLMJsonError(LLMError):
    """Raised when the model output cannot be coerced into the target schema."""

    def __init__(self, message: str, *, raw: str = "", attempts: int = 0) -> None:
        super().__init__(message)
        self.raw = raw
        self.attempts = attempts


@runtime_checkable
class LLMProvider(Protocol):
    """Minimal surface the pipeline needs from an AI provider."""

    name: str

    async def chat_json(
        self,
        *,
        system: str,
        user: str,
        schema: type[T],
        max_tokens: int | None = None,
        temperature: float | None = None,
        job_id: str | None = None,
    ) -> T: ...

    async def transcribe(
        self,
        audio_path: Path,
        *,
        language: str | None = None,
        prompt: str | None = None,
        job_id: str | None = None,
    ) -> TranscriptResult: ...

    async def speech(
        self,
        text: str,
        *,
        out_path: Path,
        voice: str | None = None,
        model: str | None = None,
        speed: float | None = None,
        job_id: str | None = None,
    ) -> Path: ...

    async def aclose(self) -> None: ...


def extract_json_payload(text: str) -> Any:
    """Best-effort extraction of a JSON value from an LLM response.

    Handles markdown fences, leading prose and trailing commentary.
    """
    if not text or not text.strip():
        raise LLMJsonError("Empty response from model", raw=text)

    candidate = text.strip()
    fenced = _FENCE_RE.search(candidate)
    if fenced:
        candidate = fenced.group(1).strip()

    try:
        return json.loads(candidate)
    except json.JSONDecodeError:
        pass

    # Scan for the first balanced JSON object/array.
    for opener, closer in (("{", "}"), ("[", "]")):
        start = candidate.find(opener)
        if start == -1:
            continue
        depth = 0
        in_string = False
        escape = False
        for idx in range(start, len(candidate)):
            ch = candidate[idx]
            if in_string:
                if escape:
                    escape = False
                elif ch == "\\":
                    escape = True
                elif ch == '"':
                    in_string = False
                continue
            if ch == '"':
                in_string = True
            elif ch == opener:
                depth += 1
            elif ch == closer:
                depth -= 1
                if depth == 0:
                    snippet = candidate[start : idx + 1]
                    try:
                        return json.loads(snippet)
                    except json.JSONDecodeError:
                        break
    raise LLMJsonError("No parsable JSON found in model response", raw=text[:2000])


def parse_model(text: str, schema: type[T]) -> T:
    """Parse ``text`` into ``schema``, raising :class:`LLMJsonError` on failure."""
    payload = extract_json_payload(text)
    if isinstance(payload, list) and issubclass(schema, BaseModel):
        # Tolerate a bare list when the schema wraps a single collection field.
        fields = list(schema.model_fields)
        if len(fields) == 1:
            payload = {fields[0]: payload}
    try:
        return schema.model_validate(payload)
    except ValidationError as exc:
        raise LLMJsonError(
            f"Model output failed schema validation: {exc.error_count()} error(s)",
            raw=json.dumps(payload)[:2000],
        ) from exc


def estimate_tokens(text: str) -> int:
    """Rough token estimate (~4 chars/token) used for budget pre-checks."""
    return max(1, len(text) // 4)
