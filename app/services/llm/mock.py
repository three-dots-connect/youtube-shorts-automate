"""Deterministic offline provider used by tests and for local dry-runs.

It never performs network I/O, so the whole pipeline can be exercised without a
Groq key.  Responses are either pre-registered (``responses=[...]``) or
synthesised from the requested schema.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, TypeVar

from pydantic import BaseModel

from app.models.schemas import (
    ClipMetadata,
    HighlightAnalysis,
    InstructionSelection,
    TranscriptResult,
    TranscriptSegment,
)
from app.services.llm.base import LLMError

T = TypeVar("T", bound=BaseModel)

_SAMPLE_LINES = [
    "Welcome back to the channel, today we are talking about AI agents.",
    "An agent is a loop: it observes, it reasons, and then it acts.",
    "The important part is the tool layer, because that is where the model touches reality.",
    "If you give an agent the wrong tools, it will confidently do the wrong thing.",
    "So the first rule of agent design is: keep the action surface small.",
    "Second rule, always log every tool call so you can replay the failure later.",
    "That is how you build something reliable instead of something impressive.",
]


class MockProvider:
    """Offline stand-in for :class:`~app.services.llm.groq_client.GroqClient`."""

    name = "mock"

    def __init__(
        self,
        *,
        responses: list[Any] | None = None,
        transcript: TranscriptResult | None = None,
        duration: float = 600.0,
        fail_json_times: int = 0,
    ) -> None:
        self._responses = list(responses or [])
        self._transcript = transcript
        self.duration = duration
        self.fail_json_times = fail_json_times
        self.calls: list[dict[str, Any]] = []

    async def aclose(self) -> None:  # pragma: no cover - nothing to close
        return None

    # ------------------------------------------------------------------ chat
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
        self.calls.append({"schema": schema.__name__, "system": system, "user": user})

        if self.fail_json_times > 0:
            self.fail_json_times -= 1
            raise LLMError("mock: forced invalid JSON")

        if self._responses:
            item = self._responses.pop(0)
            if isinstance(item, BaseException):
                raise item
            if isinstance(item, schema):
                return item
            if isinstance(item, BaseModel):
                return schema.model_validate(item.model_dump())
            if isinstance(item, str):
                from app.services.llm.base import parse_model

                return parse_model(item, schema)
            return schema.model_validate(item)

        return schema.model_validate(self._synthesise(schema))

    def _synthesise(self, schema: type[BaseModel]) -> dict[str, Any]:
        if schema is HighlightAnalysis:
            return self._synthetic_highlights()
        if schema is InstructionSelection:
            mid = self.duration / 2
            return {
                "found": True,
                "start_time": round(max(0.0, mid - 22.5), 2),
                "end_time": round(min(self.duration, mid + 22.5), 2),
                "topic": "AI agents",
                "matched_quote": _SAMPLE_LINES[1],
                "reason": "Speaker explains how agents work.",
                "confidence": 0.8,
            }
        if schema is ClipMetadata:
            return {
                "title": "How AI Agents Actually Work",
                "description": "A short explanation of the agent loop and tool design.",
                "hashtags": ["#ai", "#agents", "#shorts"],
            }
        if schema.__name__ == "StoryScript":
            return {
                "title": "The Missing Index",
                "narration": (
                    "A flash sale went live and the database fell over. "
                    "The query was fine, the server was fine, but nobody had added an index. "
                    "Every request scanned the whole table. "
                    "One index, added in a minute, would have saved the launch."
                ),
                "image_prompt": (
                    "dark server room with red warning lights, cinematic, "
                    "shallow depth of field, no text"
                ),
                "description": "A production outage caused by a missing index.",
                "hashtags": ["#engineering", "#databases", "#shorts"],
                "accent_color": "#E4572E",
            }
        raise LLMError(f"MockProvider has no synthesis rule for {schema.__name__}")

    def _synthetic_highlights(self) -> dict[str, Any]:
        window = 45.0
        clips: list[dict[str, Any]] = []
        start = 5.0
        idx = 0
        while start + window <= max(self.duration, window + 5) and idx < 5:
            clips.append(
                {
                    "start_time": round(start, 2),
                    "end_time": round(start + window, 2),
                    "topic": f"Topic {idx + 1}",
                    "transcript": " ".join(_SAMPLE_LINES[:3]),
                    "suggested_title": f"Insight {idx + 1}",
                    "opening_hook": _SAMPLE_LINES[0],
                    "reason_for_selection": "Self-contained explanation with a clear hook.",
                    "estimated_duration": window,
                }
            )
            start += window + 10
            idx += 1
        return {
            "video_summary": "A discussion about building reliable AI agents.",
            "main_topics": ["AI agents", "tool design", "reliability"],
            "clips": clips,
        }

    # --------------------------------------------------------- transcription
    async def transcribe(
        self,
        audio_path: Path,
        *,
        language: str | None = None,
        prompt: str | None = None,
        job_id: str | None = None,
    ) -> TranscriptResult:
        if self._transcript is not None:
            return self._transcript.model_copy(deep=True)

        segments: list[TranscriptSegment] = []
        step = 6.0
        t = 0.0
        i = 0
        while t < self.duration:
            segments.append(
                TranscriptSegment(
                    start=round(t, 2),
                    end=round(min(t + step, self.duration), 2),
                    text=_SAMPLE_LINES[i % len(_SAMPLE_LINES)],
                )
            )
            t += step
            i += 1
        return TranscriptResult(
            language=language or "en",
            duration=self.duration,
            segments=segments,
            text=" ".join(s.text for s in segments),
            model="mock-whisper",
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
        """Write a silent WAV whose length matches the narration estimate."""
        import wave

        words = max(1, len(text.split()))
        seconds = max(1.0, words / 2.5)
        rate = 16000
        out_path = Path(out_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with wave.open(str(out_path), "wb") as handle:
            handle.setnchannels(1)
            handle.setsampwidth(2)
            handle.setframerate(rate)
            handle.writeframes(b"\x00\x00" * int(rate * seconds))
        self.calls.append({"schema": "speech", "user": text})
        return out_path


def dump_mock_response(payload: Any) -> str:
    """Helper for tests that need a raw JSON string."""
    return json.dumps(payload)
