#!/usr/bin/env python
"""Verify Groq connectivity, model availability and free-tier usage.

Usage:
    .venv/bin/python scripts/verify_groq.py            # list models + tiny chat
    .venv/bin/python scripts/verify_groq.py --transcribe path/to/audio.mp3

The script never prints the API key.
"""

from __future__ import annotations

import argparse
import asyncio
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.config import get_settings  # noqa: E402
from app.core.logging import configure_logging  # noqa: E402
from app.models.schemas import ClipMetadata  # noqa: E402
from app.services.llm.groq_client import GroqClient  # noqa: E402


async def main() -> int:
    parser = argparse.ArgumentParser(description="Verify Groq integration")
    parser.add_argument("--transcribe", type=Path, help="Optional audio file to transcribe")
    args = parser.parse_args()

    settings = get_settings()
    configure_logging(settings.log_level, json_logs=False)

    if not settings.groq_configured:
        print("✗ GROQ_API_KEY is not set. Add it to .env and retry.")
        return 2

    client = GroqClient(settings)
    try:
        print(f"→ Base URL: {settings.groq_base_url}")
        models = await client.list_models()
        ids = sorted(m.get("id", "") for m in models)
        print(f"✓ Authenticated. {len(ids)} models available.")

        for wanted in (
            settings.groq_llm_model,
            settings.groq_llm_fallback_model,
            settings.groq_whisper_model,
        ):
            if not wanted:
                continue
            mark = "✓" if wanted in ids else "✗"
            print(f"  {mark} {wanted}")

        print(f"→ Test chat completion with {settings.groq_llm_model} ...")
        result = await client.chat_json(
            system="You are a helpful assistant. Reply with JSON only.",
            user=(
                "Return JSON with keys title (string), description (string), "
                'hashtags (array of 3 strings) about "AI agents".'
            ),
            schema=ClipMetadata,
            max_tokens=300,
        )
        print(f"✓ Chat OK: title={result.title!r} hashtags={result.hashtags}")

        if args.transcribe:
            print(f"→ Transcribing {args.transcribe} ...")
            transcript = await client.transcribe(args.transcribe)
            print(
                f"✓ Whisper OK: {len(transcript.segments)} segments, "
                f"lang={transcript.language}, duration={transcript.duration:.1f}s"
            )
            for seg in transcript.segments[:3]:
                print(f"   [{seg.start:6.2f}-{seg.end:6.2f}] {seg.text[:70]}")
        return 0
    finally:
        await client.aclose()


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
